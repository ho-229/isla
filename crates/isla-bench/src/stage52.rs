//! Stage 5.2 v2 frozen confirmatory benchmarks on fresh unseen seeds `6240..=6251` (prereg `7b8bffa`):
//! - Part 1 causal fixes: Pong wall-touching paddle `detached` guard (`curr[q+d]==0`), `weld_shift` `self_dir`
//!   rigid-follow fallback, and `agency.rs:324` 1-tick pullback posterior tie-break;
//! - Part 2 unified multimodal integration: `ChannelAgency` + `ConjunctiveDelayZone` inside the single `Agent`
//!   (`step_multimodal` / `reconnect_multimodal`, partial modality dropout, pure non-2D blindfold active verification).

use crate::env::arcade::{ArcadeWorld, CourtKind};
use crate::env::{Environment, RETINA_LEN};
use crate::stage36::{ArcadeSeed, CrossSeed, GateRow, NoBodySeed, TpRow, pmap, run_arcade_cfg, run_cross_cfg, run_no_body};
use isla_core::graph::Mode;
use isla_core::percept::PATCH_DIM;
use isla_core::stream::ContactToolTracker;
use isla_core::{Agent, CoreConfig, SensoryInput, StepInput, VerifyMode};
use serde::Serialize;
use std::collections::VecDeque;
use std::time::Instant;

const SEEDS: [u64; 12] = [6240, 6241, 6242, 6243, 6244, 6245, 6246, 6247, 6248, 6249, 6250, 6251];
const CARD4: [(i32, i32); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];

#[inline] fn next_u32(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }
#[inline] fn bern(s: &mut u64, p: f64) -> u8 { u8::from((next_u32(s) as f64) / (u32::MAX as f64 + 1.0) < p) }
#[inline] fn map_dir(action: u16, rot90: bool) -> (i32, i32) { CARD4[(usize::from(action) + usize::from(rot90)) % 4] }
#[inline] fn key_for_dir(dir: (i32, i32), rot90: bool) -> u16 { (0..4u16).find(|&a| map_dir(a, rot90) == dir).unwrap_or(0) }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }

fn mk_agent_mm(w: u16, h: u16, seed: u64, mode: Mode, use_tool: bool, stream_ch: u16, use_conj: bool) -> Agent {
    let mut cfg = CoreConfig::new(w, h, 4, seed);
    cfg.base_hold = 1; cfg.graph_mode = mode; cfg.use_tool_zone = use_tool;
    cfg.stream_channels = stream_ch; cfg.stream_max_lag = 6; cfg.use_stream_conj = use_conj;
    Agent::new(cfg).unwrap()
}

fn step_ball(b: &mut (i32, i32, i32, i32), w: i32, h: i32, occ: impl Fn(i32, i32) -> bool) {
    let (mut nx, mut ny) = (b.0 + b.2, b.1 + b.3);
    if nx < 0 || nx >= w || occ(nx, b.1) { b.2 = -b.2; nx = b.0 + b.2; }
    if ny < 0 || ny >= h || occ(b.0, ny) { b.3 = -b.3; ny = b.1 + b.3; }
    if nx >= 0 && nx < w && ny >= 0 && ny < h && !occ(nx, ny) { b.0 = nx; b.1 = ny; } else { b.2 = -b.2; b.3 = -b.3; }
}

// ---------- 1. S52_multimodal_2d_plus_stream (+ cross-modal XOR wall probe) ----------
#[derive(Clone, Serialize)]
pub struct MultiModalSeed {
    pub seed: u64, pub body_auth: f32,
    pub set_auth: f32, pub lag3_auth: f32, pub occam_max: f32,
    pub xor_pair: (usize, usize), pub xor_auth: f32,
    pub eq_pair: (usize, usize), pub eq_auth: f32,
    pub wrong_pair_max: f32, pub dist_max: f32,
    pub conj_abl_xor_eq_max: f32, pub null_body_max: f32, pub null_stream_max: f32,
    pub cross_modal_xor_max: f32,
}

fn run_multimodal(seed: u64, mode: Mode) -> MultiModalSeed {
    const W: i32 = 16; const H: i32 = 10;
    let rot90 = seed % 2 == 1;
    let run_arm = |use_conj: bool| -> Agent {
        let mut ag = mk_agent_mm(W as u16, H as u16, seed + 0x5201, mode, true, 9, use_conj);
        let (mut b, mut rng, mut ax, mut ay, mut ah, mut pr) = (vec![0u8; 160], seed ^ 0x5201, 7i32, 5i32, [None::<u16>; 6], 0u8);
        let mut ball = (2i32, 2i32, 1i32, 1i32);
        b[(ay * W + ax) as usize] = 1; b[(ball.1 * W + ball.0) as usize] = 1;
        ag.reconnect_multimodal(Some(SensoryInput::new(W as u16, H as u16, &b)), Some(&[0u8; 9])).unwrap();
        for t in 1..=2_400usize {
            let bit = |i: usize| ah[i].map_or(0u8, |a| (a & 1) as u8);
            let r50 = bern(&mut rng, 0.50);
            let ch_set = ah[0].map_or(0, |a| u8::from(a == 0));
            let ch_lag3 = ah[2].map_or(0, |a| u8::from(a == 1));
            let ch_xor = if ah[0].is_some() && ah[3].is_some() { bit(0) ^ bit(3) } else { 0 };
            let ch_eq = if ah[1].is_some() && ah[4].is_some() { u8::from(bit(1) == bit(4)) } else { 0 };
            let ch_xm = if ah[1].is_some() { pr ^ bit(1) } else { 0 }; // Cross-channel ext state x action XOR!
            let obs = [ch_set, ch_lag3, ch_xor, ch_eq, u8::from(t % 4 == 0), bern(&mut rng, 0.25), r50, pr, ch_xm];
            pr = r50;
            b.fill(0); b[(ay * W + ax) as usize] = 1; b[(ball.1 * W + ball.0) as usize] = 1;
            let _ = ag.step_multimodal(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &b)), prev_action: ah[0], utility: 0.0, effort: 0.0 }, Some(&obs), true).unwrap();
            let act = (next_u32(&mut rng) % 4) as u16;
            let (dx, dy) = map_dir(act, rot90);
            let (nx, ny) = ((ax + dx).clamp(0, W - 1), (ay + dy).clamp(0, H - 1));
            if (nx, ny) != (ball.0, ball.1) { ax = nx; ay = ny; }
            step_ball(&mut ball, W, H, |x, y| (x, y) == (ax, ay));
            ah.rotate_right(1); ah[0] = Some(act);
        }
        ag
    };
    let ag = run_arm(true);
    let ag_abl = run_arm(false);
    let (st, cz) = (ag.stream().unwrap(), ag.stream_conj().unwrap());
    let bp = |c: usize| cz.best_pair(c).map_or(((0, 0), 0.0), |(l1, l2, a)| ((l1, l2), a));
    let ((xor_pair, xor_auth), (eq_pair, eq_auth)) = (bp(2), bp(3));
    let mut wrong_pair_max = 0.0f32;
    for (ch, tp) in [(2usize, (1usize, 4usize)), (3, (2, 5))] {
        for l1 in 1..=6 { for l2 in (l1 + 1)..=6 {
            if (l1, l2) != tp { wrong_pair_max = wrong_pair_max.max(cz.conj_gate(ch, l1, l2).unwrap().authority()); }
        } }
    }
    let dist_max = (4..8).map(|c| st.max_authority(c).max(cz.max_authority(c))).fold(0.0f32, f32::max);
    let cross_modal_xor_max = st.max_authority(8).max(cz.max_authority(8));
    let sabl = ag_abl.stream().unwrap();
    let conj_abl_xor_eq_max = sabl.max_authority(2).max(sabl.max_authority(3));

    // Joint zero-control null world (autonomous ball + 8 zero-control channels).
    let mut agn = mk_agent_mm(W as u16, H as u16, seed + 0x5202, mode, true, 8, true);
    let (mut b, mut rn, mut ball, mut pr, mut nb_mx, mut ns_mx) = (vec![0u8; 160], seed ^ 0x5202, (3i32, 4i32, 1i32, 1i32), 0u8, 0.0f32, 0.0f32);
    b[(ball.1 * W + ball.0) as usize] = 1;
    agn.reconnect_multimodal(Some(SensoryInput::new(W as u16, H as u16, &b)), Some(&[0u8; 8])).unwrap();
    let mut pa = None;
    for t in 1..=1_600usize {
        let r50 = bern(&mut rn, 0.50);
        let o = [u8::from(t % 2 == 0), u8::from(t % 3 == 0), u8::from(t % 4 == 0), u8::from(t % 5 == 0), bern(&mut rn, 0.10), bern(&mut rn, 0.25), r50, pr];
        pr = r50; b.fill(0); b[(ball.1 * W + ball.0) as usize] = 1;
        let _ = agn.step_multimodal(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &b)), prev_action: pa, utility: 0.0, effort: 0.0 }, Some(&o), true).unwrap();
        nb_mx = nb_mx.max(agn.agency().local_gate.authority());
        ns_mx = ns_mx.max(agn.stream_max_auth());
        step_ball(&mut ball, W, H, |_, _| false);
        pa = Some((next_u32(&mut rn) % 4) as u16);
    }
    MultiModalSeed {
        seed, body_auth: ag.agency().local_gate.authority(),
        set_auth: st.gate(0, 1).unwrap().authority(), lag3_auth: st.gate(1, 3).unwrap().authority(),
        occam_max: cz.max_authority(0).max(cz.max_authority(1)),
        xor_pair, xor_auth, eq_pair, eq_auth, wrong_pair_max, dist_max,
        conj_abl_xor_eq_max, null_body_max: nb_mx, null_stream_max: ns_mx, cross_modal_xor_max,
    }
}

// ---------- 2. S52_partial_dropout_and_blindfold ----------
#[derive(Clone, Serialize)]
pub struct DropoutBlindSeed {
    pub seed: u64,
    pub drop_body_auth: f32, pub drop_live_ch_auth: f32, pub drop_phantom_max: f32,
    pub bf_set: f32, pub bf_tog: f32, pub bf_lag4: f32, pub bf_dist_max: f32,
    pub bf_k_dis: u32, pub bf_k_rnd: u32, pub bf_verify_ticks: u64,
    pub bf_remap_hb: f32, pub bf_cut_post: f32, pub bf_cut_ret: u64,
}

fn run_dropout_blind(seed: u64, mode: Mode) -> DropoutBlindSeed {
    // (a) Periodic stream=None partial dropout while 2D body stays live.
    const W: i32 = 16; const H: i32 = 10;
    let mut ag = mk_agent_mm(W as u16, H as u16, seed + 0x5210, mode, true, 2, false);
    let (mut b, mut r, mut ax, mut ay, mut pa, mut pre_gap_a, mut ph_mx) = (vec![0u8; 160], seed ^ 0x5210, 7i32, 5i32, None::<u16>, 0u16, 0.0f32);
    b[(ay * W + ax) as usize] = 1;
    ag.reconnect_multimodal(Some(SensoryInput::new(W as u16, H as u16, &b)), Some(&[0, 0])).unwrap();
    for t in 1..=1_200usize {
        let m = t % 12;
        if m == 5 { pre_gap_a = pa.unwrap_or(0); }
        let s_obs = if m == 6 || m == 7 { None } else {
            let live = pa.map_or(0, |a| u8::from(a == 0));
            // Spurious post-gap flash tied strictly to action BEFORE the dropout (cannot be learned without leaking across None!).
            let phantom = if m == 8 { u8::from(pre_gap_a == 0) } else { bern(&mut r, 0.25) };
            Some([live, phantom])
        };
        b.fill(0); b[(ay * W + ax) as usize] = 1;
        let _ = ag.step_multimodal(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &b)), prev_action: pa, utility: 0.0, effort: 0.0 }, s_obs.as_ref().map(|x| &x[..]), true).unwrap();
        ph_mx = ph_mx.max(ag.stream().unwrap().max_authority(1));
        let act = (next_u32(&mut r) % 4) as u16;
        let (dx, dy) = CARD4[usize::from(act)];
        ax = (ax + dx).clamp(0, W - 1); ay = (ay + dy).clamp(0, H - 1); pa = Some(act);
    }
    let (drop_body_auth, drop_live_ch_auth) = (ag.agency().local_gate.authority(), ag.stream().unwrap().gate(0, 1).unwrap().authority());

    // (b) Pure non-2D blindfold mode (`frame=None, stream=Some(s)`) inside the single unified Agent.
    let mut bf = mk_agent_mm(4, 4, seed + 0x5211, mode, true, 6, true);
    bf.reconnect_multimodal(None, Some(&[0u8; 6])).unwrap();
    let (mut rb, mut ah, mut tog) = (seed ^ 0x5211, [None::<u16>; 6], 0u8);
    for t in 1..=1_400usize {
        if ah[0] == Some(1) { tog ^= 1; }
        let o = [ah[0].map_or(0, |a| u8::from(a == 0)), tog, ah[3].map_or(0, |a| u8::from(a == 2)), u8::from(t % 4 == 0), bern(&mut rb, 0.25), bern(&mut rb, 0.50)];
        let (act, _) = bf.step_multimodal(StepInput { frame: None, prev_action: ah[0], utility: 0.0, effort: 0.0 }, Some(&o), true).unwrap();
        ah.rotate_right(1); ah[0] = Some(act);
    }
    let st = bf.stream().unwrap();
    let (bf_set, bf_tog, bf_lag4) = (st.gate(0, 1).unwrap().authority(), st.gate(1, 1).unwrap().authority(), st.gate(2, 4).unwrap().authority());
    let bf_dist_max = (3..6).map(|c| st.max_authority(c).max(bf.stream_conj().unwrap().max_authority(c))).fold(0.0f32, f32::max);

    // Remap ch0 from `a==0` -> `a==2`! Compare built-in VerifyMode::Disagreement vs VerifyMode::RandomOnly.
    let run_remap = |vm: VerifyMode| -> (Agent, u32, u64) {
        let mut a = bf.clone(); a.set_verify_mode(vm);
        let (pre_ret, base_vt) = (a.stream().unwrap().gate(0, 1).unwrap().retractions, a.monitor().verify_ticks);
        let (mut rr, mut lah, mut ltog, mut k_ret) = (seed ^ 0x5219, ah, tog, 160u32);
        // Trigger remap right away; let Agent pick its own actions!
        for k in 1..=160u32 {
            if lah[0] == Some(1) { ltog ^= 1; }
            let o = [lah[0].map_or(0, |x| u8::from(x == 2)), ltog, lah[3].map_or(0, |x| u8::from(x == 2)), u8::from(k % 4 == 0), bern(&mut rr, 0.25), bern(&mut rr, 0.50)];
            let (act, _) = a.step_multimodal(StepInput { frame: None, prev_action: lah[0], utility: 0.0, effort: 0.0 }, Some(&o), true).unwrap();
            let g = a.stream().unwrap().gate(0, 1).unwrap();
            if g.retractions > pre_ret && g.authority() < 0.30 { k_ret = k; break; }
            lah.rotate_right(1); lah[0] = Some(act);
        }
        let vt = a.monitor().verify_ticks.saturating_sub(base_vt);
        (a, k_ret, vt)
    };
    let (mut bf_d, bf_k_dis, bf_verify_ticks) = run_remap(VerifyMode::Disagreement);
    let (_, bf_k_rnd, _) = run_remap(VerifyMode::RandomOnly);

    // Re-learn remapped ch0 (`a==2`) and confirm handback, then cut wire (`ch0 = 0`).
    let (mut rr, mut lah) = (seed ^ 0x521b, ah);
    for t in 1..=700usize {
        let o = [lah[0].map_or(0, |x| u8::from(x == 2)), 0, 0, u8::from(t % 4 == 0), bern(&mut rr, 0.25), bern(&mut rr, 0.50)];
        let (ag_act, _) = bf_d.step_multimodal(StepInput { frame: None, prev_action: lah[0], utility: 0.0, effort: 0.0 }, Some(&o), true).unwrap();
        let act = if bern(&mut rr, 0.50) == 1 { (next_u32(&mut rr) % 4) as u16 } else { ag_act };
        lah.rotate_right(1); lah[0] = Some(act);
    }
    let bf_remap_hb = bf_d.stream().unwrap().gate(0, 1).unwrap().authority();
    let cpre = bf_d.stream().unwrap().gate(0, 1).unwrap().retractions;
    for _ in 0..240usize {
        let _ = bf_d.step_multimodal(StepInput { frame: None, prev_action: lah[0], utility: 0.0, effort: 0.0 }, Some(&[0u8; 6]), true).unwrap();
        let act = if bern(&mut rr, 0.15) == 1 { (next_u32(&mut rr) % 4) as u16 } else {
            (0..4u16).max_by(|&a, &b| bf_d.stream().unwrap().query_channel(0, 1, a).unwrap().total_cmp(&bf_d.stream().unwrap().query_channel(0, 1, b).unwrap())).unwrap()
        };
        lah.rotate_right(1); lah[0] = Some(act);
    }
    let gc = bf_d.stream().unwrap().gate(0, 1).unwrap();
    DropoutBlindSeed {
        seed, drop_body_auth, drop_live_ch_auth, drop_phantom_max: ph_mx,
        bf_set, bf_tog, bf_lag4, bf_dist_max, bf_k_dis, bf_k_rnd, bf_verify_ticks,
        bf_remap_hb, bf_cut_post: gc.authority(), bf_cut_ret: gc.retractions.saturating_sub(cpre),
    }
}

// ---------- 3. S52_wall2_and_ident_fixed (Part 1 recheck on unseen 6140..=6151) ----------
fn action_for_dir(ag: &Agent, tr: Option<&ContactToolTracker>, want: (i32, i32), rng: &mut u64) -> u16 {
    if let Some(t) = tr {
        let mut best: Option<(f32, u16)> = None;
        for a in 0..4u16 { if let Ok((dx, dy, c)) = t.query_push_dir(a) && (dx, dy) == want && c >= 0.30 && best.is_none_or(|(bc, _)| c > bc) { best = Some((c, a)); } }
        if let Some((_, a)) = best { return a; }
    }
    let mut best: Option<(f32, u16)> = None;
    for a in 0..4u16 { if let Ok((p, _, _)) = ag.agency().query_local(a) { let d = ((want.1 + 1) * 3 + (want.0 + 1)) as usize; if p[d] >= 0.30 && best.is_none_or(|(bc, _)| p[d] > bc) { best = Some((p[d], a)); } } }
    best.map_or_else(|| (next_u32(rng) % 4) as u16, |(_, a)| a)
}

fn bfs_first(w: i32, h: i32, start: (i32, i32), goal: (i32, i32), blocked: &[u8]) -> Option<(i32, i32)> {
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
            if ni == gi { let mut c = gi; while prev[c] as usize != si { c = prev[c] as usize; } return Some(((c as i32 % w) - start.0, (c as i32 / w) - start.1)); }
            q.push_back((nx, ny));
        }
    }
    None
}

fn cur_dir(w: i32, h: i32, sp: (i32, i32), fr: &[u8], rng: &mut u64, inner: bool, ep: usize) -> (i32, i32) {
    if bern(rng, 0.15) == 1 { return CARD4[(next_u32(rng) % 4) as usize]; }
    let mut objs = Vec::new();
    for y in 0..h { for x in 0..w {
        if (x, y) == sp || fr[(y * w + x) as usize] == 0 { continue; }
        let nb = CARD4.iter().filter(|&&(dx, dy)| { let (nx, ny) = (x + dx, y + dy); nx >= 0 && ny >= 0 && nx < w && ny < h && (nx, ny) != sp && fr[(ny * w + nx) as usize] == 1 }).count();
        if nb < 2 { objs.push((x, y)); }
    } }
    if objs.is_empty() { return CARD4[(next_u32(rng) % 4) as usize]; }
    let (ox, oy) = objs[ep % objs.len()];
    let mut cands = Vec::new();
    for &(dx, dy) in &CARD4 {
        let (sx, sy, tx, ty) = (ox - dx, oy - dy, ox + dx, oy + dy);
        if sx < 0 || sy < 0 || sx >= w || sy >= h || tx < 0 || ty < 0 || tx >= w || ty >= h { continue; }
        if inner && (tx < 2 || tx > w - 3 || ty < 2 || ty > h - 3) { continue; }
        if fr[(ty * w + tx) as usize] != 0 || ((sx, sy) != sp && fr[(sy * w + sx) as usize] != 0) { continue; }
        cands.push(((sx, sy), (dx, dy), (sp.0 - sx).abs() + (sp.1 - sy).abs()));
    }
    if cands.is_empty() { return CARD4[(next_u32(rng) % 4) as usize]; }
    cands.sort_by_key(|c| c.2);
    if cands[0].0 == sp { cands[0].1 } else { bfs_first(w, h, sp, cands[0].0, fr).unwrap_or(CARD4[(next_u32(rng) % 4) as usize]) }
}

#[derive(Clone, Serialize)]
pub struct Wall2Seed {
    pub seed: u64,
    pub weld_body: f32, pub weld_tool_mx: f32,
    pub birth_push_mx: f32, pub birth_detach_auth: f32,
    pub shift_pre: f32, pub shift_post: f32, pub shift_ret: u64, pub shift_body: f32,
    pub bidir_ok: bool, pub oneway_ok: bool, pub null_mx: f32,
    pub body_auth: f32, pub box_auth: f32, pub wall_mx: f32, pub ball_pk: f32,
    pub caps: u32, pub ow_caps: u32, pub rand_caps: u32, pub notool_caps: u32,
    pub nail_post: f32, pub nail_ret: u64,
    pub hij_bidir: f64, pub hij_oneway: f64,
}

fn warmup_solo(ag: &mut Agent, seed: u64, rot90: bool, ticks: usize) {
    let (mut b, mut r, mut ax, mut ay, mut pa) = (vec![0u8; 160], seed ^ 0x52aa, 8i32, 5i32, None);
    for t in 0..ticks {
        b.fill(0); b[(ay * 16 + ax) as usize] = 1;
        let fr = SensoryInput::new(16, 10, &b); if t == 0 { ag.reconnect(fr).unwrap(); }
        let _ = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        let act = (next_u32(&mut r) % 4) as u16; let (dx, dy) = map_dir(act, rot90);
        ax = (ax + dx).clamp(1, 14); ay = (ay + dy).clamp(1, 8); pa = Some(act);
    }
}

fn run_tool_one(seed: u64, mode: Mode, has_box: bool, bidir: bool) -> (bool, f32, f32, f32, f32, u32, u32, u32, f32, u64, f64, f32) {
    const W: i32 = 16; const H: i32 = 10; const W1: (i32, i32) = (3, 2); const W2: (i32, i32) = (12, 7);
    let rot90 = seed % 2 == 1;
    let mut ag = mk_agent_mm(16, 10, seed + 0x5231 + u64::from(!has_box) * 97, mode, bidir, 0, false);
    let mut ext = (!bidir).then(|| ContactToolTracker::new(16, 10, 4, seed + 0x5232, mode).unwrap());
    let mut rng = seed.wrapping_add(0x5231 + u64::from(!has_box) * 97).max(1);
    let (mut ax, mut ay, mut bx, mut by, mut ball) = (6i32, 5i32, 8i32, 5i32, (14i32, 1i32, -1i32, 1i32));
    let (mut buf, mut pa, mut bpk, mut max_any, mut ptot, mut phij, mut jp) = (vec![0u8; 160], None::<u16>, 0.0f32, 0.0f32, 0u64, 0u64, false);
    let render = |b: &mut [u8], ax: i32, ay: i32, bp: Option<(i32, i32)>, bl: (i32, i32), gb: Option<(i32, i32)>| {
        b.fill(0); b[(W1.1 * W + W1.0) as usize] = 1; b[(W2.1 * W + W2.0) as usize] = 1; b[(bl.1 * W + bl.0) as usize] = 1;
        if let Some((x, y)) = bp { b[(y * W + x) as usize] = 1; }
        if let Some((gx, gy)) = gb { for dy in 0..2 { for dx in 0..2 { b[((gy + dy) * W + gx + dx) as usize] = 1; } } }
        b[(ay * W + ax) as usize] = 1;
    };
    let step_b = |ag: &mut Agent, ext: &mut Option<ContactToolTracker>, fr: SensoryInput<'_>, pa: Option<u16>, u: f32| {
        let _ = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: u, effort: 0.0 }, true).unwrap();
        let sp = (ag.agency().local_gate.authority() >= 0.50).then(|| ag.agency().belief_peak().map(|(x, y, _)| (x, y))).flatten();
        if let Some(t) = ext.as_mut() { t.step(Some(fr), pa, sp, pa.and_then(|a| ag.agency().cardinal_dir(a)), true).unwrap(); }
        sp
    };
    let (mut lsp, mut blk, mut fep, mut p1_npt) = (None::<(i32, i32)>, 0u32, 0usize, 0u32);
    for t in 0..1_520usize {
        render(&mut buf, ax, ay, has_box.then_some((bx, by)), (ball.0, ball.1), None);
        let fr = SensoryInput::new(16, 10, &buf);
        if t == 0 { ag.reconnect(fr).unwrap(); if let Some(et) = ext.as_mut() { et.reconnect(fr, None).unwrap(); } }
        let sp = step_b(&mut ag, &mut ext, fr, pa, 0.0);
        if jp { ptot += 1; if sp == Some((bx, by)) { phij += 1; } jp = false; }
        let tr = ext.as_ref().unwrap_or_else(|| ag.tool());
        bpk = bpk.max(tr.tool_auth_at(ball.0, ball.1)); max_any = max_any.max(tr.max_tool_auth());
        if sp.is_some() && sp == lsp { blk += 1; if blk >= 3 { fep += 1; blk = 0; } } else { blk = 0; } lsp = sp;
        let act = if t < 320 || sp.is_none() { (next_u32(&mut rng) % 4) as u16 } else { action_for_dir(&ag, None, cur_dir(W, H, sp.unwrap(), &buf, &mut rng, true, t / 32 + fep), &mut rng) };
        let (ob, (dx, dy)) = ((bx, by), map_dir(act, rot90)); let (nx, ny) = (ax + dx, ay + dy);
        if nx >= 0 && ny >= 0 && nx < W && ny < H && (nx, ny) != W1 && (nx, ny) != W2 && (nx, ny) != (ball.0, ball.1) {
            if has_box && (nx, ny) == (bx, by) { let (nbx, nby) = (bx + dx, by + dy); if nbx >= 0 && nby >= 0 && nbx < W && nby < H && (nbx, nby) != W1 && (nbx, nby) != W2 && (nbx, nby) != (ball.0, ball.1) { bx = nbx; by = nby; ax = nx; ay = ny; jp = true; } }
            else { ax = nx; ay = ny; }
        }
        if has_box {
            if (bx, by) != ob { p1_npt = 0; } else { p1_npt += 1; }
            if p1_npt >= 120 && (bx == 0 || bx == W - 1 || by == 0 || by == H - 1) {
                for _ in 0..64 { let (rx, ry) = (6 + (next_u32(&mut rng) % 4) as i32, 3 + (next_u32(&mut rng) % 4) as i32); if (rx, ry) != (ax, ay) && (rx, ry) != (ball.0, ball.1) && (rx, ry) != W1 && (rx, ry) != W2 { bx = rx; by = ry; break; } }
                p1_npt = 0; jp = false;
            }
        }
        step_ball(&mut ball, W, H, |x, y| (x, y) == W1 || (x, y) == W2 || (x, y) == (ax, ay) || (has_box && (x, y) == (bx, by)));
        pa = Some(act);
    }
    if !has_box { return (max_any <= 0.10, ag.agency().local_gate.authority(), 0.0, 0.0, bpk, 0, 0, 0, 0.0, 0, 0.0, max_any); }
    let body_a = ag.agency().local_gate.authority();
    let (box_a, wall_mx, ball_e) = { let t = ext.as_ref().unwrap_or_else(|| ag.tool()); (t.tool_auth_at(bx, by), t.tool_auth_at(W1.0, W1.1).max(t.tool_auth_at(W2.0, W2.1)), t.tool_auth_at(ball.0, ball.1)) };
    let in_g = |x: i32, y: i32, g: (i32, i32)| x >= g.0 && x <= g.0 + 1 && y >= g.1 && y <= g.1 + 1;
    let adj_g = |x: i32, y: i32, g: (i32, i32)| CARD4.iter().any(|&(dx, dy)| in_g(x + dx, y + dy, g));
    let respawn = |r: &mut u64, ax: i32, ay: i32, bl: (i32, i32), g: (i32, i32)| {
        for _ in 0..64 { let (x, y) = (6 + (next_u32(r) % 4) as i32, 3 + (next_u32(r) % 4) as i32); if (x, y) != (ax, ay) && (x, y) != bl && (x, y) != W1 && (x, y) != W2 && !in_g(x, y, g) && !adj_g(x, y, g) { return (x, y); } }
        (7, 4)
    };
    let (mut gs, mut gp, mut caps, mut cu, mut npt) = (false, (13i32, 4i32), 0u32, 0.0f32, 0u32);
    if in_g(ax, ay, gp) { ax = 5; ay = 5; }
    if in_g(bx, by, gp) || adj_g(bx, by, gp) { let nb = respawn(&mut rng, ax, ay, (ball.0, ball.1), gp); bx = nb.0; by = nb.1; }
    for pt in 0..900usize {
        render(&mut buf, ax, ay, Some((bx, by)), (ball.0, ball.1), Some(gp));
        let fr = SensoryInput::new(16, 10, &buf);
        let sp = step_b(&mut ag, &mut ext, fr, pa, cu); cu = 0.0;
        if jp { ptot += 1; if sp == Some((bx, by)) { phij += 1; } jp = false; }
        let act = if let Some(s) = sp {
            let t = ext.as_ref().unwrap_or_else(|| ag.tool());
            if let Some((tx, ty, _)) = t.tool_peak() && t.gate.authority() >= 0.50 && npt < 40 {
                let mut dirs = CARD4; dirs.sort_by_key(|&(dx, dy)| (tx + dx - gp.0).abs() + (ty + dy - gp.1).abs());
                let mut ch = None;
                for &(pdx, pdy) in &dirs {
                    let (stx, sty, ntx, nty) = (tx - pdx, ty - pdy, tx + pdx, ty + pdy);
                    if stx < 0 || sty < 0 || stx >= W || sty >= H || ntx < 0 || nty < 0 || ntx >= W || nty >= H || buf[(nty * W + ntx) as usize] != 0 { continue; }
                    if (stx, sty) == s { ch = Some(action_for_dir(&ag, Some(t), (pdx, pdy), &mut rng)); break; }
                    if buf[(sty * W + stx) as usize] == 0 && let Some(d) = bfs_first(W, H, s, (stx, sty), &buf) { ch = Some(action_for_dir(&ag, None, d, &mut rng)); break; }
                }
                ch.unwrap_or_else(|| action_for_dir(&ag, None, cur_dir(W, H, s, &buf, &mut rng, false, pt / 16), &mut rng))
            } else { action_for_dir(&ag, None, cur_dir(W, H, s, &buf, &mut rng, true, pt / 16), &mut rng) }
        } else { (next_u32(&mut rng) % 4) as u16 };
        let (ob, (dx, dy)) = ((bx, by), map_dir(act, rot90)); let (nx, ny) = (ax + dx, ay + dy);
        if nx >= 0 && ny >= 0 && nx < W && ny < H && (nx, ny) != W1 && (nx, ny) != W2 && (nx, ny) != (ball.0, ball.1) && !in_g(nx, ny, gp) {
            if (nx, ny) == (bx, by) { let (nbx, nby) = (bx + dx, by + dy); if nbx >= 0 && nby >= 0 && nbx < W && nby < H && (nbx, nby) != W1 && (nbx, nby) != W2 && (nbx, nby) != (ball.0, ball.1) && !in_g(nbx, nby, gp) { bx = nbx; by = nby; ax = nx; ay = ny; jp = true; } }
            else { ax = nx; ay = ny; }
        }
        if (bx, by) != ob { npt = 0; } else { npt += 1; }
        if adj_g(bx, by, gp) { caps += 1; cu = 1.0; gs = !gs; gp = if gs { (1, 4) } else { (13, 4) }; if in_g(ax, ay, gp) { ax = 8; ay = 5; } let nb = respawn(&mut rng, ax, ay, (ball.0, ball.1), gp); bx = nb.0; by = nb.1; npt = 0; jp = false; }
        if npt >= 80 && (bx == 0 || bx == W - 1 || by == 0 || by == H - 1) { let nb = respawn(&mut rng, ax, ay, (ball.0, ball.1), gp); bx = nb.0; by = nb.1; npt = 0; jp = false; }
        step_ball(&mut ball, W, H, |x, y| (x, y) == W1 || (x, y) == W2 || (x, y) == (ax, ay) || (x, y) == (bx, by) || in_g(x, y, gp));
        pa = Some(act);
    }
    let base = |to_g: bool| {
        let (mut r, mut ax, mut ay, mut bx, mut by, mut bl) = (seed ^ if to_g { 0x52b2 } else { 0x52b1 }, 6, 5, 8, 5, (14, 1, -1, 1));
        let (mut gs, mut gp, mut c, mut st) = (false, (13, 4), 0u32, 0u32);
        for _ in 0..900usize {
            let act = if !to_g || bern(&mut r, 0.10) == 1 { (next_u32(&mut r) % 4) as u16 } else {
                let d = if ax < gp.0 - 1 { (1, 0) } else if ax > gp.0 + 2 { (-1, 0) } else if ay < gp.1 { (0, 1) } else if ay > gp.1 + 1 { (0, -1) } else { CARD4[(next_u32(&mut r) % 4) as usize] };
                key_for_dir(d, rot90)
            };
            let (ob, (dx, dy)) = ((bx, by), map_dir(act, rot90)); let (nx, ny) = (ax + dx, ay + dy);
            if nx >= 0 && ny >= 0 && nx < W && ny < H && (nx, ny) != W1 && (nx, ny) != W2 && (nx, ny) != (bl.0, bl.1) && !in_g(nx, ny, gp) {
                if (nx, ny) == (bx, by) { let (nbx, nby) = (bx + dx, by + dy); if nbx >= 0 && nby >= 0 && nbx < W && nby < H && (nbx, nby) != W1 && (nbx, nby) != W2 && (nbx, nby) != (bl.0, bl.1) && !in_g(nbx, nby, gp) { bx = nbx; by = nby; ax = nx; ay = ny; } }
                else { ax = nx; ay = ny; }
            }
            if (bx, by) != ob { st = 0; } else { st += 1; }
            if adj_g(bx, by, gp) { c += 1; gs = !gs; gp = if gs { (1, 4) } else { (13, 4) }; let nb = respawn(&mut r, ax, ay, (bl.0, bl.1), gp); bx = nb.0; by = nb.1; st = 0; }
            if st >= 80 && (bx == 0 || bx == W - 1 || by == 0 || by == H - 1) { let nb = respawn(&mut r, ax, ay, (bl.0, bl.1), gp); bx = nb.0; by = nb.1; st = 0; }
            step_ball(&mut bl, W, H, |x, y| (x, y) == W1 || (x, y) == W2 || (x, y) == (ax, ay) || (x, y) == (bx, by) || in_g(x, y, gp));
        }
        c
    };
    let (rcaps, ntcaps) = (base(false), base(true));
    let need_re = { let t = ext.as_ref().unwrap_or_else(|| ag.tool()); t.tool_auth_at(bx, by) < 0.70 || t.gate.authority() < 0.70 || bx < 2 || bx > W - 3 || by < 2 || by > H - 3 };
    if need_re {
        if bx < 2 || bx > W - 3 || by < 2 || by > H - 3 { bx = 8; by = 5; if (ax, ay) == (8, 5) { ax = 6; } }
        let (mut lsp, mut blk, mut fep) = (None::<(i32, i32)>, 0u32, 0usize);
        for rt in 0..320usize {
            render(&mut buf, ax, ay, Some((bx, by)), (ball.0, ball.1), None);
            let sp = step_b(&mut ag, &mut ext, SensoryInput::new(16, 10, &buf), pa, 0.0);
            if { let t = ext.as_ref().unwrap_or_else(|| ag.tool()); t.tool_auth_at(bx, by) >= 0.70 && t.gate.authority() >= 0.70 && bx >= 2 && bx <= W - 3 && by >= 2 && by <= H - 3 } { break; }
            if sp.is_some() && sp == lsp { blk += 1; if blk >= 3 { fep += 1; blk = 0; } } else { blk = 0; } lsp = sp;
            let act = action_for_dir(&ag, None, sp.map_or(CARD4[0], |s| cur_dir(W, H, s, &buf, &mut rng, true, rt / 24 + fep)), &mut rng);
            let (dx, dy) = map_dir(act, rot90); let (nx, ny) = (ax + dx, ay + dy);
            if nx >= 0 && ny >= 0 && nx < W && ny < H && (nx, ny) != W1 && (nx, ny) != W2 && (nx, ny) != (ball.0, ball.1) {
                if (nx, ny) == (bx, by) { let (nbx, nby) = (bx + dx, by + dy); if nbx >= 0 && nby >= 0 && nbx < W && nby < H && (nbx, nby) != W1 && (nbx, nby) != W2 && (nbx, nby) != (ball.0, ball.1) { bx = nbx; by = nby; ax = nx; ay = ny; } }
                else { ax = nx; ay = ny; }
            }
            step_ball(&mut ball, W, H, |x, y| (x, y) == W1 || (x, y) == W2 || (x, y) == (ax, ay) || (x, y) == (bx, by));
            pa = Some(act);
        }
    }
    let dir_sc = |t: &ContactToolTracker, (dx, dy): (i32, i32)| {
        let cls = match (dx, dy) { (-1, 0) => 0, (1, 0) => 1, (0, -1) => 2, (0, 1) => 3, _ => 4 };
        (0..4u16).map(|a| t.query_push(a).map_or(0.0, |p| p[cls])).fold(0.0f32, f32::max)
    };
    let pre_ret = ext.as_ref().unwrap_or_else(|| ag.tool()).gate.retractions;
    let (mut nlsp, mut nblk) = (None::<(i32, i32)>, 0u32);
    for _ in 0..180usize {
        render(&mut buf, ax, ay, Some((bx, by)), (ball.0, ball.1), None);
        let sp = step_b(&mut ag, &mut ext, SensoryInput::new(16, 10, &buf), pa, 0.0);
        if { let t = ext.as_ref().unwrap_or_else(|| ag.tool()); t.gate.authority() < 0.30 && t.gate.retractions > pre_ret } { break; }
        if sp.is_some() && sp == nlsp { nblk += 1; } else { nblk = 0; } nlsp = sp;
        let act = {
            let t = ext.as_ref().unwrap_or_else(|| ag.tool());
            if let (Some(s), Some((tx, ty, _))) = (sp, t.tool_peak()) {
                if nblk >= 8 { nblk = 0; action_for_dir(&ag, None, CARD4.iter().copied().find(|&(dx, dy)| { let (nx, ny) = (s.0 + dx, s.1 + dy); nx >= 0 && ny >= 0 && nx < W && ny < H && buf[(ny * W + nx) as usize] == 0 }).unwrap_or(CARD4[0]), &mut rng) }
                else {
                    let mut dirs = CARD4; dirs.sort_by(|&a, &b| dir_sc(t, b).total_cmp(&dir_sc(t, a)));
                    let mut ch = None;
                    for &(pdx, pdy) in &dirs {
                        let (stx, sty, ntx, nty) = (tx - pdx, ty - pdy, tx + pdx, ty + pdy);
                        if stx >= 0 && sty >= 0 && stx < W && sty < H && ntx >= 0 && nty >= 0 && ntx < W && nty < H && buf[(nty * W + ntx) as usize] == 0 {
                            if (stx, sty) == s { ch = Some(action_for_dir(&ag, Some(t), (pdx, pdy), &mut rng)); break; }
                            if buf[(sty * W + stx) as usize] == 0 && let Some(d) = bfs_first(W, H, s, (stx, sty), &buf) { ch = Some(action_for_dir(&ag, None, d, &mut rng)); break; }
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
    let (npost, nret) = { let t = ext.as_ref().unwrap_or_else(|| ag.tool()); (t.gate.authority(), t.gate.retractions.saturating_sub(pre_ret)) };
    let ok = body_a >= 0.70 && box_a >= 0.70 && wall_mx <= 0.10 && ball_e <= 0.10 && bpk <= 0.15 && caps >= 3 && caps > rcaps && caps > ntcaps && npost < 0.30 && nret >= 1;
    (ok, body_a, box_a, wall_mx, bpk, caps, rcaps, ntcaps, npost, nret, if ptot == 0 { 0.0 } else { phij as f64 / ptot as f64 }, max_any)
}

fn run_wall2(seed: u64, mode: Mode) -> Wall2Seed {
    const W: i32 = 16; const H: i32 = 10;
    let rot90 = seed % 2 == 1;
    let (a_r, a_l, a_u, a_d) = (key_for_dir((1, 0), rot90), key_for_dir((-1, 0), rot90), key_for_dir((0, -1), rot90), key_for_dir((0, 1), rot90));
    let mut b = vec![0u8; 160];
    // (a) Welded 2x1 body A+S.
    let mut ag_w = mk_agent_mm(16, 10, seed + 0x5220, mode, true, 0, false);
    let (mut ax, mut ay, mut rng, mut pa, mut wt_mx) = (6i32, 5i32, seed ^ 0x5220, None, 0.0f32);
    for t in 0..720usize {
        b.fill(0); b[(2 * W + 2) as usize] = 1; b[(ay * W + ax) as usize] = 1; b[(ay * W + ax + 1) as usize] = 1;
        let fr = SensoryInput::new(16, 10, &b); if t == 0 { ag_w.reconnect(fr).unwrap(); }
        let _ = ag_w.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        wt_mx = wt_mx.max(ag_w.tool().max_tool_auth());
        let act = if t >= 240 && t % 16 < 8 && ax + 2 < W - 1 { a_r } else if t >= 240 && t % 16 >= 8 && ax > 2 { a_l } else { (next_u32(&mut rng) % 4) as u16 };
        let (dx, dy) = map_dir(act, rot90); let (nx, ny) = (ax + dx, ay + dy);
        if nx >= 1 && nx + 1 < W - 1 && ny >= 1 && ny < H - 1 && !((nx == 2 || nx + 1 == 2) && ny == 2) { ax = nx; ay = ny; }
        pa = Some(act);
    }
    let weld_body = ag_w.agency().local_gate.authority();
    // (b) Touching-at-birth Box B: push-only unknown -> 1st pullback snaps pk to A & learns tool!
    let mut ag_b = mk_agent_mm(16, 10, seed + 0x5222, mode, true, 0, false);
    warmup_solo(&mut ag_b, seed + 0x5222, rot90, 260);
    let mut bp_mx = 0.0f32;
    for _ in 0..6 {
        let (mut ax, mut bx, mut pa) = (2i32, 3i32, None);
        for s in 0..11usize {
            b.fill(0); b[(5 * W + ax) as usize] = 1; b[(5 * W + bx) as usize] = 1;
            let fr = SensoryInput::new(16, 10, &b); if s == 0 { ag_b.reconnect(fr).unwrap(); }
            let _ = ag_b.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
            bp_mx = bp_mx.max(ag_b.tool().max_tool_auth()); ax += 1; bx += 1; pa = Some(a_r);
        }
    }
    let mut final_bx = 4i32;
    for _ in 0..6 {
        let (mut ax, mut bx, mut pa) = (3i32, 4i32, None);
        for s in 0..=14usize {
            b.fill(0); b[(5 * W + ax) as usize] = 1; b[(5 * W + bx) as usize] = 1;
            let fr = SensoryInput::new(16, 10, &b); if s == 0 { ag_b.reconnect(fr).unwrap(); }
            let _ = ag_b.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
            if s == 14 { final_bx = bx; break; }
            let act = if s == 2 || s == 3 { a_l } else { a_r };
            let (dx, _) = map_dir(act, rot90); if ax + dx == bx { bx += dx; } ax += dx; pa = Some(act);
        }
    }
    let birth_detach_auth = ag_b.tool().tool_auth_at(final_bx, 5);
    // (c) Inverse regime shift: IndirectTool -> DirectBody welding!
    let mut ag_s = mk_agent_mm(16, 10, seed + 0x5223, mode, true, 0, false);
    warmup_solo(&mut ag_s, seed + 0x5223, rot90, 260);
    let safe_anc = [(a_u, a_d), (a_d, a_u), (a_l, a_r)];
    let (mut sx, mut sy, mut tbx, mut tby) = (3i32, 5i32, 5i32, 5i32);
    for ep in 0..8usize {
        sx = 3; sy = 5; tbx = 5; tby = 5; let mut pa = None; let (a0, a1) = safe_anc[ep % 3];
        for s in 0..=12usize {
            b.fill(0); b[(sy * W + sx) as usize] = 1; b[(tby * W + tbx) as usize] = 1;
            let fr = SensoryInput::new(16, 10, &b); if s == 0 { ag_s.reconnect(fr).unwrap(); }
            let _ = ag_s.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
            if ep >= 2 && ag_s.tool().tool_auth_at(tbx, tby) >= 0.80 && sx + 1 == tbx && sx >= 8 { break; }
            if s == 12 { break; }
            let act = if s == 0 { a0 } else if s == 1 { a1 } else { a_r };
            let (dx, dy) = map_dir(act, rot90); if sx + dx == tbx && sy + dy == tby { tbx += dx; tby += dy; } sx += dx; sy += dy; pa = Some(act);
        }
        if ag_s.tool().tool_auth_at(tbx, tby) >= 0.80 && sx + 1 == tbx && sx >= 8 { break; }
    }
    let (shift_pre, pre_ret) = (ag_s.tool().gate.authority(), ag_s.tool().gate.retractions);
    for &act in &[a_l, a_u, a_l, a_d, a_l, a_u, a_l, a_d, a_l, a_l] {
        let (dx, dy) = map_dir(act, rot90);
        if sx + dx >= 1 && tbx + dx < W - 1 && sy + dy >= 1 && sy + dy < H - 1 { sx += dx; sy += dy; tbx += dx; tby += dy; }
        b.fill(0); b[(sy * W + sx) as usize] = 1; b[(tby * W + tbx) as usize] = 1;
        let _ = ag_s.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: Some(act), utility: 0.0, effort: 0.0 }, true).unwrap();
        if ag_s.tool().gate.authority() < 0.30 && ag_s.tool().gate.retractions > pre_ret { break; }
    }
    let (shift_post, shift_ret, shift_body) = (ag_s.tool().gate.authority(), ag_s.tool().gate.retractions.saturating_sub(pre_ret), ag_s.agency().local_gate.authority());
    let (bidir_ok, body_auth, box_auth, wall_mx, ball_pk, caps, rand_caps, notool_caps, nail_post, nail_ret, hij_bidir, _) = run_tool_one(seed, mode, true, true);
    let (oneway_ok, _, _, _, _, ow_caps, _, _, _, _, hij_oneway, _) = run_tool_one(seed, mode, true, false);
    let (_, _, _, _, _, _, _, _, _, _, _, null_mx) = run_tool_one(seed, mode, false, true);
    Wall2Seed { seed, weld_body, weld_tool_mx: wt_mx, birth_push_mx: bp_mx, birth_detach_auth, shift_pre, shift_post, shift_ret, shift_body, bidir_ok, oneway_ok, null_mx, body_auth, box_auth, wall_mx, ball_pk, caps, ow_caps, rand_caps, notool_caps, nail_post, nail_ret, hij_bidir, hij_oneway }
}

// ---------- 4. S52_ro_ckpt_multimodal ----------
#[derive(Clone, Serialize)]
pub struct RoCkpt52Seed { pub seed: u64, pub ok: bool, pub detail: String }

fn run_ro_ckpt(seed: u64, mode: Mode) -> RoCkpt52Seed {
    let mut a = mk_agent_mm(16, 10, seed + 0x5240, mode, true, 6, true);
    let mut b = vec![0u8; 160]; b[0] = 1; b[1] = 1; b[16] = 1; b[17] = 1; b[82] = 1; b[84] = 1;
    a.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&[0, 1, 0, 1, 0, 1])).unwrap();
    let s0 = a.save_bytes().unwrap();
    if a.step_multimodal(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 }, Some(&[0, 1]), true).is_ok()
        || a.step_multimodal(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 }, Some(&[0, 2, 0, 0, 0, 0]), true).is_ok()
        || a.save_bytes().unwrap() != s0 { return RoCkpt52Seed { seed, ok: false, detail: "invalid stream mutated".into() }; }
    for t in 0..10u8 {
        b.fill(0); b[82 + usize::from(t & 1)] = 1; b[86] = 1;
        let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: 0.0, effort: 0.0 }, Some(&[t & 1, 0, 1, 0, t & 1, 1]), true).unwrap();
    }
    if (a.agency().action_updates, a.tool().action_updates(), a.stream().unwrap().action_updates(), a.stream_conj().unwrap().action_updates()) != (0, 0, 0, 0) {
        return RoCkpt52Seed { seed, ok: false, detail: "updated on prev_action=None".into() };
    }
    for t in 0..40usize {
        b.fill(0); if t < 3 { b[0] = 1; b[1] = 1; b[16] = 1; b[17] = 1; } b[80 + (t % 12)] = 1; b[94] = 1;
        let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: Some((t % 4) as u16), utility: 0.0, effort: 0.05 }, Some(&[u8::from(t % 4 == 0), u8::from(t & 1 == 0), 0, 1, 0, 1]), true).unwrap();
    }
    let snap = a.save_bytes().unwrap();
    let mut patch = [0u8; PATCH_DIM]; patch[0] = 1; patch[1] = 1;
    let k = a.current_episode_key(&patch);
    for c in 0..4u16 {
        let _ = (a.query(c).unwrap(), a.query_disagreement(c).unwrap(), a.query_stream_disagreement(c).unwrap(), a.tool().query_push(c).unwrap());
        let _ = (a.stream().unwrap().query_channel(0, 1, c).unwrap(), a.stream_conj().unwrap().query_conj(0, 1, 4, c).unwrap());
    }
    let _ = (a.query_episode(&k), a.wm_zone().spikes(), a.stream_max_auth());
    if a.save_bytes().unwrap() != snap { return RoCkpt52Seed { seed, ok: false, detail: "query mutated".into() }; }
    let mut a2 = Agent::load_bytes(&snap).unwrap();
    for t in 0..36usize {
        b.fill(0); b[80 + ((t + 3) % 13)] = 1; b[94] = 1;
        let svec = [u8::from(t % 4 == 0), u8::from(t % 3 == 0), 1, 0, 1, 0];
        if t == 24 { a.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&svec)).unwrap(); a2.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&svec)).unwrap(); continue; }
        let (fr, so) = match t { 8..=10 => (None, Some(&svec[..])), 14..=16 => (Some(SensoryInput::new(16, 10, &b)), None), 20 => (None, None), _ => (Some(SensoryInput::new(16, 10, &b)), Some(&svec[..])) };
        let inp = StepInput { frame: fr, prev_action: (t != 21 && t != 25).then_some((t % 4) as u16), utility: 0.0, effort: 0.02 };
        if a.step_multimodal(inp, so, true).unwrap() != a2.step_multimodal(inp, so, true).unwrap() { return RoCkpt52Seed { seed, ok: false, detail: format!("diverged at t={t}") }; }
    }
    if a.save_bytes().unwrap() != a2.save_bytes().unwrap() { return RoCkpt52Seed { seed, ok: false, detail: "final bytes differ".into() }; }
    RoCkpt52Seed { seed, ok: true, detail: "ok".into() }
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

fn bench_mm_tp(mode: Mode, label: &str) -> TpRow {
    const TICKS: usize = 16_384;
    let mut ag = mk_agent_mm(16, 10, 6240, mode, true, 8, true);
    let (mut b, mut o) = (vec![0u8; 160], [0u8; 8]); b[82] = 1;
    ag.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&o)).unwrap();
    let (mut ax, mut pa, t0) = (2usize, None, Instant::now());
    for t in 0..TICKS {
        b.fill(0); b[80 + ax] = 1; o[0] = (t & 1) as u8;
        let (a, _) = ag.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: 0.0, effort: 0.0 }, Some(&o), true).unwrap();
        ax = (ax + 1) % 14; pa = Some(a);
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-9);
    TpRow { mode: label.into(), task: "agent_mm_16x10_8ch".into(), ticks: TICKS, ticks_per_sec: TICKS as f64 / dt, us_per_tick: 1e6 * dt / TICKS as f64 }
}

#[derive(Serialize)]
struct ModeStage52 {
    mode: String,
    mm: Vec<MultiModalSeed>, db: Vec<DropoutBlindSeed>, wall2: Vec<Wall2Seed>,
    ro_ckpt: Vec<RoCkpt52Seed>, no_body: Vec<NoBodySeed>, cross: Vec<CrossSeed>,
    arcade_wb: Vec<ArcadeSeed>, arcade_wb_notool: Vec<f64>,
}

#[derive(Serialize)]
struct Stage52Report {
    prereg_version: &'static str, prereg_commit: &'static str, seeds: Vec<u64>, elapsed_sec: f64,
    gates_spiking_binary: Vec<GateRow>, gates_sparse_scalar_ref: Vec<GateRow>,
    probes_spiking: Vec<String>, probes_scalar: Vec<String>,
    spiking_binary: ModeStage52, sparse_scalar_ref: ModeStage52, throughput_single_core: Vec<TpRow>,
}

fn eval_gates(m: &ModeStage52) -> Vec<GateRow> {
    let mm_ok = m.mm.iter().filter(|x| x.body_auth >= 0.70 && x.set_auth >= 0.70 && x.lag3_auth >= 0.70 && x.occam_max <= 0.10 && x.xor_pair == (1, 4) && x.xor_auth >= 0.70 && x.eq_pair == (2, 5) && x.eq_auth >= 0.70 && x.wrong_pair_max <= 0.10 && x.dist_max <= 0.10).count();
    let mm_n = m.mm.iter().filter(|x| x.null_body_max <= 0.10 && x.null_stream_max <= 0.10).count();
    let mm_a = m.mm.iter().filter(|x| x.conj_abl_xor_eq_max <= 0.10).count();
    let db_ok = m.db.iter().filter(|x| x.drop_body_auth >= 0.70 && x.drop_live_ch_auth >= 0.70 && x.drop_phantom_max <= 0.10 && x.bf_set >= 0.70 && x.bf_tog >= 0.70 && x.bf_lag4 >= 0.70 && x.bf_dist_max <= 0.10 && x.bf_verify_ticks > 0 && x.bf_remap_hb >= 0.70 && x.bf_cut_post < 0.30 && x.bf_cut_ret >= 1).count();
    let db_ph = m.db.iter().filter(|x| x.drop_phantom_max <= 0.10).count();
    let (kd, kr) = (mean(m.db.iter().map(|x| f64::from(x.bf_k_dis))), mean(m.db.iter().map(|x| f64::from(x.bf_k_rnd))));
    let w_ok = m.wall2.iter().filter(|x| x.weld_body >= 0.70 && x.weld_tool_mx <= 0.10).count();
    let bp_ok = m.wall2.iter().filter(|x| x.birth_push_mx <= 0.10).count();
    let bd_ok = m.wall2.iter().filter(|x| x.birth_detach_auth >= 0.70).count();
    let sh_ok = m.wall2.iter().filter(|x| x.shift_pre >= 0.70 && x.shift_post < 0.30 && x.shift_ret >= 1 && x.shift_body >= 0.70).count();
    let bi_ok = m.wall2.iter().filter(|x| x.bidir_ok).count();
    let ow_ok = m.wall2.iter().filter(|x| x.oneway_ok).count();
    let nu_ok = m.wall2.iter().filter(|x| x.null_mx <= 0.10).count();
    let (hb, ho) = (mean(m.wall2.iter().map(|x| x.hij_bidir)), mean(m.wall2.iter().map(|x| x.hij_oneway)));
    let ro_ok = m.ro_ckpt.iter().filter(|x| x.ok).count();
    let nb_ok = m.no_body.iter().filter(|x| x.false_self_frac == 0.0).count();
    let cr_ok = m.cross.iter().filter(|x| x.true_self_frac >= 0.85 && x.wrong_on_dist <= 0.08 && x.end_local_auth >= 0.70).count();
    let (wbt, wbf) = (mean(m.arcade_wb.iter().map(|x| x.rate_2h)), mean(m.arcade_wb_notool.iter().copied()));
    vec![
        GateRow {
            id: "S52_multimodal_2d_stream".into(),
            pass: mm_ok >= 11 && mm_n == 12 && mm_a == 12,
            detail: format!("{mm_ok}/12 (null={mm_n}/12, conj_abl={mm_a}/12) | 2D_body={:.2} set={:.2} lag3={:.2} occam_mx={:.4} | xor={:.2} eq={:.2} wrong_mx={:.4} dist_mx={:.4}",
                mean(m.mm.iter().map(|x| f64::from(x.body_auth))), mean(m.mm.iter().map(|x| f64::from(x.set_auth))), mean(m.mm.iter().map(|x| f64::from(x.lag3_auth))),
                m.mm.iter().map(|x| x.occam_max).fold(0.0f32, f32::max), mean(m.mm.iter().map(|x| f64::from(x.xor_auth))), mean(m.mm.iter().map(|x| f64::from(x.eq_auth))),
                m.mm.iter().map(|x| x.wrong_pair_max).fold(0.0f32, f32::max), m.mm.iter().map(|x| x.dist_max).fold(0.0f32, f32::max)),
        },
        GateRow {
            id: "S52_dropout_and_blindfold".into(),
            pass: db_ok >= 11 && db_ph == 12 && kd < kr,
            detail: format!("{db_ok}/12 (phantom_ok={db_ph}/12 mx={:.4}) | drop: body={:.2} live={:.2} | blindfold: set={:.2} tog={:.2} l4={:.2} dist_mx={:.4} k_dis={kd:.1} vs k_rnd={kr:.1} hb={:.2} cut={:.2}({}/12)",
                m.db.iter().map(|x| x.drop_phantom_max).fold(0.0f32, f32::max), mean(m.db.iter().map(|x| f64::from(x.drop_body_auth))), mean(m.db.iter().map(|x| f64::from(x.drop_live_ch_auth))),
                mean(m.db.iter().map(|x| f64::from(x.bf_set))), mean(m.db.iter().map(|x| f64::from(x.bf_tog))), mean(m.db.iter().map(|x| f64::from(x.bf_lag4))),
                m.db.iter().map(|x| x.bf_dist_max).fold(0.0f32, f32::max), mean(m.db.iter().map(|x| f64::from(x.bf_remap_hb))), mean(m.db.iter().map(|x| f64::from(x.bf_cut_post))),
                m.db.iter().filter(|x| x.bf_cut_post < 0.30 && x.bf_cut_ret >= 1).count()),
        },
        GateRow {
            id: "S52_wall2_and_ident_fixed".into(),
            pass: w_ok == 12 && bp_ok == 12 && bd_ok >= 11 && sh_ok >= 11 && bi_ok >= 11 && nu_ok == 12 && (hb < ho || hb <= 0.01),
            detail: format!("ident: weld={w_ok}/12 push={bp_ok}/12 detach={bd_ok}/12(m={:.2}) shift={sh_ok}/12({:.2}->{:.2}) | tool: bidir={bi_ok}/12 vs oneway={ow_ok}/12 null={nu_ok}/12 caps={:.1}/{:.1} hij={hb:.4} vs {ho:.4}",
                mean(m.wall2.iter().map(|x| f64::from(x.birth_detach_auth))), mean(m.wall2.iter().map(|x| f64::from(x.shift_pre))), mean(m.wall2.iter().map(|x| f64::from(x.shift_post))),
                mean(m.wall2.iter().map(|x| f64::from(x.caps))), mean(m.wall2.iter().map(|x| f64::from(x.ow_caps)))),
        },
        GateRow { id: "S52_ro_ckpt_multimodal".into(), pass: ro_ok == 12, detail: format!("{ro_ok}/12 (need 12/12)") },
        GateRow {
            id: "S52_core_reg_pong_parity".into(),
            pass: nb_ok == 12 && cr_ok >= 10 && wbt >= 0.45 && wbt >= wbf - 0.05,
            detail: format!("no_body={nb_ok}/12 (mx={:.4}), cross={cr_ok}/12 ({:.4}), arcade_wb tool=true:{wbt:.4} vs tool=false:{wbf:.4} ({:+.4})",
                m.no_body.iter().map(|x| x.false_self_frac).fold(0.0f64, f64::max), mean(m.cross.iter().map(|x| x.true_self_frac)), wbt - wbf),
        },
    ]
}

fn fmt_probes(m: &ModeStage52) -> Vec<String> {
    vec![format!("S52_cross_modal_xor_wall_probe: max_auth={:.4} (ExpectedWall: XOR(ext_ch(t-1), a_bit(t-2)) needs cross-channel state x action conjunction)",
        m.mm.iter().map(|x| x.cross_modal_xor_max).fold(0.0f32, f32::max))]
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage52 {
    ModeStage52 {
        mode: label.into(),
        mm: pmap(&SEEDS, th, |&s| run_multimodal(s, mode)),
        db: pmap(&SEEDS, th, |&s| run_dropout_blind(s, mode)),
        wall2: pmap(&SEEDS, th, |&s| run_wall2(s, mode)),
        ro_ckpt: pmap(&SEEDS, th, |&s| run_ro_ckpt(s, mode)),
        no_body: pmap(&SEEDS, th, |&s| run_no_body(s, mode)),
        cross: pmap(&SEEDS, th, |&s| run_cross_cfg(s, mode, false)),
        arcade_wb: pmap(&SEEDS, th, |&s| run_arcade_cfg(CourtKind::WallBottom, s, mode, false, false)),
        arcade_wb_notool: pmap(&SEEDS, th, |&s| run_arcade_notool(s, mode)),
    }
}

pub fn run_stage52(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let (sb, ss) = (run_mode(Mode::SpikingBinary, "SpikingBinary", threads), run_mode(Mode::SparseScalar, "SparseScalar", threads));
    let tp = vec![bench_mm_tp(Mode::SpikingBinary, "SpikingBinary"), bench_mm_tp(Mode::SparseScalar, "SparseScalar")];
    let report = Stage52Report {
        prereg_version: "stage5-2-v2-frozen-7b8bffa", prereg_commit: "7b8bffa",
        seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(),
        gates_spiking_binary: eval_gates(&sb), gates_sparse_scalar_ref: eval_gates(&ss),
        probes_spiking: fmt_probes(&sb), probes_scalar: fmt_probes(&ss),
        spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp,
    };
    let (psb, pss) = (report.gates_spiking_binary.iter().filter(|x| x.pass).count(), report.gates_sparse_scalar_ref.iter().filter(|x| x.pass).count());
    println!("=== Stage 5.2 v2 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary ({psb}/{} PASS):", report.gates_spiking_binary.len());
    for g in &report.gates_spiking_binary { println!("  {:<26} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_spiking { println!("  WALL {p}"); }
    println!("[REFERENCE ONLY] Mode::SparseScalar ({pss}/{} PASS):", report.gates_sparse_scalar_ref.len());
    for g in &report.gates_sparse_scalar_ref { println!("  {:<26} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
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
