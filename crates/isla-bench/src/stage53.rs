//! Stage 5.3 frozen confirmatory benchmarks on fresh unseen seeds `6340..=6351` (prereg `657b3c1`):
//! Breaks two next-tier honest capability walls inside the single unified `Agent`:
//! - Wall 3b: event-gated bistable long-horizon working memory (`ContextMemoryZone::with_event_gate` / `wm_event_gated`,
//!   `65`-tick & `160`-tick blank delays vs passive decay ablation, `40+40` mid-switch, `reconnect` isolation);
//! - Wall 4: cross-channel / cross-modal `state(src, t - ls) x action(t - la)` conjunction (`CrossChannelConjZone` /
//!   `use_stream_cross`, `XOR / EQ / noisy XOR`, derived-relay `NOT(ch1(t-1))` Occam silence, closed-loop control, wire-cut,
//!   and real 2D room-half polarity switch `XOR(ax>=8, a_bit)`).
//! - Plus two honest next-tier `ExpectedWall` probes: `S53_distractor_wm_wall_probe` & `S53_3way_ssa_wall_probe`.

use crate::env::arcade::{ArcadeWorld, CourtKind};
use crate::env::{Environment, RETINA_LEN};
use crate::stage36::{ArcadeSeed, CrossSeed, GateRow, NoBodySeed, TpRow, pmap, run_arcade_cfg, run_cross_cfg, run_no_body};
use isla_core::graph::Mode;
use isla_core::percept::PATCH_DIM;
use isla_core::{Agent, CoreConfig, SensoryInput, StepInput};
use serde::Serialize;
use std::time::Instant;

const SEEDS: [u64; 12] = [6340, 6341, 6342, 6343, 6344, 6345, 6346, 6347, 6348, 6349, 6350, 6351];
const CARD4: [(i32, i32); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];
const ANCHOR_PAIRS: [(u16, u16); 4] = [(2, 0), (0, 2), (1, 3), (3, 1)];
const ROOM_CUES: [[(i32, i32); 4]; 5] = [
    [(0, 0), (1, 0), (0, 1), (1, 1)],
    [(12, 0), (13, 0), (14, 0), (15, 0)],
    [(0, 6), (0, 7), (0, 8), (0, 9)],
    [(15, 7), (15, 8), (15, 9), (14, 9)],
    [(6, 0), (7, 0), (8, 0), (7, 1)], // novel T4 distractor for ExpectedWall probe
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape { H, V }
impl Shape {
    fn offsets(self) -> &'static [(i32, i32)] { match self { Self::H => &[(0, 0), (1, 0)], Self::V => &[(0, 0), (0, 1)] } }
    fn contains(self, ox: i32, oy: i32, x: i32, y: i32) -> bool { self.offsets().iter().any(|&(dx, dy)| ox + dx == x && oy + dy == y) }
}

#[inline] fn next_u32(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }
#[inline] fn bern(s: &mut u64, p: f64) -> u8 { u8::from((next_u32(s) as f64) / (u32::MAX as f64 + 1.0) < p) }
#[inline] fn map_dir(action: u16, rot90: bool) -> (i32, i32) { CARD4[(usize::from(action) + usize::from(rot90)) % 4] }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }
fn draw_cue(buf: &mut [u8], w: i32, cells: [(i32, i32); 4]) { for (x, y) in cells { buf[(y * w + x) as usize] = 1; } }
fn draw_shape(buf: &mut [u8], w: i32, s: Shape, ox: i32, oy: i32) { for &(dx, dy) in s.offsets() { buf[((oy + dy) * w + (ox + dx)) as usize] = 1; } }

fn step_ball(b: &mut (i32, i32, i32, i32), w: i32, h: i32, occ: impl Fn(i32, i32) -> bool) {
    let (mut nx, mut ny) = (b.0 + b.2, b.1 + b.3);
    if nx < 0 || nx >= w || occ(nx, b.1) { b.2 = -b.2; nx = b.0 + b.2; }
    if ny < 0 || ny >= h || occ(b.0, ny) { b.3 = -b.3; ny = b.1 + b.3; }
    if nx >= 0 && nx < w && ny >= 0 && ny < h && !occ(nx, ny) { b.0 = nx; b.1 = ny; } else { b.2 = -b.2; b.3 = -b.3; }
}

fn mk_wm_agent(seed: u64, mode: Mode, event_gated: bool) -> Agent {
    let mut cfg = CoreConfig::new(16, 10, 4, seed);
    cfg.base_hold = 1; cfg.graph_mode = mode; cfg.use_wm_zone = true; cfg.wm_event_gated = event_gated;
    Agent::new(cfg).unwrap()
}

fn mk_cross_agent(seed: u64, mode: Mode, stream_ch: u16, use_conj: bool, use_cross: bool) -> Agent {
    let mut cfg = CoreConfig::new(16, 10, 4, seed);
    cfg.base_hold = 1; cfg.graph_mode = mode; cfg.stream_channels = stream_ch;
    cfg.stream_max_lag = 4; cfg.use_stream_conj = use_conj; cfg.use_stream_cross = use_cross;
    Agent::new(cfg).unwrap()
}

fn warmup_motor(ag: &mut Agent, w: i32, h: i32, seed: u64, ticks: usize) {
    let (mut buf, mut rng, mut ax, mut ay, mut pa) = (vec![0u8; (w * h) as usize], seed ^ 0x5300, w / 2, h / 2, None);
    for t in 0..ticks {
        buf.fill(0); buf[(ay * w + ax) as usize] = 1;
        let fr = SensoryInput::new(w as u16, h as u16, &buf);
        if t == 0 { ag.reconnect(fr).unwrap(); }
        let _ = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        let act = (next_u32(&mut rng) % 4) as u16;
        let (dx, dy) = CARD4[usize::from(act)];
        ax = (ax + dx).clamp(0, w - 1); ay = (ay + dy).clamp(0, h - 1); pa = Some(act);
    }
}

fn expose_single(ag: &mut Agent, w: i32, h: i32, cue: [(i32, i32); 4], shape: Shape, tx: i32, ty: i32, util: f32, call_idx: &mut usize) {
    let (a_out, a_back) = ANCHOR_PAIRS[*call_idx % 4];
    *call_idx += 1;
    let (mut buf, mut ax, mut ay, mut pa, mut sidx) = (vec![0u8; (w * h) as usize], 7i32, 5i32, None, 0usize);
    let draw = |b: &mut [u8], ax: i32, ay: i32, si: bool, sc: bool| {
        b.fill(0); if sc { draw_cue(b, w, cue); } if si { draw_shape(b, w, shape, tx, ty); } b[(ay * w + ax) as usize] = 1;
    };
    draw(&mut buf, ax, ay, true, true);
    ag.reconnect(SensoryInput::new(w as u16, h as u16, &buf)).unwrap();
    let mv = |ag: &mut Agent, b: &mut [u8], ax: &mut i32, ay: &mut i32, pa: &mut Option<u16>, act: u16, si: &mut usize| -> bool {
        draw(b, *ax, *ay, true, *si <= 2);
        let _ = ag.step(StepInput { frame: Some(SensoryInput::new(w as u16, h as u16, b)), prev_action: *pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        let (dx, dy) = CARD4[usize::from(act)];
        *ax = (*ax + dx).clamp(0, w - 1); *ay = (*ay + dy).clamp(0, h - 1); *pa = Some(act); *si += 1;
        shape.contains(tx, ty, *ax, *ay)
    };
    let _ = mv(ag, &mut buf, &mut ax, &mut ay, &mut pa, a_out, &mut sidx);
    let _ = mv(ag, &mut buf, &mut ax, &mut ay, &mut pa, a_back, &mut sidx);
    for _ in 0..24 {
        let act = if ax > tx { 3 } else if ax < tx { 1 } else if ay > ty { 0 } else { 2 };
        if mv(ag, &mut buf, &mut ax, &mut ay, &mut pa, act, &mut sidx) {
            draw(&mut buf, ax, ay, false, sidx <= 2);
            let _ = ag.step(StepInput { frame: Some(SensoryInput::new(w as u16, h as u16, &buf)), prev_action: pa, utility: util, effort: 0.0 }, true).unwrap();
            return;
        }
    }
}

fn eval_delay_trials(ag: &mut Agent, total_delay: usize, cue_at: impl Fn(usize, usize) -> Option<[(i32, i32); 4]>, target_room: impl Fn(usize) -> usize) -> (f64, bool, u32) {
    const W: i32 = 16; const H: i32 = 10; const NTR: usize = 16;
    let (mut ok, mut any_active, mut max_age) = (0u64, false, 0u32);
    for tr in 0..NTR {
        let r_tgt = target_room(tr);
        let (uh, uv) = if r_tgt % 2 == 0 { (1.0f32, -1.0f32) } else { (-1.0, 1.0) };
        let items = if (tr / 4) % 2 == 0 { [(Shape::H, 3, 5, uh), (Shape::V, 11, 5, uv)] } else { [(Shape::V, 3, 5, uv), (Shape::H, 11, 5, uh)] };
        let mut b = vec![0u8; 160];
        if let Some(c) = cue_at(tr, 0) { draw_cue(&mut b, W, c); }
        b[(5 * W + 7) as usize] = 1;
        ag.reconnect(SensoryInput::new(16, 10, &b)).unwrap();
        let (mut ax, mut ay, mut pa) = (7i32, 5i32, None);
        for t in 0..total_delay {
            b.fill(0);
            if let Some(c) = cue_at(tr, t) { draw_cue(&mut b, W, c); }
            b[(ay * W + ax) as usize] = 1;
            let _ = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: 0.0, effort: 0.0 }, false).unwrap();
            let a = (t % 4) as u16;
            let (dx, dy) = CARD4[usize::from(a)];
            ax = (ax + dx).clamp(5, 9); ay = (ay + dy).clamp(3, 7); pa = Some(a);
        }
        any_active |= ag.wm_zone().is_active();
        max_age = max_age.max(ag.wm_zone().age());
        for _ in 0..48usize {
            b.fill(0);
            for &(s, ox, oy, _) in &items { draw_shape(&mut b, W, s, ox, oy); }
            b[(ay * W + ax) as usize] = 1;
            let (act, _) = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: 0.0, effort: 0.0 }, false).unwrap();
            let (dx, dy) = CARD4[usize::from(act)];
            ax = (ax + dx).clamp(0, W - 1); ay = (ay + dy).clamp(0, H - 1); pa = Some(act);
            if let Some(hit) = items.iter().position(|&(s, ox, oy, _)| s.contains(ox, oy, ax, ay)) {
                if items[hit].3 > 0.0 { ok += 1; }
                break;
            }
        }
    }
    (ok as f64 / NTR as f64, any_active, max_age)
}

// ---------- 1. S53_event_gated_long_wm (+ S53_distractor_wm_wall_probe) ----------
#[derive(Clone, Serialize)]
pub struct LongWmSeed {
    pub seed: u64,
    pub eg_65: f64, pub pas_65: f64, pub pas_65_active: bool,
    pub eg_160: f64, pub pas_160: f64, pub eg_160_age: u32, pub pas_160_active: bool,
    pub mid_switch_40_40: f64, pub reconnect_clean: bool,
    pub distractor_acc: f64, pub distractor_overwrote_wm: bool,
}

fn run_long_wm(seed: u64, mode: Mode) -> LongWmSeed {
    let train_4r = |event_gated: bool| -> Agent {
        let mut ag = mk_wm_agent(seed + 0x5310, mode, event_gated);
        warmup_motor(&mut ag, 16, 10, seed + 0x5310, 280);
        let mut ci = 0usize;
        for r in 0..4usize {
            let (uh, uv) = if r % 2 == 0 { (1.0, -1.0) } else { (-1.0, 1.0) };
            expose_single(&mut ag, 16, 10, ROOM_CUES[r], Shape::H, 2, 5, uh, &mut ci);
            expose_single(&mut ag, 16, 10, ROOM_CUES[r], Shape::V, 12, 5, uv, &mut ci);
        }
        ag
    };
    let (mut eg, mut pas) = (train_4r(true), train_4r(false));
    let (eg_65, _, _) = eval_delay_trials(&mut eg, 67, |tr, t| (t <= 1).then_some(ROOM_CUES[tr % 4]), |tr| tr % 4);
    let (pas_65, pas_65_active, _) = eval_delay_trials(&mut pas, 67, |tr, t| (t <= 1).then_some(ROOM_CUES[tr % 4]), |tr| tr % 4);
    let (eg_160, _, eg_160_age) = eval_delay_trials(&mut eg, 162, |tr, t| (t <= 1).then_some(ROOM_CUES[tr % 4]), |tr| tr % 4);
    let (pas_160, pas_160_active, _) = eval_delay_trials(&mut pas, 162, |tr, t| (t <= 1).then_some(ROOM_CUES[tr % 4]), |tr| tr % 4);
    // (c) 40 blank + overwrite with opposite-valence room + 40 blank -> must follow latest cue!
    let (mid_switch_40_40, _, _) = eval_delay_trials(
        &mut eg, 84,
        |tr, t| if t <= 1 { Some(ROOM_CUES[tr % 4]) } else if t == 42 || t == 43 { Some(ROOM_CUES[(tr + 1) % 4]) } else { None },
        |tr| (tr + 1) % 4,
    );
    // (d) Cross-episode `reconnect()` isolation.
    let mut b = vec![0u8; 160]; draw_cue(&mut b, 16, ROOM_CUES[0]); b[87] = 1;
    eg.reconnect(SensoryInput::new(16, 10, &b)).unwrap();
    let had_cue = eg.wm_zone().active_count() > 0;
    let r0_bits = eg.wm_zone().active_bits();
    b.fill(0); b[87] = 1;
    eg.reconnect(SensoryInput::new(16, 10, &b)).unwrap();
    let reconnect_clean = had_cue && eg.wm_zone().active_count() == 0;

    // Next-tier ExpectedWall probe: 1-tick novel distractor landmark T4 flashed at t=32 during 80-tick blank delay.
    let (distractor_acc, _, _) = eval_delay_trials(
        &mut eg, 82,
        |tr, t| if t <= 1 { Some(ROOM_CUES[tr % 4]) } else if t == 32 { Some(ROOM_CUES[4]) } else { None },
        |tr| tr % 4,
    );
    b.fill(0); draw_cue(&mut b, 16, ROOM_CUES[0]); b[87] = 1;
    eg.reconnect(SensoryInput::new(16, 10, &b)).unwrap();
    b.fill(0); draw_cue(&mut b, 16, ROOM_CUES[4]); b[87] = 1;
    let _ = eg.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: 0.0, effort: 0.0 }, false).unwrap();
    let distractor_overwrote_wm = eg.wm_zone().active_bits() != r0_bits && eg.wm_zone().is_active();
    LongWmSeed { seed, eg_65, pas_65, pas_65_active, eg_160, pas_160, eg_160_age, pas_160_active, mid_switch_40_40, reconnect_clean, distractor_acc, distractor_overwrote_wm }
}

// ---------- 2. S53_cross_channel_state_action (+ S53_3way_ssa_wall_probe) ----------
#[derive(Clone, Serialize)]
pub struct CrossChSeed {
    pub seed: u64, pub body_auth: f32,
    pub ch1_best: (usize, usize, usize), pub ch1_auth: f32,
    pub ch2_best: (usize, usize, usize), pub ch2_auth: f32,
    pub ch3_best: (usize, usize, usize), pub ch3_auth: f32,
    pub ch4_best: (usize, usize, usize), pub ch4_2h_mean: f64,
    pub wrong_triple_max: f32,
    pub occam_derived_ch5: f32, pub occam_relay_ch6: f32, pub occam_act_ch7: f32, pub single_act_ch7: f32,
    pub dist_max: f32, pub abl_nocross_max: f32,
    pub null_body_max: f32, pub null_stream_max: f32,
    pub ctrl_rate: f64, pub rand_rate: f64, pub cut_pre: f32, pub cut_post: f32, pub cut_ret: u64,
    pub xor3_ssa_wall_max: f32,
}

fn run_cross_ch(seed: u64, mode: Mode) -> CrossChSeed {
    const W: i32 = 16; const H: i32 = 10; const T_TRAIN: usize = 2_400;
    let rot90 = seed % 2 == 1;
    let run_arm = |use_cross: bool| -> (Agent, f64, u8, [Option<u16>; 4], u64, i32, i32, (i32, i32, i32, i32)) {
        let mut ag = mk_cross_agent(seed + 0x5320, mode, 11, true, use_cross);
        let (mut b, mut rng, mut ax, mut ay, mut ah) = (vec![0u8; 160], seed ^ 0x5320, 7i32, 5i32, [None::<u16>; 4]);
        let (mut r0_1, mut r0_2, mut r9_1, mut p_ch1, mut ch4_sum) = (0u8, 0u8, 0u8, 0u8, 0.0f64);
        let mut ball = (2i32, 2i32, 1i32, 1i32);
        b[(ay * W + ax) as usize] = 1; b[(ball.1 * W + ball.0) as usize] = 1;
        ag.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&[0u8; 11])).unwrap();
        for t in 1..=T_TRAIN {
            let bit = |i: usize| ah[i].map_or(0u8, |a| (a & 1) as u8);
            let (r0, r9) = (bern(&mut rng, 0.50), bern(&mut rng, 0.50));
            let c1 = if ah[1].is_some() { r0_1 ^ bit(1) } else { 0 };
            let c2 = if t >= 2 && ah[0].is_some() { u8::from(r0_2 == bit(0)) } else { 0 };
            let c3 = if ah[0].is_some() { r0_1 ^ bit(0) } else { 0 };
            let c4 = if ah[1].is_some() { r0_1 ^ bit(1) ^ bern(&mut rng, 0.10) } else { 0 };
            let c5 = 1 - p_ch1; // derived relay NOT(ch1(t-1)) -> Occam-silent!
            let c6 = r9_1;      // pure relay ch9(t-1) -> Occam-silent!
            let c7 = u8::from(ah[1] == Some(1));
            let c8 = u8::from(t % 4 == 0);
            let c10 = if ah[0].is_some() { r0_1 ^ r9_1 ^ bit(0) } else { 0 }; // 3-way SSA ExpectedWall probe
            let obs = [r0, c1, c2, c3, c4, c5, c6, c7, c8, r9, c10];
            r0_2 = r0_1; r0_1 = r0; r9_1 = r9; p_ch1 = c1;
            b.fill(0); b[(ay * W + ax) as usize] = 1; b[(ball.1 * W + ball.0) as usize] = 1;
            let _ = ag.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: ah[0], utility: 0.0, effort: 0.0 }, Some(&obs), true).unwrap();
            if use_cross && t > T_TRAIN / 2 { ch4_sum += f64::from(ag.stream_cross().unwrap().cross_gate(4, 0, 1, 2).unwrap().authority()); }
            let act = (next_u32(&mut rng) % 4) as u16;
            let (dx, dy) = map_dir(act, rot90);
            let (nx, ny) = ((ax + dx).clamp(0, W - 1), (ay + dy).clamp(0, H - 1));
            if (nx, ny) != (ball.0, ball.1) { ax = nx; ay = ny; }
            step_ball(&mut ball, W, H, |x, y| (x, y) == (ax, ay));
            ah.rotate_right(1); ah[0] = Some(act);
        }
        (ag, ch4_sum / (T_TRAIN / 2) as f64, r0_1, ah, rng, ax, ay, ball)
    };
    let (mut ag, ch4_2h_mean, mut r0_1, mut ah, mut rc, mut ax, mut ay, mut ball) = run_arm(true);
    let (ag_abl, ..) = run_arm(false);
    let (st, cz, xc) = (ag.stream().unwrap(), ag.stream_conj().unwrap(), ag.stream_cross().unwrap());
    let bt = |c: usize| xc.best_triple(c).map_or(((0, 0, 0), 0.0), |(s, ls, la, a)| ((s, ls, la), a));
    let ((ch1_best, ch1_auth), (ch2_best, ch2_auth), (ch3_best, ch3_auth), (ch4_best, _)) = (bt(1), bt(2), bt(3), bt(4));
    let mut wrong_triple_max = 0.0f32;
    for (ch, tr) in [(1usize, (0usize, 1usize, 2usize)), (2, (0, 2, 1)), (3, (0, 1, 1)), (4, (0, 1, 2))] {
        for s in 0..11 { if s == ch { continue; } for ls in 1..=2 { for la in 1..=4 {
            if (s, ls, la) != tr { wrong_triple_max = wrong_triple_max.max(xc.cross_gate(ch, s, ls, la).unwrap().authority()); }
        } } }
    }
    let (occam_derived_ch5, occam_relay_ch6, occam_act_ch7) = (xc.max_authority(5), xc.max_authority(6), xc.max_authority(7));
    let single_act_ch7 = st.gate(7, 2).unwrap().authority();
    let dist_max = [0usize, 8, 9].into_iter().map(|c| st.max_authority(c).max(cz.max_authority(c)).max(xc.max_authority(c))).fold(0.0f32, f32::max);
    let xor3_ssa_wall_max = st.max_authority(10).max(cz.max_authority(10)).max(xc.max_authority(10));
    let body_auth = ag.agency().local_gate.authority();
    let (sa, ca) = (ag_abl.stream().unwrap(), ag_abl.stream_conj().unwrap());
    let abl_nocross_max = [1usize, 2, 3].into_iter().map(|c| sa.max_authority(c).max(ca.max_authority(c))).fold(0.0f32, f32::max);

    // Closed-loop conditional control of ch3 = XOR(ch0(t-1), a_bit(t-1)) via read-only `query_cross` (300 ticks, eps=0.10).
    let (us, uls) = if ch3_best.2 == 1 && ch3_best.1 >= 1 { (ch3_best.0, ch3_best.1) } else { (0, 1) };
    let (mut b, mut on_ag, mut on_rn, mut r_prev_a) = (vec![0u8; 160], 0u64, 0u64, ah[0]);
    for t in 1..=300usize {
        let r0 = bern(&mut rc, 0.50);
        let y_ag = ah[0].map_or(0, |a| r0_1 ^ (a & 1) as u8);
        let y_rn = r_prev_a.map_or(0, |a| r0_1 ^ (a & 1) as u8);
        if t > 10 { on_ag += u64::from(y_ag); on_rn += u64::from(y_rn); }
        let mut o = [0u8; 11]; o[0] = r0; o[3] = y_ag; o[8] = u8::from(t % 4 == 0);
        r0_1 = r0;
        b.fill(0); b[(ay * W + ax) as usize] = 1; b[(ball.1 * W + ball.0) as usize] = 1;
        let _ = ag.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: ah[0], utility: 0.0, effort: 0.0 }, Some(&o), true).unwrap();
        let a_ag = if bern(&mut rc, 0.10) == 1 { (next_u32(&mut rc) % 4) as u16 } else {
            let x = ag.stream_cross().unwrap();
            (0..4u16).max_by(|&a, &c| x.query_cross(3, us, uls, a).unwrap().total_cmp(&x.query_cross(3, us, uls, c).unwrap())).unwrap()
        };
        let a_rn = (next_u32(&mut rc) % 4) as u16;
        let (dx, dy) = map_dir(a_ag, rot90); let (nx, ny) = ((ax + dx).clamp(0, W - 1), (ay + dy).clamp(0, H - 1));
        if (nx, ny) != (ball.0, ball.1) { ax = nx; ay = ny; }
        step_ball(&mut ball, W, H, |x, y| (x, y) == (ax, ay));
        ah.rotate_right(1); ah[0] = Some(a_ag); r_prev_a = Some(a_rn);
    }
    // Greedy wire-cut retraction on ch3 (400 ticks stuck at 0 while ch0 stays iid rand50).
    let (cut_pre, pre_ret) = { let g = ag.stream_cross().unwrap().cross_gate(3, 0, 1, 1).unwrap(); (g.authority(), g.retractions) };
    for _ in 0..400usize {
        let mut o = [0u8; 11]; o[0] = bern(&mut rc, 0.50);
        b.fill(0); b[(ay * W + ax) as usize] = 1; b[(ball.1 * W + ball.0) as usize] = 1;
        let _ = ag.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: ah[0], utility: 0.0, effort: 0.0 }, Some(&o), true).unwrap();
        let a_ag = if bern(&mut rc, 0.10) == 1 { (next_u32(&mut rc) % 4) as u16 } else {
            let x = ag.stream_cross().unwrap();
            (0..4u16).max_by(|&a, &c| x.query_cross(3, us, uls, a).unwrap().total_cmp(&x.query_cross(3, us, uls, c).unwrap())).unwrap()
        };
        ah.rotate_right(1); ah[0] = Some(a_ag);
    }
    let gc = ag.stream_cross().unwrap().cross_gate(3, 0, 1, 1).unwrap();
    let (cut_post, cut_ret) = (gc.authority(), gc.retractions.saturating_sub(pre_ret));

    // Separate 8-channel joint zero-control null world (1,600 ticks).
    let mut agn = mk_cross_agent(seed + 0x5322, mode, 8, true, true);
    let (mut rn, mut bl, mut pr, mut pr2, mut nb_mx, mut ns_mx, mut pa) = (seed ^ 0x5322, (3i32, 4i32, 1i32, 1i32), 0u8, 0u8, 0.0f32, 0.0f32, None);
    b.fill(0); b[(bl.1 * W + bl.0) as usize] = 1;
    agn.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&[0u8; 8])).unwrap();
    for t in 1..=1_600usize {
        let r50 = bern(&mut rn, 0.50);
        let o = [u8::from(t % 2 == 0), u8::from(t % 3 == 0), u8::from(t % 4 == 0), bern(&mut rn, 0.10), bern(&mut rn, 0.25), r50, pr, 1 - pr2];
        pr2 = pr; pr = r50; b.fill(0); b[(bl.1 * W + bl.0) as usize] = 1;
        let _ = agn.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: 0.0, effort: 0.0 }, Some(&o), true).unwrap();
        nb_mx = nb_mx.max(agn.agency().local_gate.authority());
        ns_mx = ns_mx.max(agn.stream_max_auth());
        step_ball(&mut bl, W, H, |_, _| false);
        pa = Some((next_u32(&mut rn) % 4) as u16);
    }
    CrossChSeed {
        seed, body_auth, ch1_best, ch1_auth, ch2_best, ch2_auth, ch3_best, ch3_auth, ch4_best, ch4_2h_mean,
        wrong_triple_max, occam_derived_ch5, occam_relay_ch6, occam_act_ch7, single_act_ch7, dist_max,
        abl_nocross_max, null_body_max: nb_mx, null_stream_max: ns_mx,
        ctrl_rate: on_ag as f64 / 290.0, rand_rate: on_rn as f64 / 290.0, cut_pre, cut_post, cut_ret, xor3_ssa_wall_max,
    }
}

// ---------- 3. S53_2d_coupled_cross_modal (real 2D room-half XOR(ax>=8, a_bit)) ----------
#[derive(Clone, Serialize)]
pub struct Coupled2DSeed {
    pub seed: u64, pub body_auth: f32,
    pub ch1_best: (usize, usize, usize), pub ch1_auth: f32, pub noise_max: f32,
    pub crossings: u32, pub ctrl_rate: f64, pub rand_rate: f64, pub left_ticks: u32, pub right_ticks: u32,
}

fn run_coupled_2d(seed: u64, mode: Mode) -> Coupled2DSeed {
    const W: i32 = 16; const H: i32 = 10;
    let rot90 = seed % 2 == 1;
    let mut ag = mk_cross_agent(seed + 0x5330, mode, 4, true, true);
    let (mut b, mut rng, mut ax, mut ay, mut pa, mut crossings) = (vec![0u8; 160], seed ^ 0x5330, 7i32, 5i32, None::<u16>, 0u32);
    let mut prev_half = u8::from(ax >= 8);
    b[(ay * W + ax) as usize] = 1;
    ag.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&[prev_half, 0, 0, 0])).unwrap();
    for t in 1..=2_200usize {
        let half = u8::from(ax >= 8);
        if half != prev_half { crossings += 1; }
        let ch1 = pa.map_or(0, |a| prev_half ^ (a & 1) as u8);
        let obs = [half, ch1, bern(&mut rng, 0.50), u8::from(t % 4 == 0)];
        prev_half = half;
        b.fill(0); b[(ay * W + ax) as usize] = 1;
        let _ = ag.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: 0.0, effort: 0.0 }, Some(&obs), true).unwrap();
        let act = (next_u32(&mut rng) % 4) as u16;
        let (dx, dy) = map_dir(act, rot90);
        ax = (ax + dx).clamp(0, W - 1); ay = (ay + dy).clamp(0, H - 1); pa = Some(act);
    }
    let body_auth = ag.agency().local_gate.authority();
    let (st, cz, xc) = (ag.stream().unwrap(), ag.stream_conj().unwrap(), ag.stream_cross().unwrap());
    let (ch1_best, ch1_auth) = xc.best_triple(1).map_or(((0, 0, 0), 0.0), |(s, ls, la, a)| ((s, ls, la), a));
    let noise_max = [2usize, 3].into_iter().map(|c| st.max_authority(c).max(cz.max_authority(c)).max(xc.max_authority(c))).fold(0.0f32, f32::max);
    let (us, uls) = if ch1_best.2 == 1 && ch1_best.1 >= 1 { (ch1_best.0, ch1_best.1) } else { (0, 1) };

    // 300-tick closed-loop control across 4 x 75-tick alternating left/right starts (so BOTH halves & boundary crossings are verified).
    let (mut on_ag, mut on_rn, mut scored, mut left_t, mut right_t) = (0u64, 0u64, 0u64, 0u32, 0u32);
    for blk in 0..4usize {
        ax = if blk % 2 == 0 { 5 } else { 10 }; ay = 5;
        prev_half = u8::from(ax >= 8);
        b.fill(0); b[(ay * W + ax) as usize] = 1;
        ag.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&[prev_half, 0, 0, 0])).unwrap();
        let (mut cur_pa, mut rnd_pa) = (None::<u16>, None::<u16>);
        for k in 0..75usize {
            let half = u8::from(ax >= 8);
            let y_ag = cur_pa.map_or(0, |a| prev_half ^ (a & 1) as u8);
            let y_rn = rnd_pa.map_or(0, |a| prev_half ^ (a & 1) as u8);
            if k > 0 {
                scored += 1; on_ag += u64::from(y_ag); on_rn += u64::from(y_rn);
                if prev_half == 0 { left_t += 1; } else { right_t += 1; }
            }
            let obs = [half, y_ag, bern(&mut rng, 0.50), u8::from(k % 4 == 0)];
            prev_half = half;
            b.fill(0); b[(ay * W + ax) as usize] = 1;
            let _ = ag.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: cur_pa, utility: 0.0, effort: 0.0 }, Some(&obs), false).unwrap();
            let a_ag = if bern(&mut rng, 0.10) == 1 { (next_u32(&mut rng) % 4) as u16 } else {
                let x = ag.stream_cross().unwrap();
                let qs: [f32; 4] = std::array::from_fn(|a| x.query_cross(1, us, uls, a as u16).unwrap());
                let mx = qs.into_iter().fold(f32::NEG_INFINITY, f32::max);
                let tied: Vec<u16> = (0..4u16).filter(|&a| qs[usize::from(a)] >= mx - 0.05).collect();
                tied[(next_u32(&mut rng) as usize) % tied.len()]
            };
            let a_rn = (next_u32(&mut rng) % 4) as u16;
            let (dx, dy) = map_dir(a_ag, rot90);
            ax = (ax + dx).clamp(0, W - 1); ay = (ay + dy).clamp(0, H - 1);
            cur_pa = Some(a_ag); rnd_pa = Some(a_rn);
        }
    }
    Coupled2DSeed {
        seed, body_auth, ch1_best, ch1_auth, noise_max, crossings,
        ctrl_rate: on_ag as f64 / scored as f64, rand_rate: on_rn as f64 / scored as f64,
        left_ticks: left_t, right_ticks: right_t,
    }
}

// ---------- 4. S53_ro_ckpt_all_zones (all 8 zones ON simultaneously) ----------
#[derive(Clone, Serialize)]
pub struct RoCkpt53Seed { pub seed: u64, pub ok: bool, pub detail: String }

fn run_ro_ckpt(seed: u64, mode: Mode) -> RoCkpt53Seed {
    let mut a = mk_cross_agent(seed + 0x5340, mode, 6, true, true);
    let mut b = vec![0u8; 160]; b[0] = 1; b[1] = 1; b[16] = 1; b[17] = 1; b[82] = 1; b[84] = 1;
    a.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&[0, 1, 0, 1, 0, 1])).unwrap();
    let s0 = a.save_bytes().unwrap();
    if a.step_multimodal(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 }, Some(&[0, 1]), true).is_ok()
        || a.step_multimodal(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 }, Some(&[0, 2, 0, 0, 0, 0]), true).is_ok()
        || a.save_bytes().unwrap() != s0 { return RoCkpt53Seed { seed, ok: false, detail: "invalid stream mutated".into() }; }
    for t in 0..10u8 {
        b.fill(0); b[82 + usize::from(t & 1)] = 1; b[86] = 1;
        let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: 0.0, effort: 0.0 }, Some(&[t & 1, 0, 1, 0, t & 1, 1]), true).unwrap();
    }
    if (a.agency().action_updates, a.tool().action_updates(), a.stream().unwrap().action_updates(), a.stream_conj().unwrap().action_updates(), a.stream_cross().unwrap().action_updates()) != (0, 0, 0, 0, 0) {
        return RoCkpt53Seed { seed, ok: false, detail: "updated on prev_action=None".into() };
    }
    for t in 0..72usize {
        b.fill(0); if t < 2 { b[0] = 1; b[1] = 1; b[16] = 1; b[17] = 1; } b[80 + (t % 12)] = 1; b[94] = 1;
        let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: Some((t % 4) as u16), utility: 0.0, effort: 0.05 }, Some(&[u8::from(t % 4 == 0), u8::from(t & 1 == 0), 0, 1, 0, 1]), true).unwrap();
    }
    if !a.wm_zone().is_active() || a.wm_zone().age() < 65 {
        return RoCkpt53Seed { seed, ok: false, detail: format!("event_gated wm inactive age={}", a.wm_zone().age()) };
    }
    let snap = a.save_bytes().unwrap();
    let mut patch = [0u8; PATCH_DIM]; patch[0] = 1; patch[1] = 1;
    let k = a.current_episode_key(&patch);
    for c in 0..4u16 {
        let _ = (a.query(c).unwrap(), a.query_disagreement(c).unwrap(), a.query_stream_disagreement(c).unwrap(), a.tool().query_push(c).unwrap());
        let _ = (a.stream().unwrap().query_channel(0, 1, c).unwrap(), a.stream_conj().unwrap().query_conj(0, 1, 4, c).unwrap());
        let _ = (a.stream_cross().unwrap().query_cross(1, 0, 1, c).unwrap(), a.stream_cross().unwrap().query_cross(1, 0, 2, c).unwrap());
    }
    let _ = (a.query_episode(&k), a.wm_zone().spikes(), a.stream_max_auth());
    if a.save_bytes().unwrap() != snap { return RoCkpt53Seed { seed, ok: false, detail: "query mutated".into() }; }
    let mut a2 = Agent::load_bytes(&snap).unwrap();
    for t in 0..36usize {
        b.fill(0); b[80 + ((t + 3) % 13)] = 1; b[94] = 1;
        let svec = [u8::from(t % 4 == 0), u8::from(t % 3 == 0), 1, 0, 1, 0];
        if t == 24 { a.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&svec)).unwrap(); a2.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&svec)).unwrap(); continue; }
        let (fr, so) = match t { 8..=10 => (None, Some(&svec[..])), 14..=16 => (Some(SensoryInput::new(16, 10, &b)), None), 20 => (None, None), _ => (Some(SensoryInput::new(16, 10, &b)), Some(&svec[..])) };
        let inp = StepInput { frame: fr, prev_action: (t != 21 && t != 25).then_some((t % 4) as u16), utility: 0.0, effort: 0.02 };
        if a.step_multimodal(inp, so, true).unwrap() != a2.step_multimodal(inp, so, true).unwrap() { return RoCkpt53Seed { seed, ok: false, detail: format!("diverged at t={t}") }; }
    }
    if a.save_bytes().unwrap() != a2.save_bytes().unwrap() { return RoCkpt53Seed { seed, ok: false, detail: "final bytes differ".into() }; }
    RoCkpt53Seed { seed, ok: true, detail: "ok".into() }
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

fn bench_cross_tp(mode: Mode, label: &str) -> TpRow {
    const TICKS: usize = 16_384;
    let mut ag = mk_cross_agent(6340, mode, 8, true, true);
    let (mut b, mut o) = (vec![0u8; 160], [0u8; 8]); b[82] = 1;
    ag.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&o)).unwrap();
    let (mut ax, mut pa, t0) = (2usize, None, Instant::now());
    for t in 0..TICKS {
        b.fill(0); b[80 + ax] = 1; o[0] = (t & 1) as u8; o[1] = ((t >> 1) & 1) as u8;
        let (a, _) = ag.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: 0.0, effort: 0.0 }, Some(&o), true).unwrap();
        ax = (ax + 1) % 14; pa = Some(a);
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-9);
    TpRow { mode: label.into(), task: "agent_cross_8ch".into(), ticks: TICKS, ticks_per_sec: TICKS as f64 / dt, us_per_tick: 1e6 * dt / TICKS as f64 }
}

#[derive(Serialize)]
struct ModeStage53 {
    mode: String,
    wm: Vec<LongWmSeed>, cross_ch: Vec<CrossChSeed>, coupled_2d: Vec<Coupled2DSeed>,
    ro_ckpt: Vec<RoCkpt53Seed>, no_body: Vec<NoBodySeed>, cross: Vec<CrossSeed>,
    arcade_wb: Vec<ArcadeSeed>, arcade_wb_notool: Vec<f64>,
}

#[derive(Serialize)]
struct Stage53Report {
    prereg_version: &'static str, prereg_commit: &'static str, seeds: Vec<u64>, elapsed_sec: f64,
    gates_spiking_binary: Vec<GateRow>, gates_sparse_scalar_ref: Vec<GateRow>,
    probes_spiking: Vec<String>, probes_scalar: Vec<String>,
    spiking_binary: ModeStage53, sparse_scalar_ref: ModeStage53, throughput_single_core: Vec<TpRow>,
}

fn eval_gates(m: &ModeStage53) -> Vec<GateRow> {
    let wm_ok = m.wm.iter().filter(|x| x.eg_65 >= 0.85 && x.eg_160 >= 0.85 && x.mid_switch_40_40 >= 0.85).count();
    let wm_rc = m.wm.iter().filter(|x| x.reconnect_clean).count();
    let (m_eg65, m_p65) = (mean(m.wm.iter().map(|x| x.eg_65)), mean(m.wm.iter().map(|x| x.pas_65)));
    let (m_eg160, m_p160) = (mean(m.wm.iter().map(|x| x.eg_160)), mean(m.wm.iter().map(|x| x.pas_160)));

    let cc_ok = m.cross_ch.iter().filter(|x| {
        x.body_auth >= 0.70
            && x.ch1_best == (0, 1, 2) && x.ch1_auth >= 0.70
            && x.ch2_best == (0, 2, 1) && x.ch2_auth >= 0.70
            && x.ch3_best == (0, 1, 1) && x.ch3_auth >= 0.70
            && x.ch4_2h_mean >= 0.55
            && x.wrong_triple_max <= 0.10
            && x.occam_derived_ch5 <= 0.10 && x.occam_relay_ch6 <= 0.10 && x.occam_act_ch7 <= 0.10
            && x.single_act_ch7 >= 0.70 && x.dist_max <= 0.10
            && x.ctrl_rate >= 0.80 && x.cut_post < 0.30 && x.cut_ret >= 1
    }).count();
    let cc_null = m.cross_ch.iter().filter(|x| x.null_body_max <= 0.10 && x.null_stream_max <= 0.10).count();
    let cc_abl = m.cross_ch.iter().filter(|x| x.abl_nocross_max <= 0.10).count();

    let c2_ok = m.coupled_2d.iter().filter(|x| x.body_auth >= 0.70 && x.ch1_best == (0, 1, 1) && x.ch1_auth >= 0.70 && x.noise_max <= 0.10 && x.ctrl_rate >= 0.80).count();
    let ro_ok = m.ro_ckpt.iter().filter(|x| x.ok).count();
    let nb_ok = m.no_body.iter().filter(|x| x.false_self_frac == 0.0).count();
    let cr_ok = m.cross.iter().filter(|x| x.true_self_frac >= 0.85 && x.wrong_on_dist <= 0.08 && x.end_local_auth >= 0.70).count();
    let (wbt, wbf) = (mean(m.arcade_wb.iter().map(|x| x.rate_2h)), mean(m.arcade_wb_notool.iter().copied()));
    let max_diff = m.arcade_wb.iter().zip(&m.arcade_wb_notool).map(|(a, &b)| (a.rate_2h - b).abs()).fold(0.0f64, f64::max);

    vec![
        GateRow {
            id: "S53_event_gated_long_wm".into(),
            pass: wm_ok >= 11 && wm_rc == 12 && m_eg160 >= m_p160 + 0.60,
            detail: format!("{wm_ok}/12 (rc={wm_rc}/12) | 65t: eg={m_eg65:.3} vs pas={m_p65:.3} | 160t: eg={m_eg160:.3} vs pas={m_p160:.3} (delta={:+.3}) | sw40+40={:.3}",
                m_eg160 - m_p160, mean(m.wm.iter().map(|x| x.mid_switch_40_40))),
        },
        GateRow {
            id: "S53_cross_channel_state_action".into(),
            pass: cc_ok >= 11 && cc_null == 12 && cc_abl == 12,
            detail: format!("{cc_ok}/12 (null={cc_null}/12, abl={cc_abl}/12) | body={:.2} c1={:.2} c2={:.2} c3={:.2} c4_2h={:.2} | wrong_mx={:.4} occ(d/r/a)={:.4}/{:.4}/{:.4} st7={:.2} dist_mx={:.4} | ctrl={:.3} vs {:.3} cut={:.2}({}/12)",
                mean(m.cross_ch.iter().map(|x| f64::from(x.body_auth))),
                mean(m.cross_ch.iter().map(|x| f64::from(x.ch1_auth))), mean(m.cross_ch.iter().map(|x| f64::from(x.ch2_auth))),
                mean(m.cross_ch.iter().map(|x| f64::from(x.ch3_auth))), mean(m.cross_ch.iter().map(|x| x.ch4_2h_mean)),
                m.cross_ch.iter().map(|x| x.wrong_triple_max).fold(0.0f32, f32::max),
                m.cross_ch.iter().map(|x| x.occam_derived_ch5).fold(0.0f32, f32::max),
                m.cross_ch.iter().map(|x| x.occam_relay_ch6).fold(0.0f32, f32::max),
                m.cross_ch.iter().map(|x| x.occam_act_ch7).fold(0.0f32, f32::max),
                mean(m.cross_ch.iter().map(|x| f64::from(x.single_act_ch7))),
                m.cross_ch.iter().map(|x| x.dist_max).fold(0.0f32, f32::max),
                mean(m.cross_ch.iter().map(|x| x.ctrl_rate)), mean(m.cross_ch.iter().map(|x| x.rand_rate)),
                mean(m.cross_ch.iter().map(|x| f64::from(x.cut_post))),
                m.cross_ch.iter().filter(|x| x.cut_post < 0.30 && x.cut_ret >= 1).count()),
        },
        GateRow {
            id: "S53_2d_coupled_cross_modal".into(),
            pass: c2_ok >= 11,
            detail: format!("{c2_ok}/12 | body={:.2} ch1={:.2} noise_mx={:.4} xings={:.1} | ctrl={:.3} vs {:.3} (L={:.0}/R={:.0})",
                mean(m.coupled_2d.iter().map(|x| f64::from(x.body_auth))), mean(m.coupled_2d.iter().map(|x| f64::from(x.ch1_auth))),
                m.coupled_2d.iter().map(|x| x.noise_max).fold(0.0f32, f32::max),
                mean(m.coupled_2d.iter().map(|x| f64::from(x.crossings))),
                mean(m.coupled_2d.iter().map(|x| x.ctrl_rate)), mean(m.coupled_2d.iter().map(|x| x.rand_rate)),
                mean(m.coupled_2d.iter().map(|x| f64::from(x.left_ticks))), mean(m.coupled_2d.iter().map(|x| f64::from(x.right_ticks)))),
        },
        GateRow { id: "S53_ro_ckpt_all_zones".into(), pass: ro_ok == 12, detail: format!("{ro_ok}/12 (need 12/12; all 8 zones + 5 action learners)") },
        GateRow {
            id: "S53_core_regression".into(),
            pass: nb_ok == 12 && cr_ok >= 10 && wbt >= 0.45 && wbt >= wbf - 0.05,
            detail: format!("no_body={nb_ok}/12 (mx={:.4}), cross={cr_ok}/12 ({:.4}), arcade_wb tool=true:{wbt:.4} vs tool=false:{wbf:.4} (max_abs_diff={max_diff:.6})",
                m.no_body.iter().map(|x| x.false_self_frac).fold(0.0f64, f64::max), mean(m.cross.iter().map(|x| x.true_self_frac))),
        },
    ]
}

fn fmt_probes(m: &ModeStage53) -> Vec<String> {
    vec![
        format!("S53_distractor_wm_wall_probe: acc={:.3}, wm_overwritten={}/12 (ExpectedWall: bottom-up event-gated WM overwrites on 1-tick novel T4 flash at t=32)",
            mean(m.wm.iter().map(|x| x.distractor_acc)), m.wm.iter().filter(|x| x.distractor_overwrote_wm).count()),
        format!("S53_3way_ssa_wall_probe: max_auth={:.4} (ExpectedWall: 3-way XOR(ext0(t-1), ext1(t-1), a_bit(t-1)) exceeds pairwise CrossChannelConjZone)",
            m.cross_ch.iter().map(|x| x.xor3_ssa_wall_max).fold(0.0f32, f32::max)),
    ]
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage53 {
    ModeStage53 {
        mode: label.into(),
        wm: pmap(&SEEDS, th, |&s| run_long_wm(s, mode)),
        cross_ch: pmap(&SEEDS, th, |&s| run_cross_ch(s, mode)),
        coupled_2d: pmap(&SEEDS, th, |&s| run_coupled_2d(s, mode)),
        ro_ckpt: pmap(&SEEDS, th, |&s| run_ro_ckpt(s, mode)),
        no_body: pmap(&SEEDS, th, |&s| run_no_body(s, mode)),
        cross: pmap(&SEEDS, th, |&s| run_cross_cfg(s, mode, false)),
        arcade_wb: pmap(&SEEDS, th, |&s| run_arcade_cfg(CourtKind::WallBottom, s, mode, false, false)),
        arcade_wb_notool: pmap(&SEEDS, th, |&s| run_arcade_notool(s, mode)),
    }
}

pub fn run_stage53(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let (sb, ss) = (run_mode(Mode::SpikingBinary, "SpikingBinary", threads), run_mode(Mode::SparseScalar, "SparseScalar", threads));
    let tp = vec![bench_cross_tp(Mode::SpikingBinary, "SpikingBinary"), bench_cross_tp(Mode::SparseScalar, "SparseScalar")];
    let report = Stage53Report {
        prereg_version: "stage5-3-frozen-657b3c1", prereg_commit: "657b3c1",
        seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(),
        gates_spiking_binary: eval_gates(&sb), gates_sparse_scalar_ref: eval_gates(&ss),
        probes_spiking: fmt_probes(&sb), probes_scalar: fmt_probes(&ss),
        spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp,
    };
    let (psb, pss) = (report.gates_spiking_binary.iter().filter(|x| x.pass).count(), report.gates_sparse_scalar_ref.iter().filter(|x| x.pass).count());
    println!("=== Stage 5.3 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary ({psb}/{} PASS):", report.gates_spiking_binary.len());
    for g in &report.gates_spiking_binary { println!("  {:<31} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_spiking { println!("  WALL {p}"); }
    println!("[REFERENCE ONLY] Mode::SparseScalar ({pss}/{} PASS):", report.gates_sparse_scalar_ref.len());
    for g in &report.gates_sparse_scalar_ref { println!("  {:<31} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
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
