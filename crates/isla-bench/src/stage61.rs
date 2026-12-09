//! Stage 6.1 v2 frozen confirmatory benchmarks on fresh unseen seeds `6740..=6751` (prereg `6140da3`):
//! 1. Utility-relevance gated working memory + Kamin blocking + prediction-error candidate promotion
//!    (breaks `S53_distractor_wm_wall_probe`, closes 4-choice `160`-tick long WM delta `1.000 vs 0.250`,
//!    plus anti-cheat promotion test when novel `T4` genuinely overrides `R0` without forgetting `R0`).
//! 2. Internal 4-bit 2D -> abstract stream self-bridge (`bridge_2d_to_stream`, zero oracle `ch0 = ax >= 8`!),
//!    feeding `CrossChannelConjZone` + Stage 6.0 `StreamGoalZone` / `query_plan_stream` for zero-label
//!    cross-modal `XOR / EQ` polarity control and 2D-proximity 2-step lock planning.
//! 3. Next-tier honest `ExpectedWall` probes: `S61_familiar_distractor_wm_wall_probe` & `S61_fine_coord_bridge_wall_probe`.

use crate::env::arcade::{ArcadeWorld, CourtKind};
use crate::env::{Environment, RETINA_LEN};
use crate::stage36::{ArcadeSeed, CrossSeed, GateRow, NoBodySeed, TpRow, pmap, run_arcade_cfg, run_cross_cfg, run_no_body};
use isla_core::graph::Mode;
use isla_core::percept::PATCH_DIM;
use isla_core::{Agent, BRIDGE_2D_BITS, CoreConfig, SensoryInput, StepInput};
use serde::Serialize;
use std::time::Instant;

const SEEDS: [u64; 12] = [6740, 6741, 6742, 6743, 6744, 6745, 6746, 6747, 6748, 6749, 6750, 6751];
const CARD4: [(i32, i32); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];
const ANCHOR_PAIRS: [(u16, u16); 4] = [(2, 0), (0, 2), (1, 3), (3, 1)];
const ROOM_CUES: [[(i32, i32); 4]; 5] = [
    [(0, 0), (1, 0), (0, 1), (1, 1)],
    [(12, 0), (13, 0), (14, 0), (15, 0)],
    [(0, 6), (0, 7), (0, 8), (0, 9)],
    [(15, 7), (15, 8), (15, 9), (14, 9)],
    [(6, 0), (7, 0), (8, 0), (7, 1)], // T4 distractor / override cue
];
const ARMS4: [(i32, i32); 4] = [(2, 5), (12, 5), (7, 0), (7, 8)];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape4 { H, V, L3, R3 }
impl Shape4 {
    const ALL: [Self; 4] = [Self::H, Self::V, Self::L3, Self::R3];
    fn offsets(self) -> &'static [(i32, i32)] {
        match self {
            Self::H => &[(0, 0), (1, 0)],
            Self::V => &[(0, 0), (0, 1)],
            Self::L3 => &[(0, 0), (1, 0), (0, 1)],
            Self::R3 => &[(0, 0), (1, 0), (1, 1)],
        }
    }
    fn contains(self, ox: i32, oy: i32, x: i32, y: i32) -> bool { self.offsets().iter().any(|&(dx, dy)| ox + dx == x && oy + dy == y) }
}

#[inline] fn next_u32(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }
#[inline] fn bern(s: &mut u64, p: f64) -> u8 { u8::from((next_u32(s) as f64) / (u32::MAX as f64 + 1.0) < p) }
#[inline] fn map_dir(action: u16, rot90: bool) -> (i32, i32) { CARD4[(usize::from(action) + usize::from(rot90)) % 4] }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }
fn draw_cue(buf: &mut [u8], w: i32, cells: [(i32, i32); 4]) { for (x, y) in cells { buf[(y * w + x) as usize] = 1; } }
fn draw_shape(buf: &mut [u8], w: i32, s: Shape4, ox: i32, oy: i32) { for &(dx, dy) in s.offsets() { buf[((oy + dy) * w + (ox + dx)) as usize] = 1; } }
fn step_ball(b: &mut (i32, i32, i32, i32), w: i32, h: i32, occ: impl Fn(i32, i32) -> bool) {
    let (mut nx, mut ny) = (b.0 + b.2, b.1 + b.3);
    if nx < 0 || nx >= w || occ(nx, b.1) { b.2 = -b.2; nx = b.0 + b.2; }
    if ny < 0 || ny >= h || occ(b.0, ny) { b.3 = -b.3; ny = b.1 + b.3; }
    if nx >= 0 && nx < w && ny >= 0 && ny < h && !occ(nx, ny) { b.0 = nx; b.1 = ny; } else { b.2 = -b.2; b.3 = -b.3; }
}

fn cue_ctx32(cells: [(i32, i32); 4]) -> [u8; 32] {
    let (mut ctx, min_x, min_y) = ([0u8; 32], cells.iter().map(|c| c.0).min().unwrap(), cells.iter().map(|c| c.1).min().unwrap());
    for (x, y) in cells {
        let (gx, gy) = (((x as usize) * 4) / 16, ((y as usize) * 4) / 10);
        ctx[gy * 4 + gx] = 1;
        ctx[16 + ((y - min_y) * 4 + (x - min_x)) as usize] = 1;
    }
    ctx
}

fn mk_wm(seed: u64, mode: Mode, event_gated: bool, rel_gated: bool) -> Agent {
    let mut c = CoreConfig::new(16, 10, 4, seed);
    c.base_hold = 1; c.graph_mode = mode; c.use_wm_zone = true; c.wm_event_gated = event_gated; c.wm_relevance_gated = rel_gated;
    Agent::new(c).unwrap()
}

fn mk_bridge(w: u16, h: u16, seed: u64, mode: Mode, ext_ch: u16, max_lag: u8, bridge: bool, planner: bool, conj: bool) -> Agent {
    let mut c = CoreConfig::new(w, h, 4, seed);
    c.base_hold = 1; c.graph_mode = mode; c.stream_channels = ext_ch; c.stream_max_lag = max_lag;
    c.use_stream_conj = conj; c.use_stream_cross = true; c.use_stream_planner = planner;
    c.stream_plan_depth = 3; c.bridge_2d_to_stream = bridge;
    Agent::new(c).unwrap()
}

fn warmup_motor(ag: &mut Agent, w: i32, h: i32, seed: u64, ticks: usize) {
    let (mut b, mut rng, mut ax, mut ay, mut pa) = (vec![0u8; (w * h) as usize], seed ^ 0x6100, w / 2, h / 2, None);
    for t in 0..ticks {
        b.fill(0); b[(ay * w + ax) as usize] = 1;
        let fr = SensoryInput::new(w as u16, h as u16, &b);
        if t == 0 { ag.reconnect(fr).unwrap(); }
        let _ = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        let a = (next_u32(&mut rng) % 4) as u16; let (dx, dy) = CARD4[usize::from(a)];
        ax = (ax + dx).clamp(0, w - 1); ay = (ay + dy).clamp(0, h - 1); pa = Some(a);
    }
}

fn expose_single(ag: &mut Agent, cue: [(i32, i32); 4], shape: Shape4, tx: i32, ty: i32, util: f32, ci: &mut usize) {
    let (a_out, a_back) = ANCHOR_PAIRS[*ci % 4]; *ci += 1;
    let (mut b, mut ax, mut ay, mut pa, mut si) = (vec![0u8; 160], 7i32, 5i32, None, 0usize);
    let draw = |b: &mut [u8], ax: i32, ay: i32, show_i: bool, show_c: bool| {
        b.fill(0); if show_c { draw_cue(b, 16, cue); } if show_i { draw_shape(b, 16, shape, tx, ty); } b[(ay * 16 + ax) as usize] = 1;
    };
    draw(&mut b, ax, ay, true, true); ag.reconnect(SensoryInput::new(16, 10, &b)).unwrap();
    let mv = |ag: &mut Agent, b: &mut [u8], ax: &mut i32, ay: &mut i32, pa: &mut Option<u16>, act: u16, si: &mut usize| -> bool {
        draw(b, *ax, *ay, true, *si <= 2);
        let _ = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, b)), prev_action: *pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        let (dx, dy) = CARD4[usize::from(act)]; *ax = (*ax + dx).clamp(0, 15); *ay = (*ay + dy).clamp(0, 9); *pa = Some(act); *si += 1;
        shape.contains(tx, ty, *ax, *ay)
    };
    let _ = mv(ag, &mut b, &mut ax, &mut ay, &mut pa, a_out, &mut si);
    let _ = mv(ag, &mut b, &mut ax, &mut ay, &mut pa, a_back, &mut si);
    for _ in 0..24 {
        let act = if ax > tx { 3 } else if ax < tx { 1 } else if ay > ty { 0 } else { 2 };
        if mv(ag, &mut b, &mut ax, &mut ay, &mut pa, act, &mut si) {
            draw(&mut b, ax, ay, false, si <= 2);
            let _ = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: util, effort: 0.0 }, true).unwrap();
            return;
        }
    }
}

fn eval_4choice(ag: &mut Agent, ntr: usize, delay: usize, learn: bool, cue_at: impl Fn(usize, usize) -> Option<[(i32, i32); 4]>, tgt_room: impl Fn(usize) -> usize) -> f64 {
    let mut ok = 0u64;
    for tr in 0..ntr {
        let (rt, rot) = (tgt_room(tr), (tr / 4) % 4);
        let items: [(Shape4, i32, i32, f32); 4] = std::array::from_fn(|i| {
            let sh = Shape4::ALL[i]; let (ox, oy) = ARMS4[(i + rot) % 4];
            (sh, ox, oy, if i == rt { 1.0 } else { -1.0 })
        });
        let mut b = vec![0u8; 160]; if let Some(c) = cue_at(tr, 0) { draw_cue(&mut b, 16, c); } b[87] = 1;
        ag.reconnect(SensoryInput::new(16, 10, &b)).unwrap();
        let (mut ax, mut ay, mut pa) = (7i32, 5i32, None);
        for t in 0..delay {
            b.fill(0); if let Some(c) = cue_at(tr, t) { draw_cue(&mut b, 16, c); } b[(ay * 16 + ax) as usize] = 1;
            let _ = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: 0.0, effort: 0.0 }, learn).unwrap();
            let a = (t % 4) as u16; let (dx, dy) = CARD4[usize::from(a)];
            ax = (ax + dx).clamp(5, 9); ay = (ay + dy).clamp(3, 7); pa = Some(a);
        }
        for _ in 0..56usize {
            b.fill(0); for &(s, ox, oy, _) in &items { draw_shape(&mut b, 16, s, ox, oy); } b[(ay * 16 + ax) as usize] = 1;
            let (act, _) = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: 0.0, effort: 0.0 }, learn).unwrap();
            let (dx, dy) = CARD4[usize::from(act)]; ax = (ax + dx).clamp(0, 15); ay = (ay + dy).clamp(0, 9); pa = Some(act);
            if let Some(hit) = items.iter().position(|&(s, ox, oy, _)| s.contains(ox, oy, ax, ay)) {
                let u = items[hit].3; if u > 0.0 { ok += 1; }
                b.fill(0); for (j, &(s, ox, oy, _)) in items.iter().enumerate() { if j != hit { draw_shape(&mut b, 16, s, ox, oy); } } b[(ay * 16 + ax) as usize] = 1;
                let _ = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: u, effort: 0.0 }, learn).unwrap();
                break;
            }
        }
    }
    ok as f64 / ntr as f64
}

fn eval_2choice_hv(ag: &mut Agent, ntr: usize, delay: usize, learn: bool, with_t4: bool, h_util: f32, v_util: f32) -> f64 {
    let mut ok = 0u64;
    for tr in 0..ntr {
        let items = if tr % 2 == 0 { [(Shape4::H, 2, 5, h_util), (Shape4::V, 12, 5, v_util)] } else { [(Shape4::V, 2, 5, v_util), (Shape4::H, 12, 5, h_util)] };
        let mut b = vec![0u8; 160]; draw_cue(&mut b, 16, ROOM_CUES[0]); b[87] = 1;
        ag.reconnect(SensoryInput::new(16, 10, &b)).unwrap();
        let (mut ax, mut ay, mut pa) = (7i32, 5i32, None);
        for t in 0..delay {
            b.fill(0);
            if t <= 1 { draw_cue(&mut b, 16, ROOM_CUES[0]); }
            else if with_t4 && (t == 18 || t == 19) { draw_cue(&mut b, 16, ROOM_CUES[4]); }
            b[(ay * 16 + ax) as usize] = 1;
            let _ = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: 0.0, effort: 0.0 }, learn).unwrap();
            let a = (t % 4) as u16; let (dx, dy) = CARD4[usize::from(a)];
            ax = (ax + dx).clamp(5, 9); ay = (ay + dy).clamp(3, 7); pa = Some(a);
        }
        for _ in 0..48usize {
            b.fill(0); for &(s, ox, oy, _) in &items { draw_shape(&mut b, 16, s, ox, oy); } b[(ay * 16 + ax) as usize] = 1;
            let (act, _) = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: 0.0, effort: 0.0 }, learn).unwrap();
            let (dx, dy) = CARD4[usize::from(act)]; ax = (ax + dx).clamp(0, 15); ay = (ay + dy).clamp(0, 9); pa = Some(act);
            if let Some(hit) = items.iter().position(|&(s, ox, oy, _)| s.contains(ox, oy, ax, ay)) {
                let u = items[hit].3; if u > 0.0 { ok += 1; }
                b.fill(0); for (j, &(s, ox, oy, _)) in items.iter().enumerate() { if j != hit { draw_shape(&mut b, 16, s, ox, oy); } } b[(ay * 16 + ax) as usize] = 1;
                let _ = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: u, effort: 0.0 }, learn).unwrap();
                break;
            }
        }
    }
    ok as f64 / ntr as f64
}

// ---------- 1. S61_relevance_gated_wm_4choice (+ familiar distractor ExpectedWall probe) ----------
#[derive(Clone, Serialize)]
pub struct RelWmSeed {
    pub seed: u64,
    pub eg_160: f64, pub pas_160: f64,
    pub dist_gated: f64, pub dist_ungated: f64, pub wm_rejected: u64,
    pub sw_40_40: f64,
    pub kamin_acc: f64, pub kamin_t4_rel: f32, pub kamin_promos: u64,
    pub promo_count: u64, pub promo_t4_rel: f32, pub promo_t4_acc: f64, pub promo_r0_keep: f64,
    pub reconnect_clean: bool,
    pub fam_dist_keep_r0: f64, pub fam_dist_follow_r1: f64,
}

fn run_rel_wm(seed: u64, mode: Mode) -> RelWmSeed {
    let train = |eg: bool, rg: bool| -> Agent {
        let mut a = mk_wm(seed + 0x6110, mode, eg, rg);
        warmup_motor(&mut a, 16, 10, seed + 0x6110, 280);
        let mut ci = 0usize;
        for r in 0..4usize {
            for (si, &sh) in Shape4::ALL.iter().enumerate() {
                let tx = if si < 2 { 2 } else { 12 };
                expose_single(&mut a, ROOM_CUES[r], sh, tx, 5, if si == r { 1.0 } else { -1.0 }, &mut ci);
            }
        }
        a
    };
    let (mut eg, mut pas, mut ung) = (train(true, true), train(false, false), train(true, false));
    let eg_160 = eval_4choice(&mut eg, 16, 162, false, |tr, t| (t <= 1).then_some(ROOM_CUES[tr % 4]), |tr| tr % 4);
    let pas_160 = eval_4choice(&mut pas, 16, 162, false, |tr, t| (t <= 1).then_some(ROOM_CUES[tr % 4]), |tr| tr % 4);
    let rej0 = eg.wm_rejected_writes();
    let dist_cue = |tr: usize, t: usize| if t <= 1 { Some(ROOM_CUES[tr % 4]) } else if t == 25 || t == 40 || t == 55 { Some(ROOM_CUES[4]) } else { None };
    let dist_gated = eval_4choice(&mut eg, 16, 82, false, dist_cue, |tr| tr % 4);
    let wm_rejected = eg.wm_rejected_writes().saturating_sub(rej0);
    let dist_ungated = eval_4choice(&mut ung, 16, 82, false, dist_cue, |tr| tr % 4);
    let sw_40_40 = eval_4choice(&mut eg, 16, 84, false, |tr, t| if t <= 1 { Some(ROOM_CUES[tr % 4]) } else if t == 42 || t == 43 { Some(ROOM_CUES[(tr + 1) % 4]) } else { None }, |tr| (tr + 1) % 4);

    // (d) Kamin blocking: 12 online learn=true trials with irrelevant T4 while room rules stay unchanged.
    let t4_ctx = cue_ctx32(ROOM_CUES[4]);
    let mut k_ag = eg.clone();
    let kamin_acc = eval_4choice(&mut k_ag, 12, 48, true, |tr, t| if t <= 1 { Some(ROOM_CUES[tr % 4]) } else if t == 20 { Some(ROOM_CUES[4]) } else { None }, |tr| tr % 4);
    let (kamin_t4_rel, kamin_promos) = (k_ag.wm_cue_relevance(&t4_ctx), k_ag.wm_promotions());

    // (e) Anti-cheat: novel T4 genuinely overrides R0 (H: +1 -> -1, V: -1 -> +1) during 6 free online trials!
    let mut p_ag = k_ag.clone();
    let _ = eval_2choice_hv(&mut p_ag, 6, 32, true, true, -1.0, 1.0);
    let (promo_count, promo_t4_rel) = (p_ag.wm_promotions(), p_ag.wm_cue_relevance(&t4_ctx));
    let promo_t4_acc = eval_2choice_hv(&mut p_ag, 8, 40, false, true, -1.0, 1.0);
    let promo_r0_keep = eval_2choice_hv(&mut p_ag, 8, 40, false, false, 1.0, -1.0);

    // (f) Cross-episode reconnect isolation.
    let mut b = vec![0u8; 160]; draw_cue(&mut b, 16, ROOM_CUES[0]); b[87] = 1;
    eg.reconnect(SensoryInput::new(16, 10, &b)).unwrap();
    let had = eg.wm_zone().active_count() > 0;
    b.fill(0); b[87] = 1; eg.reconnect(SensoryInput::new(16, 10, &b)).unwrap();
    let reconnect_clean = had && eg.wm_zone().active_count() == 0;

    // Next-tier ExpectedWall probe: familiar relevant distractor R1 flashed for 1 tick during R0 delay.
    let fam_cue = |_: usize, t: usize| if t <= 1 { Some(ROOM_CUES[0]) } else if t == 30 { Some(ROOM_CUES[1]) } else { None };
    let fam_dist_keep_r0 = eval_4choice(&mut eg, 8, 60, false, fam_cue, |_| 0);
    let fam_dist_follow_r1 = eval_4choice(&mut eg, 8, 60, false, fam_cue, |_| 1);
    RelWmSeed { seed, eg_160, pas_160, dist_gated, dist_ungated, wm_rejected, sw_40_40, kamin_acc, kamin_t4_rel, kamin_promos, promo_count, promo_t4_rel, promo_t4_acc, promo_r0_keep, reconnect_clean, fam_dist_keep_r0, fam_dist_follow_r1 }
}

// ---------- 2. S61_2d_bridge_xor_utility_plan (+ fine-coord ExpectedWall probe) ----------
#[derive(Clone, Serialize)]
pub struct BridgeXorSeed {
    pub seed: u64, pub body_auth: f32,
    pub ch0_best: (usize, usize, usize), pub ch0_auth: f32,
    pub ch1_best: (usize, usize, usize), pub ch1_auth: f32,
    pub noise_max: f32, pub goal0_auth: f32, pub wrong_goal_max: f32,
    pub nobridge_xc0: f32, pub abl_ctrl_rate: f64, pub ctrl_rate: f64, pub rand_rate: f64, pub left_t: u32, pub right_t: u32,
    pub fine_band_xc_max: f32, pub fine_band_st_max: f32,
}

fn run_bridge_xor(seed: u64, mode: Mode) -> BridgeXorSeed {
    const W: i32 = 16; const H: i32 = 10; const K: usize = 5; // ch0..3 gate + ch4 center-band probe (NO ax/ay channel!)
    let rot90 = seed % 2 == 1;
    let train = |bridge: bool| -> Agent {
        let mut ag = mk_bridge(16, 10, seed + 0x6120, mode, K as u16, 2, bridge, true, false);
        let (mut b, mut rng, mut ax, mut ay, mut pa) = (vec![0u8; 160], seed ^ 0x6120, 7i32, 5i32, None::<u16>);
        let (mut p_rh, mut p_bh, mut p_band) = (u8::from(ax >= 8), u8::from(ay >= 5), u8::from((4..12).contains(&ax)));
        let mut ball = (2i32, 2i32, 1i32, 1i32);
        b[(ay * W + ax) as usize] = 1; b[(ball.1 * W + ball.0) as usize] = 1;
        ag.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&[0u8; K])).unwrap();
        for t in 1..=2_600usize {
            let (c0, c1, c4) = match pa {
                Some(a) => { let ab = (a & 1) as u8; (p_rh ^ ab, u8::from(p_bh == ab), p_band ^ ab) }
                None => (0, 0, 0),
            };
            let obs = [c0, c1, bern(&mut rng, 0.50), u8::from(t % 4 == 0), c4];
            p_rh = u8::from(ax >= 8); p_bh = u8::from(ay >= 5); p_band = u8::from((4..12).contains(&ax));
            b.fill(0); b[(ay * W + ax) as usize] = 1; b[(ball.1 * W + ball.0) as usize] = 1;
            let _ = ag.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: f32::from(c0), effort: 0.0 }, Some(&obs), true).unwrap();
            let act = (next_u32(&mut rng) % 4) as u16; let (dx, dy) = map_dir(act, rot90);
            let (nx, ny) = ((ax + dx).clamp(0, W - 1), (ay + dy).clamp(0, H - 1));
            if (nx, ny) != (ball.0, ball.1) { ax = nx; ay = ny; }
            step_ball(&mut ball, W, H, |x, y| (x, y) == (ax, ay));
            pa = Some(act);
        }
        ag
    };
    let (mut ag, mut abl) = (train(true), train(false));
    let (body_auth, st, xc, sg) = (ag.agency().local_gate.authority(), ag.stream().unwrap(), ag.stream_cross().unwrap(), ag.stream_goal().unwrap());
    let bt = |c: usize| xc.best_triple(c).map_or(((0, 0, 0), 0.0), |(s, ls, la, a)| ((s, ls, la), a));
    let ((ch0_best, ch0_auth), (ch1_best, ch1_auth)) = (bt(0), bt(1));
    let noise_max = [2usize, 3].into_iter().map(|c| st.max_authority(c).max(xc.max_authority(c))).fold(0.0f32, f32::max);
    let goal0_auth = sg.gate(0).unwrap().authority();
    let wrong_goal_max = (1..(K + BRIDGE_2D_BITS)).map(|c| sg.gate(c).unwrap().authority()).fold(0.0f32, f32::max);
    let (fine_band_xc_max, fine_band_st_max) = (xc.max_authority(4), st.max_authority(4));
    let nobridge_xc0 = abl.stream_cross().unwrap().max_authority(0);

    // Pure utility-driven read-only `query_plan_stream(3)` closed-loop control across 4 x 75-tick alternating left/right starts!
    let eval_ctrl = |a_ref: &mut Agent| -> (f64, f64, u32, u32) {
        let (mut rng, mut b, mut on_ag, mut on_rn, mut scored, mut left_t, mut right_t) = (seed ^ 0x6129, vec![0u8; 160], 0u64, 0u64, 0u64, 0u32, 0u32);
        for blk in 0..4usize {
            let (mut ax, mut ay) = (if blk % 2 == 0 { 5i32 } else { 10i32 }, 5i32);
            let (mut p_rh, mut p_bh, mut pa, mut rpa) = (u8::from(ax >= 8), u8::from(ay >= 5), None::<u16>, None::<u16>);
            b.fill(0); b[(ay * W + ax) as usize] = 1;
            a_ref.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&[0u8; K])).unwrap();
            for k in 0..75usize {
                let (c0, c1) = match pa { Some(a) => (p_rh ^ (a & 1) as u8, u8::from(p_bh == (a & 1) as u8)), None => (0, 0) };
                let y_rn = rpa.map_or(0, |a| p_rh ^ (a & 1) as u8);
                if k >= 4 { scored += 1; on_ag += u64::from(c0); on_rn += u64::from(y_rn); if p_rh == 0 { left_t += 1; } else { right_t += 1; } }
                p_rh = u8::from(ax >= 8); p_bh = u8::from(ay >= 5);
                let obs = [c0, c1, bern(&mut rng, 0.50), u8::from(k % 4 == 0), 0];
                b.fill(0); b[(ay * W + ax) as usize] = 1;
                let _ = a_ref.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: f32::from(c0), effort: 0.0 }, Some(&obs), false).unwrap();
                let act = if k < 2 { (k % 4) as u16 } else if bern(&mut rng, 0.10) == 1 { (next_u32(&mut rng) % 4) as u16 } else if let Some(qs) = a_ref.query_plan_stream_scores(3).unwrap() {
                    let mx = qs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let tied: Vec<u16> = (0..4u16).filter(|&a| qs[usize::from(a)] >= mx - 0.05).collect();
                    tied[(next_u32(&mut rng) as usize) % tied.len()]
                } else { (next_u32(&mut rng) % 4) as u16 };
                let (dx, dy) = map_dir(act, rot90); ax = (ax + dx).clamp(0, W - 1); ay = (ay + dy).clamp(0, H - 1);
                pa = Some(act); rpa = Some((next_u32(&mut rng) % 4) as u16);
            }
        }
        (on_ag as f64 / scored as f64, on_rn as f64 / scored as f64, left_t, right_t)
    };
    let (ctrl_rate, rand_rate, left_t, right_t) = eval_ctrl(&mut ag);
    let (abl_ctrl_rate, ..) = eval_ctrl(&mut abl);
    BridgeXorSeed { seed, body_auth, ch0_best, ch0_auth, ch1_best, ch1_auth, noise_max, goal0_auth, wrong_goal_max, nobridge_xc0, abl_ctrl_rate, ctrl_rate, rand_rate, left_t, right_t, fine_band_xc_max, fine_band_st_max }
}

// ---------- 3. S61_2d_proximity_2step_lock ----------
#[derive(Clone, Serialize)]
pub struct ProxLockSeed {
    pub seed: u64, pub body_auth: f32, pub g_unlock: f32, pub g_chest: f32, pub goal_chest: f32,
    pub rand_max: f32, pub nobridge_ch0_max: f32,
    pub plan_adj_locked: Option<u16>, pub plan_unlocked: Option<u16>, pub plan_far_locked: Option<u16>,
}

fn is_ped(x: i32, y: i32) -> bool { (4..=5).contains(&x) && (3..=4).contains(&y) }
fn is_adj_ped(x: i32, y: i32) -> bool { let dx = if x < 4 { 4 - x } else if x > 5 { x - 5 } else { 0 }; let dy = if y < 3 { 3 - y } else if y > 4 { y - 4 } else { 0 }; dx + dy == 1 }
fn draw_ped(b: &mut [u8], ax: i32, ay: i32) { b.fill(0); for y in 3..=4 { for x in 4..=5 { b[(y * 10 + x) as usize] = 1; } } b[(ay * 10 + ax) as usize] = 1; }

fn run_prox_lock(seed: u64, mode: Mode) -> ProxLockSeed {
    const W: i32 = 10; const H: i32 = 8; const K: usize = 3;
    let rot90 = seed % 2 == 1;
    let train = |bridge: bool| -> Agent {
        let mut ag = mk_bridge(10, 8, seed + 0x6130, mode, K as u16, 2, bridge, true, false);
        let (mut b, mut rng, mut ax, mut ay, mut pa, mut unl, mut was_adj) = (vec![0u8; 80], seed ^ 0x6130, 1i32, 1i32, None::<u16>, 0u8, false);
        draw_ped(&mut b, ax, ay); ag.reconnect_multimodal(Some(SensoryInput::new(10, 8, &b)), Some(&[0; K])).unwrap();
        for _ in 0..2_600usize {
            let chest = u8::from(unl == 1 && pa == Some(2));
            if chest == 1 { unl = 0; } else if was_adj && pa == Some(0) { unl = 1; }
            was_adj = is_adj_ped(ax, ay);
            draw_ped(&mut b, ax, ay);
            let obs = [unl, chest, bern(&mut rng, 0.50)];
            let _ = ag.step_multimodal(StepInput { frame: Some(SensoryInput::new(10, 8, &b)), prev_action: pa, utility: f32::from(chest), effort: 0.0 }, Some(&obs), true).unwrap();
            let act = (next_u32(&mut rng) % 4) as u16; let (dx, dy) = map_dir(act, rot90);
            let (nx, ny) = ((ax + dx).clamp(0, W - 1), (ay + dy).clamp(0, H - 1));
            if !is_ped(nx, ny) { ax = nx; ay = ny; }
            pa = Some(act);
        }
        ag
    };
    let (ag, abl) = (train(true), train(false));
    let (st, xc, sg) = (ag.stream().unwrap(), ag.stream_cross().unwrap(), ag.stream_goal().unwrap());
    let g_unlock = xc.cross_gate(0, K + 3, 1, 1).unwrap().authority();
    let g_chest = xc.cross_gate(1, 0, 1, 1).unwrap().authority();
    let goal_chest = sg.gate(1).unwrap().authority();
    let rand_max = st.max_authority(2).max(xc.max_authority(2));
    let nobridge_ch0_max = abl.stream_cross().unwrap().max_authority(0);

    // Probe pure read-only `query_plan_stream(3)` after 4 real turning motion steps so belief_peak re-anchors without oracle!
    let probe_at = |path: &[(i32, i32)], unl: u8| -> Option<u16> {
        let mut a = ag.clone(); let mut b = vec![0u8; 80];
        draw_ped(&mut b, path[0].0, path[0].1);
        a.reconnect_multimodal(Some(SensoryInput::new(10, 8, &b)), Some(&[unl, 0, 0])).unwrap();
        let mut pa = None;
        for i in 0..path.len() {
            draw_ped(&mut b, path[i].0, path[i].1);
            let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(10, 8, &b)), prev_action: pa, utility: 0.0, effort: 0.0 }, Some(&[unl, 0, 0]), false).unwrap();
            if i + 1 < path.len() {
                let d = (path[i + 1].0 - path[i].0, path[i + 1].1 - path[i].1);
                pa = (0..4u16).find(|&act| map_dir(act, rot90) == d);
            }
        }
        a.query_plan_stream(3).unwrap().map(|(act, _, _)| act)
    };
    let plan_adj_locked = probe_at(&[(0, 2), (1, 2), (1, 3), (2, 3), (3, 3)], 0);
    let plan_unlocked = probe_at(&[(0, 0), (1, 0), (1, 1), (2, 1), (1, 1)], 1);
    let plan_far_locked = probe_at(&[(0, 0), (1, 0), (1, 1), (2, 1), (1, 1)], 0);
    ProxLockSeed { seed, body_auth: ag.agency().local_gate.authority(), g_unlock, g_chest, goal_chest, rand_max, nobridge_ch0_max, plan_adj_locked, plan_unlocked, plan_far_locked }
}

// ---------- 4. S61_ro_ckpt_and_null_bridge ----------
#[derive(Clone, Serialize)]
pub struct RoNull61Seed { pub seed: u64, pub ro_ok: bool, pub detail: String, pub null_body_mx: f32, pub null_ext_mx: f32, pub null_goal_mx: f32 }

fn run_ro_null(seed: u64, mode: Mode) -> RoNull61Seed {
    let mut a = mk_bridge(16, 10, seed + 0x6140, mode, 4, 4, true, true, true);
    let mut b = vec![0u8; 160]; b[0] = 1; b[1] = 1; b[16] = 1; b[17] = 1; b[82] = 1; b[84] = 1;
    a.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&[0, 1, 0, 1])).unwrap();
    let (s0, mut ro_ok, mut detail) = (a.save_bytes().unwrap(), true, "ok".to_string());
    if a.step_multimodal(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 }, Some(&[0; 8]), true).is_ok()
        || a.step_multimodal(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 }, Some(&[0, 2, 0, 0]), true).is_ok()
        || a.save_bytes().unwrap() != s0 { ro_ok = false; detail = "invalid mutated".into(); }
    for t in 0..10u8 {
        b.fill(0); b[82 + usize::from(t & 1)] = 1; b[86] = 1;
        let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: 0.0, effort: 0.1 }, Some(&[t & 1, 0, 1, 0]), true).unwrap();
    }
    if (a.agency().action_updates, a.tool().action_updates(), a.stream().unwrap().action_updates(), a.stream_conj().unwrap().action_updates(), a.stream_cross().unwrap().action_updates(), a.stream_goal().unwrap().action_updates()) != (0, 0, 0, 0, 0, 0) {
        ro_ok = false; detail = "updated on prev_action=None".into();
    }
    for t in 0..40usize {
        b.fill(0); b[80 + (t % 12)] = 1; b[94] = 1;
        let y = u8::from(t % 4 == 0);
        let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: Some((t % 4) as u16), utility: f32::from(y), effort: 0.03 }, Some(&[y, u8::from(t & 1 == 0), 0, 1]), true).unwrap();
    }
    let snap = a.save_bytes().unwrap();
    let mut patch = [0u8; PATCH_DIM]; patch[0] = 1; patch[1] = 1;
    let k = a.current_episode_key(&patch);
    for c in 0..4u16 { let _ = (a.query(c).unwrap(), a.query_disagreement(c).unwrap(), a.query_stream_disagreement(c).unwrap(), a.stream_cross().unwrap().query_cross(0, 4, 1, c).unwrap()); }
    let _ = (a.query_plan_stream(3).unwrap(), a.query_episode(&k), a.wm_cue_relevance(&[0; 32]), a.wm_rejected_writes(), a.wm_promotions(), a.stream_max_auth());
    if a.save_bytes().unwrap() != snap { ro_ok = false; detail = "query mutated".into(); }
    let mut a2 = Agent::load_bytes(&snap).unwrap();
    for t in 0..32usize {
        b.fill(0); b[80 + ((t + 2) % 13)] = 1; b[94] = 1;
        let sv = [u8::from(t % 4 == 0), u8::from(t % 3 == 0), 1, 0];
        if t == 22 { a.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&sv)).unwrap(); a2.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&sv)).unwrap(); continue; }
        let (fr, so) = match t { 6..=8 => (None, Some(&sv[..])), 12..=14 => (Some(SensoryInput::new(16, 10, &b)), None), 18 => (None, None), _ => (Some(SensoryInput::new(16, 10, &b)), Some(&sv[..])) };
        let inp = StepInput { frame: fr, prev_action: (t != 19 && t != 23).then_some((t % 4) as u16), utility: f32::from(sv[0]), effort: 0.02 };
        if a.step_multimodal(inp, so, true).unwrap() != a2.step_multimodal(inp, so, true).unwrap() { ro_ok = false; detail = format!("diverged at t={t}"); break; }
    }
    if ro_ok && a.save_bytes().unwrap() != a2.save_bytes().unwrap() { ro_ok = false; detail = "final bytes differ".into(); }

    // Joint zero-control null world with `bridge_2d_to_stream=true` (autonomous ball + 6 zero-control channels).
    let mut an = mk_bridge(16, 10, seed + 0x6145, mode, 6, 2, true, true, true);
    let (mut rn, mut ball, mut pr, mut pa, mut nb, mut ne, mut ng) = (seed ^ 0x6145, (3i32, 4i32, 1i32, 1i32), 0u8, None, 0.0f32, 0.0f32, 0.0f32);
    b.fill(0); b[(ball.1 * 16 + ball.0) as usize] = 1;
    an.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&[0; 6])).unwrap();
    for t in 1..=1_600usize {
        let r5 = bern(&mut rn, 0.50);
        let o = [u8::from(t % 2 == 0), u8::from(t % 3 == 0), u8::from(t % 4 == 0), bern(&mut rn, 0.25), r5, pr]; pr = r5;
        b.fill(0); b[(ball.1 * 16 + ball.0) as usize] = 1;
        let _ = an.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: 0.0, effort: 0.0 }, Some(&o), true).unwrap();
        nb = nb.max(an.agency().local_gate.authority());
        ne = ne.max(an.stream_max_auth());
        ng = ng.max(an.stream_goal().unwrap().max_authority());
        step_ball(&mut ball, 16, 10, |_, _| false);
        pa = Some((next_u32(&mut rn) % 4) as u16);
    }
    RoNull61Seed { seed, ro_ok, detail, null_body_mx: nb, null_ext_mx: ne, null_goal_mx: ng }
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

fn bench_bridge_tp(mode: Mode, label: &str) -> TpRow {
    const TICKS: usize = 16_384;
    let mut ag = mk_bridge(16, 10, 6740, mode, 4, 2, true, true, false);
    let (mut b, mut o, mut ax, mut pa, t0) = (vec![0u8; 160], [0u8; 4], 2usize, None, Instant::now());
    b[82] = 1; ag.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&o)).unwrap();
    for t in 0..TICKS {
        b.fill(0); b[80 + ax] = 1; o[0] = (t & 1) as u8;
        let (a, _) = ag.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: f32::from(o[0]), effort: 0.0 }, Some(&o), true).unwrap();
        ax = (ax + 1) % 14; pa = Some(a);
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-9);
    TpRow { mode: label.into(), task: "bridge_2d_4ext_4int".into(), ticks: TICKS, ticks_per_sec: TICKS as f64 / dt, us_per_tick: 1e6 * dt / TICKS as f64 }
}

#[derive(Serialize)]
struct ModeStage61 {
    mode: String, wm: Vec<RelWmSeed>, bxor: Vec<BridgeXorSeed>, prox: Vec<ProxLockSeed>, ro_null: Vec<RoNull61Seed>,
    no_body: Vec<NoBodySeed>, cross: Vec<CrossSeed>, arcade_wb: Vec<ArcadeSeed>, arcade_wb_notool: Vec<f64>,
}
#[derive(Serialize)]
struct Stage61Report {
    prereg_version: &'static str, prereg_commit: &'static str, seeds: Vec<u64>, elapsed_sec: f64,
    gates_spiking_binary: Vec<GateRow>, gates_sparse_scalar_ref: Vec<GateRow>,
    probes_spiking: Vec<String>, probes_scalar: Vec<String>,
    spiking_binary: ModeStage61, sparse_scalar_ref: ModeStage61, throughput_single_core: Vec<TpRow>,
}

fn eval_gates(m: &ModeStage61) -> Vec<GateRow> {
    let wm_ok = m.wm.iter().filter(|x| x.eg_160 >= 0.85 && x.dist_gated >= 0.85 && x.wm_rejected > 0 && x.sw_40_40 >= 0.85 && x.kamin_t4_rel < 0.25 && x.kamin_promos == 0 && x.kamin_acc >= 0.85 && x.promo_count >= 1 && x.promo_t4_rel >= 0.25 && x.promo_t4_acc >= 0.85 && x.promo_r0_keep >= 0.85).count();
    let wm_rc = m.wm.iter().filter(|x| x.reconnect_clean).count();
    let (m_e160, m_p160) = (mean(m.wm.iter().map(|x| x.eg_160)), mean(m.wm.iter().map(|x| x.pas_160)));
    let (m_dg, m_du) = (mean(m.wm.iter().map(|x| x.dist_gated)), mean(m.wm.iter().map(|x| x.dist_ungated)));
    let bx_ok = m.bxor.iter().filter(|x| x.body_auth >= 0.70 && x.ch0_best == (5, 1, 1) && x.ch0_auth >= 0.70 && x.ch1_best == (6, 1, 1) && x.ch1_auth >= 0.70 && x.noise_max <= 0.10 && x.goal0_auth >= 0.70 && x.wrong_goal_max <= 0.10 && x.ctrl_rate >= 0.80).count();
    let bx_ab = m.bxor.iter().filter(|x| x.abl_ctrl_rate <= 0.65).count();
    let (m_bc, m_ac) = (mean(m.bxor.iter().map(|x| x.ctrl_rate)), mean(m.bxor.iter().map(|x| x.abl_ctrl_rate)));
    let px_ok = m.prox.iter().filter(|x| x.body_auth >= 0.70 && x.g_unlock >= 0.70 && x.g_chest >= 0.70 && x.goal_chest >= 0.70 && x.rand_max <= 0.10 && x.plan_adj_locked == Some(0) && x.plan_unlocked == Some(2) && x.plan_far_locked.is_none()).count();
    let px_ab = m.prox.iter().filter(|x| x.nobridge_ch0_max <= 0.10).count();
    let ro_ok = m.ro_null.iter().filter(|x| x.ro_ok).count();
    let nu_ok = m.ro_null.iter().filter(|x| x.null_body_mx <= 0.10 && x.null_ext_mx <= 0.10 && x.null_goal_mx == 0.0).count();
    let nb_ok = m.no_body.iter().filter(|x| x.false_self_frac == 0.0).count();
    let cr_ok = m.cross.iter().filter(|x| x.true_self_frac >= 0.85 && x.wrong_on_dist <= 0.08 && x.end_local_auth >= 0.70).count();
    let (wbt, wbf) = (mean(m.arcade_wb.iter().map(|x| x.rate_2h)), mean(m.arcade_wb_notool.iter().copied()));
    let md = m.arcade_wb.iter().zip(&m.arcade_wb_notool).map(|(a, &b)| (a.rate_2h - b).abs()).fold(0.0f64, f64::max);
    vec![
        GateRow { id: "S61_relevance_gated_wm_4choice".into(), pass: wm_ok >= 11 && wm_rc == 12 && m_e160 >= m_p160 + 0.60 && m_dg >= m_du + 0.55, detail: format!("{wm_ok}/12 (rc={wm_rc}/12) | 160t: {m_e160:.3} vs pas={m_p160:.3} [{:+.3}] | T4_dist: {m_dg:.3} vs ung={m_du:.3} [{:+.3}] | sw={:.3} | kamin={:.3}(rel={:.4}) | promo: t4={:.3} r0={:.3}", m_e160 - m_p160, m_dg - m_du, mean(m.wm.iter().map(|x| x.sw_40_40)), mean(m.wm.iter().map(|x| x.kamin_acc)), m.wm.iter().map(|x| x.kamin_t4_rel).fold(0.0f32, f32::max), mean(m.wm.iter().map(|x| x.promo_t4_acc)), mean(m.wm.iter().map(|x| x.promo_r0_keep))) },
        GateRow { id: "S61_2d_bridge_xor_utility_plan".into(), pass: bx_ok >= 11 && bx_ab == 12 && m_bc >= m_ac + 0.35, detail: format!("{bx_ok}/12 (abl_ctrl<=0.65: {bx_ab}/12, abl_xc0_mx={:.4}) | body={:.2} c0={:.2} c1={:.2} g0={:.2} wg_mx={:.4} n_mx={:.4} | ctrl={m_bc:.3} vs nobridge={m_ac:.3} [{:+.3}] rnd={:.3} (L={:.0}/R={:.0})", m.bxor.iter().map(|x| x.nobridge_xc0).fold(0.0f32, f32::max), mean(m.bxor.iter().map(|x| f64::from(x.body_auth))), mean(m.bxor.iter().map(|x| f64::from(x.ch0_auth))), mean(m.bxor.iter().map(|x| f64::from(x.ch1_auth))), mean(m.bxor.iter().map(|x| f64::from(x.goal0_auth))), m.bxor.iter().map(|x| x.wrong_goal_max).fold(0.0f32, f32::max), m.bxor.iter().map(|x| x.noise_max).fold(0.0f32, f32::max), m_bc - m_ac, mean(m.bxor.iter().map(|x| x.rand_rate)), mean(m.bxor.iter().map(|x| f64::from(x.left_t))), mean(m.bxor.iter().map(|x| f64::from(x.right_t)))) },
        GateRow { id: "S61_2d_proximity_2step_lock".into(), pass: px_ok >= 11 && px_ab == 12, detail: format!("{px_ok}/12 (abl={px_ab}/12 mx={:.4}) | body={:.2} unl={:.2} ch={:.2} goal={:.2} r_mx={:.4} | plan(adj=0:{}/12, unl=2:{}/12, far=None:{}/12)", m.prox.iter().map(|x| x.nobridge_ch0_max).fold(0.0f32, f32::max), mean(m.prox.iter().map(|x| f64::from(x.body_auth))), mean(m.prox.iter().map(|x| f64::from(x.g_unlock))), mean(m.prox.iter().map(|x| f64::from(x.g_chest))), mean(m.prox.iter().map(|x| f64::from(x.goal_chest))), m.prox.iter().map(|x| x.rand_max).fold(0.0f32, f32::max), m.prox.iter().filter(|x| x.plan_adj_locked == Some(0)).count(), m.prox.iter().filter(|x| x.plan_unlocked == Some(2)).count(), m.prox.iter().filter(|x| x.plan_far_locked.is_none()).count()) },
        GateRow { id: "S61_ro_ckpt_and_null_bridge".into(), pass: ro_ok == 12 && nu_ok == 12, detail: format!("ro_ckpt={ro_ok}/12 | null={nu_ok}/12 (body_mx={:.4}, ext_mx={:.4}, goal_mx={:.4})", m.ro_null.iter().map(|x| x.null_body_mx).fold(0.0f32, f32::max), m.ro_null.iter().map(|x| x.null_ext_mx).fold(0.0f32, f32::max), m.ro_null.iter().map(|x| x.null_goal_mx).fold(0.0f32, f32::max)) },
        GateRow { id: "S61_core_regression".into(), pass: nb_ok == 12 && cr_ok >= 10 && wbt >= 0.45 && wbt >= wbf - 0.05, detail: format!("no_body={nb_ok}/12 (mx={:.4}), cross={cr_ok}/12 ({:.4}), arcade_wb tool=true:{wbt:.4} vs tool=false:{wbf:.4} (max_abs_diff={md:.6})", m.no_body.iter().map(|x| x.false_self_frac).fold(0.0f64, f64::max), mean(m.cross.iter().map(|x| x.true_self_frac))) },
    ]
}

fn fmt_probes(m: &ModeStage61) -> Vec<String> {
    vec![
        format!("S61_familiar_distractor_wm_wall_probe: keep_r0={:.3}, follow_r1={:.3} (ExpectedWall: familiar utility-relevant cue R1 is accepted as a valid task switch)", mean(m.wm.iter().map(|x| x.fam_dist_keep_r0)), mean(m.wm.iter().map(|x| x.fam_dist_follow_r1))),
        format!("S61_fine_coord_bridge_wall_probe: xc_max={:.4}, st_max={:.4} (ExpectedWall: center-band XOR(4<=ax<12, a_bit) is orthogonal to coarse 4-bit self-bridge)", m.bxor.iter().map(|x| x.fine_band_xc_max).fold(0.0f32, f32::max), m.bxor.iter().map(|x| x.fine_band_st_max).fold(0.0f32, f32::max)),
    ]
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage61 {
    ModeStage61 { mode: label.into(), wm: pmap(&SEEDS, th, |&s| run_rel_wm(s, mode)), bxor: pmap(&SEEDS, th, |&s| run_bridge_xor(s, mode)), prox: pmap(&SEEDS, th, |&s| run_prox_lock(s, mode)), ro_null: pmap(&SEEDS, th, |&s| run_ro_null(s, mode)), no_body: pmap(&SEEDS, th, |&s| run_no_body(s, mode)), cross: pmap(&SEEDS, th, |&s| run_cross_cfg(s, mode, false)), arcade_wb: pmap(&SEEDS, th, |&s| run_arcade_cfg(CourtKind::WallBottom, s, mode, false, false)), arcade_wb_notool: pmap(&SEEDS, th, |&s| run_arcade_notool(s, mode)) }
}

pub fn run_stage61(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let (sb, ss) = (run_mode(Mode::SpikingBinary, "SpikingBinary", threads), run_mode(Mode::SparseScalar, "SparseScalar", threads));
    let tp = vec![bench_bridge_tp(Mode::SpikingBinary, "SpikingBinary"), bench_bridge_tp(Mode::SparseScalar, "SparseScalar")];
    let report = Stage61Report { prereg_version: "stage6-1-v2-frozen-6140da3", prereg_commit: "6140da3", seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(), gates_spiking_binary: eval_gates(&sb), gates_sparse_scalar_ref: eval_gates(&ss), probes_spiking: fmt_probes(&sb), probes_scalar: fmt_probes(&ss), spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp };
    let (psb, pss) = (report.gates_spiking_binary.iter().filter(|x| x.pass).count(), report.gates_sparse_scalar_ref.iter().filter(|x| x.pass).count());
    println!("=== Stage 6.1 v2 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary ({psb}/{} PASS):", report.gates_spiking_binary.len());
    for g in &report.gates_spiking_binary { println!("  {:<32} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_spiking { println!("  WALL {p}"); }
    println!("[REFERENCE ONLY] Mode::SparseScalar ({pss}/{} PASS):", report.gates_sparse_scalar_ref.len());
    for g in &report.gates_sparse_scalar_ref { println!("  {:<32} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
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
