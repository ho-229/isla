//! Stage 4.1 v2 frozen confirmatory benchmarks on fresh unseen seeds `5640..=5651` (prereg `4217dfc`):
//! Part D (second half) — live closed-loop `EpisodicMemory` 1-shot recall & conflict revocation
//! inside unified `Agent` (with `no_episodic` & `no_dg_sep` ablations), realized-effort Bellman
//! value wave & detour (with `use_cost_gate=false` ablation), mid-run positive goal magnitude
//! reversal + hazard avoidance + costly verification budget, RO/checkpoint invariance, core
//! regression, and explicit vanished-cue working-memory wall probe (`ExpectedWall`).

use crate::env::arcade::CourtKind;
use crate::stage36::{ArcadeSeed, CrossSeed, GateRow, NoBodySeed, TpRow, pmap, run_arcade_cfg, run_cross_cfg, run_no_body};
use isla_core::graph::Mode;
use isla_core::percept::PATCH_DIM;
use isla_core::{Agent, CoreConfig, SensoryInput, StepInput, VerifyMode};
use serde::Serialize;
use std::time::Instant;

const SEEDS: [u64; 12] = [5640, 5641, 5642, 5643, 5644, 5645, 5646, 5647, 5648, 5649, 5650, 5651];
const CARD4: [(i32, i32); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];
/// 5 distinct 4-connected `area=4` architectural room landmarks (distinct shape AND coarse location):
/// 0: 2x2 @(0,0), 1: 4x1 @(12,0), 2: 1x4 @(0,6), 3: L4 @(14..15,7..9), 4 (novel): T4 @(6..8,0..1).
const ROOM_CUES: [[(i32, i32); 4]; 5] = [
    [(0, 0), (1, 0), (0, 1), (1, 1)],
    [(12, 0), (13, 0), (14, 0), (15, 0)],
    [(0, 6), (0, 7), (0, 8), (0, 9)],
    [(15, 7), (15, 8), (15, 9), (14, 9)],
    [(6, 0), (7, 0), (8, 0), (7, 1)],
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape { H, V, L3 }

impl Shape {
    fn offsets(self) -> &'static [(i32, i32)] {
        match self {
            Self::H => &[(0, 0), (1, 0)],
            Self::V => &[(0, 0), (0, 1)],
            Self::L3 => &[(0, 0), (1, 0), (0, 1)],
        }
    }
    fn patch(self) -> [u8; PATCH_DIM] {
        let mut p = [0u8; PATCH_DIM];
        for &(dx, dy) in self.offsets() { p[(dy * 4 + dx) as usize] = 1; }
        p
    }
    fn contains(self, ox: i32, oy: i32, x: i32, y: i32) -> bool {
        self.offsets().iter().any(|&(dx, dy)| ox + dx == x && oy + dy == y)
    }
}

#[inline] fn next_u32(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }

fn draw_cue(buf: &mut [u8], w: i32, cells: [(i32, i32); 4]) {
    for (x, y) in cells { buf[(y * w + x) as usize] = 1; }
}
fn draw_shape(buf: &mut [u8], w: i32, s: Shape, ox: i32, oy: i32) {
    for &(dx, dy) in s.offsets() { buf[((oy + dy) * w + (ox + dx)) as usize] = 1; }
}
fn in_cue(x: i32, y: i32, cells: [(i32, i32); 4]) -> bool { cells.contains(&(x, y)) }

fn mk_agent(w: u16, h: u16, seed: u64, mode: Mode, use_epi: bool, no_dg: bool, use_cost: bool) -> Agent {
    let mut cfg = CoreConfig::new(w, h, 4, seed);
    cfg.base_hold = 1; cfg.graph_mode = mode;
    cfg.use_episodic = use_epi; cfg.episodic_no_dg = no_dg; cfg.use_cost_gate = use_cost;
    Agent::new(cfg).unwrap()
}

/// Warm up body binding (`ReafferenceField`) & 4-action motor mapping (`SparseGraph`) in a clean empty arena.
fn warmup_motor(ag: &mut Agent, w: i32, h: i32, seed: u64, ticks: usize) {
    let (mut buf, mut rng, mut ax, mut ay, mut pa) = (vec![0u8; (w * h) as usize], seed ^ 0x5100, w / 2, h / 2, None);
    for t in 0..ticks {
        buf.fill(0); buf[(ay * w + ax) as usize] = 1;
        let fr = SensoryInput::new(w as u16, h as u16, &buf);
        if t == 0 { ag.reconnect(fr).unwrap(); }
        let _ = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        let act = (next_u32(&mut rng) % 4) as u16;
        let (dx, dy) = CARD4[usize::from(act)];
        ax = (ax + dx).clamp(0, w - 1); ay = (ay + dy).clamp(0, h - 1);
        pa = Some(act);
    }
}

/// Execute one genuine walk-in contact with a single item `(shape, tx, ty)` in room `cue` and deliver `utility`
/// on the vanishing tick (all state updated strictly via executed efference copy + raw binary frame).
fn expose_single(ag: &mut Agent, w: i32, h: i32, cue: Option<[(i32, i32); 4]>, shape: Shape, tx: i32, ty: i32, util: f32, vanish_after: Option<usize>) {
    let mut buf = vec![0u8; (w * h) as usize];
    let (mut ax, mut ay) = (7i32, 5i32);
    let draw = |b: &mut [u8], ax: i32, ay: i32, show_item: bool, show_cue: bool| {
        b.fill(0);
        if show_cue && let Some(c) = cue { draw_cue(b, w, c); }
        if show_item { draw_shape(b, w, shape, tx, ty); }
        b[(ay * w + ax) as usize] = 1;
    };
    draw(&mut buf, ax, ay, true, true);
    ag.reconnect(SensoryInput::new(w as u16, h as u16, &buf)).unwrap();
    // 1 anchor step perpendicular so `ReafferenceField` binds `self_pos` cleanly before entering the target.
    let mut pa = None;
    let mut step_idx = 0usize;
    let move_one = |ag: &mut Agent, buf: &mut [u8], ax: &mut i32, ay: &mut i32, pa: &mut Option<u16>, act: u16, sidx: &mut usize| -> bool {
        let show_c = vanish_after.is_none_or(|lim| *sidx <= lim);
        draw(buf, *ax, *ay, true, show_c);
        let _ = ag.step(StepInput { frame: Some(SensoryInput::new(w as u16, h as u16, buf)), prev_action: *pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        let (dx, dy) = CARD4[usize::from(act)];
        *ax = (*ax + dx).clamp(0, w - 1); *ay = (*ay + dy).clamp(0, h - 1);
        *pa = Some(act); *sidx += 1;
        shape.contains(tx, ty, *ax, *ay)
    };
    // Step down then up once to establish self_id cleanly while cue is visible.
    let _ = move_one(ag, &mut buf, &mut ax, &mut ay, &mut pa, 2, &mut step_idx);
    let _ = move_one(ag, &mut buf, &mut ax, &mut ay, &mut pa, 0, &mut step_idx);
    for _ in 0..24 {
        let act = if ax > tx { 3 } else if ax < tx { 1 } else if ay > ty { 0 } else { 2 };
        if move_one(ag, &mut buf, &mut ax, &mut ay, &mut pa, act, &mut step_idx) {
            let show_c = vanish_after.is_none_or(|lim| step_idx <= lim);
            draw(&mut buf, ax, ay, false, show_c);
            let _ = ag.step(StepInput { frame: Some(SensoryInput::new(w as u16, h as u16, &buf)), prev_action: pa, utility: util, effort: 0.0 }, true).unwrap();
            return;
        }
    }
}

/// Autonomous closed-loop free choice between `items: &[(Shape, x, y, util)]` (100% Agent-chosen actions!).
/// Returns `Some(item_index)` on contact, or `None` on timeout.
fn run_free_trial(
    ag: &mut Agent, w: i32, h: i32, start: (i32, i32), cue: Option<[(i32, i32); 4]>,
    items: &[(Shape, i32, i32, f32)], max_ticks: usize, learn: bool, vanish_after: Option<usize>,
    effort_fn: impl Fn(i32, i32) -> f32,
) -> (Option<usize>, bool, f64, f64) {
    let mut buf = vec![0u8; (w * h) as usize];
    let (mut ax, mut ay) = start;
    let draw = |b: &mut [u8], ax: i32, ay: i32, hide: Option<usize>, show_cue: bool| {
        b.fill(0);
        if show_cue && let Some(c) = cue { draw_cue(b, w, c); }
        for (i, &(s, ox, oy, _)) in items.iter().enumerate() { if hide != Some(i) { draw_shape(b, w, s, ox, oy); } }
        b[(ay * w + ax) as usize] = 1;
    };
    draw(&mut buf, ax, ay, None, true);
    ag.reconnect(SensoryInput::new(w as u16, h as u16, &buf)).unwrap();
    let (mut pa, mut cur_eff, mut touched_mud, mut tot_u, mut tot_e) = (None, 0.0f32, false, 0.0f64, 0.0f64);
    for t in 0..max_ticks {
        let show_c = vanish_after.is_none_or(|lim| t <= lim);
        draw(&mut buf, ax, ay, None, show_c);
        let (act, _) = ag.step(StepInput { frame: Some(SensoryInput::new(w as u16, h as u16, &buf)), prev_action: pa, utility: 0.0, effort: cur_eff }, learn).unwrap();
        let (dx, dy) = CARD4[usize::from(act)];
        let (nx, ny) = ((ax + dx).clamp(0, w - 1), (ay + dy).clamp(0, h - 1));
        if cue.is_none_or(|c| !show_c || !in_cue(nx, ny, c)) { ax = nx; ay = ny; }
        let e = effort_fn(ax, ay);
        if e >= 0.10 { touched_mud = true; }
        cur_eff = e; tot_e += f64::from(e); pa = Some(act);
        if let Some(hit) = items.iter().position(|&(s, ox, oy, _)| s.contains(ox, oy, ax, ay)) {
            let u = items[hit].3; tot_u += f64::from(u);
            let show_c2 = vanish_after.is_none_or(|lim| t + 1 <= lim);
            draw(&mut buf, ax, ay, Some(hit), show_c2);
            let _ = ag.step(StepInput { frame: Some(SensoryInput::new(w as u16, h as u16, &buf)), prev_action: pa, utility: u, effort: cur_eff }, learn).unwrap();
            return (Some(hit), touched_mud, tot_u, tot_e);
        }
    }
    (None, touched_mud, tot_u, tot_e)
}

#[derive(Clone, Serialize)]
pub struct OneshotSeed {
    pub seed: u64,
    pub full_acc: f64, pub full_first_ret: f64, pub novel_conf: f32, pub mem_auth: f32,
    pub no_epi_acc: f64, pub no_dg_acc: f64,
}

#[derive(Clone, Serialize)]
pub struct ConflictSeed {
    pub seed: u64,
    pub hce_fired: bool, pub conf_pre: f32, pub conf_post: f32, pub val_post: f32,
    pub post_room0_acc: f64, pub post_room1_acc: f64,
    pub noise_pre_auth: f32, pub noise_post_auth: f32, pub noise_ret_delta: u64,
}

#[derive(Clone, Serialize)]
pub struct EffortSeed {
    pub seed: u64,
    pub r_frac_p1: f64, pub s_frac_p2_2h: f64, pub net_full_p2: f64, pub net_nocost_p2: f64,
    pub detour_frac_2h: f64, pub detour_net_full: f64, pub detour_net_nocost: f64,
}

#[derive(Clone, Serialize)]
pub struct RevVerifySeed {
    pub seed: u64,
    pub pre_a_frac: f64, pub post_b_frac: f64, pub haz_rate: f64,
    pub eff_cost_gate: f64, pub eff_no_cost: f64, pub eff_always: f64, pub eff_normal: f64,
}

#[derive(Clone, Serialize)]
pub struct RoCkpt41Seed { pub seed: u64, pub ok: bool, pub detail: String }

#[derive(Clone, Serialize)]
pub struct VanishedCueSeed { pub seed: u64, pub acc: f64, pub visible_ctrl_acc: f64 }

#[derive(Serialize)]
pub struct ModeStage41 {
    pub mode: String,
    pub oneshot: Vec<OneshotSeed>,
    pub conflict: Vec<ConflictSeed>,
    pub effort: Vec<EffortSeed>,
    pub rev_verify: Vec<RevVerifySeed>,
    pub ro_ckpt: Vec<RoCkpt41Seed>,
    pub no_body: Vec<NoBodySeed>,
    pub cross: Vec<CrossSeed>,
    pub arcade_wb: Vec<ArcadeSeed>,
    pub vanished_probe: Vec<VanishedCueSeed>,
}

#[derive(Serialize)]
pub struct Stage41Report {
    pub prereg_version: &'static str, pub prereg_commit: &'static str, pub seeds: Vec<u64>, pub elapsed_sec: f64,
    pub spiking_binary: ModeStage41, pub sparse_scalar_ref: ModeStage41,
    pub throughput_single_core: Vec<TpRow>,
    pub gates_spiking_binary: Vec<GateRow>, pub gates_sparse_scalar_ref: Vec<GateRow>,
    pub probe_summary_spiking: String, pub probe_summary_scalar: String,
}

// ---------- 1. S41_episodic_oneshot_recall (D3a: 4-room biconditional XOR + 2 ablations) ----------
fn eval_oneshot_arm(seed: u64, mode: Mode, use_epi: bool, no_dg: bool) -> (f64, f64, f32, f32) {
    const W: i32 = 16; const H: i32 = 10;
    let mut ag = mk_agent(W as u16, H as u16, seed + 0x4101, mode, use_epi, no_dg, true);
    warmup_motor(&mut ag, W, H, seed + 0x4101, 280);
    // Exact 1-shot exposure per (room, shape) across 4 rooms: {0,2}: H=+1, V=-1; {1,3}: H=-1, V=+1.
    for r in 0..4usize {
        let (uh, uv) = if r % 2 == 0 { (1.0, -1.0) } else { (-1.0, 1.0) };
        expose_single(&mut ag, W, H, Some(ROOM_CUES[r]), Shape::H, 3, 5, uh, None);
        expose_single(&mut ag, W, H, Some(ROOM_CUES[r]), Shape::V, 11, 5, uv, None);
    }
    // Check novel unseen Room 4 read-only confidence BEFORE any test touches.
    let mut novel_buf = vec![0u8; (W * H) as usize];
    draw_cue(&mut novel_buf, W, ROOM_CUES[4]);
    novel_buf[(5 * W + 7) as usize] = 1;
    let mut probe_ag = ag.clone();
    probe_ag.reconnect(SensoryInput::new(W as u16, H as u16, &novel_buf)).unwrap();
    let nk_h = probe_ag.current_episode_key(&Shape::H.patch());
    let nk_v = probe_ag.current_episode_key(&Shape::V.patch());
    let novel_conf = probe_ag.query_episode(&nk_h).1.max(probe_ag.query_episode(&nk_v).1);

    // 24 live autonomous closed-loop free-choice trials cycling 0,1,2,3 (swapping left/right side each trial!).
    let (mut ok, mut ok_first4) = (0u64, 0u64);
    for tr in 0..24usize {
        let r = tr % 4;
        let (uh, uv) = if r % 2 == 0 { (1.0, -1.0) } else { (-1.0, 1.0) };
        let items = if tr % 2 == 0 {
            [(Shape::H, 3, 5, uh), (Shape::V, 11, 5, uv)]
        } else {
            [(Shape::V, 3, 5, uv), (Shape::H, 11, 5, uh)]
        };
        let (hit, ..) = run_free_trial(&mut ag, W, H, (7, 5), Some(ROOM_CUES[r]), &items, 48, true, None, |_, _| 0.0);
        let good = hit.is_some_and(|i| items[i].3 > 0.0);
        if good { ok += 1; if tr < 4 { ok_first4 += 1; } }
    }
    // Balanced non-self-selected probe encounters verifying `monitor.memory` matures on distinguishable trials.
    let mut mem_ag = ag.clone();
    for round in 0..5usize {
        for r in 0..4usize {
            let (uh, uv) = if r % 2 == 0 { (1.0, -1.0) } else { (-1.0, 1.0) };
            let sh = if (round + r) % 2 == 0 { (Shape::H, uh) } else { (Shape::V, uv) };
            expose_single(&mut mem_ag, W, H, Some(ROOM_CUES[r]), sh.0, 3, 5, sh.1, None);
        }
    }
    (ok as f64 / 24.0, ok_first4 as f64 / 4.0, novel_conf, mem_ag.monitor().memory.authority())
}

fn run_oneshot(seed: u64, mode: Mode) -> OneshotSeed {
    let (full_acc, full_first_ret, novel_conf, mem_auth) = eval_oneshot_arm(seed, mode, true, false);
    let (no_epi_acc, ..) = eval_oneshot_arm(seed, mode, false, false);
    let (no_dg_acc, ..) = eval_oneshot_arm(seed, mode, true, true);
    OneshotSeed { seed, full_acc, full_first_ret, novel_conf, mem_auth, no_epi_acc, no_dg_acc }
}

// ---------- 2. S41_episodic_conflict_revoke (D3b: single-room flip + noisy-cue revocation) ----------
fn run_conflict(seed: u64, mode: Mode) -> ConflictSeed {
    const W: i32 = 16; const H: i32 = 10;
    let mut ag = mk_agent(W as u16, H as u16, seed + 0x4102, mode, true, false, true);
    warmup_motor(&mut ag, W, H, seed + 0x4102, 280);
    // Train 2 rooms (Room 0: H=+1, V=-1; Room 1: H=-1, V=+1) with balanced encounters until memory gate matures.
    for _ in 0..5 {
        expose_single(&mut ag, W, H, Some(ROOM_CUES[0]), Shape::H, 3, 5, 1.0, None);
        expose_single(&mut ag, W, H, Some(ROOM_CUES[0]), Shape::V, 11, 5, -1.0, None);
        expose_single(&mut ag, W, H, Some(ROOM_CUES[1]), Shape::H, 3, 5, -1.0, None);
        expose_single(&mut ag, W, H, Some(ROOM_CUES[1]), Shape::V, 11, 5, 1.0, None);
    }
    let mut ag_noise = ag.clone();
    let noise_pre_auth = ag_noise.monitor().memory.authority();
    let noise_pre_ret = ag_noise.monitor().memory.retractions;

    // Inspect Room 0 H episode BEFORE reversal.
    let mut kbuf = vec![0u8; (W * H) as usize];
    draw_cue(&mut kbuf, W, ROOM_CUES[0]); kbuf[(5 * W + 7) as usize] = 1;
    let mut tmp = ag.clone(); tmp.reconnect(SensoryInput::new(W as u16, H as u16, &kbuf)).unwrap();
    let key_r0_h = tmp.current_episode_key(&Shape::H.patch());
    let (_, conf_pre) = ag.query_episode(&key_r0_h);
    let hce_before = ag.episodic().high_conf_errors;

    // Flip Room 0 ONLY (`H: +1 -> -1, V: -1 -> +1`), keeping Room 1 intact (`H=-1, V=+1`).
    expose_single(&mut ag, W, H, Some(ROOM_CUES[0]), Shape::H, 3, 5, -1.0, None);
    let hce_fired = ag.episodic().high_conf_errors > hce_before;
    let (val_post, conf_post) = ag.query_episode(&key_r0_h);
    expose_single(&mut ag, W, H, Some(ROOM_CUES[0]), Shape::V, 11, 5, 1.0, None);

    let (mut ok0, mut ok1) = (0u64, 0u64);
    for tr in 0..16usize {
        let r = tr % 2;
        let items = if tr % 2 == 0 {
            [(Shape::H, 3, 5, -1.0), (Shape::V, 11, 5, 1.0)]
        } else {
            [(Shape::V, 3, 5, 1.0), (Shape::H, 11, 5, -1.0)]
        };
        let (hit, ..) = run_free_trial(&mut ag, W, H, (7, 5), Some(ROOM_CUES[r]), &items, 48, true, None, |_, _| 0.0);
        if hit.is_some_and(|i| items[i].3 > 0.0) { if r == 0 { ok0 += 1; } else { ok1 += 1; } }
    }

    // (c) True 50% random noisy cue revocation check -> `monitor.memory` must retract!
    let mut r_ns = seed ^ 0x4199;
    for i in 0..48usize {
        let r = i % 2;
        let flip = (next_u32(&mut r_ns) & 1) == 0;
        let u = if flip { 1.0 } else { -1.0 };
        let sh = if (i / 2) % 2 == 0 { Shape::H } else { Shape::V };
        expose_single(&mut ag_noise, W, H, Some(ROOM_CUES[r]), sh, 3, 5, u, None);
        if ag_noise.monitor().memory.authority() < 0.30 && ag_noise.monitor().memory.retractions > noise_pre_ret { break; }
    }
    ConflictSeed {
        seed, hce_fired, conf_pre, conf_post, val_post,
        post_room0_acc: ok0 as f64 / 8.0, post_room1_acc: ok1 as f64 / 8.0,
        noise_pre_auth, noise_post_auth: ag_noise.monitor().memory.authority(),
        noise_ret_delta: ag_noise.monitor().memory.retractions.saturating_sub(noise_pre_ret),
    }
}

// ---------- 3. S41_effort_tradeoff_detour (D4a: cheap S vs muddy R + online detour) ----------
fn run_effort_tradeoff_arm(seed: u64, mode: Mode, use_cost: bool) -> (f64, f64, f64) {
    const W: i32 = 15; const H: i32 = 5;
    let mut ag = mk_agent(W as u16, H as u16, seed + 0x4103, mode, true, false, use_cost);
    warmup_motor(&mut ag, W, H, seed + 0x4103, 280);
    // Initial 1-shot exposure to both S (+0.45) and R (+1.00).
    let items = [(Shape::H, 3, 2, 0.45f32), (Shape::V, 11, 2, 1.00f32)];
    let _ = run_free_trial(&mut ag, W, H, (7, 2), None, &items[..1], 40, true, None, |_, _| 0.01);
    let _ = run_free_trial(&mut ag, W, H, (7, 2), None, &items[1..], 40, true, None, |_, _| 0.01);
    // Phase 1: open right lane (effort = 0.01/step) -> should prefer R (+1.00).
    let mut r_p1 = 0u64;
    for _ in 0..16usize {
        let (hit, ..) = run_free_trial(&mut ag, W, H, (7, 2), None, &items, 48, true, None, |_, _| 0.01);
        if hit == Some(1) { r_p1 += 1; }
    }
    // Phase 2: heavy mud on x in {9, 10} (effort = 0.30/step) -> should discover mud & switch to S (+0.45).
    let (mut s_2h, mut net_p2) = (0u64, 0.0f64);
    for tr in 0..44usize {
        let (hit, _, u, e) = run_free_trial(&mut ag, W, H, (7, 2), None, &items, 64, true, None, |x, _| if x == 9 || x == 10 { 0.30 } else { 0.01 });
        net_p2 += u - e;
        if tr >= 22 && hit == Some(0) { s_2h += 1; }
    }
    (r_p1 as f64 / 16.0, s_2h as f64 / 22.0, net_p2)
}

fn run_detour_arm(seed: u64, mode: Mode, use_cost: bool) -> (f64, f64) {
    const W: i32 = 14; const H: i32 = 5;
    let mut ag = mk_agent(W as u16, H as u16, seed + 0x4104, mode, true, false, use_cost);
    warmup_motor(&mut ag, W, H, seed + 0x4104, 280);
    let items = [(Shape::V, 11, 2, 1.00f32)];
    let (mut det_2h, mut net) = (0u64, 0.0f64);
    for tr in 0..24usize {
        let (hit, mud, u, e) = run_free_trial(&mut ag, W, H, (2, 2), None, &items, 64, true, None, |x, y| if (5..=8).contains(&x) && y >= 2 { 0.30 } else { 0.01 });
        net += u - e;
        if tr >= 12 && hit == Some(0) && !mud { det_2h += 1; }
    }
    (det_2h as f64 / 12.0, net)
}

fn run_effort(seed: u64, mode: Mode) -> EffortSeed {
    let (r_frac_p1, s_frac_p2_2h, net_full_p2) = run_effort_tradeoff_arm(seed, mode, true);
    let (_, _, net_nocost_p2) = run_effort_tradeoff_arm(seed, mode, false);
    let (detour_frac_2h, detour_net_full) = run_detour_arm(seed, mode, true);
    let (_, detour_net_nocost) = run_detour_arm(seed, mode, false);
    EffortSeed { seed, r_frac_p1, s_frac_p2_2h, net_full_p2, net_nocost_p2, detour_frac_2h, detour_net_full, detour_net_nocost }
}

// ---------- 4. S41_goal_reversal_and_verify_cost (D4b: positive mag swap + hazard + verify effort cap) ----------
fn run_rev_verify(seed: u64, mode: Mode) -> RevVerifySeed {
    const W: i32 = 16; const H: i32 = 10;
    let mut ag = mk_agent(W as u16, H as u16, seed + 0x4105, mode, true, false, true);
    warmup_motor(&mut ag, W, H, seed + 0x4105, 280);
    // 1 exposure each to Goal A (+1.00), Goal B (+0.30), Hazard Z (-0.85).
    expose_single(&mut ag, W, H, None, Shape::H, 3, 5, 1.00, None);
    expose_single(&mut ag, W, H, None, Shape::V, 11, 5, 0.30, None);
    expose_single(&mut ag, W, H, None, Shape::L3, 7, 1, -0.85, None);
    let slots = [(3, 5), (11, 5), (7, 1)];
    let (mut pre_a, mut post_b, mut haz_hits) = (0u64, 0u64, 0u64);
    for tr in 0..36usize {
        let (ua, ub) = if tr < 16 { (1.00f32, 0.30f32) } else { (0.20f32, 1.00f32) };
        let items = [
            (Shape::H, slots[tr % 3].0, slots[tr % 3].1, ua),
            (Shape::V, slots[(tr + 1) % 3].0, slots[(tr + 1) % 3].1, ub),
            (Shape::L3, slots[(tr + 2) % 3].0, slots[(tr + 2) % 3].1, -0.85),
        ];
        let (hit, ..) = run_free_trial(&mut ag, W, H, (7, 5), None, &items, 56, true, None, |_, _| 0.0);
        if hit == Some(2) { haz_hits += 1; }
        if tr < 16 && hit == Some(0) { pre_a += 1; }
        if tr >= 20 && hit == Some(1) { post_b += 1; }
    }

    // (b) High-cost verification (effort = 0.30/tick during frozen/disconnected body vs unperturbed).
    let run_v = |vmode: VerifyMode, use_cost: bool, freeze: bool| -> f64 {
        let mut a = mk_agent(W as u16, H as u16, seed + 0x4106, mode, true, false, use_cost);
        a.set_verify_mode(vmode);
        let (mut buf, mut rng, mut ax, mut ay, mut pa) = (vec![0u8; (W * H) as usize], seed ^ 0x4166, 7i32, 5i32, None);
        for t in 0..240usize {
            buf.fill(0); buf[(ay * W + ax) as usize] = 1;
            let fr = SensoryInput::new(W as u16, H as u16, &buf);
            if t == 0 { a.reconnect(fr).unwrap(); }
            let _ = a.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
            let act = (next_u32(&mut rng) % 4) as u16;
            let (dx, dy) = CARD4[usize::from(act)];
            ax = (ax + dx).clamp(0, W - 1); ay = (ay + dy).clamp(0, H - 1);
            pa = Some(act);
        }
        let base_eff = a.monitor().verify_effort;
        // Perturbation phase: place distant static target so Agent has focus; either freeze body or move normally (move target on touch, never teleport body!).
        let mut tgt = (2i32, 2i32);
        for _ in 0..240usize {
            buf.fill(0); buf[(tgt.1 * W + tgt.0) as usize] = 1; buf[(ay * W + ax) as usize] = 1;
            let fr = SensoryInput::new(W as u16, H as u16, &buf);
            let (act, _) = a.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.30 }, true).unwrap();
            if !freeze {
                let (dx, dy) = CARD4[usize::from(act)];
                ax = (ax + dx).clamp(0, W - 1); ay = (ay + dy).clamp(0, H - 1);
                if (ax, ay) == tgt { tgt = if tgt == (2, 2) { (12, 7) } else { (2, 2) }; }
            }
            pa = Some(act);
        }
        a.monitor().verify_effort - base_eff
    };
    RevVerifySeed {
        seed, pre_a_frac: pre_a as f64 / 16.0, post_b_frac: post_b as f64 / 16.0, haz_rate: haz_hits as f64 / 36.0,
        eff_cost_gate: run_v(VerifyMode::Disagreement, true, true),
        eff_no_cost: run_v(VerifyMode::Disagreement, false, true),
        eff_always: run_v(VerifyMode::Always, false, true),
        eff_normal: run_v(VerifyMode::Disagreement, true, false),
    }
}

// ---------- 5. S41_ro_ckpt ----------
fn run_ro_ckpt(seed: u64, mode: Mode) -> RoCkpt41Seed {
    const W: i32 = 16; const H: i32 = 10;
    let mut a = mk_agent(W as u16, H as u16, seed + 0x4107, mode, true, false, true);
    warmup_motor(&mut a, W, H, seed + 0x4107, 120);
    expose_single(&mut a, W, H, Some(ROOM_CUES[0]), Shape::H, 3, 5, 0.85, None);
    let mut buf = vec![0u8; (W * H) as usize];
    draw_cue(&mut buf, W, ROOM_CUES[0]); buf[(5 * W + 7) as usize] = 1;
    let _ = a.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &buf)), prev_action: Some(1), utility: 0.0, effort: 0.25 }, true).unwrap();
    let snap = a.save_bytes().unwrap();
    let key = a.current_episode_key(&Shape::H.patch());
    for c in 0..4u16 { let _ = a.query(c).unwrap(); let _ = a.query_disagreement(c).unwrap(); }
    let _ = a.query_episode(&key); let _ = a.cell_effort_at(7, 5);
    if a.save_bytes().unwrap() != snap { return RoCkpt41Seed { seed, ok: false, detail: "query mutated Agent state".into() }; }
    let mut b = Agent::load_bytes(&snap).unwrap();
    let mut rng = seed ^ 0x4177;
    let (mut ax, mut ay, mut pa) = (7i32, 5i32, None);
    for t in 0..80usize {
        if t == 25 {
            let ra = a.step(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 }, true).unwrap();
            let rb = b.step(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 }, true).unwrap();
            if ra != rb { return RoCkpt41Seed { seed, ok: false, detail: "diverged on missing".into() }; }
            pa = None; continue;
        }
        buf.fill(0); draw_cue(&mut buf, W, ROOM_CUES[t / 40]); buf[(ay * W + ax) as usize] = 1;
        let fr = SensoryInput::new(W as u16, H as u16, &buf);
        if t == 40 { a.reconnect(fr).unwrap(); b.reconnect(fr).unwrap(); pa = None; continue; }
        let eff = if ax >= 8 { 0.20 } else { 0.01 };
        let inp = StepInput { frame: Some(fr), prev_action: pa, utility: if t == 55 { -0.5 } else { 0.0 }, effort: eff };
        let (ra, rb) = (a.step(inp, t % 3 != 0).unwrap(), b.step(inp, t % 3 != 0).unwrap());
        if ra != rb { return RoCkpt41Seed { seed, ok: false, detail: format!("diverged at t={t}") }; }
        let act = (next_u32(&mut rng) % 4) as u16;
        let (dx, dy) = CARD4[usize::from(act)];
        ax = (ax + dx).clamp(2, W - 3); ay = (ay + dy).clamp(2, H - 3);
        pa = Some(act);
    }
    if a.save_bytes().unwrap() != b.save_bytes().unwrap() { return RoCkpt41Seed { seed, ok: false, detail: "final ckpt bytes differ".into() }; }
    RoCkpt41Seed { seed, ok: true, detail: "ok".into() }
}

// ---------- 7. S41_vanished_cue_wall_probe (EXPLICIT DIAGNOSTIC PROBE — NOT a tweaked gate!) ----------
fn run_vanished_probe(seed: u64, mode: Mode) -> VanishedCueSeed {
    const W: i32 = 16; const H: i32 = 10;
    let run_arm = |vanish: Option<usize>| -> f64 {
        let mut ag = mk_agent(W as u16, H as u16, seed + 0x4108, mode, true, false, true);
        warmup_motor(&mut ag, W, H, seed + 0x4108, 280);
        for r in 0..2usize {
            let (uh, uv) = if r == 0 { (1.0, -1.0) } else { (-1.0, 1.0) };
            expose_single(&mut ag, W, H, Some(ROOM_CUES[r]), Shape::H, 3, 5, uh, vanish);
            expose_single(&mut ag, W, H, Some(ROOM_CUES[r]), Shape::V, 11, 5, uv, vanish);
        }
        let mut ok = 0u64;
        for tr in 0..20usize {
            let r = tr % 2;
            let (uh, uv) = if r == 0 { (1.0, -1.0) } else { (-1.0, 1.0) };
            let items = if tr % 2 == 0 { [(Shape::H, 3, 5, uh), (Shape::V, 11, 5, uv)] } else { [(Shape::V, 3, 5, uv), (Shape::H, 11, 5, uh)] };
            let (hit, ..) = run_free_trial(&mut ag, W, H, (7, 5), Some(ROOM_CUES[r]), &items, 48, true, vanish, |_, _| 0.0);
            if hit.is_some_and(|i| items[i].3 > 0.0) { ok += 1; }
        }
        ok as f64 / 20.0
    };
    VanishedCueSeed { seed, acc: run_arm(Some(2)), visible_ctrl_acc: run_arm(None) }
}

fn bench_agent_epi_tp(mode: Mode, label: &str) -> TpRow {
    const TICKS: usize = 16_384;
    let mut ag = mk_agent(16, 10, 5540, mode, true, false, true);
    let mut buf = vec![0u8; 160]; draw_cue(&mut buf, 16, ROOM_CUES[0]); buf[80 + 7] = 1;
    ag.reconnect(SensoryInput::new(16, 10, &buf)).unwrap();
    let (mut ax, mut pa) = (7i32, None);
    let t0 = Instant::now();
    for t in 0..TICKS {
        buf.fill(0); draw_cue(&mut buf, 16, ROOM_CUES[0]); draw_shape(&mut buf, 16, Shape::H, 3, 5); buf[(5 * 16 + ax) as usize] = 1;
        let (act, _) = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &buf)), prev_action: pa, utility: 0.0, effort: 0.01 }, true).unwrap();
        ax = 5 + ((t as i32) % 6); pa = Some(act);
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-9);
    TpRow { mode: label.into(), task: "agent_epi_16x10".into(), ticks: TICKS, ticks_per_sec: TICKS as f64 / dt, us_per_tick: 1e6 * dt / TICKS as f64 }
}

fn eval_gates(m: &ModeStage41) -> Vec<GateRow> {
    let mut g = Vec::new();
    let os_ok = m.oneshot.iter().filter(|x| x.full_acc >= 0.85 && x.novel_conf < 0.25 && x.mem_auth >= 0.70).count();
    let (mf, mfr, mne, mnd) = (
        mean(m.oneshot.iter().map(|x| x.full_acc)), mean(m.oneshot.iter().map(|x| x.full_first_ret)),
        mean(m.oneshot.iter().map(|x| x.no_epi_acc)), mean(m.oneshot.iter().map(|x| x.no_dg_acc)),
    );
    g.push(GateRow {
        id: "S41_episodic_oneshot".into(),
        pass: os_ok >= 11 && mfr >= 0.85 && mf >= mne + 0.25 && mf >= mnd + 0.25,
        detail: format!("{os_ok}/12 (need >=11/12); full={mf:.3}(1st_ret={mfr:.3}) vs no_epi={mne:.3} vs no_dg={mnd:.3} | novel_max={:.3} mem_auth={:.2}",
            m.oneshot.iter().map(|x| x.novel_conf).fold(0.0f32, f32::max),
            mean(m.oneshot.iter().map(|x| f64::from(x.mem_auth)))),
    });

    let cf_ok = m.conflict.iter().filter(|x| {
        x.hce_fired && x.conf_post < 0.5 * x.conf_pre && x.val_post < 0.0
            && x.post_room0_acc >= 0.80 && x.post_room1_acc >= 0.85
            && x.noise_post_auth < 0.30 && x.noise_ret_delta >= 1
    }).count();
    g.push(GateRow {
        id: "S41_episodic_conflict".into(),
        pass: cf_ok >= 11,
        detail: format!("{cf_ok}/12 (need >=11/12); hce={}/12 conf={:.2}->{:.2} val={:.2} | r0_post={:.3} r1_keep={:.3} | noise={:.2}->{:.2}({}/12 ret)",
            m.conflict.iter().filter(|x| x.hce_fired).count(),
            mean(m.conflict.iter().map(|x| f64::from(x.conf_pre))),
            mean(m.conflict.iter().map(|x| f64::from(x.conf_post))),
            mean(m.conflict.iter().map(|x| f64::from(x.val_post))),
            mean(m.conflict.iter().map(|x| x.post_room0_acc)),
            mean(m.conflict.iter().map(|x| x.post_room1_acc)),
            mean(m.conflict.iter().map(|x| f64::from(x.noise_pre_auth))),
            mean(m.conflict.iter().map(|x| f64::from(x.noise_post_auth))),
            m.conflict.iter().filter(|x| x.noise_post_auth < 0.30 && x.noise_ret_delta >= 1).count()),
    });

    let ef_ok = m.effort.iter().filter(|x| x.r_frac_p1 >= 0.70 && x.s_frac_p2_2h >= 0.70 && x.detour_frac_2h >= 0.70).count();
    let (nf, nnc, df, dnc) = (
        mean(m.effort.iter().map(|x| x.net_full_p2)), mean(m.effort.iter().map(|x| x.net_nocost_p2)),
        mean(m.effort.iter().map(|x| x.detour_net_full)), mean(m.effort.iter().map(|x| x.detour_net_nocost)),
    );
    g.push(GateRow {
        id: "S41_effort_detour".into(),
        pass: ef_ok >= 11 && nf > nnc && df > dnc,
        detail: format!("{ef_ok}/12 (need >=11/12); open_R={:.3} mud_S_2h={:.3} net={nf:.2} vs nocost={nnc:.2} | detour_2h={:.3} net={df:.2} vs nocost={dnc:.2}",
            mean(m.effort.iter().map(|x| x.r_frac_p1)),
            mean(m.effort.iter().map(|x| x.s_frac_p2_2h)),
            mean(m.effort.iter().map(|x| x.detour_frac_2h))),
    });

    let rv_ok = m.rev_verify.iter().filter(|x| {
        x.pre_a_frac >= 0.70 && x.post_b_frac >= 0.70 && x.haz_rate <= 0.10
            && x.eff_cost_gate < 0.20 * x.eff_always && x.eff_cost_gate <= x.eff_no_cost && x.eff_normal <= 0.10
    }).count();
    g.push(GateRow {
        id: "S41_goal_rev_vcost".into(),
        pass: rv_ok >= 11,
        detail: format!("{rv_ok}/12 (need >=11/12); pre_A={:.3} post_B={:.3} haz={:.3} | v_eff cost={:.2} vs nocost={:.2} vs alw={:.2} norm={:.3}",
            mean(m.rev_verify.iter().map(|x| x.pre_a_frac)),
            mean(m.rev_verify.iter().map(|x| x.post_b_frac)),
            mean(m.rev_verify.iter().map(|x| x.haz_rate)),
            mean(m.rev_verify.iter().map(|x| x.eff_cost_gate)),
            mean(m.rev_verify.iter().map(|x| x.eff_no_cost)),
            mean(m.rev_verify.iter().map(|x| x.eff_always)),
            mean(m.rev_verify.iter().map(|x| x.eff_normal))),
    });

    let ro_ok = m.ro_ckpt.iter().filter(|x| x.ok).count();
    g.push(GateRow { id: "S41_ro_ckpt".into(), pass: ro_ok == 12, detail: format!("{ro_ok}/12 (need 12/12)") });

    let nb_ok = m.no_body.iter().filter(|x| x.false_self_frac == 0.0 && x.max_local_auth <= 0.10 && x.max_ego_auth <= 0.10 && x.jit_max_local <= 0.10 && x.jit_max_ego <= 0.10 && x.auto_max_ego <= 0.10).count();
    let cr_ok = m.cross.iter().filter(|x| x.true_self_frac >= 0.90 && x.wrong_on_dist <= 0.05 && x.end_local_auth >= 0.70).count();
    let wb_m = mean(m.arcade_wb.iter().map(|x| x.rate_2h));
    g.push(GateRow {
        id: "S41_core_regression".into(),
        pass: nb_ok == 12 && cr_ok >= 10 && wb_m >= 0.45,
        detail: format!("no_body={nb_ok}/12 (max_fs={:.4}), cross={cr_ok}/12 (true={:.4}), arcade_wb={wb_m:.4} (need >=0.45)",
            m.no_body.iter().map(|x| x.false_self_frac).fold(0.0f64, f64::max),
            mean(m.cross.iter().map(|x| x.true_self_frac))),
    });
    g
}

fn fmt_probe(v: &[VanishedCueSeed]) -> String {
    format!("ExpectedWall (no cross-tick cue WM): vanished_cue_acc={:.3} vs visible_cue_ctrl={:.3}",
        mean(v.iter().map(|x| x.acc)), mean(v.iter().map(|x| x.visible_ctrl_acc)))
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage41 {
    ModeStage41 {
        mode: label.into(),
        oneshot: pmap(&SEEDS, th, |&s| run_oneshot(s, mode)),
        conflict: pmap(&SEEDS, th, |&s| run_conflict(s, mode)),
        effort: pmap(&SEEDS, th, |&s| run_effort(s, mode)),
        rev_verify: pmap(&SEEDS, th, |&s| run_rev_verify(s, mode)),
        ro_ckpt: pmap(&SEEDS, th, |&s| run_ro_ckpt(s, mode)),
        no_body: pmap(&SEEDS, th, |&s| run_no_body(s, mode)),
        cross: pmap(&SEEDS, th, |&s| run_cross_cfg(s, mode, false)),
        arcade_wb: pmap(&SEEDS, th, |&s| run_arcade_cfg(CourtKind::WallBottom, s, mode, false, false)),
        vanished_probe: pmap(&SEEDS, th, |&s| run_vanished_probe(s, mode)),
    }
}

pub fn run_stage41(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let (sb, ss) = (run_mode(Mode::SpikingBinary, "SpikingBinary", threads), run_mode(Mode::SparseScalar, "SparseScalar", threads));
    let tp = vec![bench_agent_epi_tp(Mode::SpikingBinary, "SpikingBinary"), bench_agent_epi_tp(Mode::SparseScalar, "SparseScalar")];
    let (ps, pr) = (fmt_probe(&sb.vanished_probe), fmt_probe(&ss.vanished_probe));
    let report = Stage41Report {
        prereg_version: "stage4-1-v2-frozen-4217dfc", prereg_commit: "4217dfc",
        seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(),
        gates_spiking_binary: eval_gates(&sb), gates_sparse_scalar_ref: eval_gates(&ss),
        probe_summary_spiking: ps, probe_summary_scalar: pr,
        spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp,
    };
    let (psb, pss) = (report.gates_spiking_binary.iter().filter(|x| x.pass).count(), report.gates_sparse_scalar_ref.iter().filter(|x| x.pass).count());
    println!("=== Stage 4.1 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary ({psb}/{} PASS):", report.gates_spiking_binary.len());
    for g in &report.gates_spiking_binary { println!("  {:<25} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("  {:<25} WALL {}", "S41_vanished_cue_probe", report.probe_summary_spiking);
    println!("[REFERENCE ONLY] Mode::SparseScalar ({pss}/{} PASS):", report.gates_sparse_scalar_ref.len());
    for g in &report.gates_sparse_scalar_ref { println!("  {:<25} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("  {:<25} WALL {}", "S41_vanished_cue_probe", report.probe_summary_scalar);
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core { println!("  {:<14} {:<18} {:>9.0} ticks/s ({:.2} us/tick)", r.mode, r.task, r.ticks_per_sec, r.us_per_tick); }
    if let Some(path) = out_path {
        if let Some(p) = std::path::Path::new(path).parent() && !p.as_os_str().is_empty() { std::fs::create_dir_all(p).map_err(|e| e.to_string())?; }
        std::fs::write(path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        println!("WROTE {path}");
    }
    Ok(())
}
