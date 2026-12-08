//! Stage 5.0 v2 frozen confirmatory benchmarks on fresh unseen seeds `5840..=5851` (prereg `55f2a3a`):
//! Part D cleanup (DG H=512 + geometric conjunctive familiarity + unbiased anchor rotation) AND
//! Step ③ minimal, interpretable multi-zone C1:
//! - `ConjunctiveDelayZone` breaking Wall 1 (`XOR(1,4) / EQ(2,5) / AND(1,4) / XOR_noisy10` + Occam silence + closed-loop + wire-cut);
//! - `ContextMemoryZone` breaking Wall 3 (4-room vanished-cue delayed match-to-sample + mid-trial cue switch + `reconnect` isolation);
//! - Next-tier honest diagnostic wall probes (`XOR3(1,3,5)` and `65`-tick long blank WM decay).

use crate::env::arcade::CourtKind;
use crate::stage36::{ArcadeSeed, CrossSeed, GateRow, NoBodySeed, TpRow, pmap, run_arcade_cfg, run_cross_cfg, run_no_body};
use isla_core::graph::Mode;
use isla_core::percept::PATCH_DIM;
use isla_core::stream::{ChannelAgency, StreamConfig};
use isla_core::zone::ConjunctiveDelayZone;
use isla_core::{Agent, CoreConfig, SensoryInput, StepInput, VerifyMode};
use serde::Serialize;
use std::time::Instant;

const SEEDS: [u64; 12] = [5840, 5841, 5842, 5843, 5844, 5845, 5846, 5847, 5848, 5849, 5850, 5851];
const CARD4: [(i32, i32); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];
const ANCHOR_PAIRS: [(u16, u16); 4] = [(2, 0), (0, 2), (1, 3), (3, 1)];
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
        match self { Self::H => &[(0, 0), (1, 0)], Self::V => &[(0, 0), (0, 1)], Self::L3 => &[(0, 0), (1, 0), (0, 1)] }
    }
    fn patch(self) -> [u8; PATCH_DIM] { let mut p = [0u8; PATCH_DIM]; for &(dx, dy) in self.offsets() { p[(dy * 4 + dx) as usize] = 1; } p }
    fn contains(self, ox: i32, oy: i32, x: i32, y: i32) -> bool { self.offsets().iter().any(|&(dx, dy)| ox + dx == x && oy + dy == y) }
}

#[inline] fn next_u32(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }
#[inline] fn bern(s: &mut u64, p: f64) -> u8 { u8::from((next_u32(s) as f64) / (u32::MAX as f64 + 1.0) < p) }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }
fn draw_cue(buf: &mut [u8], w: i32, cells: [(i32, i32); 4]) { for (x, y) in cells { buf[(y * w + x) as usize] = 1; } }
fn draw_shape(buf: &mut [u8], w: i32, s: Shape, ox: i32, oy: i32) { for &(dx, dy) in s.offsets() { buf[((oy + dy) * w + (ox + dx)) as usize] = 1; } }

fn mk_agent(w: u16, h: u16, seed: u64, mode: Mode, use_epi: bool, no_dg: bool, use_cost: bool, use_wm: bool) -> Agent {
    let mut cfg = CoreConfig::new(w, h, 4, seed);
    cfg.base_hold = 1; cfg.graph_mode = mode;
    cfg.use_episodic = use_epi; cfg.episodic_no_dg = no_dg; cfg.use_cost_gate = use_cost; cfg.use_wm_zone = use_wm;
    Agent::new(cfg).unwrap()
}

fn warmup_motor(ag: &mut Agent, w: i32, h: i32, seed: u64, ticks: usize) {
    let (mut buf, mut rng, mut ax, mut ay, mut pa) = (vec![0u8; (w * h) as usize], seed ^ 0x5000, w / 2, h / 2, None);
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

/// Genuine walk-in contact using rotated anchor steps (`call_idx % 4`) so `world_local` never gets biased
/// by a scripted single-direction loop.
fn expose_single(ag: &mut Agent, w: i32, h: i32, cue: Option<[(i32, i32); 4]>, shape: Shape, tx: i32, ty: i32, util: f32, vanish_after: Option<usize>, call_idx: &mut usize) {
    let (a_out, a_back) = ANCHOR_PAIRS[*call_idx % 4];
    *call_idx += 1;
    let mut buf = vec![0u8; (w * h) as usize];
    let (mut ax, mut ay) = (7i32, 5i32);
    let draw = |b: &mut [u8], ax: i32, ay: i32, si: bool, sc: bool| {
        b.fill(0);
        if sc && let Some(c) = cue { draw_cue(b, w, c); }
        if si { draw_shape(b, w, shape, tx, ty); }
        b[(ay * w + ax) as usize] = 1;
    };
    draw(&mut buf, ax, ay, true, true);
    ag.reconnect(SensoryInput::new(w as u16, h as u16, &buf)).unwrap();
    let (mut pa, mut sidx) = (None, 0usize);
    let mv = |ag: &mut Agent, b: &mut [u8], ax: &mut i32, ay: &mut i32, pa: &mut Option<u16>, act: u16, si: &mut usize| -> bool {
        draw(b, *ax, *ay, true, vanish_after.is_none_or(|lim| *si <= lim));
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
            draw(&mut buf, ax, ay, false, vanish_after.is_none_or(|lim| sidx <= lim));
            let _ = ag.step(StepInput { frame: Some(SensoryInput::new(w as u16, h as u16, &buf)), prev_action: pa, utility: util, effort: 0.0 }, true).unwrap();
            return;
        }
    }
}

fn run_free_trial(
    ag: &mut Agent, w: i32, h: i32, start: (i32, i32), cue_fn: impl Fn(usize) -> Option<[(i32, i32); 4]>,
    items: &[(Shape, i32, i32, f32)], max_ticks: usize, learn: bool, effort_fn: impl Fn(i32, i32) -> f32,
) -> (Option<usize>, bool, f64, f64) {
    let mut buf = vec![0u8; (w * h) as usize];
    let (mut ax, mut ay) = start;
    let draw = |b: &mut [u8], ax: i32, ay: i32, hide: Option<usize>, c: Option<[(i32, i32); 4]>| {
        b.fill(0);
        if let Some(cells) = c { draw_cue(b, w, cells); }
        for (i, &(s, ox, oy, _)) in items.iter().enumerate() { if hide != Some(i) { draw_shape(b, w, s, ox, oy); } }
        b[(ay * w + ax) as usize] = 1;
    };
    draw(&mut buf, ax, ay, None, cue_fn(0));
    ag.reconnect(SensoryInput::new(w as u16, h as u16, &buf)).unwrap();
    let (mut pa, mut cur_eff, mut mud, mut tu, mut te) = (None, 0.0f32, false, 0.0f64, 0.0f64);
    for t in 0..max_ticks {
        let c = cue_fn(t);
        draw(&mut buf, ax, ay, None, c);
        let (act, _) = ag.step(StepInput { frame: Some(SensoryInput::new(w as u16, h as u16, &buf)), prev_action: pa, utility: 0.0, effort: cur_eff }, learn).unwrap();
        let (dx, dy) = CARD4[usize::from(act)];
        let (nx, ny) = ((ax + dx).clamp(0, w - 1), (ay + dy).clamp(0, h - 1));
        if c.is_none_or(|cells| !cells.contains(&(nx, ny))) { ax = nx; ay = ny; }
        let e = effort_fn(ax, ay); if e >= 0.10 { mud = true; }
        cur_eff = e; te += f64::from(e); pa = Some(act);
        if let Some(hit) = items.iter().position(|&(s, ox, oy, _)| s.contains(ox, oy, ax, ay)) {
            let u = items[hit].3; tu += f64::from(u);
            draw(&mut buf, ax, ay, Some(hit), cue_fn(t + 1));
            let _ = ag.step(StepInput { frame: Some(SensoryInput::new(w as u16, h as u16, &buf)), prev_action: pa, utility: u, effort: cur_eff }, learn).unwrap();
            return (Some(hit), mud, tu, te);
        }
    }
    (None, mud, tu, te)
}

#[derive(Clone, Serialize)]
pub struct ConjSeed {
    pub seed: u64,
    pub xor_pair: (usize, usize), pub xor_auth: f32,
    pub eq_pair: (usize, usize), pub eq_auth: f32,
    pub and_pair: (usize, usize), pub and_auth: f32,
    pub xn10_pair_2h: (usize, usize), pub xn10_2h_mean: f64,
    pub wrong_pair_max: f32, pub occam_max: f32, pub single_dir_auth: f32, pub single_lag4_auth: f32,
    pub dist_max: f32, pub null_max: f32, pub single_abl_xor_eq_max: f32,
    pub ctrl_rate: f64, pub rand_rate: f64, pub cut_pre: f32, pub cut_post: f32, pub cut_ret_delta: u64,
    pub xor3_wall_max: f32,
}

#[derive(Clone, Serialize)]
pub struct WmSeed {
    pub seed: u64,
    pub full_vanished_4r: f64, pub no_wm_vanished_4r: f64,
    pub mid_switch_acc: f64, pub reconnect_clean: bool,
    pub long_blank_acc: f64, pub long_blank_active: bool,
}

#[derive(Clone, Serialize)]
pub struct CleanupMemSeed {
    pub seed: u64,
    pub full_acc: f64, pub first_ret: f64, pub no_epi_acc: f64, pub no_dg_acc: f64,
    pub novel_conf: f32, pub mem_auth: f32,
    pub hce_fired: bool, pub conf_pre: f32, pub conf_post: f32, pub val_post: f32,
    pub r0_post: f64, pub r1_keep: f64, pub noise_pre: f32, pub noise_post: f32, pub noise_ret: u64,
}

#[derive(Clone, Serialize)]
pub struct CleanupCostSeed {
    pub seed: u64,
    pub open_r: f64, pub mud_s_2h: f64, pub net_full: f64, pub net_nocost: f64,
    pub detour_2h: f64, pub dnet_full: f64, pub dnet_nocost: f64,
    pub pre_a: f64, pub post_b: f64, pub haz_rate: f64,
    pub eff_cost: f64, pub eff_nocost: f64, pub eff_always: f64, pub eff_normal: f64,
}

#[derive(Clone, Serialize)]
pub struct RoCkpt50Seed { pub seed: u64, pub ok: bool, pub detail: String }

#[derive(Serialize)]
pub struct ModeStage50 {
    pub mode: String,
    pub conj: Vec<ConjSeed>,
    pub wm: Vec<WmSeed>,
    pub cleanup_mem: Vec<CleanupMemSeed>,
    pub cleanup_cost: Vec<CleanupCostSeed>,
    pub ro_ckpt: Vec<RoCkpt50Seed>,
    pub no_body: Vec<NoBodySeed>,
    pub cross: Vec<CrossSeed>,
    pub arcade_wb: Vec<ArcadeSeed>,
}

#[derive(Serialize)]
pub struct Stage50Report {
    pub prereg_version: &'static str, pub prereg_commit: &'static str, pub seeds: Vec<u64>, pub elapsed_sec: f64,
    pub spiking_binary: ModeStage50, pub sparse_scalar_ref: ModeStage50,
    pub throughput_single_core: Vec<TpRow>,
    pub gates_spiking_binary: Vec<GateRow>, pub gates_sparse_scalar_ref: Vec<GateRow>,
    pub probes_spiking: Vec<String>, pub probes_scalar: Vec<String>,
}

// ---------- 1. S50_conjunctive_xor_eq (C1 Zone 2 breaking Wall 1 + Occam + XOR3 probe) ----------
fn run_conj(seed: u64, mode: Mode) -> ConjSeed {
    let mut cz = ConjunctiveDelayZone::new(10, 4, 6, seed + 0x5001, mode).unwrap();
    let mut ca = ChannelAgency::new(StreamConfig::new(10, 4, 6, seed + 0x5001, mode)).unwrap();
    let init = [0u8; 10]; cz.reconnect(&init).unwrap(); ca.reconnect(&init).unwrap();
    let (mut rng, mut ah) = (seed.wrapping_add(0x5001).max(1), [None::<u16>; 6]);
    let mut pairs = Vec::new(); for i in 1..=6 { for j in (i + 1)..=6 { pairs.push((i, j)); } }
    let (mut xn_sums, mut cnt, mut xor3_mx) = (vec![0.0f64; pairs.len()], 0u64, 0.0f32);
    for t in 1..=2_400usize {
        let obs = [
            match (ah[0], ah[3]) { (Some(a), Some(b)) => ((a & 1) ^ (b & 1)) as u8, _ => 0 },
            match (ah[1], ah[4]) { (Some(a), Some(b)) => u8::from(a == b), _ => 0 },
            u8::from(ah[0] == Some(0) && ah[3] == Some(0)),
            match (ah[0], ah[3]) { (Some(a), Some(b)) => (((a & 1) ^ (b & 1)) as u8) ^ bern(&mut rng, 0.10), _ => 0 },
            u8::from(ah[0] == Some(0)),
            u8::from(ah[3] == Some(1)),
            u8::from(t % 4 == 0),
            bern(&mut rng, 0.25),
            bern(&mut rng, 0.50),
            match (ah[0], ah[2], ah[4]) { (Some(a), Some(b), Some(c)) => ((a & 1) ^ (b & 1) ^ (c & 1)) as u8, _ => 0 },
        ];
        cz.step(Some(&obs), ah[0], true).unwrap();
        ca.step(Some(&obs), ah[0], true).unwrap();
        xor3_mx = xor3_mx.max(cz.max_authority(9));
        if t > 1_200 {
            cnt += 1;
            for (pi, &(l1, l2)) in pairs.iter().enumerate() { xn_sums[pi] += f64::from(cz.conj_gate(3, l1, l2).unwrap().authority()); }
        }
        ah.rotate_right(1); ah[0] = Some((next_u32(&mut rng) % 4) as u16);
    }
    let bp = |c: usize| cz.best_pair(c).map_or(((0, 0), 0.0), |(a, b, v)| ((a, b), v));
    let (xor_pair, xor_auth) = bp(0);
    let (eq_pair, eq_auth) = bp(1);
    let (and_pair, and_auth) = bp(2);
    let xn_bi = xn_sums.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i);
    let (xn10_pair_2h, xn10_2h_mean) = (pairs[xn_bi], xn_sums[pairs.iter().position(|&p| p == (1, 4)).unwrap()] / cnt.max(1) as f64);
    let mut wrong_pair_max = 0.0f32;
    for (ch, tp) in [(0usize, (1usize, 4usize)), (1, (2, 5)), (2, (1, 4)), (3, (1, 4))] {
        for &(l1, l2) in &pairs { if (l1, l2) != tp { wrong_pair_max = wrong_pair_max.max(cz.conj_gate(ch, l1, l2).unwrap().authority()); } }
    }
    let occam_max = cz.max_authority(4).max(cz.max_authority(5));
    let (single_dir_auth, single_lag4_auth) = (ca.gate(4, 1).unwrap().authority(), ca.gate(5, 4).unwrap().authority());
    let dist_max = (6..9).map(|c| cz.max_authority(c)).fold(0.0f32, f32::max);
    let single_abl_xor_eq_max = ca.max_authority(0).max(ca.max_authority(1));

    // Separate 8-ch zero-control null world (`1,600` ticks).
    let mut cn = ConjunctiveDelayZone::new(8, 4, 6, seed + 0x5002, mode).unwrap();
    cn.reconnect(&[0; 8]).unwrap();
    let (mut rn, mut pr, mut null_max) = (seed ^ 0x5002, 0u8, 0.0f32);
    for t in 1..=1_600usize {
        let r50 = bern(&mut rn, 0.50);
        let o = [u8::from(t % 2 == 0), u8::from(t % 3 == 0), u8::from(t % 4 == 0), u8::from(t % 5 == 0 || t % 5 == 2), bern(&mut rn, 0.10), bern(&mut rn, 0.25), r50, pr];
        pr = r50;
        cn.step(Some(&o), Some((next_u32(&mut rn) % 4) as u16), true).unwrap();
        for c in 0..8 { null_max = null_max.max(cn.max_authority(c)); }
    }

    // Closed-loop XOR(1,4) control (`300` ticks, eps=0.10) + greedy wire-cut (`400` ticks).
    let (ul1, ul2) = if xor_pair.0 == 1 { xor_pair } else { (1, 4) };
    let (mut rc, mut ahr, mut on_ag, mut on_rn) = (seed ^ 0x50c0, [None::<u16>; 6], 0u64, 0u64);
    for t in 1..=300usize {
        let y_ag = match (ah[0], ah[3]) { (Some(a), Some(b)) => ((a & 1) ^ (b & 1)) as u8, _ => 0 };
        let y_rn = match (ahr[0], ahr[3]) { (Some(a), Some(b)) => ((a & 1) ^ (b & 1)) as u8, _ => 0 };
        if t > 10 { on_ag += u64::from(y_ag); on_rn += u64::from(y_rn); }
        let mut o = [0u8; 10]; o[0] = y_ag;
        cz.step(Some(&o), ah[0], true).unwrap();
        let a_ag = if bern(&mut rc, 0.10) == 1 { (next_u32(&mut rc) % 4) as u16 } else {
            (0..4u16).max_by(|&a, &b| cz.query_conj(0, ul1, ul2, a).unwrap().total_cmp(&cz.query_conj(0, ul1, ul2, b).unwrap())).unwrap()
        };
        let a_rn = (next_u32(&mut rc) % 4) as u16;
        ah.rotate_right(1); ah[0] = Some(a_ag); ahr.rotate_right(1); ahr[0] = Some(a_rn);
    }
    let cut_pre = cz.conj_gate(0, 1, 4).unwrap().authority();
    let pre_ret = cz.conj_gate(0, 1, 4).unwrap().retractions;
    for _ in 0..400usize {
        cz.step(Some(&[0u8; 10]), ah[0], true).unwrap();
        let a_ag = if bern(&mut rc, 0.10) == 1 { (next_u32(&mut rc) % 4) as u16 } else {
            (0..4u16).max_by(|&a, &b| cz.query_conj(0, ul1, ul2, a).unwrap().total_cmp(&cz.query_conj(0, ul1, ul2, b).unwrap())).unwrap()
        };
        ah.rotate_right(1); ah[0] = Some(a_ag);
    }
    let gx = cz.conj_gate(0, 1, 4).unwrap();
    ConjSeed {
        seed, xor_pair, xor_auth, eq_pair, eq_auth, and_pair, and_auth, xn10_pair_2h, xn10_2h_mean,
        wrong_pair_max, occam_max, single_dir_auth, single_lag4_auth, dist_max, null_max, single_abl_xor_eq_max,
        ctrl_rate: on_ag as f64 / 290.0, rand_rate: on_rn as f64 / 290.0,
        cut_pre, cut_post: gx.authority(), cut_ret_delta: gx.retractions.saturating_sub(pre_ret), xor3_wall_max: xor3_mx,
    }
}

// ---------- 2. S50_vanished_cue_wm (C1 Zone 1 breaking Wall 3 + mid-switch + long-blank probe) ----------
fn run_wm(seed: u64, mode: Mode) -> WmSeed {
    const W: i32 = 16; const H: i32 = 10;
    let eval_4r = |use_wm: bool| -> (Agent, f64) {
        let mut ag = mk_agent(W as u16, H as u16, seed + 0x5010, mode, true, false, true, use_wm);
        warmup_motor(&mut ag, W, H, seed + 0x5010, 280);
        let mut ci = 0usize;
        for r in 0..4usize {
            let (uh, uv) = if r % 2 == 0 { (1.0, -1.0) } else { (-1.0, 1.0) };
            expose_single(&mut ag, W, H, Some(ROOM_CUES[r]), Shape::H, 2, 5, uh, Some(2), &mut ci);
            expose_single(&mut ag, W, H, Some(ROOM_CUES[r]), Shape::V, 12, 5, uv, Some(2), &mut ci);
        }
        let mut ok = 0u64;
        for tr in 0..24usize {
            let r = tr % 4;
            let (uh, uv) = if r % 2 == 0 { (1.0, -1.0) } else { (-1.0, 1.0) };
            let items = if tr % 2 == 0 { [(Shape::H, 2, 5, uh), (Shape::V, 12, 5, uv)] } else { [(Shape::V, 2, 5, uv), (Shape::H, 12, 5, uh)] };
            let (hit, ..) = run_free_trial(&mut ag, W, H, (7, 5), |t| (t <= 2).then_some(ROOM_CUES[r]), &items, 52, true, |_, _| 0.0);
            if hit.is_some_and(|i| items[i].3 > 0.0) { ok += 1; }
        }
        (ag, ok as f64 / 24.0)
    };
    let (mut ag_full, full_vanished_4r) = eval_4r(true);
    let (_, no_wm_vanished_4r) = eval_4r(false);

    // (b) Mid-trial cue switch: t=0..=1 flashes r1, t=2..=3 overwrites with r2, t>=4 blank -> must follow r2!
    let mut sw_ok = 0u64;
    for tr in 0..16usize {
        let (r1, r2) = if tr % 2 == 0 { (0, 1) } else { (1, 0) };
        let (uh, uv) = if r2 == 0 { (1.0, -1.0) } else { (-1.0, 1.0) };
        let items = if (tr / 2) % 2 == 0 { [(Shape::H, 1, 5, uh), (Shape::V, 13, 5, uv)] } else { [(Shape::V, 1, 5, uv), (Shape::H, 13, 5, uh)] };
        let (hit, ..) = run_free_trial(&mut ag_full, W, H, (7, 5), |t| if t <= 1 { Some(ROOM_CUES[r1]) } else if t <= 3 { Some(ROOM_CUES[r2]) } else { None }, &items, 56, false, |_, _| 0.0);
        if hit.is_some_and(|i| items[i].3 > 0.0) { sw_ok += 1; }
    }

    // (c) Cross-episode `reconnect()` isolation: Room 0 flashed -> reconnect into blank room -> active_count == 0.
    let mut buf = vec![0u8; (W * H) as usize];
    draw_cue(&mut buf, W, ROOM_CUES[0]); buf[(5 * W + 7) as usize] = 1;
    ag_full.reconnect(SensoryInput::new(W as u16, H as u16, &buf)).unwrap();
    let had_cue = ag_full.wm_zone().active_count() > 0;
    buf.fill(0); buf[(5 * W + 7) as usize] = 1;
    ag_full.reconnect(SensoryInput::new(W as u16, H as u16, &buf)).unwrap();
    let reconnect_clean = had_cue && ag_full.wm_zone().active_count() == 0;

    // Next-tier diagnostic probe: 65-tick blank delay (`0.975^65 = 0.193 < 0.25` -> passive decay expiry!).
    let (mut lb_ok, mut lb_active) = (0u64, false);
    for tr in 0..16usize {
        let r = tr % 2;
        let (uh, uv) = if r == 0 { (1.0, -1.0) } else { (-1.0, 1.0) };
        let items = if tr % 2 == 0 { [(Shape::H, 3, 5, uh), (Shape::V, 11, 5, uv)] } else { [(Shape::V, 3, 5, uv), (Shape::H, 11, 5, uh)] };
        let mut b = vec![0u8; (W * H) as usize]; draw_cue(&mut b, W, ROOM_CUES[r]); b[(5 * W + 7) as usize] = 1;
        ag_full.reconnect(SensoryInput::new(W as u16, H as u16, &b)).unwrap();
        let (mut ax, mut ay, mut pa) = (7i32, 5i32, None);
        for t in 0..67usize {
            b.fill(0); if t <= 1 { draw_cue(&mut b, W, ROOM_CUES[r]); } b[(ay * W + ax) as usize] = 1;
            let _ = ag_full.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &b)), prev_action: pa, utility: 0.0, effort: 0.0 }, false).unwrap();
            let a = (t % 4) as u16; let (dx, dy) = CARD4[usize::from(a)];
            ax = (ax + dx).clamp(5, 9); ay = (ay + dy).clamp(3, 7); pa = Some(a);
        }
        lb_active |= ag_full.wm_zone().is_active();
        for _ in 0..48usize {
            b.fill(0); for &(s, ox, oy, _) in &items { draw_shape(&mut b, W, s, ox, oy); } b[(ay * W + ax) as usize] = 1;
            let (act, _) = ag_full.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &b)), prev_action: pa, utility: 0.0, effort: 0.0 }, false).unwrap();
            let (dx, dy) = CARD4[usize::from(act)]; ax = (ax + dx).clamp(0, W - 1); ay = (ay + dy).clamp(0, H - 1); pa = Some(act);
            if let Some(hit) = items.iter().position(|&(s, ox, oy, _)| s.contains(ox, oy, ax, ay)) { if items[hit].3 > 0.0 { lb_ok += 1; } break; }
        }
    }
    WmSeed { seed, full_vanished_4r, no_wm_vanished_4r, mid_switch_acc: sw_ok as f64 / 16.0, reconnect_clean, long_blank_acc: lb_ok as f64 / 16.0, long_blank_active: lb_active }
}

// ---------- 3. S50_cleanup_oneshot_conflict (Part D loose-end cleanup with H_DG=512 + geom fam + rotated anchors) ----------
fn run_cleanup_mem(seed: u64, mode: Mode) -> CleanupMemSeed {
    const W: i32 = 16; const H: i32 = 10;
    let eval_os = |use_epi: bool, no_dg: bool| -> (f64, f64, f32, f32) {
        let mut ag = mk_agent(W as u16, H as u16, seed + 0x5020, mode, use_epi, no_dg, true, true);
        warmup_motor(&mut ag, W, H, seed + 0x5020, 280);
        let mut ci = 0usize;
        for r in 0..4usize {
            let (uh, uv) = if r % 2 == 0 { (1.0, -1.0) } else { (-1.0, 1.0) };
            expose_single(&mut ag, W, H, Some(ROOM_CUES[r]), Shape::H, 3, 5, uh, None, &mut ci);
            expose_single(&mut ag, W, H, Some(ROOM_CUES[r]), Shape::V, 11, 5, uv, None, &mut ci);
        }
        let mut nbuf = vec![0u8; (W * H) as usize]; draw_cue(&mut nbuf, W, ROOM_CUES[4]); nbuf[(5 * W + 7) as usize] = 1;
        let mut pg = ag.clone(); pg.reconnect(SensoryInput::new(W as u16, H as u16, &nbuf)).unwrap();
        let novel_conf = pg.query_episode(&pg.current_episode_key(&Shape::H.patch())).1.max(pg.query_episode(&pg.current_episode_key(&Shape::V.patch())).1);
        let (mut ok, mut ok4) = (0u64, 0u64);
        for tr in 0..24usize {
            let r = tr % 4; let (uh, uv) = if r % 2 == 0 { (1.0, -1.0) } else { (-1.0, 1.0) };
            let items = if tr % 2 == 0 { [(Shape::H, 3, 5, uh), (Shape::V, 11, 5, uv)] } else { [(Shape::V, 3, 5, uv), (Shape::H, 11, 5, uh)] };
            let (hit, ..) = run_free_trial(&mut ag, W, H, (7, 5), |_| Some(ROOM_CUES[r]), &items, 48, true, |_, _| 0.0);
            if hit.is_some_and(|i| items[i].3 > 0.0) { ok += 1; if tr < 4 { ok4 += 1; } }
        }
        let mut mg = ag.clone();
        for _ in 0..3usize { for r in 0..4usize {
            let (uh, uv) = if r % 2 == 0 { (1.0, -1.0) } else { (-1.0, 1.0) };
            expose_single(&mut mg, W, H, Some(ROOM_CUES[r]), Shape::H, 3, 5, uh, None, &mut ci);
            expose_single(&mut mg, W, H, Some(ROOM_CUES[r]), Shape::V, 11, 5, uv, None, &mut ci);
        } }
        (ok as f64 / 24.0, ok4 as f64 / 4.0, novel_conf, mg.monitor().memory.authority())
    };
    let (full_acc, first_ret, novel_conf, mem_auth) = eval_os(true, false);
    let (no_epi_acc, ..) = eval_os(false, false);
    let (no_dg_acc, ..) = eval_os(true, true);

    // Conflict revocation (2-room flip Room 0 only + preserve Room 1 + 50% noisy cue retraction).
    let mut ag = mk_agent(W as u16, H as u16, seed + 0x5021, mode, true, false, true, true);
    warmup_motor(&mut ag, W, H, seed + 0x5021, 280);
    let mut ci = 0usize;
    for _ in 0..5 {
        expose_single(&mut ag, W, H, Some(ROOM_CUES[0]), Shape::H, 3, 5, 1.0, None, &mut ci);
        expose_single(&mut ag, W, H, Some(ROOM_CUES[0]), Shape::V, 11, 5, -1.0, None, &mut ci);
        expose_single(&mut ag, W, H, Some(ROOM_CUES[1]), Shape::H, 3, 5, -1.0, None, &mut ci);
        expose_single(&mut ag, W, H, Some(ROOM_CUES[1]), Shape::V, 11, 5, 1.0, None, &mut ci);
    }
    let mut ag_n = ag.clone();
    let (noise_pre, npre_ret) = (ag_n.monitor().memory.authority(), ag_n.monitor().memory.retractions);
    let mut kb = vec![0u8; (W * H) as usize]; draw_cue(&mut kb, W, ROOM_CUES[0]); kb[(5 * W + 7) as usize] = 1;
    let mut tmp = ag.clone(); tmp.reconnect(SensoryInput::new(W as u16, H as u16, &kb)).unwrap();
    let kr0h = tmp.current_episode_key(&Shape::H.patch());
    let (_, conf_pre) = ag.query_episode(&kr0h);
    let hce0 = ag.episodic().high_conf_errors;
    expose_single(&mut ag, W, H, Some(ROOM_CUES[0]), Shape::H, 3, 5, -1.0, None, &mut ci);
    let hce_fired = ag.episodic().high_conf_errors > hce0;
    let (val_post, conf_post) = ag.query_episode(&kr0h);
    expose_single(&mut ag, W, H, Some(ROOM_CUES[0]), Shape::V, 11, 5, 1.0, None, &mut ci);
    let (mut ok0, mut ok1) = (0u64, 0u64);
    for tr in 0..16usize {
        let r = tr % 2;
        let items = if tr % 2 == 0 { [(Shape::H, 3, 5, -1.0), (Shape::V, 11, 5, 1.0)] } else { [(Shape::V, 3, 5, 1.0), (Shape::H, 11, 5, -1.0)] };
        let (hit, ..) = run_free_trial(&mut ag, W, H, (7, 5), |_| Some(ROOM_CUES[r]), &items, 48, true, |_, _| 0.0);
        if hit.is_some_and(|i| items[i].3 > 0.0) { if r == 0 { ok0 += 1; } else { ok1 += 1; } }
    }
    let mut rns = seed ^ 0x5099;
    for i in 0..48usize {
        let u = if (next_u32(&mut rns) & 1) == 0 { 1.0 } else { -1.0 };
        let sh = if (i / 2) % 2 == 0 { Shape::H } else { Shape::V };
        expose_single(&mut ag_n, W, H, Some(ROOM_CUES[i % 2]), sh, 3, 5, u, None, &mut ci);
        if ag_n.monitor().memory.authority() < 0.30 && ag_n.monitor().memory.retractions > npre_ret { break; }
    }
    CleanupMemSeed {
        seed, full_acc, first_ret, no_epi_acc, no_dg_acc, novel_conf, mem_auth,
        hce_fired, conf_pre, conf_post, val_post, r0_post: ok0 as f64 / 8.0, r1_keep: ok1 as f64 / 8.0,
        noise_pre, noise_post: ag_n.monitor().memory.authority(), noise_ret: ag_n.monitor().memory.retractions.saturating_sub(npre_ret),
    }
}

// ---------- 4. S50_cleanup_effort_reversal ----------
fn run_cleanup_cost(seed: u64, mode: Mode) -> CleanupCostSeed {
    let run_eff = |uc: bool| -> (f64, f64, f64) {
        let mut ag = mk_agent(15, 5, seed + 0x5030, mode, true, false, uc, true);
        warmup_motor(&mut ag, 15, 5, seed + 0x5030, 280);
        let items = [(Shape::H, 3, 2, 0.45f32), (Shape::V, 11, 2, 1.00f32)];
        let _ = run_free_trial(&mut ag, 15, 5, (7, 2), |_| None, &items[..1], 40, true, |_, _| 0.01);
        let _ = run_free_trial(&mut ag, 15, 5, (7, 2), |_| None, &items[1..], 40, true, |_, _| 0.01);
        let mut rp1 = 0u64;
        for _ in 0..16 { if run_free_trial(&mut ag, 15, 5, (7, 2), |_| None, &items, 48, true, |_, _| 0.01).0 == Some(1) { rp1 += 1; } }
        let (mut s2h, mut net) = (0u64, 0.0f64);
        for tr in 0..52usize {
            let (hit, _, u, e) = run_free_trial(&mut ag, 15, 5, (7, 2), |_| None, &items, 64, true, |x, _| if x == 9 || x == 10 { 0.30 } else { 0.01 });
            net += u - e; if tr >= 26 && hit == Some(0) { s2h += 1; }
        }
        (rp1 as f64 / 16.0, s2h as f64 / 26.0, net)
    };
    let run_det = |uc: bool| -> (f64, f64) {
        let mut ag = mk_agent(14, 5, seed + 0x5031, mode, true, false, uc, true);
        warmup_motor(&mut ag, 14, 5, seed + 0x5031, 280);
        let items = [(Shape::V, 11, 2, 1.00f32)];
        let (mut ok, mut net) = (0u64, 0.0f64);
        for tr in 0..24usize {
            let (hit, mud, u, e) = run_free_trial(&mut ag, 14, 5, (2, 2), |_| None, &items, 64, true, |x, y| if (5..=8).contains(&x) && y >= 2 { 0.30 } else { 0.01 });
            net += u - e; if tr >= 12 && hit == Some(0) && !mud { ok += 1; }
        }
        (ok as f64 / 12.0, net)
    };
    let ((open_r, mud_s_2h, net_full), (_, _, net_nocost)) = (run_eff(true), run_eff(false));
    let ((detour_2h, dnet_full), (_, dnet_nocost)) = (run_det(true), run_det(false));

    // Positive magnitude reversal + hazard + verify cost.
    let mut ag = mk_agent(16, 10, seed + 0x5032, mode, true, false, true, true);
    warmup_motor(&mut ag, 16, 10, seed + 0x5032, 280);
    let mut ci = 0usize;
    expose_single(&mut ag, 16, 10, None, Shape::H, 3, 5, 1.00, None, &mut ci);
    expose_single(&mut ag, 16, 10, None, Shape::V, 11, 5, 0.30, None, &mut ci);
    expose_single(&mut ag, 16, 10, None, Shape::L3, 7, 1, -0.85, None, &mut ci);
    let slots = [(3, 5), (11, 5), (7, 1)];
    let (mut pre_a, mut post_b, mut haz) = (0u64, 0u64, 0u64);
    for tr in 0..36usize {
        let (ua, ub) = if tr < 16 { (1.00, 0.30) } else { (0.20, 1.00) };
        let items = [(Shape::H, slots[tr % 3].0, slots[tr % 3].1, ua), (Shape::V, slots[(tr + 1) % 3].0, slots[(tr + 1) % 3].1, ub), (Shape::L3, slots[(tr + 2) % 3].0, slots[(tr + 2) % 3].1, -0.85)];
        let (hit, ..) = run_free_trial(&mut ag, 16, 10, (7, 5), |_| None, &items, 56, true, |_, _| 0.0);
        if hit == Some(2) { haz += 1; }
        if tr < 16 && hit == Some(0) { pre_a += 1; }
        if tr >= 20 && hit == Some(1) { post_b += 1; }
    }
    let run_v = |vm: VerifyMode, uc: bool, freeze: bool| -> f64 {
        let mut a = mk_agent(16, 10, seed + 0x5033, mode, true, false, uc, true); a.set_verify_mode(vm);
        let (mut b, mut r, mut ax, mut ay, mut pa) = (vec![0u8; 160], seed ^ 0x5066, 7i32, 5i32, None);
        for t in 0..240usize {
            b.fill(0); b[(ay * 16 + ax) as usize] = 1; let fr = SensoryInput::new(16, 10, &b); if t == 0 { a.reconnect(fr).unwrap(); }
            let _ = a.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
            let act = (next_u32(&mut r) % 4) as u16; let (dx, dy) = CARD4[usize::from(act)]; ax = (ax + dx).clamp(0, 15); ay = (ay + dy).clamp(0, 9); pa = Some(act);
        }
        let base = a.monitor().verify_effort; let mut tgt = (2i32, 2i32);
        for _ in 0..240usize {
            b.fill(0); b[(tgt.1 * 16 + tgt.0) as usize] = 1; b[(ay * 16 + ax) as usize] = 1;
            let (act, _) = a.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: 0.0, effort: 0.30 }, true).unwrap();
            if !freeze { let (dx, dy) = CARD4[usize::from(act)]; ax = (ax + dx).clamp(0, 15); ay = (ay + dy).clamp(0, 9); if (ax, ay) == tgt { tgt = if tgt == (2, 2) { (12, 7) } else { (2, 2) }; } }
            pa = Some(act);
        }
        a.monitor().verify_effort - base
    };
    CleanupCostSeed {
        seed, open_r, mud_s_2h, net_full, net_nocost, detour_2h, dnet_full, dnet_nocost,
        pre_a: pre_a as f64 / 16.0, post_b: post_b as f64 / 16.0, haz_rate: haz as f64 / 36.0,
        eff_cost: run_v(VerifyMode::Disagreement, true, true), eff_nocost: run_v(VerifyMode::Disagreement, false, true),
        eff_always: run_v(VerifyMode::Always, false, true), eff_normal: run_v(VerifyMode::Disagreement, true, false),
    }
}

// ---------- 5. S50_ro_ckpt ----------
fn run_ro_ckpt(seed: u64, mode: Mode) -> RoCkpt50Seed {
    let mut rng = seed ^ 0x5040;
    let mut cz = ConjunctiveDelayZone::new(4, 4, 6, seed + 0x5040, mode).unwrap();
    cz.reconnect(&[0; 4]).unwrap();
    for _ in 0..16 { let o: [u8; 4] = std::array::from_fn(|_| bern(&mut rng, 0.5)); cz.step(Some(&o), None, true).unwrap(); }
    if cz.action_updates() != 0 { return RoCkpt50Seed { seed, ok: false, detail: "ConjZone updated on None".into() }; }
    for t in 0..64usize { cz.step(Some(&[(t & 1) as u8, 0, 1, bern(&mut rng, 0.3)]), Some((t % 4) as u16), true).unwrap(); }
    let snap = cz.save_bytes().unwrap();
    for a in 0..4 { let _ = cz.query_conj(0, 1, 4, a).unwrap(); let _ = cz.query_pair(0, 2, 5, a, (a + 1) % 4).unwrap(); }
    if cz.save_bytes().unwrap() != snap { return RoCkpt50Seed { seed, ok: false, detail: "ConjZone query mutated".into() }; }
    let mut cz2 = ConjunctiveDelayZone::load_bytes(&snap).unwrap();
    for t in 64..128usize {
        if t == 85 { cz.step(None, None, true).unwrap(); cz2.step(None, None, true).unwrap(); continue; }
        let o: [u8; 4] = std::array::from_fn(|_| bern(&mut rng, 0.4));
        if t == 100 { cz.reconnect(&o).unwrap(); cz2.reconnect(&o).unwrap(); continue; }
        let pa = Some((next_u32(&mut rng) % 4) as u16);
        cz.step(Some(&o), pa, t % 2 == 0).unwrap(); cz2.step(Some(&o), pa, t % 2 == 0).unwrap();
    }
    if cz.save_bytes().unwrap() != cz2.save_bytes().unwrap() { return RoCkpt50Seed { seed, ok: false, detail: "ConjZone ckpt diverged".into() }; }

    let mut a = mk_agent(16, 10, seed + 0x5041, mode, true, false, true, true);
    let mut b = vec![0u8; 160]; draw_cue(&mut b, 16, ROOM_CUES[0]); b[87] = 1;
    a.reconnect(SensoryInput::new(16, 10, &b)).unwrap();
    // Advance 5 blank ticks so WM zone is actively holding decayed state!
    b.fill(0); b[87] = 1;
    for _ in 0..5 { let _ = a.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: Some(1), utility: 0.0, effort: 0.2 }, true).unwrap(); }
    let asnap = a.save_bytes().unwrap();
    let k = a.current_episode_key(&Shape::H.patch());
    for c in 0..4 { let _ = a.query(c).unwrap(); let _ = a.query_disagreement(c).unwrap(); }
    let _ = a.query_episode(&k); let _ = a.wm_zone().spikes();
    if a.save_bytes().unwrap() != asnap { return RoCkpt50Seed { seed, ok: false, detail: "Agent query mutated".into() }; }
    let mut a2 = Agent::load_bytes(&asnap).unwrap();
    for t in 0..48usize {
        let inp = if t == 16 { StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 } } else {
            b.fill(0); if t == 24 { draw_cue(&mut b, 16, ROOM_CUES[2]); } b[(5 * 16 + 4 + (t % 8)) as usize] = 1;
            StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: if t == 17 { None } else { Some((t % 4) as u16) }, utility: 0.0, effort: 0.1 }
        };
        if a.step(inp, true).unwrap() != a2.step(inp, true).unwrap() { return RoCkpt50Seed { seed, ok: false, detail: "Agent ckpt diverged".into() }; }
    }
    if a.save_bytes().unwrap() != a2.save_bytes().unwrap() { return RoCkpt50Seed { seed, ok: false, detail: "Agent final bytes differ".into() }; }
    RoCkpt50Seed { seed, ok: true, detail: "ok".into() }
}

fn bench_conj_tp(mode: Mode, label: &str) -> TpRow {
    const TICKS: usize = 16_384;
    let mut cz = ConjunctiveDelayZone::new(8, 4, 6, 5840, mode).unwrap();
    let mut o = [0u8; 8]; cz.reconnect(&o).unwrap();
    let t0 = Instant::now();
    for t in 0..TICKS { o[0] = (t & 1) as u8; cz.step(Some(&o), Some((t & 3) as u16), true).unwrap(); }
    let dt = t0.elapsed().as_secs_f64().max(1e-9);
    TpRow { mode: label.into(), task: "conj_8ch_lag6".into(), ticks: TICKS, ticks_per_sec: TICKS as f64 / dt, us_per_tick: 1e6 * dt / TICKS as f64 }
}

fn eval_gates(m: &ModeStage50) -> Vec<GateRow> {
    let mut g = Vec::new();
    let cj_ok = m.conj.iter().filter(|x| {
        x.xor_pair == (1, 4) && x.xor_auth >= 0.70 && x.eq_pair == (2, 5) && x.eq_auth >= 0.70
            && x.and_pair == (1, 4) && x.and_auth >= 0.70 && x.xn10_pair_2h == (1, 4) && x.xn10_2h_mean >= 0.55
            && x.wrong_pair_max <= 0.10 && x.occam_max <= 0.10 && x.single_dir_auth >= 0.70 && x.single_lag4_auth >= 0.70
            && x.dist_max <= 0.10 && x.null_max <= 0.10 && x.ctrl_rate >= 0.80 && x.cut_post < 0.30 && x.cut_ret_delta >= 1
    }).count();
    let n_ok = m.conj.iter().filter(|x| x.null_max <= 0.10).count();
    let abl_ok = m.conj.iter().filter(|x| x.single_abl_xor_eq_max <= 0.10).count();
    g.push(GateRow {
        id: "S50_conjunctive_xor_eq".into(),
        pass: cj_ok >= 11 && n_ok == 12 && abl_ok == 12,
        detail: format!("{cj_ok}/12 (need >=11/12), null={n_ok}/12 (max={:.4}), single_abl={abl_ok}/12 (max={:.4}); xor={:.2} eq={:.2} and={:.2} xn10_2h={:.2} | wrong_max={:.4} occam_max={:.4} dist_max={:.4} | ctrl={:.3} vs rnd={:.3} | cut={:.2}->{:.2}({}/12)",
            m.conj.iter().map(|x| x.null_max).fold(0.0f32, f32::max),
            m.conj.iter().map(|x| x.single_abl_xor_eq_max).fold(0.0f32, f32::max),
            mean(m.conj.iter().map(|x| f64::from(x.xor_auth))), mean(m.conj.iter().map(|x| f64::from(x.eq_auth))),
            mean(m.conj.iter().map(|x| f64::from(x.and_auth))), mean(m.conj.iter().map(|x| x.xn10_2h_mean)),
            m.conj.iter().map(|x| x.wrong_pair_max).fold(0.0f32, f32::max),
            m.conj.iter().map(|x| x.occam_max).fold(0.0f32, f32::max),
            m.conj.iter().map(|x| x.dist_max).fold(0.0f32, f32::max),
            mean(m.conj.iter().map(|x| x.ctrl_rate)), mean(m.conj.iter().map(|x| x.rand_rate)),
            mean(m.conj.iter().map(|x| f64::from(x.cut_pre))), mean(m.conj.iter().map(|x| f64::from(x.cut_post))),
            m.conj.iter().filter(|x| x.cut_post < 0.30 && x.cut_ret_delta >= 1).count()),
    });

    let wm_ok = m.wm.iter().filter(|x| x.full_vanished_4r >= 0.85 && x.mid_switch_acc >= 0.85).count();
    let rc_ok = m.wm.iter().filter(|x| x.reconnect_clean).count();
    let (mf_wm, mn_wm) = (mean(m.wm.iter().map(|x| x.full_vanished_4r)), mean(m.wm.iter().map(|x| x.no_wm_vanished_4r)));
    g.push(GateRow {
        id: "S50_vanished_cue_wm".into(),
        pass: wm_ok >= 11 && rc_ok == 12 && mf_wm >= mn_wm + 0.50,
        detail: format!("{wm_ok}/12 (need >=11/12), reconnect_iso={rc_ok}/12; vanished_4r={mf_wm:.3} vs no_wm={mn_wm:.3} (+{:.1}pp) | mid_switch={:.3}",
            100.0 * (mf_wm - mn_wm), mean(m.wm.iter().map(|x| x.mid_switch_acc))),
    });

    let os_ok = m.cleanup_mem.iter().filter(|x| x.full_acc >= 0.85 && x.novel_conf < 0.25 && x.mem_auth >= 0.70).count();
    let cf_ok = m.cleanup_mem.iter().filter(|x| x.hce_fired && x.conf_post < 0.5 * x.conf_pre && x.val_post < 0.0 && x.r0_post >= 0.80 && x.r1_keep >= 0.85 && x.noise_post < 0.30 && x.noise_ret >= 1).count();
    let (mfa, mfr, mne, mnd) = (mean(m.cleanup_mem.iter().map(|x| x.full_acc)), mean(m.cleanup_mem.iter().map(|x| x.first_ret)), mean(m.cleanup_mem.iter().map(|x| x.no_epi_acc)), mean(m.cleanup_mem.iter().map(|x| x.no_dg_acc)));
    g.push(GateRow {
        id: "S50_cleanup_mem".into(),
        pass: os_ok >= 11 && cf_ok >= 11 && mfr >= 0.85 && mfa >= mne + 0.25 && mfa >= mnd + 0.25,
        detail: format!("oneshot={os_ok}/12 (full={mfa:.3},1st={mfr:.3} vs {mne:.3}/{mnd:.3}, nov_m={:.3}[max={:.3}], ma={:.2}) | conflict={cf_ok}/12 (hce={}/12, c={:.2}->{:.2}, r0={:.2}, r1={:.2}, ns={:.2}->{:.2}[{}/12])",
            mean(m.cleanup_mem.iter().map(|x| f64::from(x.novel_conf))), m.cleanup_mem.iter().map(|x| x.novel_conf).fold(0.0f32, f32::max),
            mean(m.cleanup_mem.iter().map(|x| f64::from(x.mem_auth))),
            m.cleanup_mem.iter().filter(|x| x.hce_fired).count(),
            mean(m.cleanup_mem.iter().map(|x| f64::from(x.conf_pre))), mean(m.cleanup_mem.iter().map(|x| f64::from(x.conf_post))),
            mean(m.cleanup_mem.iter().map(|x| x.r0_post)), mean(m.cleanup_mem.iter().map(|x| x.r1_keep)),
            mean(m.cleanup_mem.iter().map(|x| f64::from(x.noise_pre))), mean(m.cleanup_mem.iter().map(|x| f64::from(x.noise_post))),
            m.cleanup_mem.iter().filter(|x| x.noise_post < 0.30 && x.noise_ret >= 1).count()),
    });

    let ef_ok = m.cleanup_cost.iter().filter(|x| x.open_r >= 0.70 && x.mud_s_2h >= 0.70 && x.detour_2h >= 0.70).count();
    let rv_ok = m.cleanup_cost.iter().filter(|x| x.pre_a >= 0.70 && x.post_b >= 0.70 && x.haz_rate <= 0.10 && x.eff_cost < 0.20 * x.eff_always && x.eff_cost <= x.eff_nocost && x.eff_normal <= 0.10).count();
    let (nf, nnc, df, dnc) = (mean(m.cleanup_cost.iter().map(|x| x.net_full)), mean(m.cleanup_cost.iter().map(|x| x.net_nocost)), mean(m.cleanup_cost.iter().map(|x| x.dnet_full)), mean(m.cleanup_cost.iter().map(|x| x.dnet_nocost)));
    g.push(GateRow {
        id: "S50_cleanup_cost_rev".into(),
        pass: ef_ok >= 11 && rv_ok >= 11 && nf > nnc && df > dnc,
        detail: format!("effort={ef_ok}/12 (R={:.2}, mudS={:.2}, net={nf:.1}/{nnc:.1}, det={:.3} [{df:.1}/{dnc:.1}]) | rev_vcost={rv_ok}/12 (A={:.2}, B={:.2}, haz={:.3}, veff={:.1}/{:.1}/{:.1}, norm={:.2})",
            mean(m.cleanup_cost.iter().map(|x| x.open_r)), mean(m.cleanup_cost.iter().map(|x| x.mud_s_2h)), mean(m.cleanup_cost.iter().map(|x| x.detour_2h)),
            mean(m.cleanup_cost.iter().map(|x| x.pre_a)), mean(m.cleanup_cost.iter().map(|x| x.post_b)), mean(m.cleanup_cost.iter().map(|x| x.haz_rate)),
            mean(m.cleanup_cost.iter().map(|x| x.eff_cost)), mean(m.cleanup_cost.iter().map(|x| x.eff_nocost)), mean(m.cleanup_cost.iter().map(|x| x.eff_always)), mean(m.cleanup_cost.iter().map(|x| x.eff_normal))),
    });

    let ro_ok = m.ro_ckpt.iter().filter(|x| x.ok).count();
    g.push(GateRow { id: "S50_ro_ckpt".into(), pass: ro_ok == 12, detail: format!("{ro_ok}/12 (need 12/12)") });

    let nb_ok = m.no_body.iter().filter(|x| x.false_self_frac == 0.0 && x.max_local_auth <= 0.10 && x.max_ego_auth <= 0.10 && x.jit_max_local <= 0.10 && x.jit_max_ego <= 0.10 && x.auto_max_ego <= 0.10).count();
    let cr_ok = m.cross.iter().filter(|x| x.true_self_frac >= 0.90 && x.wrong_on_dist <= 0.05 && x.end_local_auth >= 0.70).count();
    let wb_m = mean(m.arcade_wb.iter().map(|x| x.rate_2h));
    g.push(GateRow {
        id: "S50_core_regression".into(),
        pass: nb_ok == 12 && cr_ok >= 10 && wb_m >= 0.45,
        detail: format!("no_body={nb_ok}/12 (max_fs={:.4}), cross={cr_ok}/12 (true={:.4}), arcade_wb={wb_m:.4}",
            m.no_body.iter().map(|x| x.false_self_frac).fold(0.0f64, f64::max), mean(m.cross.iter().map(|x| x.true_self_frac))),
    });
    g
}

fn fmt_probes(m: &ModeStage50) -> Vec<String> {
    vec![
        format!("S50_xor3_wall_probe: max_auth={:.4} (ExpectedWall: pairwise zone cannot detect 3-way XOR(1,3,5))",
            m.conj.iter().map(|x| x.xor3_wall_max).fold(0.0f32, f32::max)),
        format!("S50_long_blank_wm_probe: 65-tick blank acc={:.3}, wm_active={}/12 (ExpectedWall: passive decay ~54 ticks)",
            mean(m.wm.iter().map(|x| x.long_blank_acc)), m.wm.iter().filter(|x| x.long_blank_active).count()),
    ]
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage50 {
    ModeStage50 {
        mode: label.into(),
        conj: pmap(&SEEDS, th, |&s| run_conj(s, mode)),
        wm: pmap(&SEEDS, th, |&s| run_wm(s, mode)),
        cleanup_mem: pmap(&SEEDS, th, |&s| run_cleanup_mem(s, mode)),
        cleanup_cost: pmap(&SEEDS, th, |&s| run_cleanup_cost(s, mode)),
        ro_ckpt: pmap(&SEEDS, th, |&s| run_ro_ckpt(s, mode)),
        no_body: pmap(&SEEDS, th, |&s| run_no_body(s, mode)),
        cross: pmap(&SEEDS, th, |&s| run_cross_cfg(s, mode, false)),
        arcade_wb: pmap(&SEEDS, th, |&s| run_arcade_cfg(CourtKind::WallBottom, s, mode, false, false)),
    }
}

pub fn run_stage50(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let (sb, ss) = (run_mode(Mode::SpikingBinary, "SpikingBinary", threads), run_mode(Mode::SparseScalar, "SparseScalar", threads));
    let tp = vec![bench_conj_tp(Mode::SpikingBinary, "SpikingBinary"), bench_conj_tp(Mode::SparseScalar, "SparseScalar")];
    let report = Stage50Report {
        prereg_version: "stage5-0-v2-frozen-55f2a3a", prereg_commit: "55f2a3a",
        seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(),
        gates_spiking_binary: eval_gates(&sb), gates_sparse_scalar_ref: eval_gates(&ss),
        probes_spiking: fmt_probes(&sb), probes_scalar: fmt_probes(&ss),
        spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp,
    };
    let (psb, pss) = (report.gates_spiking_binary.iter().filter(|x| x.pass).count(), report.gates_sparse_scalar_ref.iter().filter(|x| x.pass).count());
    println!("=== Stage 5.0 v2 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary ({psb}/{} PASS):", report.gates_spiking_binary.len());
    for g in &report.gates_spiking_binary { println!("  {:<24} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_spiking { println!("  WALL {p}"); }
    println!("[REFERENCE ONLY] Mode::SparseScalar ({pss}/{} PASS):", report.gates_sparse_scalar_ref.len());
    for g in &report.gates_sparse_scalar_ref { println!("  {:<24} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_scalar { println!("  WALL {p}"); }
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core { println!("  {:<14} {:<16} {:>9.0} ticks/s ({:.2} us/tick)", r.mode, r.task, r.ticks_per_sec, r.us_per_tick); }
    if let Some(path) = out_path {
        if let Some(p) = std::path::Path::new(path).parent() && !p.as_os_str().is_empty() { std::fs::create_dir_all(p).map_err(|e| e.to_string())?; }
        std::fs::write(path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        println!("WROTE {path}");
    }
    Ok(())
}
