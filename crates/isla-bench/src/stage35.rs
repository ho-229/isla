//! Stage 3.5 frozen benchmarks on unseen seeds `4140..=4151` (prereg `5296e20`):
//! Zero-`Track`, zero-`extract_blobs`, zero-`self_id` dual-pathway reafference agency (`ReafferenceField`).

use crate::env::arcade::{ArcadeWorld, CourtKind};
use crate::env::{Environment, RETINA_LEN};
use isla_core::SensoryInput;
use isla_core::agency::{AgencyConfig, ReafferenceField};
use isla_core::graph::Mode;
use serde::Serialize;
use std::time::Instant;

const SEEDS: [u64; 12] = [4240, 4241, 4242, 4243, 4244, 4245, 4246, 4247, 4248, 4249, 4250, 4251];

#[derive(Clone, Serialize)]
pub struct GateRow { pub id: String, pub pass: bool, pub detail: String }

#[derive(Clone, Serialize)]
pub struct TpRow { pub mode: String, pub task: String, pub ticks: usize, pub ticks_per_sec: f64, pub us_per_tick: f64 }

#[derive(Clone, Serialize)]
pub struct NoBodySeed {
    pub seed: u64,
    pub max_local_auth: f32, pub max_ego_auth: f32, pub end_local_auth: f32,
    pub jit_max_local_auth: f32, pub jit_max_ego_auth: f32,
    pub auto_max_ego_auth: f32,
}

#[derive(Clone, Serialize)]
pub struct LocalCrossSeed {
    pub seed: u64, pub rotated: bool,
    pub true_loc_acc: f64, pub wrong_on_dist_frac: f64, pub end_local_auth: f32, pub end_ego_auth: f32,
    pub cross_events: u64, pub post_cross_acc: f64,
    pub two_hands_acc: f64,
}

#[derive(Clone, Serialize)]
pub struct FirstPersonSeed {
    pub seed: u64,
    pub end_ego_s1: f32, pub end_ego_s2: f32, pub end_ego_s3: f32,
    pub ego_retractions: u64, pub ego_handbacks: u64, pub end_local_auth: f32,
    pub shift_pred_acc_2h: f64,
    pub jitter20_ego_auth: f32, pub jitter20_exaff_recall: f64,
    pub pure_sacc_max_ego: f32,
    pub captures_rf: u64, pub captures_rand: u64,
}

#[derive(Clone, Serialize)]
pub struct OffscreenSeed {
    pub seed: u64, pub rotated: bool,
    pub off_exact: f64, pub off_l1_le1: f64, pub off_no_trans: f64, pub off_decoy_margin: f64,
    pub off_vis_conf_pre: f64, pub off_vis_conf_min: f64,
    pub occ_exact: f64, pub occ_no_trans: f64,
    pub blind_ret_rf: f64, pub blind_ret_rand: f64,
}

#[derive(Clone, Serialize)]
pub struct ArcadeAgencySeed {
    pub seed: u64, pub court: String,
    pub paddle_hit_rate: f64, pub ball_fp_rate: f64, pub peak_present_frac: f64,
    pub end_local_auth: f32, pub max_local_auth: f32,
    pub local_wins: u64, pub local_losses: u64,
}

#[derive(Clone, Serialize)]
pub struct RoCkptSeed { pub seed: u64, pub ok: bool }

#[derive(Serialize)]
pub struct ModeStage35 {
    pub mode: String,
    pub no_body: Vec<NoBodySeed>,
    pub local_cross: Vec<LocalCrossSeed>,
    pub first_person: Vec<FirstPersonSeed>,
    pub offscreen: Vec<OffscreenSeed>,
    pub arcade_wall_bot: Vec<ArcadeAgencySeed>,
    pub arcade_wall_side: Vec<ArcadeAgencySeed>,
    pub ro_ckpt: Vec<RoCkptSeed>,
}

#[derive(Serialize)]
pub struct Stage35Report {
    pub prereg_version: &'static str, pub seeds: Vec<u64>, pub elapsed_sec: f64,
    pub spiking_binary: ModeStage35, pub sparse_scalar_ref: ModeStage35,
    pub throughput_single_core: Vec<TpRow>,
    pub gates_spiking_binary: Vec<GateRow>, pub gates_sparse_scalar_ref: Vec<GateRow>,
}

fn next_u32(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }
fn map_dir(act: u16, rot: u16) -> (i32, i32) { match (act + rot) % 4 { 0 => (0, -1), 1 => (1, 0), 2 => (0, 1), _ => (-1, 0) } }
fn inv_key(dx: i32, dy: i32, rot: u16) -> u16 {
    let base = match (dx, dy) { (0, -1) => 0u16, (1, 0) => 1, (0, 1) => 2, _ => 3 };
    (base + 4 - (rot % 4)) % 4
}

fn step_ball(b: &mut (i32, i32, i32, i32), solid: &impl Fn(i32, i32) -> bool) {
    let (hx, hy) = (b.2 != 0 && solid(b.0 + b.2, b.1), b.3 != 0 && solid(b.0, b.1 + b.3));
    if hx { b.2 = -b.2; }
    if hy { b.3 = -b.3; }
    if !hx && !hy && solid(b.0 + b.2, b.1 + b.3) { b.2 = -b.2; b.3 = -b.3; }
    if !solid(b.0 + b.2, b.1 + b.3) { b.0 += b.2; b.1 += b.3; }
}

fn make_texture(tw: usize, th: usize, seed: u64, pct: u32) -> Vec<u8> {
    let mut r = seed.wrapping_add(0x7777).max(1);
    (0..tw * th).map(|_| u8::from(next_u32(&mut r) % 100 < pct)).collect()
}

fn render_vp(tex: &[u8], tw: usize, th: usize, cx: i32, cy: i32, vw: usize, vh: usize, out: &mut [u8]) {
    for y in 0..vh {
        let wy = (cy + y as i32).rem_euclid(th as i32) as usize;
        for x in 0..vw {
            let wx = (cx + x as i32).rem_euclid(tw as i32) as usize;
            out[y * vw + x] = tex[wy * tw + wx];
        }
    }
}

// ---------- 1. S35_no_body_zero_agency ----------
fn run_no_body(seed: u64, mode: Mode) -> NoBodySeed {
    // (A1) 16x10 room, 2 static pillars, 1 diagonal + 1 cardinal bouncing ball, 0 bodies.
    let (w, h) = (16i32, 10i32);
    let wall = |x: i32, y: i32| (x == 5 && (3..=5).contains(&y)) || (x == 11 && (4..=6).contains(&y));
    let solid = |x: i32, y: i32| x < 0 || y < 0 || x >= w || y >= h || wall(x, y);
    let mut rng = seed.wrapping_add(0x3501).max(1);
    let mut bd = (2 + (next_u32(&mut rng) as i32).rem_euclid(3), 1 + (next_u32(&mut rng) as i32).rem_euclid(7), 1, 1);
    let mut bc = (7 + (next_u32(&mut rng) as i32).rem_euclid(3), 2 + (next_u32(&mut rng) as i32).rem_euclid(5), if seed % 2 == 0 { 1 } else { 0 }, if seed % 2 == 0 { 0 } else { 1 });
    let mut rf = ReafferenceField::new(AgencyConfig::new(w as u16, h as u16, 4, seed, mode)).unwrap();
    let mut buf = vec![0u8; (w * h) as usize];
    let (mut ml, mut me, mut pa) = (0.0f32, 0.0f32, None);
    for t in 0..2_048usize {
        buf.fill(0);
        for y in 0..h { for x in 0..w { if wall(x, y) { buf[(y * w + x) as usize] = 1; } } }
        buf[(bd.1 * w + bd.0) as usize] = 1; buf[(bc.1 * w + bc.0) as usize] = 1;
        let fr = SensoryInput::new(w as u16, h as u16, &buf);
        if t == 0 { rf.reconnect(fr).unwrap(); }
        let st = rf.step(Some(fr), pa, true).unwrap();
        ml = ml.max(st.local_auth); me = me.max(st.ego_auth);
        step_ball(&mut bd, &solid); step_ball(&mut bc, &solid);
        pa = Some((next_u32(&mut rng) % 4) as u16);
    }
    let end_l = rf.local_gate.authority();

    // (A2) 20x12 room with 4 static walls + 2 balls + external random +-1 camera jitter every 4 ticks.
    let (jw, jh) = (20i32, 12i32);
    let jwall = |x: i32, y: i32| (x == 6 && (4..=7).contains(&y)) || (x == 13 && (4..=7).contains(&y)) || (y == 2 && (2..=5).contains(&x)) || (y == 9 && (14..=17).contains(&x));
    let jsolid = |x: i32, y: i32| x < 2 || y < 2 || x > 17 || y > 9 || jwall(x, y);
    let (mut jbd, mut jbc, mut cam) = ((3, 5, 1, 1), (10, 6, 1, 0), (0i32, 0i32));
    let mut rfj = ReafferenceField::new(AgencyConfig::new(jw as u16, jh as u16, 4, seed + 17, mode)).unwrap();
    let mut jbuf = vec![0u8; (jw * jh) as usize];
    let (mut jml, mut jme, mut jpa) = (0.0f32, 0.0f32, None);
    for t in 0..1_024usize {
        jbuf.fill(0);
        let mut put = |x: i32, y: i32| { let (rx, ry) = (x + cam.0, y + cam.1); if rx >= 0 && ry >= 0 && rx < jw && ry < jh { jbuf[(ry * jw + rx) as usize] = 1; } };
        for y in 2..=9 { for x in 2..=17 { if jwall(x, y) { put(x, y); } } }
        put(jbd.0, jbd.1); put(jbc.0, jbc.1);
        let fr = SensoryInput::new(jw as u16, jh as u16, &jbuf);
        if t == 0 { rfj.reconnect(fr).unwrap(); }
        let st = rfj.step(Some(fr), jpa, true).unwrap();
        jml = jml.max(st.local_auth); jme = jme.max(st.ego_auth);
        step_ball(&mut jbd, &jsolid); step_ball(&mut jbc, &jsolid);
        if t % 4 == 3 {
            let nx = ((next_u32(&mut rng) % 3) as i32) - 1;
            let ny = ((next_u32(&mut rng) % 3) as i32) - 1;
            cam = (nx.clamp(cam.0 - 1, cam.0 + 1).clamp(-1, 1), ny.clamp(cam.1 - 1, cam.1 + 1).clamp(-1, 1));
        }
        jpa = Some((next_u32(&mut rng) % 4) as u16);
    }

    // (B) Constant auto-scroll background (-1, 0) every tick, random ignored keys -> must NOT trigger ego_auth!
    let tex = make_texture(32, 24, seed + 33, 28);
    let mut rfa = ReafferenceField::new(AgencyConfig::new(16, 10, 4, seed + 33, mode)).unwrap();
    let (mut abuf, mut cx, mut amax, mut apa) = (vec![0u8; 160], 0i32, 0.0f32, None);
    for t in 0..1_024usize {
        render_vp(&tex, 32, 24, cx, 4, 16, 10, &mut abuf);
        let fr = SensoryInput::new(16, 10, &abuf);
        if t == 0 { rfa.reconnect(fr).unwrap(); }
        let st = rfa.step(Some(fr), apa, true).unwrap();
        amax = amax.max(st.ego_auth);
        cx += 1; // world drifts (-1, 0) every tick unconditionally
        apa = Some((next_u32(&mut rng) % 4) as u16);
    }
    NoBodySeed { seed, max_local_auth: ml, max_ego_auth: me, end_local_auth: end_l, jit_max_local_auth: jml, jit_max_ego_auth: jme, auto_max_ego_auth: amax }
}

// ---------- 2. S35_local_cross_agency (3rd-person forced 1x1 crossing + two hands) ----------
fn run_local_cross(seed: u64, mode: Mode) -> LocalCrossSeed {
    let (w, h, rot) = (16i32, 10i32, (seed % 2) as u16);
    let wall = |x: i32, y: i32| (x == 5 && (3..=5).contains(&y)) || (x == 11 && (4..=6).contains(&y));
    let solid = |x: i32, y: i32| x < 0 || y < 0 || x >= w || y >= h || wall(x, y);
    let mut rng = seed.wrapping_add(0x3502).max(1);
    let mut bd = (2, 2, 1, 1);
    let mut bc = (12, 7, -1, 0);
    let mut body = (8, 5);
    let mut rf = ReafferenceField::new(AgencyConfig::new(w as u16, h as u16, 4, seed, mode)).unwrap();
    let mut buf = vec![0u8; (w * h) as usize];
    let (mut pa, mut ok, mut tot, mut wd, mut cross, mut pc_ok, mut pc_tot, mut was_cross) = (None, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, false);
    for t in 0..2_048usize {
        buf.fill(0);
        for y in 0..h { for x in 0..w { if wall(x, y) { buf[(y * w + x) as usize] = 1; } } }
        buf[(bd.1 * w + bd.0) as usize] = 1; buf[(bc.1 * w + bc.0) as usize] = 1; buf[(body.1 * w + body.0) as usize] = 1;
        let fr = SensoryInput::new(w as u16, h as u16, &buf);
        if t == 0 { rf.reconnect(fr).unwrap(); }
        let st = rf.step(Some(fr), pa, true).unwrap();
        let on_cross = body == (bd.0, bd.1) || body == (bc.0, bc.1);
        if t >= 128 {
            tot += 1;
            let hit = st.peak_pos == Some(body);
            if hit { ok += 1; }
            else if st.peak_pos == Some((bd.0, bd.1)) || st.peak_pos == Some((bc.0, bc.1)) { wd += 1; }
            if on_cross { cross += 1; }
            if was_cross && !on_cross { pc_tot += 1; if hit { pc_ok += 1; } }
        }
        was_cross = on_cross;
        // 55% deliberately approach nearest distractor to force frequent 1x1 overlaps (never leaked to rf).
        let act = if t >= 64 && next_u32(&mut rng) % 100 < 55 {
            let tgt = if (bd.0 - body.0).abs() + (bd.1 - body.1).abs() <= (bc.0 - body.0).abs() + (bc.1 - body.1).abs() { (bd.0, bd.1) } else { (bc.0, bc.1) };
            let (dx, dy) = (tgt.0 - body.0, tgt.1 - body.1);
            let want = if dx.abs() >= dy.abs() && dx != 0 { (dx.signum(), 0) } else if dy != 0 { (0, dy.signum()) } else { map_dir((next_u32(&mut rng) % 4) as u16, 0) };
            let k = inv_key(want.0, want.1, rot);
            let (nx, ny) = (body.0 + want.0, body.1 + want.1);
            if solid(nx, ny) { (next_u32(&mut rng) % 4) as u16 } else { k }
        } else { (next_u32(&mut rng) % 4) as u16 };
        let (dx, dy) = map_dir(act, rot);
        if !solid(body.0 + dx, body.1 + dy) { body = (body.0 + dx, body.1 + dy); }
        step_ball(&mut bd, &solid); step_ball(&mut bc, &solid);
        pa = Some(act);
    }

    // (B) Two-hands simultaneous control: 2 controllable 1x1 bodies + 1 autonomous bouncing distractor!
    let (mut h1, mut h2, mut d) = ((4, 5), (12, 5), (8, 2, 1, 1));
    let mut rf2 = ReafferenceField::new(AgencyConfig::new(w as u16, h as u16, 4, seed + 99, mode)).unwrap();
    let (mut pa2, mut th_ok, mut th_tot) = (None, 0u64, 0u64);
    for t in 0..1_024usize {
        buf.fill(0);
        for y in 0..h { for x in 0..w { if wall(x, y) { buf[(y * w + x) as usize] = 1; } } }
        buf[(d.1 * w + d.0) as usize] = 1; buf[(h1.1 * w + h1.0) as usize] = 1; buf[(h2.1 * w + h2.0) as usize] = 1;
        let fr = SensoryInput::new(w as u16, h as u16, &buf);
        if t == 0 { rf2.reconnect(fr).unwrap(); }
        rf2.step(Some(fr), pa2, true).unwrap();
        if t >= 128 && h1 != h2 {
            th_tot += 1;
            let top = rf2.top_agency_cells(2);
            if top.iter().any(|&(x, y, _)| (x, y) == h1) && top.iter().any(|&(x, y, _)| (x, y) == h2) { th_ok += 1; }
        }
        let act = (next_u32(&mut rng) % 4) as u16;
        let (dx, dy) = map_dir(act, rot);
        let n1 = if !solid(h1.0 + dx, h1.1 + dy) { (h1.0 + dx, h1.1 + dy) } else { h1 };
        let n2 = if !solid(h2.0 + dx, h2.1 + dy) { (h2.0 + dx, h2.1 + dy) } else { h2 };
        if n1 != n2 { h1 = n1; h2 = n2; }
        step_ball(&mut d, &solid);
        pa2 = Some(act);
    }
    LocalCrossSeed {
        seed, rotated: rot == 1,
        true_loc_acc: ok as f64 / tot.max(1) as f64, wrong_on_dist_frac: wd as f64 / tot.max(1) as f64,
        end_local_auth: rf.local_gate.authority(), end_ego_auth: rf.ego_gate.authority(),
        cross_events: cross, post_cross_acc: if pc_tot > 0 { pc_ok as f64 / pc_tot as f64 } else { 1.0 },
        two_hands_acc: th_ok as f64 / th_tot.max(1) as f64,
    }
}

// ---------- 3. S35_first_person_ego (ZERO avatar pixel on screen!) ----------
fn run_first_person(seed: u64, mode: Mode) -> FirstPersonSeed {
    const TW: usize = 32; const TH: usize = 24; const VW: usize = 16; const VH: usize = 10;
    const SEG: usize = 1_024;
    let tex = make_texture(TW, TH, seed + 0x3503, 28);
    let mut rng = seed.wrapping_add(0x3503).max(1);
    let mut rf = ReafferenceField::new(AgencyConfig::new(VW as u16, VH as u16, 4, seed, mode)).unwrap();
    let (mut buf, mut cx, mut cy, mut pa) = (vec![0u8; VW * VH], 8i32, 6i32, None);
    let mut db = (12i32, 9i32, 1i32, 1i32); // autonomous moving world distractor
    let (mut es1, mut es2, mut pred_ok, mut pred_tot) = (0.0f32, 0.0f32, 0u64, 0u64);
    for t in 0..(3 * SEG) {
        let (seg, off) = (t / SEG, t % SEG);
        let rot = if seg == 1 { 1u16 } else { 0u16 };
        render_vp(&tex, TW, TH, cx, cy, VW, VH, &mut buf);
        let (dx_v, dy_v) = ((db.0 - cx).rem_euclid(TW as i32), (db.1 - cy).rem_euclid(TH as i32));
        if dx_v < VW as i32 && dy_v < VH as i32 { buf[dy_v as usize * VW + dx_v as usize] = 1; }
        let fr = SensoryInput::new(VW as u16, VH as u16, &buf);
        if t == 0 { rf.reconnect(fr).unwrap(); }
        let st = rf.step(Some(fr), pa, true).unwrap();
        if off >= SEG / 2 && pa.is_some() { pred_tot += 1; if st.pred_ego_shift == st.global_shift { pred_ok += 1; } }
        if t == SEG - 1 { es1 = st.ego_auth; }
        if t == 2 * SEG - 1 { es2 = st.ego_auth; }
        let act = (next_u32(&mut rng) % 4) as u16;
        let (mx, my) = map_dir(act, rot);
        cx += mx; cy += my; // moving camera +mx,+my shifts image by (-mx,-my)
        db.0 = (db.0 + db.2).rem_euclid(TW as i32); db.1 = (db.1 + db.3).rem_euclid(TH as i32);
        pa = Some(act);
    }
    let (es3, ret, hb, end_loc) = (rf.ego_gate.authority(), rf.ego_gate.retractions, rf.ego_gate.handbacks, rf.local_gate.authority());

    // (B) 20% external random jitter mixed into ego-motion.
    let mut rfj = ReafferenceField::new(AgencyConfig::new(VW as u16, VH as u16, 4, seed + 51, mode)).unwrap();
    let (mut jcx, mut jcy, mut jpa, mut j_det, mut j_tot, mut was_jit) = (4i32, 4i32, None, 0u64, 0u64, false);
    for t in 0..1_024usize {
        render_vp(&tex, TW, TH, jcx, jcy, VW, VH, &mut buf);
        let fr = SensoryInput::new(VW as u16, VH as u16, &buf);
        if t == 0 { rfj.reconnect(fr).unwrap(); }
        let st = rfj.step(Some(fr), jpa, true).unwrap();
        if t >= 256 && was_jit { j_tot += 1; if st.exafferent_shift != (0, 0) { j_det += 1; } }
        let act = (next_u32(&mut rng) % 4) as u16;
        let (mx, my) = map_dir(act, 0);
        if next_u32(&mut rng) % 100 < 20 {
            let (mut jx, mut jy) = (((next_u32(&mut rng) % 3) as i32) - 1, ((next_u32(&mut rng) % 3) as i32) - 1);
            if (jx, jy) == (mx, my) { jx = -mx; jy = -my; }
            jcx += jx; jcy += jy; was_jit = true;
        } else { jcx += mx; jcy += my; was_jit = false; }
        jpa = Some(act);
    }

    // (C) Pure random camera saccade (keys ignored -> ego_auth must stay <= 0.10).
    let mut rfs = ReafferenceField::new(AgencyConfig::new(VW as u16, VH as u16, 4, seed + 61, mode)).unwrap();
    let (mut scx, mut scy, mut spa, mut smax) = (2i32, 2i32, None, 0.0f32);
    for t in 0..1_024usize {
        render_vp(&tex, TW, TH, scx, scy, VW, VH, &mut buf);
        let fr = SensoryInput::new(VW as u16, VH as u16, &buf);
        if t == 0 { rfs.reconnect(fr).unwrap(); }
        smax = smax.max(rfs.step(Some(fr), spa, true).unwrap().ego_auth);
        if t % 2 == 0 { scx += ((next_u32(&mut rng) % 3) as i32) - 1; scy += ((next_u32(&mut rng) % 3) as i32) - 1; }
        spa = Some((next_u32(&mut rng) % 4) as u16);
    }

    // (D) Closed-loop first-person beacon centering (0 avatar pixels on screen!).
    let nav = |use_rf: bool| -> u64 {
        let mut nr = seed.wrapping_add(0x3599).max(1);
        let rot = (seed % 2) as u16;
        let mut nrf = ReafferenceField::new(AgencyConfig::new(VW as u16, VH as u16, 4, seed + 71, mode)).unwrap();
        let (mut ncx, mut ncy, mut npa, mut caps) = (0i32, 0i32, None, 0u64);
        let spawn = |r: &mut u64| -> (i32, i32) {
            let ox = ((next_u32(r) % 11) as i32) - 5; let oy = ((next_u32(r) % 7) as i32) - 3;
            if ox == 0 && oy == 0 { (3, 2) } else { (ox, oy) }
        };
        let (mut bx, mut by) = spawn(&mut nr); // beacon offset from viewport center
        let mut nbuf = vec![0u8; VW * VH];
        for t in 0..2_048usize {
            render_vp(&tex, TW, TH, ncx, ncy, VW, VH, &mut nbuf);
            let fr = SensoryInput::new(VW as u16, VH as u16, &nbuf);
            if t == 0 { nrf.reconnect(fr).unwrap(); }
            let st = nrf.step(Some(fr), npa, true).unwrap();
            let act = if !use_rf || st.ego_auth < 0.40 || next_u32(&mut nr) % 20 == 0 {
                (next_u32(&mut nr) % 4) as u16
            } else {
                // Strictly read-only query of ego_self(a): pick action whose world shift moves (bx, by) closest to (0, 0).
                (0..4u16).min_by_key(|&a| {
                    let (_, (sgx, sgy), _) = nrf.query_ego(a).unwrap();
                    (bx + i32::from(sgx)).abs() + (by + i32::from(sgy)).abs()
                }).unwrap()
            };
            let (mx, my) = map_dir(act, rot);
            ncx += mx; ncy += my; bx -= mx; by -= my;
            if bx == 0 && by == 0 { caps += 1; let s = spawn(&mut nr); bx = s.0; by = s.1; }
            else if bx.abs() > 7 || by.abs() > 4 { let s = spawn(&mut nr); bx = s.0; by = s.1; }
            npa = Some(act);
        }
        caps
    };
    FirstPersonSeed {
        seed, end_ego_s1: es1, end_ego_s2: es2, end_ego_s3: es3, ego_retractions: ret, ego_handbacks: hb, end_local_auth: end_loc,
        shift_pred_acc_2h: pred_ok as f64 / pred_tot.max(1) as f64,
        jitter20_ego_auth: rfj.ego_gate.authority(), jitter20_exaff_recall: j_det as f64 / j_tot.max(1) as f64,
        pure_sacc_max_ego: smax, captures_rf: nav(true), captures_rand: nav(false),
    }
}

// ---------- 4. S35_offscreen_occlude (off-screen transit + 4x4 occluder + blind return) ----------
fn run_offscreen_arm(seed: u64, mode: Mode, use_transport: bool) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
    const W: i32 = 16; const H: i32 = 10; const EPS: usize = 24;
    let rot = (seed % 2) as u16;
    let mut cfg = AgencyConfig::new(W as u16, H as u16, 4, seed + 0x3504, mode);
    cfg.use_transport = use_transport;
    let mut rf = ReafferenceField::new(cfg).unwrap();
    let mut rng = seed.wrapping_add(0x3504).max(1);
    let mut buf = vec![0u8; (W * H) as usize];
    let solid_in = |x: i32, y: i32| x < 0 || y < 0 || x >= W || y >= H;

    // Warmup in-view with 1 autonomous bouncing distractor so self_local & world_local learn online (0 hard-coded key table!).
    let (mut body, mut dist, mut pa) = ((8i32, 5i32), (12i32, 2i32, 1i32, 1i32), None);
    for t in 0..320usize {
        buf.fill(0); buf[(dist.1 * W + dist.0) as usize] = 1; buf[(body.1 * W + body.0) as usize] = 1;
        let fr = SensoryInput::new(W as u16, H as u16, &buf);
        if t == 0 { rf.reconnect(fr).unwrap(); }
        rf.step(Some(fr), pa, true).unwrap();
        let a = (next_u32(&mut rng) % 4) as u16;
        let (dx, dy) = map_dir(a, rot);
        if !solid_in(body.0 + dx, body.1 + dy) { body = (body.0 + dx, body.1 + dy); }
        step_ball(&mut dist, &solid_in); pa = Some(a);
    }

    // (A) Off-screen transit & re-entry (4..=5 invisible ticks, with active in-view distractor!).
    let (mut off_ex, mut off_l1, mut dec_m, mut vc_pre, mut vc_min) = (0u64, 0u64, 0.0f64, 0.0f64, 0.0f64);
    let dist_box = |x: i32, y: i32| x < 4 || y < 0 || x >= W || y >= H;
    for ep in 0..EPS {
        let y0 = 3 + (ep as i32 % 4);
        let dy_off = if ep % 2 == 0 { -1 } else { 1 };
        let mut bx = 3i32; let mut by = y0; let mut d = (11, 2 + (ep as i32 % 6), 1, 1);
        let render = |b: &mut [u8], bx: i32, by: i32, d: (i32,i32,i32,i32)| {
            b.fill(0); b[(d.1 * W + d.0) as usize] = 1;
            if bx >= 0 && by >= 0 && bx < W && by < H { b[(by * W + bx) as usize] = 1; }
        };
        render(&mut buf, bx, by, d); rf.reconnect(SensoryInput::new(W as u16, H as u16, &buf)).unwrap();
        // In-view stepping with turns to anchor belief cleanly -> exit off-screen (-1, -2, shift y, -1) -> re-enter (0, y1).
        let seq = [(-1,0),(0,dy_off),(-1,0),(0,-dy_off),(-1,0), (-1,0),(-1,0),(0,dy_off),(1,0), (1,0)];
        let (mut p_a, mut ep_pre, mut ep_min) = (None, 0.0f32, 1.0f32);
        for (si, &(mx, my)) in seq.iter().enumerate() {
            let st = rf.step(Some(SensoryInput::new(W as u16, H as u16, &buf)), p_a, false).unwrap();
            if si == 5 { ep_pre = st.vis_conf; }
            if si > 5 { ep_min = ep_min.min(st.vis_conf); }
            let k = inv_key(mx, my, rot);
            bx += mx; by += my; step_ball(&mut d, &dist_box);
            render(&mut buf, bx, by, d);
            p_a = Some(k);
        }
        // Re-entry tick! Body just arrived back at (0, y0 + dy_off).
        let _ = rf.step(Some(SensoryInput::new(W as u16, H as u16, &buf)), p_a, false).unwrap();
        let y1 = y0 + dy_off;
        if let Some((px, py, _)) = rf.pre_belief_peak() {
            if (px, py) == (0, y1) { off_ex += 1; }
            if (px - 0).abs() + (py - y1).abs() <= 1 { off_l1 += 1; }
        }
        let decoy_y = if y1 <= 4 { 8 } else { 1 };
        dec_m += f64::from(rf.pre_belief_at(0, y1) - rf.pre_belief_at(0, decoy_y));
        vc_pre += f64::from(ep_pre); vc_min += f64::from(ep_min);
    }

    // (B) Opaque lit 4x4 occluder transit (x in 6..=9, y in 3..=6, all 1s) + active distractor!
    let is_occ = |x: i32, y: i32| (6..=9).contains(&x) && (3..=6).contains(&y);
    let dist_occ = |x: i32, y: i32| x < 0 || y < 0 || x >= W || y >= H || (5..=10).contains(&x) && (2..=7).contains(&y);
    let mut occ_ex = 0u64;
    for ep in 0..EPS {
        let y0 = if ep % 2 == 0 { 4 } else { 5 };
        let dy_in = if ep % 4 < 2 { -1 } else { 1 };
        let (mut bx, mut by, mut d) = (3i32, y0, (13, 1 + (ep as i32 % 7), -1, 1));
        let render = |b: &mut [u8], bx: i32, by: i32, d: (i32,i32,i32,i32)| {
            b.fill(0);
            for y in 0..H { for x in 0..W { if is_occ(x, y) { b[(y * W + x) as usize] = 1; } } }
            b[(d.1 * W + d.0) as usize] = 1; b[(by * W + bx) as usize] = 1;
        };
        render(&mut buf, bx, by, d); rf.reconnect(SensoryInput::new(W as u16, H as u16, &buf)).unwrap();
        // Anchor (3->4->shift->5) then enter opaque 4x4 (6->7->dy_in->8->9) then emerge at (10, y0+dy_in)!
        let seq = [(1,0),(0,1),(1,0),(0,-1), (1,0),(1,0),(0,dy_in),(1,0),(1,0), (1,0)];
        let mut p_a = None;
        for &(mx, my) in &seq {
            rf.step(Some(SensoryInput::new(W as u16, H as u16, &buf)), p_a, false).unwrap();
            bx += mx; by += my; step_ball(&mut d, &dist_occ);
            render(&mut buf, bx, by, d);
            p_a = Some(inv_key(mx, my, rot));
        }
        rf.step(Some(SensoryInput::new(W as u16, H as u16, &buf)), p_a, false).unwrap();
        if rf.pre_belief_peak().is_some_and(|(px, py, _)| (px, py) == (10, y0 + dy_in)) { occ_ex += 1; }
    }

    // (C) Blind return-to-view from x = -2/-3 (left) or x = 17/18 (right) using ONLY belief_peak + query_local!
    let (mut ret_rf, mut ret_rnd) = (0u64, 0u64);
    for ep in 0..EPS {
        let right_side = ep % 2 == 1;
        let depth = 2 + (ep as i32 % 2); // 2 or 3 cells off-screen
        let y0 = 3 + (ep as i32 % 4);
        let dir_out = if right_side { 1 } else { -1 };
        let (mut bx, mut by) = (if right_side { W - 3 } else { 2 }, y0);
        let render = |b: &mut [u8], bx: i32, by: i32| {
            b.fill(0); if bx >= 0 && by >= 0 && bx < W && by < H { b[(by * W + bx) as usize] = 1; }
        };
        render(&mut buf, bx, by); rf.reconnect(SensoryInput::new(W as u16, H as u16, &buf)).unwrap();
        let mut exit_seq = vec![(dir_out, 0), (0, 1), (dir_out, 0), (0, -1)];
        for _ in 0..depth { exit_seq.push((dir_out, 0)); }
        let mut p_a = None;
        for &(mx, my) in &exit_seq {
            rf.step(Some(SensoryInput::new(W as u16, H as u16, &buf)), p_a, false).unwrap();
            bx += mx; by += my; render(&mut buf, bx, by); p_a = Some(inv_key(mx, my, rot));
        }
        let (mut rbx, mut rby) = (bx, by);
        let (mut ok_f, mut ok_r) = (false, false);
        for _ in 0..8 {
            let st = rf.step(Some(SensoryInput::new(W as u16, H as u16, &buf)), p_a, false).unwrap();
            if bx >= 0 && bx < W && by >= 0 && by < H { ok_f = true; break; }
            let act = if let Some((px, py)) = st.peak_pos {
                (0..4u16).min_by_key(|&a| {
                    let (_, (dx, dy), _) = rf.query_local(a).unwrap();
                    let (nx, ny) = (px + dx, py + dy);
                    let ox = if nx < 0 { -nx } else if nx >= W { nx - (W - 1) } else { 0 };
                    let oy = if ny < 0 { -ny } else if ny >= H { ny - (H - 1) } else { 0 };
                    ox + oy
                }).unwrap()
            } else { (next_u32(&mut rng) % 4) as u16 };
            let (dx, dy) = map_dir(act, rot);
            bx = (bx + dx).clamp(-4, W + 3); by = (by + dy).clamp(-4, H + 3);
            render(&mut buf, bx, by); p_a = Some(act);
            if bx >= 0 && bx < W && by >= 0 && by < H { ok_f = true; break; }
        }
        for _ in 0..8 {
            let (dx, dy) = map_dir((next_u32(&mut rng) % 4) as u16, rot);
            rbx = (rbx + dx).clamp(-4, W + 3); rby = (rby + dy).clamp(-4, H + 3);
            if rbx >= 0 && rbx < W && rby >= 0 && rby < H { ok_r = true; break; }
        }
        if ok_f { ret_rf += 1; }
        if ok_r { ret_rnd += 1; }
    }
    let n = EPS as f64;
    (off_ex as f64 / n, off_l1 as f64 / n, dec_m / n, vc_pre / n, vc_min / n, occ_ex as f64 / n, ret_rf as f64 / n, ret_rnd as f64 / n)
}

fn run_offscreen(seed: u64, mode: Mode) -> OffscreenSeed {
    let (oe, ol, dm, vp, vm, ce, br, brnd) = run_offscreen_arm(seed, mode, true);
    let (ont, _, _, _, _, cnt, _, _) = run_offscreen_arm(seed, mode, false);
    OffscreenSeed { seed, rotated: seed % 2 == 1, off_exact: oe, off_l1_le1: ol, off_no_trans: ont, off_decoy_margin: dm, off_vis_conf_pre: vp, off_vis_conf_min: vm, occ_exact: ce, occ_no_trans: cnt, blind_ret_rf: br, blind_ret_rand: brnd }
}

// ---------- 5. S35_arcade_agency_probe (real 16x9 continuous subpixel ArcadeWorld!) ----------
fn run_arcade_probe(kind: CourtKind, seed: u64, mode: Mode) -> ArcadeAgencySeed {
    const TICKS: usize = 8_192;
    let mut w = ArcadeWorld::new(kind, true, seed);
    let mut cfg = AgencyConfig::new(w.width(), w.height(), w.num_actions(), seed + 0x3505, mode);
    cfg.base_hold = 6;
    let mut rf = ReafferenceField::new(cfg).unwrap();
    let mut buf = vec![0u8; RETINA_LEN];
    rf.reconnect(w.sensory_view(&mut buf)).unwrap();
    let mut rng = seed.wrapping_add(0x3505).max(1);
    let (mut pa, mut hold_k, mut hold_left) = (None, 0u16, 0u8);
    let (mut phit, mut bfp, mut pres, mut tot, mut mla) = (0u64, 0u64, 0u64, 0u64, 0.0f32);
    for t in 0..TICKS {
        let fr = w.sensory_view(&mut buf);
        let st = rf.step(Some(fr), pa, true).unwrap();
        mla = mla.max(st.local_auth);
        if t >= 1_024 {
            tot += 1;
            if let Some((px, py)) = st.peak_pos {
                pres += 1;
                let (pcells, (bx, by)) = w.observer_paddle_ball_cells();
                let on_p = pcells.iter().any(|&(cx, cy)| (px - cx).abs() + (py - cy).abs() <= 1);
                if on_p { phit += 1; } else if (px - bx).abs() + (py - by).abs() <= 1 { bfp += 1; }
            }
        }
        if hold_left == 0 { hold_k = (next_u32(&mut rng) % 3) as u16; hold_left = 6 + (next_u32(&mut rng) % 7) as u8; }
        hold_left -= 1;
        let rec = w.step(hold_k).unwrap();
        pa = Some(rec.accepted_key);
    }
    let n = tot.max(1) as f64;
    ArcadeAgencySeed {
        seed, court: kind.label().into(),
        paddle_hit_rate: phit as f64 / n, ball_fp_rate: bfp as f64 / n, peak_present_frac: pres as f64 / n,
        end_local_auth: rf.local_gate.authority(), max_local_auth: mla,
        local_wins: rf.local_gate.wins, local_losses: rf.local_gate.losses,
    }
}

// ---------- 6. S35_ro_ckpt ----------
fn run_ro_ckpt(seed: u64, mode: Mode) -> RoCkptSeed {
    let mut rf = ReafferenceField::new(AgencyConfig::new(16, 10, 4, seed, mode)).unwrap();
    let mut buf = vec![0u8; 160]; let mut rng = seed.wrapping_add(0x35ff).max(1);
    let mut ok = true;
    buf[5 * 16 + 8] = 1; rf.reconnect(SensoryInput::new(16, 10, &buf)).unwrap();
    // Actionless check: prev_action = None -> strictly 0 action_updates!
    for t in 0..32usize {
        buf.fill(0); buf[((2 + t) % 10) * 16 + ((3 + t) % 16)] = 1;
        rf.step(Some(SensoryInput::new(16, 10, &buf)), None, true).unwrap();
    }
    if rf.action_updates != 0 { ok = false; }
    let (mut x, mut y, mut pa) = (8i32, 5i32, None);
    for t in 0..128usize {
        buf.fill(0); buf[(y * 16 + x) as usize] = 1;
        rf.step(Some(SensoryInput::new(16, 10, &buf)), pa, true).unwrap();
        let a = (next_u32(&mut rng) % 4) as u16;
        let (dx, dy) = map_dir(a, 0); x = (x + dx).clamp(0, 15); y = (y + dy).clamp(0, 9);
        pa = if t == 60 { rf.step(None, None, true).unwrap(); None } else { Some(a) };
    }
    let snap = rf.save_bytes().unwrap();
    for c in 0..4 { let _ = rf.query_local(c).unwrap(); let _ = rf.query_ego(c).unwrap(); }
    if rf.save_bytes().unwrap() != snap { ok = false; }
    let mut cp = ReafferenceField::load_bytes(&snap).unwrap();
    for t in 0..64usize {
        buf.fill(0); buf[(y * 16 + x) as usize] = 1;
        let inp = (t != 23).then_some(SensoryInput::new(16, 10, &buf));
        if rf.step(inp, pa, true).unwrap() != cp.step(inp, pa, true).unwrap() { ok = false; }
        let a = (next_u32(&mut rng) % 4) as u16;
        let (dx, dy) = map_dir(a, 0); x = (x + dx).clamp(0, 15); y = (y + dy).clamp(0, 9);
        pa = inp.map(|_| a);
    }
    if rf.save_bytes().unwrap() != cp.save_bytes().unwrap() { ok = false; }
    RoCkptSeed { seed, ok }
}

fn bench_tp(mode: Mode, label: &str, ego: bool) -> TpRow {
    const TICKS: usize = 8_192;
    let mut rf = ReafferenceField::new(AgencyConfig::new(16, 10, 4, 4140, mode)).unwrap();
    let tex = make_texture(32, 24, 4140, 28);
    let (mut buf, mut rng, mut cx, mut cy, mut bx, mut by, mut pa) = (vec![0u8; 160], 4140u64, 4i32, 4i32, 8i32, 5i32, None);
    let t0 = Instant::now();
    for t in 0..TICKS {
        if ego { render_vp(&tex, 32, 24, cx, cy, 16, 10, &mut buf); }
        else { buf.fill(0); buf[(by * 16 + bx) as usize] = 1; buf[(t % 10) * 16 + (t * 3) % 16] = 1; }
        let fr = SensoryInput::new(16, 10, &buf);
        if t == 0 { rf.reconnect(fr).unwrap(); }
        rf.step(Some(fr), pa, true).unwrap();
        let a = (next_u32(&mut rng) % 4) as u16;
        let (dx, dy) = map_dir(a, 0);
        if ego { cx += dx; cy += dy; } else { bx = (bx + dx).clamp(0, 15); by = (by + dy).clamp(0, 9); }
        pa = Some(a);
    }
    let tps = TICKS as f64 / t0.elapsed().as_secs_f64().max(1e-9);
    TpRow { mode: label.into(), task: if ego { "first_person_16x10" } else { "local_3p_16x10" }.into(), ticks: TICKS, ticks_per_sec: tps, us_per_tick: 1e6 / tps.max(1e-9) }
}

fn pmap<T: Sync, R: Send, F: Fn(&T) -> R + Sync>(items: &[T], th: usize, f: F) -> Vec<R> {
    let n = items.len(); if th <= 1 || n <= 1 { return items.iter().map(f).collect(); }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: Vec<std::sync::Mutex<Option<R>>> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| { for _ in 0..th.min(n) { s.spawn(|| loop { let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed); if i >= n { break; } *out[i].lock().unwrap() = Some(f(&items[i])); }); } });
    out.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage35 {
    ModeStage35 {
        mode: label.into(),
        no_body: pmap(&SEEDS, th, |&s| run_no_body(s, mode)),
        local_cross: pmap(&SEEDS, th, |&s| run_local_cross(s, mode)),
        first_person: pmap(&SEEDS, th, |&s| run_first_person(s, mode)),
        offscreen: pmap(&SEEDS, th, |&s| run_offscreen(s, mode)),
        arcade_wall_bot: pmap(&SEEDS, th, |&s| run_arcade_probe(CourtKind::WallBottom, s, mode)),
        arcade_wall_side: pmap(&SEEDS, th, |&s| run_arcade_probe(CourtKind::WallSide, s, mode)),
        ro_ckpt: pmap(&SEEDS, th, |&s| run_ro_ckpt(s, mode)),
    }
}

fn eval_gates(m: &ModeStage35) -> Vec<GateRow> {
    let mut g = Vec::new();
    let nb_ok = m.no_body.iter().filter(|x| x.max_local_auth <= 0.10 && x.max_ego_auth <= 0.10 && x.jit_max_local_auth <= 0.10 && x.jit_max_ego_auth <= 0.10 && x.auto_max_ego_auth <= 0.10).count();
    g.push(GateRow {
        id: "S35_no_body_zero_agency".into(), pass: nb_ok == 12,
        detail: format!("{nb_ok}/12 (need 12/12); max_loc={:.3} max_ego={:.3} | jit(loc={:.3},ego={:.3}) | autoscroll_ego={:.3}",
            m.no_body.iter().map(|x| x.max_local_auth).fold(0.0f32, f32::max),
            m.no_body.iter().map(|x| x.max_ego_auth).fold(0.0f32, f32::max),
            m.no_body.iter().map(|x| x.jit_max_local_auth).fold(0.0f32, f32::max),
            m.no_body.iter().map(|x| x.jit_max_ego_auth).fold(0.0f32, f32::max),
            m.no_body.iter().map(|x| x.auto_max_ego_auth).fold(0.0f32, f32::max)),
    });
    let lc_ok = m.local_cross.iter().filter(|x| x.true_loc_acc >= 0.92 && x.end_local_auth >= 0.70 && x.end_ego_auth <= 0.10 && x.two_hands_acc >= 0.85).count();
    g.push(GateRow {
        id: "S35_local_cross_agency".into(), pass: lc_ok == 12,
        detail: format!("{lc_ok}/12 (need 12/12); true={:.4} wrong_dist={:.4} loc_auth={:.3} cross={:.1} post_cross={:.4} | two_hands={:.4}",
            mean(m.local_cross.iter().map(|x| x.true_loc_acc)), mean(m.local_cross.iter().map(|x| x.wrong_on_dist_frac)),
            mean(m.local_cross.iter().map(|x| f64::from(x.end_local_auth))),
            mean(m.local_cross.iter().map(|x| x.cross_events as f64)), mean(m.local_cross.iter().map(|x| x.post_cross_acc)),
            mean(m.local_cross.iter().map(|x| x.two_hands_acc))),
    });
    let fp_ok = m.first_person.iter().filter(|x| x.end_ego_s1 >= 0.70 && x.end_ego_s2 >= 0.70 && x.end_ego_s3 >= 0.70 && x.ego_retractions >= 1 && x.ego_handbacks >= 1 && x.end_local_auth <= 0.10 && x.shift_pred_acc_2h >= 0.90 && x.pure_sacc_max_ego <= 0.10 && x.captures_rf >= 3 * x.captures_rand.max(1)).count();
    g.push(GateRow {
        id: "S35_first_person_ego".into(), pass: fp_ok >= 11,
        detail: format!("{fp_ok}/12 (need >=11); ego=[{:.2},{:.2},{:.2}] ret={:.1} hb={:.1} loc={:.3} pred={:.4} jit20(ea={:.2},rec={:.3}) pure_sacc<={:.3} nav={:.1} vs rand={:.1}",
            mean(m.first_person.iter().map(|x| f64::from(x.end_ego_s1))), mean(m.first_person.iter().map(|x| f64::from(x.end_ego_s2))), mean(m.first_person.iter().map(|x| f64::from(x.end_ego_s3))),
            mean(m.first_person.iter().map(|x| x.ego_retractions as f64)), mean(m.first_person.iter().map(|x| x.ego_handbacks as f64)),
            mean(m.first_person.iter().map(|x| f64::from(x.end_local_auth))), mean(m.first_person.iter().map(|x| x.shift_pred_acc_2h)),
            mean(m.first_person.iter().map(|x| f64::from(x.jitter20_ego_auth))), mean(m.first_person.iter().map(|x| x.jitter20_exaff_recall)),
            m.first_person.iter().map(|x| x.pure_sacc_max_ego).fold(0.0f32, f32::max),
            mean(m.first_person.iter().map(|x| x.captures_rf as f64)), mean(m.first_person.iter().map(|x| x.captures_rand as f64))),
    });
    let os_ok = m.offscreen.iter().filter(|x| x.off_exact >= 0.85 && x.off_exact > x.off_no_trans && x.off_decoy_margin >= 0.30 && x.occ_exact >= 0.85 && x.occ_exact > x.occ_no_trans && x.blind_ret_rf >= 0.90 && x.blind_ret_rf > x.blind_ret_rand).count();
    g.push(GateRow {
        id: "S35_offscreen_occlude".into(), pass: os_ok >= 11,
        detail: format!("{os_ok}/12 (need >=11); off={:.4}(no_tr={:.4},decoy_m={:+.3},vc={:.2}->{:.2}) | occ={:.4}(no_tr={:.4}) | blind_ret={:.4} vs rand={:.4}",
            mean(m.offscreen.iter().map(|x| x.off_exact)), mean(m.offscreen.iter().map(|x| x.off_no_trans)),
            mean(m.offscreen.iter().map(|x| x.off_decoy_margin)), mean(m.offscreen.iter().map(|x| x.off_vis_conf_pre)), mean(m.offscreen.iter().map(|x| x.off_vis_conf_min)),
            mean(m.offscreen.iter().map(|x| x.occ_exact)), mean(m.offscreen.iter().map(|x| x.occ_no_trans)),
            mean(m.offscreen.iter().map(|x| x.blind_ret_rf)), mean(m.offscreen.iter().map(|x| x.blind_ret_rand))),
    });
    let aw_ok = m.arcade_wall_bot.iter().filter(|x| x.paddle_hit_rate >= 0.75 && x.ball_fp_rate <= 0.10 && x.end_local_auth >= 0.50).count();
    g.push(GateRow {
        id: "S35_arcade_agency_probe".into(), pass: aw_ok >= 10,
        detail: format!("wall-bot {aw_ok}/12 (need >=10): pad={:.4} ball_fp={:.4} auth={:.3} (w={:.0}/l={:.0}) | wall-side: pad={:.4} ball_fp={:.4} auth={:.3}",
            mean(m.arcade_wall_bot.iter().map(|x| x.paddle_hit_rate)), mean(m.arcade_wall_bot.iter().map(|x| x.ball_fp_rate)),
            mean(m.arcade_wall_bot.iter().map(|x| f64::from(x.end_local_auth))),
            mean(m.arcade_wall_bot.iter().map(|x| x.local_wins as f64)), mean(m.arcade_wall_bot.iter().map(|x| x.local_losses as f64)),
            mean(m.arcade_wall_side.iter().map(|x| x.paddle_hit_rate)), mean(m.arcade_wall_side.iter().map(|x| x.ball_fp_rate)),
            mean(m.arcade_wall_side.iter().map(|x| f64::from(x.end_local_auth)))),
    });
    let ro_ok = m.ro_ckpt.iter().filter(|x| x.ok).count();
    g.push(GateRow { id: "S35_ro_ckpt".into(), pass: ro_ok == 12, detail: format!("ro_ckpt_missing_actionless={ro_ok}/12") });
    g
}

pub fn run_stage35(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let sb = run_mode(Mode::SpikingBinary, "SpikingBinary", threads);
    let ss = run_mode(Mode::SparseScalar, "SparseScalar", threads);
    let tp = vec![
        bench_tp(Mode::SpikingBinary, "SpikingBinary", false),
        bench_tp(Mode::SpikingBinary, "SpikingBinary", true),
        bench_tp(Mode::SparseScalar, "SparseScalar", false),
        bench_tp(Mode::SparseScalar, "SparseScalar", true),
    ];
    let report = Stage35Report {
        prereg_version: "stage3-5-v2-frozen-dbefc9f", seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(),
        gates_spiking_binary: eval_gates(&sb), gates_sparse_scalar_ref: eval_gates(&ss),
        spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp,
    };
    println!("=== Stage 3.5 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary:");
    for g in &report.gates_spiking_binary { println!("  {:<25} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("[REFERENCE ONLY] Mode::SparseScalar:");
    for g in &report.gates_sparse_scalar_ref { println!("  {:<25} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core { println!("  {:<14} {:<19} {:>9.0} ticks/s ({:.2} us/tick)", r.mode, r.task, r.ticks_per_sec, r.us_per_tick); }
    if let Some(path) = out_path {
        if let Some(p) = std::path::Path::new(path).parent() && !p.as_os_str().is_empty() { std::fs::create_dir_all(p).map_err(|e| e.to_string())?; }
        std::fs::write(path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        println!("WROTE {path}");
    }
    Ok(())
}
