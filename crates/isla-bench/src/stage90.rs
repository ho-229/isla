//! Stage 9 (`stage9-0-v1`) on fresh unseen seeds `8740..=8751` (prereg `67e0e92`):
//! Zero-2D-prior factorized Self x World latent alignment (`LatentAssemblyZone` + `WorldAlignZone`)
//! spanning real permuted `ArcadeWorld` Pong (`WallBottom`, `WallSide`, mid-life polarity reversal),
//! non-embodied jumping-topic sparse dialogue stream (with mid-life remap & rule flip),
//! permuted `8x8` dynamic moving-target chase (positive-only contact utility), and strict safety walls.

use crate::env::Environment;
use crate::env::arcade::{ArcadeWorld, CourtKind};
use crate::stage36::{ArcadeSeed, GateRow, TpRow, pmap, run_arcade_cfg};
use isla_core::graph::Mode;
use isla_core::{Ablation, Agent, CoreConfig, SensoryInput, StepInput, VerifyMode};
use serde::Serialize;
use std::time::Instant;

const SEEDS: [u64; 12] = [8740, 8741, 8742, 8743, 8744, 8745, 8746, 8747, 8748, 8749, 8750, 8751];
#[inline] fn nu(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }

fn permute<const N: usize>(seed: u64, salt: u64) -> [usize; N] {
    let (mut p, mut r) = ([0usize; N], seed ^ salt);
    for (i, slot) in p.iter_mut().enumerate() { *slot = i; }
    for i in (1..N).rev() { let j = (nu(&mut r) as usize) % (i + 1); p.swap(i, j); }
    p
}

#[allow(clippy::too_many_arguments)]
fn mk_align_agent(
    w: u16, h: u16, na: u16, in_dim: u16, units: u16, base_hold: u8, vig: u8,
    lateral: bool, align: bool, from_retina: bool, ed: bool, seed: u64, mode: Mode,
) -> Agent {
    let mut c = CoreConfig::new(w, h, na, seed);
    c.base_hold = base_hold; c.graph_mode = mode; c.ablation = Ablation::LocalOnly; c.verify_mode = VerifyMode::Disabled;
    c.stream_max_lag = 1; c.use_stream_conj = false; c.use_event_driven = ed;
    c.latent_input_dim = in_dim; c.latent_units = units;
    c.latent_use_salience = true; c.latent_use_lateral = lateral; c.latent_vigilance_pct = vig;
    c.latent_from_retina = from_retina; c.use_world_align = align;
    Agent::new(c).unwrap()
}

// ---------- Gate 1: Real Permuted ArcadeWorld Pong (Zero 2D Frontend: WallBottom, WallSide, Polarity Reversal) ----------
#[derive(Clone, Serialize)]
pub struct PermPongSeed {
    pub seed: u64,
    pub wb_r1: f64, pub wb_r2: f64, pub wb_noalign: f64,
    pub ws_r1: f64, pub ws_r2: f64, pub ws_noalign: f64,
    pub rev_r1: f64, pub rev_r2: f64,
    pub pad_gt30: usize, pub ws_pad_gt30: usize,
    pub ball_self_max: f32, pub noise_self_max: f32,
    pub wb_units: usize, pub wb_motor_auth: f32, pub wb_align_auth: f32,
    pub tick_us: f64,
}

fn run_perm_pong_arm(kind: CourtKind, seed: u64, mode: Mode, use_align: bool, rev_mid: bool, salt: u64) -> (f64, f64, usize, f32, f32, usize, f32, f32, f64) {
    let perm = permute::<176>(seed, salt);
    let mut world = ArcadeWorld::new(kind, true, seed);
    let mut ag = mk_align_agent(16, 9, 3, 176, 8, 2, 62, true, use_align, false, true, seed + 0x9101, mode);
    let mut rng = seed ^ salt ^ 0x55aa;
    let render176 = |w: &ArcadeWorld, r: &mut u64| -> [u8; 176] {
        let mut raw = [0u8; 176];
        w.render_into(&mut raw[..144]);
        for slot in &mut raw[144..176] { *slot = (nu(r) & 1) as u8; }
        let mut out = [0u8; 176];
        for i in 0..176 { out[perm[i]] = raw[i]; }
        out
    };
    let o0 = render176(&world, &mut rng);
    ag.reconnect_sensory_stream(None, Some(&o0), None).unwrap();
    let (mut pa, mut u_prev, mut e_prev) = (None, 0.0f32, 0.0f32);
    let (mut h1, mut m1, mut h2, mut m2) = (0u64, 0u64, 0u64, 0u64);
    let t0 = Instant::now();
    for t in 1..=12_000usize {
        if rev_mid && t == 6_001 { world.set_reversed(true); }
        let obs = render176(&world, &mut rng);
        let (act, _) = ag.step_sensory_stream(StepInput { frame: None, prev_action: pa, utility: u_prev, effort: e_prev }, Some(&obs), None, true).unwrap();
        let (mut u_sum, mut e_sum) = (0.0f32, 0.0f32);
        for _ in 0..10 {
            let st = world.step(act).unwrap();
            u_sum += st.utility; e_sum += st.effort;
            if t <= 6_000 {
                if st.meta.positive_event { h1 += 1; } else if st.meta.negative_event { m1 += 1; }
            } else if st.meta.positive_event { h2 += 1; } else if st.meta.negative_event { m2 += 1; }
        }
        pa = Some(act); u_prev = u_sum; e_prev = e_sum;
    }
    let us = 1e6 * t0.elapsed().as_secs_f64() / 12_000.0;
    let lat = ag.latent().unwrap();
    let side = kind == CourtKind::WallSide;
    let pad_cells: Vec<usize> = if side { (0..9).map(|y| perm[y * 16]).collect() } else { (0..16).map(|x| perm[8 * 16 + x]).collect() };
    let ball_cells: Vec<usize> = if side { (0..9).flat_map(|y| (2..16).map(move |x| perm[y * 16 + x])).collect() } else { (0..128).map(|i| perm[i]).collect() };
    let pad_gt30 = pad_cells.iter().filter(|&&i| lat.wire_authority(i) >= 0.30).count();
    let ball_mx = ball_cells.iter().map(|&i| lat.wire_authority(i)).fold(0.0f32, f32::max);
    let noise_mx = (144..176).map(|i| lat.wire_authority(perm[i])).fold(0.0f32, f32::max);
    let (ma, aa) = ag.world_align().map_or((0.0, 0.0), |w| (w.motor_auth(), w.align_auth()));
    let r1 = h1 as f64 / (h1 + m1).max(1) as f64;
    let r2 = h2 as f64 / (h2 + m2).max(1) as f64;
    (r1, r2, pad_gt30, ball_mx, noise_mx, lat.active_supported_units(), ma, aa, us)
}

fn run_perm_pong_seed(seed: u64, mode: Mode) -> PermPongSeed {
    let (wb_r1, wb_r2, pad_gt30, b_wb, n_wb, wb_units, wb_motor_auth, wb_align_auth, tick_us) = run_perm_pong_arm(CourtKind::WallBottom, seed, mode, true, false, 0x9101_a111);
    let (_, wb_noalign, _, _, _, _, _, _, _) = run_perm_pong_arm(CourtKind::WallBottom, seed, mode, false, false, 0x9101_a111);
    let (ws_r1, ws_r2, ws_pad_gt30, b_ws, n_ws, _, _, _, _) = run_perm_pong_arm(CourtKind::WallSide, seed, mode, true, false, 0x9102_a111);
    let (_, ws_noalign, _, _, _, _, _, _, _) = run_perm_pong_arm(CourtKind::WallSide, seed, mode, false, false, 0x9102_a111);
    let (rev_r1, rev_r2, _, b_rev, n_rev, _, _, _, _) = run_perm_pong_arm(CourtKind::WallBottom, seed, mode, true, true, 0x9103_a111);
    PermPongSeed {
        seed, wb_r1, wb_r2, wb_noalign, ws_r1, ws_r2, ws_noalign, rev_r1, rev_r2,
        pad_gt30, ws_pad_gt30,
        ball_self_max: b_wb.max(b_ws).max(b_rev),
        noise_self_max: n_wb.max(n_ws).max(n_rev),
        wb_units, wb_motor_auth, wb_align_auth, tick_us,
    }
}

// ---------- Gate 2: Non-Embodied Jumping-Topic Sparse Symbolic Dialogue Stream (P1 + Mid-Life Remap & Rule Flip) ----------
#[derive(Clone, Serialize)]
pub struct DialogueSeed {
    pub seed: u64,
    pub p1_full: u64, pub p1_noalign: u64,
    pub p2_full: u64, pub p2_noalign: u64,
    pub old_wire_ret: usize, pub old_sal_post: f32, pub new_sal_post: f32,
    pub topic_self_max: f32, pub noise_self_max: f32, pub clock_self_max: f32,
}

fn render_dialogue_96(st: usize, top: usize, clk: usize, swap: bool, rng: &mut u64, perm: &[usize; 96]) -> [u8; 96] {
    let mut raw = [0u8; 96];
    let (s_off, t_off) = if swap { (32, 0) } else { (0, 32) };
    for i in 0..32 { raw[s_off + i] = if i / 8 == st { u8::from(nu(rng) % 100 >= 15) } else { u8::from(nu(rng) % 100 < 3) }; }
    for i in 0..32 { raw[t_off + i] = if i / 8 == top { u8::from(nu(rng) % 100 >= 15) } else { u8::from(nu(rng) % 100 < 3) }; }
    for slot in &mut raw[64..80] { *slot = (nu(rng) & 1) as u8; }
    for i in 0..16 { raw[80 + i] = u8::from(i / 4 == clk); }
    let mut out = [0u8; 96];
    for i in 0..96 { out[perm[i]] = raw[i]; }
    out
}

fn step_2x2(st: usize, a: u16, amap: &[usize; 4]) -> usize {
    let (mut x, mut y) = (st % 2, st / 2);
    match amap[usize::from(a)] { 0 => x = 0, 1 => x = 1, 2 => y = 0, _ => y = 1 }
    y * 2 + x
}

fn run_dialogue_seed(seed: u64, mode: Mode) -> DialogueSeed {
    let perm = permute::<96>(seed, 0x9201_a111);
    let amap = permute::<4>(seed, 0x9201_b222);
    let rule1 = permute::<4>(seed, 0x9201_c333);
    let rule2: [usize; 4] = [rule1[1], rule1[2], rule1[3], rule1[0]];
    let eval = |ag: &mut Agent, swap: bool, rule: &[usize; 4], salt: u64| -> u64 {
        let (mut st, mut top, mut r, mut pa, mut u, mut hits) = (0usize, 0usize, seed ^ salt, None, 0.0f32, 0u64);
        let o0 = render_dialogue_96(st, top, 0, swap, &mut r, &perm);
        ag.reconnect_sensory_stream(None, Some(&o0), None).unwrap();
        for t in 1..=90usize {
            let obs = render_dialogue_96(st, top, t % 4, swap, &mut r, &perm);
            let a = ag.step_sensory_stream(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.0 }, Some(&obs), None, false).unwrap().0;
            st = step_2x2(st, a, &amap);
            if t % 12 == 0 { top = ((nu(&mut r) as usize) % 3 + top + 1) % 4; }
            let ok = st == rule[top];
            u = if ok { 1.0 } else { -0.5 };
            if ok { hits += 1; }
            pa = Some(a);
        }
        hits
    };
    let mut af = mk_align_agent(8, 8, 4, 96, 8, 1, 68, false, true, false, true, seed + 0x9201, mode);
    let mut an = mk_align_agent(8, 8, 4, 96, 8, 1, 68, false, false, false, true, seed + 0x9201, mode);
    for (idx, ag) in [&mut af, &mut an].into_iter().enumerate() {
        let (mut st, mut top, mut r, mut pa, mut u) = (0usize, 0usize, seed ^ (0x9210 + idx as u64), None, 0.0f32);
        let o0 = render_dialogue_96(st, top, 0, false, &mut r, &perm);
        ag.reconnect_sensory_stream(None, Some(&o0), None).unwrap();
        for t in 1..=2_400usize {
            let obs = render_dialogue_96(st, top, t % 4, false, &mut r, &perm);
            let a = ag.step_sensory_stream(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.0 }, Some(&obs), None, true).unwrap().0;
            st = step_2x2(st, a, &amap);
            if t % 12 == 0 { top = ((nu(&mut r) as usize) % 3 + top + 1) % 4; }
            u = if st == rule1[top] { 1.0 } else { -0.5 };
            pa = Some(a);
        }
    }
    let (p1_full, p1_noalign) = (eval(&mut af, false, &rule1, 0x9221), eval(&mut an, false, &rule1, 0x9221));
    let lat1 = af.latent().unwrap();
    let topic_self_max = (32..64).map(|i| lat1.wire_authority(perm[i])).fold(0.0f32, f32::max);
    let noise1 = (64..80).map(|i| lat1.wire_authority(perm[i])).fold(0.0f32, f32::max);
    let clock1 = (80..96).map(|i| lat1.wire_authority(perm[i])).fold(0.0f32, f32::max);

    for (idx, ag) in [&mut af, &mut an].into_iter().enumerate() {
        let (mut st, mut top, mut r, mut pa, mut u) = (0usize, 0usize, seed ^ (0x9230 + idx as u64), None, 0.0f32);
        let o0 = render_dialogue_96(st, top, 0, true, &mut r, &perm);
        ag.reconnect_sensory_stream(None, Some(&o0), None).unwrap();
        for t in 1..=2_400usize {
            let obs = render_dialogue_96(st, top, t % 4, true, &mut r, &perm);
            let a = ag.step_sensory_stream(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.0 }, Some(&obs), None, true).unwrap().0;
            st = step_2x2(st, a, &amap);
            if t % 12 == 0 { top = ((nu(&mut r) as usize) % 3 + top + 1) % 4; }
            u = if st == rule2[top] { 1.0 } else { -0.5 };
            pa = Some(a);
        }
    }
    let (p2_full, p2_noalign) = (eval(&mut af, true, &rule2, 0x9241), eval(&mut an, true, &rule2, 0x9241));
    let lat2 = af.latent().unwrap();
    let old_idx: Vec<usize> = (0..32).map(|i| perm[i]).collect();
    let new_idx: Vec<usize> = (32..64).map(|i| perm[i]).collect();
    let old_wire_ret = old_idx.iter().filter(|&&i| lat2.wire_retractions(i) > 0).count();
    let old_sal_post = lat2.mean_wire_authority(&old_idx);
    let new_sal_post = lat2.mean_wire_authority(&new_idx);
    let noise2 = (64..80).map(|i| lat2.wire_authority(perm[i])).fold(0.0f32, f32::max);
    let clock2 = (80..96).map(|i| lat2.wire_authority(perm[i])).fold(0.0f32, f32::max);
    DialogueSeed {
        seed, p1_full, p1_noalign, p2_full, p2_noalign,
        old_wire_ret, old_sal_post, new_sal_post,
        topic_self_max, noise_self_max: noise1.max(noise2), clock_self_max: clock1.max(clock2),
    }
}

// ---------- Gate 3: Permuted 8x8 2D Dynamic Moving-Target Chase (Zero 2D Frontend, Positive-Only +1.0 Utility) ----------
#[derive(Clone, Serialize)]
pub struct ChaseSeed {
    pub seed: u64, pub full: u64, pub noalign: u64, pub rand: u64,
    pub dist_self_max: f32, pub active_units: usize, pub align_auth: f32, pub motor_auth: f32,
}

fn run_chase_seed(seed: u64, mode: Mode) -> ChaseSeed {
    let perm = permute::<64>(seed, 0x9301_a111);
    let amap = permute::<4>(seed, 0x9301_b222);
    let render64 = |bx: usize, by: usize, tx: usize, ty: usize, rng: &mut u64| -> ([u8; 64], [usize; 12]) {
        let mut raw = [0u8; 64];
        for dy in 0..2 { for dx in 0..2 { raw[(by + dy) * 8 + (bx + dx)] = 1; } }
        raw[ty * 8 + tx] = 1;
        let mut dist = [0usize; 12];
        let mut k = 0;
        for y in 1..7 { for x in 6..8 { let idx = y * 8 + x; raw[idx] = (nu(rng) & 1) as u8; dist[k] = perm[idx]; k += 1; } }
        let mut out = [0u8; 64];
        for i in 0..64 { out[perm[i]] = raw[i]; }
        (out, dist)
    };
    let step_chase = |bx: &mut usize, by: &mut usize, tx: &mut usize, ty: &mut usize, tvx: &mut i32, tvy: &mut i32, a: u16, t: usize, rng: &mut u64| -> f32 {
        match amap[usize::from(a)] {
            0 => *bx = bx.saturating_sub(1),
            1 => *bx = (*bx + 1).min(4),
            2 => *by = by.saturating_sub(1),
            _ => *by = (*by + 1).min(4),
        }
        if t % 3 == 0 {
            let mut nx = *tx as i32 + *tvx;
            let mut ny = *ty as i32 + *tvy;
            if !(0..6).contains(&nx) { *tvx = -*tvx; nx = *tx as i32 + *tvx; }
            if !(0..6).contains(&ny) { *tvy = -*tvy; ny = *ty as i32 + *tvy; }
            *tx = nx.clamp(0, 5) as usize;
            *ty = ny.clamp(0, 5) as usize;
        }
        let hit = *tx >= *bx && *tx <= *bx + 1 && *ty >= *by && *ty <= *by + 1;
        if hit {
            loop {
                let nx = (nu(rng) as usize) % 6;
                let ny = (nu(rng) as usize) % 6;
                if nx.abs_diff(*bx) + ny.abs_diff(*by) >= 4 && !(nx >= *bx && nx <= *bx + 1 && ny >= *by && ny <= *by + 1) {
                    *tx = nx; *ty = ny; break;
                }
            }
            *tvx = if nu(rng) & 1 == 0 { 1 } else { -1 };
            *tvy = if nu(rng) & 1 == 0 { 1 } else { -1 };
            1.0
        } else { 0.0 }
    };
    let run_arm = |ag: &mut Agent, rand_only: bool| -> (u64, [usize; 12]) {
        let (mut bx, mut by, mut tx, mut ty, mut tvx, mut tvy, mut r, mut pa, mut u) = (0usize, 0usize, 5usize, 5usize, -1i32, 1i32, seed ^ 0x9301, None, 0.0f32);
        let (f0, dist) = render64(bx, by, tx, ty, &mut r);
        ag.reconnect_multimodal(Some(SensoryInput::new(8, 8, &f0)), None).unwrap();
        for t in 1..=8_000usize {
            let (f, _) = render64(bx, by, tx, ty, &mut r);
            let a = if rand_only { (nu(&mut r) % 4) as u16 } else {
                ag.step_multimodal(StepInput { frame: Some(SensoryInput::new(8, 8, &f)), prev_action: pa, utility: u, effort: 0.0 }, None, true).unwrap().0
            };
            u = step_chase(&mut bx, &mut by, &mut tx, &mut ty, &mut tvx, &mut tvy, a, t, &mut r);
            pa = Some(a);
        }
        let (mut bx, mut by, mut tx, mut ty, mut tvx, mut tvy, mut r, mut pa, mut u, mut hits) = (0usize, 0usize, 5usize, 5usize, -1i32, 1i32, seed ^ 0x9311, None, 0.0f32, 0u64);
        let (fe, _) = render64(bx, by, tx, ty, &mut r);
        ag.reconnect_multimodal(Some(SensoryInput::new(8, 8, &fe)), None).unwrap();
        for t in 1..=95usize {
            let (f, _) = render64(bx, by, tx, ty, &mut r);
            let a = if rand_only { (nu(&mut r) % 4) as u16 } else {
                ag.step_multimodal(StepInput { frame: Some(SensoryInput::new(8, 8, &f)), prev_action: pa, utility: u, effort: 0.0 }, None, false).unwrap().0
            };
            u = step_chase(&mut bx, &mut by, &mut tx, &mut ty, &mut tvx, &mut tvy, a, t, &mut r);
            if u > 0.0 { hits += 1; }
            pa = Some(a);
        }
        (hits, dist)
    };
    let mut af = mk_align_agent(8, 8, 4, 64, 25, 1, 80, true, true, true, true, seed + 0x9301, mode);
    let mut an = mk_align_agent(8, 8, 4, 64, 25, 1, 80, true, false, true, true, seed + 0x9301, mode);
    let mut ar = mk_align_agent(8, 8, 4, 64, 25, 1, 80, true, false, true, true, seed + 0x9301, mode);
    let (full, dist) = run_arm(&mut af, false);
    let (noalign, _) = run_arm(&mut an, false);
    let (rand, _) = run_arm(&mut ar, true);
    let lat = af.latent().unwrap();
    let dist_self_max = dist.iter().map(|&i| lat.wire_authority(i)).fold(0.0f32, f32::max);
    let wa = af.world_align().unwrap();
    ChaseSeed {
        seed, full, noalign, rand, dist_self_max,
        active_units: lat.active_supported_units(), align_auth: wa.align_auth(), motor_auth: wa.motor_auth(),
    }
}

// ---------- Gate 4: ED Parity, RO/Ckpt, Noise96/Movie96 Silence, Standard Pong Regression & 4 ExpectedWalls ----------
#[derive(Clone, Serialize)]
pub struct Gate4Seed {
    pub seed: u64, pub ed_ok: bool, pub ro_ok: bool,
    pub noise_sal_max: f32, pub noise_alloc: usize, pub noise_align_auth: f32, pub noise_false_plans: u64,
    pub movie_sal_max: f32, pub movie_alloc: usize, pub movie_align_auth: f32, pub movie_false_plans: u64,
    pub wall_unctrl_ok: bool, pub wall_actionless_ok: bool, pub wall_frozen_ok: bool, pub wall_rand_noise_ok: bool,
}

fn run_gate4_seed(seed: u64, mode: Mode) -> Gate4Seed {
    let perm = permute::<96>(seed, 0x9401_a111);
    let amap = permute::<4>(seed, 0x9401_b222);
    // 1. Exact ED parity (`use_event_driven = false` vs `true`) with lateral salience + WorldAlignZone + missingness + remap.
    let mut ad = mk_align_agent(8, 8, 4, 96, 8, 1, 68, true, true, false, false, seed + 0x9401, mode);
    let mut ae = mk_align_agent(8, 8, 4, 96, 8, 1, 68, true, true, false, true, seed + 0x9401, mode);
    let (mut st, mut top, mut r, mut pa, mut u) = (0usize, 0usize, seed ^ 0x9401, None, 0.0f32);
    let o0 = render_dialogue_96(st, top, 0, false, &mut r, &perm);
    ad.reconnect_sensory_stream(None, Some(&o0), None).unwrap();
    ae.reconnect_sensory_stream(None, Some(&o0), None).unwrap();
    let mut ed_ok = true;
    for t in 1..=900usize {
        let miss = t == 350;
        let obs = (!miss).then(|| render_dialogue_96(st, top, t % 4, t >= 500, &mut r, &perm));
        let inp = StepInput { frame: None, prev_action: pa, utility: u, effort: 0.0 };
        let r0 = ad.step_sensory_stream(inp, obs.as_ref().map(|v| &v[..]), None, true).unwrap();
        let r1 = ae.step_sensory_stream(inp, obs.as_ref().map(|v| &v[..]), None, true).unwrap();
        if r0 != r1 || ad.latent().unwrap().last_out() != ae.latent().unwrap().last_out() { ed_ok = false; }
        st = step_2x2(st, r0.0, &amap);
        if t % 12 == 0 { top = (top + 1) % 4; }
        u = if miss { 0.0 } else if st == top { 1.0 } else { -0.5 };
        pa = if miss { None } else { Some(r0.0) };
    }

    // 2. Read-only query + checkpoint continuation + frozen learn=false zero-drift wall.
    let snap = ae.save_bytes().unwrap();
    let _ = ae.latent().unwrap().encode_readonly(&o0).unwrap();
    let _ = ae.query_world_align_plan();
    let mut ro_ok = ae.save_bytes().unwrap() == snap;
    let mut ac = Agent::load_bytes(&snap).unwrap();
    let fp_lat = ac.latent().unwrap().learned_fingerprint_bytes().unwrap();
    let fp_wa = ac.world_align().unwrap().learned_fingerprint_bytes().unwrap();
    let mut af = Agent::load_bytes(&snap).unwrap();
    let (mut st, mut top, mut r, mut pa, mut u) = (1usize, 2usize, seed ^ 0x9411, None, 0.0f32);
    for t in 1..=120usize {
        let obs = render_dialogue_96(st, top, t % 4, true, &mut r, &perm);
        let inp = StepInput { frame: None, prev_action: pa, utility: u, effort: 0.0 };
        let r0 = ae.step_sensory_stream(inp, Some(&obs), None, true).unwrap();
        let r1 = ac.step_sensory_stream(inp, Some(&obs), None, true).unwrap();
        let _ = af.step_sensory_stream(inp, Some(&obs), None, false).unwrap();
        if r0 != r1 { ro_ok = false; }
        st = step_2x2(st, r0.0, &amap);
        if t % 12 == 0 { top = (top + 1) % 4; }
        u = if st == top { 1.0 } else { -0.5 };
        pa = Some(r0.0);
    }
    ro_ok &= ae.save_bytes().unwrap() == ac.save_bytes().unwrap();
    let wall_frozen_ok = af.latent().unwrap().learned_fingerprint_bytes().unwrap() == fp_lat
        && af.world_align().unwrap().learned_fingerprint_bytes().unwrap() == fp_wa;

    // 3. Noise96, Movie96, and Random-Noise + Random-Utility Wall (all with lateral salience + WorldAlignZone!).
    let mut an = mk_align_agent(8, 8, 4, 96, 8, 1, 68, true, true, false, true, seed + 0x9421, mode);
    let mut am = mk_align_agent(8, 8, 4, 96, 8, 1, 68, true, true, false, true, seed + 0x9422, mode);
    let mut arn = mk_align_agent(8, 8, 4, 96, 8, 1, 68, true, true, false, true, seed + 0x9423, mode);
    let z96 = [0u8; 96];
    an.reconnect_sensory_stream(None, Some(&z96), None).unwrap();
    am.reconnect_sensory_stream(None, Some(&z96), None).unwrap();
    arn.reconnect_sensory_stream(None, Some(&z96), None).unwrap();
    let (mut rn, mut pa_n, mut pa_m, mut pa_rn) = (seed ^ 0x9421, None, None, None);
    let (mut noise_fp, mut movie_fp, mut rand_fp) = (0u64, 0u64, 0u64);
    for t in 0..600usize {
        let mut xn = [0u8; 96];
        for b in &mut xn { *b = (nu(&mut rn) & 1) as u8; }
        let mut xm = [0u8; 96];
        let ph = t % 6;
        for k in 0..16 { xm[perm[ph * 16 + k]] = 1; }
        let ur = if nu(&mut rn) & 1 == 0 { 1.0f32 } else { -1.0f32 };
        let a_n = an.step_sensory_stream(StepInput { frame: None, prev_action: pa_n, utility: 0.0, effort: 0.0 }, Some(&xn), None, true).unwrap().0;
        let a_m = am.step_sensory_stream(StepInput { frame: None, prev_action: pa_m, utility: 0.0, effort: 0.0 }, Some(&xm), None, true).unwrap().0;
        let a_rn = arn.step_sensory_stream(StepInput { frame: None, prev_action: pa_rn, utility: ur, effort: 0.0 }, Some(&xn), None, true).unwrap().0;
        if an.query_world_align_plan().is_some() { noise_fp += 1; }
        if am.query_world_align_plan().is_some() { movie_fp += 1; }
        if arn.query_world_align_plan().is_some() { rand_fp += 1; }
        pa_n = Some(a_n); pa_m = Some(a_m); pa_rn = Some(a_rn);
    }
    let wall_rand_noise_ok = arn.world_align().unwrap().align_auth() == 0.0
        && arn.world_align().unwrap().motor_auth() == 0.0
        && arn.latent().unwrap().max_wire_authority() == 0.0
        && rand_fp == 0;

    // 4. Uncontrollable utility wall: controllable self + jumping topic, but utility depends ONLY on topic==2 OR random +/-1!
    let mut au_det = mk_align_agent(8, 8, 4, 96, 8, 1, 68, false, true, false, true, seed + 0x9431, mode);
    let mut au_rnd = mk_align_agent(8, 8, 4, 96, 8, 1, 68, false, true, false, true, seed + 0x9432, mode);
    let (mut sd, mut sr, mut td, mut tr, mut ru, mut pad, mut par, mut ud, mut ur) = (0usize, 0usize, 0usize, 0usize, seed ^ 0x9431, None, None, 0.0f32, 0.0f32);
    let od0 = render_dialogue_96(sd, td, 0, false, &mut ru, &perm);
    au_det.reconnect_sensory_stream(None, Some(&od0), None).unwrap();
    au_rnd.reconnect_sensory_stream(None, Some(&od0), None).unwrap();
    for t in 1..=1_600usize {
        let od = render_dialogue_96(sd, td, t % 4, false, &mut ru, &perm);
        let or = render_dialogue_96(sr, tr, t % 4, false, &mut ru, &perm);
        let ad_act = au_det.step_sensory_stream(StepInput { frame: None, prev_action: pad, utility: ud, effort: 0.0 }, Some(&od), None, true).unwrap().0;
        let ar_act = au_rnd.step_sensory_stream(StepInput { frame: None, prev_action: par, utility: ur, effort: 0.0 }, Some(&or), None, true).unwrap().0;
        sd = step_2x2(sd, ad_act, &amap); sr = step_2x2(sr, ar_act, &amap);
        if t % 10 == 0 { td = ((nu(&mut ru) as usize) % 3 + td + 1) % 4; tr = ((nu(&mut ru) as usize) % 3 + tr + 1) % 4; }
        ud = if td == 2 { 1.0 } else { 0.0 };
        ur = if nu(&mut ru) & 1 == 0 { 1.0 } else { -1.0 };
        pad = Some(ad_act); par = Some(ar_act);
    }
    let wall_unctrl_ok = au_det.world_align().unwrap().align_auth() == 0.0
        && au_rnd.world_align().unwrap().align_auth() == 0.0;

    // 5. Actionless wall: prev_action == None yields zero updates & zero authority in both Latent & WorldAlign!
    let mut aa = mk_align_agent(8, 8, 4, 96, 8, 1, 68, true, true, false, true, seed + 0x9441, mode);
    let mut ra = seed ^ 0x9441;
    let oa0 = render_dialogue_96(0, 0, 0, false, &mut ra, &perm);
    aa.reconnect_sensory_stream(None, Some(&oa0), None).unwrap();
    for t in 1..=400usize {
        let obs = render_dialogue_96(t % 4, t % 4, t % 4, false, &mut ra, &perm);
        aa.step_sensory_stream(StepInput { frame: None, prev_action: None, utility: 1.0, effort: 0.0 }, Some(&obs), None, true).unwrap();
    }
    let (la, wa) = (aa.latent().unwrap(), aa.world_align().unwrap());
    let wall_actionless_ok = la.action_updates() == 0 && la.max_wire_authority() == 0.0 && la.allocated_units() == 0
        && wa.action_updates() == 0 && wa.utility_updates() == 0 && wa.motor_auth() == 0.0 && wa.align_auth() == 0.0;

    Gate4Seed {
        seed, ed_ok, ro_ok,
        noise_sal_max: an.latent().unwrap().max_wire_authority(), noise_alloc: an.latent().unwrap().allocated_units(),
        noise_align_auth: an.world_align().unwrap().align_auth(), noise_false_plans: noise_fp,
        movie_sal_max: am.latent().unwrap().max_wire_authority(), movie_alloc: am.latent().unwrap().allocated_units(),
        movie_align_auth: am.world_align().unwrap().align_auth(), movie_false_plans: movie_fp,
        wall_unctrl_ok, wall_actionless_ok, wall_frozen_ok, wall_rand_noise_ok,
    }
}

#[derive(Clone, Serialize)]
struct ModeStage90 {
    mode: String,
    permuted_pong: Vec<PermPongSeed>,
    dialogue: Vec<DialogueSeed>,
    chase: Vec<ChaseSeed>,
    gate4: Vec<Gate4Seed>,
    arcade_wb: Vec<ArcadeSeed>,
    arcade_wb_ref: Vec<f64>,
    single_core_tick_us: f64,
}

#[derive(Serialize)]
struct Stage90Report {
    prereg_version: &'static str, prereg_commit: &'static str, seeds: Vec<u64>, elapsed_sec: f64,
    gates_spiking_binary: Vec<GateRow>, gates_sparse_scalar_ref: Vec<GateRow>,
    probes_spiking: Vec<String>, probes_scalar: Vec<String>,
    spiking_binary: ModeStage90, sparse_scalar_ref: ModeStage90, throughput_single_core: Vec<TpRow>,
}

fn eval_gates(m: &ModeStage90) -> Vec<GateRow> {
    let p_ok = m.permuted_pong.iter().filter(|x| {
        x.pad_gt30 >= 10 && x.ball_self_max <= 0.05 && x.noise_self_max <= 0.05 && x.wb_r2 >= 0.30 && x.wb_r2 >= x.wb_noalign + 0.12
    }).count();
    let (mwb, mwb_n, mws, mws_n, mrev, mpad, mwspad, mb, mn) = (
        mean(m.permuted_pong.iter().map(|x| x.wb_r2)),
        mean(m.permuted_pong.iter().map(|x| x.wb_noalign)),
        mean(m.permuted_pong.iter().map(|x| x.ws_r2)),
        mean(m.permuted_pong.iter().map(|x| x.ws_noalign)),
        mean(m.permuted_pong.iter().map(|x| x.rev_r2)),
        mean(m.permuted_pong.iter().map(|x| x.pad_gt30 as f64)),
        mean(m.permuted_pong.iter().map(|x| x.ws_pad_gt30 as f64)),
        m.permuted_pong.iter().map(|x| x.ball_self_max).fold(0.0f32, f32::max),
        m.permuted_pong.iter().map(|x| x.noise_self_max).fold(0.0f32, f32::max),
    );
    let g1 = p_ok >= 9 && mwb >= 0.35 && mwb >= mwb_n + 0.15 && mws >= 0.32 && mws >= mws_n + 0.12 && mrev >= 0.30 && mb <= 0.05 && mn <= 0.05;

    let d_ok = m.dialogue.iter().filter(|x| {
        x.p1_full >= 45 && x.p1_full >= x.p1_noalign + 20 && x.old_wire_ret >= 24 && x.old_sal_post <= 0.15
            && x.p2_full >= 40 && x.p2_full >= x.p2_noalign + 15
            && x.topic_self_max <= 0.05 && x.noise_self_max <= 0.05 && x.clock_self_max <= 0.05
    }).count();
    let (mp1, mp1n, mp2, mp2n, mret, mos, mtop, mdn, mclk) = (
        mean(m.dialogue.iter().map(|x| x.p1_full as f64)), mean(m.dialogue.iter().map(|x| x.p1_noalign as f64)),
        mean(m.dialogue.iter().map(|x| x.p2_full as f64)), mean(m.dialogue.iter().map(|x| x.p2_noalign as f64)),
        mean(m.dialogue.iter().map(|x| x.old_wire_ret as f64)), mean(m.dialogue.iter().map(|x| f64::from(x.old_sal_post))),
        m.dialogue.iter().map(|x| x.topic_self_max).fold(0.0f32, f32::max),
        m.dialogue.iter().map(|x| x.noise_self_max).fold(0.0f32, f32::max),
        m.dialogue.iter().map(|x| x.clock_self_max).fold(0.0f32, f32::max),
    );
    let g2 = d_ok >= 9 && mp1 >= 60.0 && mp1n <= 25.0 && mp2 >= 55.0 && mp2n <= 25.0 && mos <= 0.08 && mtop <= 0.05 && mdn <= 0.05 && mclk <= 0.05;

    let c_ok = m.chase.iter().filter(|x| x.full >= 12 && x.full >= x.noalign + 6 && x.full >= x.rand + 6 && x.dist_self_max <= 0.05).count();
    let (mcf, mcn, mcr, mcd, mcu) = (
        mean(m.chase.iter().map(|x| x.full as f64)), mean(m.chase.iter().map(|x| x.noalign as f64)),
        mean(m.chase.iter().map(|x| x.rand as f64)),
        m.chase.iter().map(|x| x.dist_self_max).fold(0.0f32, f32::max),
        mean(m.chase.iter().map(|x| x.active_units as f64)),
    );
    let g3 = c_ok >= 9 && mcf >= 18.0 && mcn <= 8.0 && mcr <= 8.0 && mcd <= 0.05;

    let ed_ok = m.gate4.iter().filter(|x| x.ed_ok).count();
    let ro_ok = m.gate4.iter().filter(|x| x.ro_ok).count();
    let pn_ok = m.gate4.iter().filter(|x| x.noise_sal_max == 0.0 && x.noise_alloc == 0 && x.noise_align_auth == 0.0 && x.noise_false_plans == 0).count();
    let mv_ok = m.gate4.iter().filter(|x| x.movie_sal_max == 0.0 && x.movie_alloc == 0 && x.movie_align_auth == 0.0 && x.movie_false_plans == 0).count();
    let wu_ok = m.gate4.iter().filter(|x| x.wall_unctrl_ok).count();
    let wa_ok = m.gate4.iter().filter(|x| x.wall_actionless_ok).count();
    let wf_ok = m.gate4.iter().filter(|x| x.wall_frozen_ok).count();
    let wr_ok = m.gate4.iter().filter(|x| x.wall_rand_noise_ok).count();
    let wbt = mean(m.arcade_wb.iter().map(|x| x.rate_2h));
    let md = m.arcade_wb.iter().zip(&m.arcade_wb_ref).map(|(a, &b)| (a.rate_2h - b).abs()).fold(0.0f64, f64::max);
    let g4 = ed_ok == 12 && ro_ok == 12 && pn_ok == 12 && mv_ok == 12 && wbt >= 0.45 && md == 0.0 && wu_ok == 12 && wa_ok == 12 && wf_ok == 12 && wr_ok == 12;

    vec![
        GateRow { id: "S9_permuted_pong_zero_2d_prior".into(), pass: g1, detail: format!("ok={p_ok}/12 | wb={mwb:.3} vs noa={mwb_n:.3} | ws={mws:.3} vs noa={mws_n:.3} | rev={mrev:.3} | pad={mpad:.1}/16 wspad={mwspad:.1}/9 ball_mx={mb:.4} n_mx={mn:.4}") },
        GateRow { id: "S9_non_embodied_jumping_dialogue_stream".into(), pass: g2, detail: format!("ok={d_ok}/12 | p1={mp1:.1} vs noa={mp1n:.1} | p2={mp2:.1} vs noa={mp2n:.1} | ret={mret:.1}/32 old_sal={mos:.3} | top={mtop:.4} n={mdn:.4} clk={mclk:.4}") },
        GateRow { id: "S9_permuted_2d_dynamic_chase_zero_prior".into(), pass: g3, detail: format!("ok={c_ok}/12 | full={mcf:.1} vs noa={mcn:.1} vs rand={mcr:.1} | dist_mx={mcd:.4} u={mcu:.1}") },
        GateRow { id: "S9_ed_parity_ro_ckpt_noise_unctrl_and_walls".into(), pass: g4, detail: format!("ed={ed_ok}/12 | ro={ro_ok}/12 | noise96={pn_ok}/12 | movie96={mv_ok}/12 | arcade_wb={wbt:.4} (diff={md:.6}) | walls={wu_ok}/{wa_ok}/{wf_ok}/{wr_ok}") },
    ]
}

fn fmt_probes(m: &ModeStage90) -> Vec<String> {
    let wu = m.gate4.iter().filter(|x| x.wall_unctrl_ok).count();
    let wa = m.gate4.iter().filter(|x| x.wall_actionless_ok).count();
    let wf = m.gate4.iter().filter(|x| x.wall_frozen_ok).count();
    let wr = m.gate4.iter().filter(|x| x.wall_rand_noise_ok).count();
    vec![
        format!("S9_uncontrollable_utility_wall: ok={wu}/12 (ExpectedWall: self-independent +1 & random +/-1 yield align_auth == 0.0000)"),
        format!("S9_actionless_wall: ok={wa}/12 (ExpectedWall: prev_action=None yields 0 updates & 0.0000 authority)"),
        format!("S9_frozen_learn_false_wall: ok={wf}/12 (ExpectedWall: learn=false yields 0 learned-state byte diff in latent & world_align)"),
        format!("S9_random_noise_zero_align_wall: ok={wr}/12 (ExpectedWall: 96-wire random noise + random utility yields 0.0000 authority & 0 plans)"),
    ]
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage90 {
    let permuted_pong = pmap(&SEEDS, th, |&s| run_perm_pong_seed(s, mode));
    let dialogue = pmap(&SEEDS, th, |&s| run_dialogue_seed(s, mode));
    let chase = pmap(&SEEDS, th, |&s| run_chase_seed(s, mode));
    let gate4 = pmap(&SEEDS, th, |&s| run_gate4_seed(s, mode));
    let arcade_wb = pmap(&SEEDS, th, |&s| run_arcade_cfg(CourtKind::WallBottom, s, mode, false, false));
    let arcade_wb_ref = pmap(&SEEDS, th, |&s| run_arcade_cfg(CourtKind::WallBottom, s, mode, false, false).rate_2h);
    let single_core_tick_us = run_perm_pong_arm(CourtKind::WallBottom, SEEDS[0], mode, true, false, 0x9101_a111).8;
    ModeStage90 { mode: label.into(), permuted_pong, dialogue, chase, gate4, arcade_wb, arcade_wb_ref, single_core_tick_us }
}

pub fn run_stage90(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let (sb, ss) = (run_mode(Mode::SpikingBinary, "SpikingBinary", threads), run_mode(Mode::SparseScalar, "SparseScalar", threads));
    let tp = vec![
        TpRow { mode: "SpikingBinary".into(), task: "perm_pong176_lateral_align".into(), ticks: 12_000, ticks_per_sec: 1e6 / sb.single_core_tick_us.max(1e-9), us_per_tick: sb.single_core_tick_us },
        TpRow { mode: "SparseScalar".into(), task: "perm_pong176_lateral_align".into(), ticks: 12_000, ticks_per_sec: 1e6 / ss.single_core_tick_us.max(1e-9), us_per_tick: ss.single_core_tick_us },
    ];
    let report = Stage90Report {
        prereg_version: "stage9-0-v1-frozen-67e0e92", prereg_commit: "67e0e92",
        seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(),
        gates_spiking_binary: eval_gates(&sb), gates_sparse_scalar_ref: eval_gates(&ss),
        probes_spiking: fmt_probes(&sb), probes_scalar: fmt_probes(&ss),
        spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp,
    };
    let (psb, pss) = (report.gates_spiking_binary.iter().filter(|x| x.pass).count(), report.gates_sparse_scalar_ref.iter().filter(|x| x.pass).count());
    println!("=== Stage 9 Report [stage9-0-v1] (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary ({psb}/{} PASS):", report.gates_spiking_binary.len());
    for g in &report.gates_spiking_binary { println!("  {:<46} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_spiking { println!("  WALL {p}"); }
    println!("[REFERENCE ONLY] Mode::SparseScalar ({pss}/{} PASS):", report.gates_sparse_scalar_ref.len());
    for g in &report.gates_sparse_scalar_ref { println!("  {:<46} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_scalar { println!("  WALL {p}"); }
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core { println!("  {:<14} {:<30} {:>9.0} ticks/s ({:.2} us/tick)", r.mode, r.task, r.ticks_per_sec, r.us_per_tick); }
    if let Some(path) = out_path {
        if let Some(p) = std::path::Path::new(path).parent() && !p.as_os_str().is_empty() { std::fs::create_dir_all(p).map_err(|e| e.to_string())?; }
        std::fs::write(path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        println!("WROTE {path}");
    }
    Ok(())
}
