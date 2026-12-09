//! Stage 6.5 v2 frozen confirmatory benchmarks on fresh unseen seeds `7740..=7751` (prereg `bb76927`):
//! 1. `S65_plastic_cortex_occlusion_and_noise`: 8-shape 1px-occ (`44`), 1px-salt (`84`), 2px-occ (`100`) & assembly Jaccard (`PLASTIC+REPLAY` vs `FROZEN+REPLAY` vs `PLASTIC+SHAM` vs `DG_ONLY`).
//! 2. `S65_continual_3block_new_repr_and_retention`: 16-shape 3-block continual learning (`A:4px -> B:5px -> C:6px`), live 2D choice (`A` & `C`), and minimal-pair separation.
//! 3. `S65_live_2d_corrupted_foraging_and_reversal`: live closed-loop 2D unseen corrupted-shape foraging + valence reversal without lock-in.
//! 4. `S65_plasticity_ablation_necessity`: causal necessity of 3rd-factor repulsion (`NO_THIRD`) and firing-rate homeostasis (`NO_HOMEO`).
//! 5. `S65_ed_parity_ro_ckpt_and_core_regression`: event-driven parity (`ed=true` vs `false`), RO/ckpt/zero-drift, `no_body` (`420/420`), Pong parity, and ExpectedWall probe.

use crate::env::arcade::{ArcadeWorld, CourtKind};
use crate::env::{Environment, RETINA_LEN};
use crate::stage36::{ArcadeSeed, GateRow, TpRow, pmap, run_arcade_cfg};
use isla_core::graph::Mode;
use isla_core::percept::PATCH_DIM;
use isla_core::{Agent, CoreConfig, SensoryInput, StepInput};
use serde::Serialize;
use std::collections::BTreeSet;
use std::time::Instant;

const SEEDS: [u64; 12] = [7740, 7741, 7742, 7743, 7744, 7745, 7746, 7747, 7748, 7749, 7750, 7751];
const CARD4: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];

const SHAPES8: [([usize; 6], usize, f32); 8] = [
    ([0, 1, 2, 3, 4, 0], 5,  1.0), ([0, 4, 8, 12, 13, 0], 5, -1.0), ([0, 1, 5, 9, 10, 0], 5,  1.0), ([0, 4, 5, 6, 10, 0], 5, -1.0),
    ([0, 1, 2, 6, 10, 14], 6,  1.0), ([0, 1, 4, 8, 9, 10], 6, -1.0), ([0, 1, 5, 6, 7, 11], 6,  1.0), ([0, 4, 5, 9, 13, 12], 6, -1.0),
];
const SHAPES16: [([usize; 6], usize, f32); 16] = [
    ([0, 1, 2, 4, 0, 0], 4,  1.0), ([0, 1, 2, 5, 0, 0], 4, -1.0), ([0, 4, 8, 9, 0, 0], 4,  1.0), ([0, 4, 8, 1, 0, 0], 4, -1.0),
    ([0, 1, 5, 6, 0, 0], 4,  1.0), ([0, 4, 5, 9, 0, 0], 4, -1.0),
    ([0, 1, 2, 3, 6, 0], 5, -1.0), ([0, 1, 2, 3, 4, 0], 5,  1.0), ([0, 4, 8, 12, 9, 0], 5, -1.0), ([0, 4, 8, 12, 5, 0], 5,  1.0),
    ([0, 1, 4, 5, 6, 0], 5, -1.0), ([0, 1, 4, 5, 9, 0], 5,  1.0),
    ([0, 1, 2, 6, 10, 11], 6,  1.0), ([0, 1, 2, 6, 10, 14], 6, -1.0),
    ([0, 4, 5, 6, 10, 14], 6,  1.0), ([0, 4, 5, 6, 10, 11], 6, -1.0),
];

#[inline] fn nu(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }
#[inline] fn mdir(k: u16) -> (i32, i32) { match k % 4 { 0 => (0, -1), 1 => (1, 0), 2 => (0, 1), _ => (-1, 0) } }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }
fn to_patch(idx: &[usize], len: usize) -> [u8; PATCH_DIM] { let mut p = [0u8; PATCH_DIM]; for &k in &idx[..len] { p[k] = 1; } p }
fn draw_patch(b: &mut [u8], p: &[u8; PATCH_DIM], ox: usize, oy: usize) { for y in 0..4 { for x in 0..4 { if p[y * 4 + x] != 0 { b[(oy + y) * 16 + (ox + x)] = 1; } } } }
fn jaccard(a: &[usize], b: &[usize]) -> f64 {
    let (sa, sb): (BTreeSet<usize>, BTreeSet<usize>) = (a.iter().copied().collect(), b.iter().copied().collect());
    let u = sa.union(&sb).count();
    if u == 0 { 0.0 } else { sa.intersection(&sb).count() as f64 / u as f64 }
}

fn warmup_room_post(ag: &mut Agent, seed: u64) {
    let (mut b, mut r, mut wax, mut way, mut wpa) = (vec![0u8; 160], seed ^ 0x6501, 4i32, 4i32, None);
    for t in 0..220usize {
        b.fill(0); b[9 * 16 + 15] = 1; b[(way * 16 + wax) as usize] = 1;
        let fr = SensoryInput::new(16, 10, &b); if t == 0 { ag.reconnect(fr).unwrap(); }
        let _ = ag.step(StepInput { frame: Some(fr), prev_action: wpa, utility: 0.0, effort: 0.0 }, true).unwrap();
        let a = (nu(&mut r) % 4) as u16; let (dx, dy) = mdir(a);
        let (nx, ny) = ((wax + dx).clamp(0, 15), (way + dy).clamp(0, 9));
        if (nx, ny) != (15, 9) { wax = nx; way = ny; } wpa = Some(a);
    }
}

fn contact_shape(ag: &mut Agent, p: &[u8; PATCH_DIM], u: f32, wiggle_idx: usize) {
    let (mut b, mut ax, mut ay, mut pa) = (vec![0u8; 160], 6i32, 4i32, None);
    let (a0, a1) = match wiggle_idx % 3 { 0 => (0u16, 2u16), 1 => (2, 0), _ => (3, 1) };
    b[9 * 16 + 15] = 1; draw_patch(&mut b, p, 9, 4); b[(ay * 16 + ax) as usize] = 1;
    ag.reconnect(SensoryInput::new(16, 10, &b)).unwrap();
    for &act in &[a0, a1, 1, 1, 1] {
        b.fill(0); b[9 * 16 + 15] = 1; draw_patch(&mut b, p, 9, 4); b[(ay * 16 + ax) as usize] = 1;
        let _ = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        let (dx, dy) = mdir(act); ax += dx; ay += dy; pa = Some(act);
    }
    b.fill(0); b[9 * 16 + 15] = 1; b[(ay * 16 + ax) as usize] = 1;
    let _ = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: u, effort: 0.0 }, true).unwrap();
}

fn rest_ticks(ag: &mut Agent, ticks: usize, sham_pulses: usize) {
    let mut b = vec![0u8; 160]; b[9 * 16 + 15] = 1; b[4 * 16 + 6] = 1;
    ag.reconnect(SensoryInput::new(16, 10, &b)).unwrap();
    for _ in 0..ticks { let _ = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: 0.0, effort: 0.0 }, true).unwrap(); }
    if sham_pulses > 0 { let _ = ag.replay_consolidate_sham(sham_pulses); }
}

/// Runs 2 live closed-loop 2D trials (`swap=false, true`), returning `(pos_hits, net_score)`.
fn live_2d_pair(ag: &mut Agent, pp: &[u8; PATCH_DIM], np: &[u8; PATCH_DIM]) -> (u32, f64) {
    let (mut b, mut hits, mut net) = (vec![0u8; 160], 0u32, 0.0f64);
    for swap in [false, true] {
        let (pos_p, neg_p) = if swap { ((11usize, 1usize), (11usize, 6usize)) } else { ((11, 6), (11, 1)) };
        let (mut ax, mut ay, mut pa) = (6i32, 4i32, None);
        for t in 0..45usize {
            b.fill(0); b[9 * 16 + 15] = 1; draw_patch(&mut b, pp, pos_p.0, pos_p.1); draw_patch(&mut b, np, neg_p.0, neg_p.1); b[(ay * 16 + ax) as usize] = 1;
            let fr = SensoryInput::new(16, 10, &b); if t == 0 { ag.reconnect(fr).unwrap(); }
            let (a, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, false).unwrap();
            let (dx, dy) = mdir(a); ax = (ax + dx).clamp(0, 15); ay = (ay + dy).clamp(0, 9); pa = Some(a);
            let in_p = |ox: usize, oy: usize, pat: &[u8; PATCH_DIM]| ax >= ox as i32 && ax < ox as i32 + 4 && ay >= oy as i32 && ay < oy as i32 + 4 && pat[(ay as usize - oy) * 4 + (ax as usize - ox)] != 0;
            if in_p(pos_p.0, pos_p.1, pp) { hits += 1; net += 1.0; break; }
            if in_p(neg_p.0, neg_p.1, np) { net -= 1.0; break; }
        }
    }
    (hits, net)
}

fn mk_cortex_agent(seed: u64, mode: Mode, plastic: bool, replay: bool, no_homeo: bool, no_third: bool) -> Agent {
    let mut c = CoreConfig::new(16, 10, 4, seed);
    c.base_hold = 1; c.graph_mode = mode; c.use_wm_zone = false; c.use_event_driven = true;
    c.use_neural_replay = replay; c.use_plastic_cortex = plastic; c.cortex_no_homeo = no_homeo; c.cortex_no_third_factor = no_third;
    Agent::new(c).unwrap()
}

// ---------- 1. Occlusion + Salt Noise + 2px Occlusion + Assembly Stability ----------
#[derive(Clone, Serialize)]
pub struct OccNoiseSeed {
    pub seed: u64,
    pub occ1_pl: f64, pub occ1_frz: f64, pub occ1_sham: f64, pub dg_occ1: f64,
    pub salt1_pl: f64, pub salt1_frz: f64, pub salt1_sham: f64,
    pub occ2_pl: f64, pub occ2_frz: f64, pub occ2_sham: f64,
    pub jac1_pl: f64, pub jac1_frz: f64,
}

fn eval_occ_noise_arm(seed: u64, mode: Mode, plastic: bool, replay: bool, sham: bool) -> (f64, f64, f64, f64, f64) {
    let mut ag = mk_cortex_agent(seed + 0x6501, mode, plastic, replay, false, false);
    warmup_room_post(&mut ag, seed + 0x6501);
    for (si, &(ref cells, len, u)) in SHAPES8.iter().enumerate() { contact_shape(&mut ag, &to_patch(cells, len), u, si); }
    rest_ticks(&mut ag, 120, if sham { 120 } else { 0 });
    let (mut o1, mut t1, mut dg1, mut s1, mut ts1, mut o2, mut t2, mut jsum) = (0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0.0f64);
    for &(ref cells, len, u) in &SHAPES8 {
        let full = to_patch(cells, len);
        let af = ag.val_net().encode_indices(&full);
        for k in 0..len {
            let mut po = full; po[cells[k]] = 0; t1 += 1;
            if ag.query_cortical_val(&po).0 * u > 0.15 { o1 += 1; }
            let (ev, ec) = ag.query_episode(&ag.current_episode_key(&po));
            if ec >= 0.25 && ev * u > 0.15 { dg1 += 1; }
            jsum += jaccard(&af, &ag.val_net().encode_indices(&po));
        }
        for e in 0..PATCH_DIM {
            if full[e] == 0 {
                let mut pn = full; pn[e] = 1; ts1 += 1;
                if ag.query_cortical_val(&pn).0 * u > 0.15 { s1 += 1; }
            }
        }
        for a in 0..len {
            for b in (a + 1)..len {
                let mut p2 = full; p2[cells[a]] = 0; p2[cells[b]] = 0; t2 += 1;
                if ag.query_cortical_val(&p2).0 * u > 0.15 { o2 += 1; }
            }
        }
    }
    (f64::from(o1) / f64::from(t1), f64::from(s1) / f64::from(ts1), f64::from(o2) / f64::from(t2), jsum / f64::from(t1), f64::from(dg1) / f64::from(t1))
}

fn run_occ_noise(seed: u64, mode: Mode) -> OccNoiseSeed {
    let (occ1_pl, salt1_pl, occ2_pl, jac1_pl, dg_occ1) = eval_occ_noise_arm(seed, mode, true, true, false);
    let (occ1_frz, salt1_frz, occ2_frz, jac1_frz, _) = eval_occ_noise_arm(seed, mode, false, true, false);
    let (occ1_sham, salt1_sham, occ2_sham, _, _) = eval_occ_noise_arm(seed, mode, true, false, true);
    OccNoiseSeed { seed, occ1_pl, occ1_frz, occ1_sham, dg_occ1, salt1_pl, salt1_frz, salt1_sham, occ2_pl, occ2_frz, occ2_sham, jac1_pl, jac1_frz }
}

// ---------- 2. 3-Block Continual 16-Shape New Repr + Old Retention (+ Gate 4 ablations) ----------
#[derive(Clone, Serialize)]
pub struct Continual16Seed {
    pub seed: u64,
    pub blk_a: f64, pub blk_b: f64, pub blk_c: f64, pub all16: f64,
    pub blk_a_norep: f64, pub all16_norep: f64,
    pub all16_frz: f64, pub opp_jac_pl: f64, pub opp_jac_frz: f64, pub units_used: usize,
    pub live_a: f64, pub live_c: f64,
}

fn eval_continual16_arm(seed: u64, mode: Mode, plastic: bool, replay: bool, no_homeo: bool, no_third: bool, do_live: bool) -> (f64, f64, f64, f64, f64, usize, f64, f64) {
    let mut ag = mk_cortex_agent(seed + 0x6502, mode, plastic, replay, no_homeo, no_third);
    warmup_room_post(&mut ag, seed + 0x6502);
    for (i, &(ref c, l, u)) in SHAPES16[0..6].iter().enumerate() { contact_shape(&mut ag, &to_patch(c, l), u, i); }
    rest_ticks(&mut ag, 160, 0);
    for (i, &(ref c, l, u)) in SHAPES16[6..12].iter().enumerate() { contact_shape(&mut ag, &to_patch(c, l), u, i + 6); }
    rest_ticks(&mut ag, 300, 0);
    for (i, &(ref c, l, u)) in SHAPES16[12..16].iter().enumerate() { contact_shape(&mut ag, &to_patch(c, l), u, i + 12); }
    rest_ticks(&mut ag, 300, 0);
    let (mut a_ok, mut b_ok, mut c_ok, mut used) = (0u32, 0u32, 0u32, BTreeSet::new());
    let mut asms = Vec::with_capacity(16);
    for (si, &(ref cells, len, u)) in SHAPES16.iter().enumerate() {
        let p = to_patch(cells, len);
        let idx = ag.val_net().encode_indices(&p);
        for &j in &idx { used.insert(j); }
        asms.push(idx);
        if ag.query_cortical_val(&p).0 * u > 0.15 { if si < 6 { a_ok += 1; } else if si < 12 { b_ok += 1; } else { c_ok += 1; } }
    }
    let opp_pairs = [(0usize, 1usize), (2, 3), (6, 7), (8, 9), (12, 13), (14, 15)];
    let opp_jac = mean(opp_pairs.iter().map(|&(i, j)| jaccard(&asms[i], &asms[j])));
    let (mut la, mut lc) = (0.0f64, 0.0f64);
    if do_live {
        ag.set_use_episodic(false);
        for pi in [0usize, 2, 4] { for ni in [1usize, 3, 5] { la += live_2d_pair(&mut ag, &to_patch(&SHAPES16[pi].0, SHAPES16[pi].1), &to_patch(&SHAPES16[ni].0, SHAPES16[ni].1)).1; } }
        for pi in [12usize, 14] { for ni in [13usize, 15] { lc += live_2d_pair(&mut ag, &to_patch(&SHAPES16[pi].0, SHAPES16[pi].1), &to_patch(&SHAPES16[ni].0, SHAPES16[ni].1)).1; } }
    }
    (f64::from(a_ok) / 6.0, f64::from(b_ok) / 6.0, f64::from(c_ok) / 4.0, f64::from(a_ok + b_ok + c_ok) / 16.0, opp_jac, used.len(), la / 3.0, lc * 0.75)
}

fn run_continual16(seed: u64, mode: Mode) -> Continual16Seed {
    let (blk_a, blk_b, blk_c, all16, opp_jac_pl, units_used, live_a, live_c) = eval_continual16_arm(seed, mode, true, true, false, false, true);
    let (blk_a_norep, _, _, all16_norep, ..) = eval_continual16_arm(seed, mode, true, false, false, false, false);
    let (_, _, _, all16_frz, opp_jac_frz, ..) = eval_continual16_arm(seed, mode, false, true, false, false, false);
    Continual16Seed { seed, blk_a, blk_b, blk_c, all16, blk_a_norep, all16_norep, all16_frz, opp_jac_pl, opp_jac_frz, units_used, live_a, live_c }
}

// ---------- 3. Live 2D Unseen Corrupted Foraging + Reversal ----------
#[derive(Clone, Serialize)]
pub struct LiveCorruptRevSeed {
    pub seed: u64, pub corrupt_acc_pl: f64, pub corrupt_acc_frz: f64, pub corrupt_acc_sham: f64,
    pub rev_acc_pl: f64, pub keep_acc_pl: f64,
}

fn run_live_corrupt_rev(seed: u64, mode: Mode) -> LiveCorruptRevSeed {
    let occ_p: [[u8; PATCH_DIM]; 4] = [
        to_patch(&[0, 1, 2, 4], 4), to_patch(&[0, 4, 8, 12], 4), to_patch(&[0, 1, 5, 9], 4), to_patch(&[0, 4, 5, 6], 4),
    ];
    let salt_p: [[u8; PATCH_DIM]; 4] = [
        to_patch(&[0, 1, 2, 3, 4, 5], 6), to_patch(&[0, 4, 8, 9, 12, 13], 6), to_patch(&[0, 1, 5, 6, 9, 10], 6), to_patch(&[0, 4, 5, 6, 9, 10], 6),
    ];
    let run_arm = |plastic: bool, replay: bool, sham: bool, do_rev: bool| -> (f64, f64, f64) {
        let mut ag = mk_cortex_agent(seed + 0x6503, mode, plastic, replay, false, false);
        warmup_room_post(&mut ag, seed + 0x6503);
        for si in 0..4usize { contact_shape(&mut ag, &to_patch(&SHAPES8[si].0, SHAPES8[si].1), SHAPES8[si].2, si); }
        rest_ticks(&mut ag, 120, if sham { 120 } else { 0 });
        ag.set_use_episodic(false);
        let mut c_hits = 0u32;
        for pi in [0usize, 2] {
            for ni in [1usize, 3] {
                c_hits += live_2d_pair(&mut ag, &occ_p[pi], &occ_p[ni]).0;
                c_hits += live_2d_pair(&mut ag, &salt_p[pi], &salt_p[ni]).0;
            }
        }
        let corrupt_acc = f64::from(c_hits) / 16.0;
        if !do_rev { return (corrupt_acc, 0.0, 0.0); }
        ag.set_use_episodic(true);
        let (p0, p1, p2, p3) = (to_patch(&SHAPES8[0].0, 5), to_patch(&SHAPES8[1].0, 5), to_patch(&SHAPES8[2].0, 5), to_patch(&SHAPES8[3].0, 5));
        for r in 0..3usize { contact_shape(&mut ag, &p0, -1.0, r); contact_shape(&mut ag, &p1, 1.0, r + 1); }
        rest_ticks(&mut ag, 80, 0);
        ag.set_use_episodic(false);
        let rev_hits = live_2d_pair(&mut ag, &p1, &p0).0 + live_2d_pair(&mut ag, &occ_p[1], &occ_p[0]).0;
        let keep_hits = live_2d_pair(&mut ag, &p2, &p3).0 + live_2d_pair(&mut ag, &occ_p[2], &occ_p[3]).0;
        (corrupt_acc, f64::from(rev_hits) / 4.0, f64::from(keep_hits) / 4.0)
    };
    let (corrupt_acc_pl, rev_acc_pl, keep_acc_pl) = run_arm(true, true, false, true);
    let (corrupt_acc_frz, _, _) = run_arm(false, true, false, false);
    let (corrupt_acc_sham, _, _) = run_arm(true, false, true, false);
    LiveCorruptRevSeed { seed, corrupt_acc_pl, corrupt_acc_frz, corrupt_acc_sham, rev_acc_pl, keep_acc_pl }
}

// ---------- 4. Causal Necessity Ablations (NO_THIRD_FACTOR & NO_HOMEOSTASIS) ----------
#[derive(Clone, Serialize)]
pub struct AblationSeed {
    pub seed: u64,
    pub all16_full: f64, pub all16_nothird: f64, pub opp_jac_full: f64, pub opp_jac_nothird: f64,
    pub units_full: usize, pub units_nohomeo: usize, pub rev_keep_full: f64, pub rev_keep_nohomeo: f64,
}

fn eval_rev_keep(seed: u64, mode: Mode, no_homeo: bool) -> f64 {
    let mut ag = mk_cortex_agent(seed + 0x6504, mode, true, true, no_homeo, false);
    warmup_room_post(&mut ag, seed + 0x6504);
    for (si, &(ref cells, len, u)) in SHAPES8.iter().enumerate() { contact_shape(&mut ag, &to_patch(cells, len), u, si); }
    rest_ticks(&mut ag, 120, 0);
    let (p0, p1) = (to_patch(&SHAPES8[0].0, 5), to_patch(&SHAPES8[1].0, 5));
    for r in 0..3usize { contact_shape(&mut ag, &p0, -1.0, r); contact_shape(&mut ag, &p1, 1.0, r + 1); }
    let kept = SHAPES8[2..].iter().filter(|&&(ref c, l, u)| ag.query_cortical_val(&to_patch(c, l)).0 * u > 0.15).count();
    kept as f64 / 6.0
}

fn run_ablation(seed: u64, mode: Mode, c16: &Continual16Seed) -> AblationSeed {
    let (_, _, _, all16_nothird, opp_jac_nothird, ..) = eval_continual16_arm(seed, mode, true, true, false, true, false);
    let (_, _, _, _, _, units_nohomeo, ..) = eval_continual16_arm(seed, mode, true, true, true, false, false);
    let (rev_keep_full, rev_keep_nohomeo) = (eval_rev_keep(seed, mode, false), eval_rev_keep(seed, mode, true));
    AblationSeed { seed, all16_full: c16.all16, all16_nothird, opp_jac_full: c16.opp_jac_pl, opp_jac_nothird, units_full: c16.units_used, units_nohomeo, rev_keep_full, rev_keep_nohomeo }
}

// ---------- 5. Event-Driven Parity, RO/Ckpt/Zero-Drift, NoBody, Pong, ExpectedWall ----------
#[derive(Clone, Serialize)] pub struct EdParity65Seed { pub seed: u64, pub action_diffs: usize, pub ticks: usize }
#[derive(Clone, Serialize)] pub struct RoCkpt65Seed { pub seed: u64, pub ok: bool, pub detail: String }
#[derive(Clone, Serialize)] pub struct NoBody65Seed { pub seed: u64, pub max_auth: f32, pub replay_acc: u64, pub rf_updates: u64 }
#[derive(Clone, Serialize)] pub struct Wall65Seed { pub seed: u64, pub win_delta: f32, pub theta_delta: f32, pub rf_updates: u64, pub agency_auth: f32 }

fn sim_p2d_plastic(seed: u64, mode: Mode, ed: bool, ticks: usize) -> (f64, Vec<u16>) {
    let mut c = CoreConfig::full_player(16, 10, 4, seed);
    c.base_hold = 1; c.graph_mode = mode; c.use_event_driven = ed;
    let mut ag = Agent::new(c).unwrap();
    let (mut buf, mut ax, mut ay, mut bx, mut by, mut pa, mut cu, mut acts, t0) = (vec![0u8; 160], 4i32, 2i32, 6i32, 4i32, None, 0.0f32, Vec::with_capacity(ticks), Instant::now());
    for t in 0..ticks {
        buf.fill(0); for y in 3..=6 { buf[(y * 16 + 8) as usize] = 1; }
        for dy in 0..2 { for dx in 0..2 { buf[((4 + dy) * 16 + 13 + dx) as usize] = 1; } }
        buf[(by * 16 + bx) as usize] = 1; buf[(ay * 16 + ax) as usize] = 1;
        let fr = SensoryInput::new(16, 10, &buf); if t == 0 { ag.reconnect(fr).unwrap(); }
        let (act, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: cu, effort: 0.0 }, true).unwrap();
        acts.push(act); cu = 0.0; let (dx, dy) = mdir(act); let (nx, ny) = (ax + dx, ay + dy);
        let sol = |x: i32, y: i32| x < 0 || y < 0 || x >= 16 || y >= 10 || (x == 8 && (3..=6).contains(&y)) || ((13..=14).contains(&x) && (4..=5).contains(&y));
        if !sol(nx, ny) { if (nx, ny) == (bx, by) { if !sol(bx + dx, by + dy) { bx += dx; by += dy; ax = nx; ay = ny; } } else { ax = nx; ay = ny; } }
        if CARD4.iter().any(|&(ox, oy)| (13..=14).contains(&(bx + ox)) && (4..=5).contains(&(by + oy))) { cu = 1.0; bx = 6; by = 4; ax = 4; ay = 2; }
        pa = Some(act);
    }
    (1e6 * t0.elapsed().as_secs_f64() / ticks as f64, acts)
}

fn run_ed_parity65(seed: u64, mode: Mode) -> EdParity65Seed {
    let (_, a0) = sim_p2d_plastic(seed, mode, false, 2_000);
    let (_, a1) = sim_p2d_plastic(seed, mode, true, 2_000);
    EdParity65Seed { seed, action_diffs: a0.iter().zip(&a1).filter(|(x, y)| x != y).count(), ticks: 2_000 }
}

fn run_ro_ckpt65(seed: u64, mode: Mode) -> RoCkpt65Seed {
    let mut cfg = CoreConfig::full_player(16, 10, 4, seed + 0x6550);
    cfg.base_hold = 1; cfg.graph_mode = mode; cfg.stream_channels = 4; cfg.stream_max_lag = 5;
    cfg.use_stream_conj = true; cfg.use_stream_cross = true; cfg.use_stream_recruit = true; cfg.use_stream_planner = true; cfg.bridge_2d_to_stream = true;
    let mut a = Agent::new(cfg).unwrap();
    let mut b = vec![0u8; 160]; b[0] = 1; b[1] = 1; b[16] = 1; b[17] = 1; b[82] = 1;
    a.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&[0, 1, 0, 1])).unwrap();
    let s0 = a.save_bytes().unwrap();
    if a.step_multimodal(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 }, Some(&[0, 2, 0, 0]), true).is_ok()
        || a.query_plan_2d(SensoryInput::new(15, 10, &b[..150])).is_ok()
        || a.save_bytes().unwrap() != s0 { return RoCkpt65Seed { seed, ok: false, detail: "invalid mutated".into() }; }
    for t in 0..10u8 { b.fill(0); b[82 + usize::from(t & 1)] = 1; b[88] = 1; let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: f32::from(t == 5), effort: 0.1 }, Some(&[t & 1, 0, 1, 0]), true).unwrap(); }
    let pl = a.planner2d().unwrap();
    if (a.agency().action_updates, a.agency().body_slots_len() as u64, a.tool().action_updates(), pl.tool_updates(), pl.unlock_updates(), a.stream().unwrap().action_updates(), a.stream_conj().unwrap().action_updates(), a.stream_cross().unwrap().action_updates(), a.stream_recruit().unwrap().action_updates(), a.stream_goal().unwrap().action_updates()) != (0, 0, 0, 0, 0, 0, 0, 0, 0, 0) {
        return RoCkpt65Seed { seed, ok: false, detail: "updated on prev_action=None".into() };
    }
    for t in 0..120usize { b.fill(0); b[80 + (t % 12)] = 1; b[34] = 1; b[35] = 1; let o = [u8::from(t & 1 == 0), u8::from((t * 3) & 1 == 0), u8::from((t * 7) % 3 == 0), 0]; let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: Some((t % 4) as u16), utility: f32::from(o[2]), effort: 0.02 }, Some(&o), true).unwrap(); }
    let (w_frz, th_frz, rf_frz) = (a.val_net().w_in().to_vec(), a.val_net().theta().to_vec(), a.val_net().rf_updates());
    for t in 0..12usize { b.fill(0); b[80 + (t % 12)] = 1; b[34] = 1; b[35] = 1; let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: Some((t % 4) as u16), utility: 1.0, effort: 0.02 }, Some(&[1, 0, 1, 0]), false).unwrap(); }
    if a.val_net().w_in() != w_frz.as_slice() || a.val_net().theta() != th_frz.as_slice() || a.val_net().rf_updates() != rf_frz {
        return RoCkpt65Seed { seed, ok: false, detail: "learn=false mutated plastic cortex".into() };
    }
    let snap = a.save_bytes().unwrap();
    let mut patch = [0u8; PATCH_DIM]; patch[0] = 1; patch[1] = 1;
    let _ = (a.query_plan_2d(SensoryInput::new(16, 10, &b)).unwrap(), a.query_plan_stream(3).unwrap(), a.query_episode(&a.current_episode_key(&patch)), a.query_cortical_val(&patch), a.val_net().encode_indices(&patch));
    for c in 0..4u16 { let _ = (a.query(c).unwrap(), a.query_disagreement(c).unwrap(), a.query_stream_disagreement(c).unwrap()); }
    if a.save_bytes().unwrap() != snap { return RoCkpt65Seed { seed, ok: false, detail: "query mutated".into() }; }
    let mut a2 = Agent::load_bytes(&snap).unwrap();
    for t in 0..32usize {
        b.fill(0); b[80 + ((t + 5) % 13)] = 1; b[34] = 1; let sv = [u8::from(t % 2 == 0), u8::from(t % 3 == 0), u8::from(t % 5 == 0), 0];
        if t == 22 { a.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&sv)).unwrap(); a2.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&sv)).unwrap(); continue; }
        let (fr, so) = match t { 6..=8 => (None, Some(&sv[..])), 12..=14 => (Some(SensoryInput::new(16, 10, &b)), None), 18 => (None, None), _ => (Some(SensoryInput::new(16, 10, &b)), Some(&sv[..])) };
        let inp = StepInput { frame: fr, prev_action: (t != 19 && t != 23).then_some((t % 4) as u16), utility: f32::from(sv[0]), effort: 0.02 };
        if a.step_multimodal(inp, so, true).unwrap() != a2.step_multimodal(inp, so, true).unwrap() { return RoCkpt65Seed { seed, ok: false, detail: format!("diverged at t={t}") }; }
    }
    if a.save_bytes().unwrap() != a2.save_bytes().unwrap() { return RoCkpt65Seed { seed, ok: false, detail: "final bytes differ".into() }; }
    RoCkpt65Seed { seed, ok: true, detail: "ok".into() }
}

fn run_nobody65(seed: u64, mode: Mode) -> NoBody65Seed {
    let mut c = CoreConfig::full_player(16, 9, 4, seed + 0x6551); c.base_hold = 1; c.graph_mode = mode;
    let mut ag = Agent::new(c).unwrap();
    let (mut r, mut bx, mut by, mut b, mut pa, mut mx) = (seed ^ 0x6551, 3i32, 4i32, vec![0u8; 144], None, 0.0f32);
    for t in 0..600usize {
        b.fill(0); b[(by * 16 + bx) as usize] = 1;
        let fr = SensoryInput::new(16, 9, &b); if t == 0 { ag.reconnect(fr).unwrap(); }
        let (a, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        mx = mx.max(ag.agency().local_gate.authority());
        let (dx, dy) = mdir((nu(&mut r) % 4) as u16); bx = (bx + dx).clamp(0, 15); by = (by + dy).clamp(0, 8); pa = Some(a);
    }
    NoBody65Seed { seed, max_auth: mx, replay_acc: ag.episodic().replay_accepted, rf_updates: ag.val_net().rf_updates() }
}

fn run_wall_probe65(seed: u64, mode: Mode) -> Wall65Seed {
    let mut c = CoreConfig::full_player(16, 10, 4, seed + 0x659e); c.base_hold = 1; c.graph_mode = mode;
    let mut ag = Agent::new(c).unwrap();
    let (w0, th0) = (ag.val_net().w_in().to_vec(), ag.val_net().theta().to_vec());
    let mut b = vec![0u8; 160]; b[4 * 16 + 4] = 1; ag.reconnect(SensoryInput::new(16, 10, &b)).unwrap();
    for _ in 0..40 { let _ = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: 0.0, effort: 0.0 }, true).unwrap(); }
    let _ = ag.replay_consolidate(40);
    for _ in 0..20 { let _ = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: 1.0, effort: 0.0 }, false).unwrap(); }
    let win_delta = ag.val_net().w_in().iter().zip(&w0).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let theta_delta = ag.val_net().theta().iter().zip(&th0).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    Wall65Seed { seed, win_delta, theta_delta, rf_updates: ag.val_net().rf_updates(), agency_auth: ag.agency().local_gate.authority() }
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

#[derive(Serialize)]
struct ModeStage65 {
    mode: String, occ_noise: Vec<OccNoiseSeed>, continual16: Vec<Continual16Seed>,
    live_corrupt_rev: Vec<LiveCorruptRevSeed>, ablation: Vec<AblationSeed>,
    ed_parity: Vec<EdParity65Seed>, ro: Vec<RoCkpt65Seed>, no_body: Vec<NoBody65Seed>,
    wall_probe: Vec<Wall65Seed>, arcade_wb: Vec<ArcadeSeed>, arcade_wb_notool: Vec<f64>,
    tool_plastic_us_on: f64,
}
#[derive(Serialize)]
struct Stage65Report {
    prereg_version: &'static str, prereg_commit: &'static str, seeds: Vec<u64>, elapsed_sec: f64,
    gates_spiking_binary: Vec<GateRow>, gates_sparse_scalar_ref: Vec<GateRow>,
    probes_spiking: Vec<String>, probes_scalar: Vec<String>,
    spiking_binary: ModeStage65, sparse_scalar_ref: ModeStage65, throughput_single_core: Vec<TpRow>,
}

fn eval_gates(m: &ModeStage65) -> Vec<GateRow> {
    let on_ok = m.occ_noise.iter().filter(|x| x.occ1_pl >= 0.85 && x.occ1_pl >= x.occ1_sham + 0.30 && x.occ1_pl >= x.dg_occ1 + 0.65 && x.occ1_pl > x.occ1_frz && x.salt1_pl >= 0.85 && x.occ2_pl >= 0.72 && x.jac1_pl >= x.jac1_frz + 0.12).count();
    let (mo1_p, mo1_f, mo1_s, mdg) = (mean(m.occ_noise.iter().map(|x| x.occ1_pl)), mean(m.occ_noise.iter().map(|x| x.occ1_frz)), mean(m.occ_noise.iter().map(|x| x.occ1_sham)), mean(m.occ_noise.iter().map(|x| x.dg_occ1)));
    let (ms1_p, ms1_f, mo2_p, mo2_f) = (mean(m.occ_noise.iter().map(|x| x.salt1_pl)), mean(m.occ_noise.iter().map(|x| x.salt1_frz)), mean(m.occ_noise.iter().map(|x| x.occ2_pl)), mean(m.occ_noise.iter().map(|x| x.occ2_frz)));
    let (mj_p, mj_f) = (mean(m.occ_noise.iter().map(|x| x.jac1_pl)), mean(m.occ_noise.iter().map(|x| x.jac1_frz)));
    let g1 = on_ok >= 10 && mo1_p >= 0.88 && mo1_p >= mo1_f + 0.06 && ms1_p >= 0.88 && ms1_p >= ms1_f + 0.06 && mo2_p >= 0.78 && mj_p >= mj_f + 0.15 && mdg <= 0.15;

    let c16_ok = m.continual16.iter().filter(|x| x.blk_a >= 0.83 && x.blk_b >= 0.83 && x.blk_c >= 0.75 && x.all16 >= 0.85 && x.blk_a >= x.blk_a_norep + 0.30 && x.live_a >= 4.0 && x.live_c >= 4.0 && x.opp_jac_pl < x.opp_jac_frz && x.units_used >= 32).count();
    let (ma, mb, mc, m16, man) = (mean(m.continual16.iter().map(|x| x.blk_a)), mean(m.continual16.iter().map(|x| x.blk_b)), mean(m.continual16.iter().map(|x| x.blk_c)), mean(m.continual16.iter().map(|x| x.all16)), mean(m.continual16.iter().map(|x| x.blk_a_norep)));
    let (mla, mlc, mop, mof, mu) = (mean(m.continual16.iter().map(|x| x.live_a)), mean(m.continual16.iter().map(|x| x.live_c)), mean(m.continual16.iter().map(|x| x.opp_jac_pl)), mean(m.continual16.iter().map(|x| x.opp_jac_frz)), mean(m.continual16.iter().map(|x| x.units_used as f64)));
    let g2 = c16_ok >= 10 && m16 >= 0.90 && ma >= 0.90 && mc >= 0.85 && ma >= man + 0.40 && mla >= 4.5 && mlc >= 4.5 && mop <= mof - 0.10;

    let lcr_ok = m.live_corrupt_rev.iter().filter(|x| x.corrupt_acc_pl >= 0.80 && x.corrupt_acc_pl >= x.corrupt_acc_sham + 0.25 && x.rev_acc_pl >= 0.75 && x.keep_acc_pl >= 0.75).count();
    let (mcp, mcf, mcs, mrev, mkp) = (mean(m.live_corrupt_rev.iter().map(|x| x.corrupt_acc_pl)), mean(m.live_corrupt_rev.iter().map(|x| x.corrupt_acc_frz)), mean(m.live_corrupt_rev.iter().map(|x| x.corrupt_acc_sham)), mean(m.live_corrupt_rev.iter().map(|x| x.rev_acc_pl)), mean(m.live_corrupt_rev.iter().map(|x| x.keep_acc_pl)));
    let g3 = lcr_ok >= 10 && mcp >= 0.85 && mcp >= mcf + 0.05 && mrev >= 0.85 && mkp >= 0.80;

    let t3_ok = m.ablation.iter().filter(|x| x.all16_full > x.all16_nothird && x.opp_jac_full < x.opp_jac_nothird).count();
    let hm_ok = m.ablation.iter().filter(|x| x.rev_keep_full >= x.rev_keep_nohomeo).count();
    let (af, ant, ojf, ojnt) = (mean(m.ablation.iter().map(|x| x.all16_full)), mean(m.ablation.iter().map(|x| x.all16_nothird)), mean(m.ablation.iter().map(|x| x.opp_jac_full)), mean(m.ablation.iter().map(|x| x.opp_jac_nothird)));
    let (rkf, rknh, uf, unh) = (mean(m.ablation.iter().map(|x| x.rev_keep_full)), mean(m.ablation.iter().map(|x| x.rev_keep_nohomeo)), mean(m.ablation.iter().map(|x| x.units_full as f64)), mean(m.ablation.iter().map(|x| x.units_nohomeo as f64)));
    let g4 = t3_ok >= 10 && af >= ant + 0.08 && ojf <= ojnt - 0.12 && hm_ok >= 9 && rkf >= rknh + 0.10 && uf > unh;

    let ed_ok = m.ed_parity.iter().filter(|x| x.action_diffs == 0).count();
    let ro_ok = m.ro.iter().filter(|x| x.ok).count();
    let nb_ok = m.no_body.iter().filter(|x| x.max_auth == 0.0 && x.replay_acc == 0 && x.rf_updates == 0).count();
    let (wbt, wbf) = (mean(m.arcade_wb.iter().map(|x| x.rate_2h)), mean(m.arcade_wb_notool.iter().copied()));
    let md = m.arcade_wb.iter().zip(&m.arcade_wb_notool).map(|(a, &b)| (a.rate_2h - b).abs()).fold(0.0f64, f64::max);
    let g5 = ed_ok == 12 && ro_ok == 12 && nb_ok == 12 && wbt >= 0.45 && md == 0.0;

    vec![
        GateRow { id: "S65_plastic_cortex_occlusion_and_noise".into(), pass: g1, detail: format!("ok={on_ok}/12 | 1occ={mo1_p:.3} vs frz={mo1_f:.3} vs sham={mo1_s:.3} vs dg={mdg:.3} | salt={ms1_p:.3} vs {ms1_f:.3} | 2occ={mo2_p:.3} vs {mo2_f:.3} | jac={mj_p:.3} vs {mj_f:.3}") },
        GateRow { id: "S65_continual_3block_new_repr_and_retention".into(), pass: g2, detail: format!("ok={c16_ok}/12 | A={ma:.3} (norep={man:.3}) B={mb:.3} C={mc:.3} all16={m16:.3} | liveA={mla:+.2} liveC={mlc:+.2} | oppJ={mop:.3} vs frz={mof:.3} | units={mu:.1}") },
        GateRow { id: "S65_live_2d_corrupted_foraging_and_reversal".into(), pass: g3, detail: format!("ok={lcr_ok}/12 | corrupt={mcp:.3} vs frz={mcf:.3} vs sham={mcs:.3} | rev={mrev:.3} keep={mkp:.3}") },
        GateRow { id: "S65_plasticity_ablation_necessity".into(), pass: g4, detail: format!("3rd={t3_ok}/12 (all16={af:.3} vs {ant:.3}, oppJ={ojf:.3} vs {ojnt:.3}) | homeo={hm_ok}/12 (rev_keep={rkf:.3} vs {rknh:.3}, units={uf:.1} vs {unh:.1})") },
        GateRow { id: "S65_ed_parity_ro_ckpt_and_core_regression".into(), pass: g5, detail: format!("ed={ed_ok}/12 | ro={ro_ok}/12 | no_body={nb_ok}/12 (mx={:.4}) | arcade_wb={wbt:.4} vs {wbf:.4} (diff={md:.6})", m.no_body.iter().map(|x| x.max_auth).fold(0.0f32, f32::max)) },
    ]
}

fn fmt_probes(m: &ModeStage65) -> Vec<String> {
    let wd = m.wall_probe.iter().map(|x| x.win_delta).fold(0.0f32, f32::max);
    let td = m.wall_probe.iter().map(|x| x.theta_delta).fold(0.0f32, f32::max);
    let rf = m.wall_probe.iter().map(|x| x.rf_updates).max().unwrap_or(0);
    let au = m.wall_probe.iter().map(|x| x.agency_auth).fold(0.0f32, f32::max);
    vec![format!("S65_plastic_zero_contact_and_actionless_wall: max_win_delta={wd:.6}, max_theta_delta={td:.6}, max_rf_updates={rf}, max_agency_auth={au:.4} (ExpectedWall: zero contact/actionless/learn=false never fabricates receptive fields)")]
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage65 {
    let occ_noise = pmap(&SEEDS, th, |&s| run_occ_noise(s, mode));
    let continual16 = pmap(&SEEDS, th, |&s| run_continual16(s, mode));
    let live_corrupt_rev = pmap(&SEEDS, th, |&s| run_live_corrupt_rev(s, mode));
    let pairs: Vec<(u64, Continual16Seed)> = SEEDS.iter().copied().zip(continual16.iter().cloned()).collect();
    let ablation = pmap(&pairs, th, |(s, c16)| run_ablation(*s, mode, c16));
    let ed_parity = pmap(&SEEDS, th, |&s| run_ed_parity65(s, mode));
    let ro = pmap(&SEEDS, th, |&s| run_ro_ckpt65(s, mode));
    let no_body = pmap(&SEEDS, th, |&s| run_nobody65(s, mode));
    let wall_probe = pmap(&SEEDS, th, |&s| run_wall_probe65(s, mode));
    let arcade_wb = pmap(&SEEDS, th, |&s| run_arcade_cfg(CourtKind::WallBottom, s, mode, false, false));
    let arcade_wb_notool = pmap(&SEEDS, th, |&s| run_arcade_notool(s, mode));
    // Single-core sequential throughput with full_player (incl. plastic_cortex + event_driven + neural_replay).
    let (tool_plastic_us_on, _) = sim_p2d_plastic(SEEDS[0], mode, true, 4_096);
    ModeStage65 { mode: label.into(), occ_noise, continual16, live_corrupt_rev, ablation, ed_parity, ro, no_body, wall_probe, arcade_wb, arcade_wb_notool, tool_plastic_us_on }
}

pub fn run_stage65(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let (sb, ss) = (run_mode(Mode::SpikingBinary, "SpikingBinary", threads), run_mode(Mode::SparseScalar, "SparseScalar", threads));
    let tp = vec![
        TpRow { mode: "SpikingBinary".into(), task: "full_player_plastic_ed".into(), ticks: 4_096, ticks_per_sec: 1e6 / sb.tool_plastic_us_on.max(1e-9), us_per_tick: sb.tool_plastic_us_on },
        TpRow { mode: "SparseScalar".into(), task: "full_player_plastic_ed".into(), ticks: 4_096, ticks_per_sec: 1e6 / ss.tool_plastic_us_on.max(1e-9), us_per_tick: ss.tool_plastic_us_on },
    ];
    let report = Stage65Report { prereg_version: "stage6-5-v2-frozen-bb76927", prereg_commit: "bb76927", seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(), gates_spiking_binary: eval_gates(&sb), gates_sparse_scalar_ref: eval_gates(&ss), probes_spiking: fmt_probes(&sb), probes_scalar: fmt_probes(&ss), spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp };
    let (psb, pss) = (report.gates_spiking_binary.iter().filter(|x| x.pass).count(), report.gates_sparse_scalar_ref.iter().filter(|x| x.pass).count());
    println!("=== Stage 6.5 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary ({psb}/{} PASS):", report.gates_spiking_binary.len());
    for g in &report.gates_spiking_binary { println!("  {:<44} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_spiking { println!("  WALL {p}"); }
    println!("[REFERENCE ONLY] Mode::SparseScalar ({pss}/{} PASS):", report.gates_sparse_scalar_ref.len());
    for g in &report.gates_sparse_scalar_ref { println!("  {:<44} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_scalar { println!("  WALL {p}"); }
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core { println!("  {:<14} {:<24} {:>9.0} ticks/s ({:.2} us/tick)", r.mode, r.task, r.ticks_per_sec, r.us_per_tick); }
    if let Some(path) = out_path {
        if let Some(p) = std::path::Path::new(path).parent() && !p.as_os_str().is_empty() { std::fs::create_dir_all(p).map_err(|e| e.to_string())?; }
        std::fs::write(path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        println!("WROTE {path}");
    }
    Ok(())
}
