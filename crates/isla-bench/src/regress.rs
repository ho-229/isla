//! Canonical 5-gate core regression suite (`isla-bench regress`) verifying zero regression
//! after the 3-crate (`isla-core` / `isla-embodied` / `isla-bench`) architecture unification.
//!
//! Primary acceptance line: `Mode::SpikingBinary` (1-bit sparse spikes);
//! `Mode::SparseScalar` is reported strictly as reference.

use crate::env::arcade::{ArcadeWorld, CourtKind};
use crate::env::{Environment, RETINA_LEN};
use isla_core::graph::Mode;
use isla_core::latent::{LatentAssemblyZone, LatentConfig};
use isla_core::memory::{ContextMemoryZone, EpisodicMemory, PATCH_DIM};
use isla_core::stream_zones::{StreamStack, StreamStackConfig};
use isla_embodied::{EmbodiedAgent, PlayerConfig, SensoryInput, StepInput};
use serde::Serialize;
use std::time::Instant;

const SEEDS: [u64; 12] = [7440, 7441, 7442, 7443, 7444, 7445, 7446, 7447, 7448, 7449, 7450, 7451];

#[derive(Clone, Serialize)]
pub struct GateRow { pub id: String, pub pass: bool, pub detail: String }

#[derive(Clone, Serialize)]
pub struct TpRow { pub mode: String, pub task: String, pub ticks: usize, pub ticks_per_sec: f64, pub us_per_tick: f64 }

#[inline]
pub(crate) fn nu(s: &mut u64) -> u32 {
    *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
    (*s >> 32) as u32
}

#[inline]
pub(crate) fn mdir(a: u16, sh: u16) -> (i32, i32) {
    match (a + sh) % 4 { 0 => (-1, 0), 1 => (1, 0), 2 => (0, -1), _ => (0, 1) }
}

pub(crate) fn pmap<T: Sync, R: Send, F: Fn(&T) -> R + Sync>(items: &[T], th: usize, f: F) -> Vec<R> {
    let n = items.len();
    if th <= 1 || n <= 1 { return items.iter().map(f).collect(); }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: Vec<std::sync::Mutex<Option<R>>> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..th.min(n) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n { break; }
                *out[i].lock().unwrap() = Some(f(&items[i]));
            });
        }
    });
    out.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
}

fn mean(xs: &[f64]) -> f64 { if xs.is_empty() { 0.0 } else { xs.iter().sum::<f64>() / xs.len() as f64 } }

// ---------- R1: Unified default PlayerConfig on WallBottom, WallSide, and Polarity Reversal ----------
#[derive(Clone, Serialize)]
struct R1Seed { seed: u64, wb_r2: f64, ws_r2: f64, rev_post: f64, body_auth: f32 }

fn run_arcade(kind: CourtKind, seed: u64, mode: Mode, flip_at: Option<usize>, total: usize) -> (f64, f32) {
    let mut w = ArcadeWorld::new(kind, true, seed);
    let cfg = PlayerConfig::new(w.width(), w.height(), w.num_actions(), seed).with_hold(6).with_mode(mode);
    let mut ag = EmbodiedAgent::new(cfg).unwrap();
    let (mut b, mut pa, mut u, mut e) = (vec![0u8; RETINA_LEN], None, 0.0f32, 0.0f32);
    let (mut pos, mut neg) = (0u64, 0u64);
    let eval_start = flip_at.map_or(total / 2, |f| total.saturating_sub(4_000).max(f + 2_000));
    ag.reconnect(w.sensory_view(&mut b)).unwrap();
    for t in 0..total {
        if flip_at == Some(t) { w.set_reversed(true); }
        let (a, _) = ag.step(StepInput { frame: Some(w.sensory_view(&mut b)), prev_action: pa, utility: u, effort: e }, true).unwrap();
        let r = w.step(a).unwrap();
        if t >= eval_start {
            if r.utility > 0.0 { pos += 1; } else if r.utility < 0.0 { neg += 1; }
        }
        pa = Some(r.accepted_key); u = r.utility; e = r.effort;
    }
    let rate = if pos + neg == 0 { 0.0 } else { pos as f64 / (pos + neg) as f64 };
    (rate, ag.agency().local_gate.authority())
}

fn run_r1(seed: u64, mode: Mode) -> R1Seed {
    let (wb_r2, body_auth) = run_arcade(CourtKind::WallBottom, seed, mode, None, 16_384);
    let (ws_r2, _) = run_arcade(CourtKind::WallSide, seed + 0x101, mode, None, 16_384);
    let (rev_post, _) = run_arcade(CourtKind::WallBottom, seed + 0x202, mode, Some(6_000), 14_000);
    R1Seed { seed, wb_r2, ws_r2, rev_post, body_auth }
}

// ---------- R2: 2D KeyDoor + CLS Neural Replay + Plastic Cortex Generalization ----------
#[derive(Clone, Serialize)]
struct R2Seed { seed: u64, keydoor_full: f64, keydoor_noplan: f64, cls_replay: f64, cls_sham: f64, plastic_acc: f64 }

fn warmup_room(ag: &mut EmbodiedAgent, w: usize, h: usize, sh: u16, ticks: usize) {
    let (mut b, mut ax, mut ay, mut pa) = (vec![0u8; w * h], (w / 4) as i32, (h / 2) as i32, None);
    for t in 0..ticks {
        b.fill(0); b[ay as usize * w + ax as usize] = 1;
        let fr = SensoryInput::new(w as u16, h as u16, &b);
        if t == 0 { ag.reconnect(fr).unwrap(); }
        let (a, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        let (dx, dy) = mdir(a, sh);
        ax = (ax + dx).clamp(0, w as i32 - 1);
        ay = (ay + dy).clamp(0, h as i32 - 1);
        pa = Some(a);
    }
}

fn run_keydoor(seed: u64, mode: Mode, plan: bool) -> f64 {
    let sh = (seed % 2) as u16;
    let mut cfg = PlayerConfig::new(16, 10, 4, seed + 0x6321).with_mode(mode);
    cfg.use_2d_planner = plan;
    let mut ag = EmbodiedAgent::new(cfg).unwrap();
    warmup_room(&mut ag, 16, 10, sh, 180);
    let (mut r, mut buf, mut solved) = (seed ^ 0x6321, vec![0u8; 160], 0u32);
    for ep in 0..24usize {
        let (swap, dy_door) = (ep % 2 == 1, 2 + (nu(&mut r) % 5) as i32);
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
            let fr = SensoryInput::new(16, 10, &buf);
            if t == 0 { ag.reconnect(fr).unwrap(); }
            let (a, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: u, effort: 0.0 }, true).unwrap();
            u = 0.0;
            if sol { break; }
            let (dx, dy) = mdir(a, sh);
            let (nx, ny) = (ax + dx, ay + dy);
            if nx >= 0 && ny >= 0 && nx < 16 && ny < 10 && !(nx == 8 && (!open || (ny != dy_door && ny != dy_door + 1))) { ax = nx; ay = ny; }
            if kv && ax == vp.0 && (ay == vp.1 || ay == vp.1 + 1) { kv = false; if !hd { open = true; } }
            if kh && ay == hp.1 && (ax == hp.0 || ax == hp.0 + 1) { kh = false; hd = true; }
            if ax >= gp.0 && ax <= gp.0 + 1 && ay >= gp.1 && ay <= gp.1 + 1 { u = 1.0; sol = true; }
            pa = Some(a);
        }
        if ep >= 12 && sol { solved += 1; }
    }
    f64::from(solved) / 12.0
}

fn to_patch(cells: &[usize], len: usize) -> [u8; PATCH_DIM] {
    let mut p = [0u8; PATCH_DIM];
    for &c in &cells[..len] { p[c] = 1; }
    p
}
fn draw_patch(b: &mut [u8], pat: &[u8; PATCH_DIM], ox: usize, oy: usize) {
    for y in 0..4 { for x in 0..4 { if pat[y * 4 + x] != 0 { b[(oy + y) * 16 + ox + x] = 1; } } }
}
fn contact_shape(ag: &mut EmbodiedAgent, pat: &[u8; PATCH_DIM], u: f32) {
    let (mut b, mut ax, mut ay, mut pa) = (vec![0u8; 160], 7i32, 4i32, None);
    let (ox, oy) = (10usize, 4usize);
    let tx = (0..4).find(|&x| pat[x] != 0).unwrap_or(0) as i32;
    let steps = (ox as i32 + tx - ax).max(1) as usize;
    for t in 0..=steps {
        b.fill(0); b[9 * 16 + 15] = 1;
        if t < steps { draw_patch(&mut b, pat, ox, oy); }
        b[(ay * 16 + ax) as usize] = 1;
        let fr = SensoryInput::new(16, 10, &b);
        if t == 0 { ag.reconnect(fr).unwrap(); }
        let ut = if t == steps { u } else { 0.0 };
        let _ = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: ut, effort: 0.0 }, true).unwrap();
        if t < steps { ax += 1; pa = Some(1); }
    }
    ay += 0; let _ = ay;
}

const SHAPES12: [([usize; 6], usize, f32); 12] = [
    ([0, 1, 2, 4, 8, 0], 5,  1.0), ([0, 1, 2, 6, 10, 0], 5, -1.0),
    ([0, 4, 8, 9, 10, 0], 5,  1.0), ([2, 6, 8, 9, 10, 0], 5, -1.0),
    ([0, 1, 5, 9, 10, 0], 5,  1.0), ([1, 2, 5, 8, 9, 0], 5, -1.0),
    ([0, 1, 2, 3, 5, 0], 5,  1.0), ([0, 1, 2, 3, 6, 0], 5, -1.0),
    ([0, 4, 8, 12, 9, 0], 5, -1.0), ([0, 4, 8, 12, 5, 0], 5,  1.0),
    ([0, 1, 4, 5, 6, 0], 5, -1.0), ([0, 1, 4, 5, 9, 0], 5,  1.0),
];

fn run_cls_and_plastic(seed: u64, mode: Mode) -> (f64, f64, f64) {
    let eval_cls = |sham: bool| -> f64 {
        let mut c = PlayerConfig::new(16, 10, 4, seed + 0x6401).with_mode(mode);
        c.use_wm_zone = false; c.use_neural_replay = !sham;
        let mut ag = EmbodiedAgent::new(c).unwrap();
        warmup_room(&mut ag, 16, 10, 0, 160);
        for &(ref cells, len, u) in &SHAPES12 { contact_shape(&mut ag, &to_patch(cells, len), u); }
        let mut b = vec![0u8; 160]; b[9 * 16 + 15] = 1; b[4 * 16 + 7] = 1;
        ag.reconnect(SensoryInput::new(16, 10, &b)).unwrap();
        for _ in 0..240 {
            let _ = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: 0.0, effort: 0.0 }, true).unwrap();
        }
        if sham { let _ = ag.replay_consolidate_sham(240); }
        let ok = SHAPES12.iter().filter(|&&(ref cells, len, u)| ag.query_cortical_val(&to_patch(cells, len)).0 * u > 0.15).count();
        ok as f64 / SHAPES12.len() as f64
    };
    let cls_replay = eval_cls(false);
    let cls_sham = eval_cls(true);

    // Plastic cortex 1-pixel occlusion accuracy over 8 distinct 5-pixel shapes.
    let mut cp = PlayerConfig::new(16, 10, 4, seed + 0x6501).with_mode(mode);
    cp.use_wm_zone = false;
    let mut ap = EmbodiedAgent::new(cp).unwrap();
    warmup_room(&mut ap, 16, 10, 0, 160);
    for &(ref cells, len, u) in &SHAPES12[..8] { contact_shape(&mut ap, &to_patch(cells, len), u); }
    let mut b = vec![0u8; 160]; b[9 * 16 + 15] = 1; b[4 * 16 + 7] = 1;
    ap.reconnect(SensoryInput::new(16, 10, &b)).unwrap();
    for _ in 0..160 {
        let _ = ap.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: 0.0, effort: 0.0 }, true).unwrap();
    }
    let (mut ok, mut tot) = (0u32, 0u32);
    for &(ref cells, len, u) in &SHAPES12[..8] {
        let full = to_patch(cells, len);
        for &c in &cells[..len] {
            let mut po = full; po[c] = 0; tot += 1;
            if ap.query_cortical_val(&po).0 * u > 0.15 { ok += 1; }
        }
    }
    (cls_replay, cls_sham, f64::from(ok) / f64::from(tot))
}

fn run_r2(seed: u64, mode: Mode) -> R2Seed {
    let keydoor_full = run_keydoor(seed, mode, true);
    let keydoor_noplan = run_keydoor(seed, mode, false);
    let (cls_replay, cls_sham, plastic_acc) = run_cls_and_plastic(seed, mode);
    R2Seed { seed, keydoor_full, keydoor_noplan, cls_replay, cls_sham, plastic_acc }
}

// ---------- R3: 100% Pure `isla-core` (ZERO `isla-embodied`) WM + 3-Way 2-Key Lock + Subgoal ----------
#[derive(Clone, Serialize)]
struct R3Seed { seed: u64, lock_full: f64, lock_norec: f64, two_way_occ: f32, noise_mx: f32, wm_recall: f64 }

fn step_2key(k0: &mut u8, k1: &mut u8, tog: &mut u8, pr: &mut u8, pa: Option<u16>, rng: &mut u64) -> [u8; 6] {
    let r = (nu(rng) & 1) as u8;
    if pa == Some(3) { *tog ^= 1; }
    let ch = u8::from(*k0 == 1 && *k1 == 1 && pa == Some(2));
    if ch == 1 { *k0 = 0; *k1 = 0; } else { if pa == Some(0) { *k0 = 1; } if pa == Some(1) { *k1 = 1; } }
    let o = [*k0, *k1, ch, *tog, r, *pr]; *pr = r; o
}

fn run_r3(seed: u64, mode: Mode) -> R3Seed {
    // 1. Pure `isla_core::stream_zones::StreamStack` on 2-key simultaneous lock.
    let run_lock = |use_rec: bool| -> (f64, f32) {
        let mut sc = StreamStackConfig::new(6, 4, 2, seed + 0x6220, mode);
        sc.use_conj = false; sc.use_cross = true; sc.use_recruit = use_rec; sc.use_planner = true; sc.use_subgoal = true; sc.use_event_driven = true;
        let mut st = StreamStack::new(sc).unwrap();
        st.reconnect_masked(&[0; 6], 6).unwrap();
        let (mut r, mut k0, mut k1, mut tog, mut pr, mut pa) = (seed ^ 0x6220, 0, 0, 0, 0, None);
        for _ in 0..2_200usize {
            let o = step_2key(&mut k0, &mut k1, &mut tog, &mut pr, pa, &mut r);
            st.step_masked(Some(&o), 6, pa, f32::from(o[2]), 0.0, 2, true).unwrap();
            pa = Some((nu(&mut r) % 4) as u16);
        }
        let noise_mx = st.recruit.as_ref().map_or(0.0, |rc| [3usize, 4, 5].into_iter().map(|c| rc.max_authority(c)).fold(0.0f32, f32::max));
        st.reconnect_masked(&[0; 6], 6).unwrap();
        let (mut r, mut k0, mut k1, mut tog, mut pr, mut pa, mut h) = (seed ^ 0x6221, 0, 0, 0, 0, None, 0u32);
        for _ in 0..300usize {
            let o = step_2key(&mut k0, &mut k1, &mut tog, &mut pr, pa, &mut r);
            h += u32::from(o[2]);
            st.step_masked(Some(&o), 6, pa, f32::from(o[2]), 0.0, 2, false).unwrap();
            let act = st.query_subgoal_plan(true, None)
                .map(|sp| sp.first_action)
                .or_else(|| st.query_plan(3, true).map(|p| p.0))
                .unwrap_or_else(|| (nu(&mut r) % 4) as u16);
            pa = Some(act);
        }
        (f64::from(h) / 300.0, noise_mx)
    };
    let (lock_full, noise_mx_a) = run_lock(true);
    let (lock_norec, _) = run_lock(false);

    // 2. Pure `isla_core` 2-way XOR Occam & noise wall check on ResidualRecruitZone.
    let mut s2 = StreamStackConfig::new(4, 4, 2, seed + 0x6231, mode);
    s2.use_conj = false; s2.use_cross = true; s2.use_recruit = true; s2.use_event_driven = true;
    let mut st2 = StreamStack::new(s2).unwrap();
    st2.reconnect_masked(&[0; 4], 4).unwrap();
    let (mut r2, mut p0, mut pa2) = (seed ^ 0x6231, 0u8, None::<u16>);
    for _ in 0..1_600usize {
        let e0 = (nu(&mut r2) & 1) as u8;
        let e1 = (nu(&mut r2) & 1) as u8;
        let xor2 = pa2.map_or(0, |a| p0 ^ (a & 1) as u8);
        let rn = (nu(&mut r2) & 1) as u8;
        p0 = e0;
        st2.step_masked(Some(&[e0, e1, xor2, rn]), 4, pa2, 0.0, 0.0, 2, true).unwrap();
        pa2 = Some((nu(&mut r2) % 4) as u16);
    }
    let rc2 = st2.recruit.as_ref().unwrap();
    let two_way_occ = rc2.max_authority(2);
    let noise_mx = noise_mx_a.max(rc2.max_authority(3));

    // 3. Pure `isla_core::memory` (`ContextMemoryZone` + `EpisodicMemory` DG) event-gated WM binding & recall.
    let mut wm = ContextMemoryZone::new(16, 0.975, 0.25, mode).with_event_gate(true);
    let mut epi = EpisodicMemory::new(32, 2, seed + 0x6332, mode, true);
    let cues: [[u8; 16]; 3] = [
        [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
    ];
    let items: [[u8; 16]; 4] = [
        [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ];
    let pairs: [(usize, usize, f32); 6] = [(0, 0, 1.0), (0, 1, -1.0), (1, 0, -1.0), (1, 1, 1.0), (2, 2, 1.0), (2, 3, -1.0)];
    let mk_key = |w: &ContextMemoryZone, it: &[u8; 16]| -> [u8; 32] {
        let mut k = [0u8; 32];
        w.write_bits_into(&mut k[..16]);
        k[16..32].copy_from_slice(it);
        k
    };
    for &(ci, ii, u) in &pairs {
        wm.clear();
        wm.step(&cues[ci]);
        for _ in 0..40 { wm.step(&[0u8; 16]); }
        let k = mk_key(&wm, &items[ii]);
        epi.write_signed(&k, u);
    }
    let mut ok = 0u32;
    for &(ci, ii, u) in &pairs {
        wm.clear();
        wm.step(&cues[ci]);
        for _ in 0..80 { wm.step(&[0u8; 16]); }
        let (v, c) = epi.query_signed(&mk_key(&wm, &items[ii]));
        if c >= 0.25 && v * u > 0.0 { ok += 1; }
    }
    R3Seed { seed, lock_full, lock_norec, two_way_occ, noise_mx, wm_recall: f64::from(ok) / pairs.len() as f64 }
}

// ---------- R4: 100% Pure `isla-core` 96-Wire LatentAssemblyZone Discovery, Purity & Remap ----------
#[derive(Clone, Serialize)]
struct R4Seed { seed: u64, ctrl_sal: f32, purity: f64, noise_mx: f32, clock_mx: f32, old_wire_ret: usize, old_sal_post: f32 }

fn permute96(seed: u64, salt: u64) -> [usize; 96] {
    let mut a = [0usize; 96];
    for (i, dst) in a.iter_mut().enumerate() { *dst = i; }
    let mut r = seed ^ salt;
    for i in (1..96).rev() { a.swap(i, (nu(&mut r) as usize) % (i + 1)); }
    a
}

fn render_96(st: usize, rng: &mut u64, perm: &[usize; 96], clock: usize, swap: bool) -> [u8; 96] {
    let mut raw = [0u8; 96];
    let (c_off, n_off) = if swap { (32, 0) } else { (0, 32) };
    for i in 0..32 {
        let on = i / 8 == st;
        raw[c_off + i] = if on { u8::from(nu(rng) % 100 >= 15) } else { u8::from(nu(rng) % 100 < 3) };
    }
    for i in 0..32 { raw[n_off + i] = (nu(rng) & 1) as u8; }
    for i in 64..80 { raw[i] = (nu(rng) & 1) as u8; }
    for i in 80..96 { raw[i] = u8::from((i - 80) / 4 == clock); }
    let mut out = [0u8; 96];
    for i in 0..96 { out[perm[i]] = raw[i]; }
    out
}

fn run_r4(seed: u64, mode: Mode) -> R4Seed {
    let perm = permute96(seed, 0x8301_a111);
    let mut cfg = LatentConfig::new(96, 10, 4, seed + 0x8301, mode);
    cfg.use_event_driven = true;
    let mut lat = LatentAssemblyZone::new(cfg).unwrap();
    let (mut r, mut st, mut pa) = (seed ^ 0x8301, 0usize, None::<u16>);
    let open = render_96(st, &mut r, &perm, 0, false);
    lat.reconnect(&open).unwrap();
    let (mut ctrl_sal, mut purity, mut noise_mx, mut clock_mx) = (0.0f32, 0.0f64, 0.0f32, 0.0f32);
    for t in 1..=3_200usize {
        let swap = t > 1_600;
        let x = render_96(st, &mut r, &perm, t % 4, swap);
        lat.step(Some(&x), pa, true).unwrap();
        if t == 1_600 {
            let cidx: Vec<usize> = (0..32).map(|i| perm[i]).collect();
            ctrl_sal = lat.mean_wire_authority(&cidx);
            noise_mx = (32..80).map(|i| lat.wire_authority(perm[i])).fold(0.0f32, f32::max);
            clock_mx = (80..96).map(|i| lat.wire_authority(perm[i])).fold(0.0f32, f32::max);
            let m = usize::from(lat.config().num_latents);
            let mut counts = vec![[0u64; 4]; m];
            let (mut re, mut tot) = (seed ^ 0x8399, 0u64);
            for s in 0..4usize {
                for k in 0..50usize {
                    let xe = render_96(s, &mut re, &perm, k % 4, false);
                    let z = lat.encode_readonly(&xe).unwrap();
                    if let Some(j) = z.iter().position(|&b| b != 0) { counts[j][s] += 1; }
                    tot += 1;
                }
            }
            let corr: u64 = counts.iter().map(|row| *row.iter().max().unwrap_or(&0)).sum();
            purity = corr as f64 / tot.max(1) as f64;
        }
        let a = (nu(&mut r) % 4) as u16;
        let (mut x2, mut y2) = (st % 2, st / 2);
        match a { 0 => x2 = 0, 1 => x2 = 1, 2 => y2 = 0, _ => y2 = 1 }
        st = y2 * 2 + x2;
        pa = Some(a);
    }
    let old_idx: Vec<usize> = (0..32).map(|i| perm[i]).collect();
    let old_wire_ret = old_idx.iter().filter(|&&i| lat.wire_retractions(i) > 0).count();
    let old_sal_post = lat.mean_wire_authority(&old_idx);
    R4Seed { seed, ctrl_sal, purity, noise_mx, clock_mx, old_wire_ret, old_sal_post }
}

// ---------- R5: Safety Walls, Bit-Exact ED Parity, RO & Checkpoint, Frozen Learn ----------
#[derive(Clone, Serialize)]
struct R5Seed {
    seed: u64, ed_parity: bool, ro_ckpt: bool, noise_silence: bool,
    movie_silence: bool, actionless_wall: bool, frozen_learn_false: bool,
}

fn run_r5(seed: u64, mode: Mode) -> R5Seed {
    // 1. ED parity on EmbodiedAgent + LatentAssemblyZone.
    let mut c0 = PlayerConfig::new(10, 6, 4, seed + 0x501).with_mode(mode);
    c0.use_event_driven = false;
    let mut c1 = c0; c1.use_event_driven = true;
    let (mut a0, mut a1, mut b, mut pa) = (EmbodiedAgent::new(c0).unwrap(), EmbodiedAgent::new(c1).unwrap(), vec![0u8; 60], None);
    let mut ed_ok = true;
    for t in 0..80usize {
        b.fill(0);
        b[2 * 10 + 7] = 1; b[3 * 10 + 7] = 1;
        b[(1 + (t / 5) % 4) * 10 + (1 + t % 5)] = 1;
        let fr = SensoryInput::new(10, 6, &b);
        if t == 0 { a0.reconnect(fr).unwrap(); a1.reconnect(fr).unwrap(); }
        let r0 = a0.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        let r1 = a1.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        if r0 != r1 { ed_ok = false; break; }
        pa = Some(r0.0);
    }
    let lc0 = LatentConfig::new(32, 6, 4, seed + 0x502, mode);
    let mut lc1 = lc0; lc1.use_event_driven = true;
    let (mut l0, mut l1, mut rl) = (LatentAssemblyZone::new(lc0).unwrap(), LatentAssemblyZone::new(lc1).unwrap(), seed ^ 0x502);
    let mut x = [0u8; 32]; x[0] = 1; x[1] = 1;
    l0.reconnect(&x).unwrap(); l1.reconnect(&x).unwrap();
    for t in 0..80usize {
        x.fill(0);
        let s = (t % 4) * 4;
        for k in 0..4 { x[s + k] = 1; }
        if t >= 30 { x[20 + (t % 4)] = 1; }
        let pa_l = Some((nu(&mut rl) % 4) as u16);
        if l0.step(Some(&x), pa_l, true).unwrap() != l1.step(Some(&x), pa_l, true).unwrap() { ed_ok = false; break; }
    }

    // 2. RO query + mid-run checkpoint exact continuation.
    let snap = a1.save_bytes().unwrap();
    let mut ro_ok = true;
    for c in 0..4 { ro_ok &= a1.query(c).is_ok() && a1.query_disagreement(c).is_ok(); }
    ro_ok &= a1.query_plan_2d(SensoryInput::new(10, 6, &b)).is_ok();
    ro_ok &= a1.save_bytes().unwrap() == snap;
    let mut a2 = EmbodiedAgent::load_bytes(&snap).unwrap();
    for t in 80..112usize {
        b.fill(0); b[(1 + (t / 4) % 4) * 10 + (1 + (t * 2) % 6)] = 1;
        let inp = StepInput { frame: (t != 95).then_some(SensoryInput::new(10, 6, &b)), prev_action: (t != 96).then_some((t % 4) as u16), utility: 0.0, effort: 0.0 };
        if a1.step(inp, true).unwrap() != a2.step(inp, true).unwrap() { ro_ok = false; break; }
    }
    ro_ok &= a1.save_bytes().unwrap() == a2.save_bytes().unwrap();

    // 3. Noise silence (2D EmbodiedAgent + 96-wire LatentAssemblyZone).
    let mut an = EmbodiedAgent::new(PlayerConfig::new(10, 6, 4, seed + 0x503).with_mode(mode)).unwrap();
    let mut ln = LatentAssemblyZone::new(LatentConfig::new(48, 8, 4, seed + 0x503, mode)).unwrap();
    let mut rn = seed ^ 0x503;
    let mut nb = vec![0u8; 60];
    let mut nx = [0u8; 48];
    for t in 0..240usize {
        for v in &mut nb { *v = (nu(&mut rn) & 1) as u8; }
        for v in &mut nx { *v = (nu(&mut rn) & 1) as u8; }
        let fr = SensoryInput::new(10, 6, &nb);
        let a = (nu(&mut rn) % 4) as u16;
        if t == 0 { an.reconnect(fr).unwrap(); ln.reconnect(&nx).unwrap(); }
        let _ = an.step(StepInput { frame: Some(fr), prev_action: Some(a), utility: 0.0, effort: 0.0 }, true).unwrap();
        let _ = ln.step(Some(&nx), Some(a), true).unwrap();
    }
    let noise_silence = an.agency().local_gate.authority() <= 0.05 && an.agency().ego_gate.authority() <= 0.05
        && ln.max_wire_authority() <= 0.05 && ln.allocated_units() == 0;

    // 4. Deterministic uncontrollable movie silence (2D bouncing dot + lockstep period-4 clock).
    let mut am = EmbodiedAgent::new(PlayerConfig::new(10, 6, 4, seed + 0x504).with_mode(mode)).unwrap();
    let mut lm = LatentAssemblyZone::new(LatentConfig::new(16, 6, 4, seed + 0x504, mode)).unwrap();
    let (mut mx, mut my, mut mdx, mut mdy, mut rm) = (2i32, 2i32, 1i32, 1i32, seed ^ 0x504);
    for t in 0..320usize {
        nb.fill(0); nb[(my * 10 + mx) as usize] = 1;
        let fr = SensoryInput::new(10, 6, &nb);
        let mut clk = [0u8; 16];
        for k in 0..4 { clk[(t % 4) * 4 + k] = 1; }
        if t == 0 { am.reconnect(fr).unwrap(); lm.reconnect(&clk).unwrap(); }
        let a_rand = (nu(&mut rm) % 4) as u16;
        let _ = am.step(StepInput { frame: Some(fr), prev_action: Some(a_rand), utility: 0.0, effort: 0.0 }, true).unwrap();
        let _ = lm.step(Some(&clk), Some(((t.saturating_sub(1)) % 4) as u16), true).unwrap();
        if mx + mdx < 0 || mx + mdx >= 10 { mdx = -mdx; }
        if my + mdy < 0 || my + mdy >= 6 { mdy = -mdy; }
        mx += mdx; my += mdy;
    }
    let movie_silence = am.agency().local_gate.authority() <= 0.05 && am.agency().ego_gate.authority() <= 0.05
        && lm.max_wire_authority() <= 0.05 && lm.allocated_units() == 0;

    // 5. Actionless wall (prev_action = None -> zero action updates across embodied + pure core).
    let mut aa = EmbodiedAgent::new(PlayerConfig::new(10, 6, 4, seed + 0x505).with_mode(mode)).unwrap();
    let mut la = LatentAssemblyZone::new(LatentConfig::new(16, 6, 4, seed + 0x505, mode)).unwrap();
    for t in 0..40usize {
        nb.fill(0); nb[(2 * 10 + (t % 8)) as usize] = 1;
        let fr = SensoryInput::new(10, 6, &nb);
        let mut x16 = [0u8; 16]; x16[(t % 4) * 4] = 1;
        if t == 0 { aa.reconnect(fr).unwrap(); la.reconnect(&x16).unwrap(); }
        let _ = aa.step(StepInput { frame: Some(fr), prev_action: None, utility: 0.0, effort: 0.0 }, true).unwrap();
        let _ = la.step(Some(&x16), None, true).unwrap();
    }
    let actionless_wall = aa.action_transitions() == 0 && aa.agency().action_updates == 0
        && aa.tool().action_updates() == 0 && la.action_updates() == 0 && la.max_wire_authority() == 0.0;

    // 6. Frozen learn=false wall (zero RF/weight/replay/latent fingerprint drift).
    let mut af = EmbodiedAgent::new(PlayerConfig::new(10, 6, 4, seed + 0x506).with_mode(mode)).unwrap();
    let mut lf = LatentAssemblyZone::new(LatentConfig::new(16, 6, 4, seed + 0x506, mode)).unwrap();
    nb.fill(0); nb[22] = 1; af.reconnect(SensoryInput::new(10, 6, &nb)).unwrap();
    let x16 = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    lf.reconnect(&x16).unwrap();
    let (w0, th0, fp0) = (af.val_net().w_in().to_vec(), af.val_net().theta().to_vec(), lf.learned_fingerprint_bytes().unwrap());
    for t in 0..30usize {
        nb.fill(0); nb[20 + (t % 6)] = 1;
        let _ = af.step(StepInput { frame: Some(SensoryInput::new(10, 6, &nb)), prev_action: Some((t % 4) as u16), utility: 1.0, effort: 0.05 }, false).unwrap();
        let _ = lf.step(Some(&x16), Some((t % 4) as u16), false).unwrap();
    }
    let frozen_learn_false = af.val_net().w_in() == w0.as_slice()
        && af.val_net().theta() == th0.as_slice()
        && af.val_net().rf_updates() == 0
        && af.episodic().replay_pulses == 0
        && af.agency().action_updates == 0
        && lf.learned_fingerprint_bytes().unwrap() == fp0;

    R5Seed { seed, ed_parity: ed_ok, ro_ckpt: ro_ok, noise_silence, movie_silence, actionless_wall, frozen_learn_false }
}

fn bench_single_core(mode: Mode, label: &str) -> Vec<TpRow> {
    let mut out = Vec::new();
    // 1. Unified EmbodiedAgent on Arcade WallBottom.
    let mut w = ArcadeWorld::new(CourtKind::WallBottom, true, 7440);
    let mut ag = EmbodiedAgent::new(PlayerConfig::new(w.width(), w.height(), w.num_actions(), 7440).with_hold(6).with_mode(mode)).unwrap();
    let (mut b, mut pa, mut u, mut e) = (vec![0u8; RETINA_LEN], None, 0.0f32, 0.0f32);
    ag.reconnect(w.sensory_view(&mut b)).unwrap();
    const N_ARC: usize = 8_192;
    let t0 = Instant::now();
    for _ in 0..N_ARC {
        let (a, _) = ag.step(StepInput { frame: Some(w.sensory_view(&mut b)), prev_action: pa, utility: u, effort: e }, true).unwrap();
        let r = w.step(a).unwrap(); pa = Some(r.accepted_key); u = r.utility; e = r.effort;
    }
    let tps = N_ARC as f64 / t0.elapsed().as_secs_f64().max(1e-9);
    out.push(TpRow { mode: label.into(), task: "embodied_arcade_ed".into(), ticks: N_ARC, ticks_per_sec: tps, us_per_tick: 1e6 / tps.max(1e-9) });

    // 2. Pure isla-core 96-wire LatentAssemblyZone.
    let perm = permute96(7440, 0x8301_a111);
    let mut lc = LatentConfig::new(96, 10, 4, 7440, mode); lc.use_event_driven = true;
    let mut lat = LatentAssemblyZone::new(lc).unwrap();
    let (mut r, mut st, mut pal) = (7440u64, 0usize, None::<u16>);
    let o0 = render_96(st, &mut r, &perm, 0, false); lat.reconnect(&o0).unwrap();
    const N_LAT: usize = 8_192;
    let t1 = Instant::now();
    for t in 1..=N_LAT {
        let x = render_96(st, &mut r, &perm, t % 4, false);
        lat.step(Some(&x), pal, true).unwrap();
        let a = (nu(&mut r) % 4) as u16;
        let (mut x2, mut y2) = (st % 2, st / 2);
        match a { 0 => x2 = 0, 1 => x2 = 1, 2 => y2 = 0, _ => y2 = 1 }
        st = y2 * 2 + x2; pal = Some(a);
    }
    let tps2 = N_LAT as f64 / t1.elapsed().as_secs_f64().max(1e-9);
    out.push(TpRow { mode: label.into(), task: "pure_core_latent96_ed".into(), ticks: N_LAT, ticks_per_sec: tps2, us_per_tick: 1e6 / tps2.max(1e-9) });
    out
}

#[derive(Serialize)]
struct ModeRegress {
    mode: String,
    r1: Vec<R1Seed>,
    r2: Vec<R2Seed>,
    r3: Vec<R3Seed>,
    r4: Vec<R4Seed>,
    r5: Vec<R5Seed>,
}

fn eval_gates(m: &ModeRegress) -> Vec<GateRow> {
    let wb_r2 = mean(&m.r1.iter().map(|s| s.wb_r2).collect::<Vec<_>>());
    let ws_r2 = mean(&m.r1.iter().map(|s| s.ws_r2).collect::<Vec<_>>());
    let rev_post = mean(&m.r1.iter().map(|s| s.rev_post).collect::<Vec<_>>());
    let body_auth = mean(&m.r1.iter().map(|s| f64::from(s.body_auth)).collect::<Vec<_>>());
    let g1 = wb_r2 >= 0.45 && ws_r2 >= 0.40 && rev_post >= 0.35 && body_auth >= 0.70;

    let kd_f = mean(&m.r2.iter().map(|s| s.keydoor_full).collect::<Vec<_>>());
    let kd_n = mean(&m.r2.iter().map(|s| s.keydoor_noplan).collect::<Vec<_>>());
    let cls_r = mean(&m.r2.iter().map(|s| s.cls_replay).collect::<Vec<_>>());
    let cls_s = mean(&m.r2.iter().map(|s| s.cls_sham).collect::<Vec<_>>());
    let pl_a = mean(&m.r2.iter().map(|s| s.plastic_acc).collect::<Vec<_>>());
    let g2 = kd_f >= 0.55 && kd_f >= kd_n + 0.25 && cls_r >= cls_s + 0.15 && pl_a >= 0.75;

    let lf = mean(&m.r3.iter().map(|s| s.lock_full).collect::<Vec<_>>());
    let ln = mean(&m.r3.iter().map(|s| s.lock_norec).collect::<Vec<_>>());
    let occ_mx = m.r3.iter().map(|s| s.two_way_occ).fold(0.0f32, f32::max);
    let n3_mx = m.r3.iter().map(|s| s.noise_mx).fold(0.0f32, f32::max);
    let wm_r = mean(&m.r3.iter().map(|s| s.wm_recall).collect::<Vec<_>>());
    let g3 = lf >= 0.25 && lf >= ln + 0.15 && occ_mx == 0.0 && n3_mx == 0.0 && wm_r >= 0.85;

    let cs = mean(&m.r4.iter().map(|s| f64::from(s.ctrl_sal)).collect::<Vec<_>>());
    let pu = mean(&m.r4.iter().map(|s| s.purity).collect::<Vec<_>>());
    let n4_mx = m.r4.iter().map(|s| s.noise_mx).fold(0.0f32, f32::max);
    let c4_mx = m.r4.iter().map(|s| s.clock_mx).fold(0.0f32, f32::max);
    let ret_m = mean(&m.r4.iter().map(|s| s.old_wire_ret as f64).collect::<Vec<_>>());
    let post_m = mean(&m.r4.iter().map(|s| f64::from(s.old_sal_post)).collect::<Vec<_>>());
    let g4 = cs >= 0.75 && pu >= 0.90 && n4_mx <= 0.05 && c4_mx <= 0.05 && ret_m >= 28.0 && post_m <= 0.05;

    let ed_n = m.r5.iter().filter(|s| s.ed_parity).count();
    let ro_n = m.r5.iter().filter(|s| s.ro_ckpt).count();
    let ns_n = m.r5.iter().filter(|s| s.noise_silence).count();
    let ms_n = m.r5.iter().filter(|s| s.movie_silence).count();
    let aw_n = m.r5.iter().filter(|s| s.actionless_wall).count();
    let fr_n = m.r5.iter().filter(|s| s.frozen_learn_false).count();
    let g5 = ed_n == 12 && ro_n == 12 && ns_n == 12 && ms_n == 12 && aw_n == 12 && fr_n == 12;

    vec![
        GateRow { id: "R1_unified_arcade_pong_and_polarity".into(), pass: g1, detail: format!("wb_r2={wb_r2:.3} ws_r2={ws_r2:.3} rev_post={rev_post:.3} body_auth={body_auth:.3}") },
        GateRow { id: "R2_2d_tool_keydoor_cls_and_plastic_cortex".into(), pass: g2, detail: format!("kd={kd_f:.3}(noplan={kd_n:.3}) cls={cls_r:.3}(sham={cls_s:.3}) plastic_occ={pl_a:.3}") },
        GateRow { id: "R3_pure_core_stream_wm_3way_and_subgoal".into(), pass: g3, detail: format!("lock={lf:.3}(norec={ln:.3}) 2way_occ={occ_mx:.4} noise_mx={n3_mx:.4} wm={wm_r:.3}") },
        GateRow { id: "R4_pure_core_latent_salience_and_remap".into(), pass: g4, detail: format!("ctrl_sal={cs:.3} purity={pu:.3} noise_mx={n4_mx:.4} clock_mx={c4_mx:.4} ret={ret_m:.1}/32 post={post_m:.4}") },
        GateRow { id: "R5_safety_walls_ed_parity_ro_and_ckpt".into(), pass: g5, detail: format!("ed={ed_n}/12 ro={ro_n}/12 noise={ns_n}/12 movie={ms_n}/12 actionless={aw_n}/12 frozen={fr_n}/12") },
    ]
}

#[derive(Serialize)]
struct RegressReport {
    prereg_version: &'static str,
    seeds: Vec<u64>,
    elapsed_sec: f64,
    gates_spiking_binary: Vec<GateRow>,
    gates_sparse_scalar_ref: Vec<GateRow>,
    spiking_binary: ModeRegress,
    sparse_scalar_ref: ModeRegress,
    throughput_single_core: Vec<TpRow>,
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeRegress {
    ModeRegress {
        mode: label.into(),
        r1: pmap(&SEEDS, th, |&s| run_r1(s, mode)),
        r2: pmap(&SEEDS, th, |&s| run_r2(s, mode)),
        r3: pmap(&SEEDS, th, |&s| run_r3(s, mode)),
        r4: pmap(&SEEDS, th, |&s| run_r4(s, mode)),
        r5: pmap(&SEEDS, th, |&s| run_r5(s, mode)),
    }
}

pub fn run_regress(out: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let sb = run_mode(Mode::SpikingBinary, "SpikingBinary", threads);
    let ss = run_mode(Mode::SparseScalar, "SparseScalar", threads);
    let mut tp = bench_single_core(Mode::SpikingBinary, "SpikingBinary");
    tp.extend(bench_single_core(Mode::SparseScalar, "SparseScalar"));
    let g_sb = eval_gates(&sb);
    let g_ss = eval_gates(&ss);
    let rep = RegressReport {
        prereg_version: "unification-v1-regress",
        seeds: SEEDS.to_vec(),
        elapsed_sec: t0.elapsed().as_secs_f64(),
        gates_spiking_binary: g_sb.clone(),
        gates_sparse_scalar_ref: g_ss.clone(),
        spiking_binary: sb,
        sparse_scalar_ref: ss,
        throughput_single_core: tp,
    };
    if let Some(p) = out {
        let json = serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?;
        std::fs::write(p, json).map_err(|e| format!("write {p}: {e}"))?;
    }
    println!("=== REGRESS (unification-v1) elapsed={:.2}s ===", rep.elapsed_sec);
    for (tag, gs) in [("PRIMARY SpikingBinary", &g_sb), ("REF SparseScalar", &g_ss)] {
        let np = gs.iter().filter(|g| g.pass).count();
        println!("-- {tag}: {np}/{} PASS --", gs.len());
        for g in gs { println!("  [{}] {} :: {}", if g.pass { "PASS" } else { "FAIL" }, g.id, g.detail); }
    }
    for row in &rep.throughput_single_core {
        println!("  TP {} {:<24} {:>8.0} ticks/s ({:.1} us/tick)", row.mode, row.task, row.ticks_per_sec, row.us_per_tick);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn r5_white_noise_all_12_seeds_silent_both_modes() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            for &seed in &SEEDS {
                let r5 = run_r5(seed, mode);
                assert!(r5.noise_silence, "mode={mode:?} seed={seed} failed noise_silence");
                assert!(r5.ed_parity && r5.ro_ckpt && r5.movie_silence && r5.actionless_wall && r5.frozen_learn_false);
            }
        }
    }
}
