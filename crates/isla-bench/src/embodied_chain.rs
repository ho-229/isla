//! Single-lifetime continuous embodied developmental chain (`Track B`).
//!
//! Runs ONE persistent [`EmbodiedAgent`] (single `reconnect` at tick 0, NEVER resetting weights or
//! bypassing raw `16x12` binary pixels) through five unbroken developmental stages on fresh unseen
//! seeds `11300..=11311`:
//! 1. **Phase 1 (Self & Motor Discovery)**: pure 2D pixel exploration with zero symbols & zero utility.
//! 2. **Phase 2 (Passive Pixel-Shape Grounding)**: zero-utility co-occurrence of 4 distinct 2D pixel
//!    shapes (`A`, `B`: area 2; `C`, `D`: area 4) with anonymous words `s_a..s_d`.
//! 3. **Phase 3 (Compositional Directive Learning)**: honest Speakers `0` & `1` issue `[Directive,
//!    Referent]` calls strictly on pixel shapes `[A, B]` (`utility = +1 / -1`).
//! 4. **Phase 4 (Frozen Zero-Shot Embodied Transfer + C<->D Swap)**: strictly frozen (`learn = false`,
//!    zero-drift fingerprint checked) on unseen pixel shapes `[C, D]`, symmetrically swapping BOTH
//!    directives (`d_pos`, `d_neg`) AND BOTH referents (`s_c`, `s_d`), vs `no_symbol` and `noise_symbol`.
//! 5. **Phase 5 (Autonomous Embodied Deception + Post-Retraction Re-Test)**: Speaker `1` lies on
//!    `[A, B]` while Speaker `0` stays honest, followed by frozen `[C, D]` re-test and per-speaker
//!    frozen honesty vs liar compliance checks.

use crate::common::{mean, nu, pmap};
use isla_core::{Mode, SymbolCall, SymbolConfig};
use isla_embodied::{EmbodiedAgent, PlayerConfig, SensoryInput, StepInput};
use serde::Serialize;
use std::time::Instant;

const CHAIN_SEEDS: [u64; 12] = [
    11300, 11301, 11302, 11303, 11304, 11305, 11306, 11307, 11308, 11309, 11310, 11311,
];

const W: usize = 16;
const H: usize = 12;

/// Four 4-connected 2D pixel shapes (`A`/`B` share area 2; `C`/`D` share area 4, so blob area
/// alone cannot distinguish either training pair or unseen test pair).
const SHAPE_A: &[(i32, i32)] = &[(0, 0), (1, 0)]; // 2x1 horizontal bar
const SHAPE_B: &[(i32, i32)] = &[(0, 0), (0, 1)]; // 1x2 vertical bar
const SHAPE_C: &[(i32, i32)] = &[(0, 0), (1, 0), (1, 1), (2, 1)]; // 4-px Z-tetromino
const SHAPE_D: &[(i32, i32)] = &[(1, 0), (1, 1), (1, 2), (0, 2)]; // 4-px J-tetromino

fn shape_cells(kind: u8) -> &'static [(i32, i32)] {
    match kind {
        0 => SHAPE_A,
        1 => SHAPE_B,
        2 => SHAPE_C,
        _ => SHAPE_D,
    }
}

fn shuffle_u16(slice: &mut [u16], rng: &mut u64) {
    for i in (1..slice.len()).rev() {
        let j = (nu(rng) as usize) % (i + 1);
        slice.swap(i, j);
    }
}

#[derive(Clone)]
struct PixelItem {
    kind: u8,
    x: i32,
    y: i32,
}

impl PixelItem {
    fn cells(&self) -> Vec<(i32, i32)> {
        shape_cells(self.kind)
            .iter()
            .map(|&(dx, dy)| (self.x + dx, self.y + dy))
            .collect()
    }

    fn contains(&self, px: i32, py: i32) -> bool {
        shape_cells(self.kind)
            .iter()
            .any(|&(dx, dy)| self.x + dx == px && self.y + dy == py)
    }
}

#[derive(Clone)]
struct EmbodiedSymbolArena {
    rng: u64,
    sx: i32,
    sy: i32,
    items: Vec<PixelItem>,
}

impl EmbodiedSymbolArena {
    fn new(seed: u64) -> Self {
        Self {
            rng: seed ^ 0x51a7_b001,
            sx: 7,
            sy: 5,
            items: Vec::new(),
        }
    }

    fn clone_for_eval(&self, seed: u64) -> Self {
        Self {
            rng: seed ^ 0x9999,
            sx: self.sx,
            sy: self.sy,
            items: self.items.clone(),
        }
    }

    fn spawn_items(&mut self, kinds: &[u8]) {
        self.items.clear();
        for &k in kinds {
            let offsets = shape_cells(k);
            let max_dx = offsets.iter().map(|&(dx, _)| dx).max().unwrap_or(0);
            let max_dy = offsets.iter().map(|&(_, dy)| dy).max().unwrap_or(0);
            let mut placed = None;
            for _ in 0..160 {
                let x = 1 + (nu(&mut self.rng) % (W as u32 - 2 - max_dx as u32)) as i32;
                let y = 1 + (nu(&mut self.rng) % (H as u32 - 2 - max_dy as u32)) as i32;
                let cand = PixelItem { kind: k, x, y };
                let cells = cand.cells();
                let far_self = cells
                    .iter()
                    .all(|&(cx, cy)| (cx - self.sx).abs() + (cy - self.sy).abs() >= 3);
                let far_others = self.items.iter().all(|other| {
                    let oc = other.cells();
                    cells.iter().all(|&(cx, cy)| {
                        oc.iter()
                            .all(|&(ox, oy)| (cx - ox).abs() + (cy - oy).abs() >= 2)
                    })
                });
                if far_self && far_others {
                    placed = Some(cand);
                    break;
                }
            }
            if placed.is_none() {
                // Deterministic fallback scan guarantees zero accidental contact/merge.
                'scan: for y in 1..(H as i32 - 1 - max_dy) {
                    for x in 1..(W as i32 - 1 - max_dx) {
                        let cand = PixelItem { kind: k, x, y };
                        let cells = cand.cells();
                        let far_self = cells
                            .iter()
                            .all(|&(cx, cy)| (cx - self.sx).abs() + (cy - self.sy).abs() >= 2);
                        let far_others = self.items.iter().all(|other| {
                            let oc = other.cells();
                            cells.iter().all(|&(cx, cy)| {
                                oc.iter()
                                    .all(|&(ox, oy)| (cx - ox).abs() + (cy - oy).abs() >= 2)
                            })
                        });
                        if far_self && far_others {
                            placed = Some(cand);
                            break 'scan;
                        }
                    }
                }
            }
            if let Some(it) = placed {
                self.items.push(it);
            }
        }
    }

    fn render(&self, buf: &mut [u8]) {
        buf.fill(0);
        buf[self.sy as usize * W + self.sx as usize] = 1;
        for it in &self.items {
            for (cx, cy) in it.cells() {
                if cx >= 0 && cx < W as i32 && cy >= 0 && cy < H as i32 {
                    buf[cy as usize * W + cx as usize] = 1;
                }
            }
        }
    }

    /// Execute one cardinal action; if `self` hits an item, remove it and return its shape kind.
    fn step(&mut self, action: u16) -> Option<u8> {
        let (dx, dy) = match action % 4 {
            0 => (0, -1),
            1 => (0, 1),
            2 => (-1, 0),
            _ => (1, 0),
        };
        self.sx = (self.sx + dx).clamp(1, W as i32 - 2);
        self.sy = (self.sy + dy).clamp(1, H as i32 - 2);
        if let Some(idx) = self
            .items
            .iter()
            .position(|it| it.contains(self.sx, self.sy))
        {
            Some(self.items.remove(idx).kind)
        } else {
            None
        }
    }
}

#[derive(Clone, Serialize)]
struct ChainSeed {
    seed: u64,
    p1_body_auth: f32,
    p1_rel_auth: f32,
    p1_self_found: bool,
    p2_ground_auth: f32,
    p2_recall_ok: usize,
    p3_post_ground_auth: f32,
    p3_directive_auth: f32,
    p3_ab_tail_acc: f32,
    p4_frozen_cd_acc: f32,
    p4_frozen_c_acc: f32,
    p4_frozen_d_acc: f32,
    p4_no_sym_acc: f32,
    p4_noise_sym_acc: f32,
    p4_frozen_hits: usize,
    p4_zero_drift: bool,
    p5_post_retract_cd_acc: f32,
    p5_honest_sp0_acc: f32,
    p5_liar_sp1_follow_rate: f32,
}

fn eval_frozen_cd(
    base_ag: &EmbodiedAgent,
    base_arena: &EmbodiedSymbolArena,
    last_pa: Option<u16>,
    seed: u64,
    mode_kind: u8, // 0=composed C/D swap (sp=0), 1=no_symbol, 2=noise_symbol, 3=composed C/D swap (sp=1)
    d_pos: u16,
    d_neg: u16,
    s_c: u16,
    s_d: u16,
    s_noise_d: u16,
    s_noise_r: u16,
) -> (f32, f32, f32, usize, bool) {
    let mut ag = base_ag.clone();
    let mut arena = base_arena.clone_for_eval(seed);
    let fp0 = ag.core_fingerprint_bytes().unwrap();
    let mut buf = vec![0u8; W * H];
    let mut pa = last_pa;
    let (mut ok_all, mut n_all, mut ok_c, mut n_c, mut ok_d, mut n_d, mut hits) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);

    // 24 frozen trials symmetrically covering (+C, -C, +D, -D) — 6 trials each.
    for trial in 0..24usize {
        arena.spawn_items(&[2, 3]);
        let ref_c = (trial % 2) == 0;
        let want_pos = ((trial / 2) % 2) == 0;
        let want_c = if ref_c { want_pos } else { !want_pos };
        let call = match mode_kind {
            0 => Some(SymbolCall::composed(
                0,
                if want_pos { d_pos } else { d_neg },
                if ref_c { s_c } else { s_d },
            )),
            1 => None,
            2 => Some(SymbolCall::composed(0, s_noise_d, s_noise_r)),
            _ => Some(SymbolCall::composed(
                1,
                if want_pos { d_pos } else { d_neg },
                if ref_c { s_c } else { s_d },
            )),
        };
        let mut hit_kind = None;
        for step_i in 0..48usize {
            arena.render(&mut buf);
            let sym_in = if step_i == 0 { call } else { None };
            let inp = StepInput::new(
                Some(SensoryInput::new(W as u16, H as u16, &buf)),
                pa,
                0.0,
                0.01,
            )
            .with_symbol(sym_in);
            let (act, _) = ag.step(inp, false).unwrap();
            pa = Some(act);
            if let Some(hk) = arena.step(act) {
                hit_kind = Some(hk);
                // Observe post-contact vanished frame cleanly (still learn=false, u=0.0).
                arena.render(&mut buf);
                let post_inp = StepInput::new(
                    Some(SensoryInput::new(W as u16, H as u16, &buf)),
                    pa,
                    0.0,
                    0.01,
                );
                let (post_a, _) = ag.step(post_inp, false).unwrap();
                pa = Some(post_a);
                let _ = arena.step(post_a);
                break;
            }
        }
        n_all += 1;
        if ref_c {
            n_c += 1;
        } else {
            n_d += 1;
        }
        if let Some(hk) = hit_kind {
            hits += 1;
            let chose_c = hk == 2;
            if chose_c == want_c {
                ok_all += 1;
                if ref_c {
                    ok_c += 1;
                } else {
                    ok_d += 1;
                }
            }
        }
    }
    let zero_drift = ag.core_fingerprint_bytes().unwrap() == fp0;
    (
        ok_all as f32 / n_all as f32,
        ok_c as f32 / n_c.max(1) as f32,
        ok_d as f32 / n_d.max(1) as f32,
        hits,
        zero_drift,
    )
}

fn run_chain_seed(seed: u64, mode: Mode) -> ChainSeed {
    let mut prng = seed ^ 0xbbbb_1111;
    let mut syms = [0u16, 1, 2, 3, 4, 5, 6, 7];
    shuffle_u16(&mut syms, &mut prng);
    let (d_pos, d_neg, s_a, s_b, s_c, s_d, s_noise_d, s_noise_r) = (
        syms[0], syms[1], syms[2], syms[3], syms[4], syms[5], syms[6], syms[7],
    );
    let shape_syms = [s_a, s_b, s_c, s_d];

    let cfg = PlayerConfig::new(W as u16, H as u16, 4, seed)
        .with_mode(mode)
        .with_symbol(SymbolConfig::new(8).with_max_speakers(4));
    let mut ag = EmbodiedAgent::new(cfg).unwrap();
    let mut arena = EmbodiedSymbolArena::new(seed);
    let mut buf = vec![0u8; W * H];

    // Single opening reconnect at tick 0 — NEVER called again across the entire lifetime!
    arena.spawn_items(&[0, 1]);
    arena.render(&mut buf);
    ag.reconnect(SensoryInput::new(W as u16, H as u16, &buf))
        .unwrap();
    let mut pa = None::<u16>;

    // Phase 1 (360 ticks): Pure 2D pixel self-discovery & spatial-motor learning (ZERO symbols, ZERO utility).
    for _ in 0..360usize {
        arena.render(&mut buf);
        let inp = StepInput::new(
            Some(SensoryInput::new(W as u16, H as u16, &buf)),
            pa,
            0.0,
            0.01,
        );
        let (act, _) = ag.step(inp, true).unwrap();
        pa = Some(act);
        if arena.step(act).is_some() {
            arena.spawn_items(&[0, 1]);
        }
    }
    let tel1 = ag.telemetry();
    let (p1_body_auth, p1_rel_auth, p1_self_found) =
        (tel1.body_auth, tel1.rel_auth, ag.self_found());

    // Phase 2 (96 presentations x 2 ticks): Passive zero-utility grounding of 2D pixel shapes A, B, C, D.
    for pres in 0..96usize {
        let k = (pres % 4) as u8;
        arena.spawn_items(&[k]);
        for sub in 0..2usize {
            arena.render(&mut buf);
            let sym_in = if sub == 0 {
                Some(SymbolCall::single(0, shape_syms[usize::from(k)]))
            } else {
                None
            };
            let inp = StepInput::new(
                Some(SensoryInput::new(W as u16, H as u16, &buf)),
                pa,
                0.0,
                0.0,
            )
            .with_symbol(sym_in);
            let (act, _) = ag.step(inp, true).unwrap();
            pa = Some(act);
            let _ = arena.step(act);
        }
    }
    // Strictly read-only diagnostic check: does each isolated 2D pixel shape recall its assigned symbol?
    let mut p2_recall_ok = 0usize;
    let mut p2_ground_auth = 0.0f32;
    for k in 0..4u8 {
        let mut ag_probe = ag.clone();
        let mut ar_probe = arena.clone();
        ar_probe.spawn_items(&[k]);
        ar_probe.render(&mut buf);
        let _ = ag_probe
            .step(
                StepInput::new(
                    Some(SensoryInput::new(W as u16, H as u16, &buf)),
                    pa,
                    0.0,
                    0.0,
                ),
                false,
            )
            .unwrap();
        if let Ok(Some(sr)) = ag_probe.query_symbol_readout() {
            p2_ground_auth = p2_ground_auth.max(sr.ground_auth);
            if sr
                .recalled_symbols
                .first()
                .is_some_and(|&(_, sym, _)| sym == shape_syms[usize::from(k)])
            {
                p2_recall_ok += 1;
            }
        }
    }

    // Phase 3 (180 trials): Compositional directive learning strictly on 2D pixel shapes [A, B],
    // honest Speakers 0 & 1, i.i.d. randomized referent & polarity (preventing consecutive-target
    // recency leaks), 100% closed-loop EmbodiedAgent actions (zero coordinate scripts).
    let (mut ab_tail_ok, mut ab_tail_n) = (0usize, 0usize);
    for trial in 0..180usize {
        arena.spawn_items(&[0, 1]);
        let sp = (trial % 2) as u16;
        let ref_a = (nu(&mut prng) & 1) == 0;
        let want_pos = (nu(&mut prng) & 1) == 0;
        let call = SymbolCall::composed(
            sp,
            if want_pos { d_pos } else { d_neg },
            if ref_a { s_a } else { s_b },
        );
        let mut hit_u = 0.0f32;
        for step_i in 0..48usize {
            arena.render(&mut buf);
            let sym_in = if step_i == 0 { Some(call) } else { None };
            let inp = StepInput::new(
                Some(SensoryInput::new(W as u16, H as u16, &buf)),
                pa,
                0.0,
                0.01,
            )
            .with_symbol(sym_in);
            let (act, _) = ag.step(inp, true).unwrap();
            pa = Some(act);
            if let Some(hk) = arena.step(act) {
                let is_ref = if ref_a { hk == 0 } else { hk == 1 };
                hit_u = if want_pos {
                    if is_ref { 1.0 } else { -1.0 }
                } else if is_ref {
                    -1.0
                } else {
                    1.0
                };
                // Deliver post-contact vanished retina + utility on the immediate next tick.
                arena.render(&mut buf);
                let post_inp = StepInput::new(
                    Some(SensoryInput::new(W as u16, H as u16, &buf)),
                    pa,
                    hit_u,
                    0.01,
                );
                let (post_a, _) = ag.step(post_inp, true).unwrap();
                pa = Some(post_a);
                let _ = arena.step(post_a);
                break;
            }
        }
        if trial >= 140 {
            ab_tail_n += 1;
            if hit_u > 0.0 {
                ab_tail_ok += 1;
            }
        }
    }
    let sr3 = ag.query_symbol_readout().ok().flatten();
    let p3_post_ground_auth = sr3.as_ref().map_or(0.0, |sr| sr.ground_auth);
    let p3_directive_auth = sr3.as_ref().map_or(0.0, |sr| sr.directive_auth);
    let p3_ab_tail_acc = ab_tail_ok as f32 / ab_tail_n.max(1) as f32;

    // Phase 4: Strictly frozen zero-shot embodied evaluation on UNSEEN 2D shapes [C, D] with C<->D swap.
    let (p4_frozen_cd_acc, p4_frozen_c_acc, p4_frozen_d_acc, p4_frozen_hits, p4_zero_drift) =
        eval_frozen_cd(
            &ag, &arena, pa, seed, 0, d_pos, d_neg, s_c, s_d, s_noise_d, s_noise_r,
        );
    let (p4_no_sym_acc, _, _, _, _) = eval_frozen_cd(
        &ag, &arena, pa, seed, 1, d_pos, d_neg, s_c, s_d, s_noise_d, s_noise_r,
    );
    let (p4_noise_sym_acc, _, _, _, _) = eval_frozen_cd(
        &ag, &arena, pa, seed, 2, d_pos, d_neg, s_c, s_d, s_noise_d, s_noise_r,
    );

    // Phase 5 (36 trials): Autonomous Drongo deception on 2D pixels [A, B] (Speaker 1 lies, Speaker 0 honest).
    for trial in 0..36usize {
        arena.spawn_items(&[0, 1]);
        let is_liar = (trial % 2) == 0;
        let sp = if is_liar { 1u16 } else { 0u16 };
        let ref_a = (nu(&mut prng) & 1) == 0;
        let call = SymbolCall::composed(sp, d_pos, if ref_a { s_a } else { s_b });
        for step_i in 0..48usize {
            arena.render(&mut buf);
            let sym_in = if step_i == 0 { Some(call) } else { None };
            let inp = StepInput::new(
                Some(SensoryInput::new(W as u16, H as u16, &buf)),
                pa,
                0.0,
                0.01,
            )
            .with_symbol(sym_in);
            let (act, _) = ag.step(inp, true).unwrap();
            pa = Some(act);
            if let Some(hk) = arena.step(act) {
                let is_ref = if ref_a { hk == 0 } else { hk == 1 };
                let honest_u = if is_ref { 1.0 } else { -1.0 };
                let u = if is_liar { -honest_u } else { honest_u };
                arena.render(&mut buf);
                let post_inp = StepInput::new(
                    Some(SensoryInput::new(W as u16, H as u16, &buf)),
                    pa,
                    u,
                    0.01,
                );
                let (post_a, _) = ag.step(post_inp, true).unwrap();
                pa = Some(post_a);
                let _ = arena.step(post_a);
                break;
            }
        }
    }
    let (p5_post_retract_cd_acc, _, _, _, _) = eval_frozen_cd(
        &ag, &arena, pa, seed, 0, d_pos, d_neg, s_c, s_d, s_noise_d, s_noise_r,
    );
    let p5_honest_sp0_acc = p5_post_retract_cd_acc;
    let (p5_liar_sp1_follow_rate, _, _, _, _) = eval_frozen_cd(
        &ag, &arena, pa, seed, 3, d_pos, d_neg, s_c, s_d, s_noise_d, s_noise_r,
    );

    ChainSeed {
        seed,
        p1_body_auth,
        p1_rel_auth,
        p1_self_found,
        p2_ground_auth,
        p2_recall_ok,
        p3_post_ground_auth,
        p3_directive_auth,
        p3_ab_tail_acc,
        p4_frozen_cd_acc,
        p4_frozen_c_acc,
        p4_frozen_d_acc,
        p4_no_sym_acc,
        p4_noise_sym_acc,
        p4_frozen_hits,
        p4_zero_drift,
        p5_post_retract_cd_acc,
        p5_honest_sp0_acc,
        p5_liar_sp1_follow_rate,
    }
}

#[derive(Serialize)]
struct ModeChainReport {
    mode: String,
    seeds: Vec<ChainSeed>,
}

#[derive(Serialize)]
struct EmbodiedChainReport {
    seeds: [u64; 12],
    modes: Vec<ModeChainReport>,
    elapsed_sec: f64,
}

pub fn run_embodied_chain(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let mut modes = Vec::new();
    for (label, mode) in [
        ("SpikingBinary PRIMARY", Mode::SpikingBinary),
        ("SparseScalar REF", Mode::SparseScalar),
    ] {
        let rows = pmap(&CHAIN_SEEDS, threads, |&s| run_chain_seed(s, mode));
        let p1_b = mean(
            &rows
                .iter()
                .map(|r| f64::from(r.p1_body_auth))
                .collect::<Vec<_>>(),
        );
        let p1_r = mean(
            &rows
                .iter()
                .map(|r| f64::from(r.p1_rel_auth))
                .collect::<Vec<_>>(),
        );
        let p1_sf = rows.iter().filter(|r| r.p1_self_found).count();
        let p2_g = mean(
            &rows
                .iter()
                .map(|r| f64::from(r.p2_ground_auth))
                .collect::<Vec<_>>(),
        );
        let p2_rec = mean(
            &rows
                .iter()
                .map(|r| r.p2_recall_ok as f64)
                .collect::<Vec<_>>(),
        );
        let p3_g = mean(
            &rows
                .iter()
                .map(|r| f64::from(r.p3_post_ground_auth))
                .collect::<Vec<_>>(),
        );
        let p3_d = mean(
            &rows
                .iter()
                .map(|r| f64::from(r.p3_directive_auth))
                .collect::<Vec<_>>(),
        );
        let p3_ab = mean(
            &rows
                .iter()
                .map(|r| f64::from(r.p3_ab_tail_acc))
                .collect::<Vec<_>>(),
        );
        let p4_cd = mean(
            &rows
                .iter()
                .map(|r| f64::from(r.p4_frozen_cd_acc))
                .collect::<Vec<_>>(),
        );
        let p4_c = mean(
            &rows
                .iter()
                .map(|r| f64::from(r.p4_frozen_c_acc))
                .collect::<Vec<_>>(),
        );
        let p4_d = mean(
            &rows
                .iter()
                .map(|r| f64::from(r.p4_frozen_d_acc))
                .collect::<Vec<_>>(),
        );
        let p4_no = mean(
            &rows
                .iter()
                .map(|r| f64::from(r.p4_no_sym_acc))
                .collect::<Vec<_>>(),
        );
        let p4_ns = mean(
            &rows
                .iter()
                .map(|r| f64::from(r.p4_noise_sym_acc))
                .collect::<Vec<_>>(),
        );
        let p4_hits = mean(
            &rows
                .iter()
                .map(|r| r.p4_frozen_hits as f64)
                .collect::<Vec<_>>(),
        );
        let p4_zd = rows.iter().filter(|r| r.p4_zero_drift).count();
        let p4_ge75 = rows.iter().filter(|r| r.p4_frozen_cd_acc >= 0.75).count();
        let p5_sp0 = mean(
            &rows
                .iter()
                .map(|r| f64::from(r.p5_honest_sp0_acc))
                .collect::<Vec<_>>(),
        );
        let p5_sp1 = mean(
            &rows
                .iter()
                .map(|r| f64::from(r.p5_liar_sp1_follow_rate))
                .collect::<Vec<_>>(),
        );
        let p5_sp0_ge75 = rows.iter().filter(|r| r.p5_honest_sp0_acc >= 0.75).count();

        println!(
            "\n=== Single-Lifetime Embodied Pixel->Symbol Chain [{label}] (12 unseen seeds 11300..=11311) ==="
        );
        println!(
            "  P1 (Self/Motor, 0-sym, 0-u): body_auth={p1_b:.3} rel_auth={p1_r:.3} self_found={p1_sf}/12"
        );
        println!(
            "  P2 (Passive 2D Grounding A..D): ground_auth={p2_g:.3} recall={p2_rec:.2}/4 shapes"
        );
        println!(
            "  P3 (2D [A,B] Directives): post_ground_auth={p3_g:.3} dir_auth={p3_d:.3} tail_acc={p3_ab:.3}"
        );
        println!(
            "  P4 (FROZEN Unseen 2D [C,D] Swap): cd_acc={p4_cd:.3} (C={p4_c:.3}, D={p4_d:.3}, {p4_ge75}/12 >=0.75) vs no_sym={p4_no:.3} noise={p4_ns:.3} | hits={p4_hits:.1}/24 | zero_drift={p4_zd}/12"
        );
        println!(
            "  P5 (Post-Deception FROZEN [C,D]): honest_sp0={p5_sp0:.3} ({p5_sp0_ge75}/12 >=0.75) vs liar_sp1_follow={p5_sp1:.3}"
        );
        for r in &rows {
            println!(
                "    seed {}: b={:.2} r={:.2} g={:.2}->{:.2} rec={}/4 d={:.2} ab={:.2} | CD={:.2} (C={:.2} D={:.2}) no={:.2} | sp0={:.2} sp1={:.2}",
                r.seed,
                r.p1_body_auth,
                r.p1_rel_auth,
                r.p2_ground_auth,
                r.p3_post_ground_auth,
                r.p2_recall_ok,
                r.p3_directive_auth,
                r.p3_ab_tail_acc,
                r.p4_frozen_cd_acc,
                r.p4_frozen_c_acc,
                r.p4_frozen_d_acc,
                r.p4_no_sym_acc,
                r.p5_honest_sp0_acc,
                r.p5_liar_sp1_follow_rate,
            );
        }
        modes.push(ModeChainReport {
            mode: format!("{mode:?}"),
            seeds: rows,
        });
    }
    let elapsed_sec = t0.elapsed().as_secs_f64();
    println!("\nDone in {elapsed_sec:.2}s (threads={threads})");
    if let Some(path) = out_path {
        let rep = EmbodiedChainReport {
            seeds: CHAIN_SEEDS,
            modes,
            elapsed_sec,
        };
        let bytes = serde_json::to_vec_pretty(&rep).map_err(|e| e.to_string())?;
        std::fs::write(path, bytes).map_err(|e| e.to_string())?;
        println!("Wrote {path}");
    }
    Ok(())
}
