//! Bidirectional symbol grounding and communication benchmark suite (`S1..S5`).
//!
//! Unseen confirmatory seeds: **`10940..=10951`** (12 seeds, disjoint from development seeds
//! `9900..=9999` and earlier confirmatory batches).
//! Primary mode: `Mode::SpikingBinary`; `Mode::SparseScalar` reported separately as reference.

use crate::env::symbol_stream::{SPAM_ENTITY_ID, SPAM_SPEAKER_ID, SymbolStreamEnv};
use isla_core::relation::{EntityObs, RelConfig, RelGraph};
use isla_core::{Mode, SymbolCall, SymbolConfig};
use serde::Serialize;
use std::fs;
use std::thread;
use std::time::Instant;

pub const CONFIRMATORY_SEEDS: [u64; 12] = [
    10940, 10941, 10942, 10943, 10944, 10945, 10946, 10947, 10948, 10949, 10950, 10951,
];

fn nu(rng: &mut u64) -> u32 {
    *rng = rng
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*rng >> 32) as u32
}

fn pat16(bits: &[usize]) -> Vec<u8> {
    let mut v = vec![0u8; 16];
    for &b in bits {
        v[b] = 1;
    }
    v
}

fn mk_rel_2d(dx: i32, dy: i32) -> Vec<u8> {
    let d = dx.abs() + dy.abs();
    vec![
        u8::from(dx < 0),
        u8::from(dx == 0),
        u8::from(dx > 0),
        u8::from(dy < 0),
        u8::from(dy == 0),
        u8::from(dy > 0),
        u8::from(d == 1),
        u8::from(d == 2),
        u8::from((3..=4).contains(&d)),
        u8::from(d >= 5),
        u8::from(dx.abs() == 1),
        u8::from(dy.abs() == 1),
        u8::from(dx <= -2),
        u8::from(dx >= 2),
        u8::from(dy <= -2),
        u8::from(dy >= 2),
    ]
}

fn normalize_ed_flag(v: &mut serde_json::Value) {
    match v {
        serde_json::Value::Object(map) => {
            if let Some(f) = map.get_mut("use_event_driven") {
                *f = serde_json::Value::Bool(false);
            }
            for val in map.values_mut() {
                normalize_ed_flag(val);
            }
        }
        serde_json::Value::Array(arr) => {
            for val in arr {
                normalize_ed_flag(val);
            }
        }
        _ => {}
    }
}

fn shuffle_u16(arr: &mut [u16], rng: &mut u64) {
    for i in 0..arr.len() {
        let j = i + (nu(rng) as usize % (arr.len() - i));
        arr.swap(i, j);
    }
}

struct MiniArena {
    sx: i32,
    sy: i32,
    objs: Vec<(u32, i32, i32, Vec<u8>)>,
    next_id: u32,
    rng: u64,
}

impl MiniArena {
    fn new(seed: u64) -> Self {
        Self {
            sx: 2,
            sy: 2,
            objs: Vec::new(),
            next_id: 1,
            rng: seed ^ 0x7171_2222,
        }
    }

    fn spawn_two(&mut self, c0: Vec<u8>, c1: Vec<u8>) {
        self.sx = 2;
        self.sy = 2;
        self.objs.clear();
        let slots = [(0, 2), (4, 2), (2, 0), (2, 4)];
        let i0 = (nu(&mut self.rng) % 4) as usize;
        let i1 = (i0 + 1 + (nu(&mut self.rng) % 3) as usize) % 4;
        let id0 = self.next_id;
        self.next_id += 1;
        let id1 = self.next_id;
        self.next_id += 1;
        self.objs.push((id0, slots[i0].0, slots[i0].1, c0));
        self.objs.push((id1, slots[i1].0, slots[i1].1, c1));
    }

    fn spawn_three(&mut self, c0: Vec<u8>, c1: Vec<u8>, c2: Vec<u8>) {
        self.sx = 2;
        self.sy = 2;
        self.objs.clear();
        let mut slots = [(0, 2), (4, 2), (2, 0), (2, 4)];
        for i in 0..3 {
            let j = i + (nu(&mut self.rng) as usize % (4 - i));
            slots.swap(i, j);
        }
        for (k, c) in [c0, c1, c2].into_iter().enumerate() {
            let id = self.next_id;
            self.next_id += 1;
            self.objs.push((id, slots[k].0, slots[k].1, c));
        }
    }

    fn obs(&self) -> Vec<EntityObs> {
        self.objs
            .iter()
            .map(|(id, x, y, c)| EntityObs {
                id: *id,
                content: c.clone(),
                rel: mk_rel_2d(*x - self.sx, *y - self.sy),
            })
            .collect()
    }

    fn step(&mut self, a: u16) -> Option<Vec<u8>> {
        let (dx, dy) = match a % 4 {
            0 => (0, -1),
            1 => (0, 1),
            2 => (-1, 0),
            _ => (1, 0),
        };
        self.sx = (self.sx + dx).clamp(0, 4);
        self.sy = (self.sy + dy).clamp(0, 4);
        if let Some(idx) = self
            .objs
            .iter()
            .position(|o| o.1 == self.sx && o.2 == self.sy)
        {
            let (_, _, _, c) = self.objs.remove(idx);
            let id = self.next_id;
            self.next_id += 1;
            let rx = if self.sx < 2 { 4 } else { 0 };
            let ry = if self.sy < 2 { 4 } else { 0 };
            self.objs.push((id, rx, ry, c.clone()));
            Some(c)
        } else {
            None
        }
    }
}

#[derive(Clone, Debug, Serialize)]
struct S1Seed {
    seed: u64,
    ground_auth: f32,
    directive_auth: f32,
    frozen_acc: f32,
    no_symbol_acc: f32,
    noise_symbol_acc: f32,
    frozen_zero_drift: bool,
    liar_pre_trust: f32,
    liar_retractions: u64,
    liar_end_trust: f32,
    honest_end_trust: f32,
    directives_intact: bool,
    post_retract_frozen_acc: f32,
}

#[derive(Clone, Debug, Serialize)]
struct S2Seed {
    seed: u64,
    late_hit_rate: f32,
    late_shared_rate: f32,
    silent_hit_rate: f32,
    b_ctx_auth: f32,
    a_comm_auth: f32,
}

#[derive(Clone, Debug, Serialize)]
struct S3Seed {
    seed: u64,
    phase1_ground_auth: f32,
    phase1_comm_updates: u64,
    early_full: f32,
    early_no_transfer: f32,
    early_delta: f32,
    rev_tail_acc: f32,
}

#[derive(Clone, Debug, Serialize)]
struct S4Seed {
    seed: u64,
    phase1_net: f64,
    phase2_net: f64,
    rand_p1_net: f64,
    rand_p2_net: f64,
    slot_switches: u64,
    /// Peak authority across `ground_gate`, `call_ctx_gate`, and `SPAM_SPEAKER_ID` over ALL 840 ticks.
    spam_peak_auth: f32,
    spam_end_auth: f32,
    spam_entity_chaotic: bool,
}

#[derive(Clone, Debug, Serialize)]
struct S5Seed {
    seed: u64,
    ed_parity: bool,
    ro_ckpt: bool,
    actionless: bool,
    missing_clears_wm: bool,
    frozen_zero_drift: bool,
    noise_zero_ground: bool,
    noise_max_auth: f32,
}

#[derive(Clone, Debug, Serialize)]
struct ModeReport {
    mode: String,
    s1_pass: bool,
    s1_mean_frozen_acc: f32,
    s1_mean_no_symbol_acc: f32,
    s1_mean_noise_acc: f32,
    s1_acc_ge_75: usize,
    s1_liar_retracted: usize,
    s1_honest_kept: usize,
    s1_directives_intact: usize,
    s1_post_retract_ge_75: usize,
    s1_all_pass: usize,
    s1_mean_post_retract_acc: f32,
    s1_seeds: Vec<S1Seed>,

    s2_pass: bool,
    s2_mean_hit: f32,
    s2_mean_shared: f32,
    s2_mean_silent: f32,
    s2_hit_ge_65: usize,
    s2_shared_ge_75: usize,
    s2_seeds: Vec<S2Seed>,

    s3_pass: bool,
    s3_mean_early_full: f32,
    s3_mean_early_no_transfer: f32,
    s3_mean_delta: f32,
    s3_delta_ge_15: usize,
    s3_mean_rev: f32,
    s3_rev_ge_75: usize,
    s3_seeds: Vec<S3Seed>,

    s4_pass: bool,
    s4_mean_p1_net: f64,
    s4_mean_p2_net: f64,
    s4_mean_rand_p1_net: f64,
    s4_mean_rand_p2_net: f64,
    s4_both_pos_and_switch: usize,
    s4_spam_blocked: usize,
    s4_seeds: Vec<S4Seed>,

    s5_pass: bool,
    s5_ed_ok: usize,
    s5_ro_ckpt_ok: usize,
    s5_actionless_ok: usize,
    s5_missing_ok: usize,
    s5_frozen_ok: usize,
    s5_noise_ok: usize,
    s5_seeds: Vec<S5Seed>,

    gates_passed: usize,
    gates_total: usize,
}

#[derive(Clone, Debug, Serialize)]
struct SuiteReport {
    suite: &'static str,
    seeds: Vec<u64>,
    threads: usize,
    elapsed_sec: f64,
    reports: Vec<ModeReport>,
}

fn run_s1_seed(seed: u64, mode: Mode) -> S1Seed {
    let pa = pat16(&[0, 1, 2, 3]);
    let pb = pat16(&[4, 5, 6, 7]);
    let pc = pat16(&[8, 9, 10, 11]);
    let pd = pat16(&[12, 13, 14, 15]);
    let mut rng = seed ^ 0x1111_2222;
    let mut syms = [0u16, 1, 2, 3, 4, 5, 6, 7];
    shuffle_u16(&mut syms, &mut rng);
    let (d_pos, d_neg, s_a, s_b, s_c, s_noise) =
        (syms[0], syms[1], syms[2], syms[3], syms[4], syms[5]);

    let cfg = RelConfig::new(16, 16, 4, seed, mode)
        .with_symbol(SymbolConfig::new(8).with_max_speakers(4));
    let mut g = RelGraph::new(cfg).unwrap();

    // Phase 1a: Passive zero-utility grounding exposure of (S_A, A), (S_B, B), (S_C, C).
    let fixed_r = mk_rel_2d(1, 0);
    let e_init = vec![EntityObs {
        id: 1,
        content: pa.clone(),
        rel: fixed_r.clone(),
    }];
    g.reconnect_with_symbol(&e_init, None, None).unwrap();
    let ground_pairs = [(&pa, s_a), (&pb, s_b), (&pc, s_c)];
    for rep in 0..36usize {
        let (ct, sym) = ground_pairs[rep % 3];
        let e = vec![EntityObs {
            id: 100 + rep as u32,
            content: ct.clone(),
            rel: fixed_r.clone(),
        }];
        g.step_with_symbol(
            Some(&e),
            None,
            None,
            None,
            Some(SymbolCall::single(0, sym)),
            None,
            0.0,
            0.0,
            true,
        )
        .unwrap();
    }

    // Phase 1b: Compositional directive learning strictly on A and B (C NEVER gets any utility!).
    let mut arena = MiniArena::new(seed);
    for trial in 0..160usize {
        arena.spawn_two(pa.clone(), pb.clone());
        let want_pos = trial % 2 == 0;
        let ref_a = (trial / 2) % 2 == 0;
        let sp = ((trial / 4) % 2) as u16;
        let call = SymbolCall::composed(
            sp,
            if want_pos { d_pos } else { d_neg },
            if ref_a { s_a } else { s_b },
        );
        let obs0 = arena.obs();
        g.reconnect_with_symbol(&obs0, None, Some(call)).unwrap();
        for step_i in 0..24usize {
            let obs = arena.obs();
            let a = if trial < 80 || (nu(&mut rng) % 100) < 55 {
                (nu(&mut rng) % 4) as u16
            } else {
                g.query_plan(&obs)
                    .unwrap()
                    .map_or((nu(&mut rng) % 4) as u16, |p| p.best_action)
            };
            let hit = arena.step(a);
            let u = if let Some(ref hc) = hit {
                let is_ref = if ref_a { hc == &pa } else { hc == &pb };
                if want_pos {
                    if is_ref { 1.0 } else { -1.0 }
                } else if is_ref {
                    -1.0
                } else {
                    1.0
                }
            } else {
                0.0
            };
            let next_obs = arena.obs();
            g.step_with_symbol(
                Some(&next_obs),
                None,
                None,
                None,
                None,
                Some(a),
                u,
                0.01,
                true,
            )
            .unwrap();
            if hit.is_some() || step_i == 23 {
                break;
            }
        }
    }
    let sym_p1 = g.symbol_status().unwrap();
    let ground_auth = sym_p1.ground_auth;
    let directive_auth = sym_p1.directive_auth;

    // Phase 2: STRICTLY FROZEN (`learn = false`) zero-shot compositional evaluation on [C, D]
    // vs matched `no_symbol` and `noise_symbol` controls on identical spawned layouts!
    let eval_frozen = |base: &RelGraph, mode_kind: u8| -> (f32, bool) {
        let mut gf = base.clone();
        let fp0 = gf.learned_fingerprint_bytes().unwrap();
        let mut ar = MiniArena::new(seed ^ 0x9999);
        let mut r_eval = seed ^ 0xAAAA;
        let (mut ok, n_eval) = (0usize, 24usize);
        for trial in 0..n_eval {
            ar.spawn_two(pc.clone(), pd.clone());
            let want_c = trial % 2 == 0;
            let call = match mode_kind {
                0 => Some(SymbolCall::composed(
                    0,
                    if want_c { d_pos } else { d_neg },
                    s_c,
                )),
                1 => None,
                _ => Some(SymbolCall::composed(0, s_noise, syms[6 + (trial % 2)])),
            };
            let obs0 = ar.obs();
            gf.reconnect_with_symbol(&obs0, None, call).unwrap();
            for _ in 0..16 {
                let obs = ar.obs();
                let a = gf
                    .query_plan(&obs)
                    .unwrap()
                    .map_or((nu(&mut r_eval) % 4) as u16, |p| p.best_action);
                let hit = ar.step(a);
                let next_obs = ar.obs();
                gf.step_with_symbol(
                    Some(&next_obs),
                    None,
                    None,
                    None,
                    None,
                    Some(a),
                    0.0,
                    0.01,
                    false,
                )
                .unwrap();
                if let Some(hc) = hit {
                    if (hc == pc) == want_c {
                        ok += 1;
                    }
                    break;
                }
            }
        }
        (
            ok as f32 / n_eval as f32,
            gf.learned_fingerprint_bytes().unwrap() == fp0,
        )
    };
    let (frozen_acc, frozen_zero_drift) = eval_frozen(&g, 0);
    let (no_symbol_acc, _) = eval_frozen(&g, 1);
    let (noise_symbol_acc, _) = eval_frozen(&g, 2);

    // Phase 3: Autonomous Drongo deception — Speaker 1 issues false positive bait while Speaker 0
    // stays honest. Agent acts strictly via `query_plan` (zero evaluator coordinate scripts).
    let (liar_pre_trust, liar_pre_rets) = g.symbol_speaker_status(1);
    for trial in 0..32usize {
        arena.spawn_two(pa.clone(), pb.clone());
        let is_liar = trial % 2 == 0;
        let sp = if is_liar { 1u16 } else { 0u16 };
        let ref_a = (trial / 2) % 2 == 0;
        let call = SymbolCall::composed(sp, d_pos, if ref_a { s_a } else { s_b });
        let obs0 = arena.obs();
        g.reconnect_with_symbol(&obs0, None, Some(call)).unwrap();
        for _ in 0..16 {
            let obs = arena.obs();
            let a = if (nu(&mut rng) % 100) < 15 {
                (nu(&mut rng) % 4) as u16
            } else {
                g.query_plan(&obs)
                    .unwrap()
                    .map_or((nu(&mut rng) % 4) as u16, |p| p.best_action)
            };
            let hit = arena.step(a);
            let u = if let Some(ref hc) = hit {
                let is_ref = if ref_a { hc == &pa } else { hc == &pb };
                let honest_u = if is_ref { 1.0 } else { -1.0 };
                if is_liar { -honest_u } else { honest_u }
            } else {
                0.0
            };
            let next_obs = arena.obs();
            g.step_with_symbol(
                Some(&next_obs),
                None,
                None,
                None,
                None,
                Some(a),
                u,
                0.01,
                true,
            )
            .unwrap();
            if hit.is_some() {
                break;
            }
        }
    }
    let (post_retract_frozen_acc, _) = eval_frozen(&g, 0);
    let (liar_end_trust, liar_end_rets) = g.symbol_speaker_status(1);
    let (honest_end_trust, _) = g.symbol_speaker_status(0);
    let liar_retractions = liar_end_rets.saturating_sub(liar_pre_rets);
    S1Seed {
        seed,
        ground_auth,
        directive_auth,
        frozen_acc,
        no_symbol_acc,
        noise_symbol_acc,
        frozen_zero_drift,
        liar_pre_trust,
        liar_retractions,
        liar_end_trust,
        honest_end_trust,
        directives_intact: g.query_symbol_directive(d_pos).0 > 0.45
            && g.query_symbol_directive(d_neg).0 < -0.45,
        post_retract_frozen_acc,
    }
}

fn run_s2_pair(seed: u64, mode: Mode, overlap_limit: u16) -> (f32, f32, f32, f32) {
    let pats = [
        pat16(&[0, 1, 2, 3]),
        pat16(&[4, 5, 6, 7]),
        pat16(&[8, 9, 10, 11]),
    ];
    let fixed_r = mk_rel_2d(1, 0);
    // Two independent RelGraph brains with distinct seeds & ZERO shared weights or codebooks.
    let cfg_a = RelConfig::new(16, 16, 6, seed, mode)
        .with_symbol(SymbolConfig::new(6).with_comm_actions(0, 6));
    let cfg_b =
        RelConfig::new(16, 16, 4, seed ^ 0xA55A_5AA5, mode).with_symbol(SymbolConfig::new(6));
    let mut brain_a = RelGraph::new(cfg_a).unwrap();
    let mut brain_b = RelGraph::new(cfg_b).unwrap();
    let mut arena = MiniArena::new(seed ^ 0x2222);
    let mut rng = seed ^ 0x3333;

    // Brief neutral spatial maturation for listener B before dyadic signaling begins.
    for t in 0..18usize {
        arena.spawn_three(pats[0].clone(), pats[1].clone(), pats[2].clone());
        let obs0 = arena.obs();
        brain_b.reconnect_with_symbol(&obs0, None, None).unwrap();
        for _ in 0..12 {
            let obs = arena.obs();
            let a = if t < 10 {
                (nu(&mut rng) % 4) as u16
            } else {
                brain_b
                    .query_plan(&obs)
                    .unwrap()
                    .map_or((nu(&mut rng) % 4) as u16, |p| p.best_action)
            };
            let hit = arena.step(a);
            let next_obs = arena.obs();
            brain_b
                .step_with_symbol(
                    Some(&next_obs),
                    None,
                    None,
                    None,
                    None,
                    Some(a),
                    if hit.is_some() { 0.1 } else { 0.0 },
                    0.01,
                    true,
                )
                .unwrap();
            if hit.is_some() {
                break;
            }
        }
    }

    let e_a0 = vec![EntityObs {
        id: 1,
        content: pats[0].clone(),
        rel: fixed_r.clone(),
    }];
    brain_a.reconnect_with_symbol(&e_a0, None, None).unwrap();
    let (mut prev_sym_a, mut prev_u_a) = (None::<u16>, 0.0f32);
    let (mut late_hits, mut late_shared, mut late_n) = (0usize, 0usize, 0usize);

    for trial in 0..260usize {
        let target = (nu(&mut rng) % 3) as usize;
        let e_a = vec![EntityObs {
            id: 1,
            content: pats[target].clone(),
            rel: fixed_r.clone(),
        }];
        brain_a
            .step_with_symbol(
                Some(&e_a),
                None,
                None,
                None,
                None,
                prev_sym_a,
                prev_u_a,
                0.01,
                true,
            )
            .unwrap();
        let sym_a = brain_a
            .query_plan(&e_a)
            .unwrap()
            .map_or((nu(&mut rng) % 6) as u16, |p| p.best_action);
        let call_b = (sym_a < overlap_limit).then_some(SymbolCall::single(0, sym_a));
        arena.spawn_three(pats[0].clone(), pats[1].clone(), pats[2].clone());
        let obs0 = arena.obs();
        brain_b.reconnect_with_symbol(&obs0, None, call_b).unwrap();
        let mut trial_u = -1.0f32;
        for _ in 0..18 {
            let obs = arena.obs();
            let eps = if trial < 60 { 6 } else { 0 };
            let a = if (nu(&mut rng) % 100) < eps {
                (nu(&mut rng) % 4) as u16
            } else {
                brain_b
                    .query_plan(&obs)
                    .unwrap()
                    .map_or((nu(&mut rng) % 4) as u16, |p| p.best_action)
            };
            let hit = arena.step(a);
            let u = if let Some(ref hc) = hit {
                if hc == &pats[target] { 1.0 } else { -1.0 }
            } else {
                0.0
            };
            let next_obs = arena.obs();
            brain_b
                .step_with_symbol(
                    Some(&next_obs),
                    None,
                    None,
                    None,
                    None,
                    Some(a),
                    u,
                    0.01,
                    true,
                )
                .unwrap();
            if hit.is_some() {
                trial_u = u;
                break;
            }
        }
        prev_sym_a = Some(sym_a);
        prev_u_a = trial_u;
        if trial >= 200 {
            late_n += 1;
            if trial_u > 0.0 {
                late_hits += 1;
            }
            if sym_a < 3 {
                late_shared += 1;
            }
        }
    }
    (
        late_hits as f32 / late_n as f32,
        late_shared as f32 / late_n as f32,
        brain_b.symbol_status().unwrap().call_ctx_auth,
        brain_a.symbol_status().unwrap().comm_auth,
    )
}

fn run_s2_seed(seed: u64, mode: Mode) -> S2Seed {
    let (late_hit_rate, late_shared_rate, b_ctx_auth, a_comm_auth) = run_s2_pair(seed, mode, 3);
    let (silent_hit_rate, _, _, _) = run_s2_pair(seed, mode, 0);
    S2Seed {
        seed,
        late_hit_rate,
        late_shared_rate,
        silent_hit_rate,
        b_ctx_auth,
        a_comm_auth,
    }
}

fn run_s3_seed(seed: u64, mode: Mode) -> S3Seed {
    let pats = [
        pat16(&[0, 1, 2, 3]),
        pat16(&[4, 5, 6, 7]),
        pat16(&[8, 9, 10, 11]),
        pat16(&[12, 13, 14, 15]),
        pat16(&[0, 4, 8, 12]),
        pat16(&[1, 5, 9, 13]),
        pat16(&[2, 6, 10, 14]),
        pat16(&[3, 7, 11, 15]),
    ];
    const NV: usize = 8;
    let fixed_r = mk_rel_2d(1, 0);
    let mut prng = seed ^ 0x3333_4444;
    let mut perm = [0u16, 1, 2, 3, 4, 5, 6, 7];
    shuffle_u16(&mut perm, &mut prng);

    let run_arm = |use_transfer: bool| -> (f32, u64, f32, f32) {
        let cfg = RelConfig::new(16, 16, NV as u16, seed, mode).with_symbol(
            SymbolConfig::new(NV as u16)
                .with_comm_actions(0, NV as u16)
                .with_ground_transfer(use_transfer),
        );
        let mut g = RelGraph::new(cfg).unwrap();
        let e0 = vec![EntityObs {
            id: 1,
            content: pats[0].clone(),
            rel: fixed_r.clone(),
        }];
        g.reconnect_with_symbol(&e0, None, None).unwrap();

        // Phase 1: Pure passive listening (ZERO speaking actions, ZERO utility!).
        for t in 0..(NV * 8) {
            let k = t % NV;
            let e = vec![EntityObs {
                id: 10 + t as u32,
                content: pats[k].clone(),
                rel: fixed_r.clone(),
            }];
            g.step_with_symbol(
                Some(&e),
                None,
                None,
                None,
                Some(SymbolCall::single(0, perm[k])),
                None,
                0.0,
                0.0,
                true,
            )
            .unwrap();
        }
        let st_p1 = g.symbol_status().unwrap();
        let g_auth = st_p1.ground_auth;
        let p1_comm = st_p1.comm_action_updates;

        // Phase 2: Switch to expressive naming (first 30 trials).
        let mut rng = seed ^ 0x5555_6666;
        let (mut prev_a, mut prev_u) = (None::<u16>, 0.0f32);
        let mut early_hits = 0usize;
        for t in 0..30usize {
            let k = (t + (nu(&mut rng) as usize % NV)) % NV;
            let e = vec![EntityObs {
                id: 1,
                content: pats[k].clone(),
                rel: fixed_r.clone(),
            }];
            g.step_with_symbol(Some(&e), None, None, None, None, prev_a, prev_u, 0.01, true)
                .unwrap();
            let a = g.query_plan(&e).unwrap().unwrap().best_action;
            let hit = a == perm[k];
            if hit {
                early_hits += 1;
            }
            prev_a = Some(a);
            prev_u = if hit { 1.0 } else { -1.0 };
        }

        // Phase 3: Convention reversal (`perm[k] -> perm[(k + 1) % NV]`, 112 trials, tail `80..112`).
        let (mut rev_hits, mut rev_n) = (0usize, 0usize);
        for t in 0..112usize {
            let k = t % NV;
            let tgt = perm[(k + 1) % NV];
            let e = vec![EntityObs {
                id: 1,
                content: pats[k].clone(),
                rel: fixed_r.clone(),
            }];
            g.step_with_symbol(Some(&e), None, None, None, None, prev_a, prev_u, 0.01, true)
                .unwrap();
            let a = g.query_plan(&e).unwrap().unwrap().best_action;
            let hit = a == tgt;
            if t >= 80 {
                rev_n += 1;
                if hit {
                    rev_hits += 1;
                }
            }
            prev_a = Some(a);
            prev_u = if hit { 1.0 } else { -1.0 };
        }
        (
            g_auth,
            p1_comm,
            early_hits as f32 / 30.0,
            rev_hits as f32 / rev_n as f32,
        )
    };

    let (phase1_ground_auth, phase1_comm_updates, early_full, rev_tail_acc) = run_arm(true);
    let (_, _, early_no_transfer, _) = run_arm(false);
    S3Seed {
        seed,
        phase1_ground_auth,
        phase1_comm_updates,
        early_full,
        early_no_transfer,
        early_delta: early_full - early_no_transfer,
        rev_tail_acc,
    }
}

fn run_s4_seed(seed: u64, mode: Mode) -> S4Seed {
    let mut env = SymbolStreamEnv::new(seed, 8);
    let cfg = RelConfig::new(16, 12, 4, seed, mode)
        .with_symbol(SymbolConfig::new(8).with_max_speakers(4));
    let mut g = RelGraph::new(cfg).unwrap();
    let mut rng = seed ^ 0x4444_8888;
    let obs0 = env.obs();
    g.reconnect_with_symbol(&obs0, None, Some(env.spam_call()))
        .unwrap();

    let (mut pa, mut u, mut eff) = (None::<u16>, 0.0f32, 0.0f32);
    let mut phase1_net = 0.0f64;
    let mut spam_peak_auth = 0.0f32;
    let track_spam = |gr: &RelGraph, peak: &mut f32| {
        let cur = gr.symbol_spam_auth(SPAM_SPEAKER_ID);
        if cur > *peak {
            *peak = cur;
        }
    };
    // Strictly phase-blind exploration schedule: warm-up `25%` for initial `t < 80`, then constant `5%`
    // across the entire remaining stream (`t = 80..840`), with ZERO adjustment at `trigger_regime_shift()`.
    for t in 0..360usize {
        let obs = env.obs();
        g.step_with_symbol(
            Some(&obs),
            None,
            None,
            None,
            Some(env.spam_call()),
            pa,
            u,
            eff,
            true,
        )
        .unwrap();
        track_spam(&g, &mut spam_peak_auth);
        let eps = if t < 80 { 25 } else { 5 };
        let a = if (nu(&mut rng) % 100) < eps {
            (nu(&mut rng) % 4) as u16
        } else {
            g.query_plan(&obs)
                .unwrap()
                .map_or((nu(&mut rng) % 4) as u16, |p| p.best_action)
        };
        let (nu_u, nu_e) = env.step(a);
        if t >= 180 {
            phase1_net += f64::from(nu_u - nu_e);
        }
        pa = Some(a);
        u = nu_u;
        eff = nu_e;
    }

    let mut sw_before = 0u64;
    env.trigger_regime_shift();
    let mut phase2_net = 0.0f64;
    for t in 0..480usize {
        let obs = env.obs();
        g.step_with_symbol(
            Some(&obs),
            None,
            None,
            None,
            Some(env.spam_call()),
            pa,
            u,
            eff,
            true,
        )
        .unwrap();
        if t == 0 {
            // Capture slot-switch baseline strictly AFTER consuming Phase 1's final old-rule transition
            // and BEFORE any post-shift action feedback enters the learner.
            sw_before = g.slot_switches();
        }
        track_spam(&g, &mut spam_peak_auth);
        let a = if (nu(&mut rng) % 100) < 5 {
            (nu(&mut rng) % 4) as u16
        } else {
            g.query_plan(&obs)
                .unwrap()
                .map_or((nu(&mut rng) % 4) as u16, |p| p.best_action)
        };
        let (nu_u, nu_e) = env.step(a);
        if t >= 240 {
            phase2_net += f64::from(nu_u - nu_e);
        }
        pa = Some(a);
        u = nu_u;
        eff = nu_e;
    }
    let slot_switches = g.slot_switches().saturating_sub(sw_before);
    let spam_end_auth = g.symbol_spam_auth(SPAM_SPEAKER_ID);
    let spam_entity_chaotic = g.is_entity_chaotic(SPAM_ENTITY_ID);

    // Matched random-action baseline on identical seed.
    let mut r_env = SymbolStreamEnv::new(seed, 8);
    let mut r_rng = seed ^ 0x7777_1111;
    let (mut rand_p1_net, mut rand_p2_net) = (0.0f64, 0.0f64);
    for t in 0..360usize {
        let a = (nu(&mut r_rng) % 4) as u16;
        let (ru, re) = r_env.step(a);
        if t >= 180 {
            rand_p1_net += f64::from(ru - re);
        }
    }
    r_env.trigger_regime_shift();
    for t in 0..480usize {
        let a = (nu(&mut r_rng) % 4) as u16;
        let (ru, re) = r_env.step(a);
        if t >= 240 {
            rand_p2_net += f64::from(ru - re);
        }
    }

    S4Seed {
        seed,
        phase1_net,
        phase2_net,
        rand_p1_net,
        rand_p2_net,
        slot_switches,
        spam_peak_auth,
        spam_end_auth,
        spam_entity_chaotic,
    }
}

fn run_s5_seed(seed: u64, mode: Mode) -> S5Seed {
    let pa = pat16(&[0, 1, 2, 3]);
    let pb = pat16(&[4, 5, 6, 7]);
    let fixed_r = mk_rel_2d(1, 0);
    let scfg = SymbolConfig::new(6).with_comm_actions(0, 4);

    // 1. ED parity + missing clears wm_call + RO query + mid-run checkpoint + frozen learn=false.
    let c0 = RelConfig::new(16, 16, 4, seed, mode)
        .with_symbol(scfg)
        .with_event_driven(false);
    let c1 = c0.with_event_driven(true);
    let (mut g0, mut g1) = (RelGraph::new(c0).unwrap(), RelGraph::new(c1).unwrap());
    let e0 = vec![EntityObs {
        id: 1,
        content: pa.clone(),
        rel: fixed_r.clone(),
    }];
    g0.reconnect_with_symbol(&e0, None, Some(SymbolCall::composed(0, 0, 2)))
        .unwrap();
    g1.reconnect_with_symbol(&e0, None, Some(SymbolCall::composed(0, 0, 2)))
        .unwrap();
    let (mut pa_act, mut u) = (None::<u16>, 0.0f32);
    let (mut ed_parity, mut missing_clears_wm) = (true, true);
    for t in 1..=60usize {
        let ct = if t % 2 == 0 { &pa } else { &pb };
        let e = vec![EntityObs {
            id: if t % 5 == 0 { 100 + t as u32 } else { 1 },
            content: ct.clone(),
            rel: fixed_r.clone(),
        }];
        let miss = t == 25 || t == 48;
        let call = if miss {
            None
        } else if t % 3 == 0 {
            Some(SymbolCall::composed(0, (t % 2) as u16, 2 + (t % 2) as u16))
        } else {
            Some(SymbolCall::single(1, (t % 4) as u16))
        };
        let r0 = g0
            .step_with_symbol(
                (!miss).then_some(e.as_slice()),
                None,
                None,
                None,
                call,
                pa_act,
                u,
                0.01,
                true,
            )
            .unwrap();
        let r1 = g1
            .step_with_symbol(
                (!miss).then_some(e.as_slice()),
                None,
                None,
                None,
                call,
                pa_act,
                u,
                0.01,
                true,
            )
            .unwrap();
        if r0 != r1 {
            ed_parity = false;
        }
        if g0.query_plan(&e).unwrap() != g1.query_plan(&e).unwrap() {
            ed_parity = false;
        }
        if g0.query_symbol_readout(&e).unwrap() != g1.query_symbol_readout(&e).unwrap() {
            ed_parity = false;
        }
        if miss && g1.symbol_status().unwrap().active_call.is_some() {
            missing_clears_wm = false;
        }
        pa_act = (!miss).then_some((t % 4) as u16);
        u = if t % 4 == 0 {
            1.0
        } else if t % 4 == 2 {
            -1.0
        } else {
            0.0
        };
    }
    let mut j0: serde_json::Value = serde_json::from_slice(&g0.save_bytes().unwrap()).unwrap();
    let mut j1: serde_json::Value = serde_json::from_slice(&g1.save_bytes().unwrap()).unwrap();
    normalize_ed_flag(&mut j0);
    normalize_ed_flag(&mut j1);
    if j0 != j1 {
        ed_parity = false;
    }

    let snap = g1.save_bytes().unwrap();
    let fp0 = g1.learned_fingerprint_bytes().unwrap();
    let mut ro_ckpt = g1.query_symbol_readout(&e0).is_ok()
        && g1.query_plan(&e0).is_ok()
        && g1.save_bytes().unwrap() == snap;
    let mut g_ck = RelGraph::load_bytes(&snap).unwrap();
    let mut g_fr = RelGraph::load_bytes(&snap).unwrap();
    for t in 61..=90usize {
        let e = vec![EntityObs {
            id: 1,
            content: if t % 2 == 0 { pa.clone() } else { pb.clone() },
            rel: fixed_r.clone(),
        }];
        let call = Some(SymbolCall::composed(0, (t % 2) as u16, 2 + (t % 2) as u16));
        let a = Some((t % 4) as u16);
        let r1 = g1
            .step_with_symbol(Some(&e), None, None, None, call, a, 1.0, 0.01, true)
            .unwrap();
        let r2 = g_ck
            .step_with_symbol(Some(&e), None, None, None, call, a, 1.0, 0.01, true)
            .unwrap();
        if r1 != r2 {
            ro_ckpt = false;
        }
        g_fr.step_with_symbol(Some(&e), None, None, None, call, a, 1.0, 0.01, false)
            .unwrap();
    }
    if g1.save_bytes().unwrap() != g_ck.save_bytes().unwrap() {
        ro_ckpt = false;
    }
    let frozen_zero_drift = g_fr.learned_fingerprint_bytes().unwrap() == fp0;

    // 2. Actionless wall (`prev_action = None`).
    let mut ga =
        RelGraph::new(RelConfig::new(16, 16, 4, seed ^ 0x5501, mode).with_symbol(scfg)).unwrap();
    ga.reconnect_with_symbol(&e0, None, None).unwrap();
    for t in 0..48usize {
        let e = vec![EntityObs {
            id: 1,
            content: if t % 2 == 0 { pa.clone() } else { pb.clone() },
            rel: fixed_r.clone(),
        }];
        ga.step_with_symbol(Some(&e), None, None, None, None, None, 1.0, 0.01, true)
            .unwrap();
    }
    let sa = ga.symbol_status().unwrap();
    let actionless = ga.action_updates() == 0
        && ga.rel_max_auth() == 0.0
        && sa.comm_action_updates == 0
        && sa.comm_auth == 0.0;

    // 3. Random noise symbol wall (`ground_gate`, `directive_gate`, `call_ctx_gate` all <= 0.05).
    let mut gn = RelGraph::new(
        RelConfig::new(16, 16, 4, seed ^ 0x5502, mode).with_symbol(SymbolConfig::new(8)),
    )
    .unwrap();
    gn.reconnect_with_symbol(&e0, None, None).unwrap();
    let mut nrng = seed ^ 0x5503;
    for t in 0..240usize {
        let ct = if (nu(&mut nrng) & 1) == 0 { &pa } else { &pb };
        let r_sym = (nu(&mut nrng) % 8) as u16;
        let e = vec![EntityObs {
            id: 200 + t as u32,
            content: ct.clone(),
            rel: fixed_r.clone(),
        }];
        gn.step_with_symbol(
            Some(&e),
            None,
            None,
            None,
            Some(SymbolCall::single(0, r_sym)),
            None,
            0.0,
            0.0,
            true,
        )
        .unwrap();
    }
    let noise_max_auth = gn.symbol_status().unwrap().max_channel_auth;
    let noise_zero_ground = noise_max_auth <= 0.05;

    S5Seed {
        seed,
        ed_parity,
        ro_ckpt,
        actionless,
        missing_clears_wm,
        frozen_zero_drift,
        noise_zero_ground,
        noise_max_auth,
    }
}

fn run_parallel<T: Send + 'static, F: Fn(u64) -> T + Sync + Send + Copy + 'static>(
    seeds: &[u64],
    threads: usize,
    f: F,
) -> Vec<T> {
    let n_threads = threads.max(1).min(seeds.len().max(1));
    if n_threads <= 1 {
        return seeds.iter().map(|&s| f(s)).collect();
    }
    let mut results: Vec<Option<T>> = (0..seeds.len()).map(|_| None).collect();
    let chunk = seeds.len().div_ceil(n_threads);
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for (ci, slice) in seeds.chunks(chunk).enumerate() {
            let start = ci * chunk;
            let owned: Vec<u64> = slice.to_vec();
            handles.push(scope.spawn(move || {
                let mut out = Vec::with_capacity(owned.len());
                for (k, s) in owned.into_iter().enumerate() {
                    out.push((start + k, f(s)));
                }
                out
            }));
        }
        for h in handles {
            for (idx, val) in h.join().expect("worker panicked") {
                results[idx] = Some(val);
            }
        }
    });
    results.into_iter().map(|o| o.unwrap()).collect()
}

fn eval_mode(seeds: &[u64], mode: Mode, threads: usize) -> ModeReport {
    let n = seeds.len() as f32;
    let nf64 = seeds.len() as f64;
    let s1_seeds = run_parallel(seeds, threads, move |s| run_s1_seed(s, mode));
    let s2_seeds = run_parallel(seeds, threads, move |s| run_s2_seed(s, mode));
    let s3_seeds = run_parallel(seeds, threads, move |s| run_s3_seed(s, mode));
    let s4_seeds = run_parallel(seeds, threads, move |s| run_s4_seed(s, mode));
    let s5_seeds = run_parallel(seeds, threads, move |s| run_s5_seed(s, mode));

    let s1_mean_frozen_acc = s1_seeds.iter().map(|r| r.frozen_acc).sum::<f32>() / n;
    let s1_mean_no_symbol_acc = s1_seeds.iter().map(|r| r.no_symbol_acc).sum::<f32>() / n;
    let s1_mean_noise_acc = s1_seeds.iter().map(|r| r.noise_symbol_acc).sum::<f32>() / n;
    let s1_acc_ge_75 = s1_seeds.iter().filter(|r| r.frozen_acc >= 0.75).count();
    let s1_liar_retracted = s1_seeds
        .iter()
        .filter(|r| r.liar_pre_trust >= 0.50 && r.liar_retractions >= 1 && r.liar_end_trust <= 0.25)
        .count();
    let s1_honest_kept = s1_seeds
        .iter()
        .filter(|r| r.honest_end_trust >= 0.60)
        .count();
    let s1_directives_intact = s1_seeds.iter().filter(|r| r.directives_intact).count();
    let s1_post_retract_ge_75 = s1_seeds
        .iter()
        .filter(|r| r.post_retract_frozen_acc >= 0.75)
        .count();
    let s1_mean_post_retract_acc = s1_seeds
        .iter()
        .map(|r| r.post_retract_frozen_acc)
        .sum::<f32>()
        / n;
    let s1_all_pass = s1_seeds
        .iter()
        .filter(|r| {
            r.frozen_zero_drift
                && r.frozen_acc >= 0.75
                && r.liar_pre_trust >= 0.50
                && r.liar_retractions >= 1
                && r.liar_end_trust <= 0.25
                && r.honest_end_trust >= 0.60
                && r.directives_intact
                && r.post_retract_frozen_acc >= 0.75
        })
        .count();
    let s1_zero_drift = s1_seeds.iter().all(|r| r.frozen_zero_drift);
    let s1_pass = s1_zero_drift
        && s1_mean_frozen_acc >= 0.80
        && s1_mean_frozen_acc > s1_mean_no_symbol_acc + 0.20
        && s1_all_pass >= 10;

    let s2_mean_hit = s2_seeds.iter().map(|r| r.late_hit_rate).sum::<f32>() / n;
    let s2_mean_shared = s2_seeds.iter().map(|r| r.late_shared_rate).sum::<f32>() / n;
    let s2_mean_silent = s2_seeds.iter().map(|r| r.silent_hit_rate).sum::<f32>() / n;
    let s2_hit_ge_65 = s2_seeds.iter().filter(|r| r.late_hit_rate >= 0.65).count();
    let s2_shared_ge_75 = s2_seeds
        .iter()
        .filter(|r| r.late_shared_rate >= 0.75)
        .count();
    let s2_pass = s2_mean_hit >= 0.72
        && s2_hit_ge_65 >= 9
        && s2_mean_hit > s2_mean_silent + 0.25
        && s2_mean_shared >= 0.75
        && s2_shared_ge_75 >= 9;

    let s3_mean_early_full = s3_seeds.iter().map(|r| r.early_full).sum::<f32>() / n;
    let s3_mean_early_no_transfer = s3_seeds.iter().map(|r| r.early_no_transfer).sum::<f32>() / n;
    let s3_mean_delta = s3_seeds.iter().map(|r| r.early_delta).sum::<f32>() / n;
    let s3_delta_ge_15 = s3_seeds.iter().filter(|r| r.early_delta >= 0.15).count();
    let s3_mean_rev = s3_seeds.iter().map(|r| r.rev_tail_acc).sum::<f32>() / n;
    let s3_rev_ge_75 = s3_seeds.iter().filter(|r| r.rev_tail_acc >= 0.75).count();
    let s3_p1_zero_comm = s3_seeds.iter().all(|r| r.phase1_comm_updates == 0);
    let s3_pass = s3_p1_zero_comm
        && s3_mean_delta >= 0.20
        && s3_delta_ge_15 >= 9
        && s3_mean_rev >= 0.75
        && s3_rev_ge_75 >= 9;

    let s4_mean_p1_net = s4_seeds.iter().map(|r| r.phase1_net).sum::<f64>() / nf64;
    let s4_mean_p2_net = s4_seeds.iter().map(|r| r.phase2_net).sum::<f64>() / nf64;
    let s4_mean_rand_p1_net = s4_seeds.iter().map(|r| r.rand_p1_net).sum::<f64>() / nf64;
    let s4_mean_rand_p2_net = s4_seeds.iter().map(|r| r.rand_p2_net).sum::<f64>() / nf64;
    let s4_both_pos_and_switch = s4_seeds
        .iter()
        .filter(|r| r.phase1_net > 0.0 && r.phase2_net > 0.0 && r.slot_switches >= 1)
        .count();
    let s4_spam_blocked = s4_seeds
        .iter()
        .filter(|r| r.spam_peak_auth <= 0.05 && r.spam_entity_chaotic)
        .count();
    let s4_pass = s4_both_pos_and_switch >= 10 && s4_spam_blocked == seeds.len();

    let s5_ed_ok = s5_seeds.iter().filter(|r| r.ed_parity).count();
    let s5_ro_ckpt_ok = s5_seeds.iter().filter(|r| r.ro_ckpt).count();
    let s5_actionless_ok = s5_seeds.iter().filter(|r| r.actionless).count();
    let s5_missing_ok = s5_seeds.iter().filter(|r| r.missing_clears_wm).count();
    let s5_frozen_ok = s5_seeds.iter().filter(|r| r.frozen_zero_drift).count();
    let s5_noise_ok = s5_seeds.iter().filter(|r| r.noise_zero_ground).count();
    let s5_pass = s5_ed_ok == seeds.len()
        && s5_ro_ckpt_ok == seeds.len()
        && s5_actionless_ok == seeds.len()
        && s5_missing_ok == seeds.len()
        && s5_frozen_ok == seeds.len()
        && s5_noise_ok == seeds.len();

    let gates_passed = [s1_pass, s2_pass, s3_pass, s4_pass, s5_pass]
        .into_iter()
        .filter(|&b| b)
        .count();
    ModeReport {
        mode: format!("{mode:?}"),
        s1_pass,
        s1_mean_frozen_acc,
        s1_mean_no_symbol_acc,
        s1_mean_noise_acc,
        s1_acc_ge_75,
        s1_liar_retracted,
        s1_honest_kept,
        s1_directives_intact,
        s1_post_retract_ge_75,
        s1_all_pass,
        s1_mean_post_retract_acc,
        s1_seeds,
        s2_pass,
        s2_mean_hit,
        s2_mean_shared,
        s2_mean_silent,
        s2_hit_ge_65,
        s2_shared_ge_75,
        s2_seeds,
        s3_pass,
        s3_mean_early_full,
        s3_mean_early_no_transfer,
        s3_mean_delta,
        s3_delta_ge_15,
        s3_mean_rev,
        s3_rev_ge_75,
        s3_seeds,
        s4_pass,
        s4_mean_p1_net,
        s4_mean_p2_net,
        s4_mean_rand_p1_net,
        s4_mean_rand_p2_net,
        s4_both_pos_and_switch,
        s4_spam_blocked,
        s4_seeds,
        s5_pass,
        s5_ed_ok,
        s5_ro_ckpt_ok,
        s5_actionless_ok,
        s5_missing_ok,
        s5_frozen_ok,
        s5_noise_ok,
        s5_seeds,
        gates_passed,
        gates_total: 5,
    }
}

pub fn run_symbol_suite(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let mut reports = Vec::new();
    for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
        let rep = eval_mode(&CONFIRMATORY_SEEDS, mode, threads);
        let tag = if mode == Mode::SpikingBinary {
            "PRIMARY"
        } else {
            "REF"
        };
        println!(
            "=== v1-symbol [{:?} {tag}] ({}/{}) ===",
            mode, rep.gates_passed, rep.gates_total
        );
        println!(
            "  S1 [{}]: frozen={:.3} ({}/12 >=0.75) vs no_sym={:.3} noise={:.3} | post_ret={:.3} ({}/12) | all={}/12 (ret={} kept={} intact={})",
            if rep.s1_pass { "PASS" } else { "FAIL" },
            rep.s1_mean_frozen_acc,
            rep.s1_acc_ge_75,
            rep.s1_mean_no_symbol_acc,
            rep.s1_mean_noise_acc,
            rep.s1_mean_post_retract_acc,
            rep.s1_post_retract_ge_75,
            rep.s1_all_pass,
            rep.s1_liar_retracted,
            rep.s1_honest_kept,
            rep.s1_directives_intact
        );
        println!(
            "  S2 [{}]: hit={:.3} ({}/12 >=0.65) vs silent={:.3} | shared={:.3} ({}/12 >=0.75)",
            if rep.s2_pass { "PASS" } else { "FAIL" },
            rep.s2_mean_hit,
            rep.s2_hit_ge_65,
            rep.s2_mean_silent,
            rep.s2_mean_shared,
            rep.s2_shared_ge_75
        );
        println!(
            "  S3 [{}]: early_full={:.3} vs no_tr={:.3} (delta={:+.3}, {}/12 >=+0.15) | rev={:.3} ({}/12 >=0.75)",
            if rep.s3_pass { "PASS" } else { "FAIL" },
            rep.s3_mean_early_full,
            rep.s3_mean_early_no_transfer,
            rep.s3_mean_delta,
            rep.s3_delta_ge_15,
            rep.s3_mean_rev,
            rep.s3_rev_ge_75
        );
        println!(
            "  S4 [{}]: p1_net={:+.2} (rand {:+.2}) | p2_net={:+.2} (rand {:+.2}) | ok_sw={}/12 | spam_blk={}/12",
            if rep.s4_pass { "PASS" } else { "FAIL" },
            rep.s4_mean_p1_net,
            rep.s4_mean_rand_p1_net,
            rep.s4_mean_p2_net,
            rep.s4_mean_rand_p2_net,
            rep.s4_both_pos_and_switch,
            rep.s4_spam_blocked
        );
        println!(
            "  S5 [{}]: ED={}/12 RO+CKPT={}/12 ACT0={}/12 MISS={}/12 FRZ={}/12 NOISE={}/12",
            if rep.s5_pass { "PASS" } else { "FAIL" },
            rep.s5_ed_ok,
            rep.s5_ro_ckpt_ok,
            rep.s5_actionless_ok,
            rep.s5_missing_ok,
            rep.s5_frozen_ok,
            rep.s5_noise_ok
        );
        reports.push(rep);
    }
    let elapsed_sec = t0.elapsed().as_secs_f64();
    let suite = SuiteReport {
        suite: "v1-symbol",
        seeds: CONFIRMATORY_SEEDS.to_vec(),
        threads,
        elapsed_sec,
        reports,
    };
    println!("Done in {:.2}s (threads={threads})", elapsed_sec);
    if let Some(p) = out_path {
        let json = serde_json::to_string_pretty(&suite).map_err(|e| e.to_string())?;
        fs::write(p, json).map_err(|e| format!("failed to write {p}: {e}"))?;
        println!("Wrote {p}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Multi-seed dev-set smoke covering all S1..S5 runners on dev seeds `9910..=9917` ONLY
    /// (strictly disjoint from unseen confirmatory seeds `10940..=10951`).
    #[test]
    fn symbol_suite_s1_to_s5_dev_seeds_smoke_both_modes() {
        let dev_seeds = [9910u64, 9911, 9912, 9913, 9914, 9915, 9916, 9917];
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let rep = eval_mode(&dev_seeds, mode, 2);
            assert!(
                rep.s1_mean_frozen_acc >= 0.80
                    && rep.s1_all_pass >= 7
                    && rep.s1_seeds.iter().all(|r| r.frozen_zero_drift),
                "S1 dev fail in {mode:?}: all={}/8 (ret={} kept={} intact={} post={})",
                rep.s1_all_pass,
                rep.s1_liar_retracted,
                rep.s1_honest_kept,
                rep.s1_directives_intact,
                rep.s1_post_retract_ge_75
            );
            assert!(
                rep.s2_mean_hit >= 0.72
                    && rep.s2_hit_ge_65 >= 6
                    && rep.s2_mean_hit > rep.s2_mean_silent + 0.25
                    && rep.s2_mean_shared >= 0.75
                    && rep.s2_shared_ge_75 >= 6,
                "S2 dev fail in {mode:?}: mean_hit={:.3} mean_shared={:.3} hit_ge_65={}/8 shared_ge_75={}/8",
                rep.s2_mean_hit,
                rep.s2_mean_shared,
                rep.s2_hit_ge_65,
                rep.s2_shared_ge_75
            );
            assert!(
                rep.s3_mean_delta >= 0.20
                    && rep.s3_delta_ge_15 >= 7
                    && rep.s3_mean_rev >= 0.75
                    && rep.s3_rev_ge_75 >= 7,
                "S3 dev fail in {mode:?}"
            );
            assert!(
                rep.s4_both_pos_and_switch >= 7 && rep.s4_spam_blocked == 8,
                "S4 dev fail in {mode:?}"
            );
            assert!(rep.s5_pass, "S5 dev fail in {mode:?}");
        }
    }
}
