//! Stage 3.3 frozen benchmarks on unseen seeds `3940..=3951`:
//! 1. `S33_ep_oneshot`: zero-host-history 1-shot `AB/AC` context-interference paired associates +
//!    1-shot overwrite retraction + novel-key `Unknown` calibration (`no_dg_sep` & `no_context` ablations).
//! 2. `S33_goal_*`: utility-driven multi-goal `LocalValueGraph` (**ZERO `valence_respawn`,
//!    ZERO `pick_target`, ZERO `bfs_dir`**) head-to-head against `bfs_ref` (`Stage32Agent`),
//!    `td_trace_only`, `no_app`, and `no_mc` across cold start, `Rotate90`, `tri_pair`, silent
//!    reversal `A1 -> B -> A2`, and active `+-1` camera micro-saccade.
//! 3. `S33_ext_intercept`: half-speed paddle interception using **unmodified `SparseGraph`**
//!    strictly read-only multi-step rollout over anonymous static binary retina frames (`0` bounce equations)
//!    vs `reactive`, `linear_lead`, and `random`.

use crate::env::Environment;
use crate::env::async_grid::{ASYNC_H, ASYNC_LEN, ASYNC_W, AsyncShapeGrid, ShapePair};
use crate::env::grid::ActionMap;
use isla_core::graph::{GraphAblations, GraphConfig, Mode, SparseGraph};
use isla_core::memory::{EpisodicMemory, GoalAgentConfig, Stage33GoalAgent, argmax, rollout_external_landing};
use isla_core::percept::{Stage32Agent, Stage32Config};
use isla_core::{SensoryInput, StepInput};
use serde::Serialize;
use std::time::Instant;

const SEEDS: [u64; 12] = [3940, 3941, 3942, 3943, 3944, 3945, 3946, 3947, 3948, 3949, 3950, 3951];

#[derive(Clone, Serialize)]
pub struct EpSeed {
    pub seed: u64, pub recall_acc: f64, pub overwrite_acc: f64, pub retain_acc: f64,
    pub stored_conf: f64, pub novel_conf: f64, pub post_conflict_conf: f64,
    pub hce_rate: f64, pub no_dg_acc: f64, pub no_ctx_acc: f64, pub ro_ckpt_ok: bool,
}

#[derive(Clone, Serialize)]
pub struct GoalSeed {
    pub seed: u64, pub arm: String, pub prec_2h: f64, pub net_2h: i64, pub pos_2h: u64, pub neg_2h: u64,
    pub brier_2h: f64, pub respawn_triggers: u64, pub ro_ckpt_ok: bool,
}

#[derive(Clone, Serialize)]
pub struct RevSeed {
    pub seed: u64, pub prec_a1: f64, pub prec_b: f64, pub prec_a2: f64,
    pub net_a1: i64, pub net_b: i64, pub net_a2: i64, pub hce_post_rev: u64,
}

#[derive(Clone, Serialize)]
pub struct InterceptSeed {
    pub seed: u64, pub catch_rollout: f64, pub catch_reactive: f64, pub catch_linear: f64, pub catch_random: f64,
    pub catches_2h: u64, pub misses_2h: u64, pub ro_ok: bool,
}

#[derive(Clone, Serialize)]
pub struct GateRow { pub id: String, pub pass: bool, pub detail: String }

#[derive(Clone, Serialize)]
pub struct TpRow { pub mode: String, pub task: String, pub ticks: usize, pub ticks_per_sec: f64, pub us_per_tick: f64 }

#[derive(Serialize)]
pub struct ModeStage33 {
    pub mode: String,
    pub ep: Vec<EpSeed>,
    pub bar_id_wave: Vec<GoalSeed>, pub bar_id_bfs: Vec<GoalSeed>, pub bar_id_td: Vec<GoalSeed>, pub bar_id_no_app: Vec<GoalSeed>,
    pub bar_rot_wave: Vec<GoalSeed>,
    pub tri_id_wave: Vec<GoalSeed>, pub tri_id_bfs: Vec<GoalSeed>,
    pub rev_wave: Vec<RevSeed>,
    pub sacc_wave: Vec<GoalSeed>, pub sacc_no_mc: Vec<GoalSeed>,
    pub intercept: Vec<InterceptSeed>,
}

#[derive(Serialize)]
pub struct Stage33Report {
    pub prereg_version: &'static str, pub seeds: Vec<u64>, pub elapsed_sec: f64,
    pub spiking_binary: ModeStage33, pub sparse_scalar_ref: ModeStage33,
    pub throughput_single_core: Vec<TpRow>,
    pub gates_spiking_binary: Vec<GateRow>, pub gates_sparse_scalar_ref: Vec<GateRow>,
}

fn prec(p: u64, n: u64) -> f64 { if p + n == 0 { 0.0 } else { p as f64 / (p + n) as f64 } }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }
fn next_u32(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }

fn run_ep_seed(seed: u64, mode: Mode) -> EpSeed {
    const EPISODES: usize = 32;
    let mut rng = seed.wrapping_add(0x3301).max(1);
    let (mut rec, mut ov, mut ret, mut scf, mut ncf, mut pcf, mut hce, mut ndg, mut nctx) = (0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0);
    let mut ro_ok = true;
    for ep in 0..EPISODES {
        let es = seed.wrapping_mul(131).wrapping_add(ep as u64);
        let mut em = EpisodicMemory::new(7, 4, es, mode, true);
        let mut lin = EpisodicMemory::new(7, 4, es, mode, false);
        let mut noc = EpisodicMemory::new(4, 4, es, mode, true);
        // Random permutation pi0 and strict derangement pi1 != pi0 (AB/AC Latin-square interference).
        let mut pi0 = [0usize, 1, 2, 3];
        for i in (1..4).rev() { let j = (next_u32(&mut rng) as usize) % (i + 1); pi0.swap(i, j); }
        let shift = 1 + (next_u32(&mut rng) as usize) % 3;
        let pi1 = [pi0[shift % 4], pi0[(1 + shift) % 4], pi0[(2 + shift) % 4], pi0[(3 + shift) % 4]];
        let mk = |ctx: usize, cue: usize| { let mut k = [0u8; 7]; k[ctx] = 1; k[3 + cue] = 1; k };
        let mkc = |cue: usize| { let mut k = [0u8; 4]; k[cue] = 1; k };
        // Single 1-shot exposure of all 8 interfering pairs!
        for c in 0..4 {
            let (ka, kb, kc) = (mk(0, c), mk(1, c), mkc(c));
            em.write(&ka, pi0[c]); lin.write(&ka, pi0[c]); noc.write(&kc, pi0[c]);
            em.write(&kb, pi1[c]); lin.write(&kb, pi1[c]); noc.write(&kc, pi1[c]);
        }
        if ep == 0 {
            let snap = em.save_bytes().unwrap();
            let _ = em.query(&mk(0, 0));
            if em.save_bytes().unwrap() != snap || EpisodicMemory::load_bytes(&snap).unwrap() != em { ro_ok = false; }
        }
        for c in 0..4 {
            let (ka, kb, kc) = (mk(0, c), mk(1, c), mkc(c));
            let ((sa, ca), (sb, cb)) = (em.query(&ka), em.query(&kb));
            rec += (usize::from(argmax(&sa) == pi0[c]) + usize::from(argmax(&sb) == pi1[c])) as f64 / 8.0;
            scf += 0.5 * f64::from(ca + cb) / 4.0;
            ndg += (usize::from(argmax(&lin.query(&ka).0) == pi0[c]) + usize::from(argmax(&lin.query(&kb).0) == pi1[c])) as f64 / 8.0;
            nctx += (usize::from(argmax(&noc.query(&kc).0) == pi0[c]) + usize::from(argmax(&noc.query(&kc).0) == pi1[c])) as f64 / 8.0;
            // Novel unseen context (ctx=2) paired with familiar cues (recombination novelty!).
            ncf += f64::from(em.query(&mk(2, c)).1) / 4.0;
        }
        // 1-shot silent overwrite of 2 pairs: (0, 0) and (1, 2) -> new outcomes.
        let (nw0, nw1) = ((pi0[0] + 2) % 4, (pi1[2] + 2) % 4);
        let (_, _, e0) = em.write(&mk(0, 0), nw0);
        let (_, _, e1) = em.write(&mk(1, 2), nw1);
        hce += (usize::from(e0) + usize::from(e1)) as f64 / 2.0;
        let ((s0, c0), (s1, c1)) = (em.query(&mk(0, 0)), em.query(&mk(1, 2)));
        ov += (usize::from(argmax(&s0) == nw0) + usize::from(argmax(&s1) == nw1)) as f64 / 2.0;
        pcf += 0.5 * f64::from(c0 + c1);
        let mut r_ok = 0usize;
        for c in 0..4 {
            if c != 0 && argmax(&em.query(&mk(0, c)).0) == pi0[c] { r_ok += 1; }
            if c != 2 && argmax(&em.query(&mk(1, c)).0) == pi1[c] { r_ok += 1; }
        }
        ret += r_ok as f64 / 6.0;
    }
    let n = EPISODES as f64;
    EpSeed { seed, recall_acc: rec/n, overwrite_acc: ov/n, retain_acc: ret/n, stored_conf: scf/n, novel_conf: ncf/n, post_conflict_conf: pcf/n, hce_rate: hce/n, no_dg_acc: ndg/n, no_ctx_acc: nctx/n, ro_ckpt_ok: ro_ok }
}

fn run_goal(arm: &str, pair: ShapePair, map: ActionMap, sacc: bool, use_mc: bool, use_app: bool, use_wave: bool, seed: u64, mode: Mode, check_ro: bool) -> GoalSeed {
    const TICKS: usize = 6_144;
    let mut world = AsyncShapeGrid::new(pair, map, seed % 2 == 1, sacc, seed);
    let mut buf = vec![0u8; ASYNC_LEN];
    let (mut pa, mut u, mut e, mut p2, mut n2, mut bs, mut bn, mut ro_ok) = (None, 0.0f32, 0.0f32, 0u64, 0u64, 0.0f64, 0u64, true);
    if arm == "bfs_ref" {
        let mut ag = Stage32Agent::new(Stage32Config { width: ASYNC_W, height: ASYNC_H, num_actions: 4, seed, mode, use_motion_comp: use_mc, use_appearance: use_app }).unwrap();
        ag.reconnect(world.sensory_view(&mut buf)).unwrap();
        for t in 0..TICKS {
            let out = ag.step(StepInput { frame: Some(world.sensory_view(&mut buf)), prev_action: pa, utility: u, effort: e }, true).unwrap();
            let rec = world.step(out.action).unwrap();
            pa = Some(rec.accepted_key); u = rec.utility; e = rec.effort;
            if t >= TICKS / 2 { p2 += u64::from(rec.meta.positive_event); n2 += u64::from(rec.meta.negative_event); }
        }
        return GoalSeed { seed, arm: arm.into(), prec_2h: prec(p2, n2), net_2h: p2 as i64 - n2 as i64, pos_2h: p2, neg_2h: n2, brier_2h: 0.0, respawn_triggers: ag.respawn_triggers, ro_ckpt_ok: true };
    }
    let mut ag = Stage33GoalAgent::new(GoalAgentConfig { width: ASYNC_W, height: ASYNC_H, num_actions: 4, seed, mode, use_motion_comp: use_mc, use_appearance: use_app, use_value_wave: use_wave }).unwrap();
    ag.reconnect(world.sensory_view(&mut buf)).unwrap();
    for t in 0..TICKS {
        let frame = world.sensory_view(&mut buf);
        if check_ro && t == 2048 {
            let snap = ag.save_bytes().unwrap();
            for c in 0..4 { let _ = ag.query(c).unwrap(); }
            if ag.save_bytes().unwrap() != snap { ro_ok = false; }
            let mut cp = Stage33GoalAgent::load_bytes(&snap).unwrap();
            let inp = StepInput { frame: Some(frame), prev_action: pa, utility: u, effort: e };
            if ag.clone().step(inp, true).unwrap() != cp.step(inp, true).unwrap() { ro_ok = false; }
        }
        let out = ag.step(StepInput { frame: Some(frame), prev_action: pa, utility: u, effort: e }, true).unwrap();
        if t >= TICKS / 2 && u != 0.0 && let Some(pre) = out.contact_pre_pred {
            bs += (0.5 * (f64::from(pre.clamp(-1.0, 1.0)) + 1.0) - if u > 0.0 { 1.0 } else { 0.0 }).powi(2); bn += 1;
        }
        let rec = world.step(out.action).unwrap();
        pa = Some(rec.accepted_key); u = rec.utility; e = rec.effort;
        if t >= TICKS / 2 { p2 += u64::from(rec.meta.positive_event); n2 += u64::from(rec.meta.negative_event); }
    }
    GoalSeed { seed, arm: arm.into(), prec_2h: prec(p2, n2), net_2h: p2 as i64 - n2 as i64, pos_2h: p2, neg_2h: n2, brier_2h: if bn > 0 { bs / bn as f64 } else { 0.25 }, respawn_triggers: ag.respawn_triggers, ro_ckpt_ok: ro_ok }
}

fn run_rev(seed: u64, mode: Mode) -> RevSeed {
    const SEG: usize = 4_096;
    let init_flip = seed % 2 == 1;
    let mut world = AsyncShapeGrid::new(ShapePair::BarPair, ActionMap::Identity, init_flip, false, seed);
    let mut ag = Stage33GoalAgent::new(GoalAgentConfig { width: ASYNC_W, height: ASYNC_H, num_actions: 4, seed, mode, use_motion_comp: true, use_appearance: true, use_value_wave: true }).unwrap();
    let mut buf = vec![0u8; ASYNC_LEN]; ag.reconnect(world.sensory_view(&mut buf)).unwrap();
    let (mut pa, mut u, mut e, mut pos, mut neg, mut hce_rev) = (None, 0.0f32, 0.0f32, [0u64; 3], [0u64; 3], 0u64);
    for t in 0..(3 * SEG) {
        if t == SEG { world.set_valence_flipped(!init_flip); }
        if t == 2 * SEG { world.set_valence_flipped(init_flip); }
        let (seg, in_2h) = (t / SEG, (t % SEG) >= SEG / 2);
        let out = ag.step(StepInput { frame: Some(world.sensory_view(&mut buf)), prev_action: pa, utility: u, effort: e }, true).unwrap();
        if out.high_conf_error && t >= SEG { hce_rev += 1; }
        let rec = world.step(out.action).unwrap();
        pa = Some(rec.accepted_key); u = rec.utility; e = rec.effort;
        if in_2h { pos[seg] += u64::from(rec.meta.positive_event); neg[seg] += u64::from(rec.meta.negative_event); }
    }
    RevSeed { seed, prec_a1: prec(pos[0], neg[0]), prec_b: prec(pos[1], neg[1]), prec_a2: prec(pos[2], neg[2]), net_a1: pos[0] as i64 - neg[0] as i64, net_b: pos[1] as i64 - neg[1] as i64, net_a2: pos[2] as i64 - neg[2] as i64, hce_post_rev: hce_rev }
}

// ---------- Half-speed paddle bouncing-ball interception (16x12 anonymous binary retina) ----------
fn run_intercept_policy(seed: u64, mode: Mode, policy: u8) -> (f64, u64, u64, bool) {
    const W: i32 = 16; const H: i32 = 12; const TICKS: usize = 16_384;
    let is_pillar = |x: i32, y: i32| (x == 5 && (3..=5).contains(&y)) || (x == 10 && (3..=5).contains(&y));
    let solid = |x: i32, y: i32| x < 0 || x >= W || y < 0 || is_pillar(x, y);
    let mut static_frame = vec![0u8; (W * H) as usize];
    for y in 0..H { for x in 0..W { if is_pillar(x, y) { static_frame[(y * W + x) as usize] = 1; } } }
    let local8 = |bx: i32, by: i32| -> [u8; 8] {
        const OFFS: [(i32, i32); 8] = [(-1,-1),(0,-1),(1,-1),(-1,0),(1,0),(-1,1),(0,1),(1,1)];
        let mut b = [0u8; 8];
        for (i, &(ox, oy)) in OFFS.iter().enumerate() {
            let (nx, ny) = (bx + ox, by + oy);
            b[i] = if nx < 0 || ny < 0 || nx >= W || ny >= H { 1 } else { static_frame[(ny * W + nx) as usize] };
        }
        b
    };
    let enc = |dx: i32, dy: i32, r8: [u8; 8]| -> [u8; 12] {
        let mut o = [u8::from(dx < 0), u8::from(dx > 0), u8::from(dy < 0), u8::from(dy > 0), 0,0,0,0,0,0,0,0];
        o[4..12].copy_from_slice(&r8); o
    };
    let mut g = SparseGraph::new(GraphConfig::new(12, 2, seed, mode).with_ablations(GraphAblations { single_slot: true, single_fast_trace: true, ..Default::default() })).unwrap();
    let mut rng = seed.wrapping_add(0x3399).max(1);
    let serve = |rng: &mut u64| -> (i32, i32, i32, i32) {
        let x = 1 + (next_u32(rng) as i32).rem_euclid(W - 2);
        let vx = if next_u32(rng) & 1 == 0 { 1 } else { -1 };
        (x, 9, vx, -1)
    };
    let (mut bx, mut by, mut vx, mut vy) = serve(&mut rng);
    let (mut px, mut rally, mut c2, mut m2, mut ro_ok) = (8i32, 0u32, 0u64, 0u64, true);
    g.reconnect(&enc(vx, vy, local8(bx, by))).unwrap();

    for t in 0..TICKS {
        let target_x = match policy {
            0 => { // Unmodified SparseGraph read-only multi-step rollout!
                let sg = g.skill_gates();
                let sk = sg[0..4].iter().copied().fold(1.0f32, f32::min);
                let depth = (sk * 24.0).round() as usize;
                if t == TICKS / 2 {
                    let before = g.save_bytes().unwrap();
                    let _ = rollout_external_landing(&g, &static_frame, W as usize, H as usize, bx, by, vx, vy, 10, depth);
                    if g.save_bytes().unwrap() != before { ro_ok = false; }
                }
                rollout_external_landing(&g, &static_frame, W as usize, H as usize, bx, by, vx, vy, 10, depth).0
            }
            1 => bx, // reactive (no lookahead)
            2 => (bx + vx * if vy > 0 { 10 - by } else { by + 10 }).clamp(1, W - 2), // linear extrapolation (no bounce)
            _ => 1 + (next_u32(&mut rng) as i32).rem_euclid(W - 2), // random
        };
        // Half-speed paddle (moves at most 1 cell on even ticks -> forces anticipatory positioning!).
        if t % 2 == 0 {
            if target_x < px { px = (px - 1).max(1); } else if target_x > px { px = (px + 1).min(W - 2); }
        }
        // Step ball with elastic reflection off top/side walls & internal pillars.
        if by == 10 && vy > 0 {
            let caught = (bx - px).abs() <= 1;
            if t >= TICKS / 2 { if caught { c2 += 1; } else { m2 += 1; } }
            rally += 1;
            if !caught || rally >= 8 {
                let s = serve(&mut rng); bx = s.0; by = s.1; vx = s.2; vy = s.3; rally = 0;
                g.reconnect(&enc(vx, vy, local8(bx, by))).unwrap();
                continue;
            }
            // Caught: reflect back upward cleanly and reconnect graph past paddle contact row.
            vy = -1;
            let (hx, hy) = (solid(bx + vx, by), solid(bx, by + vy));
            if hx { vx = -vx; }
            if !hy && !solid(bx + vx, by + vy) { bx += vx; by += vy; }
            g.reconnect(&enc(vx, vy, local8(bx, by))).unwrap();
            continue;
        }
        let (hx, hy) = (solid(bx + vx, by), solid(bx, by + vy));
        if hx { vx = -vx; }
        if hy { vy = -vy; }
        if !hx && !hy && solid(bx + vx, by + vy) { vx = -vx; vy = -vy; }
        if !solid(bx + vx, by + vy) { bx += vx; by += vy; }
        if policy == 0 { let _ = g.step(Some(&enc(vx, vy, local8(bx, by))), Some(0), 0.0, 0.0, true).unwrap(); }
    }
    (prec(c2, m2), c2, m2, ro_ok)
}

fn run_intercept(seed: u64, mode: Mode) -> InterceptSeed {
    let (cr, c2, m2, ro_ok) = run_intercept_policy(seed, mode, 0);
    InterceptSeed {
        seed, catch_rollout: cr,
        catch_reactive: run_intercept_policy(seed, mode, 1).0,
        catch_linear: run_intercept_policy(seed, mode, 2).0,
        catch_random: run_intercept_policy(seed, mode, 3).0,
        catches_2h: c2, misses_2h: m2, ro_ok,
    }
}

fn bench_tp(mode: Mode, label: &str) -> TpRow {
    const TICKS: usize = 16_384;
    let mut world = AsyncShapeGrid::new(ShapePair::BarPair, ActionMap::Identity, false, true, 3940);
    let mut ag = Stage33GoalAgent::new(GoalAgentConfig { width: ASYNC_W, height: ASYNC_H, num_actions: 4, seed: 3940, mode, use_motion_comp: true, use_appearance: true, use_value_wave: true }).unwrap();
    let mut buf = vec![0u8; ASYNC_LEN]; ag.reconnect(world.sensory_view(&mut buf)).unwrap();
    let (mut pa, mut u, mut e, t0) = (None, 0.0f32, 0.0f32, Instant::now());
    for _ in 0..TICKS {
        world.render_into(&mut buf);
        let o = ag.step(StepInput { frame: Some(SensoryInput::new(ASYNC_W, ASYNC_H, &buf)), prev_action: pa, utility: u, effort: e }, true).unwrap();
        let rec = world.step(o.action).unwrap(); pa = Some(rec.accepted_key); u = rec.utility; e = rec.effort;
    }
    let tps = TICKS as f64 / t0.elapsed().as_secs_f64().max(1e-9);
    TpRow { mode: label.into(), task: "goal_wave_sacc".into(), ticks: TICKS, ticks_per_sec: tps, us_per_tick: 1e6 / tps.max(1e-9) }
}

fn pmap<T: Sync, R: Send, F: Fn(&T) -> R + Sync>(items: &[T], th: usize, f: F) -> Vec<R> {
    let n = items.len(); if th <= 1 || n <= 1 { return items.iter().map(f).collect(); }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: Vec<std::sync::Mutex<Option<R>>> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| { for _ in 0..th.min(n) { s.spawn(|| loop { let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed); if i >= n { break; } *out[i].lock().unwrap() = Some(f(&items[i])); }); } });
    out.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage33 {
    ModeStage33 {
        mode: label.into(),
        ep: pmap(&SEEDS, th, |&s| run_ep_seed(s, mode)),
        bar_id_wave: pmap(&SEEDS, th, |&s| run_goal("wave", ShapePair::BarPair, ActionMap::Identity, false, true, true, true, s, mode, true)),
        bar_id_bfs: pmap(&SEEDS, th, |&s| run_goal("bfs_ref", ShapePair::BarPair, ActionMap::Identity, false, true, true, true, s, mode, false)),
        bar_id_td: pmap(&SEEDS, th, |&s| run_goal("td_only", ShapePair::BarPair, ActionMap::Identity, false, true, true, false, s, mode, false)),
        bar_id_no_app: pmap(&SEEDS, th, |&s| run_goal("no_app", ShapePair::BarPair, ActionMap::Identity, false, true, false, true, s, mode, false)),
        bar_rot_wave: pmap(&SEEDS, th, |&s| run_goal("wave", ShapePair::BarPair, ActionMap::Rotate90, false, true, true, true, s, mode, false)),
        tri_id_wave: pmap(&SEEDS, th, |&s| run_goal("wave", ShapePair::TriPair, ActionMap::Identity, false, true, true, true, s, mode, false)),
        tri_id_bfs: pmap(&SEEDS, th, |&s| run_goal("bfs_ref", ShapePair::TriPair, ActionMap::Identity, false, true, true, true, s, mode, false)),
        rev_wave: pmap(&SEEDS, th, |&s| run_rev(s, mode)),
        sacc_wave: pmap(&SEEDS, th, |&s| run_goal("wave", ShapePair::BarPair, ActionMap::Identity, true, true, true, true, s, mode, false)),
        sacc_no_mc: pmap(&SEEDS, th, |&s| run_goal("no_mc", ShapePair::BarPair, ActionMap::Identity, true, false, true, true, s, mode, false)),
        intercept: pmap(&SEEDS, th, |&s| run_intercept(s, mode)),
    }
}

fn eval_gates(m: &ModeStage33) -> Vec<GateRow> {
    let mut g = Vec::new();
    let ep_ok = m.ep.iter().filter(|x| x.recall_acc >= 0.85 && x.overwrite_acc >= 0.90 && x.retain_acc >= 0.75 && x.novel_conf < 0.25 && x.ro_ckpt_ok).count();
    let (mr, mnd, mnc) = (mean(m.ep.iter().map(|x| x.recall_acc)), mean(m.ep.iter().map(|x| x.no_dg_acc)), mean(m.ep.iter().map(|x| x.no_ctx_acc)));
    g.push(GateRow {
        id: "S33_ep_oneshot".into(), pass: ep_ok >= 11 && mr >= mnd + 0.30 && mr >= mnc + 0.30,
        detail: format!("{ep_ok}/12 (need >=11); recall={mr:.4} ov={:.4} retain={:.4} conf(st={:.2},nov={:.2},post={:.2}) hce={:.2} vs no_dg={mnd:.4} no_ctx={mnc:.4}",
            mean(m.ep.iter().map(|x| x.overwrite_acc)), mean(m.ep.iter().map(|x| x.retain_acc)),
            mean(m.ep.iter().map(|x| x.stored_conf)), mean(m.ep.iter().map(|x| x.novel_conf)),
            mean(m.ep.iter().map(|x| x.post_conflict_conf)), mean(m.ep.iter().map(|x| x.hce_rate))),
    });
    let bi_ok = m.bar_id_wave.iter().filter(|x| x.prec_2h >= 0.85 && x.net_2h >= 15 && x.respawn_triggers == 0).count();
    let (wn, bn, tn, nan) = (mean(m.bar_id_wave.iter().map(|x| x.net_2h as f64)), mean(m.bar_id_bfs.iter().map(|x| x.net_2h as f64)), mean(m.bar_id_td.iter().map(|x| x.net_2h as f64)), mean(m.bar_id_no_app.iter().map(|x| x.net_2h as f64)));
    g.push(GateRow {
        id: "S33_goal_bar_id".into(), pass: bi_ok >= 10 && wn >= 0.85 * bn && wn > tn + 20.0 && wn > nan + 20.0,
        detail: format!("{bi_ok}/12 (need >=10); prec={:.4} net={wn:+.1} ({:.1}% of bfs {bn:+.1}) vs td={tn:+.1} no_app={nan:+.1} (prec={:.4})",
            mean(m.bar_id_wave.iter().map(|x| x.prec_2h)), 100.0 * wn / bn.max(1.0), mean(m.bar_id_no_app.iter().map(|x| x.prec_2h))),
    });
    let br_ok = m.bar_rot_wave.iter().filter(|x| x.prec_2h >= 0.85 && x.net_2h >= 15).count();
    g.push(GateRow { id: "S33_goal_bar_rot".into(), pass: br_ok >= 10, detail: format!("{br_ok}/12 (need >=10); prec={:.4} net={:+.1}", mean(m.bar_rot_wave.iter().map(|x| x.prec_2h)), mean(m.bar_rot_wave.iter().map(|x| x.net_2h as f64))) });
    let ti_ok = m.tri_id_wave.iter().filter(|x| x.prec_2h >= 0.85 && x.net_2h >= 15).count();
    g.push(GateRow { id: "S33_goal_tri_id".into(), pass: ti_ok >= 10, detail: format!("{ti_ok}/12 (need >=10); prec={:.4} net={:+.1} (bfs {:+.1})", mean(m.tri_id_wave.iter().map(|x| x.prec_2h)), mean(m.tri_id_wave.iter().map(|x| x.net_2h as f64)), mean(m.tri_id_bfs.iter().map(|x| x.net_2h as f64))) });
    let rv_ok = m.rev_wave.iter().filter(|x| x.prec_a1 >= 0.80 && x.prec_b >= 0.80 && x.prec_a2 >= 0.80).count();
    g.push(GateRow {
        id: "S33_goal_rev".into(), pass: rv_ok >= 10,
        detail: format!("{rv_ok}/12 (need >=10); A1={:.4} B={:.4} A2={:.4} net=[{:+.1},{:+.1},{:+.1}] hce_rev={:.1}",
            mean(m.rev_wave.iter().map(|x| x.prec_a1)), mean(m.rev_wave.iter().map(|x| x.prec_b)), mean(m.rev_wave.iter().map(|x| x.prec_a2)),
            mean(m.rev_wave.iter().map(|x| x.net_a1 as f64)), mean(m.rev_wave.iter().map(|x| x.net_b as f64)), mean(m.rev_wave.iter().map(|x| x.net_a2 as f64)), mean(m.rev_wave.iter().map(|x| x.hce_post_rev as f64))),
    });
    let sc_ok = m.sacc_wave.iter().filter(|x| x.prec_2h >= 0.80).count();
    let (sp, snm) = (mean(m.sacc_wave.iter().map(|x| x.prec_2h)), mean(m.sacc_no_mc.iter().map(|x| x.prec_2h)));
    g.push(GateRow { id: "S33_goal_saccade".into(), pass: sc_ok >= 10 && sp > snm, detail: format!("{sc_ok}/12 (need >=10); prec={sp:.4} net={:+.1} vs no_mc={snm:.4} ({:+.1})", mean(m.sacc_wave.iter().map(|x| x.net_2h as f64)), mean(m.sacc_no_mc.iter().map(|x| x.net_2h as f64))) });
    let ic_ok = m.intercept.iter().filter(|x| x.catch_rollout >= 0.70 && x.ro_ok).count();
    let (cr, cre, cl, crnd) = (mean(m.intercept.iter().map(|x| x.catch_rollout)), mean(m.intercept.iter().map(|x| x.catch_reactive)), mean(m.intercept.iter().map(|x| x.catch_linear)), mean(m.intercept.iter().map(|x| x.catch_random)));
    let ic_ro = m.intercept.iter().filter(|x| x.ro_ok).count();
    g.push(GateRow {
        id: "S33_ext_intercept".into(), pass: ic_ok >= 10 && cr >= cre + 0.10 && cr >= cl + 0.05 && ic_ro == 12,
        detail: format!("{ic_ok}/12 (need >=10); rollout={cr:.4} vs reactive={cre:.4} linear={cl:.4} rand={crnd:.4} ro={ic_ro}/12"),
    });
    let ro_ok = m.bar_id_wave.iter().zip(&m.ep).filter(|(a, b)| a.ro_ckpt_ok && a.respawn_triggers == 0 && b.ro_ckpt_ok).count();
    g.push(GateRow { id: "S33_ro_ckpt".into(), pass: ro_ok == 12 && ic_ro == 12, detail: format!("ro_ckpt_zero_respawn={ro_ok}/12 intercept_ro={ic_ro}/12") });
    g
}

pub fn run_stage33(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let sb = run_mode(Mode::SpikingBinary, "SpikingBinary", threads);
    let ss = run_mode(Mode::SparseScalar, "SparseScalar", threads);
    let tp = vec![bench_tp(Mode::SpikingBinary, "SpikingBinary"), bench_tp(Mode::SparseScalar, "SparseScalar")];
    let report = Stage33Report {
        prereg_version: "stage3-3-frozen-7176bde", seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(),
        gates_spiking_binary: eval_gates(&sb), gates_sparse_scalar_ref: eval_gates(&ss),
        spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp,
    };
    println!("=== Stage 3.3 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary:");
    for g in &report.gates_spiking_binary { println!("  {:<20} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("[REFERENCE ONLY] Mode::SparseScalar:");
    for g in &report.gates_sparse_scalar_ref { println!("  {:<20} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core { println!("  {:<14} {:<16} {:>9.0} ticks/s ({:.2} us/tick)", r.mode, r.task, r.ticks_per_sec, r.us_per_tick); }
    if let Some(path) = out_path {
        if let Some(p) = std::path::Path::new(path).parent() && !p.as_os_str().is_empty() { std::fs::create_dir_all(p).map_err(|e| e.to_string())?; }
        std::fs::write(path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        println!("WROTE {path}");
    }
    Ok(())
}
