//! Stage 3.2 frozen benchmarks on unseen seeds `3840..=3851`:
//! 1. H.264-style global motion-compensation residual (`S32_motion_comp` & `S32_saccade_closed`).
//! 2. Appearance-driven online utility with **ZERO `valence_respawn`** on equal-area asynchronous
//!    respawn (`3..=9` ticks) shapes (`S32_async_bar_id`, `S32_async_bar_rot`, `S32_async_tri_id`).
//! 3. Silent mid-run contingency reversal `A1 -> B -> A2` (`S32_valence_rev`) + calibration audit.
//! 4. External autonomous bouncing ball prediction via unmodified `SparseGraph` (`S32_ext_pred`).

use crate::env::Environment;
use crate::env::async_grid::{ASYNC_H, ASYNC_LEN, ASYNC_W, AsyncShapeGrid, BouncingBallGrid, ShapePair};
use crate::env::grid::ActionMap;
use isla_core::graph::{GraphAblations, GraphConfig, Mode, SparseGraph};
use isla_core::percept::MotionCompLayer;
use isla_core::{Agent, CoreConfig, SensoryInput, StepInput};
use serde::Serialize;
use std::time::Instant;

const SEEDS: [u64; 12] = [3840, 3841, 3842, 3843, 3844, 3845, 3846, 3847, 3848, 3849, 3850, 3851];

#[derive(Clone, Serialize)]
pub struct MotionCompSeed {
    pub seed: u64, pub shift_ticks: u64, pub shift_exact: u64, pub shift_acc: f64,
    pub raw_sum: u64, pub res_sum: u64, pub reduction: f64,
}

#[derive(Clone, Serialize)]
pub struct AsyncColdSeed {
    pub seed: u64, pub cond: String, pub arm: String, pub flipped: bool,
    pub pos_2h: u64, pub neg_2h: u64, pub net_2h: i64, pub prec_2h: f64,
    pub total_pos: u64, pub total_neg: u64,
    pub brier_2h: f64, pub high_conf_errors: u64, pub respawn_triggers: u64,
    pub ro_ok: bool, pub ckpt_ok: bool,
}

#[derive(Clone, Serialize)]
pub struct ReversalSeed {
    pub seed: u64,
    pub prec_a1: f64, pub prec_b: f64, pub prec_a2: f64,
    pub net_a1: i64, pub net_b: i64, pub net_a2: i64,
    pub brier_2h_mean: f64, pub hce_total: u64, pub hce_post_rev: u64,
    pub respawn_triggers: u64,
}

#[derive(Clone, Serialize)]
pub struct ExtPredSeed {
    pub seed: u64, pub arm: String,
    pub overall_acc_2h: f64, pub bounce_n_2h: u64, pub bounce_acc_2h: f64,
    pub persist_bounce_acc: f64, pub straight_acc_2h: f64,
}

#[derive(Clone, Serialize)]
pub struct GateRow { pub id: String, pub pass: bool, pub detail: String }

#[derive(Clone, Serialize)]
pub struct TpRow { pub mode: String, pub task: String, pub ticks: usize, pub ticks_per_sec: f64, pub us_per_tick: f64 }

#[derive(Serialize)]
pub struct ModeStage32 {
    pub mode: String,
    pub bar_id_full: Vec<AsyncColdSeed>,
    pub bar_id_no_app: Vec<AsyncColdSeed>,
    pub bar_rot_full: Vec<AsyncColdSeed>,
    pub tri_id_full: Vec<AsyncColdSeed>,
    pub tri_id_no_app: Vec<AsyncColdSeed>,
    pub valence_rev: Vec<ReversalSeed>,
    pub saccade_full: Vec<AsyncColdSeed>,
    pub saccade_no_mc: Vec<AsyncColdSeed>,
    pub ext_pred_full: Vec<ExtPredSeed>,
    pub ext_pred_no_ret: Vec<ExtPredSeed>,
}

#[derive(Serialize)]
pub struct Stage32Report {
    pub prereg_version: &'static str,
    pub seeds: Vec<u64>,
    pub elapsed_sec: f64,
    pub motion_comp_probe: Vec<MotionCompSeed>,
    pub spiking_binary: ModeStage32,
    pub sparse_scalar_ref: ModeStage32,
    pub throughput_single_core: Vec<TpRow>,
    pub gates_spiking_binary: Vec<GateRow>,
    pub gates_sparse_scalar_ref: Vec<GateRow>,
}

fn prec(p: u64, n: u64) -> f64 { if p + n == 0 { 0.0 } else { p as f64 / (p + n) as f64 } }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }

fn run_mc_probe(seed: u64) -> MotionCompSeed {
    const TICKS: usize = 2_048;
    let mut world = AsyncShapeGrid::new(ShapePair::BarPair, ActionMap::Identity, seed % 2 == 1, true, seed);
    let mut mc = MotionCompLayer::new(ASYNC_W, ASYNC_H).unwrap();
    let mut buf = vec![0u8; ASYNC_LEN];
    mc.reconnect(world.sensory_view(&mut buf)).unwrap();
    let (mut st, mut ex, mut rs, mut cs) = (0u64, 0u64, 0u64, 0u64);
    for t in 0..TICKS {
        world.step((t % 4) as u16).unwrap();
        let o = mc.observe(world.sensory_view(&mut buf), true).unwrap();
        let truth = world.observer_last_shift();
        if truth != (0, 0) {
            st += 1;
            if o.shift == truth { ex += 1; }
            rs += u64::from(o.raw_interior_changes);
            cs += u64::from(o.residual_changes);
        }
    }
    MotionCompSeed {
        seed, shift_ticks: st, shift_exact: ex, shift_acc: ex as f64 / st.max(1) as f64,
        raw_sum: rs, res_sum: cs, reduction: 1.0 - cs as f64 / rs.max(1) as f64,
    }
}

fn run_async_cold(cond: &str, arm: &str, pair: ShapePair, map: ActionMap, saccade: bool, use_mc: bool, use_app: bool, seed: u64, mode: Mode, check_ro: bool) -> AsyncColdSeed {
    const TICKS: usize = 6_144;
    let flipped = seed % 2 == 1;
    let mut world = AsyncShapeGrid::new(pair, map, flipped, saccade, seed);
    let mut cfg = CoreConfig::new(ASYNC_W, ASYNC_H, 4, seed);
    cfg.base_hold = 1;
    cfg.graph_mode = mode;
    cfg.valence_respawn = false;
    cfg.use_motion_comp = use_mc;
    cfg.use_appearance = use_app;
    cfg.use_value_wave = false;
    cfg.use_ext_rollout = false;
    let mut ag = Agent::new(cfg).unwrap();
    let mut buf = vec![0u8; ASYNC_LEN];
    ag.reconnect(world.sensory_view(&mut buf)).unwrap();
    let (mut pa, mut u, mut e) = (None, 0.0f32, 0.0f32);
    let (mut p2, mut n2, mut tp, mut tn, mut hce, mut bn2, mut bsum2) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0.0f64);
    let (mut ro_ok, mut ckpt_ok) = (true, true);

    for t in 0..TICKS {
        let frame = world.sensory_view(&mut buf);
        if check_ro && t == 2048 {
            let snap = ag.save_bytes().unwrap();
            for c in 0..4 { let _ = ag.query(c).unwrap(); }
            if ag.save_bytes().unwrap() != snap { ro_ok = false; }
            let mut cp = Agent::load_bytes(&snap).unwrap();
            let inp = StepInput { frame: Some(frame), prev_action: pa, utility: u, effort: e };
            if ag.clone().step(inp, true).unwrap() != cp.step(inp, true).unwrap() { ckpt_ok = false; }
        }
        let (action, out) = ag.step(StepInput { frame: Some(frame), prev_action: pa, utility: u, effort: e }, true).unwrap();
        if out.high_conf_error { hce += 1; }
        if t >= TICKS / 2 && u != 0.0 && let Some(pre) = out.contact_pre_pred {
            let prob = 0.5 * (f64::from(pre.clamp(-1.0, 1.0)) + 1.0);
            let y = if u > 0.0 { 1.0 } else { 0.0 };
            bsum2 += (prob - y).powi(2);
            bn2 += 1;
        }
        let rec = world.step(action).unwrap();
        pa = Some(rec.accepted_key); u = rec.utility; e = rec.effort;
        tp += u64::from(rec.meta.positive_event); tn += u64::from(rec.meta.negative_event);
        if t >= TICKS / 2 { p2 += u64::from(rec.meta.positive_event); n2 += u64::from(rec.meta.negative_event); }
    }
    AsyncColdSeed {
        seed, cond: cond.into(), arm: arm.into(), flipped,
        pos_2h: p2, neg_2h: n2, net_2h: p2 as i64 - n2 as i64, prec_2h: prec(p2, n2),
        total_pos: tp, total_neg: tn,
        brier_2h: if bn2 > 0 { bsum2 / bn2 as f64 } else { 0.25 },
        high_conf_errors: hce, respawn_triggers: ag.respawn_triggers(), ro_ok, ckpt_ok,
    }
}

fn run_reversal(seed: u64, mode: Mode) -> ReversalSeed {
    const SEG: usize = 4_096;
    let init_flip = seed % 2 == 1;
    let mut world = AsyncShapeGrid::new(ShapePair::BarPair, ActionMap::Identity, init_flip, false, seed);
    let mut cfg = CoreConfig::new(ASYNC_W, ASYNC_H, 4, seed);
    cfg.base_hold = 1;
    cfg.graph_mode = mode;
    cfg.valence_respawn = false;
    cfg.use_value_wave = false;
    cfg.use_ext_rollout = false;
    let mut ag = Agent::new(cfg).unwrap();
    let mut buf = vec![0u8; ASYNC_LEN];
    ag.reconnect(world.sensory_view(&mut buf)).unwrap();
    let (mut pa, mut u, mut e) = (None, 0.0f32, 0.0f32);
    let (mut pos, mut neg) = ([0u64; 3], [0u64; 3]);
    let (mut hce_tot, mut hce_rev, mut bsum, mut bn) = (0u64, 0u64, 0.0f64, 0u64);

    for t in 0..(3 * SEG) {
        if t == SEG { world.set_valence_flipped(!init_flip); }
        if t == 2 * SEG { world.set_valence_flipped(init_flip); }
        let seg = t / SEG;
        let in_2h = (t % SEG) >= SEG / 2;
        let (action, out) = ag.step(StepInput { frame: Some(world.sensory_view(&mut buf)), prev_action: pa, utility: u, effort: e }, true).unwrap();
        if out.high_conf_error {
            hce_tot += 1;
            if t >= SEG { hce_rev += 1; }
        }
        if in_2h && u != 0.0 && let Some(pre) = out.contact_pre_pred {
            let prob = 0.5 * (f64::from(pre.clamp(-1.0, 1.0)) + 1.0);
            bsum += (prob - if u > 0.0 { 1.0 } else { 0.0 }).powi(2);
            bn += 1;
        }
        let rec = world.step(action).unwrap();
        pa = Some(rec.accepted_key); u = rec.utility; e = rec.effort;
        if in_2h { pos[seg] += u64::from(rec.meta.positive_event); neg[seg] += u64::from(rec.meta.negative_event); }
    }
    ReversalSeed {
        seed,
        prec_a1: prec(pos[0], neg[0]), prec_b: prec(pos[1], neg[1]), prec_a2: prec(pos[2], neg[2]),
        net_a1: pos[0] as i64 - neg[0] as i64, net_b: pos[1] as i64 - neg[1] as i64, net_a2: pos[2] as i64 - neg[2] as i64,
        brier_2h_mean: if bn > 0 { bsum / bn as f64 } else { 0.25 },
        hce_total: hce_tot, hce_post_rev: hce_rev, respawn_triggers: ag.respawn_triggers(),
    }
}

fn encode_ball_obs(dx: i32, dy: i32, ret: [u8; 8], with_retina: bool) -> [u8; 12] {
    let mut o = [0u8; 12];
    o[0] = u8::from(dx < 0); o[1] = u8::from(dx > 0);
    o[2] = u8::from(dy < 0); o[3] = u8::from(dy > 0);
    if with_retina { o[4..12].copy_from_slice(&ret); }
    o
}

fn run_ext_pred(seed: u64, mode: Mode, with_retina: bool, arm: &str) -> ExtPredSeed {
    const TICKS: usize = 16_384;
    let mut ball = BouncingBallGrid::new(seed);
    let cfg = GraphConfig::new(12, 2, seed, mode)
        .with_ablations(GraphAblations { single_slot: true, single_fast_trace: true, ..Default::default() });
    let mut g = SparseGraph::new(cfg).unwrap();
    let mut buf = vec![0u8; ASYNC_LEN];
    ball.render(&mut buf);
    let (mut prev_dx, mut prev_dy) = (ball.vx, ball.vy);
    let init = encode_ball_obs(prev_dx, prev_dy, ball.local_retina_8(&buf), with_retina);
    g.reconnect(&init).unwrap();

    let (mut ov_ok, mut ov_n, mut b_ok, mut b_n, mut p_bok, mut s_ok, mut s_n) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    for t in 0..TICKS {
        if t > 0 && t % 128 == 0 {
            ball.teleport_fresh();
            ball.render(&mut buf);
            prev_dx = ball.vx; prev_dy = ball.vy;
            let op = encode_ball_obs(prev_dx, prev_dy, ball.local_retina_8(&buf), with_retina);
            g.reconnect(&op).unwrap();
            continue;
        }
        let (dx, dy, bounced) = ball.step_ball();
        ball.render(&mut buf);
        let obs = encode_ball_obs(dx, dy, ball.local_retina_8(&buf), with_retina);
        let out = g.step(Some(&obs), Some(0), 0.0, 0.0, true).unwrap();
        if t >= TICKS / 2 {
            let px = if out.predicted_probs[1] >= out.predicted_probs[0] { 1 } else { -1 };
            let py = if out.predicted_probs[3] >= out.predicted_probs[2] { 1 } else { -1 };
            let exact = u64::from(px == dx && py == dy);
            ov_ok += exact; ov_n += 1;
            if bounced {
                b_ok += exact; b_n += 1;
                p_bok += u64::from(prev_dx == dx && prev_dy == dy);
            } else {
                s_ok += exact; s_n += 1;
            }
        }
        prev_dx = dx; prev_dy = dy;
    }
    ExtPredSeed {
        seed, arm: arm.into(),
        overall_acc_2h: ov_ok as f64 / ov_n.max(1) as f64,
        bounce_n_2h: b_n,
        bounce_acc_2h: b_ok as f64 / b_n.max(1) as f64,
        persist_bounce_acc: p_bok as f64 / b_n.max(1) as f64,
        straight_acc_2h: s_ok as f64 / s_n.max(1) as f64,
    }
}

fn bench_tp(mode: Mode, label: &str) -> TpRow {
    const TICKS: usize = 16_384;
    let mut world = AsyncShapeGrid::new(ShapePair::BarPair, ActionMap::Identity, false, true, 3840);
    let mut cfg = CoreConfig::new(ASYNC_W, ASYNC_H, 4, 3840);
    cfg.base_hold = 1; cfg.graph_mode = mode; cfg.use_value_wave = false; cfg.use_ext_rollout = false;
    let mut ag = Agent::new(cfg).unwrap();
    let mut buf = vec![0u8; ASYNC_LEN];
    ag.reconnect(world.sensory_view(&mut buf)).unwrap();
    let (mut pa, mut u, mut e) = (None, 0.0f32, 0.0f32);
    let t0 = Instant::now();
    for _ in 0..TICKS {
        world.render_into(&mut buf);
        let (action, _) = ag.step(StepInput { frame: Some(SensoryInput::new(ASYNC_W, ASYNC_H, &buf)), prev_action: pa, utility: u, effort: e }, true).unwrap();
        let rec = world.step(action).unwrap();
        pa = Some(rec.accepted_key); u = rec.utility; e = rec.effort;
    }
    let dt = t0.elapsed().as_secs_f64();
    let tps = TICKS as f64 / dt.max(1e-9);
    TpRow { mode: label.into(), task: "async_saccade".into(), ticks: TICKS, ticks_per_sec: tps, us_per_tick: 1e6 / tps.max(1e-9) }
}

fn pmap<T: Sync, R: Send, F: Fn(&T) -> R + Sync>(items: &[T], threads: usize, f: F) -> Vec<R> {
    let n = items.len();
    if threads <= 1 || n <= 1 { return items.iter().map(f).collect(); }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: Vec<std::sync::Mutex<Option<R>>> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..threads.min(n) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n { break; }
                *out[i].lock().unwrap() = Some(f(&items[i]));
            });
        }
    });
    out.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage32 {
    ModeStage32 {
        mode: label.into(),
        bar_id_full: pmap(&SEEDS, th, |&s| run_async_cold("bar_id", "full", ShapePair::BarPair, ActionMap::Identity, false, true, true, s, mode, true)),
        bar_id_no_app: pmap(&SEEDS, th, |&s| run_async_cold("bar_id", "no_app", ShapePair::BarPair, ActionMap::Identity, false, true, false, s, mode, false)),
        bar_rot_full: pmap(&SEEDS, th, |&s| run_async_cold("bar_rot", "full", ShapePair::BarPair, ActionMap::Rotate90, false, true, true, s, mode, false)),
        tri_id_full: pmap(&SEEDS, th, |&s| run_async_cold("tri_id", "full", ShapePair::TriPair, ActionMap::Identity, false, true, true, s, mode, false)),
        tri_id_no_app: pmap(&SEEDS, th, |&s| run_async_cold("tri_id", "no_app", ShapePair::TriPair, ActionMap::Identity, false, true, false, s, mode, false)),
        valence_rev: pmap(&SEEDS, th, |&s| run_reversal(s, mode)),
        saccade_full: pmap(&SEEDS, th, |&s| run_async_cold("saccade", "full", ShapePair::BarPair, ActionMap::Identity, true, true, true, s, mode, false)),
        saccade_no_mc: pmap(&SEEDS, th, |&s| run_async_cold("saccade", "no_mc", ShapePair::BarPair, ActionMap::Identity, true, false, true, s, mode, false)),
        ext_pred_full: pmap(&SEEDS, th, |&s| run_ext_pred(s, mode, true, "full")),
        ext_pred_no_ret: pmap(&SEEDS, th, |&s| run_ext_pred(s, mode, false, "no_retina")),
    }
}

fn eval_gates(mc: &[MotionCompSeed], m: &ModeStage32) -> Vec<GateRow> {
    let mut g = Vec::new();
    let mc_ok = mc.iter().filter(|x| x.reduction >= 0.80 && x.shift_acc >= 0.95).count();
    g.push(GateRow {
        id: "S32_motion_comp".into(), pass: mc_ok == 12,
        detail: format!("{mc_ok}/12 (need 12/12); shift_acc={:.4} red={:.4} (raw={:.0} -> res={:.0})",
            mean(mc.iter().map(|x| x.shift_acc)), mean(mc.iter().map(|x| x.reduction)),
            mean(mc.iter().map(|x| x.raw_sum as f64)), mean(mc.iter().map(|x| x.res_sum as f64))),
    });
    let bi_ok = m.bar_id_full.iter().filter(|x| x.prec_2h >= 0.85 && x.net_2h >= 15 && x.respawn_triggers == 0).count();
    let (bi_p, bi_na) = (mean(m.bar_id_full.iter().map(|x| x.prec_2h)), mean(m.bar_id_no_app.iter().map(|x| x.prec_2h)));
    g.push(GateRow {
        id: "S32_async_bar_id".into(), pass: bi_ok >= 10 && bi_p > bi_na + 0.20,
        detail: format!("{bi_ok}/12 (need >=10); prec={bi_p:.4} net={:+.1} brier={:.4} hce={:.1} vs no_app={bi_na:.4} (net={:+.1}) respawn=0",
            mean(m.bar_id_full.iter().map(|x| x.net_2h as f64)), mean(m.bar_id_full.iter().map(|x| x.brier_2h)),
            mean(m.bar_id_full.iter().map(|x| x.high_conf_errors as f64)), mean(m.bar_id_no_app.iter().map(|x| x.net_2h as f64))),
    });
    let br_ok = m.bar_rot_full.iter().filter(|x| x.prec_2h >= 0.85 && x.net_2h >= 15).count();
    g.push(GateRow {
        id: "S32_async_bar_rot".into(), pass: br_ok >= 10,
        detail: format!("{br_ok}/12 (need >=10); prec={:.4} net={:+.1} brier={:.4}",
            mean(m.bar_rot_full.iter().map(|x| x.prec_2h)), mean(m.bar_rot_full.iter().map(|x| x.net_2h as f64)),
            mean(m.bar_rot_full.iter().map(|x| x.brier_2h))),
    });
    let ti_ok = m.tri_id_full.iter().filter(|x| x.prec_2h >= 0.85 && x.net_2h >= 15).count();
    g.push(GateRow {
        id: "S32_async_tri_id".into(), pass: ti_ok >= 10,
        detail: format!("{ti_ok}/12 (need >=10); prec={:.4} net={:+.1} brier={:.4} vs no_app={:.4}",
            mean(m.tri_id_full.iter().map(|x| x.prec_2h)), mean(m.tri_id_full.iter().map(|x| x.net_2h as f64)),
            mean(m.tri_id_full.iter().map(|x| x.brier_2h)), mean(m.tri_id_no_app.iter().map(|x| x.prec_2h))),
    });
    let rv_ok = m.valence_rev.iter().filter(|x| x.prec_a1 >= 0.80 && x.prec_b >= 0.80 && x.prec_a2 >= 0.80).count();
    g.push(GateRow {
        id: "S32_valence_rev".into(), pass: rv_ok >= 10,
        detail: format!("{rv_ok}/12 (need >=10); A1={:.4} B={:.4} A2={:.4} net=[{:+.1},{:+.1},{:+.1}] brier={:.4} hce_rev={:.1}",
            mean(m.valence_rev.iter().map(|x| x.prec_a1)), mean(m.valence_rev.iter().map(|x| x.prec_b)),
            mean(m.valence_rev.iter().map(|x| x.prec_a2)),
            mean(m.valence_rev.iter().map(|x| x.net_a1 as f64)), mean(m.valence_rev.iter().map(|x| x.net_b as f64)),
            mean(m.valence_rev.iter().map(|x| x.net_a2 as f64)), mean(m.valence_rev.iter().map(|x| x.brier_2h_mean)),
            mean(m.valence_rev.iter().map(|x| x.hce_post_rev as f64))),
    });
    let sc_ok = m.saccade_full.iter().filter(|x| x.prec_2h >= 0.80).count();
    let (sc_p, sc_nm) = (mean(m.saccade_full.iter().map(|x| x.prec_2h)), mean(m.saccade_no_mc.iter().map(|x| x.prec_2h)));
    g.push(GateRow {
        id: "S32_saccade_closed".into(), pass: sc_ok >= 10 && sc_p > sc_nm,
        detail: format!("{sc_ok}/12 (need >=10); prec={sc_p:.4} net={:+.1} vs no_mc={sc_nm:.4} (net={:+.1})",
            mean(m.saccade_full.iter().map(|x| x.net_2h as f64)), mean(m.saccade_no_mc.iter().map(|x| x.net_2h as f64))),
    });
    let ep_ok = m.ext_pred_full.iter().filter(|x| x.bounce_acc_2h >= 0.75).count();
    let (ep_b, ep_nr) = (mean(m.ext_pred_full.iter().map(|x| x.bounce_acc_2h)), mean(m.ext_pred_no_ret.iter().map(|x| x.bounce_acc_2h)));
    g.push(GateRow {
        id: "S32_ext_pred".into(), pass: ep_ok >= 10 && ep_b > ep_nr + 0.30,
        detail: format!("{ep_ok}/12 (need >=10); bounce={ep_b:.4} straight={:.4} overall={:.4} vs persist={:.4} no_ret={ep_nr:.4}",
            mean(m.ext_pred_full.iter().map(|x| x.straight_acc_2h)), mean(m.ext_pred_full.iter().map(|x| x.overall_acc_2h)),
            mean(m.ext_pred_full.iter().map(|x| x.persist_bounce_acc))),
    });
    let ro_ok = m.bar_id_full.iter().filter(|x| x.ro_ok && x.ckpt_ok && x.respawn_triggers == 0).count();
    g.push(GateRow { id: "S32_ro_ckpt".into(), pass: ro_ok == 12, detail: format!("ro_ckpt_zero_respawn={ro_ok}/12") });
    g
}

pub fn run_stage32(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let mc = pmap(&SEEDS, threads, |&s| run_mc_probe(s));
    let sb = run_mode(Mode::SpikingBinary, "SpikingBinary", threads);
    let ss = run_mode(Mode::SparseScalar, "SparseScalar", threads);
    let tp = vec![bench_tp(Mode::SpikingBinary, "SpikingBinary"), bench_tp(Mode::SparseScalar, "SparseScalar")];
    let report = Stage32Report {
        prereg_version: "stage3-2-frozen-ed12fa8",
        seeds: SEEDS.to_vec(),
        elapsed_sec: t0.elapsed().as_secs_f64(),
        gates_spiking_binary: eval_gates(&mc, &sb),
        gates_sparse_scalar_ref: eval_gates(&mc, &ss),
        motion_comp_probe: mc,
        spiking_binary: sb,
        sparse_scalar_ref: ss,
        throughput_single_core: tp,
    };
    println!("=== Stage 3.2 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary:");
    for g in &report.gates_spiking_binary { println!("  {:<20} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("[REFERENCE ONLY] Mode::SparseScalar:");
    for g in &report.gates_sparse_scalar_ref { println!("  {:<20} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core { println!("  {:<14} {:<14} {:>9.0} ticks/s ({:.2} us/tick)", r.mode, r.task, r.ticks_per_sec, r.us_per_tick); }
    if let Some(path) = out_path {
        if let Some(p) = std::path::Path::new(path).parent() && !p.as_os_str().is_empty() { std::fs::create_dir_all(p).map_err(|e| e.to_string())?; }
        std::fs::write(path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        println!("WROTE {path}");
    }
    Ok(())
}
