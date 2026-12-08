//! Stage 2 frozen cross-environment closed-loop benchmarks (`arcade` 4 courts + `grid` 2D probe).
//!
//! Uses the exact same `Agent` (`sensory_2d` isotropic visual prior + UNMODIFIED Stage 1 v5
//! `SparseGraph`) across every environment, on 12 fresh unseen seeds `2840..=2851`.

use crate::env::arcade::{ArcadeWorld, CourtKind};
use crate::env::grid::{ActionMap, GridLayout, GridProbe};
use crate::env::{Environment, RETINA_LEN};
use isla_core::{Ablation, Agent, ContextState, CoreConfig, StepInput};
use serde::Serialize;
use std::collections::BTreeMap;
use std::time::Instant;

const SEEDS: [u64; 12] = [3340, 3341, 3342, 3343, 3344, 3345, 3346, 3347, 3348, 3349, 3350, 3351];
const ARCADE_HOLD: u8 = 6;
const GRID_HOLD: u8 = 1;

#[derive(Serialize)]
pub struct Stage2Report {
    pub prereg_version: &'static str,
    pub seeds: Vec<u64>,
    pub elapsed_sec: f64,
    pub s2a_arcade_cold: BTreeMap<String, Vec<ArcadeColdSeed>>,
    pub s2b_arcade_polarity: BTreeMap<String, Vec<SwitchEnvSeed>>,
    pub s2c_grid_cold: BTreeMap<String, Vec<GridColdSeed>>,
    pub s2d_grid_rotate: BTreeMap<String, Vec<SwitchEnvSeed>>,
    pub throughput_single_core: Vec<EnvThroughput>,
    pub gates: Vec<GateRow>,
}

#[derive(Serialize)]
pub struct GateRow { pub id: String, pub pass: bool, pub detail: String }

#[derive(Clone, Serialize)]
pub struct ArcadeColdSeed {
    pub seed: u64,
    pub court: String,
    pub arm: String,
    pub first_half_pos: u64,
    pub first_half_neg: u64,
    pub second_half_pos: u64,
    pub second_half_neg: u64,
    pub first_half_rate: f64,
    pub second_half_rate: f64,
    pub tiles_removed: u64,
    pub self_found_frac: f64,
    pub graph_events: u64,
    pub num_slots: usize,
}

#[derive(Clone, Serialize)]
pub struct GridColdSeed {
    pub seed: u64,
    pub layout: String,
    pub action_map: String,
    pub arm: String,
    pub second_half_pos: u64,
    pub second_half_neg: u64,
    pub second_half_net: i64,
    pub second_half_precision: f64,
    pub total_pos: u64,
    pub total_neg: u64,
    pub self_found_frac: f64,
    pub graph_events: u64,
    pub num_slots: usize,
}

#[derive(Clone, Serialize)]
pub struct SwitchEnvSeed {
    pub seed: u64,
    pub arm: String,
    pub num_slots: usize,
    pub dom_a: Option<u16>,
    pub dom_b: Option<u16>,
    pub differentiated: bool,
    pub seg_a1_2h_metric: f64,
    pub seg_b_2h_metric: f64,
    pub seg_a2_2h_metric: f64,
    pub seg_b_ct_scored: f64,
    pub seg_a2_2h_ct: f64,
    pub sustained_recovery_latency: Option<usize>,
    pub wrong_slot_jumps: usize,
    pub unknown_transitions: usize,
    pub old_slot_a_zero_write: bool,
    pub graph_events: u64,
}

#[derive(Clone, Serialize)]
pub struct EnvThroughput {
    pub env: String,
    pub ticks: usize,
    pub elapsed_sec: f64,
    pub ticks_per_sec: f64,
    pub us_per_tick: f64,
    pub graph_events: u64,
    pub mean_edge_visits: f64,
}

fn rate(p: u64, n: u64) -> f64 { if p + n == 0 { 0.0 } else { p as f64 / (p + n) as f64 } }

fn confirmed_slot(ctx: ContextState) -> Option<u16> {
    match ctx {
        ContextState::ProvisionalInitial => Some(0),
        ContextState::Confirmed(m) | ContextState::Provisional(m) => Some(m),
        ContextState::Unknown => None,
    }
}

fn dominant_slot(counts: &BTreeMap<u16, usize>) -> Option<u16> {
    let (mut best, mut tie) = (None::<(u16, usize)>, false);
    for (&s, &c) in counts {
        if c == 0 { continue; }
        match best {
            None => best = Some((s, c)),
            Some((_, bc)) if c > bc => { best = Some((s, c)); tie = false; }
            Some((_, bc)) if c == bc => tie = true,
            _ => {}
        }
    }
    if tie { None } else { best.map(|(s, _)| s) }
}

fn run_arcade_cold(kind: CourtKind, seed: u64, arm: &str, ablation: Ablation) -> ArcadeColdSeed {
    const TICKS: usize = 16_384;
    let mut world = ArcadeWorld::new(kind, true, seed);
    let mut cfg = CoreConfig::new(world.width(), world.height(), world.num_actions(), seed);
    cfg.base_hold = ARCADE_HOLD;
    cfg.ablation = ablation;
    let mut agent = Agent::new(cfg).unwrap();
    let mut buf = vec![0u8; RETINA_LEN];
    agent.reconnect(world.sensory_view(&mut buf)).unwrap();

    let (mut pa, mut u, mut e) = (None, 0.0f32, 0.0f32);
    let (mut p1, mut n1, mut p2, mut n2, mut tiles, mut sf) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    for t in 0..TICKS {
        let frame = world.sensory_view(&mut buf);
        let (act, _) = agent.step(StepInput { frame: Some(frame), prev_action: pa, utility: u, effort: e }, true).unwrap();
        if agent.self_found() { sf += 1; }
        let rec = world.step(act).unwrap();
        pa = Some(rec.accepted_key); u = rec.utility; e = rec.effort;
        if t < TICKS / 2 {
            p1 += u64::from(rec.meta.positive_event); n1 += u64::from(rec.meta.negative_event);
        } else {
            p2 += u64::from(rec.meta.positive_event); n2 += u64::from(rec.meta.negative_event);
        }
        tiles += u64::from(rec.meta.tile_removed);
    }
    ArcadeColdSeed {
        seed, court: kind.label().into(), arm: arm.into(),
        first_half_pos: p1, first_half_neg: n1, second_half_pos: p2, second_half_neg: n2,
        first_half_rate: rate(p1, n1), second_half_rate: rate(p2, n2),
        tiles_removed: tiles, self_found_frac: sf as f64 / TICKS as f64,
        graph_events: agent.graph_events(), num_slots: agent.graph().num_slots(),
    }
}

fn map_label(m: ActionMap) -> &'static str {
    match m { ActionMap::Identity => "id", ActionMap::Rotate90 => "rot90", ActionMap::Reverse180 => "rev180" }
}

fn run_grid_cold(layout: GridLayout, map: ActionMap, seed: u64, arm: &str, ablation: Ablation, valence_respawn: bool) -> GridColdSeed {
    const TICKS: usize = 4_096;
    let mut world = GridProbe::new(layout, seed);
    world.set_action_map(map);
    let mut cfg = CoreConfig::new(world.width(), world.height(), world.num_actions(), seed);
    cfg.base_hold = GRID_HOLD;
    cfg.ablation = ablation;
    cfg.valence_respawn = valence_respawn;
    cfg.use_appearance = false;
    let mut agent = Agent::new(cfg).unwrap();
    let mut buf = vec![0u8; RETINA_LEN];
    agent.reconnect(world.sensory_view(&mut buf)).unwrap();

    let (mut pa, mut u, mut e) = (None, 0.0f32, 0.0f32);
    let (mut tp, mut tn, mut p2, mut n2, mut sf) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for t in 0..TICKS {
        let frame = world.sensory_view(&mut buf);
        let (act, _) = agent.step(StepInput { frame: Some(frame), prev_action: pa, utility: u, effort: e }, true).unwrap();
        if agent.self_found() { sf += 1; }
        let rec = world.step(act).unwrap();
        pa = Some(rec.accepted_key); u = rec.utility; e = rec.effort;
        let dp = u64::from(rec.meta.positive_event);
        let dn = u64::from(rec.meta.negative_event);
        tp += dp; tn += dn;
        if t >= TICKS / 2 { p2 += dp; n2 += dn; }
    }
    GridColdSeed {
        seed, layout: layout.label().into(), action_map: map_label(map).into(), arm: arm.into(),
        second_half_pos: p2, second_half_neg: n2, second_half_net: p2 as i64 - n2 as i64,
        second_half_precision: rate(p2, n2), total_pos: tp, total_neg: tn,
        self_found_frac: sf as f64 / TICKS as f64, graph_events: agent.graph_events(), num_slots: agent.graph().num_slots(),
    }
}

fn run_switch<E: Environment>(
    mut world: E,
    seg_len: usize,
    hold: u8,
    seed: u64,
    arm: &str,
    ablation: Ablation,
    single_slot: bool,
    is_rate: bool,
    mut set_regime_b: impl FnMut(&mut E, bool),
) -> SwitchEnvSeed {
    let mut cfg = CoreConfig::new(world.width(), world.height(), world.num_actions(), seed);
    cfg.base_hold = hold;
    cfg.ablation = ablation;
    cfg.single_slot = single_slot;
    if !is_rate { cfg.valence_respawn = true; cfg.use_appearance = false; }
    let mut agent = Agent::new(cfg).unwrap();
    let mut buf = vec![0u8; RETINA_LEN];
    agent.reconnect(world.sensory_view(&mut buf)).unwrap();

    let (mut pa, mut u, mut e) = (None, 0.0f32, 0.0f32);
    let (mut s1, mut s2) = (BTreeMap::new(), BTreeMap::new());
    let (mut s2_hist, mut s3_hist) = (Vec::with_capacity(seg_len), Vec::with_capacity(seg_len));
    let (mut seg_p, mut seg_n) = ([0u64; 3], [0u64; 3]);
    let (mut dom_a_snap, mut zero_write, mut prev_settled) = (None::<u16>, true, 0u64);

    for t in 0..(3 * seg_len) {
        let (seg, off) = (t / seg_len, t % seg_len);
        if seg == 1 && off == 0 {
            dom_a_snap = dominant_slot(&s1);
            set_regime_b(&mut world, true);
        } else if seg == 2 && off == 0 {
            set_regime_b(&mut world, false);
        }

        let away = if seg == 1 {
            dom_a_snap.filter(|&da| agent.graph().is_paused() || confirmed_slot(agent.context()) != Some(da)).map(usize::from)
        } else { None };
        let before = away.map(|s| (agent.graph().slot_write_count(s).unwrap_or(0), agent.graph().slot_weights_bytes(s).unwrap_or_default()));

        let frame = world.sensory_view(&mut buf);
        let (act, st) = agent.step(StepInput { frame: Some(frame), prev_action: pa, utility: u, effort: e }, true).unwrap();
        let cur_settled = agent.graph().settled_blocks();
        let settled_now = cur_settled > prev_settled;
        prev_settled = cur_settled;

        if let (Some(s), Some((w0, b0))) = (away, before)
            && (agent.graph().slot_write_count(s).unwrap_or(0) != w0
                || agent.graph().slot_weights_bytes(s).unwrap_or_default() != b0)
        {
            zero_write = false;
        }

        match seg {
            0 => { if let Some(s) = confirmed_slot(st.context) { *s1.entry(s).or_insert(0) += 1; } }
            1 => { if let Some(s) = confirmed_slot(st.context) { *s2.entry(s).or_insert(0) += 1; } s2_hist.push(st.context); }
            2 => s3_hist.push((off, st.context, settled_now)),
            _ => unreachable!(),
        }

        let rec = world.step(act).unwrap();
        pa = Some(rec.accepted_key); u = rec.utility; e = rec.effort;
        if off >= seg_len / 2 {
            seg_p[seg] += u64::from(rec.meta.positive_event);
            seg_n[seg] += u64::from(rec.meta.negative_event);
        }
    }

    let (dom_a, dom_b) = (dom_a_snap.or_else(|| dominant_slot(&s1)), dominant_slot(&s2));
    let diff = matches!((dom_a, dom_b), (Some(a), Some(b)) if a != b);
    let b_ok = s2_hist.iter().filter(|&&c| confirmed_slot(c) == dom_b && dom_b.is_some()).count();
    let b_ct = if diff { b_ok as f64 / s2_hist.len().max(1) as f64 } else { 0.0 };

    let (mut a2h_ok, mut a2h_tot, mut consec, mut first_off, mut lat, mut jumps, mut utr) = (0, 0, 0, None, None, 0, 0);
    let mut pctx = s2_hist.last().copied();
    for &(off, ctx, settled) in &s3_hist {
        if let Some(pc) = pctx {
            match (pc, ctx) {
                (ContextState::Confirmed(i), ContextState::Confirmed(j)) if i != j && Some(j) != dom_a => jumps += 1,
                (p, ContextState::Unknown) if p != ContextState::Unknown => utr += 1,
                _ => {}
            }
        }
        pctx = Some(ctx);
        if off >= seg_len / 2 {
            a2h_tot += 1;
            if confirmed_slot(ctx) == dom_a && dom_a.is_some() { a2h_ok += 1; }
        }
        if settled && lat.is_none() {
            if confirmed_slot(ctx) == dom_a && dom_a.is_some() {
                if consec == 0 { first_off = Some(off); }
                consec += 1;
                if consec >= 2 { lat = first_off; }
            } else { consec = 0; first_off = None; }
        }
    }
    let metric = |i: usize| if is_rate { rate(seg_p[i], seg_n[i]) } else { seg_p[i] as f64 - seg_n[i] as f64 };
    SwitchEnvSeed {
        seed, arm: arm.into(), num_slots: agent.graph().num_slots(), dom_a, dom_b, differentiated: diff,
        seg_a1_2h_metric: metric(0), seg_b_2h_metric: metric(1), seg_a2_2h_metric: metric(2),
        seg_b_ct_scored: b_ct, seg_a2_2h_ct: a2h_ok as f64 / a2h_tot.max(1) as f64,
        sustained_recovery_latency: lat, wrong_slot_jumps: jumps, unknown_transitions: utr,
        old_slot_a_zero_write: zero_write, graph_events: agent.graph_events(),
    }
}

fn bench_one<E: Environment>(mut world: E, hold: u8, ticks: usize) -> EnvThroughput {
    let mut cfg = CoreConfig::new(world.width(), world.height(), world.num_actions(), 3340);
    cfg.base_hold = hold;
    let mut agent = Agent::new(cfg).unwrap();
    let mut buf = vec![0u8; RETINA_LEN];
    agent.reconnect(world.sensory_view(&mut buf)).unwrap();
    let (mut pa, mut u, mut e, mut ev) = (None, 0.0f32, 0.0f32, 0u64);
    let t0 = Instant::now();
    for _ in 0..ticks {
        let frame = world.sensory_view(&mut buf);
        let (act, st) = agent.step(StepInput { frame: Some(frame), prev_action: pa, utility: u, effort: e }, true).unwrap();
        ev += u64::from(st.edge_visits);
        let rec = world.step(act).unwrap();
        pa = Some(rec.accepted_key); u = rec.utility; e = rec.effort;
    }
    let dt = t0.elapsed().as_secs_f64();
    let tps = ticks as f64 / dt.max(1e-9);
    EnvThroughput {
        env: world.name().into(), ticks, elapsed_sec: dt, ticks_per_sec: tps,
        us_per_tick: 1e6 / tps.max(1e-9), graph_events: agent.graph_events(),
        mean_edge_visits: ev as f64 / ticks as f64,
    }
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

fn mean(it: impl Iterator<Item = f64>) -> f64 {
    let v: Vec<f64> = it.collect();
    if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 }
}

pub fn run_stage2(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();

    let mut s2a = BTreeMap::new();
    for kind in CourtKind::ALL {
        for (arm, abl) in [("full", Ablation::Full), ("local_only", Ablation::LocalOnly)] {
            s2a.insert(format!("{}_{arm}", kind.label()), pmap(&SEEDS, threads, |&s| run_arcade_cold(kind, s, arm, abl)));
        }
    }

    let mut s2b = BTreeMap::new();
    for (arm, abl, ss) in [("full", Ablation::Full, false), ("single_slot", Ablation::Full, true), ("local_only", Ablation::LocalOnly, false)] {
        s2b.insert(arm.into(), pmap(&SEEDS, threads, |&s| {
            run_switch(ArcadeWorld::new(CourtKind::WallSide, true, s), 8_192, ARCADE_HOLD, s, arm, abl, ss, true, |w, b| w.set_reversed(b))
        }));
    }

    let mut s2c = BTreeMap::new();
    for layout in [GridLayout::PillarsA, GridLayout::BarB] {
        for map in [ActionMap::Identity, ActionMap::Rotate90, ActionMap::Reverse180] {
            for (arm, abl, vr) in [("full", Ablation::Full, true), ("no_valence_respawn", Ablation::Full, false), ("local_only", Ablation::LocalOnly, true)] {
                let key = format!("{}_{}_{arm}", layout.label(), map_label(map));
                s2c.insert(key, pmap(&SEEDS, threads, |&s| run_grid_cold(layout, map, s, arm, abl, vr)));
            }
        }
    }

    let mut s2d = BTreeMap::new();
    for (arm, abl, ss) in [("full", Ablation::Full, false), ("single_slot", Ablation::Full, true), ("local_only", Ablation::LocalOnly, false)] {
        s2d.insert(arm.into(), pmap(&SEEDS, threads, |&s| {
            run_switch(GridProbe::new(GridLayout::PillarsA, s), 2_048, GRID_HOLD, s, arm, abl, ss, false, |w, b| {
                w.set_action_map(if b { ActionMap::Rotate90 } else { ActionMap::Identity });
            })
        }));
    }

    let throughput = vec![
        bench_one(ArcadeWorld::new(CourtKind::WallSide, true, 3340), ARCADE_HOLD, 32_768),
        bench_one(ArcadeWorld::new(CourtKind::BricksSide, true, 3340), ARCADE_HOLD, 32_768),
        bench_one(GridProbe::new(GridLayout::PillarsA, 3340), GRID_HOLD, 16_384),
    ];

    let mut gates = Vec::new();
    for kind in CourtKind::ALL {
        let full = &s2a[&format!("{}_full", kind.label())];
        let rand = &s2a[&format!("{}_local_only", kind.label())];
        let (mf, mr) = (mean(full.iter().map(|x| x.second_half_rate)), mean(rand.iter().map(|x| x.second_half_rate)));
        let floor = if matches!(kind, CourtKind::WallSide | CourtKind::WallBottom) { 0.55 } else { 0.50 };
        gates.push(GateRow {
            id: format!("S2A_{}", kind.label()),
            pass: mf >= floor && (mf - mr) >= 0.25,
            detail: format!("2h={mf:.4} (1h={:.4}) vs rand={mr:.4} (diff={:+.4}, need >={floor:.2} & +0.25) sf={:.3} bricks={:.1} gev={:.0} sl<={}",
                mean(full.iter().map(|x| x.first_half_rate)), mf - mr,
                mean(full.iter().map(|x| x.self_found_frac)), mean(full.iter().map(|x| x.tiles_removed as f64)),
                mean(full.iter().map(|x| x.graph_events as f64)), full.iter().map(|x| x.num_slots).max().unwrap_or(0)),
        });
    }
    {
        let f = &s2b["full"];
        let r = &s2b["local_only"];
        let ss = &s2b["single_slot"];
        let (ma1, mb, ma2) = (mean(f.iter().map(|x| x.seg_a1_2h_metric)), mean(f.iter().map(|x| x.seg_b_2h_metric)), mean(f.iter().map(|x| x.seg_a2_2h_metric)));
        let mrb = mean(r.iter().map(|x| x.seg_b_2h_metric));
        let zw = f.iter().filter(|x| x.old_slot_a_zero_write).count();
        let df = f.iter().filter(|x| x.differentiated).count();
        gates.push(GateRow {
            id: "S2B_arcade_polarity".into(),
            pass: (mb - mrb) >= 0.20 && ma2 >= 0.55 && zw == 12,
            detail: format!("A1={ma1:.3} B={mb:.3} (rand={mrb:.3}, diff={:+.3}) A2={ma2:.3} ss_B={:.3} ss_A2={:.3} diff_slots={df}/12 zw={zw}/12 a2_ct={:.3} gev={:.0}",
                mb - mrb, mean(ss.iter().map(|x| x.seg_b_2h_metric)), mean(ss.iter().map(|x| x.seg_a2_2h_metric)),
                mean(f.iter().map(|x| x.seg_a2_2h_ct)), mean(f.iter().map(|x| x.graph_events as f64))),
        });
    }
    for layout in [GridLayout::PillarsA, GridLayout::BarB] {
        for map in [ActionMap::Identity, ActionMap::Rotate90, ActionMap::Reverse180] {
            let pfx = format!("{}_{}", layout.label(), map_label(map));
            let f = &s2c[&format!("{pfx}_full")];
            let nv = &s2c[&format!("{pfx}_no_valence_respawn")];
            let r = &s2c[&format!("{pfx}_local_only")];
            let (mp, mn) = (mean(f.iter().map(|x| x.second_half_precision)), mean(f.iter().map(|x| x.second_half_net as f64)));
            gates.push(GateRow {
                id: format!("S2C_{pfx}"),
                pass: mp >= 0.70 && mn >= 15.0,
                detail: format!("prec={mp:.4} net={mn:+.1} (no_respawn prec={:.4} net={:+.1}; rand net={:+.1}) sf={:.3} gev={:.0}",
                    mean(nv.iter().map(|x| x.second_half_precision)), mean(nv.iter().map(|x| x.second_half_net as f64)),
                    mean(r.iter().map(|x| x.second_half_net as f64)), mean(f.iter().map(|x| x.self_found_frac)),
                    mean(f.iter().map(|x| x.graph_events as f64))),
            });
        }
    }
    {
        let f = &s2d["full"];
        let ss = &s2d["single_slot"];
        let df = f.iter().filter(|x| x.differentiated).count();
        let rec_ok = f.iter().filter(|x| x.differentiated && x.seg_a2_2h_ct >= 0.75 && x.old_slot_a_zero_write).count();
        let zw = f.iter().filter(|x| x.old_slot_a_zero_write).count();
        let (n1, n2, n3) = (mean(f.iter().map(|x| x.seg_a1_2h_metric)), mean(f.iter().map(|x| x.seg_b_2h_metric)), mean(f.iter().map(|x| x.seg_a2_2h_metric)));
        gates.push(GateRow {
            id: "S2D_grid_rotate".into(),
            pass: df >= 10 && rec_ok >= 10 && zw == 12 && n1 > 5.0 && n2 > 5.0 && n3 > 5.0,
            detail: format!("diff={df}/12 rec_ok={rec_ok}/12 zw={zw}/12 b_ct={:.3} a2_ct={:.3} net=[{n1:+.1}, {n2:+.1}, {n3:+.1}] (ss=[{:.1},{:.1},{:.1}]) jumps<={}",
                mean(f.iter().map(|x| x.seg_b_ct_scored)), mean(f.iter().map(|x| x.seg_a2_2h_ct)),
                mean(ss.iter().map(|x| x.seg_a1_2h_metric)), mean(ss.iter().map(|x| x.seg_b_2h_metric)), mean(ss.iter().map(|x| x.seg_a2_2h_metric)),
                f.iter().map(|x| x.wrong_slot_jumps).max().unwrap_or(0)),
        });
    }

    let report = Stage2Report {
        prereg_version: "stage2-v6-joint-frozen-75da00e",
        seeds: SEEDS.to_vec(),
        elapsed_sec: t0.elapsed().as_secs_f64(),
        s2a_arcade_cold: s2a, s2b_arcade_polarity: s2b, s2c_grid_cold: s2c, s2d_grid_rotate: s2d,
        throughput_single_core: throughput, gates,
    };

    println!("=== Stage 2 v6 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    for g in &report.gates { println!("  {:<26} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core {
        println!("  {:<16} {:>9.0} ticks/s ({:.2} us/tick) graph_events={} mean_edge_visits={:.1}",
            r.env, r.ticks_per_sec, r.us_per_tick, r.graph_events, r.mean_edge_visits);
    }
    if let Some(path) = out_path {
        if let Some(p) = std::path::Path::new(path).parent() && !p.as_os_str().is_empty() {
            std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
        std::fs::write(path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        println!("WROTE {path}");
    }
    Ok(())
}
