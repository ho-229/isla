//! Stage 1 v2 frozen bare-graph crucibles (G1–G4), paired ablations, and single-core throughput.
//!
//! Seeds are strictly the 12 pre-registered unseen seeds `2440..=2451`.
//! `Mode::SpikingBinary` (primary line) and `Mode::SparseScalar` (reference) are reported separately.

use isla_core::ContextState;
use isla_core::graph::{GraphAblations, GraphConfig, Mode, SparseGraph};
use serde::Serialize;
use std::collections::BTreeMap;
use std::time::Instant;

const SEEDS: [u64; 12] = [2440, 2441, 2442, 2443, 2444, 2445, 2446, 2447, 2448, 2449, 2450, 2451];

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64, salt: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(salt))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn bit(&mut self) -> u8 {
        (self.next_u64() & 1) as u8
    }

    fn usize_below(&mut self, n: usize) -> usize {
        (self.next_u64() % (n as u64)) as usize
    }
}

#[derive(Serialize)]
pub struct Stage1Report {
    pub prereg_version: &'static str,
    pub seeds: Vec<u64>,
    pub elapsed_sec: f64,
    pub spiking_binary: ModeReport,
    pub sparse_scalar_ref: ModeReport,
    pub throughput_single_core: Vec<ThroughputRow>,
    pub gates_spiking_binary: Vec<GateRow>,
    pub gates_sparse_scalar_ref: Vec<GateRow>,
}

#[derive(Serialize)]
pub struct GateRow {
    pub id: String,
    pub pass: bool,
    pub detail: String,
}

#[derive(Serialize)]
pub struct ModeReport {
    pub mode: &'static str,
    pub g1: BTreeMap<String, Vec<G1Seed>>,
    pub g2: BTreeMap<String, Vec<G2Seed>>,
    pub g3: BTreeMap<String, Vec<G3Seed>>,
    pub g4: BTreeMap<String, Vec<G4Seed>>,
}

#[derive(Clone, Serialize)]
pub struct G1Seed {
    pub seed: u64,
    pub acc: f64,
    pub brier: f64,
    pub num_slots: usize,
    pub mean_spikes: f64,
    pub mean_train_flips: f64,
    pub skill_gate_y: f32,
    pub max_skill_gate_noise: f32,
}

#[derive(Clone, Serialize)]
pub struct G2Seed {
    pub seed: u64,
    pub delay: usize,
    pub acc: f64,
    pub brier: f64,
    pub num_slots: usize,
    pub mean_probe_flips: f64,
    pub skill_gate_y: f32,
}

#[derive(Clone, Serialize)]
pub struct G3Seed {
    pub seed: u64,
    pub depth: usize,
    pub acc_initial: f64,
    pub acc_reversed: f64,
    pub sensory_forecast_exact_match: bool,
    pub step1_bit_acc: f64,
    pub num_slots: usize,
}

#[derive(Clone, Serialize)]
pub struct G4Seed {
    pub seed: u64,
    pub variant: &'static str,
    pub num_slots: usize,
    pub dom_a: Option<u16>,
    pub dom_b: Option<u16>,
    pub differentiated: bool,
    pub seg_b_ct_raw: f64,
    pub seg_b_ct_scored: f64,
    pub seg_b_counts: [usize; 3], // [C, E, U]
    pub seg_a2_ct_all: f64,
    pub seg_a2_ct_second_half: f64,
    pub seg_a2_second_half_acc_confirmed: f64,
    pub seg_a2_counts: [usize; 3],
    pub seg_a2_second_half_counts: [usize; 3],
    pub sustained_recovery_latency: Option<usize>,
    pub wrong_slot_jumps: usize,
    pub unknown_transitions: usize,
    pub old_slot_a_writes_while_away: u64,
    pub old_slot_a_bytes_changed_while_away: bool,
    pub pre_recovery_a_frozen_acc: f64,
    pub pre_recovery_a_slot_acc: f64,
    pub false_split: bool,
}

#[derive(Clone, Serialize)]
pub struct ThroughputRow {
    pub mode: &'static str,
    pub task: &'static str,
    pub ticks: usize,
    pub elapsed_sec: f64,
    pub ticks_per_sec: f64,
    pub us_per_tick: f64,
    pub mean_spikes_per_tick: f64,
    pub mean_edge_visits_per_tick: f64,
}

fn run_g1_seed(seed: u64, mode: Mode, abl: GraphAblations) -> G1Seed {
    const D: usize = 9;
    const TRAIN: usize = 4_096;
    const EVAL: usize = 1_024;

    let cfg = GraphConfig::new(D, 2, seed, mode).with_ablations(abl);
    let mut g = SparseGraph::new(cfg).expect("valid g1 config");
    let mut rng = Rng::new(seed, 0x1111);

    let mut obs = [0u8; D];
    for b in obs.iter_mut().take(8) {
        *b = rng.bit();
    }
    obs[8] = 0;
    g.reconnect(&obs).expect("reconnect");
    let mut prev_x1 = obs[0];
    let mut prev_x2 = obs[1];
    let mut prev_g = obs[2];
    let mut prev_a = u16::from(rng.bit());

    let mut correct = 0usize;
    let mut brier_sum = 0.0f64;
    let mut spike_sum = 0u64;
    let mut train_flip_sum = 0u64;

    for t in 0..(TRAIN + EVAL) {
        let learn = t < TRAIN;
        let y = (prev_x1 ^ prev_x2) ^ (prev_g & (prev_a as u8));
        for b in obs.iter_mut().take(8) {
            *b = rng.bit();
        }
        obs[8] = y;
        let out = g.step(Some(&obs), Some(prev_a), 0.0, 0.0, learn).expect("step");
        if learn {
            train_flip_sum += u64::from(out.flipped_units);
        } else {
            let p = f64::from(out.predicted_probs[8]);
            let pred = u8::from(p >= 0.5);
            if pred == y {
                correct += 1;
            }
            let diff = f64::from(y) - p;
            brier_sum += diff * diff;
            spike_sum += u64::from(out.spikes);
        }
        prev_x1 = obs[0];
        prev_x2 = obs[1];
        prev_g = obs[2];
        prev_a = u16::from(rng.bit());
    }
    let sg = g.skill_gates();
    let max_noise = sg[..8].iter().copied().fold(0.0f32, f32::max);

    G1Seed {
        seed,
        acc: correct as f64 / EVAL as f64,
        brier: brier_sum / EVAL as f64,
        num_slots: g.num_slots(),
        mean_spikes: spike_sum as f64 / EVAL as f64,
        mean_train_flips: train_flip_sum as f64 / TRAIN as f64,
        skill_gate_y: sg[8],
        max_skill_gate_noise: max_noise,
    }
}

fn run_g2_seed(seed: u64, mode: Mode, abl: GraphAblations, delay: usize) -> G2Seed {
    const D: usize = 8; // [c0, c1, p0, p1, d0, d1, d2, y]
    const TRAIN_TRIALS: usize = 512;
    const EVAL_TRIALS: usize = 128;

    let cfg = GraphConfig::new(D, 2, seed, mode).with_ablations(abl);
    let mut g = SparseGraph::new(cfg).expect("valid g2 config");
    let mut rng = Rng::new(seed, 0x2222u64.wrapping_add(delay as u64 * 97));

    let mut open = [0u8; D];
    for b in open[4..7].iter_mut() {
        *b = rng.bit();
    }
    g.reconnect(&open).expect("reconnect");
    let mut prev_a = u16::from(rng.bit());

    let mut correct = 0usize;
    let mut brier_sum = 0.0f64;
    let mut probe_flip_sum = 0u64;

    for trial in 0..(TRAIN_TRIALS + EVAL_TRIALS) {
        let learn = trial < TRAIN_TRIALS;
        let cue = rng.bit();
        let probe = rng.bit();

        // 1-tick mutually exclusive 2-bit one-hot cue.
        let mut obs = [0u8; D];
        obs[usize::from(cue)] = 1;
        for b in obs[4..7].iter_mut() {
            *b = rng.bit();
        }
        g.step(Some(&obs), Some(prev_a), 0.0, 0.0, learn).expect("cue");
        prev_a = u16::from(rng.bit());

        // T-tick distractor delay.
        for _ in 0..delay {
            obs = [0u8; D];
            for b in obs[4..7].iter_mut() {
                *b = rng.bit();
            }
            g.step(Some(&obs), Some(prev_a), 0.0, 0.0, learn).expect("delay");
            prev_a = u16::from(rng.bit());
        }

        // Probe + executed action a.
        obs = [0u8; D];
        obs[2 + usize::from(probe)] = 1;
        for b in obs[4..7].iter_mut() {
            *b = rng.bit();
        }
        g.step(Some(&obs), Some(prev_a), 0.0, 0.0, learn).expect("probe");
        let probe_a = u16::from(rng.bit());

        // Next tick: outcome y = probe ^ cue ^ probe_a.
        let y = probe ^ cue ^ (probe_a as u8);
        obs = [0u8; D];
        for b in obs[4..7].iter_mut() {
            *b = rng.bit();
        }
        obs[7] = y;
        let out = g.step(Some(&obs), Some(probe_a), 0.0, 0.0, learn).expect("outcome");
        if learn {
            probe_flip_sum += u64::from(out.flipped_units);
        } else {
            let p = f64::from(out.predicted_probs[7]);
            if u8::from(p >= 0.5) == y {
                correct += 1;
            }
            let diff = f64::from(y) - p;
            brier_sum += diff * diff;
        }
        prev_a = u16::from(rng.bit());

        // 2T inter-trial spacing (continuous stream, NO reconnect / episode flag).
        for _ in 0..(2 * delay) {
            obs = [0u8; D];
            for b in obs[4..7].iter_mut() {
                *b = rng.bit();
            }
            g.step(Some(&obs), Some(prev_a), 0.0, 0.0, learn).expect("iti");
            prev_a = u16::from(rng.bit());
        }
    }

    let sg = g.skill_gates();
    G2Seed {
        seed,
        delay,
        acc: correct as f64 / EVAL_TRIALS as f64,
        brier: brier_sum / EVAL_TRIALS as f64,
        num_slots: g.num_slots(),
        mean_probe_flips: probe_flip_sum as f64 / TRAIN_TRIALS as f64,
        skill_gate_y: sg[7],
    }
}

fn make_two_hot_codes(d: usize, count: usize, rng: &mut Rng) -> Vec<Vec<u8>> {
    let mut pairs = Vec::new();
    for i in 0..d {
        for j in (i + 1)..d {
            pairs.push((i, j));
        }
    }
    // Fisher-Yates deterministic shuffle.
    for i in (1..pairs.len()).rev() {
        let j = rng.usize_below(i + 1);
        pairs.swap(i, j);
    }
    pairs
        .into_iter()
        .take(count)
        .map(|(i, j)| {
            let mut v = vec![0u8; d];
            v[i] = 1;
            v[j] = 1;
            v
        })
        .collect()
}

fn run_g3_seed(seed: u64, mode: Mode, abl: GraphAblations, depth: usize) -> G3Seed {
    const D: usize = 12;
    const LEAF_REPS: usize = 24;
    let n_nodes = (1usize << (depth + 1)) - 1;
    let first_leaf = (1usize << depth) - 1;
    let n_leaves = 1usize << depth;
    let rollouts = if depth == 2 { 256 } else { 512 };

    let mut rng = Rng::new(seed, 0x3333u64.wrapping_add(depth as u64 * 131));
    let codes = make_two_hot_codes(D, n_nodes, &mut rng);

    let cfg = GraphConfig::new(D, 2, seed, mode).with_ablations(abl);
    let mut base = SparseGraph::new(cfg).expect("valid g3 config");

    // Phase 1: strictly reward-free transition learning on full binary action tree.
    for _ in 0..rollouts {
        let mut node = 0usize;
        base.reconnect(&codes[node]).expect("root reconnect");
        for _ in 0..depth {
            let a = u16::from(rng.bit());
            let next = 2 * node + 1 + usize::from(a);
            base.step(Some(&codes[next]), Some(a), 0.0, 0.0, true).expect("tree step");
            node = next;
        }
    }

    // Check frozen 1-step root bit accuracy (diagnostic).
    let mut bit_ok = 0usize;
    let mut bit_tot = 0usize;
    base.reconnect(&codes[0]).expect("root");
    for a in 0..2u16 {
        let child = 1 + usize::from(a);
        let q = base.query_depth(a, 1).expect("q1");
        for i in 0..D {
            if u8::from(q.step1_probs[i] >= 0.5) == codes[child][i] {
                bit_ok += 1;
            }
            bit_tot += 1;
        }
    }

    // Phase 2: exhaustive ordered opposite-subtree leaf pairs (+1 vs -1, rest 0) + reversal.
    let half = n_leaves / 2;
    let mut pairs = Vec::with_capacity(half * half * 2);
    for l in 0..half {
        for r in half..n_leaves {
            pairs.push((first_leaf + l, first_leaf + r, 0u16));
            pairs.push((first_leaf + r, first_leaf + l, 1u16));
        }
    }

    let mut ok_init = 0usize;
    let mut ok_rev = 0usize;
    let mut all_sensory_exact = true;

    for &(pos_leaf, neg_leaf, expected_a0) in &pairs {
        let mut g = base.clone();
        // Expose terminal utility ONLY after reconnect with prev_action = None (no transition).
        for _ in 0..LEAF_REPS {
            for lf in first_leaf..n_nodes {
                let u = if lf == pos_leaf {
                    1.0
                } else if lf == neg_leaf {
                    -1.0
                } else {
                    0.0
                };
                g.reconnect(&codes[lf]).expect("leaf reconnect");
                g.step(Some(&codes[lf]), None, u, 0.0, true).expect("leaf util");
            }
        }
        g.reconnect(&codes[0]).expect("root eval");
        let q0 = g.query_depth(0, depth).expect("q0");
        let q1 = g.query_depth(1, depth).expect("q1");
        let before_probs = (q0.step1_probs.clone(), q1.step1_probs.clone());
        let before_sc = g.sensory_context_bytes().expect("sc");
        let chosen = if q0.predicted_utility > q1.predicted_utility {
            Some(0u16)
        } else if q1.predicted_utility > q0.predicted_utility {
            Some(1u16)
        } else {
            None
        };
        if chosen == Some(expected_a0) {
            ok_init += 1;
        }

        // Reward reversal: swap +1 and -1 with prev_action = None.
        for _ in 0..(LEAF_REPS + 8) {
            for lf in first_leaf..n_nodes {
                let u = if lf == pos_leaf {
                    -1.0
                } else if lf == neg_leaf {
                    1.0
                } else {
                    0.0
                };
                g.reconnect(&codes[lf]).expect("leaf rev reconnect");
                g.step(Some(&codes[lf]), None, u, 0.0, true).expect("leaf rev util");
            }
        }
        g.reconnect(&codes[0]).expect("root rev eval");
        let r0 = g.query_depth(0, depth).expect("r0");
        let r1 = g.query_depth(1, depth).expect("r1");
        let after_sc = g.sensory_context_bytes().expect("sc");
        if (r0.step1_probs, r1.step1_probs) != before_probs || after_sc != before_sc {
            all_sensory_exact = false;
        }
        let rev_chosen = if r0.predicted_utility > r1.predicted_utility {
            Some(0u16)
        } else if r1.predicted_utility > r0.predicted_utility {
            Some(1u16)
        } else {
            None
        };
        if rev_chosen == Some(1 - expected_a0) {
            ok_rev += 1;
        }
    }

    let denom = pairs.len() as f64;
    G3Seed {
        seed,
        depth,
        acc_initial: ok_init as f64 / denom,
        acc_reversed: ok_rev as f64 / denom,
        sensory_forecast_exact_match: all_sensory_exact,
        step1_bit_acc: bit_ok as f64 / bit_tot as f64,
        num_slots: base.num_slots(),
    }
}

#[derive(Clone, Copy)]
enum G4Variant {
    Continuous,
    Chunked128,
    ShamDeplete,
}

impl G4Variant {
    fn label(self) -> &'static str {
        match self {
            Self::Continuous => "continuous",
            Self::Chunked128 => "reconnect_128",
            Self::ShamDeplete => "sham_deplete",
        }
    }
}

fn confirmed_slot(ctx: ContextState) -> Option<u16> {
    match ctx {
        ContextState::ProvisionalInitial => Some(0),
        ContextState::Confirmed(m) | ContextState::Provisional(m) => Some(m),
        ContextState::Unknown => None,
    }
}

fn dominant_slot(counts: &BTreeMap<u16, usize>) -> Option<u16> {
    let mut best: Option<(u16, usize)> = None;
    let mut tie = false;
    for (&slot, &cnt) in counts {
        if cnt == 0 {
            continue;
        }
        match best {
            None => best = Some((slot, cnt)),
            Some((_, bc)) if cnt > bc => {
                best = Some((slot, cnt));
                tie = false;
            }
            Some((_, bc)) if cnt == bc => tie = true,
            _ => {}
        }
    }
    if tie { None } else { best.map(|(s, _)| s) }
}

fn perm_step(pos: usize, action: u16, regime_b: bool) -> usize {
    let forward = (action == 0) ^ regime_b;
    if forward { (pos + 1) % 4 } else { (pos + 3) % 4 }
}

fn update_bricks(bricks: &mut [u8; 4], tick: usize, rng: &mut Rng, period: usize) {
    if tick > 0 && tick.is_multiple_of(period) {
        let active: Vec<usize> = (0..4).filter(|&i| bricks[i] == 1).collect();
        if active.is_empty() {
            *bricks = [1, 1, 1, 1];
        } else {
            let pick = active[rng.usize_below(active.len())];
            bricks[pick] = 0;
        }
    }
}

fn eval_frozen_a(graph: &SparseGraph, seed: u64, force_slot: Option<usize>) -> f64 {
    let mut g = graph.clone();
    let mut rng = Rng::new(seed, 0x9999);
    let mut pos = rng.usize_below(4);
    let mut bricks = [1u8, 1, 0, 1];
    let mut obs = [0u8; 8];
    obs[pos] = 1;
    obs[4..8].copy_from_slice(&bricks);
    g.reconnect(&obs).expect("eval reconnect");

    let mut correct = 0usize;
    const N: usize = 256;
    for t in 0..N {
        let a = u16::from(rng.bit());
        let probs = if let Some(s) = force_slot {
            g.predict_slot(s, a).expect("predict_slot")
        } else {
            g.query_depth(a, 1).expect("q1").step1_probs
        };
        pos = perm_step(pos, a, false);
        update_bricks(&mut bricks, t + 1, &mut rng, 96);
        obs = [0u8; 8];
        obs[pos] = 1;
        obs[4..8].copy_from_slice(&bricks);
        // Argmax over controlled 4-bit 1-hot state.
        let mut best_i = 0usize;
        for i in 1..4 {
            if probs[i] > probs[best_i] {
                best_i = i;
            }
        }
        if best_i == pos {
            correct += 1;
        }
        g.step(Some(&obs), Some(a), 0.0, 0.0, false).expect("eval step");
    }
    correct as f64 / N as f64
}

fn run_g4_seed(seed: u64, mode: Mode, abl: GraphAblations, variant: G4Variant) -> G4Seed {
    const D: usize = 8;
    const SEG: usize = 2_048;

    let cfg = GraphConfig::new(D, 2, seed, mode).with_ablations(abl);
    let mut g = SparseGraph::new(cfg).expect("valid g4 config");
    let mut rng = Rng::new(seed, 0x4444u64.wrapping_add(variant as u64 * 257));

    let mut pos = rng.usize_below(4);
    let mut bricks = [1u8; 4];
    let mut obs = [0u8; D];
    obs[pos] = 1;
    obs[4..8].copy_from_slice(&bricks);
    g.reconnect(&obs).expect("open");
    let mut prev_a: Option<u16> = Some(u16::from(rng.bit()));

    let mut seg1_slots: BTreeMap<u16, usize> = BTreeMap::new();
    let mut seg2_slots: BTreeMap<u16, usize> = BTreeMap::new();
    let mut seg2_hist: Vec<ContextState> = Vec::with_capacity(SEG);
    let mut seg3_hist: Vec<(usize, ContextState, bool)> = Vec::with_capacity(SEG);

    let mut old_a_away_writes = 0u64;
    let mut old_a_away_bytes_changed = false;
    let mut pre_rec_acc = 0.0;
    let mut pre_rec_slot_acc = 0.0;
    let mut dom_a_snap: Option<u16> = None;

    for t in 0..(3 * SEG) {
        let seg = t / SEG;
        let seg_off = t % SEG;
        if seg == 1 && seg_off == 0 {
            dom_a_snap = dominant_slot(&seg1_slots);
        }
        if seg == 2 && seg_off == 0 {
            pre_rec_acc = eval_frozen_a(&g, seed, None);
            pre_rec_slot_acc = eval_frozen_a(&g, seed, dom_a_snap.map(usize::from));
        }

        // Chunked reconnect every 128 ticks in variant (b).
        if matches!(variant, G4Variant::Chunked128) && t > 0 && t.is_multiple_of(128) {
            obs = [0u8; D];
            obs[pos] = 1;
            obs[4..8].copy_from_slice(&bricks);
            g.reconnect(&obs).expect("chunk reconnect");
            prev_a = Some(u16::from(rng.bit()));
            continue;
        }

        let regime_b = seg == 1 && !matches!(variant, G4Variant::ShamDeplete);
        let brick_period = if matches!(variant, G4Variant::ShamDeplete) && seg == 1 { 64 } else { 192 };
        let exec_a = prev_a.expect("action");
        pos = perm_step(pos, exec_a, regime_b);
        update_bricks(&mut bricks, t + 1, &mut rng, brick_period);
        obs = [0u8; D];
        obs[pos] = 1;
        obs[4..8].copy_from_slice(&bricks);

        // Audit old slot A strictly whenever paused or away from dom_a during segment 2.
        let away_slot = if seg == 1 {
            dom_a_snap.and_then(|da| {
                let is_away = g.is_paused() || confirmed_slot(g.context()) != Some(da);
                if is_away { Some(usize::from(da)) } else { None }
            })
        } else {
            None
        };
        let before_audit = away_slot.map(|s| {
            (
                g.slot_write_count(s).unwrap_or(0),
                g.slot_weights_bytes(s).unwrap_or_default(),
            )
        });

        let out = g.step(Some(&obs), Some(exec_a), 0.0, 0.0, true).expect("g4 step");

        if let (Some(s), Some((w0, b0))) = (away_slot, before_audit) {
            let w1 = g.slot_write_count(s).unwrap_or(0);
            if w1 > w0 {
                old_a_away_writes += w1 - w0;
            }
            if g.slot_weights_bytes(s).unwrap_or_default() != b0 {
                old_a_away_bytes_changed = true;
            }
        }

        match seg {
            0 => {
                if let Some(s) = confirmed_slot(out.context) {
                    *seg1_slots.entry(s).or_insert(0) += 1;
                }
            }
            1 => {
                if let Some(s) = confirmed_slot(out.context) {
                    *seg2_slots.entry(s).or_insert(0) += 1;
                }
                seg2_hist.push(out.context);
            }
            2 => {
                seg3_hist.push((seg_off, out.context, out.block_settled));
            }
            _ => unreachable!(),
        }

        prev_a = Some(u16::from(rng.bit()));
    }

    let dom_a = dom_a_snap.or_else(|| dominant_slot(&seg1_slots));
    let dom_b = dominant_slot(&seg2_slots);
    let differentiated = matches!((dom_a, dom_b), (Some(a), Some(b)) if a != b);

    // Segment B C/E/U with pre-frozen anti-cheat rule #1 (undifferentiated => C/T forced to 0.0).
    let mut b_counts = [0usize; 3];
    for &ctx in &seg2_hist {
        match (confirmed_slot(ctx), dom_b) {
            (None, _) => b_counts[2] += 1,
            (Some(s), Some(db)) if s == db => b_counts[0] += 1,
            _ => b_counts[1] += 1,
        }
    }
    let b_tot = seg2_hist.len().max(1) as f64;
    let seg_b_ct_raw = b_counts[0] as f64 / b_tot;
    let seg_b_ct_scored = if differentiated { seg_b_ct_raw } else { 0.0 };

    // Segment 3 (recovery to A) C/E/U + 2nd half + sustained recovery latency + split jumps.
    let mut a2_counts = [0usize; 3];
    let mut a2_half = [0usize; 3];
    let mut consec_ok_blocks = 0usize;
    let mut first_block_off: Option<usize> = None;
    let mut sustained_latency: Option<usize> = None;
    let mut wrong_slot_jumps = 0usize;
    let mut unknown_transitions = 0usize;
    let mut prev_ctx: Option<ContextState> = seg2_hist.last().copied();

    for &(off, ctx, settled) in &seg3_hist {
        if let Some(pc) = prev_ctx {
            match (pc, ctx) {
                (ContextState::Confirmed(i), ContextState::Confirmed(j)) if i != j => {
                    if Some(j) != dom_a {
                        wrong_slot_jumps += 1;
                    }
                }
                (p, ContextState::Unknown) if p != ContextState::Unknown => {
                    unknown_transitions += 1;
                }
                _ => {}
            }
        }
        prev_ctx = Some(ctx);

        let slot = confirmed_slot(ctx);
        let bucket = match (slot, dom_a) {
            (None, _) => 2,
            (Some(s), Some(da)) if s == da => 0,
            _ => 1,
        };
        a2_counts[bucket] += 1;
        if off >= SEG / 2 {
            a2_half[bucket] += 1;
        }
        if settled && sustained_latency.is_none() {
            if matches!((ctx, dom_a), (ContextState::Confirmed(s), Some(da)) if s == da)
                || matches!((ctx, dom_a), (ContextState::ProvisionalInitial, Some(0)))
            {
                if consec_ok_blocks == 0 {
                    first_block_off = Some(off);
                }
                consec_ok_blocks += 1;
                if consec_ok_blocks >= 2 {
                    sustained_latency = first_block_off;
                }
            } else {
                consec_ok_blocks = 0;
                first_block_off = None;
            }
        }
    }
    let a2_tot = seg3_hist.len().max(1) as f64;
    let a2_half_tot = (a2_half[0] + a2_half[1] + a2_half[2]).max(1) as f64;
    let a2_half_ce = a2_half[0] + a2_half[1];
    let a2_half_acc_conf = if a2_half_ce > 0 { a2_half[0] as f64 / a2_half_ce as f64 } else { 0.0 };

    G4Seed {
        seed,
        variant: variant.label(),
        num_slots: g.num_slots(),
        dom_a,
        dom_b,
        differentiated,
        seg_b_ct_raw,
        seg_b_ct_scored,
        seg_b_counts: b_counts,
        seg_a2_ct_all: a2_counts[0] as f64 / a2_tot,
        seg_a2_ct_second_half: a2_half[0] as f64 / a2_half_tot,
        seg_a2_second_half_acc_confirmed: a2_half_acc_conf,
        seg_a2_counts: a2_counts,
        seg_a2_second_half_counts: a2_half,
        sustained_recovery_latency: sustained_latency,
        wrong_slot_jumps,
        unknown_transitions,
        old_slot_a_writes_while_away: old_a_away_writes,
        old_slot_a_bytes_changed_while_away: old_a_away_bytes_changed,
        pre_recovery_a_frozen_acc: pre_rec_acc,
        pre_recovery_a_slot_acc: pre_rec_slot_acc,
        false_split: g.num_slots() > 1,
    }
}

fn bench_single_core(mode: Mode, mode_label: &'static str) -> Vec<ThroughputRow> {
    let mut rows = Vec::new();
    // G1 stream benchmark (32,768 ticks).
    {
        const TICKS: usize = 32_768;
        let mut g = SparseGraph::new(GraphConfig::new(9, 2, 2340, mode)).expect("cfg");
        let mut rng = Rng::new(2340, 0xaaaa);
        let mut obs = [0u8; 9];
        for b in obs.iter_mut().take(8) {
            *b = rng.bit();
        }
        g.reconnect(&obs).expect("open");
        let mut prev_a = 0u16;
        let mut spikes = 0u64;
        let mut visits = 0u64;
        let t0 = Instant::now();
        for _ in 0..TICKS {
            let y = (obs[0] ^ obs[1]) ^ (obs[2] & (prev_a as u8));
            for b in obs.iter_mut().take(8) {
                *b = rng.bit();
            }
            obs[8] = y;
            let out = g.step(Some(&obs), Some(prev_a), 0.0, 0.0, true).expect("step");
            spikes += u64::from(out.spikes);
            visits += u64::from(out.edge_visits);
            prev_a = u16::from(rng.bit());
        }
        let dt = t0.elapsed().as_secs_f64();
        let tps = TICKS as f64 / dt.max(1e-9);
        rows.push(ThroughputRow {
            mode: mode_label,
            task: "g1_d9_online",
            ticks: TICKS,
            elapsed_sec: dt,
            ticks_per_sec: tps,
            us_per_tick: 1e6 / tps.max(1e-9),
            mean_spikes_per_tick: spikes as f64 / TICKS as f64,
            mean_edge_visits_per_tick: visits as f64 / TICKS as f64,
        });
    }
    // G4 stream benchmark (24,576 ticks).
    {
        const TICKS: usize = 24_576;
        let mut g = SparseGraph::new(GraphConfig::new(8, 2, 2340, mode)).expect("cfg");
        let mut rng = Rng::new(2340, 0xbbbb);
        let mut pos = 0usize;
        let mut bricks = [1u8; 4];
        let mut obs = [0u8; 8];
        obs[0] = 1;
        obs[4..8].copy_from_slice(&bricks);
        g.reconnect(&obs).expect("open");
        let mut prev_a = 0u16;
        let mut spikes = 0u64;
        let mut visits = 0u64;
        let t0 = Instant::now();
        for t in 0..TICKS {
            let reg_b = (t / 4096) % 2 == 1;
            pos = perm_step(pos, prev_a, reg_b);
            update_bricks(&mut bricks, t + 1, &mut rng, 192);
            obs = [0u8; 8];
            obs[pos] = 1;
            obs[4..8].copy_from_slice(&bricks);
            let out = g.step(Some(&obs), Some(prev_a), 0.0, 0.0, true).expect("step");
            spikes += u64::from(out.spikes);
            visits += u64::from(out.edge_visits);
            prev_a = u16::from(rng.bit());
        }
        let dt = t0.elapsed().as_secs_f64();
        let tps = TICKS as f64 / dt.max(1e-9);
        rows.push(ThroughputRow {
            mode: mode_label,
            task: "g4_d8_context",
            ticks: TICKS,
            elapsed_sec: dt,
            ticks_per_sec: tps,
            us_per_tick: 1e6 / tps.max(1e-9),
            mean_spikes_per_tick: spikes as f64 / TICKS as f64,
            mean_edge_visits_per_tick: visits as f64 / TICKS as f64,
        });
    }
    rows
}

fn parallel_map<T: Sync, R: Send, F: Fn(&T) -> R + Sync>(items: &[T], threads: usize, f: F) -> Vec<R> {
    let n = items.len();
    if threads <= 1 || n <= 1 {
        return items.iter().map(f).collect();
    }
    let workers = threads.min(n);
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<std::sync::Mutex<Option<R>>> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let r = f(&items[i]);
                *results[i].lock().expect("lock") = Some(r);
            });
        }
    });
    results.into_iter().map(|m| m.into_inner().expect("lock").expect("filled")).collect()
}

fn run_mode(mode: Mode, label: &'static str, threads: usize) -> ModeReport {
    let mut g1 = BTreeMap::new();
    let g1_arms: [(&str, GraphAblations); 6] = [
        ("full", GraphAblations::default()),
        ("no_skill_gate", GraphAblations { no_skill_gate: true, ..Default::default() }),
        ("uncentered_peak", GraphAblations { uncentered_peak: true, ..Default::default() }),
        ("positive_only", GraphAblations { positive_only: true, ..Default::default() }),
        ("fixed_hidden", GraphAblations { fixed_hidden: true, ..Default::default() }),
        ("fa_random_fb", GraphAblations { fa_random_fb: true, ..Default::default() }),
    ];
    for (name, abl) in g1_arms {
        let rows = parallel_map(&SEEDS, threads, |&seed| run_g1_seed(seed, mode, abl));
        g1.insert(name.to_string(), rows);
    }

    let mut g2 = BTreeMap::new();
    let g2_arms: [(&str, GraphAblations); 4] = [
        ("full", GraphAblations::default()),
        ("single_fast_trace", GraphAblations { single_fast_trace: true, ..Default::default() }),
        ("no_skill_gate", GraphAblations { no_skill_gate: true, ..Default::default() }),
        ("uncentered_peak", GraphAblations { uncentered_peak: true, ..Default::default() }),
    ];
    for delay in [4usize, 16, 32] {
        for (name, abl) in g2_arms {
            let rows = parallel_map(&SEEDS, threads, |&seed| run_g2_seed(seed, mode, abl, delay));
            g2.insert(format!("{name}_t{delay}"), rows);
        }
    }

    let mut g3 = BTreeMap::new();
    let g3_arms: [(&str, GraphAblations); 2] = [
        ("full", GraphAblations::default()),
        ("soft_marginal_rollout", GraphAblations { soft_marginal_rollout: true, ..Default::default() }),
    ];
    for depth in [2usize, 3] {
        for (name, abl) in g3_arms {
            let rows = parallel_map(&SEEDS, threads, |&seed| run_g3_seed(seed, mode, abl, depth));
            g3.insert(format!("{name}_d{depth}"), rows);
        }
    }

    let mut g4 = BTreeMap::new();
    let g4_arms: [(&str, GraphAblations); 4] = [
        ("full", GraphAblations::default()),
        ("wipe_on_reconnect", GraphAblations { wipe_on_reconnect: true, ..Default::default() }),
        ("single_slot", GraphAblations { single_slot: true, ..Default::default() }),
        ("plastic_shared_win", GraphAblations { plastic_shared_win: true, ..Default::default() }),
    ];
    for variant in [G4Variant::Continuous, G4Variant::Chunked128, G4Variant::ShamDeplete] {
        for (name, abl) in g4_arms {
            let rows = parallel_map(&SEEDS, threads, |&seed| run_g4_seed(seed, mode, abl, variant));
            g4.insert(format!("{name}_{}", variant.label()), rows);
        }
    }

    ModeReport { mode: label, g1, g2, g3, g4 }
}

fn mean(vals: impl Iterator<Item = f64>) -> f64 {
    let v: Vec<f64> = vals.collect();
    if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 }
}

fn eval_gates(r: &ModeReport) -> Vec<GateRow> {
    let mut gates = Vec::new();
    let g1_full = &r.g1["full"];
    let g1_ok = g1_full.iter().filter(|x| x.acc >= 0.90 && x.brier < 0.10).count();
    let m_g1_full = mean(g1_full.iter().map(|x| x.acc));
    let m_g1_fh = mean(r.g1["fixed_hidden"].iter().map(|x| x.acc));
    gates.push(GateRow {
        id: "G1_full".into(),
        pass: g1_ok >= 10 && m_g1_full > m_g1_fh,
        detail: format!(
            "{g1_ok}/12 (need >=10/12 acc>=0.90 & brier<0.10 & >fixed_hidden); full={m_g1_full:.4} fh={m_g1_fh:.4} brier={:.4} flips={:.2} sg_y={:.2} sg_noise_max={:.2}",
            mean(g1_full.iter().map(|x| x.brier)),
            mean(g1_full.iter().map(|x| x.mean_train_flips)),
            mean(g1_full.iter().map(|x| f64::from(x.skill_gate_y))),
            mean(g1_full.iter().map(|x| f64::from(x.max_skill_gate_noise))),
        ),
    });

    for t in [4usize, 16] {
        let rows = &r.g2[&format!("full_t{t}")];
        let ok = rows.iter().filter(|x| x.acc >= 0.85).count();
        let m_full = mean(rows.iter().map(|x| x.acc));
        let m_sft = mean(r.g2[&format!("single_fast_trace_t{t}")].iter().map(|x| x.acc));
        let gap_ok = if t == 16 { m_full - m_sft >= 0.25 } else { true };
        gates.push(GateRow {
            id: format!("G2_t{t}"),
            pass: ok >= 10 && gap_ok,
            detail: format!(
                "{ok}/12 (need >=10/12 acc>=0.85); mean={m_full:.4} vs single_fast_trace={m_sft:.4} (diff={:+.4})",
                m_full - m_sft,
            ),
        });
    }
    let g2_32 = &r.g2["full_t32"];
    let g2_32_ok = g2_32.iter().filter(|x| x.acc >= 0.75).count();
    gates.push(GateRow {
        id: "G2_t32_report".into(),
        pass: g2_32_ok >= 10,
        detail: format!(
            "{g2_32_ok}/12 >=0.75 (report-only expected >=0.75); mean={:.4} vs sft={:.4}",
            mean(g2_32.iter().map(|x| x.acc)),
            mean(r.g2["single_fast_trace_t32"].iter().map(|x| x.acc)),
        ),
    });

    let g3_d2 = &r.g3["full_d2"];
    let d2_ok = g3_d2
        .iter()
        .filter(|x| x.acc_initial >= 0.90 && x.acc_reversed >= 0.90 && x.sensory_forecast_exact_match)
        .count();
    gates.push(GateRow {
        id: "G3_depth2".into(),
        pass: d2_ok >= 11,
        detail: format!(
            "{d2_ok}/12 (need >=11/12 init&rev>=0.90 & exact sensory); init={:.4} rev={:.4} soft_init={:.4} soft_rev={:.4}",
            mean(g3_d2.iter().map(|x| x.acc_initial)),
            mean(g3_d2.iter().map(|x| x.acc_reversed)),
            mean(r.g3["soft_marginal_rollout_d2"].iter().map(|x| x.acc_initial)),
            mean(r.g3["soft_marginal_rollout_d2"].iter().map(|x| x.acc_reversed)),
        ),
    });
    let g3_d3 = &r.g3["full_d3"];
    let d3_ok = g3_d3
        .iter()
        .filter(|x| x.acc_initial >= 0.85 && x.acc_reversed >= 0.85 && x.sensory_forecast_exact_match)
        .count();
    gates.push(GateRow {
        id: "G3_depth3".into(),
        pass: d3_ok >= 10,
        detail: format!(
            "{d3_ok}/12 (need >=10/12 init&rev>=0.85 & exact sensory); init={:.4} rev={:.4} soft_init={:.4} soft_rev={:.4}",
            mean(g3_d3.iter().map(|x| x.acc_initial)),
            mean(g3_d3.iter().map(|x| x.acc_reversed)),
            mean(r.g3["soft_marginal_rollout_d3"].iter().map(|x| x.acc_initial)),
            mean(r.g3["soft_marginal_rollout_d3"].iter().map(|x| x.acc_reversed)),
        ),
    });

    for (v, min_ct, min_conf) in [("continuous", 0.80, 0.0), ("reconnect_128", 0.55, 0.98)] {
        let rows = &r.g4[&format!("full_{v}")];
        let ok = rows
            .iter()
            .filter(|x| {
                x.differentiated
                    && x.sustained_recovery_latency.is_some()
                    && x.seg_a2_ct_second_half >= min_ct
                    && x.seg_a2_second_half_acc_confirmed >= min_conf
                    && x.old_slot_a_writes_while_away == 0
                    && !x.old_slot_a_bytes_changed_while_away
                    && x.wrong_slot_jumps <= 1
            })
            .count();
        let diff_cnt = rows.iter().filter(|x| x.differentiated).count();
        let rec_cnt = rows.iter().filter(|x| x.sustained_recovery_latency.is_some()).count();
        let zero_w = rows
            .iter()
            .filter(|x| x.old_slot_a_writes_while_away == 0 && !x.old_slot_a_bytes_changed_while_away)
            .count();
        let wipe_diff = r.g4[&format!("wipe_on_reconnect_{v}")].iter().filter(|x| x.differentiated).count();
        gates.push(GateRow {
            id: format!("G4_{v}"),
            pass: ok >= 10,
            detail: format!(
                "{ok}/12 (diff={diff_cnt}/12 wipe_diff={wipe_diff}/12, rec={rec_cnt}/12, zw={zero_w}/12, b_ct={:.4}, a2_2h={:.4}, conf_acc={:.4}, max_jumps={}, retA={:.4})",
                mean(rows.iter().map(|x| x.seg_b_ct_scored)),
                mean(rows.iter().map(|x| x.seg_a2_ct_second_half)),
                mean(rows.iter().map(|x| x.seg_a2_second_half_acc_confirmed)),
                rows.iter().map(|x| x.wrong_slot_jumps).max().unwrap_or(0),
                mean(rows.iter().map(|x| x.pre_recovery_a_slot_acc)),
            ),
        });
    }
    let sham = &r.g4["full_sham_deplete"];
    let fp = sham.iter().filter(|x| x.false_split).count();
    gates.push(GateRow {
        id: "G4_sham_deplete".into(),
        pass: fp <= 1,
        detail: format!("{fp}/12 false splits (need <=1/12)"),
    });
    gates
}

pub fn run_stage1(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let spiking_binary = run_mode(Mode::SpikingBinary, "SpikingBinary", threads);
    let sparse_scalar_ref = run_mode(Mode::SparseScalar, "SparseScalar", threads);
    let mut throughput = bench_single_core(Mode::SpikingBinary, "SpikingBinary");
    throughput.extend(bench_single_core(Mode::SparseScalar, "SparseScalar"));
    let gates_spiking_binary = eval_gates(&spiking_binary);
    let gates_sparse_scalar_ref = eval_gates(&sparse_scalar_ref);

    let report = Stage1Report {
        prereg_version: "stage1-v2-frozen-f2e445a",
        seeds: SEEDS.to_vec(),
        elapsed_sec: t0.elapsed().as_secs_f64(),
        spiking_binary,
        sparse_scalar_ref,
        throughput_single_core: throughput,
        gates_spiking_binary,
        gates_sparse_scalar_ref,
    };

    println!("=== Stage 1 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary:");
    for g in &report.gates_spiking_binary {
        println!("  {:<18} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail);
    }
    println!("[REFERENCE ONLY] Mode::SparseScalar:");
    for g in &report.gates_sparse_scalar_ref {
        println!("  {:<18} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail);
    }
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core {
        println!(
            "  {:<14} {:<14} {:>9.0} ticks/s ({:.2} us/tick) mean_spikes={:.2} edge_visits={:.1}",
            r.mode, r.task, r.ticks_per_sec, r.us_per_tick, r.mean_spikes_per_tick, r.mean_edge_visits_per_tick,
        );
    }

    if let Some(path) = out_path {
        let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        if let Some(parent) = std::path::Path::new(path).parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(path, json).map_err(|e| e.to_string())?;
        println!("WROTE {path}");
    }
    Ok(())
}
