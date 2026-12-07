//! Stage 1 v5 frozen bare-graph crucibles (G1–G4 + G4_xor_switch), paired ablations, and throughput.
//!
//! Seeds are strictly the 12 pre-registered unseen seeds `2740..=2751`.
//! `Mode::SpikingBinary` (primary line) and `Mode::SparseScalar` (reference) are reported separately.

use isla_core::ContextState;
use isla_core::graph::{GraphAblations, GraphConfig, Mode, SparseGraph};
use serde::Serialize;
use std::collections::BTreeMap;
use std::time::Instant;

const SEEDS: [u64; 12] = [3240, 3241, 3242, 3243, 3244, 3245, 3246, 3247, 3248, 3249, 3250, 3251];

#[derive(Clone, Copy)]
struct Rng(u64);
impl Rng {
    fn new(seed: u64, salt: u64) -> Self { Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(salt)) }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn bit(&mut self) -> u8 { (self.next_u64() & 1) as u8 }
    fn below(&mut self, n: usize) -> usize { (self.next_u64() % (n as u64)) as usize }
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
pub struct GateRow { pub id: String, pub pass: bool, pub detail: String }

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
    pub mean_swap_pairs: f64,
    pub mean_margin_k: f64,
    pub skill_gate_y: f32,
    pub max_skill_gate_noise: f32,
}

#[derive(Clone, Serialize)]
pub struct G2Seed {
    pub seed: u64,
    pub delay: usize,
    pub acc_512: f64,
    pub brier_512: f64,
    pub acc_2048: f64,
    pub brier_2048: f64,
    pub num_slots: usize,
    pub mean_probe_swaps: f64,
    pub mean_non_probe_swaps: f64,
    pub end_skill_gates: Vec<f32>,
}

#[derive(Clone, Serialize)]
pub struct G3Seed {
    pub seed: u64,
    pub depth: usize,
    pub acc_initial: f64,
    pub acc_reversed: f64,
    pub sensory_3pt_exact_match: bool,
    pub full_path_exact_acc: f64,
    pub mean_abs_internal_v: f64,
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
    pub seg_b_counts: [usize; 3],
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
    pub pre_recovery_a_auto_acc: f64,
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
    let mut g = SparseGraph::new(GraphConfig::new(D, 2, seed, mode).with_ablations(abl)).unwrap();
    let mut rng = Rng::new(seed, 0x1111);
    let mut obs = [0u8; D];
    for b in &mut obs[..8] { *b = rng.bit(); }
    g.reconnect(&obs).unwrap();
    let (mut px1, mut px2, mut pg, mut pa) = (obs[0], obs[1], obs[2], u16::from(rng.bit()));
    let (mut ok, mut brier, mut spikes, mut flips, mut margin) = (0usize, 0.0, 0u64, 0u64, 0.0);

    for t in 0..(TRAIN + EVAL) {
        let learn = t < TRAIN;
        let y = (px1 ^ px2) ^ (pg & (pa as u8));
        for b in &mut obs[..8] { *b = rng.bit(); }
        obs[8] = y;
        let out = g.step(Some(&obs), Some(pa), 0.0, 0.0, learn).unwrap();
        if learn {
            flips += u64::from(out.flipped_units);
            margin += f64::from(out.margin_k);
        } else {
            let p = f64::from(out.predicted_probs[8]);
            if u8::from(p >= 0.5) == y { ok += 1; }
            brier += (f64::from(y) - p).powi(2);
            spikes += u64::from(out.spikes);
        }
        (px1, px2, pg, pa) = (obs[0], obs[1], obs[2], u16::from(rng.bit()));
    }
    let sg = g.skill_gates();
    G1Seed {
        seed, acc: ok as f64 / EVAL as f64, brier: brier / EVAL as f64, num_slots: g.num_slots(),
        mean_spikes: spikes as f64 / EVAL as f64,
        mean_swap_pairs: (flips as f64) / (2.0 * TRAIN as f64),
        mean_margin_k: margin / TRAIN as f64,
        skill_gate_y: sg[8],
        max_skill_gate_noise: sg[..8].iter().copied().fold(0.0, f32::max),
    }
}

fn eval_g2_frozen(base: &SparseGraph, seed: u64, delay: usize, salt: u64) -> (f64, f64) {
    const D: usize = 8;
    const EVAL: usize = 128;
    let mut g = base.clone();
    let mut rng = Rng::new(seed, salt);
    let mut prev_a = u16::from(rng.bit());
    let (mut ok, mut brier) = (0usize, 0.0);
    for _ in 0..EVAL {
        let (cue, probe) = (rng.bit(), rng.bit());
        let mut obs = [0u8; D];
        obs[usize::from(cue)] = 1;
        for b in &mut obs[4..7] { *b = rng.bit(); }
        g.step(Some(&obs), Some(prev_a), 0.0, 0.0, false).unwrap();
        prev_a = u16::from(rng.bit());
        for _ in 0..delay {
            obs = [0u8; D]; for b in &mut obs[4..7] { *b = rng.bit(); }
            g.step(Some(&obs), Some(prev_a), 0.0, 0.0, false).unwrap();
            prev_a = u16::from(rng.bit());
        }
        obs = [0u8; D]; obs[2 + usize::from(probe)] = 1;
        for b in &mut obs[4..7] { *b = rng.bit(); }
        g.step(Some(&obs), Some(prev_a), 0.0, 0.0, false).unwrap();
        let pa = u16::from(rng.bit());
        let y = probe ^ cue ^ (pa as u8);
        obs = [0u8; D]; for b in &mut obs[4..7] { *b = rng.bit(); }
        obs[7] = y;
        let out = g.step(Some(&obs), Some(pa), 0.0, 0.0, false).unwrap();
        let p = f64::from(out.predicted_probs[7]);
        if u8::from(p >= 0.5) == y { ok += 1; }
        brier += (f64::from(y) - p).powi(2);
        prev_a = u16::from(rng.bit());
        for _ in 0..(2 * delay) {
            obs = [0u8; D]; for b in &mut obs[4..7] { *b = rng.bit(); }
            g.step(Some(&obs), Some(prev_a), 0.0, 0.0, false).unwrap();
            prev_a = u16::from(rng.bit());
        }
    }
    (ok as f64 / EVAL as f64, brier / EVAL as f64)
}

fn run_g2_seed(seed: u64, mode: Mode, abl: GraphAblations, delay: usize) -> G2Seed {
    const D: usize = 8;
    const CKPT: usize = 512;
    const FULL: usize = 2_048;
    let mut g = SparseGraph::new(GraphConfig::new(D, 2, seed, mode).with_ablations(abl)).unwrap();
    let mut rng = Rng::new(seed, 0x2222u64.wrapping_add(delay as u64 * 97));
    let mut open = [0u8; D];
    for b in &mut open[4..7] { *b = rng.bit(); }
    g.reconnect(&open).unwrap();
    let mut prev_a = u16::from(rng.bit());
    let (mut p_flips, mut np_flips, mut np_ticks) = (0u64, 0u64, 0u64);
    let (mut acc_512, mut brier_512) = (0.0, 0.0);

    for trial in 0..FULL {
        let (cue, probe) = (rng.bit(), rng.bit());
        let mut obs = [0u8; D]; obs[usize::from(cue)] = 1;
        for b in &mut obs[4..7] { *b = rng.bit(); }
        np_flips += u64::from(g.step(Some(&obs), Some(prev_a), 0.0, 0.0, true).unwrap().flipped_units);
        np_ticks += 1; prev_a = u16::from(rng.bit());

        for _ in 0..delay {
            obs = [0u8; D]; for b in &mut obs[4..7] { *b = rng.bit(); }
            np_flips += u64::from(g.step(Some(&obs), Some(prev_a), 0.0, 0.0, true).unwrap().flipped_units);
            np_ticks += 1; prev_a = u16::from(rng.bit());
        }
        obs = [0u8; D]; obs[2 + usize::from(probe)] = 1;
        for b in &mut obs[4..7] { *b = rng.bit(); }
        np_flips += u64::from(g.step(Some(&obs), Some(prev_a), 0.0, 0.0, true).unwrap().flipped_units);
        np_ticks += 1;
        let pa = u16::from(rng.bit());

        obs = [0u8; D]; for b in &mut obs[4..7] { *b = rng.bit(); }
        obs[7] = probe ^ cue ^ (pa as u8);
        p_flips += u64::from(g.step(Some(&obs), Some(pa), 0.0, 0.0, true).unwrap().flipped_units);
        prev_a = u16::from(rng.bit());

        for _ in 0..(2 * delay) {
            obs = [0u8; D]; for b in &mut obs[4..7] { *b = rng.bit(); }
            np_flips += u64::from(g.step(Some(&obs), Some(prev_a), 0.0, 0.0, true).unwrap().flipped_units);
            np_ticks += 1; prev_a = u16::from(rng.bit());
        }
        if trial + 1 == CKPT {
            (acc_512, brier_512) = eval_g2_frozen(&g, seed, delay, 0x2512 + delay as u64);
        }
    }
    let (acc_2048, brier_2048) = eval_g2_frozen(&g, seed, delay, 0x2999 + delay as u64);
    G2Seed {
        seed, delay, acc_512, brier_512, acc_2048, brier_2048, num_slots: g.num_slots(),
        mean_probe_swaps: p_flips as f64 / (2.0 * FULL as f64),
        mean_non_probe_swaps: np_flips as f64 / (2.0 * np_ticks.max(1) as f64),
        end_skill_gates: g.skill_gates(),
    }
}

fn two_hot_codes(d: usize, count: usize, rng: &mut Rng) -> Vec<Vec<u8>> {
    let mut pairs = Vec::new();
    for i in 0..d { for j in (i + 1)..d { pairs.push((i, j)); } }
    for i in (1..pairs.len()).rev() { let j = rng.below(i + 1); pairs.swap(i, j); }
    pairs.into_iter().take(count).map(|(i, j)| { let mut v = vec![0u8; d]; v[i] = 1; v[j] = 1; v }).collect()
}

fn run_g3_seed(seed: u64, mode: Mode, abl: GraphAblations, depth: usize) -> G3Seed {
    const D: usize = 12;
    const LEAF_REPS: usize = 24;
    let (n_nodes, first_leaf, n_leaves) = ((1usize << (depth + 1)) - 1, (1usize << depth) - 1, 1usize << depth);
    let rollouts = if depth == 2 { 256 } else { 512 };
    let mut rng = Rng::new(seed, 0x3333u64.wrapping_add(depth as u64 * 131));
    let codes = two_hot_codes(D, n_nodes, &mut rng);
    let mut base = SparseGraph::new(GraphConfig::new(D, 2, seed, mode).with_ablations(abl)).unwrap();

    for _ in 0..rollouts {
        let mut node = 0usize;
        base.reconnect(&codes[0]).unwrap();
        for _ in 0..depth {
            let a = u16::from(rng.bit());
            let next = 2 * node + 1 + usize::from(a);
            base.step(Some(&codes[next]), Some(a), 0.0, 0.0, true).unwrap();
            node = next;
        }
    }

    // Measure exact full-path 2-hot code hit rate from root to all 2^depth leaves.
    base.reconnect(&codes[0]).unwrap();
    let pre_sc = base.sensory_context_bytes().unwrap();
    let pre_probs = (base.query_depth(0, 1).unwrap().step1_probs, base.query_depth(1, 1).unwrap().step1_probs);
    let mut path_ok = 0usize;
    for mask in 0..n_leaves {
        let mut acts = Vec::with_capacity(depth);
        let mut expected = Vec::with_capacity(depth);
        let mut node = 0usize;
        for step in 0..depth {
            let a = ((mask >> (depth - 1 - step)) & 1) as u16;
            node = 2 * node + 1 + usize::from(a);
            acts.push(a);
            expected.push(codes[node].clone());
        }
        if base.rollout_path(&acts).unwrap() == expected { path_ok += 1; }
    }

    let half = n_leaves / 2;
    let mut pairs = Vec::with_capacity(half * half * 2);
    for l in 0..half {
        for r in half..n_leaves {
            pairs.push((first_leaf + l, first_leaf + r, 0u16));
            pairs.push((first_leaf + r, first_leaf + l, 1u16));
        }
    }

    let (mut ok_init, mut ok_rev, mut exact_3pt, mut iv_sum, mut iv_cnt) = (0usize, 0usize, true, 0.0, 0usize);
    for &(pos_lf, neg_lf, exp_a0) in &pairs {
        let mut g = base.clone();
        for _ in 0..LEAF_REPS {
            for lf in first_leaf..n_nodes {
                let u = if lf == pos_lf { 1.0 } else if lf == neg_lf { -1.0 } else { 0.0 };
                g.reconnect(&codes[lf]).unwrap();
                g.step(Some(&codes[lf]), None, u, 0.0, true).unwrap();
            }
        }
        for mid in 1..first_leaf {
            iv_sum += f64::from(g.predict_value_obs(&codes[mid]).unwrap().abs());
            iv_cnt += 1;
        }
        g.reconnect(&codes[0]).unwrap();
        let (q0, q1) = (g.query_depth(0, depth).unwrap(), g.query_depth(1, depth).unwrap());
        if g.sensory_context_bytes().unwrap() != pre_sc || (q0.step1_probs, q1.step1_probs) != pre_probs {
            exact_3pt = false;
        }
        if pick_action(q0.predicted_utility, q1.predicted_utility) == Some(exp_a0) { ok_init += 1; }

        for _ in 0..(LEAF_REPS + 8) {
            for lf in first_leaf..n_nodes {
                let u = if lf == pos_lf { -1.0 } else if lf == neg_lf { 1.0 } else { 0.0 };
                g.reconnect(&codes[lf]).unwrap();
                g.step(Some(&codes[lf]), None, u, 0.0, true).unwrap();
            }
        }
        g.reconnect(&codes[0]).unwrap();
        let (r0, r1) = (g.query_depth(0, depth).unwrap(), g.query_depth(1, depth).unwrap());
        if g.sensory_context_bytes().unwrap() != pre_sc || (r0.step1_probs, r1.step1_probs) != pre_probs {
            exact_3pt = false;
        }
        if pick_action(r0.predicted_utility, r1.predicted_utility) == Some(1 - exp_a0) { ok_rev += 1; }
    }
    let denom = pairs.len() as f64;
    G3Seed {
        seed, depth, acc_initial: ok_init as f64 / denom, acc_reversed: ok_rev as f64 / denom,
        sensory_3pt_exact_match: exact_3pt,
        full_path_exact_acc: path_ok as f64 / n_leaves as f64,
        mean_abs_internal_v: iv_sum / iv_cnt.max(1) as f64,
        num_slots: base.num_slots(),
    }
}

fn pick_action(u0: f32, u1: f32) -> Option<u16> {
    if u0 > u1 { Some(0) } else if u1 > u0 { Some(1) } else { None }
}

#[derive(Clone, Copy)]
enum G4Variant { Continuous, Chunked128, ShamDeplete, XorSwitch }
impl G4Variant {
    fn label(self) -> &'static str {
        match self {
            Self::Continuous => "continuous",
            Self::Chunked128 => "reconnect_128",
            Self::ShamDeplete => "sham_deplete",
            Self::XorSwitch => "xor_switch",
        }
    }
    fn seg_len(self) -> usize { if matches!(self, Self::XorSwitch) { 3_072 } else { 2_048 } }
}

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

fn perm_step(pos: usize, a: u16, reg_b: bool) -> usize { if (a == 0) ^ reg_b { (pos + 1) % 4 } else { (pos + 3) % 4 } }

fn update_bricks(bricks: &mut [u8; 4], tick: usize, rng: &mut Rng, period: usize) {
    if tick > 0 && tick.is_multiple_of(period) {
        let active: Vec<usize> = (0..4).filter(|&i| bricks[i] == 1).collect();
        if active.is_empty() { *bricks = [1; 4]; } else { bricks[active[rng.below(active.len())]] = 0; }
    }
}

fn eval_frozen_a(graph: &SparseGraph, seed: u64, variant: G4Variant, force_slot: Option<usize>) -> f64 {
    let mut g = graph.clone();
    let mut rng = Rng::new(seed, 0x9999);
    let mut bricks = [1u8, 1, 0, 1];
    let mut obs = [0u8; 8];
    let mut pos = rng.below(4);
    let (mut x1, mut x2) = (rng.bit(), rng.bit());
    if matches!(variant, G4Variant::XorSwitch) {
        obs[0] = x1; obs[1] = x2; obs[2] = rng.bit(); obs[3] = 0;
    } else {
        obs[pos] = 1;
    }
    obs[4..8].copy_from_slice(&bricks);
    g.reconnect(&obs).unwrap();

    let (mut ok, n) = (0usize, 256usize);
    for t in 0..n {
        let a = u16::from(rng.bit());
        let pr = match force_slot {
            Some(s) => g.predict_slot(s, a).unwrap(),
            None => g.query_depth(a, 1).unwrap().step1_probs,
        };
        update_bricks(&mut bricks, t + 1, &mut rng, 96);
        obs = [0u8; 8];
        if matches!(variant, G4Variant::XorSwitch) {
            let y = (x1 ^ x2) ^ (a as u8);
            if u8::from(pr[3] >= 0.5) == y { ok += 1; }
            x1 = rng.bit(); x2 = rng.bit();
            obs[0] = x1; obs[1] = x2; obs[2] = rng.bit(); obs[3] = y;
        } else {
            pos = perm_step(pos, a, false);
            let bi = (0..4).max_by(|&i, &j| pr[i].total_cmp(&pr[j])).unwrap();
            if bi == pos { ok += 1; }
            obs[pos] = 1;
        }
        obs[4..8].copy_from_slice(&bricks);
        g.step(Some(&obs), Some(a), 0.0, 0.0, false).unwrap();
    }
    ok as f64 / n as f64
}

fn run_g4_seed(seed: u64, mode: Mode, abl: GraphAblations, variant: G4Variant) -> G4Seed {
    const D: usize = 8;
    let seg_len = variant.seg_len();
    let mut g = SparseGraph::new(GraphConfig::new(D, 2, seed, mode).with_ablations(abl)).unwrap();
    let mut rng = Rng::new(seed, 0x4444u64.wrapping_add(variant as u64 * 257));

    let mut pos = rng.below(4);
    let (mut x1, mut x2) = (rng.bit(), rng.bit());
    let mut bricks = [1u8; 4];
    let mut obs = [0u8; D];
    if matches!(variant, G4Variant::XorSwitch) { obs[0] = x1; obs[1] = x2; obs[2] = rng.bit(); } else { obs[pos] = 1; }
    obs[4..8].copy_from_slice(&bricks);
    g.reconnect(&obs).unwrap();
    let mut prev_a = u16::from(rng.bit());

    let (mut s1, mut s2) = (BTreeMap::new(), BTreeMap::new());
    let (mut s2_hist, mut s3_hist) = (Vec::with_capacity(seg_len), Vec::with_capacity(seg_len));
    let (mut away_w, mut away_chg, mut ret_auto, mut ret_slot, mut dom_a_snap) = (0u64, false, 0.0, 0.0, None);

    for t in 0..(3 * seg_len) {
        let (seg, off) = (t / seg_len, t % seg_len);
        if seg == 1 && off == 0 { dom_a_snap = dominant_slot(&s1); }
        if seg == 2 && off == 0 {
            ret_auto = eval_frozen_a(&g, seed, variant, None);
            ret_slot = eval_frozen_a(&g, seed, variant, dom_a_snap.map(usize::from));
        }

        // Count reconnect tick itself explicitly as Unknown (exact 128-tick chunk denominator).
        if matches!(variant, G4Variant::Chunked128) && t > 0 && t.is_multiple_of(128) {
            obs = [0u8; D]; obs[pos] = 1; obs[4..8].copy_from_slice(&bricks);
            g.reconnect(&obs).unwrap();
            let ctx = g.context();
            match seg {
                0 => { if let Some(s) = confirmed_slot(ctx) { *s1.entry(s).or_insert(0) += 1; } }
                1 => { if let Some(s) = confirmed_slot(ctx) { *s2.entry(s).or_insert(0) += 1; } s2_hist.push(ctx); }
                2 => s3_hist.push((off, ctx, false)),
                _ => unreachable!(),
            }
            prev_a = u16::from(rng.bit());
            continue;
        }

        let reg_b = seg == 1 && !matches!(variant, G4Variant::ShamDeplete);
        let b_per = if matches!(variant, G4Variant::ShamDeplete) && seg == 1 { 64 } else { 192 };
        update_bricks(&mut bricks, t + 1, &mut rng, b_per);
        obs = [0u8; D];
        if matches!(variant, G4Variant::XorSwitch) {
            let y = ((x1 ^ x2) ^ (prev_a as u8)) ^ u8::from(reg_b);
            x1 = rng.bit(); x2 = rng.bit();
            obs[0] = x1; obs[1] = x2; obs[2] = rng.bit(); obs[3] = y;
        } else {
            pos = perm_step(pos, prev_a, reg_b);
            obs[pos] = 1;
        }
        obs[4..8].copy_from_slice(&bricks);

        let away_slot = if seg == 1 {
            dom_a_snap.filter(|&da| g.is_paused() || confirmed_slot(g.context()) != Some(da)).map(usize::from)
        } else { None };
        let before = away_slot.map(|s| (g.slot_write_count(s).unwrap_or(0), g.slot_weights_bytes(s).unwrap_or_default()));
        let out = g.step(Some(&obs), Some(prev_a), 0.0, 0.0, true).unwrap();
        if let (Some(s), Some((w0, b0))) = (away_slot, before) {
            away_w += g.slot_write_count(s).unwrap_or(0).saturating_sub(w0);
            if g.slot_weights_bytes(s).unwrap_or_default() != b0 { away_chg = true; }
        }
        match seg {
            0 => { if let Some(s) = confirmed_slot(out.context) { *s1.entry(s).or_insert(0) += 1; } }
            1 => { if let Some(s) = confirmed_slot(out.context) { *s2.entry(s).or_insert(0) += 1; } s2_hist.push(out.context); }
            2 => s3_hist.push((off, out.context, out.block_settled)),
            _ => unreachable!(),
        }
        prev_a = u16::from(rng.bit());
    }

    let (dom_a, dom_b) = (dom_a_snap.or_else(|| dominant_slot(&s1)), dominant_slot(&s2));
    let diff = matches!((dom_a, dom_b), (Some(a), Some(b)) if a != b);
    let mut b_cnt = [0usize; 3];
    for &c in &s2_hist {
        b_cnt[match (confirmed_slot(c), dom_b) { (None, _) => 2, (Some(s), Some(db)) if s == db => 0, _ => 1 }] += 1;
    }
    let b_raw = b_cnt[0] as f64 / s2_hist.len().max(1) as f64;

    let (mut a2, mut a2h, mut consec, mut first_off, mut lat, mut jumps, mut utr) = ([0; 3], [0; 3], 0, None, None, 0, 0);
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
        let b = match (confirmed_slot(ctx), dom_a) { (None, _) => 2, (Some(s), Some(da)) if s == da => 0, _ => 1 };
        a2[b] += 1;
        if off >= seg_len / 2 { a2h[b] += 1; }
        if settled && lat.is_none() {
            if matches!((ctx, dom_a), (ContextState::Confirmed(s), Some(da)) if s == da)
                || matches!((ctx, dom_a), (ContextState::ProvisionalInitial, Some(0)))
            {
                if consec == 0 { first_off = Some(off); }
                consec += 1;
                if consec >= 2 { lat = first_off; }
            } else { consec = 0; first_off = None; }
        }
    }
    let a2h_tot = (a2h[0] + a2h[1] + a2h[2]).max(1) as f64;
    let a2h_ce = a2h[0] + a2h[1];
    G4Seed {
        seed, variant: variant.label(), num_slots: g.num_slots(), dom_a, dom_b, differentiated: diff,
        seg_b_ct_raw: b_raw, seg_b_ct_scored: if diff { b_raw } else { 0.0 }, seg_b_counts: b_cnt,
        seg_a2_ct_all: a2[0] as f64 / s3_hist.len().max(1) as f64,
        seg_a2_ct_second_half: a2h[0] as f64 / a2h_tot,
        seg_a2_second_half_acc_confirmed: if a2h_ce > 0 { a2h[0] as f64 / a2h_ce as f64 } else { 0.0 },
        seg_a2_counts: a2, seg_a2_second_half_counts: a2h, sustained_recovery_latency: lat,
        wrong_slot_jumps: jumps, unknown_transitions: utr,
        old_slot_a_writes_while_away: away_w, old_slot_a_bytes_changed_while_away: away_chg,
        pre_recovery_a_auto_acc: ret_auto, pre_recovery_a_slot_acc: ret_slot, false_split: g.num_slots() > 1,
    }
}

fn bench_single_core(mode: Mode, label: &'static str) -> Vec<ThroughputRow> {
    let mut rows = Vec::new();
    for (task, ticks, is_g4) in [("g1_d9_online", 32_768usize, false), ("g4_d8_context", 24_576usize, true)] {
        let d = if is_g4 { 8 } else { 9 };
        let mut g = SparseGraph::new(GraphConfig::new(d, 2, 2740, mode)).unwrap();
        let mut rng = Rng::new(2740, if is_g4 { 0xbbbb } else { 0xaaaa });
        let (mut pos, mut bricks, mut obs) = (0usize, [1u8; 4], vec![0u8; d]);
        if is_g4 { obs[0] = 1; obs[4..8].copy_from_slice(&bricks); } else { for b in &mut obs[..8] { *b = rng.bit(); } }
        g.reconnect(&obs).unwrap();
        let (mut pa, mut sp, mut ev) = (0u16, 0u64, 0u64);
        let t0 = Instant::now();
        for t in 0..ticks {
            if is_g4 {
                pos = perm_step(pos, pa, (t / 4096) % 2 == 1);
                update_bricks(&mut bricks, t + 1, &mut rng, 192);
                obs.fill(0); obs[pos] = 1; obs[4..8].copy_from_slice(&bricks);
            } else {
                let y = (obs[0] ^ obs[1]) ^ (obs[2] & (pa as u8));
                for b in &mut obs[..8] { *b = rng.bit(); }
                obs[8] = y;
            }
            let out = g.step(Some(&obs), Some(pa), 0.0, 0.0, true).unwrap();
            sp += u64::from(out.spikes); ev += u64::from(out.edge_visits);
            pa = u16::from(rng.bit());
        }
        let dt = t0.elapsed().as_secs_f64();
        let tps = ticks as f64 / dt.max(1e-9);
        rows.push(ThroughputRow {
            mode: label, task, ticks, elapsed_sec: dt, ticks_per_sec: tps, us_per_tick: 1e6 / tps.max(1e-9),
            mean_spikes_per_tick: sp as f64 / ticks as f64, mean_edge_visits_per_tick: ev as f64 / ticks as f64,
        });
    }
    rows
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

fn run_mode(mode: Mode, label: &'static str, threads: usize) -> ModeReport {
    let mut g1 = BTreeMap::new();
    for (name, abl) in [
        ("full", GraphAblations::default()),
        ("fixed_beta", GraphAblations { fixed_beta: true, ..Default::default() }),
        ("no_rare_gain", GraphAblations { no_rare_gain: true, ..Default::default() }),
        ("no_persist_null", GraphAblations { no_persist_null: true, ..Default::default() }),
        ("no_skill_gate", GraphAblations { no_skill_gate: true, ..Default::default() }),
        ("uncentered_peak", GraphAblations { uncentered_peak: true, ..Default::default() }),
        ("positive_only", GraphAblations { positive_only: true, ..Default::default() }),
        ("fixed_hidden", GraphAblations { fixed_hidden: true, ..Default::default() }),
        ("fa_random_fb", GraphAblations { fa_random_fb: true, ..Default::default() }),
    ] {
        g1.insert(name.into(), pmap(&SEEDS, threads, |&s| run_g1_seed(s, mode, abl)));
    }
    let mut g2 = BTreeMap::new();
    for delay in [4usize, 16, 32] {
        for (name, abl) in [
            ("full", GraphAblations::default()),
            ("single_fast_trace", GraphAblations { single_fast_trace: true, ..Default::default() }),
            ("no_rare_gain", GraphAblations { no_rare_gain: true, ..Default::default() }),
            ("no_skill_gate", GraphAblations { no_skill_gate: true, ..Default::default() }),
            ("uncentered_peak", GraphAblations { uncentered_peak: true, ..Default::default() }),
        ] {
            g2.insert(format!("{name}_t{delay}"), pmap(&SEEDS, threads, |&s| run_g2_seed(s, mode, abl, delay)));
        }
    }
    let mut g3 = BTreeMap::new();
    for depth in [2usize, 3] {
        for (name, abl) in [
            ("full", GraphAblations::default()),
            ("soft_marginal_rollout", GraphAblations { soft_marginal_rollout: true, ..Default::default() }),
        ] {
            g3.insert(format!("{name}_d{depth}"), pmap(&SEEDS, threads, |&s| run_g3_seed(s, mode, abl, depth)));
        }
    }
    let mut g4 = BTreeMap::new();
    for v in [G4Variant::Continuous, G4Variant::Chunked128, G4Variant::ShamDeplete, G4Variant::XorSwitch] {
        for (name, abl) in [
            ("full", GraphAblations::default()),
            ("wipe_on_reconnect", GraphAblations { wipe_on_reconnect: true, ..Default::default() }),
            ("single_slot", GraphAblations { single_slot: true, ..Default::default() }),
            ("no_rec_decay", GraphAblations { no_rec_decay: true, ..Default::default() }),
            ("no_persist_null", GraphAblations { no_persist_null: true, ..Default::default() }),
            ("plastic_shared_win", GraphAblations { plastic_shared_win: true, ..Default::default() }),
        ] {
            g4.insert(format!("{name}_{}", v.label()), pmap(&SEEDS, threads, |&s| run_g4_seed(s, mode, abl, v)));
        }
    }
    ModeReport { mode: label, g1, g2, g3, g4 }
}

fn mean(it: impl Iterator<Item = f64>) -> f64 {
    let v: Vec<f64> = it.collect();
    if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 }
}

fn eval_gates(r: &ModeReport) -> Vec<GateRow> {
    let mut gates = Vec::new();
    let g1 = &r.g1["full"];
    let g1_ok = g1.iter().filter(|x| x.acc >= 0.90 && x.brier < 0.10).count();
    let (mf, mfh) = (mean(g1.iter().map(|x| x.acc)), mean(r.g1["fixed_hidden"].iter().map(|x| x.acc)));
    gates.push(GateRow {
        id: "G1_full".into(),
        pass: g1_ok >= 10 && mf > mfh,
        detail: format!("{g1_ok}/12 (need >=10/12 acc>=0.90 & brier<0.10 & >fh); full={mf:.4} fh={mfh:.4} fb={:.4} brier={:.4} swaps={:.2} margin={:.3} sg_y={:.2} sg_n={:.2}",
            mean(r.g1["fixed_beta"].iter().map(|x| x.acc)), mean(g1.iter().map(|x| x.brier)),
            mean(g1.iter().map(|x| x.mean_swap_pairs)), mean(g1.iter().map(|x| x.mean_margin_k)),
            mean(g1.iter().map(|x| f64::from(x.skill_gate_y))),
            g1.iter().map(|x| x.max_skill_gate_noise).fold(0.0, f32::max)),
    });
    for t in [4usize, 16] {
        let rows = &r.g2[&format!("full_t{t}")];
        let ok = rows.iter().filter(|x| x.acc_2048 >= 0.85).count();
        let (m2, m5) = (mean(rows.iter().map(|x| x.acc_2048)), mean(rows.iter().map(|x| x.acc_512)));
        let sft = mean(r.g2[&format!("single_fast_trace_t{t}")].iter().map(|x| x.acc_2048));
        gates.push(GateRow {
            id: format!("G2_t{t}_2048"),
            pass: ok >= 10 && (t != 16 || m2 - sft >= 0.25),
            detail: format!("{ok}/12 (need >=10/12 >=0.85); @2048={m2:.4} @512={m5:.4} sft={sft:.4} diff={:+.4}", m2 - sft),
        });
    }
    let g232 = &r.g2["full_t32"];
    let ok32 = g232.iter().filter(|x| x.acc_2048 >= 0.75).count();
    gates.push(GateRow {
        id: "G2_t32_report".into(),
        pass: ok32 >= 10,
        detail: format!("{ok32}/12 >=0.75 (report-only); @2048={:.4} @512={:.4} sft={:.4}",
            mean(g232.iter().map(|x| x.acc_2048)), mean(g232.iter().map(|x| x.acc_512)),
            mean(r.g2["single_fast_trace_t32"].iter().map(|x| x.acc_2048))),
    });
    for (d, need, thr) in [(2usize, 11usize, 0.90), (3usize, 10usize, 0.85)] {
        let rows = &r.g3[&format!("full_d{d}")];
        let ok = rows.iter().filter(|x| x.acc_initial >= thr && x.acc_reversed >= thr && x.sensory_3pt_exact_match).count();
        let ex = rows.iter().filter(|x| x.sensory_3pt_exact_match).count();
        let soft = &r.g3[&format!("soft_marginal_rollout_d{d}")];
        gates.push(GateRow {
            id: format!("G3_depth{d}"),
            pass: ok >= need,
            detail: format!("{ok}/12 (need >={need}/12 >={thr:.2} & 3pt_exact={ex}/12); init={:.4} rev={:.4} soft={:.4}/{:.4} path={:.4} |V_mid|={:.3}",
                mean(rows.iter().map(|x| x.acc_initial)), mean(rows.iter().map(|x| x.acc_reversed)),
                mean(soft.iter().map(|x| x.acc_initial)), mean(soft.iter().map(|x| x.acc_reversed)),
                mean(rows.iter().map(|x| x.full_path_exact_acc)), mean(rows.iter().map(|x| x.mean_abs_internal_v))),
        });
    }
    for (v, min_ct, min_conf) in [("continuous", 0.80, 0.0), ("reconnect_128", 0.55, 0.98), ("xor_switch", 0.80, 0.0)] {
        let rows = &r.g4[&format!("full_{v}")];
        let ok = rows.iter().filter(|x| {
            x.differentiated && x.sustained_recovery_latency.is_some()
                && x.seg_a2_ct_second_half >= min_ct && x.seg_a2_second_half_acc_confirmed >= min_conf
                && x.old_slot_a_writes_while_away == 0 && !x.old_slot_a_bytes_changed_while_away
                && x.wrong_slot_jumps <= 1
        }).count();
        let df = rows.iter().filter(|x| x.differentiated).count();
        let wd = r.g4[&format!("wipe_on_reconnect_{v}")].iter().filter(|x| x.differentiated).count();
        let zw = rows.iter().filter(|x| x.old_slot_a_writes_while_away == 0 && !x.old_slot_a_bytes_changed_while_away).count();
        gates.push(GateRow {
            id: format!("G4_{v}"),
            pass: ok >= 10,
            detail: format!("{ok}/12 (diff={df}/12 wipe={wd}/12 zw={zw}/12 b_ct={:.4} a2_2h={:.4} conf={:.4} jumps<={} retAuto={:.4} retSlot={:.4})",
                mean(rows.iter().map(|x| x.seg_b_ct_scored)), mean(rows.iter().map(|x| x.seg_a2_ct_second_half)),
                mean(rows.iter().map(|x| x.seg_a2_second_half_acc_confirmed)),
                rows.iter().map(|x| x.wrong_slot_jumps).max().unwrap_or(0),
                mean(rows.iter().map(|x| x.pre_recovery_a_auto_acc)), mean(rows.iter().map(|x| x.pre_recovery_a_slot_acc))),
        });
    }
    let fp = r.g4["full_sham_deplete"].iter().filter(|x| x.false_split).count();
    gates.push(GateRow { id: "G4_sham_deplete".into(), pass: fp <= 1, detail: format!("{fp}/12 false splits (need <=1/12)") });
    gates
}

pub fn run_stage1(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let spiking_binary = run_mode(Mode::SpikingBinary, "SpikingBinary", threads);
    let sparse_scalar_ref = run_mode(Mode::SparseScalar, "SparseScalar", threads);
    let mut throughput = bench_single_core(Mode::SpikingBinary, "SpikingBinary");
    throughput.extend(bench_single_core(Mode::SparseScalar, "SparseScalar"));
    let report = Stage1Report {
        prereg_version: "stage2-v5-joint-frozen-bd90891",
        seeds: SEEDS.to_vec(),
        elapsed_sec: t0.elapsed().as_secs_f64(),
        gates_spiking_binary: eval_gates(&spiking_binary),
        gates_sparse_scalar_ref: eval_gates(&sparse_scalar_ref),
        spiking_binary,
        sparse_scalar_ref,
        throughput_single_core: throughput,
    };
    println!("=== Stage 1 (v5-joint regression) Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary:");
    for g in &report.gates_spiking_binary { println!("  {:<18} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("[REFERENCE ONLY] Mode::SparseScalar:");
    for g in &report.gates_sparse_scalar_ref { println!("  {:<18} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("[SINGLE-CORE THROUGHPUT (full-tick edge_visits)]");
    for r in &report.throughput_single_core {
        println!("  {:<14} {:<14} {:>9.0} ticks/s ({:.2} us/tick) spikes={:.2} edge_visits={:.1}",
            r.mode, r.task, r.ticks_per_sec, r.us_per_tick, r.mean_spikes_per_tick, r.mean_edge_visits_per_tick);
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
