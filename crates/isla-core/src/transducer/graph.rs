//! Action-conditioned transducer graph, bit-symmetric refinements, paired Brier LCB test,
//! issue-time horizon snapshots, and prospective shadow automata.

use crate::expr::bit;
use crate::gate::brier_loss;
use crate::learner::{HypothesisLearner, LeafStats};
use serde::{Deserialize, Serialize};

pub(super) const MAX_STATES: usize = 16;
pub(super) const MAX_HORIZON: usize = 3;
pub(super) const MAX_SHADOWS: usize = 12;
pub(super) const MAX_REJECTED: usize = 256;
pub(super) const SHADOW_WARMUP: u64 = 16;
const SHADOW_MIN_DIST: u64 = 32;
const PROMOTE_Z: f64 = 3.29;
const PROMOTE_MIN_GAIN: f64 = 0.015;
pub(super) const DIST_MIN_DIFF: f32 = 0.05;

pub(super) fn fresh_heads() -> [LeafStats; MAX_HORIZON] {
    std::array::from_fn(|_| LeafStats::new())
}

fn make_rule(f: u16, z: u8, o: u8) -> TransRule {
    if z == o {
        TransRule::Always(z)
    } else {
        TransRule::Branch(f, z, o)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum TransRule {
    Always(u8),
    /// `(input_bit, next_if_0, next_if_1)` over joint transition vector `[obs, one_hot(prev_act)]`.
    Branch(u16, u8, u8),
}

impl TransRule {
    fn step(self, u: &[u8]) -> (u8, usize) {
        match self {
            Self::Always(n) => (n, 0),
            Self::Branch(f, z, o) => {
                let b = bit(u, f as usize) as usize;
                (if b == 0 { z } else { o }, b)
            }
        }
    }
    pub(super) fn targets(self) -> [u8; 2] {
        match self {
            Self::Always(n) => [n, n],
            Self::Branch(_, z, o) => [z, o],
        }
    }
    pub(super) fn remap(self, map: &[u8]) -> Self {
        match self {
            Self::Always(n) => Self::Always(map[n as usize]),
            Self::Branch(f, z, o) => make_rule(f, map[z as usize], map[o as usize]),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct TransGraph(pub(super) Vec<TransRule>);

impl TransGraph {
    pub(super) fn step(&self, q: u8, u: &[u8]) -> (u8, usize) {
        self.0
            .get(q as usize)
            .unwrap_or(&TransRule::Always(0))
            .step(u)
    }
    pub(super) fn hash64(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &r in &self.0 {
            let v = match r {
                TransRule::Always(n) => u64::from(n) << 1,
                TransRule::Branch(f, z, o) => {
                    1 | (u64::from(z) << 1) | (u64::from(o) << 9) | (u64::from(f) << 17)
                }
            };
            h = (h ^ v).wrapping_mul(0x0100_0000_01b3);
        }
        h
    }
    pub(super) fn push_local_refinements(
        &self,
        tgt: u8,
        trans_dim: usize,
        out: &mut Vec<(Self, u8, Vec<u8>)>,
    ) {
        let nq = self.0.len() as u8;
        let pick = |b: u8| if b == 0 { tgt } else { nq };
        for &b in &[0u8, 1u8] {
            let mut r = self.0.clone();
            r[tgt as usize] = TransRule::Always(nq);
            r.push(TransRule::Always(pick(b)));
            out.push((Self(r), nq, vec![tgt]));
        }
        let pairs: [(u8, u8); 3] = [(0, 1), (1, 0), (1, 1)];
        let b_pairs: [(u8, u8); 4] = [(0, 0), (0, 1), (1, 0), (1, 1)];
        for f in 0..trans_dim as u16 {
            for &(a0, a1) in &pairs {
                for &(b0, b1) in &b_pairs {
                    if a0 == a1 && b0 == b1 {
                        continue;
                    }
                    if self.0.len() == 1 && (a0, a1, b0, b1) == (1, 0, 1, 0) {
                        continue;
                    }
                    let mut r = self.0.clone();
                    r[tgt as usize] = make_rule(f, pick(a0), pick(a1));
                    r.push(make_rule(f, pick(b0), pick(b1)));
                    if Self(r.clone()) != *self {
                        out.push((Self(r), nq, vec![tgt]));
                    }
                }
            }
        }
    }
    pub(super) fn push_structural_refinements(
        &self,
        tgt: u8,
        trans_dim: usize,
        max_states: usize,
        hits: &[[u32; 2]],
        inc_out: &mut Vec<(Self, u8, Vec<u8>)>,
        rew_out: &mut Vec<(Self, u8, Vec<u8>)>,
    ) {
        let ns = self.0.len();
        let can_grow = ns < max_states;
        let nq = ns as u8;
        if can_grow {
            let inc = self.incoming_traversed(tgt, hits);
            if inc.len() >= 2 {
                for (src, br) in inc {
                    let mut r = self.0.clone();
                    r.push(r[tgt as usize]);
                    match &mut r[src as usize] {
                        TransRule::Always(n) if *n == tgt => *n = nq,
                        TransRule::Branch(_, z, _) if br == 0 && *z == tgt => *z = nq,
                        TransRule::Branch(_, _, o) if br == 1 && *o == tgt => *o = nq,
                        _ => {}
                    }
                    inc_out.push((Self(r), nq, vec![tgt]));
                }
            }
        }
        match self.0[tgt as usize] {
            TransRule::Always(u) => {
                for d in 0..ns as u8 {
                    if d != u {
                        let mut r = self.0.clone();
                        r[tgt as usize] = TransRule::Always(d);
                        rew_out.push((Self(r), tgt, vec![tgt, d]));
                        if ns <= 3 {
                            for f in 0..trans_dim as u16 {
                                for (z, o) in [(u, d), (d, u)] {
                                    let mut rb = self.0.clone();
                                    rb[tgt as usize] = TransRule::Branch(f, z, o);
                                    rew_out.push((Self(rb), tgt, vec![tgt, d]));
                                }
                            }
                        }
                    }
                }
                if can_grow {
                    for f in 0..trans_dim as u16 {
                        for (z, o) in [(u, nq), (nq, u)] {
                            for &next_nq in &[u, nq] {
                                let mut rb = self.0.clone();
                                rb[tgt as usize] = TransRule::Branch(f, z, o);
                                rb.push(TransRule::Always(next_nq));
                                rew_out.push((Self(rb), nq, vec![tgt]));
                            }
                        }
                    }
                }
            }
            TransRule::Branch(f0, u, v) => {
                for d in 0..ns as u8 {
                    if d != u {
                        let mut r = self.0.clone();
                        r[tgt as usize] = make_rule(f0, d, v);
                        rew_out.push((Self(r), tgt, vec![tgt, d]));
                    }
                    if d != v {
                        let mut r = self.0.clone();
                        r[tgt as usize] = make_rule(f0, u, d);
                        rew_out.push((Self(r), tgt, vec![tgt, d]));
                    }
                }
                if can_grow {
                    for (z, o) in [(nq, v), (u, nq)] {
                        let mut r = self.0.clone();
                        r[tgt as usize] = TransRule::Branch(f0, z, o);
                        r.push(TransRule::Branch(f0, u, v));
                        rew_out.push((Self(r), nq, vec![tgt]));
                    }
                }
            }
        }
    }
    fn incoming_traversed(&self, tgt: u8, hits: &[[u32; 2]]) -> Vec<(u8, usize)> {
        let mut out = Vec::new();
        for (i, &r) in self.0.iter().enumerate() {
            let h = hits.get(i).copied().unwrap_or([0, 0]);
            for b in 0..(1 + usize::from(matches!(r, TransRule::Branch(..)))) {
                if r.targets()[b] == tgt && h[b] >= 4 {
                    out.push((i as u8, b));
                }
            }
        }
        out
    }
    pub(super) fn reachable_from(&self, start: u8) -> Vec<bool> {
        let (mut vis, mut stk) = (vec![false; self.0.len()], vec![start as usize]);
        while let Some(u) = stk.pop() {
            if u < vis.len() && !vis[u] {
                vis[u] = true;
                stk.extend(self.0[u].targets().into_iter().map(usize::from));
            }
        }
        vis
    }
    pub(super) fn reachable_count(&self, start: u8) -> usize {
        self.reachable_from(start)
            .into_iter()
            .filter(|&v| v)
            .count()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct PairedTest {
    n: u64,
    sum_d: f64,
    sum_d2: f64,
}

impl PairedTest {
    pub(super) fn observe(&mut self, cand_p: f32, ref_p: f32, y: f32) {
        if (cand_p - ref_p).abs() < DIST_MIN_DIFF {
            return;
        }
        let d = f64::from(brier_loss(ref_p, y) - brier_loss(cand_p, y));
        self.n += 1;
        self.sum_d += d;
        self.sum_d2 += d * d;
    }
    fn mean_se(&self) -> (f64, f64) {
        if self.n < 2 {
            return (0.0, 1.0);
        }
        let nf = self.n as f64;
        let mu = self.sum_d / nf;
        let var = ((self.sum_d2 - nf * mu * mu) / (nf - 1.0)).max(1e-4);
        (mu, (var / nf).sqrt())
    }
    fn promoted(&self) -> bool {
        let (mu, se) = self.mean_se();
        self.n >= SHADOW_MIN_DIST && mu - PROMOTE_Z * se >= PROMOTE_MIN_GAIN
    }
    fn hopeless(&self) -> bool {
        let (mu, se) = self.mean_se();
        self.n >= 24 && mu + 2.0 * se < PROMOTE_MIN_GAIN
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct PredSnap {
    pub(super) pred: f32,
    pub(super) n_eff: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct HorizonEntry {
    pub(super) q: u8,
    pub(super) snaps: [PredSnap; MAX_HORIZON],
}

pub(super) fn push_h_entry(hist: &mut [Option<HorizonEntry>; MAX_HORIZON], entry: HorizonEntry) {
    hist.rotate_right(1);
    hist[0] = Some(entry);
}

pub(super) fn snap_heads(heads: &[[LeafStats; MAX_HORIZON]], q: u8) -> HorizonEntry {
    let snaps = std::array::from_fn(|h| {
        let cell = &heads[q as usize][h];
        PredSnap {
            pred: cell.predict().0,
            n_eff: cell.n_eff,
        }
    });
    HorizonEntry { q, snaps }
}

pub(super) fn total_splits(rs: &[HypothesisLearner]) -> usize {
    rs.iter().map(HypothesisLearner::active_splits).sum()
}

pub(super) fn predict_world_raw(
    heads: &[[LeafStats; MAX_HORIZON]],
    readouts: &[HypothesisLearner],
    q: u8,
    xac: &[u8],
) -> (f32, f32) {
    let ro = &readouts[q as usize];
    if ro.active_splits() >= 1 {
        ro.predict(xac)
    } else {
        heads[q as usize][0].predict()
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct ShadowTransducer {
    pub(super) graph: TransGraph,
    pub(super) cur_q: u8,
    pub(super) h_hist: [Option<HorizonEntry>; MAX_HORIZON],
    pub(super) base_hist: [Option<HorizonEntry>; MAX_HORIZON],
    pub(super) heads: Vec<[LeafStats; MAX_HORIZON]>,
    pub(super) base_heads: Vec<[LeafStats; MAX_HORIZON]>,
    pub(super) readouts: Vec<HypothesisLearner>,
    pub(super) base_readouts: Vec<HypothesisLearner>,
    pub(super) h_vs_main: [PairedTest; MAX_HORIZON],
    pub(super) h_vs_base: [PairedTest; MAX_HORIZON],
    pub(super) ro_vs_main: PairedTest,
    pub(super) ro_vs_base: PairedTest,
    pub(super) watch_q: u8,
    pub(super) counts: (u64, u64),
}

impl ShadowTransducer {
    pub(super) fn new(
        graph: TransGraph,
        cur_q: u8,
        watch_q: u8,
        reset_qs: &[u8],
        tgt: u8,
        base_graph: &TransGraph,
        base_heads: &[[LeafStats; MAX_HORIZON]],
        base_ro: &[HypothesisLearner],
        obs_dim: usize,
    ) -> Self {
        let mut readouts = base_ro.to_vec();
        let base_readouts = base_ro.to_vec();
        if graph.0.len() > readouts.len() {
            let src_ro = match base_graph.0[tgt as usize] {
                TransRule::Always(u) if base_ro[tgt as usize].active_splits() == 0 => u as usize,
                _ => tgt as usize,
            };
            readouts.push(base_ro[src_ro].clone());
        }
        let inv: Vec<usize> = match graph.0[tgt as usize] {
            TransRule::Branch(f, _, _) if (f as usize) < obs_dim => vec![f as usize],
            _ => Vec::new(),
        };
        if !inv.is_empty() {
            for &rq in reset_qs {
                if let Some(ro) = readouts.get_mut(rq as usize) {
                    ro.invalidate_features(&inv);
                }
            }
            if graph.0.len() > base_ro.len()
                && let Some(ro) = readouts.last_mut()
            {
                ro.invalidate_features(&inv);
            }
        }
        Self {
            heads: vec![fresh_heads(); graph.0.len()],
            base_heads: vec![fresh_heads(); base_heads.len()],
            graph,
            cur_q,
            h_hist: [None; MAX_HORIZON],
            base_hist: [None; MAX_HORIZON],
            readouts,
            base_readouts,
            h_vs_main: [PairedTest::default(); MAX_HORIZON],
            h_vs_base: [PairedTest::default(); MAX_HORIZON],
            ro_vs_main: PairedTest::default(),
            ro_vs_base: PairedTest::default(),
            watch_q,
            counts: (0, 0),
        }
    }
    pub(super) fn is_promoted(&self, horizon: usize) -> bool {
        if self.counts.0 < SHADOW_WARMUP + SHADOW_MIN_DIST || self.counts.1 < 8 {
            return false;
        }
        if self.ro_vs_main.promoted() && self.ro_vs_base.promoted() {
            return true;
        }
        let reg = |t: &PairedTest| t.n >= 8 && t.mean_se().0 < -0.015;
        if reg(&self.ro_vs_main) || reg(&self.ro_vs_base) {
            return false;
        }
        for h in 0..horizon {
            if self.h_vs_main[h].promoted() && self.h_vs_base[h].promoted() {
                return true;
            }
            if reg(&self.h_vs_main[h]) || reg(&self.h_vs_base[h]) {
                return false;
            }
        }
        false
    }
    pub(super) fn is_alive(&self, base_sp: usize, horizon: usize, has_act: bool) -> bool {
        let ns = self.graph.0.len() as u64;
        let h_dead =
            (0..horizon).all(|h| self.h_vs_main[h].hopeless() || self.h_vs_base[h].hopeless());
        let ro_dead = self.ro_vs_main.hopeless() || self.ro_vs_base.hopeless();
        let good = |t: &PairedTest| t.n >= 8 && t.mean_se().0 > 0.0;
        let any_good = (good(&self.ro_vs_main) && good(&self.ro_vs_base))
            || (0..horizon).any(|h| good(&self.h_vs_base[h]) && good(&self.h_vs_main[h]));
        let idle = if has_act { 180 + 40 * ns } else { 64 + 28 * ns };
        let ttl = 520 + 80 * ns;
        let ro_done = ro_dead || (self.ro_vs_base.n == 0 && (!has_act || self.counts.0 >= idle));
        let all_tested_dead = (self.ro_vs_base.n >= 24
            || (0..horizon).any(|h| self.h_vs_base[h].n >= 24))
            && ro_done
            && (0..horizon).all(|h| {
                self.h_vs_base[h].n == 0
                    || self.h_vs_base[h].hopeless()
                    || self.h_vs_main[h].hopeless()
            });
        let sig = total_splits(&self.readouts) > base_sp || any_good;
        self.counts.0 < ttl
            && !(h_dead && ro_dead)
            && !all_tested_dead
            && (self.counts.0 < idle || sig)
    }
}
