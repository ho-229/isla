//! Deterministic recursive predictive state discovery (`StateMachineLearner`, Stage 5.1).
//!
//! Starts from one equivalence class (`n_states = 1`), refines states via a complete bit-symmetric
//! 2-state local refinement basis plus incoming-edge splits and edge rewires, validates shadows
//! prospectively with paired Brier-advantage LCB against matched-age baselines across bounded
//! multi-horizon futures (`H <= 3`) and per-state conditional readouts (`HypothesisLearner`),
//! learns episode start alignment (`init_q`), and minimizes via separated reachability pruning and
//! Moore bisimulation partition refinement.

use crate::expr::{bit, next_u32};
use crate::gate::brier_loss;
use crate::learner::{HypothesisLearner, LeafStats, LearnerConfig};
use serde::{Deserialize, Serialize};

const MAX_HORIZON: usize = 3;
const MAX_SHADOWS: usize = 10;
const MAX_REJECTED: usize = 256;
const SHADOW_WARMUP: u64 = 16;
const SHADOW_MIN_DIST: u64 = 36;
const PROMOTE_Z: f64 = 3.29;
const PROMOTE_MIN_GAIN: f64 = 0.015;
const DIST_MIN_DIFF: f32 = 0.05;

fn fresh_heads() -> [LeafStats; MAX_HORIZON] {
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
enum TransRule {
    Always(u8),
    /// `(feat, next_if_0, next_if_1)`.
    Branch(u16, u8, u8),
}

impl TransRule {
    fn step(self, obs: &[u8]) -> (u8, usize) {
        match self {
            Self::Always(n) => (n, 0),
            Self::Branch(f, z, o) => {
                let b = bit(obs, f as usize) as usize;
                (if b == 0 { z } else { o }, b)
            }
        }
    }
    fn targets(self) -> [u8; 2] {
        match self {
            Self::Always(n) => [n, n],
            Self::Branch(_, z, o) => [z, o],
        }
    }
    fn remap(self, map: &[u8]) -> Self {
        match self {
            Self::Always(n) => Self::Always(map[n as usize]),
            Self::Branch(f, z, o) => make_rule(f, map[z as usize], map[o as usize]),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct StateGraph(Vec<TransRule>);

impl StateGraph {
    fn step(&self, q: u8, obs: &[u8]) -> (u8, usize) {
        self.0
            .get(q as usize)
            .unwrap_or(&TransRule::Always(0))
            .step(obs)
    }
    fn hash64(&self) -> u64 {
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
    /// Complete bit-symmetric local 2-state refinement on `tgt` (`a` in `{(0,1),(1,0),(1,1)}`,
    /// `b` in `{0,1}^2` over `{tgt, nq}`), deduplicating isomorphic `(1,0;1,0)` at `n_states == 1`.
    fn push_local_refinements(&self, tgt: u8, obs_dim: usize, out: &mut Vec<(Self, u8, Vec<u8>)>) {
        let nq = self.0.len() as u8;
        let pick = |bit_id: u8| if bit_id == 0 { tgt } else { nq };
        // Bit-independent 2-state rules: pure 2-cycle `(1,1;0,0)` and 1-step transient `(1,1;1,1)`.
        for &b in &[0u8, 1u8] {
            let mut r = self.0.clone();
            r[tgt as usize] = TransRule::Always(nq);
            r.push(TransRule::Always(pick(b)));
            out.push((Self(r), nq, vec![tgt]));
        }
        let pairs: [(u8, u8); 3] = [(0, 1), (1, 0), (1, 1)];
        let b_pairs: [(u8, u8); 4] = [(0, 0), (0, 1), (1, 0), (1, 1)];
        for f in 0..obs_dim as u16 {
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
    /// Structural multi-state refinements split into two balanced families:
    /// `inc_out` (incoming-edge predecessor splits) and `rew_out` (outgoing rewires / symmetric branches).
    fn push_structural_refinements(
        &self,
        tgt: u8,
        obs_dim: usize,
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
                    }
                }
                if can_grow {
                    for f in 0..obs_dim as u16 {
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
    fn reachable_from(&self, start: u8) -> Vec<bool> {
        let (mut vis, mut stk) = (vec![false; self.0.len()], vec![start as usize]);
        while let Some(u) = stk.pop() {
            if u < vis.len() && !vis[u] {
                vis[u] = true;
                stk.extend(self.0[u].targets().into_iter().map(usize::from));
            }
        }
        vis
    }
    fn reachable_count(&self, start: u8) -> usize {
        self.reachable_from(start)
            .into_iter()
            .filter(|&v| v)
            .count()
    }
}

/// Strictly prospective paired Brier-advantage LCB/UCB accumulator (zero forgetting ceiling).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
struct PairedTest {
    n: u64,
    sum_d: f64,
    sum_d2: f64,
}

impl PairedTest {
    fn observe(&mut self, cand_p: f32, ref_p: f32, y: f32) {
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

/// Prediction snapshot frozen at issue tick `t - h` for strict causal delayed settlement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
struct PredSnap {
    pred: f32,
    n_eff: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
struct HorizonEntry {
    q: u8,
    snaps: [PredSnap; MAX_HORIZON],
}

fn push_h_entry(hist: &mut [Option<HorizonEntry>; MAX_HORIZON], entry: HorizonEntry) {
    hist.rotate_right(1);
    hist[0] = Some(entry);
}

fn snap_heads(heads: &[[LeafStats; MAX_HORIZON]], q: u8) -> HorizonEntry {
    let snaps = std::array::from_fn(|h| {
        let cell = &heads[q as usize][h];
        PredSnap {
            pred: cell.predict().0,
            n_eff: cell.n_eff,
        }
    });
    HorizonEntry { q, snaps }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ShadowAutomaton {
    graph: StateGraph,
    cur_q: u8,
    h_hist: [Option<HorizonEntry>; MAX_HORIZON],
    base_hist: [Option<HorizonEntry>; MAX_HORIZON],
    heads: Vec<[LeafStats; MAX_HORIZON]>,
    base_heads: Vec<[LeafStats; MAX_HORIZON]>,
    readouts: Vec<HypothesisLearner>,
    h_vs_main: [PairedTest; MAX_HORIZON],
    h_vs_base: [PairedTest; MAX_HORIZON],
    ro_test: PairedTest,
    watch_q: u8,
    counts: (u64, u64), // (obs, watch_q_hits)
}

fn total_splits(rs: &[HypothesisLearner]) -> usize {
    rs.iter().map(HypothesisLearner::active_splits).sum()
}

impl ShadowAutomaton {
    fn new(
        graph: StateGraph,
        cur_q: u8,
        watch_q: u8,
        reset_qs: &[u8],
        tgt: u8,
        m: &StateModel,
    ) -> Self {
        let mut readouts = m.readouts.clone();
        if graph.0.len() > readouts.len() {
            let src_ro = match m.graph.0[tgt as usize] {
                TransRule::Always(u) if m.readouts[tgt as usize].active_splits() == 0 => u as usize,
                _ => tgt as usize,
            };
            readouts.push(m.readouts[src_ro].clone());
        }
        let inv: Vec<usize> = match graph.0[tgt as usize] {
            TransRule::Branch(f, _, _) => vec![f as usize],
            TransRule::Always(_) => Vec::new(),
        };
        if !inv.is_empty() {
            for &rq in reset_qs {
                if let Some(ro) = readouts.get_mut(rq as usize) {
                    ro.invalidate_features(&inv);
                }
            }
            if graph.0.len() > m.readouts.len()
                && let Some(ro) = readouts.last_mut()
            {
                ro.invalidate_features(&inv);
            }
        }
        Self {
            heads: vec![fresh_heads(); graph.0.len()],
            base_heads: vec![fresh_heads(); m.heads.len()],
            graph,
            cur_q,
            h_hist: [None; MAX_HORIZON],
            base_hist: [None; MAX_HORIZON],
            readouts,
            h_vs_main: [PairedTest::default(); MAX_HORIZON],
            h_vs_base: [PairedTest::default(); MAX_HORIZON],
            ro_test: PairedTest::default(),
            watch_q,
            counts: (0, 0),
        }
    }
    fn is_promoted(&self, horizon: usize) -> bool {
        if self.counts.0 < SHADOW_WARMUP + SHADOW_MIN_DIST || self.counts.1 < 8 {
            return false;
        }
        if self.ro_test.promoted() {
            return true;
        }
        let reg = |t: &PairedTest| t.n >= 8 && t.mean_se().0 < -0.015;
        if reg(&self.ro_test) {
            return false;
        }
        // Strict lexicographic non-regression (`ro > h=0 > h=1 > h=2`): prevents horizon cycles.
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
    fn is_alive(&self, base_sp: usize, horizon: usize, has_act: bool) -> bool {
        let ns = self.graph.0.len() as u64;
        let h_dead =
            (0..horizon).all(|h| self.h_vs_main[h].hopeless() || self.h_vs_base[h].hopeless());
        let ro_dead = self.ro_test.hopeless();
        let good = |t: &PairedTest| t.n >= 8 && t.mean_se().0 > 0.0;
        let any_good = good(&self.ro_test)
            || (0..horizon).any(|h| good(&self.h_vs_base[h]) && good(&self.h_vs_main[h]));
        let idle = if has_act { 160 + 40 * ns } else { 64 + 28 * ns };
        let ttl = 480 + 80 * ns;
        let ro_done = ro_dead || (self.ro_test.n == 0 && (!has_act || self.counts.0 >= idle));
        let all_tested_dead = (self.ro_test.n >= 24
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

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StateConfig {
    pub obs_dim: usize,
    pub num_actions: usize,
    pub max_states: usize,
    pub horizon: usize,
    pub enable_bisim: bool,
    pub seed: u64,
}

impl StateConfig {
    pub fn new(obs_dim: usize, num_actions: usize, seed: u64) -> Self {
        Self {
            obs_dim,
            num_actions,
            max_states: 16,
            horizon: MAX_HORIZON,
            enable_bisim: true,
            seed,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StatePred {
    pub pred: f32,
    pub conf: f32,
    pub state: u8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateStats {
    pub promotions: u64,
    pub pruned_unreachable: u64,
    pub bisim_merged: u64,
    pub max_states_seen: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct StateModel {
    cfg: StateConfig,
    graph: StateGraph,
    heads: Vec<[LeafStats; MAX_HORIZON]>,
    readouts: Vec<HypothesisLearner>,
    shadows: Vec<ShadowAutomaton>,
    edge_hits: Vec<[u32; 2]>,
    recent_rejected: Vec<u64>,
    init_q: u8,
    init_loss: Vec<f32>,
    has_episodes: bool,
    stats: StateStats,
    tick: u64,
    rng: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct StateRuntime {
    cur_q: u8,
    h_hist: [Option<HorizonEntry>; MAX_HORIZON],
    prev_ctrl: Option<(u8, Vec<u8>, Vec<u8>)>,
    ep_step: u32,
    probe_valid: bool,
    init_probes: Vec<(u8, f32, u32)>,
}

impl StateRuntime {
    fn at(init_q: u8, n_states: usize, track_probes: bool) -> Self {
        let init_probes = if track_probes && n_states >= 2 {
            (0..n_states as u8).map(|q| (q, 0.0f32, 0u32)).collect()
        } else {
            Vec::new()
        };
        Self {
            cur_q: init_q,
            h_hist: [None; MAX_HORIZON],
            prev_ctrl: None,
            ep_step: 0,
            probe_valid: !init_probes.is_empty(),
            init_probes,
        }
    }
}

/// Online deterministic predictive state machine separating read-only `query`, parameter-invariant
/// `step_frozen`, and online learning `observe` / `step_control`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StateMachineLearner {
    model: StateModel,
    runtime: StateRuntime,
}

fn encode_xa(obs: &[u8], od: usize, act: Option<u16>, na: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(od + na);
    out.extend((0..od).map(|i| bit(obs, i)));
    out.extend((0..na).map(|i| u8::from(act == Some(i as u16))));
    out
}

impl StateMachineLearner {
    pub fn new(mut cfg: StateConfig) -> Self {
        cfg.horizon = cfg.horizon.clamp(1, MAX_HORIZON);
        let lcfg = LearnerConfig {
            max_depth: 3,
            seed: cfg.seed ^ 0x57a7_0001,
        };
        Self {
            model: StateModel {
                cfg,
                graph: StateGraph(vec![TransRule::Always(0)]),
                heads: vec![fresh_heads()],
                readouts: vec![HypothesisLearner::new(lcfg)],
                shadows: Vec::new(),
                edge_hits: vec![[0, 0]],
                recent_rejected: Vec::new(),
                init_q: 0,
                init_loss: vec![0.25],
                has_episodes: false,
                stats: StateStats {
                    max_states_seen: 1,
                    ..StateStats::default()
                },
                tick: 0,
                rng: cfg.seed ^ 0x57a7_9999,
            },
            runtime: StateRuntime::at(0, 1, false),
        }
    }
    pub fn n_states(&self) -> usize {
        self.model.graph.0.len()
    }
    pub fn current_state(&self) -> u8 {
        self.runtime.cur_q
    }
    pub fn init_state(&self) -> u8 {
        self.model.init_q
    }
    pub fn stats(&self) -> StateStats {
        self.model.stats
    }
    pub fn model_bytes(&self) -> Result<Vec<u8>, String> {
        crate::save_bytes(&self.model)
    }
    pub fn reset_runtime(&mut self) {
        self.runtime = StateRuntime::at(self.model.init_q, 0, false);
    }
    pub fn reset_episode(&mut self) {
        let m = &mut self.model;
        m.has_episodes = true;
        let ns = m.graph.0.len();
        if self.runtime.probe_valid && self.runtime.init_probes.len() == ns && ns >= 2 {
            for (q0, &(_, lsum, cnt)) in self.runtime.init_probes.iter().enumerate() {
                if cnt > 0 {
                    let ep_l = lsum / cnt as f32;
                    m.init_loss[q0] += 0.25 * (ep_l - m.init_loss[q0]);
                }
            }
            let cur_l = m.init_loss[m.init_q as usize];
            if let Some((best, &bl)) = m
                .init_loss
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(b.1))
                && cur_l > 0.26
                && bl + 0.20 < cur_l
            {
                if m.graph.reachable_count(best as u8) >= m.graph.reachable_count(m.init_q) {
                    m.init_q = best as u8;
                }
            }
        }
        self.runtime = StateRuntime::at(m.init_q, ns, true);
        for s in &mut m.shadows {
            s.cur_q = m.init_q.min((s.graph.0.len() - 1) as u8);
            s.h_hist = [None; MAX_HORIZON];
            s.base_hist = [None; MAX_HORIZON];
        }
    }
    fn predict_at(&self, q: u8, obs: &[u8], act: Option<u16>) -> StatePred {
        let m = &self.model;
        let ro = &m.readouts[q as usize];
        let (pred, conf) = if ro.active_splits() >= 1 {
            ro.predict(&encode_xa(obs, m.cfg.obs_dim, act, m.cfg.num_actions))
        } else {
            m.heads[q as usize][0].predict()
        };
        StatePred {
            pred,
            conf,
            state: q,
        }
    }
    /// Read-only prediction matching `step_frozen(obs, act)` without mutating state or parameters.
    pub fn query(&self, obs: &[u8], act: Option<u16>) -> StatePred {
        let nq = self.model.graph.step(self.runtime.cur_q, obs).0;
        self.predict_at(nq, obs, act)
    }
    pub fn step_frozen(&mut self, obs: &[u8], act: Option<u16>) -> StatePred {
        self.runtime.cur_q = self.model.graph.step(self.runtime.cur_q, obs).0;
        self.predict_at(self.runtime.cur_q, obs, act)
    }
    pub fn select_action_frozen(&mut self, obs: &[u8]) -> Option<u16> {
        self.runtime.cur_q = self.model.graph.step(self.runtime.cur_q, obs).0;
        self.pick_best_action(self.runtime.cur_q, obs)
    }
    fn pick_best_action(&self, q: u8, obs: &[u8]) -> Option<u16> {
        let (mut best, mut lo) = (None::<(u16, f32, f32)>, 1.0f32);
        for a in 0..self.model.cfg.num_actions as u16 {
            let sp = self.predict_at(q, obs, Some(a));
            lo = lo.min(sp.pred);
            if best.is_none_or(|(_, bp, _)| sp.pred > bp) {
                best = Some((a, sp.pred, sp.conf));
            }
        }
        best.filter(|&(_, p, c)| (p >= 0.55 && c >= 0.20) || p - lo >= 0.20)
            .map(|(a, _, _)| a)
    }
    fn advance_all(&mut self, obs: &[u8], learn: bool) -> u8 {
        let (nq, br) = self.model.graph.step(self.runtime.cur_q, obs);
        if learn {
            if let Some(h) = self.model.edge_hits.get_mut(self.runtime.cur_q as usize) {
                h[br] = h[br].saturating_add(1);
            }
            for s in &mut self.model.shadows {
                s.cur_q = s.graph.step(s.cur_q, obs).0;
            }
            if self.runtime.probe_valid {
                for (pq, _, _) in &mut self.runtime.init_probes {
                    *pq = self.model.graph.step(*pq, obs).0;
                }
            }
        }
        self.runtime.cur_q = nq;
        self.runtime.ep_step = self.runtime.ep_step.saturating_add(1);
        nq
    }
    pub fn observe(&mut self, obs: &[u8], act: Option<u16>, target: f32) -> StatePred {
        let nq = self.advance_all(obs, true);
        let pre = self.predict_at(nq, obs, act);
        let pqs: Vec<u8> = self
            .runtime
            .init_probes
            .iter()
            .map(|&(q, _, _)| q)
            .collect();
        self.settle_step(nq, obs, act, target, &pqs);
        pre
    }
    pub fn step_control(
        &mut self,
        o: &[u8],
        pa: Option<u16>,
        rew: f32,
        exp: u32,
        lrn: bool,
    ) -> u16 {
        if let (Some((pq, po, pqs)), Some(a)) = (self.runtime.prev_ctrl.take(), pa)
            && lrn
        {
            self.settle_step(pq, &po, Some(a), rew, &pqs);
        }
        let nq = self.advance_all(o, lrn);
        let pqs: Vec<u8> = self
            .runtime
            .init_probes
            .iter()
            .map(|&(q, _, _)| q)
            .collect();
        self.runtime.prev_ctrl = Some((nq, o.to_vec(), pqs));
        if !(lrn && next_u32(&mut self.model.rng) % 100 < exp)
            && let Some(a) = self.pick_best_action(nq, o)
        {
            return a;
        }
        let na = self.model.cfg.num_actions.max(1);
        if lrn {
            (next_u32(&mut self.model.rng) as usize % na) as u16
        } else {
            0
        }
    }
    fn update_init_probes(&mut self, obs: &[u8], act: Option<u16>, yc: f32, pqs: &[u8]) {
        if !self.runtime.probe_valid || pqs.len() != self.runtime.init_probes.len() {
            return;
        }
        if self.runtime.ep_step <= 12 {
            for (i, &pq) in pqs.iter().enumerate() {
                let p = self.predict_at(pq, obs, act).pred;
                let e = &mut self.runtime.init_probes[i];
                e.1 += brier_loss(p, yc);
                e.2 += 1;
            }
        }
        if self.model.cfg.num_actions == 0 && self.runtime.ep_step == 8 {
            let cur_i = self.model.init_q as usize;
            let cur_l = self.runtime.init_probes[cur_i].1 / 8.0;
            if let Some((best, &(bq, bl, _))) = self
                .runtime
                .init_probes
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.1.total_cmp(&b.1.1))
                && best != cur_i
                && bl / 8.0 + 0.30 < cur_l
            {
                self.model.init_q = best as u8;
                self.model.init_loss.fill(0.25);
                self.model.init_loss[best] = bl / 8.0;
                self.runtime.cur_q = bq;
                self.runtime.h_hist = [None; MAX_HORIZON];
            }
        }
    }
    fn settle_step(&mut self, q: u8, obs: &[u8], act: Option<u16>, target: f32, pqs: &[u8]) {
        let yc = target.clamp(0.0, 1.0);
        if self.model.has_episodes {
            self.update_init_probes(obs, act, yc, pqs);
        }
        let (m, rt) = (&mut self.model, &mut self.runtime);
        let horizon = m.cfg.horizon;
        m.tick = m.tick.saturating_add(1);
        let main_entry = snap_heads(&m.heads, q);
        push_h_entry(&mut rt.h_hist, main_entry);
        let xa = encode_xa(obs, m.cfg.obs_dim, act, m.cfg.num_actions);
        let main_ro = m.readouts[q as usize].predict(&xa).0;
        let main_ro_active = m.readouts[q as usize].active_splits() >= 1;
        let mut promoted = None;
        for (si, sh) in m.shadows.iter_mut().enumerate() {
            let sq = sh.cur_q;
            let sh_entry = snap_heads(&sh.heads, sq);
            let base_entry = snap_heads(&sh.base_heads, q);
            push_h_entry(&mut sh.h_hist, sh_entry);
            push_h_entry(&mut sh.base_hist, base_entry);
            sh.counts.0 += 1;
            sh.counts.1 += u64::from(sq == sh.watch_q);
            let rp = sh.readouts[sq as usize].predict(&xa).0;
            if sh.counts.0 > SHADOW_WARMUP && sh.readouts[sq as usize].active_splits() >= 1 {
                sh.ro_test.observe(rp, main_ro, yc);
            }
            let _ = sh.readouts[sq as usize].observe(&xa, yc, true);
            for h in 0..horizon {
                if let (Some(se), Some(be), Some(me)) =
                    (sh.h_hist[h], sh.base_hist[h], rt.h_hist[h])
                {
                    let (ss, bs, ms) = (se.snaps[h], be.snaps[h], me.snaps[h]);
                    let mp = if h == 0 && main_ro_active {
                        main_ro
                    } else {
                        ms.pred
                    };
                    if sh.counts.0 > SHADOW_WARMUP
                        && ss.n_eff >= 3.0
                        && bs.n_eff >= 3.0
                        && (ss.pred - bs.pred).abs() >= DIST_MIN_DIFF
                    {
                        sh.h_vs_main[h].observe(ss.pred, mp, yc);
                        sh.h_vs_base[h].observe(ss.pred, bs.pred, yc);
                    }
                    sh.heads[se.q as usize][h].update(yc);
                    sh.base_heads[be.q as usize][h].update(yc);
                }
            }
            promoted = promoted.or_else(|| sh.is_promoted(horizon).then_some(si));
        }
        let _ = m.readouts[q as usize].observe(&xa, yc, true);
        for h in 0..horizon {
            if let Some(me) = rt.h_hist[h] {
                m.heads[me.q as usize][h].update(yc);
            }
        }
        if let Some(si) = promoted {
            let mut sh = m.shadows.swap_remove(si);
            let new_ns = sh.graph.0.len();
            for q in 0..m.heads.len().min(new_ns) {
                if sh.heads[q][0].n_eff < 6.0 && q as u8 != sh.watch_q {
                    sh.heads[q] = m.heads[q].clone();
                }
            }
            (m.graph, m.heads, m.readouts) = (sh.graph, sh.heads, sh.readouts);
            m.edge_hits = vec![[0, 0]; new_ns];
            m.init_loss.resize(new_ns, 0.25);
            m.recent_rejected.clear();
            (rt.cur_q, rt.h_hist, rt.probe_valid) = (sh.cur_q, sh.h_hist, false);
            m.shadows.clear();
            m.stats.promotions += 1;
            m.stats.max_states_seen = m.stats.max_states_seen.max(new_ns);
            return;
        }
        let base_sp = total_splits(&m.readouts);
        let has_act = m.cfg.num_actions > 0;
        let mut kept = Vec::with_capacity(m.shadows.len());
        for sh in m.shadows.drain(..) {
            if sh.is_alive(base_sp, horizon, has_act) {
                kept.push(sh);
            } else {
                let gh = sh.graph.hash64();
                if !m.recent_rejected.contains(&gh) {
                    if m.recent_rejected.len() >= MAX_REJECTED {
                        m.recent_rejected.remove(0);
                    }
                    m.recent_rejected.push(gh);
                }
            }
        }
        m.shadows = kept;
        if m.tick.is_multiple_of(40) {
            self.minimize_quotient();
        }
        if self.model.tick.is_multiple_of(6) && self.model.shadows.len() < MAX_SHADOWS {
            self.try_nominate();
        }
    }
    fn try_nominate(&mut self) {
        let m = &mut self.model;
        let ns = m.graph.0.len();
        if m.cfg.obs_dim == 0 {
            return;
        }
        let active_q = |q: usize| {
            m.heads[q][0].n_eff >= 6.0 || m.edge_hits[q][0].saturating_add(m.edge_hits[q][1]) >= 6
        };
        let mut rv = vec![0.0f32; ns];
        for q in 0..ns {
            let mut r = m.heads[q][..m.cfg.horizon]
                .iter()
                .fold(0.0f32, |a, h| a.max(h.brier_ema));
            for (_, p, _) in m.readouts[q].rules() {
                r = r.max(p * (1.0 - p));
            }
            if active_q(q) {
                rv[q] = r;
            }
        }
        // Backpropagate unresolved downstream residual along graph edges so upstream states
        // that dropped a delayed causal signal remain eligible for refinement.
        for _ in 0..ns {
            for q in 0..ns {
                if active_q(q) {
                    for dst in m.graph.0[q].targets() {
                        rv[q] = rv[q].max(0.60 * rv[dst as usize]);
                    }
                }
            }
        }
        let mut cands: Vec<(usize, f32)> = rv
            .into_iter()
            .enumerate()
            .filter(|&(_, r)| r >= 0.04)
            .collect();
        if cands.is_empty() {
            return;
        }
        cands.sort_by(|a, b| b.1.total_cmp(&a.1));
        let start_ci = if (next_u32(&mut m.rng) & 1) == 0 {
            0
        } else {
            next_u32(&mut m.rng) as usize % cands.len()
        };
        let has_live = |g: &StateGraph| m.shadows.iter().any(|s| s.graph == *g);
        let pick_fresh = |slice: &[(StateGraph, u8, Vec<u8>)], rng: &mut u64| -> Option<usize> {
            let fresh: Vec<usize> = slice
                .iter()
                .enumerate()
                .filter(|(_, (g, _, _))| !has_live(g) && !m.recent_rejected.contains(&g.hash64()))
                .map(|(i, _)| i)
                .collect();
            (!fresh.is_empty()).then(|| fresh[next_u32(rng) as usize % fresh.len()])
        };
        let mut fallback: Option<(u8, StateGraph, u8, Vec<u8>)> = None;
        for off in 0..cands.len() {
            let tgt = cands[(start_ci + off) % cands.len()].0 as u8;
            let mut fams: [Vec<(StateGraph, u8, Vec<u8>)>; 3] =
                [Vec::new(), Vec::new(), Vec::new()];
            if ns >= 2 {
                let (a, bc) = fams.split_at_mut(1);
                m.graph.push_structural_refinements(
                    tgt,
                    m.cfg.obs_dim,
                    m.cfg.max_states,
                    &m.edge_hits,
                    &mut a[0],
                    &mut bc[0],
                );
            }
            if ns < m.cfg.max_states {
                m.graph
                    .push_local_refinements(tgt, m.cfg.obs_dim, &mut fams[2]);
            }
            let avail: Vec<(usize, usize)> = fams
                .iter()
                .enumerate()
                .filter_map(|(fi, v)| pick_fresh(v, &mut m.rng).map(|idx| (fi, idx)))
                .collect();
            if !avail.is_empty() {
                let (fi, idx) = avail[next_u32(&mut m.rng) as usize % avail.len()];
                let (g, wq, rqs) = fams[fi].swap_remove(idx);
                let sh = ShadowAutomaton::new(g, self.runtime.cur_q, wq, &rqs, tgt, m);
                m.shadows.push(sh);
                return;
            }
            if fallback.is_none() {
                let any: Vec<(usize, usize)> = fams
                    .iter()
                    .enumerate()
                    .flat_map(|(fi, v)| {
                        v.iter()
                            .enumerate()
                            .filter(|(_, (g, _, _))| !has_live(g))
                            .map(move |(i, _)| (fi, i))
                    })
                    .collect();
                if !any.is_empty() {
                    let (fi, idx) = any[next_u32(&mut m.rng) as usize % any.len()];
                    let (g, wq, rqs) = fams[fi].swap_remove(idx);
                    fallback = Some((tgt, g, wq, rqs));
                }
            }
        }
        if let Some((tgt, g, wq, rqs)) = fallback {
            let sh = ShadowAutomaton::new(g, self.runtime.cur_q, wq, &rqs, tgt, m);
            m.shadows.push(sh);
        }
    }
    fn minimize_quotient(&mut self) {
        let (m, rt) = (&mut self.model, &mut self.runtime);
        let ns = m.graph.0.len();
        if ns < 2 {
            return;
        }
        let start = if m.has_episodes { m.init_q } else { rt.cur_q };
        let reach = m.graph.reachable_from(start);
        let active: Vec<usize> = (0..ns).filter(|&q| reach[q]).collect();
        let pruned = ns - active.len();
        let mut cls = vec![0u8; ns];
        let k = if m.cfg.enable_bisim {
            let ok = |q: usize| {
                m.heads[q][0].n_eff >= 10.0
                    && (m.readouts[q].active_splits() == 0 || m.heads[q][0].brier_ema < 0.01)
            };
            let mut reps = Vec::<usize>::new();
            for &q in &active {
                let close = |&r: &usize| {
                    let d = |h: usize| {
                        (m.heads[q][h].predict().0 - m.heads[r][h].predict().0).abs() < 0.12
                    };
                    ok(r) && (0..m.cfg.horizon).all(d)
                };
                cls[q] = ok(q)
                    .then(|| reps.iter().position(close))
                    .flatten()
                    .unwrap_or_else(|| {
                        reps.push(q);
                        reps.len() - 1
                    }) as u8;
            }
            let mut k = reps.len();
            for _ in 0..ns {
                let (mut sigs, mut nxt) = (Vec::new(), vec![0u8; ns]);
                for &q in &active {
                    let s = (cls[q], m.graph.0[q].remap(&cls));
                    nxt[q] = sigs.iter().position(|x| *x == s).unwrap_or_else(|| {
                        sigs.push(s);
                        sigs.len() - 1
                    }) as u8;
                }
                k = sigs.len();
                if nxt == cls {
                    break;
                }
                cls = nxt;
            }
            k
        } else {
            for (i, &q) in active.iter().enumerate() {
                cls[q] = i as u8;
            }
            active.len()
        };
        let merged = active.len() - k;
        if pruned == 0 && merged == 0 {
            return;
        }
        let f: Vec<_> = (0..k)
            .map(|c| *active.iter().find(|&&q| cls[q] == c as u8).unwrap())
            .collect();
        m.graph.0 = f.iter().map(|&r| m.graph.0[r].remap(&cls)).collect();
        m.heads = f.iter().map(|&r| m.heads[r].clone()).collect();
        m.readouts = f.iter().map(|&r| m.readouts[r].clone()).collect();
        m.init_loss = f.iter().map(|&r| m.init_loss[r]).collect();
        m.edge_hits = vec![[0, 0]; k];
        m.init_q = if reach[m.init_q as usize] {
            cls[m.init_q as usize]
        } else {
            0
        };
        rt.cur_q = if reach[rt.cur_q as usize] {
            cls[rt.cur_q as usize]
        } else {
            m.init_q
        };
        rt.h_hist = [None; MAX_HORIZON];
        rt.probe_valid = false;
        m.shadows.clear();
        m.recent_rejected.clear();
        m.stats.pruned_unreachable += pruned as u64;
        m.stats.bisim_merged += merged as u64;
    }
}
