//! Deterministic recursive predictive state discovery (`StateMachineLearner`).
//!
//! Starts from one equivalence class (`n_states = 1`), refines states via whole-shadow automata
//! (`Shift`, `Latch`, `Toggle`, and traversed incoming-edge splits) validated prospectively across
//! bounded multi-horizon futures (`H = 3`) and per-state conditional readouts (`HypothesisLearner`),
//! and minimizes via reachability + Moore bisimulation partition refinement.

use crate::expr::{bit, next_u32};
use crate::gate::{EvidenceGate, brier_loss};
use crate::learner::{HypothesisLearner, LeafStats, LearnerConfig};
use serde::{Deserialize, Serialize};

const HORIZON: usize = 3;
const MAX_SHADOWS: usize = 6;
const SHADOW_TTL: u64 = 720;
const SHADOW_IDLE_TTL: u64 = 240;
const SHADOW_DIST_TTL: u64 = 96;
const SHADOW_MIN_OBS: u64 = 32;
const SHADOW_WARMUP: u64 = 12;
const PROMOTE_AUTH: f32 = 0.30;

fn fresh_heads() -> [LeafStats; HORIZON] {
    std::array::from_fn(|_| LeafStats::new())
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
            Self::Branch(f, z, o) => {
                let (nz, no) = (map[z as usize], map[o as usize]);
                if nz == no {
                    Self::Always(nz)
                } else {
                    Self::Branch(f, nz, no)
                }
            }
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
    fn refine_feature(&self, tgt: u8, feat: u16, kind: u8) -> Option<Self> {
        let mut r = self.0.clone();
        let nq = r.len() as u8;
        if matches!(r[tgt as usize], TransRule::Branch(f, _, _) if f == feat && kind == 0) {
            return None;
        }
        let br = TransRule::Branch(feat, tgt, nq);
        r[tgt as usize] = br;
        r.push(match kind {
            0 => br,
            1 => TransRule::Always(nq),
            _ => TransRule::Branch(feat, nq, tgt),
        });
        Some(Self(r))
    }
    fn redirect_edge(&self, src: u8, br: usize, tgt: u8) -> Self {
        let mut r = self.0.clone();
        let nq = r.len() as u8;
        r.push(r[tgt as usize]);
        match &mut r[src as usize] {
            TransRule::Always(n) if *n == tgt => *n = nq,
            TransRule::Branch(_, z, _) if br == 0 && *z == tgt => *z = nq,
            TransRule::Branch(_, _, o) if br == 1 && *o == tgt => *o = nq,
            _ => {}
        }
        Self(r)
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
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ShadowAutomaton {
    graph: StateGraph,
    rt: StateRuntime,
    heads: Vec<[LeafStats; HORIZON]>,
    readouts: Vec<HypothesisLearner>,
    h_gates: [EvidenceGate; HORIZON],
    ro_gate: EvidenceGate,
    new_q: u8,
    counts: (u64, u64), // (obs, new_q_hits)
}

fn total_splits(rs: &[HypothesisLearner]) -> usize {
    rs.iter().map(HypothesisLearner::active_splits).sum()
}

impl ShadowAutomaton {
    fn new(graph: StateGraph, cur_q: u8, tgt: u8, m: &StateModel) -> Self {
        let (mut heads, mut readouts) = (m.heads.clone(), m.readouts.clone());
        heads[tgt as usize] = fresh_heads();
        heads.push(fresh_heads());
        readouts.push(m.readouts[tgt as usize].clone());
        Self {
            new_q: (graph.0.len() - 1) as u8,
            graph,
            rt: StateRuntime {
                cur_q,
                ..Default::default()
            },
            heads,
            readouts,
            h_gates: std::array::from_fn(|_| EvidenceGate::new()),
            ro_gate: EvidenceGate::new(),
            counts: (0, 0),
        }
    }
    fn is_promoted(&self) -> bool {
        let ok = |g: &EvidenceGate| {
            g.authority() >= PROMOTE_AUTH && g.brier_ema() + 0.025 < g.alt_brier_ema()
        };
        self.counts.0 >= SHADOW_MIN_OBS
            && self.counts.1 >= 8
            && (ok(&self.ro_gate) || self.h_gates.iter().any(ok))
    }
    fn is_alive(&self, base_sp: usize) -> bool {
        let dead = |g: &EvidenceGate| g.retractions > 0 || g.distinguishable >= SHADOW_DIST_TTL;
        let stuck = dead(&self.ro_gate) && self.h_gates.iter().all(dead);
        let sig = total_splits(&self.readouts) > base_sp
            || self.ro_gate.authority() >= 0.15
            || self.h_gates.iter().any(|g| g.authority() >= 0.15);
        self.counts.0 < SHADOW_TTL && !stuck && (self.counts.0 < SHADOW_IDLE_TTL || sig)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StateConfig {
    pub obs_dim: usize,
    pub num_actions: usize,
    pub max_states: usize,
    pub seed: u64,
}

impl StateConfig {
    pub fn new(obs_dim: usize, num_actions: usize, seed: u64) -> Self {
        Self {
            obs_dim,
            num_actions,
            max_states: 16,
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct StateModel {
    cfg: StateConfig,
    graph: StateGraph,
    heads: Vec<[LeafStats; HORIZON]>,
    readouts: Vec<HypothesisLearner>,
    shadows: Vec<ShadowAutomaton>,
    edge_hits: Vec<[u32; 2]>,
    stats: (u64, u64),
    tick: u64,
    rng: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct StateRuntime {
    cur_q: u8,
    q_hist: [Option<u8>; HORIZON],
    prev_ctrl: Option<(u8, Vec<u8>)>,
}

/// Online deterministic predictive state machine separating read-only `query`, parameter-invariant
/// `step_frozen`, and online learning `observe` / `step_control`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StateMachineLearner {
    model: StateModel,
    runtime: StateRuntime,
}

fn push_hist(hist: &mut [Option<u8>; HORIZON], q: u8) {
    hist.rotate_right(1);
    hist[0] = Some(q);
}

fn encode_xa(obs: &[u8], od: usize, act: Option<u16>, na: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(od + na);
    out.extend((0..od).map(|i| bit(obs, i)));
    out.extend((0..na).map(|i| u8::from(act == Some(i as u16))));
    out
}

fn obs_gate(g: &mut EvidenceGate, p: f32, alt: f32, c: f32, y: f32) {
    let w = (p >= 0.5) != (y >= 0.5);
    g.observe(brier_loss(p, y), brier_loss(alt, y), c, w);
}

impl StateMachineLearner {
    pub fn new(cfg: StateConfig) -> Self {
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
                stats: (0, 0),
                tick: 0,
                rng: cfg.seed ^ 0x57a7_9999,
            },
            runtime: StateRuntime::default(),
        }
    }
    pub fn n_states(&self) -> usize {
        self.model.graph.0.len()
    }
    pub fn current_state(&self) -> u8 {
        self.runtime.cur_q
    }
    pub fn stats(&self) -> (u64, u64) {
        self.model.stats
    }
    pub fn model_bytes(&self) -> Result<Vec<u8>, String> {
        crate::save_bytes(&self.model)
    }
    pub fn reset_runtime(&mut self) {
        self.runtime = StateRuntime::default();
    }
    pub fn reset_episode(&mut self) {
        self.reset_runtime();
        for s in &mut self.model.shadows {
            s.rt = StateRuntime::default();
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
    pub fn query(&self, obs: &[u8], act: Option<u16>) -> StatePred {
        self.predict_at(self.runtime.cur_q, obs, act)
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
                s.rt.cur_q = s.graph.step(s.rt.cur_q, obs).0;
            }
        }
        self.runtime.cur_q = nq;
        nq
    }
    pub fn observe(&mut self, obs: &[u8], act: Option<u16>, target: f32) -> StatePred {
        let nq = self.advance_all(obs, true);
        let pre = self.predict_at(nq, obs, act);
        self.settle_step(nq, obs, act, target);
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
        if let (Some((pq, po)), Some(a)) = (self.runtime.prev_ctrl.take(), pa)
            && lrn
        {
            self.settle_step(pq, &po, Some(a), rew);
        }
        let nq = self.advance_all(o, lrn);
        self.runtime.prev_ctrl = Some((nq, o.to_vec()));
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
    fn settle_step(&mut self, q: u8, obs: &[u8], act: Option<u16>, target: f32) {
        let (m, rt, yc) = (&mut self.model, &mut self.runtime, target.clamp(0.0, 1.0));
        m.tick = m.tick.saturating_add(1);
        push_hist(&mut rt.q_hist, q);
        let xa = encode_xa(obs, m.cfg.obs_dim, act, m.cfg.num_actions);
        let main_ro = m.readouts[q as usize].predict(&xa).0;
        let main_h: [f32; HORIZON] = std::array::from_fn(|h| {
            if h == 0 && m.readouts[q as usize].active_splits() >= 1 {
                main_ro
            } else {
                rt.q_hist[h].map_or(0.5, |qh| m.heads[qh as usize][h].predict().0)
            }
        });
        let mut promoted = None;
        for (si, sh) in m.shadows.iter_mut().enumerate() {
            let sq = sh.rt.cur_q;
            push_hist(&mut sh.rt.q_hist, sq);
            sh.counts.0 += 1;
            sh.counts.1 += u64::from(sq == sh.new_q);
            let (rp, rc) = sh.readouts[sq as usize].predict(&xa);
            if sh.counts.0 > SHADOW_WARMUP {
                obs_gate(&mut sh.ro_gate, rp, main_ro, rc, yc);
            }
            let _ = sh.readouts[sq as usize].observe(&xa, yc, true);
            for (h, q_opt) in sh.rt.q_hist.into_iter().enumerate() {
                if let Some(sqh) = q_opt {
                    let cell = &mut sh.heads[sqh as usize][h];
                    if sh.counts.0 > SHADOW_WARMUP && cell.n_eff >= 3.0 && rt.q_hist[h].is_some() {
                        let (sp, sc) = cell.predict();
                        obs_gate(&mut sh.h_gates[h], sp, main_h[h], sc, yc);
                    }
                    cell.update(yc);
                }
            }
            promoted = promoted.or_else(|| sh.is_promoted().then_some(si));
        }
        let _ = m.readouts[q as usize].observe(&xa, yc, true);
        for (h, q_opt) in rt.q_hist.into_iter().enumerate() {
            if let Some(qh) = q_opt {
                m.heads[qh as usize][h].update(yc);
            }
        }
        if let Some(si) = promoted {
            let sh = m.shadows.swap_remove(si);
            (m.graph, m.heads, m.readouts) = (sh.graph, sh.heads, sh.readouts);
            m.edge_hits = vec![[0, 0]; m.graph.0.len()];
            (rt.cur_q, rt.q_hist) = (sh.rt.cur_q, sh.rt.q_hist);
            m.shadows.clear();
            m.stats.0 += 1;
            return;
        }
        let base_sp = total_splits(&m.readouts);
        m.shadows.retain(|s| s.is_alive(base_sp));
        if m.tick.is_multiple_of(40) {
            self.minimize_quotient();
        }
        if self.model.tick.is_multiple_of(16) && self.model.shadows.len() < MAX_SHADOWS {
            self.try_nominate();
        }
    }
    fn try_nominate(&mut self) {
        let m = &mut self.model;
        let ns = m.graph.0.len();
        if ns >= m.cfg.max_states || m.cfg.obs_dim == 0 {
            return;
        }
        let mut cands = Vec::new();
        for q in 0..ns {
            let mut rv = m.heads[q].iter().fold(0.0f32, |a, h| a.max(h.brier_ema));
            for (_, p, _) in m.readouts[q].rules() {
                rv = rv.max(p * (1.0 - p));
            }
            if m.heads[q][0].n_eff >= 6.0 && rv >= 0.04 {
                cands.push((q, rv));
            }
        }
        if cands.is_empty() {
            return;
        }
        let pick_i = next_u32(&mut m.rng) as usize % cands.len();
        cands.sort_by(|a, b| b.1.total_cmp(&a.1));
        let ci = usize::from((next_u32(&mut m.rng) & 1) != 0) * pick_i;
        let tgt = cands[ci].0 as u8;
        let has = |g: &StateGraph| m.shadows.iter().any(|s| s.graph == *g);
        let mut props = Vec::new();
        if ns >= 2 {
            let inc = m.graph.incoming_traversed(tgt, &m.edge_hits);
            let ok_inc = inc.len() >= 2;
            for (s, b) in inc.into_iter().filter(|_| ok_inc) {
                let g = m.graph.redirect_edge(s, b, tgt);
                if !has(&g) {
                    props.push(g);
                }
            }
        }
        let edge_n = props.len();
        for f in 0..m.cfg.obs_dim as u16 {
            for k in 0..3u8 {
                if let Some(g) = m.graph.refine_feature(tgt, f, k)
                    && !has(&g)
                {
                    props.push(g);
                }
            }
        }
        if props.is_empty() {
            return;
        }
        let pn = if edge_n > 0 && next_u32(&mut m.rng) % 4 < 3 {
            edge_n
        } else {
            props.len()
        };
        let idx = next_u32(&mut m.rng) as usize % pn;
        let sh = ShadowAutomaton::new(props.swap_remove(idx), self.runtime.cur_q, tgt, m);
        m.shadows.push(sh);
    }
    fn minimize_quotient(&mut self) {
        let (m, rt) = (&mut self.model, &mut self.runtime);
        let ns = m.graph.0.len();
        if ns < 2 {
            return;
        }
        let start = if m.cfg.num_actions > 0 { 0 } else { rt.cur_q };
        let reach = m.graph.reachable_from(start);
        let active: Vec<usize> = (0..ns).filter(|&q| reach[q]).collect();
        let ok = |q: usize| m.heads[q][0].n_eff >= 10.0 && m.readouts[q].active_splits() == 0;
        let (mut cls, mut reps) = (vec![0u8; ns], Vec::<usize>::new());
        for &q in &active {
            let close = |&r: &usize| {
                let d =
                    |h: usize| (m.heads[q][h].predict().0 - m.heads[r][h].predict().0).abs() < 0.12;
                ok(r) && (0..HORIZON).all(d)
            };
            cls[q] = ok(q)
                .then(|| reps.iter().position(close))
                .flatten()
                .unwrap_or_else(|| {
                    reps.push(q);
                    reps.len() - 1
                }) as u8;
        }
        let mut k = 0usize;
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
        if k >= ns {
            return;
        }
        let f: Vec<_> = (0..k)
            .map(|c| *active.iter().find(|&&q| cls[q] == c as u8).unwrap())
            .collect();
        m.graph.0 = f.iter().map(|&r| m.graph.0[r].remap(&cls)).collect();
        m.heads = f.iter().map(|&r| m.heads[r].clone()).collect();
        m.readouts = f.iter().map(|&r| m.readouts[r].clone()).collect();
        m.edge_hits = vec![[0, 0]; k];
        rt.cur_q = cls[rt.cur_q as usize];
        rt.q_hist = rt.q_hist.map(|s| s.map(|q| cls[q as usize]));
        m.shadows.clear();
        m.stats.1 += (ns - k) as u64;
    }
}
