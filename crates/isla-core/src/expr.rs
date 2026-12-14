//! Unified anonymous `FeaturePool` (observations + action lags) and Tier-1 think-only `ConceptPool`
//! supporting acyclic boolean compositions (`Xor`/`And`) and external predicate bindings (`OpCall`).

use serde::{Deserialize, Serialize};

pub fn next_u32(rng: &mut u64) -> u32 {
    *rng = rng
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*rng >> 32) as u32
}

pub fn bit(xs: &[u8], i: usize) -> u8 {
    u8::from(xs.get(i).copied().unwrap_or(0) != 0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConceptExpr {
    Xor(usize, usize),
    And(usize, usize),
    /// `(op_id, arity, arg0_idx, arg1_idx)` evaluated on anonymous numeric channels.
    OpCall(usize, u8, usize, usize),
}

impl ConceptExpr {
    pub fn eval_ops(self, xs: &[u8], ns: &[u32], op: &impl Fn(usize, &[u32]) -> bool) -> u8 {
        match self {
            Self::Xor(a, b) => u8::from(bit(xs, a) != bit(xs, b)),
            Self::And(a, b) => u8::from(bit(xs, a) != 0 && bit(xs, b) != 0),
            Self::OpCall(id, ar, a0, a1) => {
                let args = [
                    ns.get(a0).copied().unwrap_or(0),
                    ns.get(a1).copied().unwrap_or(0),
                ];
                u8::from(op(id, &args[..usize::from(ar).min(2)]))
            }
        }
    }
    fn deps(self) -> [Option<usize>; 2] {
        match self {
            Self::Xor(a, b) | Self::And(a, b) => [Some(a), Some(b)],
            Self::OpCall(..) => [None, None],
        }
    }
}

/// Tier-1 (`Think`) bounded concept reservoir with zero direct prediction or action effect.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConceptPool {
    slots: Vec<Option<(ConceptExpr, bool, u64)>>,
    rng: u64,
    op_cursor: usize,
    allow_recursive: bool,
}

impl ConceptPool {
    pub fn new(max_slots: usize, seed: u64) -> Self {
        Self {
            slots: vec![None; max_slots],
            rng: seed ^ 0xc0ce_9001,
            op_cursor: 0,
            allow_recursive: true,
        }
    }
    pub fn disable_recursion(&mut self) {
        self.allow_recursive = false;
    }
    pub fn has_empty(&self) -> bool {
        self.slots.iter().any(Option::is_none)
    }
    pub fn pinned_count(&self) -> usize {
        self.slots.iter().flatten().filter(|c| c.1).count()
    }
    pub fn eval_into(&self, ns: &[u32], op: &impl Fn(usize, &[u32]) -> bool, out: &mut Vec<u8>) {
        let start = out.len();
        out.resize(start + self.slots.len(), 0);
        for _ in 0..self.slots.len() {
            let mut changed = false;
            for (i, s) in self.slots.iter().enumerate() {
                if let Some((e, _, _)) = s {
                    let v = e.eval_ops(out, ns, op);
                    changed |= out[start + i] != v;
                    out[start + i] = v;
                }
            }
            if !changed {
                break;
            }
        }
    }
    pub fn sync_pins(&mut self, base: usize, used: &[usize]) {
        let roots: Vec<usize> = used.iter().filter_map(|&f| f.checked_sub(base)).collect();
        let pins: Vec<bool> = (0..self.slots.len())
            .map(|j| roots.iter().any(|&r| self.reaches(base, r, j)))
            .collect();
        for (s, p) in self.slots.iter_mut().zip(pins) {
            if let Some(c) = s {
                c.1 = p;
            }
        }
    }
    fn reaches(&self, b: usize, slot: usize, tgt: usize) -> bool {
        let (mut vis, mut stk) = (vec![false; self.slots.len()], vec![slot]);
        while let Some(u) = stk.pop() {
            if u == tgt {
                return true;
            }
            if u < vis.len() && !vis[u] {
                vis[u] = true;
                if let Some((e, _, _)) = self.slots[u] {
                    let ds = e.deps();
                    stk.extend(ds.into_iter().flatten().filter_map(|f| f.checked_sub(b)));
                }
            }
        }
        false
    }
    fn pick_slot(&self, t: u64, want_op: bool, allow_empty: bool) -> Option<usize> {
        let old = self.slots.iter().enumerate().filter_map(|(i, s)| {
            let (e, pin, ts) = (*s)?;
            let ok = !pin
                && t.saturating_sub(ts) >= 80
                && matches!(e, ConceptExpr::OpCall(..)) == want_op;
            ok.then_some((i, ts))
        });
        let aged = old.min_by_key(|&(_, ts)| ts).map(|(i, _)| i);
        if allow_empty && let Some(i) = self.slots.iter().position(Option::is_none) {
            return Some(i);
        }
        aged
    }
    fn place(&mut self, b: usize, tgt: usize, expr: ConceptExpr, t: u64) -> Option<Vec<usize>> {
        if self.slots.iter().flatten().any(|&(e, _, _)| e == expr) {
            return None;
        }
        let inv: Vec<usize> = (0..self.slots.len())
            .filter_map(|j| self.reaches(b, j, tgt).then_some(b + j))
            .collect();
        self.slots[tgt] = Some((expr, false, t));
        Some(inv)
    }
    fn rnd(&mut self, n: usize) -> usize {
        next_u32(&mut self.rng) as usize % n
    }

    /// Balances round-robin `OpCall` bindings against acyclic `Xor`/`And` compositions over raw
    /// bits and populated concept slots; returns all transitively invalidated feature indices.
    pub fn rotate(&mut self, t: u64, b: usize, d: (usize, usize), ars: &[usize]) -> Vec<usize> {
        let (raw_dim, num_dim) = d;
        let n_slots = self.slots.len();
        if n_slots == 0 {
            return Vec::new();
        }
        let mut ops = Vec::new();
        for (id, &ar) in ars.iter().enumerate() {
            for a0 in 0..num_dim {
                if ar == 1 {
                    ops.push(ConceptExpr::OpCall(id, 1, a0, 0));
                }
                for a1 in (0..num_dim).filter(|&x| ar == 2 && x != a0) {
                    ops.push(ConceptExpr::OpCall(id, 2, a0, a1));
                }
            }
        }
        let is_op = |c: &&(ConceptExpr, bool, u64)| matches!(c.0, ConceptExpr::OpCall(..));
        let n_op = self.slots.iter().flatten().filter(is_op).count();
        let cap = n_slots.div_ceil(1 + usize::from(raw_dim >= 2 || self.allow_recursive));
        let want_op = !ops.is_empty()
            && (n_op < ops.len().min(cap) || (ops.len() > n_op && self.rnd(2) == 0));
        if want_op && let Some(target) = self.pick_slot(t, true, n_op < cap) {
            for _ in 0..ops.len() {
                let expr = ops[self.op_cursor % ops.len()];
                self.op_cursor = self.op_cursor.wrapping_add(1);
                if let Some(inv) = self.place(b, target, expr, t) {
                    return inv;
                }
            }
        }
        let Some(target) = self.pick_slot(t, false, true) else {
            return Vec::new();
        };
        let xor_only = ars.is_empty() && num_dim == 0;
        let mut op_f = Vec::new();
        for (i, s) in self.slots.iter().enumerate() {
            let ok = self.allow_recursive
                && !xor_only
                && s.is_some_and(|(e, p, _)| matches!(e, ConceptExpr::OpCall(..)) || p);
            if ok && !self.reaches(b, i, target) {
                op_f.push(b + i);
            }
        }
        let raw: Vec<usize> = (0..raw_dim).collect();
        let all_f: Vec<usize> = (0..raw_dim).chain(op_f.iter().copied()).collect();
        let use_rec = !op_f.is_empty() && all_f.len() >= 2 && (raw_dim < 2 || self.rnd(2) == 0);
        let (pa, pb) = if use_rec {
            (&op_f[..], &all_f[..])
        } else if raw_dim >= 2 {
            (&raw[..], &raw[..])
        } else {
            return Vec::new();
        };
        for _ in 0..32 {
            let (x, y) = (pa[self.rnd(pa.len())], pb[self.rnd(pb.len())]);
            let (lo, hi) = (x.min(y), x.max(y));
            let e = if !xor_only && self.rnd(5) == 0 {
                ConceptExpr::And(lo, hi)
            } else {
                ConceptExpr::Xor(lo, hi)
            };
            if x != y
                && let Some(inv) = self.place(b, target, e, t)
            {
                return inv;
            }
        }
        Vec::new()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeatureConfig {
    pub raw_dim: usize,
    pub num_actions: usize,
    pub lag_steps: usize,
    pub max_concepts: usize,
    pub seed: u64,
}

/// Builds anonymous `[obs | action_lags | concepts]` without domain labels.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FeaturePool {
    cfg: FeatureConfig,
    action_history: Vec<Option<u16>>,
    concepts: ConceptPool,
}

impl FeaturePool {
    pub fn new(cfg: FeatureConfig) -> Self {
        Self {
            action_history: vec![None; cfg.lag_steps],
            concepts: ConceptPool::new(cfg.max_concepts, cfg.seed),
            cfg,
        }
    }
    pub fn base_dim(&self) -> usize {
        self.cfg.raw_dim + self.cfg.lag_steps * self.cfg.num_actions
    }
    pub fn max_concepts(&self) -> usize {
        self.cfg.max_concepts
    }
    pub fn has_empty_concept(&self) -> bool {
        self.concepts.has_empty()
    }
    pub fn disable_recursion(&mut self) {
        self.concepts.disable_recursion();
    }
    pub fn pinned_concepts(&self) -> usize {
        self.concepts.pinned_count()
    }
    pub fn sync_concepts(&mut self, tick: u64, used: &[usize], rot: bool) -> Vec<usize> {
        self.sync_concepts_ops(tick, used, 0, &[], rot)
    }
    pub fn sync_concepts_ops(
        &mut self,
        t: u64,
        u: &[usize],
        nd: usize,
        ars: &[usize],
        rot: bool,
    ) -> Vec<usize> {
        let base = self.base_dim();
        self.concepts.sync_pins(base, u);
        if rot {
            self.concepts.rotate(t, base, (self.cfg.raw_dim, nd), ars)
        } else {
            Vec::new()
        }
    }
    pub fn clear_continuity(&mut self) {
        self.action_history.fill(None);
    }
    pub fn advance(&mut self, act: Option<u16>) {
        if self.cfg.lag_steps > 0 {
            self.action_history.rotate_right(1);
            self.action_history[0] = act;
        }
    }
    pub fn encode(&self, obs: &[u8], act: Option<u16>) -> Vec<u8> {
        self.encode_ops(obs, &[], &|_, _| false, act)
    }
    pub fn encode_ops(
        &self,
        x: &[u8],
        ns: &[u32],
        op: &impl Fn(usize, &[u32]) -> bool,
        a: Option<u16>,
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.base_dim() + self.cfg.max_concepts);
        out.extend((0..self.cfg.raw_dim).map(|i| bit(x, i)));
        for lag in 0..self.cfg.lag_steps {
            let act = if lag == 0 && a.is_some() {
                a
            } else {
                self.action_history[lag - usize::from(a.is_some())]
            };
            out.extend((0..self.cfg.num_actions).map(|i| u8::from(act == Some(i as u16))));
        }
        self.concepts.eval_into(ns, op, &mut out);
        out
    }
}
