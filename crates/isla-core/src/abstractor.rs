//! Stage 2 recursive abstraction: step-counted expression AST, Tier-1 reusable `OpLibrary`,
//! idle zero-error anti-unification, and diversity-preserving MDL + compute frontier (`Abstractor`).

use crate::gate::{EvidenceGate, brier_loss};
use crate::learner::LeafStats;
use serde::{Deserialize, Serialize};

pub const MAX_VM_STEPS: u64 = 16_000;
const RECENT_CAP: usize = 80;
const MAX_FRONTIER: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    /// Step-counted shift-and-subtract remainder (`while a >= b && b > 0 { a -= b * 2^k }`).
    RepeatSub,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CmpOp {
    Eq,
    Lt,
    Le,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NumExpr {
    Arg(usize),
    Const(u32),
    Bin(BinOp, Box<NumExpr>, Box<NumExpr>),
}

impl NumExpr {
    pub fn bin(op: BinOp, a: Self, b: Self) -> Self {
        Self::Bin(op, Box::new(a), Box::new(b))
    }
    pub fn size(&self) -> usize {
        match self {
            Self::Arg(_) | Self::Const(_) => 1,
            Self::Bin(_, a, b) => 1 + a.size() + b.size(),
        }
    }
    pub fn eval(&self, args: &[u32], steps: &mut u64) -> Option<u32> {
        if *steps >= MAX_VM_STEPS {
            return None;
        }
        *steps += 1;
        match self {
            Self::Arg(i) => Some(args.get(*i).copied().unwrap_or(0)),
            Self::Const(c) => Some(*c),
            Self::Bin(op, a, b) => {
                let (mut av, bv) = (a.eval(args, steps)?, b.eval(args, steps)?);
                match op {
                    BinOp::Add => Some(av.saturating_add(bv)),
                    BinOp::Sub => Some(av.saturating_sub(bv)),
                    BinOp::Mul => Some(av.saturating_mul(bv)),
                    BinOp::RepeatSub => {
                        while bv > 0 && av >= bv && *steps < MAX_VM_STEPS {
                            let mut s = bv;
                            while s <= av - s && *steps < MAX_VM_STEPS {
                                s += s;
                                *steps += 1;
                            }
                            av -= s;
                            *steps += 1;
                        }
                        (bv == 0 || av < bv).then_some(av)
                    }
                }
            }
        }
    }
    fn first_const(&self) -> Option<u32> {
        match self {
            Self::Const(c) => Some(*c),
            Self::Arg(_) => None,
            Self::Bin(_, a, b) => a.first_const().or_else(|| b.first_const()),
        }
    }
    fn subst_const(&self, t: u32, v: usize) -> Self {
        match self {
            Self::Const(c) if *c == t => Self::Arg(v),
            Self::Arg(_) | Self::Const(_) => self.clone(),
            Self::Bin(op, a, b) => Self::bin(*op, a.subst_const(t, v), b.subst_const(t, v)),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BoolExpr {
    Const(bool),
    Cmp(CmpOp, NumExpr, NumExpr),
    Not(Box<BoolExpr>),
    And(Vec<BoolExpr>),
    Or(Vec<BoolExpr>),
    Call(usize, Vec<NumExpr>),
    Quant(bool, u32, Box<BoolExpr>, Box<BoolExpr>),
}

impl BoolExpr {
    pub fn not(x: Self) -> Self {
        Self::Not(Box::new(x))
    }
    pub fn quant(all: bool, start: u32, bound: Self, body: Self) -> Self {
        Self::Quant(all, start, Box::new(bound), Box::new(body))
    }
    pub fn size(&self) -> usize {
        match self {
            Self::Const(_) => 1,
            Self::Cmp(_, a, b) => 1 + a.size() + b.size(),
            Self::Not(x) => 1 + x.size(),
            Self::And(xs) | Self::Or(xs) => 1 + xs.iter().map(Self::size).sum::<usize>(),
            Self::Call(_, xs) => 1 + xs.iter().map(NumExpr::size).sum::<usize>(),
            Self::Quant(_, _, bound, body) => 2 + bound.size() + body.size(),
        }
    }
    /// Step-bounded evaluation returning `(Some(bool), vm_steps)` or `(None, vm_steps)` on timeout.
    pub fn eval(&self, args: &[u32], lib: &OpLibrary) -> (Option<bool>, u64) {
        let mut steps = 0u64;
        (self.eval_inner(args, lib, &mut steps), steps)
    }
    fn eval_inner(&self, args: &[u32], lib: &OpLibrary, steps: &mut u64) -> Option<bool> {
        if *steps >= MAX_VM_STEPS {
            return None;
        }
        *steps += 1;
        match self {
            Self::Const(b) => Some(*b),
            Self::Cmp(CmpOp::Eq, a, b) => Some(a.eval(args, steps)? == b.eval(args, steps)?),
            Self::Cmp(CmpOp::Lt, a, b) => Some(a.eval(args, steps)? < b.eval(args, steps)?),
            Self::Cmp(CmpOp::Le, a, b) => Some(a.eval(args, steps)? <= b.eval(args, steps)?),
            Self::Not(x) => Some(!x.eval_inner(args, lib, steps)?),
            Self::And(xs) | Self::Or(xs) => {
                let is_and = matches!(self, Self::And(_));
                for x in xs {
                    if x.eval_inner(args, lib, steps)? != is_and {
                        return Some(!is_and);
                    }
                }
                Some(is_and)
            }
            Self::Call(id, call_args) => {
                let vals: Option<Vec<u32>> =
                    call_args.iter().map(|e| e.eval(args, steps)).collect();
                lib.get(*id)?.1.eval_inner(&vals?, lib, steps)
            }
            Self::Quant(all, start, bound, body) => {
                let mut env = args.to_vec();
                env.push(*start);
                let (idx, mut v) = (env.len() - 1, *start);
                while *steps < MAX_VM_STEPS {
                    env[idx] = v;
                    if !bound.eval_inner(&env, lib, steps)? {
                        return Some(*all);
                    }
                    let r = body.eval_inner(&env, lib, steps)?;
                    if r != *all {
                        return Some(r);
                    }
                    v = v.checked_add(1)?;
                }
                None
            }
        }
    }
    fn anti_unify_param(&self, var_idx: usize) -> Option<(u32, Self)> {
        let k = self.first_const().filter(|&c| c >= 2)?;
        Some((k, self.subst_const(k, var_idx)))
    }
    fn first_const(&self) -> Option<u32> {
        match self {
            Self::Const(_) | Self::Quant(..) => None,
            Self::Cmp(_, a, b) => a.first_const().or_else(|| b.first_const()),
            Self::Not(x) => x.first_const(),
            Self::And(xs) | Self::Or(xs) => xs.iter().find_map(Self::first_const),
            Self::Call(_, xs) => xs.iter().find_map(NumExpr::first_const),
        }
    }
    fn subst_const(&self, t: u32, v: usize) -> Self {
        match self {
            Self::Const(_) | Self::Quant(..) => self.clone(),
            Self::Cmp(op, a, b) => Self::Cmp(*op, a.subst_const(t, v), b.subst_const(t, v)),
            Self::Not(x) => Self::not(x.subst_const(t, v)),
            Self::And(xs) => Self::And(xs.iter().map(|x| x.subst_const(t, v)).collect()),
            Self::Or(xs) => Self::Or(xs.iter().map(|x| x.subst_const(t, v)).collect()),
            Self::Call(id, xs) => Self::Call(*id, xs.iter().map(|x| x.subst_const(t, v)).collect()),
        }
    }
}

/// Tier-1 reusable library of prospectively validated parameterized predicates.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpLibrary {
    ops: Vec<(usize, BoolExpr)>,
}

impl OpLibrary {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn len(&self) -> usize {
        self.ops.len()
    }
    pub fn get(&self, id: usize) -> Option<&(usize, BoolExpr)> {
        self.ops.get(id)
    }
    pub fn promote(&mut self, arity: usize, expr: BoolExpr) -> usize {
        if let Some(id) = self.ops.iter().position(|(a, e)| *a == arity && *e == expr) {
            return id;
        }
        self.ops.push((arity, expr));
        self.ops.len() - 1
    }
    pub fn ids_with_arity(&self, arity: usize) -> Vec<usize> {
        let f = |(i, (a, _)): (usize, &(usize, BoolExpr))| (*a == arity).then_some(i);
        self.ops.iter().enumerate().filter_map(f).collect()
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProgramHyp {
    pub expr: BoolExpr,
    pub gate: EvidenceGate,
    pub prosp_obs: u64,
    pub prosp_err: f32,
    pub compute_ema: f32,
    pub ast_len: f32,
    pub is_compressed: bool,
}

impl ProgramHyp {
    pub fn new(expr: BoolExpr, is_compressed: bool) -> Self {
        let ast_len = expr.size() as f32;
        Self {
            expr,
            gate: EvidenceGate::new(),
            prosp_obs: 0,
            prosp_err: 0.0,
            compute_ema: ast_len,
            ast_len,
            is_compressed,
        }
    }
    pub fn mdl_cost(&self) -> f32 {
        self.ast_len + 20.0 * self.prosp_err + 0.05 * self.compute_ema
    }
    fn validated(&self, min_obs: u64, min_auth: f32) -> bool {
        let g = &self.gate;
        self.prosp_obs >= min_obs
            && g.authority() >= min_auth
            && g.brier_ema() + 0.02 < g.alt_brier_ema()
    }
}

/// Online program abstractor uniting prospective `EvidenceGate` validation, `OpLibrary` transfer,
/// zero-error idle anti-unification, diversity-preserving frontier, and active disagreement queries.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Abstractor {
    arity: usize,
    active: Option<BoolExpr>,
    base_prior: LeafStats,
    frontier: Vec<ProgramHyp>,
    recent: Vec<(Vec<u32>, bool)>,
    pub search_evals: u64,
    promoted_ops: Vec<usize>,
    tick: u64,
}

impl Abstractor {
    pub fn new(arity: usize) -> Self {
        Self {
            arity,
            base_prior: LeafStats::new(),
            ..Self::default()
        }
    }
    pub fn active_clone(&self) -> Option<BoolExpr> {
        self.active.clone()
    }
    pub fn promoted_count(&self) -> usize {
        self.promoted_ops.len()
    }
    pub fn is_falsified(&self, expr: &BoolExpr) -> bool {
        let f = &self.frontier;
        f.iter()
            .find(|h| &h.expr == expr)
            .is_none_or(|h| h.prosp_err >= 1.0)
    }
    pub fn slowest_survivor(&self) -> Option<&ProgramHyp> {
        self.frontier
            .iter()
            .filter(|h| h.validated(12, 0.35) && h.prosp_err < 0.5)
            .max_by(|a, b| a.compute_ema.total_cmp(&b.compute_ema))
    }
    pub fn inject_competitor(&mut self, expr: BoolExpr) {
        if !self.frontier.iter().any(|h| h.expr == expr) {
            self.frontier.push(ProgramHyp::new(expr, true));
        }
    }
    /// Unlabeled runtime compute profiling: updates `compute_ema` only, touching zero labels/gates.
    pub fn profile_compute(&mut self, inputs: &[Vec<u32>], lib: &OpLibrary) {
        for h in self.frontier.iter_mut().filter(|_| !inputs.is_empty()) {
            let sum: u64 = inputs.iter().map(|a| h.expr.eval(a, lib).1).sum();
            h.compute_ema = sum as f32 / inputs.len() as f32;
        }
    }
    pub fn predict(&self, args: &[u32], lib: &OpLibrary) -> (f32, u64) {
        let expr = self
            .best_hypothesis()
            .map(|h| &h.expr)
            .or(self.active.as_ref());
        expr.map_or((self.base_prior.predict().0, 1), |e| {
            let (b, s) = e.eval(args, lib);
            (b.map_or(0.5, f32::from), s)
        })
    }
    /// Strictly prospectively validated best hypothesis under `J(H)` (no bypass for unvalidated ops).
    pub fn best_hypothesis(&self) -> Option<&ProgramHyp> {
        self.frontier
            .iter()
            .filter(|h| h.validated(12, 0.35))
            .min_by(|a, b| a.mdl_cost().total_cmp(&b.mdl_cost()))
    }
    /// Strictly read-only active query selection over unlabeled candidates (`None` = Noisy-TV slot).
    pub fn select_query(&self, xs: &[Option<Vec<u32>>], lib: &OpLibrary) -> Option<(usize, f32)> {
        if self.frontier.is_empty() || xs.is_empty() {
            return None;
        }
        let mut ws: Vec<f32> = self
            .frontier
            .iter()
            .map(|h| (-4.0 * h.prosp_err).exp())
            .collect();
        let z = ws.iter().sum::<f32>().max(1e-12);
        ws.iter_mut().for_each(|w| *w /= z);
        xs.iter()
            .enumerate()
            .map(|(i, c)| {
                let var = c.as_ref().map_or(0.0, |a| {
                    let ps: Vec<f32> = self
                        .frontier
                        .iter()
                        .map(|h| h.expr.eval(a, lib).0.map_or(0.5, f32::from))
                        .collect();
                    let mu: f32 = ps.iter().zip(&ws).map(|(&p, &w)| p * w).sum();
                    ps.iter()
                        .zip(&ws)
                        .map(|(&p, &w)| w * (p - mu).powi(2))
                        .sum()
                });
                (i, var)
            })
            .min_by(|a, b| b.1.total_cmp(&a.1))
    }

    pub fn observe_query(&mut self, args: &[u32], y: bool, lib: &OpLibrary) {
        let yf = f32::from(y);
        let e_base = brier_loss(self.base_prior.predict().0, yf);
        for h in &mut self.frontier {
            let (hb, hs) = h.expr.eval(args, lib);
            let (hp, conf, wrong) = match hb {
                Some(b) => (f32::from(b), 0.90, b != y),
                None => (0.5, 0.0, true),
            };
            let eh = brier_loss(hp, yf);
            h.gate.observe(eh, e_base, conf, wrong);
            h.prosp_obs += 1;
            h.prosp_err += eh;
            h.compute_ema += (1.0 / h.prosp_obs as f32).max(0.05) * (hs as f32 - h.compute_ema);
        }
    }

    pub fn observe(&mut self, xs: &[u32], y: bool, lib: &mut OpLibrary, learn: bool) -> (f32, u64) {
        let (pred_p, steps) = self.predict(xs, lib);
        if !learn {
            return (pred_p, steps);
        }
        self.tick = self.tick.saturating_add(1);
        self.observe_query(xs, y, lib);
        for h in &self.frontier {
            if self.arity == 2
                && !h.is_compressed
                && h.ast_len >= 4.0
                && h.validated(20, 0.50)
                && h.gate.brier_ema() < 0.03
            {
                let id = lib.promote(self.arity, h.expr.clone());
                if !self.promoted_ops.contains(&id) {
                    self.promoted_ops.push(id);
                }
            }
        }
        if let Some(best) = self
            .frontier
            .iter()
            .filter(|h| h.validated(14, 0.35))
            .min_by(|a, b| a.gate.brier_ema().total_cmp(&b.gate.brier_ema()))
        {
            self.active = Some(best.expr.clone());
        }
        self.base_prior.update(f32::from(y));
        if self.recent.len() >= RECENT_CAP {
            self.recent.remove(0);
        }
        self.recent.push((xs.to_vec(), y));
        if self.recent.len() >= 12 && self.tick.is_multiple_of(8) {
            self.propose_from_recent(lib);
            self.prune_frontier();
        }
        (pred_p, steps)
    }

    /// Idle structural compression: anti-unifies `>= 3` repeated concrete clauses into generic
    /// bounded loops (`v <= k_max + 2`, `v < x`, `v * v <= x`), even when active error is 0%.
    pub fn compress_idle(&mut self, lib: &OpLibrary) -> usize {
        let Some(BoolExpr::And(clauses)) = self.active.clone() else {
            return 0;
        };
        let (mut groups, mut fixed) = (Vec::<(BoolExpr, Vec<u32>)>::new(), Vec::new());
        for c in &clauses {
            let Some((k, tmpl)) = c.anti_unify_param(self.arity) else {
                fixed.push(c.clone());
                continue;
            };
            match groups.iter_mut().find(|(t, _)| *t == tmpl) {
                Some((_, ks)) if !ks.contains(&k) => ks.push(k),
                Some(_) => {}
                None => groups.push((tmpl, vec![k])),
            }
        }
        let Some((tmpl, ks)) = groups
            .into_iter()
            .max_by_key(|(_, ks)| ks.len())
            .filter(|(_, ks)| ks.len() >= 3)
        else {
            return 0;
        };
        let (k_min, k_max) = (*ks.iter().min().unwrap(), *ks.iter().max().unwrap());
        let (v, x) = (NumExpr::Arg(self.arity), NumExpr::Arg(0));
        let bounds = [
            BoolExpr::Cmp(CmpOp::Le, v.clone(), NumExpr::Const(k_max + 2)),
            BoolExpr::Cmp(CmpOp::Lt, v.clone(), x.clone()),
            BoolExpr::Cmp(CmpOp::Le, NumExpr::bin(BinOp::Mul, v.clone(), v), x),
        ];
        let mut added = 0;
        for bound in bounds {
            let mut parts = fixed.clone();
            parts.push(BoolExpr::quant(true, k_min, bound, tmpl.clone()));
            let cand = if parts.len() == 1 {
                parts.remove(0)
            } else {
                BoolExpr::And(parts)
            };
            if !self.frontier.iter().any(|h| h.expr == cand)
                && self.eval_recent_errors(&cand, lib) == 0
            {
                self.frontier.push(ProgramHyp::new(cand, true));
                added += 1;
            }
        }
        self.prune_frontier();
        added
    }

    fn eval_recent_errors(&mut self, expr: &BoolExpr, lib: &OpLibrary) -> usize {
        self.search_evals += self.recent.len() as u64;
        self.recent
            .iter()
            .filter(|(a, y)| expr.eval(a, lib).0 != Some(*y))
            .count()
    }

    fn propose_from_recent(&mut self, lib: &OpLibrary) {
        let perfect = |h: &ProgramHyp| h.prosp_obs >= 8 && h.prosp_err == 0.0;
        if self.frontier.iter().any(perfect) {
            return;
        }
        let (mut best_ex, mut seed_expr, mut warming) =
            (self.recent.len(), self.active.clone(), false);
        for i in 0..self.frontier.len() {
            let expr = self.frontier[i].expr.clone();
            let (obs, ok_seed) = (
                self.frontier[i].prosp_obs,
                self.frontier[i].validated(12, 0.0) && !matches!(expr, BoolExpr::Quant(..)),
            );
            let e = self.eval_recent_errors(&expr, lib);
            if e < best_ex {
                (best_ex, warming) = (e, obs < 12);
                if ok_seed {
                    seed_expr = Some(expr);
                }
            }
        }
        if best_ex == 0 || warming {
            return;
        }
        let tiers = if self.arity == 2 {
            [self.gen_arity2(lib), Vec::new()]
        } else {
            self.gen_arity1(seed_expr.as_ref(), lib)
        };
        let mut best: Option<(BoolExpr, usize, usize)> = None;
        for (ti, cands) in tiers.into_iter().enumerate() {
            if ti == 1 && best.as_ref().is_some_and(|(_, e, _)| *e * 2 <= best_ex) {
                break;
            }
            for c in cands {
                if self.frontier.iter().any(|h| h.expr == c) {
                    continue;
                }
                let (e, sz) = (self.eval_recent_errors(&c, lib), c.size());
                if e < best_ex && best.as_ref().is_none_or(|(_, be, bs)| (e, sz) < (*be, *bs)) {
                    best = Some((c, e, sz));
                    if e == 0 {
                        break;
                    }
                }
            }
        }
        if let Some((expr, _, _)) = best {
            self.frontier.push(ProgramHyp::new(expr, false));
        }
    }

    fn gen_arity2(&self, lib: &OpLibrary) -> Vec<BoolExpr> {
        let (a, b, v) = (NumExpr::Arg(0), NumExpr::Arg(1), NumExpr::Arg(2));
        let mut out = Vec::new();
        let push_q = |out: &mut Vec<BoolExpr>, pa: BoolExpr, pb: BoolExpr| {
            let bnd = BoolExpr::Cmp(CmpOp::Le, v.clone(), a.clone());
            let both = BoolExpr::And(vec![pa, pb]);
            out.push(BoolExpr::quant(false, 2, bnd.clone(), both.clone()));
            out.push(BoolExpr::quant(true, 2, bnd, BoolExpr::not(both)));
        };
        for id in lib.ids_with_arity(2) {
            let call = BoolExpr::Call(id, vec![a.clone(), b.clone()]);
            out.push(call.clone());
            out.push(BoolExpr::not(call));
            let cv = |u: &NumExpr| BoolExpr::Call(id, vec![u.clone(), v.clone()]);
            push_q(&mut out, cv(&a), cv(&b));
        }
        for op in [BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::RepeatSub] {
            let ex = NumExpr::bin(op, a.clone(), b.clone());
            for rhs in [NumExpr::Const(0), NumExpr::Const(1), a.clone(), b.clone()] {
                out.push(BoolExpr::Cmp(CmpOp::Eq, ex.clone(), rhs.clone()));
                out.push(BoolExpr::Cmp(CmpOp::Lt, ex.clone(), rhs));
            }
            let z = NumExpr::Const(0);
            let pa = BoolExpr::Cmp(CmpOp::Eq, NumExpr::bin(op, a.clone(), v.clone()), z.clone());
            let pb = BoolExpr::Cmp(CmpOp::Eq, NumExpr::bin(op, b.clone(), v.clone()), z);
            push_q(&mut out, pa, pb);
        }
        out
    }

    fn gen_arity1(&self, seed: Option<&BoolExpr>, lib: &OpLibrary) -> [Vec<BoolExpr>; 2] {
        let x = NumExpr::Arg(0);
        let mut base = match seed {
            Some(BoolExpr::And(cs)) => cs.clone(),
            Some(e) => vec![e.clone()],
            None => Vec::new(),
        };
        let (mut tier1, mut tier2) = (Vec::new(), Vec::new());
        for i in 0..base.len() {
            if !matches!(base[i], BoolExpr::Or(_))
                && let Some(k) = base[i].first_const().filter(|&c| c >= 2)
            {
                let mut next = base.clone();
                let eq = BoolExpr::Cmp(CmpOp::Eq, x.clone(), NumExpr::Const(k));
                next[i] = BoolExpr::Or(vec![eq, base[i].clone()]);
                tier1.push(BoolExpr::And(next));
            }
        }
        let mut push_pair = |dst: &mut Vec<BoolExpr>, k: u32, raw: BoolExpr| {
            let eq = BoolExpr::Cmp(CmpOp::Eq, x.clone(), NumExpr::Const(k));
            for cl in [raw.clone(), BoolExpr::Or(vec![eq, raw])] {
                if base.len() < 6 && !base.contains(&cl) {
                    base.push(cl);
                    dst.push(BoolExpr::And(base.clone()));
                    base.pop();
                }
            }
        };
        for id in lib.ids_with_arity(2) {
            for k in 2..=12u32 {
                let c = BoolExpr::Call(id, vec![x.clone(), NumExpr::Const(k)]);
                push_pair(&mut tier1, k, BoolExpr::not(c));
            }
        }
        // Retain elementary arithmetic fallback whenever library reuse fails to cut error >= 50%.
        for k in 2..=7u32 {
            for op in [BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::RepeatSub] {
                let ex = NumExpr::bin(op, x.clone(), NumExpr::Const(k));
                let eq = BoolExpr::Cmp(CmpOp::Eq, ex, NumExpr::Const(0));
                push_pair(&mut tier2, k, BoolExpr::not(eq));
            }
        }
        [tier1, tier2]
    }

    fn prune_frontier(&mut self) {
        if self.frontier.len() <= MAX_FRONTIER {
            return;
        }
        let mut keep: Vec<bool> = self
            .frontier
            .iter()
            .map(|h| self.active.as_ref() == Some(&h.expr))
            .collect();
        let scores: [fn(&ProgramHyp) -> f32; 4] = [
            |h| h.prosp_err,
            ProgramHyp::mdl_cost,
            |h| (h.prosp_err < 1.0).then_some(h.ast_len).unwrap_or(1e9),
            |h| (h.prosp_err < 1.0).then_some(h.compute_ema).unwrap_or(1e9),
        ];
        for f in scores {
            if let Some((i, _)) = self
                .frontier
                .iter()
                .enumerate()
                .min_by(|a, b| f(a.1).total_cmp(&f(b.1)))
            {
                keep[i] = true;
            }
        }
        let mut kept = keep.iter().filter(|&&b| b).count();
        for (i, h) in self.frontier.iter().enumerate().rev() {
            let keep_extra = !keep[i] && h.prosp_err < 0.5 && (h.is_compressed || h.prosp_obs < 16);
            if kept < MAX_FRONTIER && keep_extra {
                keep[i] = true;
                kept += 1;
            }
        }
        self.frontier = self
            .frontier
            .drain(..)
            .zip(keep)
            .filter_map(|(h, k)| k.then_some(h))
            .collect();
    }
}
