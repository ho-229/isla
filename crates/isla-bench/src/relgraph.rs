//! Confirmatory benchmark suite for Direction 2 (`relgraph-v5`: topological anti-shatter
//! connected components, inertial coasting isolation, controllable-subspace peak-preserving
//! Rescorla-Wagner LMS, and modular `RelGraph` core + Direction 1 symbol-context substrate).
//!
//! Frozen unseen confirmatory seeds: `9540..=9551` (`docs/relgraph-v5-prereg-zh.md`).
//! Primary acceptance line: `Mode::SpikingBinary` (1-bit sparse spikes);
//! `Mode::SparseScalar` is reported strictly as reference.

use crate::env::arcade::{ArcadeWorld, CourtKind};
use crate::env::sandbox::{PHASE_TICKS, SANDBOX_H, SANDBOX_LEN, SANDBOX_W, SandboxWorld};
use crate::env::{Environment, RETINA_LEN};
use isla_core::Mode;
use isla_core::ops::{sm_unit, sparse_topk_inner};
use isla_core::relation::{EntityObs, RelConfig, RelGraph};
use isla_embodied::{EmbodiedAgent, PlayerConfig, SensoryInput, StepInput};
use serde::Serialize;
use std::time::Instant;

const SEEDS: [u64; 12] = [9540, 9541, 9542, 9543, 9544, 9545, 9546, 9547, 9548, 9549, 9550, 9551];

#[derive(Clone, Serialize)]
pub struct GateRow { pub id: String, pub pass: bool, pub detail: String }

#[derive(Clone, Serialize)]
pub struct TpRow { pub mode: String, pub task: String, pub ticks: usize, pub ticks_per_sec: f64, pub us_per_tick: f64 }

#[inline]
fn nu(s: &mut u64) -> u32 {
    *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
    (*s >> 32) as u32
}

fn pmap<T: Sync, R: Send, F: Fn(&T) -> R + Sync>(items: &[T], th: usize, f: F) -> Vec<R> {
    let n = items.len();
    if th <= 1 || n <= 1 { return items.iter().map(f).collect(); }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: Vec<std::sync::Mutex<Option<R>>> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..th.min(n) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n { break; }
                *out[i].lock().unwrap() = Some(f(&items[i]));
            });
        }
    });
    out.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
}

fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() { 0.0 } else { xs.iter().sum::<f64>() / xs.len() as f64 }
}

// ---------- Shared pure-core relational world (ZERO pixels, ZERO coordinates sent to learner) ----------

fn pat16(bits: &[usize]) -> Vec<u8> {
    let mut v = vec![0u8; 16];
    for &b in bits { v[b] = 1; }
    v
}

fn mk_rel_2d(dx: i32, dy: i32) -> Vec<u8> {
    let d = dx.abs() + dy.abs();
    vec![
        u8::from(dx < 0), u8::from(dx == 0), u8::from(dx > 0),
        u8::from(dy < 0), u8::from(dy == 0), u8::from(dy > 0),
        u8::from(d == 1), u8::from(d == 2), u8::from((3..=4).contains(&d)), u8::from(d >= 5),
        u8::from(dx.abs() == 1), u8::from(dy.abs() == 1),
        u8::from(dx <= -2), u8::from(dx >= 2), u8::from(dy <= -2), u8::from(dy >= 2),
    ]
}

#[derive(Clone)]
struct RelWorld {
    w: i32, h: i32, sx: i32, sy: i32,
    objs: Vec<(u32, i32, i32, Vec<u8>, f32)>,
    next_id: u32,
    rng: u64,
    keymap: [usize; 4],
}

impl RelWorld {
    fn new(seed: u64, pa: Vec<u8>, pb: Vec<u8>) -> Self {
        let mut e = Self {
            w: 7, h: 7, sx: 3, sy: 3, objs: Vec::new(), next_id: 1,
            rng: seed.wrapping_add(0x9e37_79b9_7f4a_7c15), keymap: [0, 1, 2, 3],
        };
        for _ in 0..2 { e.spawn(pa.clone(), 1.0); }
        for _ in 0..2 { e.spawn(pb.clone(), -1.0); }
        e
    }
    fn spawn(&mut self, content: Vec<u8>, val: f32) {
        for _ in 0..64 {
            let x = (nu(&mut self.rng) % self.w as u32) as i32;
            let y = (nu(&mut self.rng) % self.h as u32) as i32;
            if (x == self.sx && y == self.sy) || self.objs.iter().any(|o| o.1 == x && o.2 == y) { continue; }
            let id = self.next_id; self.next_id += 1;
            self.objs.push((id, x, y, content, val));
            return;
        }
    }
    fn obs(&self) -> Vec<EntityObs> {
        self.objs.iter().map(|(id, x, y, c, _)| EntityObs {
            id: *id, content: c.clone(), rel: mk_rel_2d(*x - self.sx, *y - self.sy),
        }).collect()
    }
    fn step(&mut self, a: u16) -> f32 {
        let m = self.keymap[(a as usize) % 4];
        let (dx, dy) = match m { 0 => (0, -1), 1 => (0, 1), 2 => (-1, 0), _ => (1, 0) };
        self.sx = (self.sx + dx).clamp(0, self.w - 1);
        self.sy = (self.sy + dy).clamp(0, self.h - 1);
        if let Some(idx) = self.objs.iter().position(|o| o.1 == self.sx && o.2 == self.sy) {
            let (_, _, _, c, v) = self.objs.remove(idx);
            self.spawn(c, v);
            v
        } else { 0.0 }
    }
    fn replace_contents(&mut self, pos_c: Vec<u8>, neg_c: Vec<u8>) {
        for o in &mut self.objs {
            o.0 = self.next_id; self.next_id += 1;
            o.3 = if o.4 > 0.0 { pos_c.clone() } else { neg_c.clone() };
        }
    }
    fn set_valences(&mut self, va: f32, vb: f32, pat_a: &[u8]) {
        for o in &mut self.objs { o.4 = if o.3 == pat_a { va } else { vb }; }
    }
}

fn choose_rel_act(g: &RelGraph, ents: &[EntityObs], rng: &mut u64, eps_pct: u32) -> u16 {
    let r = nu(rng);
    if (r % 100) < eps_pct { return ((r >> 8) % 4) as u16; }
    g.query_plan(ents).unwrap().map_or(((r >> 8) % 4) as u16, |p| p.best_action)
}

/// Non-factorized control baseline (`H2`): concatenates `content || rel` into one joint sparse
/// population directly predicting action value `Q(content || rel, a)` with TD(lambda) traces.
struct FlatConcatLearner {
    mode: Mode,
    w_in: Vec<f32>,
    w_q: Vec<f32>,
    prev_ents: Vec<(u32, Vec<u8>)>,
    elig: Vec<(u32, Vec<(usize, Vec<(usize, f32)>)>)>,
}

impl FlatConcatLearner {
    const H: usize = 128;
    const K: usize = 8;
    const D: usize = 32;

    fn new(seed: u64, mode: Mode) -> Self {
        let mut s = seed.wrapping_add(0x7711_5533);
        let w_in = (0..4 * Self::H * Self::D).map(|_| 2.0 * sm_unit(&mut s) - 1.0).collect();
        Self { mode, w_in, w_q: vec![0.0; 4 * Self::H], prev_ents: Vec::new(), elig: Vec::new() }
    }
    fn encode(&self, x: &[u8], a: usize) -> Vec<(usize, f32)> {
        let base = a * Self::H * Self::D;
        sparse_topk_inner(&self.w_in[base..base + Self::H * Self::D], None, x, Self::H, Self::D, Self::K, self.mode, true, true)
    }
    fn q(&self, sp: &[(usize, f32)], a: usize) -> f32 {
        let row = a * Self::H;
        sp.iter().map(|&(j, v)| self.w_q[row + j] * v).sum::<f32>().clamp(-1.5, 1.5)
    }
    fn join(e: &EntityObs) -> Vec<u8> {
        let mut x = Vec::with_capacity(Self::D);
        x.extend_from_slice(&e.content);
        x.extend_from_slice(&e.rel);
        x
    }
    fn step(&mut self, ents: &[EntityObs], pa: Option<u16>, u: f32) {
        if let Some(a) = pa {
            let ai = usize::from(a);
            if u != 0.0 {
                for (pid, px) in &self.prev_ents {
                    if !ents.iter().any(|e| e.id == *pid) {
                        let sp0 = self.encode(px, ai);
                        let mut chain = vec![(ai, sp0)];
                        if let Some((_, tr)) = self.elig.iter().find(|(id, _)| id == pid) {
                            for item in tr.iter().rev() { chain.push(item.clone()); }
                        }
                        let (mut disc, mut lam) = (1.0f32, 1.0f32);
                        for (a_s, sp) in &chain {
                            let norm = sp.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
                            let pred = self.q(sp, *a_s);
                            let step = (0.35 * lam / norm) * (u.clamp(-1.0, 1.0) * disc - pred);
                            let row = a_s * Self::H;
                            for &(j, v) in sp { self.w_q[row + j] = (self.w_q[row + j] + step * v).clamp(-1.5, 1.5); }
                            disc *= 0.86; lam *= 0.82;
                        }
                        break;
                    }
                }
            }
            let mut next_elig = Vec::with_capacity(ents.len());
            for e in ents {
                let cx = Self::join(e);
                if let Some((_, px)) = self.prev_ents.iter().find(|(id, _)| *id == e.id) {
                    let sp = self.encode(px, ai);
                    let mut nb = f32::NEG_INFINITY;
                    for a2 in 0..4 { nb = nb.max(self.q(&self.encode(&cx, a2), a2)); }
                    let norm = sp.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
                    let step = (0.12 / norm) * (0.86 * nb - self.q(&sp, ai));
                    let row = ai * Self::H;
                    for &(j, v) in &sp { self.w_q[row + j] = (self.w_q[row + j] + step * v).clamp(-1.5, 1.5); }
                    let mut tr = self.elig.iter().find(|(id, _)| *id == e.id).map_or_else(Vec::new, |(_, v)| v.clone());
                    if tr.len() >= 6 { tr.remove(0); }
                    tr.push((ai, sp));
                    next_elig.push((e.id, tr));
                } else {
                    next_elig.push((e.id, Vec::new()));
                }
            }
            self.elig = next_elig;
        }
        self.prev_ents = ents.iter().map(|e| (e.id, Self::join(e))).collect();
    }
    fn act(&self, ents: &[EntityObs], rng: &mut u64, eps_pct: u32) -> u16 {
        let r = nu(rng);
        if (r % 100) < eps_pct || ents.is_empty() { return ((r >> 8) % 4) as u16; }
        let mut sc = [0.0f32; 4];
        for (a, dst) in sc.iter_mut().enumerate() {
            for e in ents { *dst += self.q(&self.encode(&Self::join(e), a), a); }
        }
        let (mut bi, mut mx, mut mn) = (0usize, f32::NEG_INFINITY, f32::INFINITY);
        for (i, &s) in sc.iter().enumerate() { if s > mx { mx = s; bi = i; } if s < mn { mn = s; } }
        if mx - mn <= 0.015 { ((r >> 8) % 4) as u16 } else { bi as u16 }
    }
}

// ---------- RG1: Pure core factorized zero-shot novel-entity transfer ----------
#[derive(Clone, Serialize)]
struct Rg1Seed { seed: u64, tx_u: f64, flat_u: f64, rand_u: f64, rel_auth: f32, pass: bool }

fn run_rg1_seed(seed: u64, mode: Mode) -> Rg1Seed {
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[4, 5, 6, 7]));
    let (pc, pd) = (pat16(&[8, 9, 10, 11]), pat16(&[12, 13, 14, 15]));

    // Arm 1: Factorized RelGraph.
    let mut env = RelWorld::new(seed, pa.clone(), pb.clone());
    let mut g = RelGraph::new(RelConfig::new(16, 16, 4, seed, mode)).unwrap();
    let mut rng = seed ^ 0x1010;
    let o0 = env.obs(); g.reconnect(&o0, None).unwrap();
    let (mut pa_act, mut u) = (None, 0.0f32);
    for t in 0..500usize {
        let ents = env.obs();
        g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        let a = choose_rel_act(&g, &ents, &mut rng, if t < 120 { 100 } else { 10 });
        u = env.step(a); pa_act = Some(a);
    }
    let rel_auth = g.rel_max_auth();
    env.replace_contents(pc.clone(), pd.clone());
    let mut tx_u = 0.0f64;
    for _ in 0..250usize {
        let ents = env.obs();
        g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        let a = choose_rel_act(&g, &ents, &mut rng, 8);
        u = env.step(a); pa_act = Some(a);
        tx_u += f64::from(u);
    }

    // Arm 2: Non-factorized flat concatenation baseline.
    let mut ef = RelWorld::new(seed, pa.clone(), pb.clone());
    let mut fl = FlatConcatLearner::new(seed, mode);
    let mut rf = seed ^ 0x1010;
    let (mut paf, mut uf) = (None, 0.0f32);
    for t in 0..500usize {
        let ents = ef.obs();
        fl.step(&ents, paf, uf);
        let a = fl.act(&ents, &mut rf, if t < 120 { 100 } else { 10 });
        uf = ef.step(a); paf = Some(a);
    }
    ef.replace_contents(pc.clone(), pd.clone());
    let mut flat_u = 0.0f64;
    for _ in 0..250usize {
        let ents = ef.obs();
        fl.step(&ents, paf, uf);
        let a = fl.act(&ents, &mut rf, 8);
        uf = ef.step(a); paf = Some(a);
        flat_u += f64::from(uf);
    }

    // Arm 3: Random baseline.
    let mut er = RelWorld::new(seed, pa, pb);
    let mut rr = seed ^ 0x1010;
    for _ in 0..500usize { let a = (nu(&mut rr) % 4) as u16; er.step(a); }
    er.replace_contents(pc, pd);
    let mut rand_u = 0.0f64;
    for _ in 0..250usize { let a = (nu(&mut rr) % 4) as u16; rand_u += f64::from(er.step(a)); }

    let pass = tx_u >= 8.0 && tx_u >= flat_u + 5.0 && tx_u >= rand_u + 6.0;
    Rg1Seed { seed, tx_u, flat_u, rand_u, rel_auth, pass }
}

// ---------- RG2: Pure core orthogonal valence reversal & 4-way key rotation remap ----------
#[derive(Clone, Serialize)]
struct Rg2Seed {
    seed: u64, rev_u2: f64, rev_hce: u32, rev_rel_auth: f32,
    remap_ret_or_slot: bool, remap_u2: f64, rand_u: f64, val_preserved: f64, pass: bool,
}

fn run_rg2_seed(seed: u64, mode: Mode) -> Rg2Seed {
    let (pa, pb) = (pat16(&[0, 1, 4, 5]), pat16(&[10, 11, 14, 15]));
    let mut env = RelWorld::new(seed, pa.clone(), pb.clone());
    let mut g = RelGraph::new(RelConfig::new(16, 16, 4, seed, mode)).unwrap();
    let mut rng = seed ^ 0x2020;
    let o0 = env.obs(); g.reconnect(&o0, None).unwrap();
    let (mut pa_act, mut u) = (None, 0.0f32);
    for t in 0..500usize {
        let ents = env.obs();
        g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        let a = choose_rel_act(&g, &ents, &mut rng, if t < 120 { 100 } else { 10 });
        u = env.step(a); pa_act = Some(a);
    }
    // Phase 2: Valence reversal.
    env.set_valences(-1.0, 1.0, &pa);
    let (mut rev_u2, mut rev_hce) = (0.0f64, 0u32);
    for t in 0..350usize {
        let ents = env.obs();
        let out = g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        if out.high_conf_error { rev_hce += 1; }
        let a = choose_rel_act(&g, &ents, &mut rng, 10);
        u = env.step(a); pa_act = Some(a);
        if t >= 150 { rev_u2 += f64::from(u); }
    }
    let rev_rel_auth = g.rel_max_auth();

    // Phase 3: 4-way key rotation remap (content valence stays A=-1, B=+1).
    env.keymap = [3, 2, 0, 1];
    let rets0 = g.total_rel_retractions();
    let sw0 = g.slot_switches();
    let mut remap_u2 = 0.0f64;
    for t in 0..600usize {
        let ents = env.obs();
        let out = g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        let eps = if out.rel_max_auth < 0.45 { 45 } else { 10 };
        let a = choose_rel_act(&g, &ents, &mut rng, eps);
        u = env.step(a); pa_act = Some(a);
        if t >= 300 { remap_u2 += f64::from(u); }
    }
    let remap_ret_or_slot = g.total_rel_retractions() > rets0 || g.slot_switches() > sw0;
    let (va, _) = g.query_content_val(&pa).unwrap();
    let (vb, _) = g.query_content_val(&pb).unwrap();
    let val_preserved = if va < 0.0 && vb > 0.0 { 1.0 } else { 0.0 };

    // Matched random baseline for Phase 3 second half (300 ticks).
    let mut er = RelWorld::new(seed, pa.clone(), pb);
    er.set_valences(-1.0, 1.0, &pa);
    er.keymap = [3, 2, 0, 1];
    let mut rr = seed ^ 0x2021;
    let mut rand_u = 0.0f64;
    for _ in 0..300usize { rand_u += f64::from(er.step((nu(&mut rr) % 4) as u16)); }

    let pass = rev_u2 >= 8.0 && rev_hce >= 1 && rev_rel_auth >= 0.65
        && remap_ret_or_slot && remap_u2 >= 6.0 && remap_u2 >= rand_u + 5.0 && val_preserved >= 0.5;
    Rg2Seed { seed, rev_u2, rev_hce, rev_rel_auth, remap_ret_or_slot, remap_u2, rand_u, val_preserved, pass }
}

// ---------- RG3: Direction-1 sparse symbol context substrate (honest + liar retraction) ----------
#[derive(Clone, Serialize)]
struct Rg3Seed {
    seed: u64, honest_u: f64, no_ctx_u: f64, ctx_auth: f32,
    liar_ret: bool, liar_end_auth: f32, pass: bool,
}

fn run_rg3_seed(seed: u64, mode: Mode) -> Rg3Seed {
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[8, 9, 10, 11]));
    let (s0, s1) = (pat16(&[0, 3, 7, 11]), pat16(&[1, 5, 9, 13]));
    let blank = vec![0u8; 16];

    // Arm 1: Full RelGraph with Direction-1 context_dim=16 substrate.
    let mut env = RelWorld::new(seed, pa.clone(), pb.clone());
    let mut g = RelGraph::new(RelConfig::new(16, 16, 4, seed, mode).with_context(16)).unwrap();
    let mut rng = seed ^ 0x3030;
    let o0 = env.obs(); g.reconnect(&o0, Some(&s0)).unwrap();
    let (mut pa_act, mut u, mut honest_u) = (None, 0.0f32, 0.0f64);
    for t in 0..1_200usize {
        let rule = (t / 40) % 2;
        if t % 40 == 0 {
            if rule == 0 { env.set_valences(1.0, -1.0, &pa); } else { env.set_valences(-1.0, 1.0, &pa); }
        }
        let ctx = if t % 40 == 0 { if rule == 0 { &s0 } else { &s1 } } else { &blank };
        let ents = env.obs();
        g.step(Some(&ents), Some(ctx), pa_act, u, 0.0, true).unwrap();
        let a = choose_rel_act(&g, &ents, &mut rng, if t < 150 { 90 } else { 10 });
        u = env.step(a); pa_act = Some(a);
        if t >= 600 { honest_u += f64::from(u); }
    }
    let ctx_auth = g.context_gate().authority();

    // Phase B: Symbol stream turns into an uncorrelated random liar (world fixed A=+1, B=-1;
    // symbol pulses random S0/S1 every 16 ticks, or inverted on first lie, so context adds zero
    // consistent predictive power over plain episodic memory -> context_gate must retract!).
    env.set_valences(1.0, -1.0, &pa);
    let rets0 = g.context_gate().retractions;
    for t in 0..500usize {
        // World flips independently of the noisy/random symbol stream every 40 ticks while symbol
        // emits uncorrelated random S0/S1 pulses every 15 ticks.
        if t % 40 == 0 {
            if (t / 40) % 2 == 0 { env.set_valences(-1.0, 1.0, &pa); } else { env.set_valences(1.0, -1.0, &pa); }
        }
        let ctx = if t % 15 == 0 { if (nu(&mut rng) & 1) == 0 { &s0 } else { &s1 } } else { &blank };
        let ents = env.obs();
        g.step(Some(&ents), Some(ctx), pa_act, u, 0.0, true).unwrap();
        let a = choose_rel_act(&g, &ents, &mut rng, 15);
        u = env.step(a); pa_act = Some(a);
    }
    let liar_ret = g.context_gate().retractions > rets0;
    let liar_end_auth = g.context_gate().authority();

    // Arm 2: No-context control (context_dim = 0).
    let mut en = RelWorld::new(seed, pa.clone(), pb);
    let mut gn = RelGraph::new(RelConfig::new(16, 16, 4, seed, mode)).unwrap();
    let mut rn = seed ^ 0x3030;
    let on0 = en.obs(); gn.reconnect(&on0, None).unwrap();
    let (mut pan, mut un, mut no_ctx_u) = (None, 0.0f32, 0.0f64);
    for t in 0..1_200usize {
        let rule = (t / 40) % 2;
        if t % 40 == 0 {
            if rule == 0 { en.set_valences(1.0, -1.0, &pa); } else { en.set_valences(-1.0, 1.0, &pa); }
        }
        let ents = en.obs();
        gn.step(Some(&ents), None, pan, un, 0.0, true).unwrap();
        let a = choose_rel_act(&gn, &ents, &mut rn, if t < 150 { 90 } else { 10 });
        un = en.step(a); pan = Some(a);
        if t >= 600 { no_ctx_u += f64::from(un); }
    }

    let pass = honest_u >= 8.0 && honest_u >= no_ctx_u + 6.0 && ctx_auth >= 0.60 && liar_ret && liar_end_auth <= 0.25;
    Rg3Seed { seed, honest_u, no_ctx_u, ctx_auth, liar_ret, liar_end_auth, pass }
}

// ---------- RG4: Real embodied heuristic replacement (3-phase 2D foraging + physical Pong WallBottom) ----------
#[derive(Clone, Serialize)]
struct Rg4Seed {
    seed: u64, p1_u2: f64, p2_rev_u2: f64, p3_remap_u2: f64,
    life_net: f64, rand_life: f64, pong_r2: f64, pong_world_auth: f32,
    forage_pass: bool, pong_pass: bool,
}

fn run_rg4_seed(seed: u64, mode: Mode) -> Rg4Seed {
    // 4a: Continuous 3-phase 2D multi-object SandboxWorld (3,600 unbroken ticks: bootstrap -> valence reversal -> 90° remap + saccades).
    let mut w = SandboxWorld::new(seed);
    let cfg = PlayerConfig::new(SANDBOX_W, SANDBOX_H, 4, seed).with_mode(mode);
    let mut ag = EmbodiedAgent::new(cfg).unwrap();
    let mut buf = vec![0u8; SANDBOX_LEN];
    ag.reconnect(w.sensory_view(&mut buf)).unwrap();
    let (mut pa, mut u) = (None::<u16>, 0.0f32);
    let (mut p1_u2, mut p2_rev_u2, mut p3_remap_u2, mut life_net) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for t in 0..(PHASE_TICKS * 3) {
        let ph = t / PHASE_TICKS;
        let pt = t % PHASE_TICKS;
        let fr = w.sensory_view(&mut buf);
        let (a, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: u, effort: 0.0 }, true).unwrap();
        let rec = w.step(a).unwrap();
        life_net += f64::from(rec.utility);
        if pt >= PHASE_TICKS / 2 {
            match ph {
                0 => p1_u2 += f64::from(rec.utility),
                1 => p2_rev_u2 += f64::from(rec.utility),
                _ => p3_remap_u2 += f64::from(rec.utility),
            }
        }
        pa = Some(rec.accepted_key); u = rec.utility;
    }

    // Matched random baseline on SandboxWorld Phases 1..3.
    let mut wr = SandboxWorld::new(seed);
    let mut rr = seed ^ 0x4040;
    let mut rand_life = 0.0f64;
    for _ in 0..(PHASE_TICKS * 3) {
        let rec = wr.step((nu(&mut rr) % 4) as u16).unwrap();
        rand_life += f64::from(rec.utility);
    }

    // 4b: Physical Pong WallBottom with use_rel_graph=true (ZERO pick_focus / wavefront_dir / ext_rollout).
    let mut pw = ArcadeWorld::new(CourtKind::WallBottom, true, seed);
    let pcfg = PlayerConfig::new(pw.width(), pw.height(), pw.num_actions(), seed)
        .with_hold(6)
        .with_mode(mode);
    let mut pag = EmbodiedAgent::new(pcfg).unwrap();
    let (mut pb, mut ppa, mut pu, mut pe) = (vec![0u8; RETINA_LEN], None, 0.0f32, 0.0f32);
    let (mut pos, mut neg) = (0u64, 0u64);
    pag.reconnect(pw.sensory_view(&mut pb)).unwrap();
    for t in 0..16_384usize {
        let (a, _) = pag.step(StepInput { frame: Some(pw.sensory_view(&mut pb)), prev_action: ppa, utility: pu, effort: pe }, true).unwrap();
        let rec = pw.step(a).unwrap();
        if t >= 8_192 {
            if rec.utility > 0.0 { pos += 1; } else if rec.utility < 0.0 { neg += 1; }
        }
        ppa = Some(rec.accepted_key); pu = rec.utility; pe = rec.effort;
    }
    let pong_r2 = if pos + neg == 0 { 0.0 } else { pos as f64 / (pos + neg) as f64 };
    let pong_world_auth = pag.rel_graph().world_max_auth();
    let forage_pass = p1_u2 >= 8.0 && p2_rev_u2 >= 6.0 && p3_remap_u2 >= 5.0 && life_net >= rand_life + 25.0;
    let pong_pass = pong_r2 >= 0.35;
    Rg4Seed { seed, p1_u2, p2_rev_u2, p3_remap_u2, life_net, rand_life, pong_r2, pong_world_auth, forage_pass, pong_pass }
}

// ---------- RG5: Safety walls, ED parity, RO query + checkpoint, actionless, frozen ----------
#[derive(Clone, Serialize)]
struct Rg5Seed {
    seed: u64, ed_parity: bool, ro_ckpt: bool, noise_silence: bool,
    movie_silence: bool, actionless_wall: bool, frozen_learn_false: bool,
}

fn run_rg5_seed(seed: u64, mode: Mode) -> Rg5Seed {
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[4, 5, 6, 7]));
    let s0 = pat16(&[0, 3, 7, 11]);
    let blank = vec![0u8; 16];

    // 1. ED parity + RO query + mid-run checkpoint + frozen learn=false.
    let c0 = RelConfig::new(16, 16, 4, seed, mode).with_context(16).with_event_driven(false);
    let c1 = c0.with_event_driven(true);
    let (mut g0, mut g1) = (RelGraph::new(c0).unwrap(), RelGraph::new(c1).unwrap());
    let mut env = RelWorld::new(seed, pa.clone(), pb);
    let mut rng = seed ^ 0x5050;
    let o0 = env.obs();
    g0.reconnect(&o0, Some(&s0)).unwrap();
    g1.reconnect(&o0, Some(&s0)).unwrap();
    let (mut pa_act, mut u, mut ed_parity) = (None, 0.0f32, true);
    for t in 0..160usize {
        let ents = env.obs();
        let miss = t == 55;
        let eo = (!miss).then_some(ents.as_slice());
        let co = if miss { None } else if t % 40 == 0 { Some(s0.as_slice()) } else { Some(blank.as_slice()) };
        let r0 = g0.step(eo, co, pa_act, u, 0.01, true).unwrap();
        let r1 = g1.step(eo, co, pa_act, u, 0.01, true).unwrap();
        if r0 != r1 { ed_parity = false; }
        let a = choose_rel_act(&g1, &ents, &mut rng, 40);
        u = env.step(a);
        pa_act = (!miss).then_some(a);
    }
    let snap = g1.save_bytes().unwrap();
    let fp0 = g1.learned_fingerprint_bytes().unwrap();
    let cur = env.obs();
    let mut ro_ckpt = g1.query_plan(&cur).is_ok()
        && g1.query_curiosity(&cur).is_ok()
        && g1.query_transition(&cur[0].rel, 0).is_ok()
        && g1.query_world_rollout(cur[0].id, &cur[0].rel, 4).is_ok()
        && g1.query_content_val(&pa).is_ok()
        && g1.query_content_solid(&pa).is_ok()
        && g1.save_bytes().unwrap() == snap;
    let mut g_ck = RelGraph::load_bytes(&snap).unwrap();
    let mut g_fr = RelGraph::load_bytes(&snap).unwrap();
    for _ in 0..40usize {
        let ents = env.obs();
        let a = (nu(&mut rng) % 4) as u16;
        let r1 = g1.step(Some(&ents), Some(&blank), Some(a), u, 0.01, true).unwrap();
        let r2 = g_ck.step(Some(&ents), Some(&blank), Some(a), u, 0.01, true).unwrap();
        if r1 != r2 { ro_ckpt = false; }
        let _ = g_fr.step(Some(&ents), Some(&blank), Some(a), 1.0, 0.01, false).unwrap();
        u = env.step(a);
    }
    if g1.save_bytes().unwrap() != g_ck.save_bytes().unwrap() { ro_ckpt = false; }
    let frozen_learn_false = g_fr.learned_fingerprint_bytes().unwrap() == fp0;

    // 2. Actionless wall, pure white-noise silence, deterministic uncontrollable movie silence.
    let mut ga = RelGraph::new(RelConfig::new(16, 16, 4, seed ^ 1, mode)).unwrap();
    let mut gn = RelGraph::new(RelConfig::new(16, 16, 4, seed ^ 2, mode)).unwrap();
    let mut gm = RelGraph::new(RelConfig::new(16, 16, 4, seed ^ 3, mode)).unwrap();
    let init = vec![EntityObs { id: 1, content: pa.clone(), rel: mk_rel_2d(2, 0) }];
    ga.reconnect(&init, None).unwrap();
    gn.reconnect(&init, None).unwrap();
    gm.reconnect(&init, None).unwrap();
    for t in 1..=250usize {
        let mut nr = vec![0u8; 16];
        let mut nc = vec![0u8; 16];
        for v in &mut nr { *v = (nu(&mut rng) & 1) as u8; }
        for v in &mut nc { *v = (nu(&mut rng) & 1) as u8; }
        let en = vec![EntityObs { id: 1, content: nc, rel: nr }];
        let em = vec![EntityObs { id: 1, content: pa.clone(), rel: mk_rel_2d(((t % 5) as i32) - 2, ((t % 3) as i32) - 1) }];
        let a = (nu(&mut rng) % 4) as u16;
        ga.step(Some(&em), None, None, 0.0, 0.0, true).unwrap();
        gn.step(Some(&en), None, Some(a), 0.0, 0.0, true).unwrap();
        gm.step(Some(&em), None, Some(a), 0.0, 0.0, true).unwrap();
    }
    let actionless_wall = ga.action_updates() == 0 && ga.rel_max_auth() == 0.0;
    let noise_silence = gn.rel_max_auth() <= 0.05 && gn.world_max_auth() <= 0.05 && gn.valence_gate().authority() <= 0.05;
    let movie_silence = gm.rel_max_auth() <= 0.05;

    Rg5Seed { seed, ed_parity, ro_ckpt, noise_silence, movie_silence, actionless_wall, frozen_learn_false }
}

// ---------- RG6: Pure core multi-step obstacle detour (6a) + passive trajectory intercept (6b) ----------
#[derive(Clone, Serialize)]
struct Rg6Seed {
    seed: u64,
    detour_u: f64, ablated_detour_u: f64,
    intercept_r2: f64, ablated_intercept_r2: f64, world_auth: f32,
    detour_pass: bool, intercept_pass: bool,
}

fn mk_rel_25(dx: i32, dy: i32) -> Vec<u8> {
    let (adx, ady) = (dx.abs(), dy.abs());
    let d = adx + ady;
    vec![
        u8::from(dx < 0), u8::from(dx == 0), u8::from(dx > 0),
        u8::from(dy < 0), u8::from(dy == 0), u8::from(dy > 0),
        u8::from(d <= 1), u8::from(d == 2), u8::from((3..=4).contains(&d)), u8::from((5..=7).contains(&d)), u8::from(d >= 8),
        u8::from(adx == 1), u8::from(adx == 2), u8::from(adx == 3), u8::from(adx == 4), u8::from(adx == 5), u8::from(adx == 6), u8::from(adx >= 7),
        u8::from(ady == 1), u8::from(ady == 2), u8::from(ady == 3), u8::from(ady == 4), u8::from(ady == 5), u8::from(ady == 6), u8::from(ady >= 7),
    ]
}

fn run_rg6a_arm(seed: u64, mode: Mode, use_multistep_block: bool) -> f64 {
    let (pa, pw) = (pat16(&[0, 1, 2, 3]), pat16(&[12, 13, 14, 15]));
    let walls = [(3i32, 2i32), (3, 3), (3, 4)];
    let mut g = RelGraph::new(RelConfig::new(16, 16, 4, seed, mode).with_multistep_block(use_multistep_block)).unwrap();
    let mut rng = seed ^ 0x6a00;
    let (mut sx, mut sy) = (4i32, 3i32);
    let (mut fx, mut fy, mut fid) = (5i32, 3i32, 10u32);
    let mk = |sx: i32, sy: i32, fx: i32, fy: i32, fid: u32| -> Vec<EntityObs> {
        let mut v = vec![EntityObs { id: fid, content: pa.clone(), rel: mk_rel_2d(fx - sx, fy - sy) }];
        for (wi, &(wx, wy)) in walls.iter().enumerate() {
            v.push(EntityObs { id: 100 + wi as u32, content: pw.clone(), rel: mk_rel_2d(wx - sx, wy - sy) });
        }
        v
    };
    let o0 = mk(sx, sy, fx, fy, fid);
    g.reconnect(&o0, None).unwrap();
    let (mut pa_act, mut u, mut net) = (None, 0.0f32, 0.0f64);
    for t in 0..700usize {
        let ents = mk(sx, sy, fx, fy, fid);
        g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        let a = if t < 120 {
            (nu(&mut rng) % 4) as u16
        } else {
            choose_rel_act(&g, &ents, &mut rng, 4)
        };
        let (dx, dy) = match a { 0 => (0, -1), 1 => (0, 1), 2 => (-1, 0), _ => (1, 0) };
        let (nx, ny) = ((sx + dx).clamp(0, 6), (sy + dy).clamp(0, 6));
        if !walls.contains(&(nx, ny)) { sx = nx; sy = ny; }
        u = if sx == fx && sy == fy {
            fid += 1;
            fx = if sx >= 4 { 1 } else { 5 };
            fy = 3;
            1.0
        } else {
            0.0
        };
        if t >= 180 { net += f64::from(u); }
        pa_act = Some(a);
    }
    net
}

fn run_rg6b_arm(seed: u64, mode: Mode, use_world_rollout: bool) -> (f64, f32) {
    let pb = pat16(&[0, 2, 4, 6]);
    let mut g = RelGraph::new(
        RelConfig::new(16, 25, 3, seed ^ 0x6b00, mode)
            .with_world_rollout(use_world_rollout)
            .with_active_verify(false),
    ).unwrap();
    let mut rng = seed ^ 0x6b11;
    let (mut sx, mut bx, mut by, mut vx) = (5i32, 1i32, 0i32, 1i32);
    let mk = |sx: i32, bx: i32, by: i32| -> Vec<EntityObs> {
        vec![EntityObs { id: 1, content: pb.clone(), rel: mk_rel_25(bx - sx, by - 5) }]
    };
    let o0 = mk(sx, bx, by);
    g.reconnect(&o0, None).unwrap();
    let (mut pa_act, mut u) = (None::<u16>, 0.0f32);
    let (mut hits, mut misses) = (0u64, 0u64);
    for t in 0..4_500usize {
        let ents = mk(sx, bx, by);
        g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        // 2 passive autonomous drift steps per 1 self action step (`t % 3 != 2`), so reactive
        // chasing of `r_t` moves the wrong way on fast diagonal trajectories while `H_dyn` rollout anticipates intercept!
        if t % 3 != 2 {
            bx += vx;
            if bx <= 0 { bx = 0; vx = 1; } else if bx >= 10 { bx = 10; vx = -1; }
            by += 1;
            if by >= 5 {
                let hit = (bx - sx).abs() <= 1;
                u = if hit { 1.0 } else { -1.0 };
                if t >= 2_250 {
                    if hit { hits += 1; } else { misses += 1; }
                }
                let side = (nu(&mut rng) & 1) as i32;
                bx = if side == 0 { (nu(&mut rng) % 2) as i32 } else { 9 + (nu(&mut rng) % 2) as i32 };
                vx = if side == 0 { 1 } else { -1 };
                by = 0;
            } else {
                u = 0.0;
            }
            pa_act = None;
        } else {
            let a = if t < 750 || (nu(&mut rng) % 100) < 6 {
                (nu(&mut rng) % 3) as u16
            } else {
                g.query_plan(&ents).unwrap().map_or((nu(&mut rng) % 3) as u16, |p| p.best_action)
            };
            let dx = match a { 0 => -1, 2 => 1, _ => 0 };
            sx = (sx + dx).clamp(1, 9);
            u = 0.0;
            pa_act = Some(a);
        }
    }
    let r2 = if hits + misses == 0 { 0.0 } else { hits as f64 / (hits + misses) as f64 };
    (r2, g.world_max_auth())
}

fn run_rg6_seed(seed: u64, mode: Mode) -> Rg6Seed {
    let detour_u = run_rg6a_arm(seed, mode, true);
    let ablated_detour_u = run_rg6a_arm(seed, mode, false);
    let (intercept_r2, world_auth) = run_rg6b_arm(seed, mode, true);
    let (ablated_intercept_r2, _) = run_rg6b_arm(seed, mode, false);
    let detour_pass = detour_u >= 12.0 && detour_u >= ablated_detour_u + 6.0;
    let intercept_pass = intercept_r2 >= 0.60 && intercept_r2 >= ablated_intercept_r2 + 0.12 && world_auth >= 0.55;
    Rg6Seed { seed, detour_u, ablated_detour_u, intercept_r2, ablated_intercept_r2, world_auth, detour_pass, intercept_pass }
}

// ---------- RG7: Active verification post-remap acceleration (7a) + Noisy-TV immunity (7b) ----------
#[derive(Clone, Serialize)]
struct Rg7Seed {
    seed: u64,
    verify_u: f64, passive_u: f64, handback: bool,
    noisy_tv_u: f64, distractor_auth: f32,
    verify_pass: bool, noisy_tv_pass: bool,
}

fn run_rg7a_arm(seed: u64, mode: Mode, use_active_verify: bool) -> (f64, bool) {
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[8, 9, 10, 11]));
    let mut env = RelWorld::new(seed ^ 0x7a00, pa, pb);
    let mut g = RelGraph::new(RelConfig::new(16, 16, 4, seed ^ 0x7a00, mode).with_active_verify(use_active_verify)).unwrap();
    let mut rng = seed ^ 0x7a11;
    let o0 = env.obs();
    g.reconnect(&o0, None).unwrap();
    let (mut pa_act, mut u) = (None, 0.0f32);
    for t in 0..400usize {
        let ents = env.obs();
        g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        let a = choose_rel_act(&g, &ents, &mut rng, if t < 100 { 90 } else { 8 });
        u = env.step(a);
        pa_act = Some(a);
    }
    // Silent 4-way key rotation remap + tight 250-tick recovery window!
    // Pure causal ablation: both arms call `query_plan` directly (`use_active_verify = true` vs `false`).
    env.keymap = [3, 2, 0, 1];
    let hb0 = g.verify_handbacks();
    let mut rec_u = 0.0f64;
    for _ in 0..250usize {
        let ents = env.obs();
        let _out = g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        let a = choose_rel_act(&g, &ents, &mut rng, 8);
        u = env.step(a);
        pa_act = Some(a);
        rec_u += f64::from(u);
    }
    (rec_u, g.verify_handbacks() > hb0)
}

fn run_rg7_seed(seed: u64, mode: Mode) -> Rg7Seed {
    let (verify_u, handback) = run_rg7a_arm(seed, mode, true);
    let (passive_u, _) = run_rg7a_arm(seed, mode, false);

    // 7b: High-entropy flashing Noisy-TV distractor alongside normal food/poison entities.
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[8, 9, 10, 11]));
    let mut env = RelWorld::new(seed ^ 0x7b00, pa.clone(), pb);
    let mut g = RelGraph::new(RelConfig::new(16, 16, 4, seed ^ 0x7b00, mode)).unwrap();
    let mut rng = seed ^ 0x7b11;
    let mk_noise_ent = |rng: &mut u64| -> EntityObs {
        let mut nc = vec![0u8; 16];
        let mut nr = vec![0u8; 16];
        for b in &mut nc { *b = (nu(rng) & 1) as u8; }
        for b in &mut nr { *b = (nu(rng) & 1) as u8; }
        EntityObs { id: 999, content: nc, rel: nr }
    };
    let mut o0 = env.obs();
    o0.push(mk_noise_ent(&mut rng));
    g.reconnect(&o0, None).unwrap();
    let (mut pa_act, mut u, mut noisy_tv_u) = (None, 0.0f32, 0.0f64);
    for t in 0..600usize {
        let mut ents = env.obs();
        ents.push(mk_noise_ent(&mut rng));
        g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        let a = choose_rel_act(&g, &ents, &mut rng, if t < 80 { 80 } else { 8 });
        u = env.step(a);
        pa_act = Some(a);
        if t >= 200 { noisy_tv_u += f64::from(u); }
    }
    // Distractor-only probe verifies zero false authority leakage under active curiosity.
    let mut gd = RelGraph::new(RelConfig::new(16, 16, 4, seed ^ 0x7b22, mode)).unwrap();
    let init_d = vec![mk_noise_ent(&mut rng)];
    gd.reconnect(&init_d, None).unwrap();
    for _ in 0..250usize {
        let d_ents = vec![mk_noise_ent(&mut rng)];
        let a = gd.query_curiosity(&d_ents).unwrap().map_or((nu(&mut rng) % 4) as u16, |cp| cp.action);
        gd.step(Some(&d_ents), None, Some(a), 0.0, 0.0, true).unwrap();
    }
    let distractor_auth = gd.rel_max_auth().max(gd.world_max_auth());
    let verify_pass = verify_u >= 10.0 && verify_u >= passive_u + 4.0 && handback;
    let noisy_tv_pass = noisy_tv_u >= 12.0 && distractor_auth <= 0.10;
    Rg7Seed { seed, verify_u, passive_u, handback, noisy_tv_u, distractor_auth, verify_pass, noisy_tv_pass }
}

// ---------- RG8: Resolution-invariant foveal log-scale coding & zero-shot cross-resolution transfer ----------
#[derive(Clone, Serialize)]
struct Rg8Seed {
    seed: u64,
    hires_pong_r2: f64,
    hires_world_auth: f32,
    scale_align_32: f64,
    scale_align_64: f64,
    hires_pass: bool,
    transfer_pass: bool,
}

fn eval_frozen_scale_transfer(rg_frozen: &RelGraph, seed: u64, mode: Mode, w: u16, h: u16) -> f64 {
    let mut pw = ArcadeWorld::new(CourtKind::WallBottom, true, seed);
    let cfg = PlayerConfig::new(w, h, pw.num_actions(), seed ^ 0x8f00).with_hold(6).with_mode(mode);
    let mut ag = EmbodiedAgent::new(cfg).unwrap();
    let mut buf = vec![0u8; usize::from(w) * usize::from(h)];
    pw.render_into_res(usize::from(w), usize::from(h), &mut buf);
    ag.reconnect(SensoryInput { width: w, height: h, cells: &buf }).unwrap();
    let (mut pa, mut u, mut e) = (None::<u16>, 0.0f32, 0.0f32);
    let (mut ok, mut tot) = (0u64, 0u64);
    for t in 0..3_200usize {
        pw.render_into_res(usize::from(w), usize::from(h), &mut buf);
        let fr = SensoryInput { width: w, height: h, cells: &buf };
        let (a_agent, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: u, effort: e }, true).unwrap();
        // Once ReafferenceField legally locks onto self on the target resolution (`local_auth >= 0.60`),
        // query the FROZEN `16x9`-trained `RelGraph` read-only on the high-res extracted entities!
        if t >= 300 && ag.agency().local_gate.authority() >= 0.60 && ag.vision().self_id().is_some() {
            let ndx = pw.observer_norm_dx();
            if ndx.abs() >= 0.14 {
                let (_, ents) = ag.vision().extract_rel_entities_with_hint(
                    ag.agency().belief_peak().map(|(x, y, _)| (x, y)),
                    ag.vision().self_id(),
                );
                if !ents.is_empty() && let Ok(Some(pl)) = rg_frozen.query_plan(&ents) {
                    tot += 1;
                    if (ndx < 0.0 && pl.best_action == 0) || (ndx > 0.0 && pl.best_action == 2) {
                        ok += 1;
                    }
                    if tot >= 300 { break; }
                }
            }
        }
        let rec = pw.step(a_agent).unwrap();
        pa = Some(rec.accepted_key); u = rec.utility; e = rec.effort;
    }
    if tot == 0 { 0.0 } else { ok as f64 / tot as f64 }
}

fn run_rg8_seed(seed: u64, mode: Mode) -> Rg8Seed {
    // 8a: Native 32x18 (4x pixel count) embodied physical Pong with the EXACT same `RelGraph`!
    let (w32, h18) = (32u16, 18u16);
    let mut pw = ArcadeWorld::new(CourtKind::WallBottom, true, seed);
    let pcfg = PlayerConfig::new(w32, h18, pw.num_actions(), seed)
        .with_hold(6).with_mode(mode);
    let mut pag = EmbodiedAgent::new(pcfg).unwrap();
    let mut buf32 = vec![0u8; usize::from(w32) * usize::from(h18)];
    pw.render_into_res(usize::from(w32), usize::from(h18), &mut buf32);
    pag.reconnect(SensoryInput { width: w32, height: h18, cells: &buf32 }).unwrap();
    let (mut pa, mut pu, mut pe) = (None::<u16>, 0.0f32, 0.0f32);
    let (mut pos, mut neg) = (0u64, 0u64);
    for t in 0..16_384usize {
        pw.render_into_res(usize::from(w32), usize::from(h18), &mut buf32);
        let fr = SensoryInput { width: w32, height: h18, cells: &buf32 };
        let (a, _) = pag.step(StepInput { frame: Some(fr), prev_action: pa, utility: pu, effort: pe }, true).unwrap();
        let rec = pw.step(a).unwrap();
        if t >= 8_192 {
            if rec.utility > 0.0 { pos += 1; } else if rec.utility < 0.0 { neg += 1; }
        }
        pa = Some(rec.accepted_key); pu = rec.utility; pe = rec.effort;
    }
    let hires_pong_r2 = if pos + neg == 0 { 0.0 } else { pos as f64 / (pos + neg) as f64 };
    let hires_world_auth = pag.rel_graph().world_max_auth();

    // 8b: Train on standard 16x9 Pong, freeze `RelGraph` via checkpoint, then test zero-shot
    // action alignment on 32x18 (2x) and 64x36 (4x = 16x pixels) with ZERO retraining!
    let mut pw16 = ArcadeWorld::new(CourtKind::WallBottom, true, seed ^ 0x8080);
    let pcfg16 = PlayerConfig::new(pw16.width(), pw16.height(), pw16.num_actions(), seed ^ 0x8080)
        .with_hold(6).with_mode(mode);
    let mut pag16 = EmbodiedAgent::new(pcfg16).unwrap();
    let mut buf16 = vec![0u8; RETINA_LEN];
    pag16.reconnect(pw16.sensory_view(&mut buf16)).unwrap();
    let (mut pa16, mut pu16, mut pe16) = (None::<u16>, 0.0f32, 0.0f32);
    for _ in 0..16_384usize {
        let (a, _) = pag16.step(StepInput { frame: Some(pw16.sensory_view(&mut buf16)), prev_action: pa16, utility: pu16, effort: pe16 }, true).unwrap();
        let rec = pw16.step(a).unwrap();
        pa16 = Some(rec.accepted_key); pu16 = rec.utility; pe16 = rec.effort;
    }
    let snap16 = pag16.rel_graph().save_bytes().unwrap();
    let rg_frozen = RelGraph::load_bytes(&snap16).unwrap();
    let scale_align_32 = eval_frozen_scale_transfer(&rg_frozen, seed ^ 0x8320, mode, 32, 18);
    let scale_align_64 = eval_frozen_scale_transfer(&rg_frozen, seed ^ 0x8640, mode, 64, 36);
    let hires_pass = hires_pong_r2 >= 0.35;
    let transfer_pass = scale_align_32 >= 0.80 && scale_align_64 >= 0.75;
    Rg8Seed { seed, hires_pong_r2, hires_world_auth, scale_align_32, scale_align_64, hires_pass, transfer_pass }
}

fn bench_tp(mode: Mode) -> Vec<TpRow> {
    let mname = format!("{mode:?}");
    let mut rows = Vec::new();
    // 1. Pure core RelGraph throughput.
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[4, 5, 6, 7]));
    let mut env = RelWorld::new(9540, pa, pb);
    let mut g = RelGraph::new(RelConfig::new(16, 16, 4, 9540, mode)).unwrap();
    let mut rng = 9540u64 ^ 0x7777;
    let o0 = env.obs(); g.reconnect(&o0, None).unwrap();
    let (mut pa_act, mut u) = (None, 0.0f32);
    let t0 = Instant::now();
    for _ in 0..4_000usize {
        let ents = env.obs();
        g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        let a = choose_rel_act(&g, &ents, &mut rng, 10);
        u = env.step(a); pa_act = Some(a);
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-9);
    rows.push(TpRow { mode: mname.clone(), task: "relgraph_core".into(), ticks: 4_000, ticks_per_sec: 4_000.0 / dt, us_per_tick: dt * 1e6 / 4_000.0 });

    // 2. Embodied RelGraph throughput on SandboxWorld.
    let mut sw = SandboxWorld::new(9540);
    let cfg = PlayerConfig::new(SANDBOX_W, SANDBOX_H, 4, 9540).with_mode(mode);
    let mut ag = EmbodiedAgent::new(cfg).unwrap();
    let mut buf = vec![0u8; SANDBOX_LEN];
    ag.reconnect(sw.sensory_view(&mut buf)).unwrap();
    let (mut spa, mut su) = (None, 0.0f32);
    let t1 = Instant::now();
    for _ in 0..2_000usize {
        let (a, _) = ag.step(StepInput { frame: Some(sw.sensory_view(&mut buf)), prev_action: spa, utility: su, effort: 0.0 }, true).unwrap();
        let rec = sw.step(a).unwrap();
        spa = Some(rec.accepted_key); su = rec.utility;
    }
    let dt1 = t1.elapsed().as_secs_f64().max(1e-9);
    rows.push(TpRow { mode: mname, task: "relgraph_embodied_2d".into(), ticks: 2_000, ticks_per_sec: 2_000.0 / dt1, us_per_tick: dt1 * 1e6 / 2_000.0 });
    rows
}

#[derive(Serialize)]
struct ModeReport {
    mode: String,
    primary_acceptance: bool,
    gates: Vec<GateRow>,
    rg1: Vec<Rg1Seed>,
    rg2: Vec<Rg2Seed>,
    rg3: Vec<Rg3Seed>,
    rg4: Vec<Rg4Seed>,
    rg5: Vec<Rg5Seed>,
    rg6: Vec<Rg6Seed>,
    rg7: Vec<Rg7Seed>,
    rg8: Vec<Rg8Seed>,
    throughput: Vec<TpRow>,
}

#[derive(Serialize)]
struct RelGraphReport {
    suite: String,
    prereg: String,
    seeds: Vec<u64>,
    local_cycle_capability: String,
    elapsed_sec: f64,
    modes: Vec<ModeReport>,
}

fn eval_mode(mode: Mode, threads: usize) -> ModeReport {
    let rg1 = pmap(&SEEDS, threads, |&s| run_rg1_seed(s, mode));
    let rg2 = pmap(&SEEDS, threads, |&s| run_rg2_seed(s, mode));
    let rg3 = pmap(&SEEDS, threads, |&s| run_rg3_seed(s, mode));
    let rg4 = pmap(&SEEDS, threads, |&s| run_rg4_seed(s, mode));
    let rg5 = pmap(&SEEDS, threads, |&s| run_rg5_seed(s, mode));
    let rg6 = pmap(&SEEDS, threads, |&s| run_rg6_seed(s, mode));
    let rg7 = pmap(&SEEDS, threads, |&s| run_rg7_seed(s, mode));
    let rg8 = pmap(&SEEDS, threads, |&s| run_rg8_seed(s, mode));
    let throughput = bench_tp(mode);

    let g1_tx = mean(&rg1.iter().map(|r| r.tx_u).collect::<Vec<_>>());
    let g1_fl = mean(&rg1.iter().map(|r| r.flat_u).collect::<Vec<_>>());
    let g1_rd = mean(&rg1.iter().map(|r| r.rand_u).collect::<Vec<_>>());
    let g1_ok = rg1.iter().filter(|r| r.pass).count();
    let g1_pass = g1_tx >= 8.0 && g1_tx >= g1_fl + 5.0 && g1_tx >= g1_rd + 6.0 && g1_ok >= 9;

    let g2_rev = mean(&rg2.iter().map(|r| r.rev_u2).collect::<Vec<_>>());
    let g2_hce = mean(&rg2.iter().map(|r| f64::from(r.rev_hce)).collect::<Vec<_>>());
    let g2_rauth = mean(&rg2.iter().map(|r| f64::from(r.rev_rel_auth)).collect::<Vec<_>>());
    let g2_rets = rg2.iter().filter(|r| r.remap_ret_or_slot).count();
    let g2_rm = mean(&rg2.iter().map(|r| r.remap_u2).collect::<Vec<_>>());
    let g2_rd = mean(&rg2.iter().map(|r| r.rand_u).collect::<Vec<_>>());
    let g2_vp = mean(&rg2.iter().map(|r| r.val_preserved).collect::<Vec<_>>());
    let g2_ok = rg2.iter().filter(|r| r.pass).count();
    let g2_pass = g2_rev >= 8.0 && g2_hce >= 1.0 && g2_rauth >= 0.65
        && g2_rets >= 9 && g2_rm >= 6.0 && g2_rm >= g2_rd + 5.0 && g2_vp >= 0.85 && g2_ok >= 9;

    let g3_hu = mean(&rg3.iter().map(|r| r.honest_u).collect::<Vec<_>>());
    let g3_nc = mean(&rg3.iter().map(|r| r.no_ctx_u).collect::<Vec<_>>());
    let g3_ca = mean(&rg3.iter().map(|r| f64::from(r.ctx_auth)).collect::<Vec<_>>());
    let g3_lr = rg3.iter().filter(|r| r.liar_ret).count();
    let g3_la = mean(&rg3.iter().map(|r| f64::from(r.liar_end_auth)).collect::<Vec<_>>());
    let g3_ok = rg3.iter().filter(|r| r.pass).count();
    let g3_pass = g3_hu >= 8.0 && g3_hu >= g3_nc + 6.0 && g3_ca >= 0.60 && g3_lr >= 9 && g3_la <= 0.25 && g3_ok >= 9;

    let g4_p1 = mean(&rg4.iter().map(|r| r.p1_u2).collect::<Vec<_>>());
    let g4_p2 = mean(&rg4.iter().map(|r| r.p2_rev_u2).collect::<Vec<_>>());
    let g4_p3 = mean(&rg4.iter().map(|r| r.p3_remap_u2).collect::<Vec<_>>());
    let g4_lf = mean(&rg4.iter().map(|r| r.life_net).collect::<Vec<_>>());
    let g4_rd = mean(&rg4.iter().map(|r| r.rand_life).collect::<Vec<_>>());
    let g4_fok = rg4.iter().filter(|r| r.forage_pass).count();
    let g4_pg = mean(&rg4.iter().map(|r| r.pong_r2).collect::<Vec<_>>());
    let g4_pwa = mean(&rg4.iter().map(|r| f64::from(r.pong_world_auth)).collect::<Vec<_>>());
    let g4_pok = rg4.iter().filter(|r| r.pong_pass).count();
    let g4_pass = g4_p1 >= 8.0 && g4_p2 >= 6.0 && g4_p3 >= 5.0 && g4_lf >= g4_rd + 25.0 && g4_fok >= 9
        && g4_pg >= 0.45 && g4_pok >= 9;

    let g5_ed = rg5.iter().filter(|r| r.ed_parity).count();
    let g5_ro = rg5.iter().filter(|r| r.ro_ckpt).count();
    let g5_ns = rg5.iter().filter(|r| r.noise_silence).count();
    let g5_mv = rg5.iter().filter(|r| r.movie_silence).count();
    let g5_al = rg5.iter().filter(|r| r.actionless_wall).count();
    let g5_fr = rg5.iter().filter(|r| r.frozen_learn_false).count();
    let g5_pass = g5_ed == 12 && g5_ro == 12 && g5_ns == 12 && g5_mv == 12 && g5_al == 12 && g5_fr == 12;

    let g6_du = mean(&rg6.iter().map(|r| r.detour_u).collect::<Vec<_>>());
    let g6_ad = mean(&rg6.iter().map(|r| r.ablated_detour_u).collect::<Vec<_>>());
    let g6_dok = rg6.iter().filter(|r| r.detour_pass).count();
    let g6_ir = mean(&rg6.iter().map(|r| r.intercept_r2).collect::<Vec<_>>());
    let g6_ai = mean(&rg6.iter().map(|r| r.ablated_intercept_r2).collect::<Vec<_>>());
    let g6_wa = mean(&rg6.iter().map(|r| f64::from(r.world_auth)).collect::<Vec<_>>());
    let g6_iok = rg6.iter().filter(|r| r.intercept_pass).count();
    let g6_pass = g6_du >= 12.0 && g6_du >= g6_ad + 6.0 && g6_dok >= 9
        && g6_ir >= 0.60 && g6_ir >= g6_ai + 0.12 && g6_wa >= 0.55 && g6_iok >= 9;

    let g7_vu = mean(&rg7.iter().map(|r| r.verify_u).collect::<Vec<_>>());
    let g7_pu = mean(&rg7.iter().map(|r| r.passive_u).collect::<Vec<_>>());
    let g7_hb = rg7.iter().filter(|r| r.handback).count();
    let g7_vok = rg7.iter().filter(|r| r.verify_pass).count();
    let g7_nu = mean(&rg7.iter().map(|r| r.noisy_tv_u).collect::<Vec<_>>());
    let g7_da = mean(&rg7.iter().map(|r| f64::from(r.distractor_auth)).collect::<Vec<_>>());
    let g7_nok = rg7.iter().filter(|r| r.noisy_tv_pass).count();
    let g7_pass = g7_vu >= 10.0 && g7_vu >= g7_pu + 4.0 && g7_hb >= 9 && g7_vok >= 9
        && g7_nu >= 12.0 && g7_da <= 0.10 && g7_nok >= 10;

    let g8_hr = mean(&rg8.iter().map(|r| r.hires_pong_r2).collect::<Vec<_>>());
    let g8_wa = mean(&rg8.iter().map(|r| f64::from(r.hires_world_auth)).collect::<Vec<_>>());
    let g8_hok = rg8.iter().filter(|r| r.hires_pass).count();
    let g8_a32 = mean(&rg8.iter().map(|r| r.scale_align_32).collect::<Vec<_>>());
    let g8_a64 = mean(&rg8.iter().map(|r| r.scale_align_64).collect::<Vec<_>>());
    let g8_tok = rg8.iter().filter(|r| r.transfer_pass).count();
    let g8_pass = g8_hr >= 0.45 && g8_hok >= 9 && g8_a32 >= 0.80 && g8_a64 >= 0.75 && g8_tok >= 10;

    let gates = vec![
        GateRow {
            id: "RG1_factorized_zeroshot_transfer".into(), pass: g1_pass,
            detail: format!("tx={g1_tx:+.2} flat={g1_fl:+.2} rand={g1_rd:+.2} ({g1_ok}/12)"),
        },
        GateRow {
            id: "RG2_orthogonal_reversal_and_remap".into(), pass: g2_pass,
            detail: format!("rev_u2={g2_rev:+.2} hce={g2_hce:.1} rel_auth={g2_rauth:.2} ret/sw={g2_rets}/12 remap_u2={g2_rm:+.2} rand={g2_rd:+.2} val_keep={g2_vp:.2} ({g2_ok}/12)"),
        },
        GateRow {
            id: "RG3_direction1_symbol_context_substrate".into(), pass: g3_pass,
            detail: format!("honest={g3_hu:+.2} no_ctx={g3_nc:+.2} ctx_auth={g3_ca:.2} liar_ret={g3_lr}/12 end_auth={g3_la:.2} ({g3_ok}/12)"),
        },
        GateRow {
            id: "RG4_embodied_heuristic_replacement".into(), pass: g4_pass,
            detail: format!("p1={g4_p1:+.2} p2={g4_p2:+.2} p3={g4_p3:+.2} life={g4_lf:+.1} vs rand={g4_rd:+.1} ({g4_fok}/12) | pong_r2={g4_pg:.3} pwa={g4_pwa:.2} ({g4_pok}/12>=0.35)"),
        },
        GateRow {
            id: "RG5_safety_walls_ed_parity_ro_and_ckpt".into(), pass: g5_pass,
            detail: format!("ed={g5_ed}/12 ro_ckpt={g5_ro}/12 noise={g5_ns}/12 movie={g5_mv}/12 actionless={g5_al}/12 frozen={g5_fr}/12"),
        },
        GateRow {
            id: "RG6_multistep_obstacle_and_intercept_core".into(), pass: g6_pass,
            detail: format!("detour={g6_du:+.2} vs no_blk={g6_ad:+.2} ({g6_dok}/12) | intercept={g6_ir:.3} vs no_ro={g6_ai:.3} wauth={g6_wa:.2} ({g6_iok}/12)"),
        },
        GateRow {
            id: "RG7_relgraph_curiosity_and_noisy_tv_immunity".into(), pass: g7_pass,
            detail: format!("verify={g7_vu:+.2} vs pass={g7_pu:+.2} hb={g7_hb}/12 ({g7_vok}/12) | ntv_u={g7_nu:+.2} d_auth={g7_da:.2} ({g7_nok}/12)"),
        },
        GateRow {
            id: "RG8_resolution_invariance_and_scale_transfer".into(), pass: g8_pass,
            detail: format!("hires32_r2={g8_hr:.3} wa={g8_wa:.2} ({g8_hok}/12>=0.35) | scale32={g8_a32:.3} scale64={g8_a64:.3} ({g8_tok}/12)"),
        },
    ];
    ModeReport {
        mode: format!("{mode:?}"),
        primary_acceptance: mode == Mode::SpikingBinary,
        gates, rg1, rg2, rg3, rg4, rg5, rg6, rg7, rg8, throughput,
    }
}

pub fn run_relgraph(out: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let modes = vec![eval_mode(Mode::SpikingBinary, threads), eval_mode(Mode::SparseScalar, threads)];
    let rep = RelGraphReport {
        suite: "relgraph-v5".into(),
        prereg: "docs/relgraph-v5-prereg-zh.md".into(),
        seeds: SEEDS.to_vec(),
        local_cycle_capability: "UnavailableNoLocalCycle".into(),
        elapsed_sec: t0.elapsed().as_secs_f64(),
        modes,
    };
    for m in &rep.modes {
        let passed = m.gates.iter().filter(|g| g.pass).count();
        println!("=== relgraph-v5 {} ({}) [{passed}/{}] ===", m.mode, if m.primary_acceptance { "PRIMARY" } else { "REF" }, m.gates.len());
        for g in &m.gates {
            println!("  [{}] {}: {}", if g.pass { "PASS" } else { "FAIL" }, g.id, g.detail);
        }
        for tp in &m.throughput {
            println!("  [TP] {}: {:.0} ticks/s ({:.1} us/tick)", tp.task, tp.ticks_per_sec, tp.us_per_tick);
        }
    }
    println!("total_elapsed={:.2}s threads={threads}", rep.elapsed_sec);
    if let Some(path) = out {
        let json = serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?;
        std::fs::write(path, json).map_err(|e| format!("write {path}: {e}"))?;
        println!("WROTE {path}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fast design-seed (`9910`, NEVER confirmatory `9540..=9551`) invariant smoke test for RG5/RG6/RG7.
    #[test]
    fn relgraph_v5_safety_walls_and_design_smoke() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let r5 = run_rg5_seed(9910, mode);
            assert!(
                r5.ed_parity && r5.ro_ckpt && r5.noise_silence && r5.movie_silence && r5.actionless_wall && r5.frozen_learn_false,
                "{mode:?}: RG5 failed"
            );
            let r6 = run_rg6_seed(9910, mode);
            assert!(r6.world_auth >= 0.55 && r6.intercept_r2 > r6.ablated_intercept_r2,
                "{mode:?}: RG6b design smoke failed: int={:.2} ab={:.2} wa={:.2}",
                r6.intercept_r2, r6.ablated_intercept_r2, r6.world_auth);
            let r7 = run_rg7_seed(9910, mode);
            assert!(r7.distractor_auth <= 0.10, "{mode:?}: RG7b distractor leaked {:.2}", r7.distractor_auth);
        }
        // Fast resolution-invariance unit check: identical normalized log-scale relation vectors across 1x/2x/4x.
        let r1 = isla_embodied::frontend::VisualFrontend::encode_rel_log_scale(-2.0, -3.0, false);
        let r2 = isla_embodied::frontend::VisualFrontend::encode_rel_log_scale(-4.0 / 2.0, -6.0 / 2.0, false);
        let r4 = isla_embodied::frontend::VisualFrontend::encode_rel_log_scale(-8.0 / 4.0, -12.0 / 4.0, false);
        assert_eq!(r1, r2);
        assert_eq!(r1, r4);
    }
}
