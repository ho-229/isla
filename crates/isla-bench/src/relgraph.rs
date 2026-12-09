//! Confirmatory benchmark suite for Direction 2 (`relgraph-v1`, pure core `RelGraph` + embodied
//! heuristic replacement + Direction 1 symbol-context substrate).
//!
//! Frozen unseen confirmatory seeds: `9140..=9151` (`docs/relgraph-v1-prereg-zh.md`).
//! Primary acceptance line: `Mode::SpikingBinary` (1-bit sparse spikes);
//! `Mode::SparseScalar` is reported strictly as reference.

use crate::env::arcade::{ArcadeWorld, CourtKind};
use crate::env::sandbox::{PHASE_TICKS, SANDBOX_H, SANDBOX_LEN, SANDBOX_W, SandboxWorld};
use crate::env::{Environment, RETINA_LEN};
use crate::regress::{GateRow, TpRow, nu, pmap};
use isla_core::graph::Mode;
use isla_core::ops::{sm_unit, sparse_topk_inner};
use isla_core::relation::{EntityObs, RelConfig, RelGraph};
use isla_embodied::{EmbodiedAgent, PlayerConfig, StepInput};
use serde::Serialize;
use std::time::Instant;

const SEEDS: [u64; 12] = [9140, 9141, 9142, 9143, 9144, 9145, 9146, 9147, 9148, 9149, 9150, 9151];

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
    life_net: f64, rand_life: f64, pong_r2: f64,
    forage_pass: bool, pong_pass: bool,
}

fn run_rg4_seed(seed: u64, mode: Mode) -> Rg4Seed {
    // 4a: Continuous 3-phase 2D multi-object SandboxWorld (3,600 unbroken ticks: bootstrap -> valence reversal -> 90° remap + saccades).
    let mut w = SandboxWorld::new(seed);
    let cfg = PlayerConfig::new(SANDBOX_W, SANDBOX_H, 4, seed).with_mode(mode).with_rel_graph(true);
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
        .with_mode(mode)
        .with_rel_graph(true);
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
    let forage_pass = p1_u2 >= 8.0 && p2_rev_u2 >= 6.0 && p3_remap_u2 >= 5.0 && life_net >= rand_life + 25.0;
    let pong_pass = pong_r2 >= 0.35;
    Rg4Seed { seed, p1_u2, p2_rev_u2, p3_remap_u2, life_net, rand_life, pong_r2, forage_pass, pong_pass }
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
        && g1.query_transition(&cur[0].rel, 0).is_ok()
        && g1.query_content_val(&pa).is_ok()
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
    let noise_silence = gn.rel_max_auth() <= 0.05 && gn.valence_gate().authority() <= 0.05;
    let movie_silence = gm.rel_max_auth() <= 0.05;

    Rg5Seed { seed, ed_parity, ro_ckpt, noise_silence, movie_silence, actionless_wall, frozen_learn_false }
}

fn bench_tp(mode: Mode) -> Vec<TpRow> {
    let mname = format!("{mode:?}");
    let mut rows = Vec::new();
    // 1. Pure core RelGraph throughput.
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[4, 5, 6, 7]));
    let mut env = RelWorld::new(9140, pa, pb);
    let mut g = RelGraph::new(RelConfig::new(16, 16, 4, 9140, mode)).unwrap();
    let mut rng = 9140u64 ^ 0x7777;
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
    let mut sw = SandboxWorld::new(9140);
    let cfg = PlayerConfig::new(SANDBOX_W, SANDBOX_H, 4, 9140).with_mode(mode).with_rel_graph(true);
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
            detail: format!("p1={g4_p1:+.2} p2={g4_p2:+.2} p3={g4_p3:+.2} life={g4_lf:+.1} vs rand={g4_rd:+.1} ({g4_fok}/12) | pong_r2={g4_pg:.3} ({g4_pok}/12>=0.35)"),
        },
        GateRow {
            id: "RG5_safety_walls_ed_parity_ro_and_ckpt".into(), pass: g5_pass,
            detail: format!("ed={g5_ed}/12 ro_ckpt={g5_ro}/12 noise={g5_ns}/12 movie={g5_mv}/12 actionless={g5_al}/12 frozen={g5_fr}/12"),
        },
    ];
    ModeReport {
        mode: format!("{mode:?}"),
        primary_acceptance: mode == Mode::SpikingBinary,
        gates, rg1, rg2, rg3, rg4, rg5, throughput,
    }
}

pub fn run_relgraph(out: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let modes = vec![eval_mode(Mode::SpikingBinary, threads), eval_mode(Mode::SparseScalar, threads)];
    let rep = RelGraphReport {
        suite: "relgraph-v1".into(),
        prereg: "docs/relgraph-v1-prereg-zh.md".into(),
        seeds: SEEDS.to_vec(),
        local_cycle_capability: "UnavailableNoLocalCycle".into(),
        elapsed_sec: t0.elapsed().as_secs_f64(),
        modes,
    };
    for m in &rep.modes {
        let passed = m.gates.iter().filter(|g| g.pass).count();
        println!("=== relgraph-v1 {} ({}) [{passed}/{}] ===", m.mode, if m.primary_acceptance { "PRIMARY" } else { "REF" }, m.gates.len());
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

    /// Design-seed (`9911`, NEVER confirmatory `9140..=9151`) end-to-end invariant check.
    #[test]
    fn relgraph_design_seed_rg1_to_rg5_sanity() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let r1 = run_rg1_seed(9911, mode);
            let r2 = run_rg2_seed(9911, mode);
            let r3 = run_rg3_seed(9911, mode);
            let r4 = run_rg4_seed(9911, mode);
            let r5 = run_rg5_seed(9911, mode);
            assert!(r1.pass, "{mode:?} RG1 failed on design seed 9911: tx={} flat={} rand={}", r1.tx_u, r1.flat_u, r1.rand_u);
            assert!(r2.pass, "{mode:?} RG2 failed on design seed 9911: rev={} rm={}", r2.rev_u2, r2.remap_u2);
            assert!(r3.pass, "{mode:?} RG3 failed on design seed 9911: h={} nc={} la={}", r3.honest_u, r3.no_ctx_u, r3.liar_end_auth);
            assert!(r4.life_net > r4.rand_life + 20.0 && r4.pong_r2 >= 0.25, "{mode:?} RG4 weak on design seed 9911: life={} pong={}", r4.life_net, r4.pong_r2);
            assert!(r5.ed_parity && r5.ro_ckpt && r5.noise_silence && r5.movie_silence && r5.actionless_wall && r5.frozen_learn_false);
        }
    }
}
