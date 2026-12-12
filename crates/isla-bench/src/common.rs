//! Shared deterministic PRNG, parallel map, relational world fixture, flat control baseline,
//! and geometry/JSON helpers reused across `isla-bench` suites.

use isla_core::Mode;
use isla_core::ops::{sm_unit, sparse_topk_inner};
use isla_core::relation::{EntityObs, PairRelObs, RelGraph};

#[inline]
pub(crate) fn nu(s: &mut u64) -> u32 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*s >> 32) as u32
}

pub(crate) fn pmap<T: Sync, R: Send, F: Fn(&T) -> R + Sync>(
    items: &[T],
    th: usize,
    f: F,
) -> Vec<R> {
    let n = items.len();
    if th <= 1 || n <= 1 {
        return items.iter().map(f).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: Vec<std::sync::Mutex<Option<R>>> =
        (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..th.min(n) {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    *out[i].lock().unwrap() = Some(f(&items[i]));
                }
            });
        }
    });
    out.into_iter()
        .map(|m| m.into_inner().unwrap().unwrap())
        .collect()
}

pub(crate) fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<f64>() / xs.len() as f64
    }
}

// ---------- Shared pure-core relational world (ZERO pixels, ZERO coordinates sent to learner) ----------

pub(crate) fn pat16(bits: &[usize]) -> Vec<u8> {
    let mut v = vec![0u8; 16];
    for &b in bits {
        v[b] = 1;
    }
    v
}

pub(crate) fn mk_rel_2d(dx: i32, dy: i32) -> Vec<u8> {
    let d = dx.abs() + dy.abs();
    vec![
        u8::from(dx < 0),
        u8::from(dx == 0),
        u8::from(dx > 0),
        u8::from(dy < 0),
        u8::from(dy == 0),
        u8::from(dy > 0),
        u8::from(d == 1),
        u8::from(d == 2),
        u8::from((3..=4).contains(&d)),
        u8::from(d >= 5),
        u8::from(dx.abs() == 1),
        u8::from(dy.abs() == 1),
        u8::from(dx <= -2),
        u8::from(dx >= 2),
        u8::from(dy <= -2),
        u8::from(dy >= 2),
    ]
}

#[derive(Clone)]
pub(crate) struct RelWorld {
    w: i32,
    h: i32,
    sx: i32,
    sy: i32,
    objs: Vec<(u32, i32, i32, Vec<u8>, f32)>,
    next_id: u32,
    rng: u64,
    keymap: [usize; 4],
}

impl RelWorld {
    pub(crate) fn new(seed: u64, pa: Vec<u8>, pb: Vec<u8>) -> Self {
        let mut e = Self {
            w: 7,
            h: 7,
            sx: 3,
            sy: 3,
            objs: Vec::new(),
            next_id: 1,
            rng: seed.wrapping_add(0x9e37_79b9_7f4a_7c15),
            keymap: [0, 1, 2, 3],
        };
        for _ in 0..2 {
            e.spawn(pa.clone(), 1.0);
        }
        for _ in 0..2 {
            e.spawn(pb.clone(), -1.0);
        }
        e
    }
    fn spawn(&mut self, content: Vec<u8>, val: f32) {
        for _ in 0..64 {
            let x = (nu(&mut self.rng) % self.w as u32) as i32;
            let y = (nu(&mut self.rng) % self.h as u32) as i32;
            if (x == self.sx && y == self.sy) || self.objs.iter().any(|o| o.1 == x && o.2 == y) {
                continue;
            }
            let id = self.next_id;
            self.next_id += 1;
            self.objs.push((id, x, y, content, val));
            return;
        }
    }
    pub(crate) fn obs(&self) -> Vec<EntityObs> {
        self.objs
            .iter()
            .map(|(id, x, y, c, _)| EntityObs {
                id: *id,
                content: c.clone(),
                rel: mk_rel_2d(*x - self.sx, *y - self.sy),
            })
            .collect()
    }
    pub(crate) fn step(&mut self, a: u16) -> f32 {
        let m = self.keymap[(a as usize) % 4];
        let (dx, dy) = match m {
            0 => (0, -1),
            1 => (0, 1),
            2 => (-1, 0),
            _ => (1, 0),
        };
        self.sx = (self.sx + dx).clamp(0, self.w - 1);
        self.sy = (self.sy + dy).clamp(0, self.h - 1);
        if let Some(idx) = self
            .objs
            .iter()
            .position(|o| o.1 == self.sx && o.2 == self.sy)
        {
            let (_, _, _, c, v) = self.objs.remove(idx);
            self.spawn(c, v);
            v
        } else {
            0.0
        }
    }
    pub(crate) fn replace_contents(&mut self, pos_c: Vec<u8>, neg_c: Vec<u8>) {
        for o in &mut self.objs {
            o.0 = self.next_id;
            self.next_id += 1;
            o.3 = if o.4 > 0.0 {
                pos_c.clone()
            } else {
                neg_c.clone()
            };
        }
    }
    pub(crate) fn set_valences(&mut self, va: f32, vb: f32, pat_a: &[u8]) {
        for o in &mut self.objs {
            o.4 = if o.3 == pat_a { va } else { vb };
        }
    }
    pub(crate) fn apply_key_remap(&mut self) {
        self.keymap = [
            self.keymap[3],
            self.keymap[2],
            self.keymap[0],
            self.keymap[1],
        ];
    }
    pub(crate) fn pair_rels(&self) -> Vec<PairRelObs> {
        let mut out = Vec::new();
        for (i, o1) in self.objs.iter().enumerate() {
            for (j, o2) in self.objs.iter().enumerate() {
                if i != j {
                    out.push(PairRelObs {
                        src_id: o1.0,
                        dst_id: o2.0,
                        rel: mk_rel_2d(o2.1 - o1.1, o2.2 - o1.2),
                    });
                }
            }
        }
        out
    }
}

pub(crate) fn choose_rel_act(g: &RelGraph, ents: &[EntityObs], rng: &mut u64, eps_pct: u32) -> u16 {
    let r = nu(rng);
    if (r % 100) < eps_pct {
        return ((r >> 8) % 4) as u16;
    }
    g.query_plan(ents)
        .unwrap()
        .map_or(((r >> 8) % 4) as u16, |p| p.best_action)
}

/// Non-factorized control baseline (`H2`): concatenates `content || rel` into one joint sparse
/// population directly predicting action value `Q(content || rel, a)` with TD(lambda) traces.
pub(crate) struct FlatConcatLearner {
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

    pub(crate) fn new(seed: u64, mode: Mode) -> Self {
        let mut s = seed.wrapping_add(0x7711_5533);
        let w_in = (0..4 * Self::H * Self::D)
            .map(|_| 2.0 * sm_unit(&mut s) - 1.0)
            .collect();
        Self {
            mode,
            w_in,
            w_q: vec![0.0; 4 * Self::H],
            prev_ents: Vec::new(),
            elig: Vec::new(),
        }
    }
    fn encode(&self, x: &[u8], a: usize) -> Vec<(usize, f32)> {
        let base = a * Self::H * Self::D;
        sparse_topk_inner(
            &self.w_in[base..base + Self::H * Self::D],
            None,
            x,
            Self::H,
            Self::D,
            Self::K,
            self.mode,
            true,
            true,
        )
    }
    fn q(&self, sp: &[(usize, f32)], a: usize) -> f32 {
        let row = a * Self::H;
        sp.iter()
            .map(|&(j, v)| self.w_q[row + j] * v)
            .sum::<f32>()
            .clamp(-1.5, 1.5)
    }
    fn join(e: &EntityObs) -> Vec<u8> {
        let mut x = Vec::with_capacity(Self::D);
        x.extend_from_slice(&e.content);
        x.extend_from_slice(&e.rel);
        x
    }
    pub(crate) fn step(&mut self, ents: &[EntityObs], pa: Option<u16>, u: f32) {
        if let Some(a) = pa {
            let ai = usize::from(a);
            if u != 0.0 {
                for (pid, px) in &self.prev_ents {
                    if !ents.iter().any(|e| e.id == *pid) {
                        let sp0 = self.encode(px, ai);
                        let mut chain = vec![(ai, sp0)];
                        if let Some((_, tr)) = self.elig.iter().find(|(id, _)| id == pid) {
                            for item in tr.iter().rev() {
                                chain.push(item.clone());
                            }
                        }
                        let (mut disc, mut lam) = (1.0f32, 1.0f32);
                        for (a_s, sp) in &chain {
                            let norm = sp.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
                            let pred = self.q(sp, *a_s);
                            let step = (0.35 * lam / norm) * (u.clamp(-1.0, 1.0) * disc - pred);
                            let row = a_s * Self::H;
                            for &(j, v) in sp {
                                self.w_q[row + j] = (self.w_q[row + j] + step * v).clamp(-1.5, 1.5);
                            }
                            disc *= 0.86;
                            lam *= 0.82;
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
                    for a2 in 0..4 {
                        nb = nb.max(self.q(&self.encode(&cx, a2), a2));
                    }
                    let norm = sp.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
                    let step = (0.12 / norm) * (0.86 * nb - self.q(&sp, ai));
                    let row = ai * Self::H;
                    for &(j, v) in &sp {
                        self.w_q[row + j] = (self.w_q[row + j] + step * v).clamp(-1.5, 1.5);
                    }
                    let mut tr = self
                        .elig
                        .iter()
                        .find(|(id, _)| *id == e.id)
                        .map_or_else(Vec::new, |(_, v)| v.clone());
                    if tr.len() >= 6 {
                        tr.remove(0);
                    }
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
    pub(crate) fn act(&self, ents: &[EntityObs], rng: &mut u64, eps_pct: u32) -> u16 {
        let r = nu(rng);
        if (r % 100) < eps_pct || ents.is_empty() {
            return ((r >> 8) % 4) as u16;
        }
        let mut sc = [0.0f32; 4];
        for (a, dst) in sc.iter_mut().enumerate() {
            for e in ents {
                *dst += self.q(&self.encode(&Self::join(e), a), a);
            }
        }
        let (mut bi, mut mx, mut mn) = (0usize, f32::NEG_INFINITY, f32::INFINITY);
        for (i, &s) in sc.iter().enumerate() {
            if s > mx {
                mx = s;
                bi = i;
            }
            if s < mn {
                mn = s;
            }
        }
        if mx - mn <= 0.015 {
            ((r >> 8) % 4) as u16
        } else {
            bi as u16
        }
    }
}

pub(crate) fn normalize_ed_flag(v: &mut serde_json::Value) {
    match v {
        serde_json::Value::Object(map) => {
            if let Some(ed) = map.get_mut("use_event_driven") {
                *ed = serde_json::Value::Bool(true);
            }
            for val in map.values_mut() {
                normalize_ed_flag(val);
            }
        }
        serde_json::Value::Array(arr) => {
            for val in arr {
                normalize_ed_flag(val);
            }
        }
        _ => {}
    }
}

pub(crate) fn rect_sep(a: (i32, i32, i32, i32), b: (i32, i32, i32, i32)) -> bool {
    a.0 + a.2 + 1 <= b.0 || b.0 + b.2 + 1 <= a.0 || a.1 + a.3 + 1 <= b.1 || b.1 + b.3 + 1 <= a.1
}

pub(crate) fn rect_hit(x: i32, y: i32, r: (i32, i32, i32, i32)) -> bool {
    x >= r.0 && x < r.0 + r.2 && y >= r.1 && y < r.1 + r.3
}
