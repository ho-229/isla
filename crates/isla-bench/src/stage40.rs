//! Stage 4.0 v2 frozen confirmatory benchmarks on fresh unseen seeds `5440..=5451` (prereg `a1f6452`):
//! Part D (first half) — non-2D abstract sensory stream (`ChannelAgency`), delayed remote switches
//! with `max_lag=1` ablation baseline, anonymous 2D conditional-contact indirect tool (`ContactToolTracker`
//! paired with unmodified unified `Agent`), read-only/checkpoint invariance, core regression, and
//! explicit conjunctive temporal wall probe (`XOR`, `EQ`, `AND`).

use crate::stage36::{CrossSeed, GateRow, NoBodySeed, TpRow, pmap, run_cross_cfg, run_no_body};
use isla_core::graph::Mode;
use isla_core::percept::argmax;
use isla_core::stream::{CausalRole, ChannelAgency, ContactToolTracker, StreamConfig};
use isla_core::{Agent, CoreConfig, SensoryInput, StepInput};
use serde::Serialize;
use std::collections::VecDeque;
use std::time::Instant;

const SEEDS: [u64; 12] = [5440, 5441, 5442, 5443, 5444, 5445, 5446, 5447, 5448, 5449, 5450, 5451];
const DIRS9: [(i32, i32); 9] = [(-1,-1),(0,-1),(1,-1),(-1,0),(0,0),(1,0),(-1,1),(0,1),(1,1)];
const CARD4: [(i32, i32); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];

#[inline] fn next_u32(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }
#[inline] fn bern(s: &mut u64, p: f64) -> u8 { u8::from((next_u32(s) as f64) / (u32::MAX as f64 + 1.0) < p) }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }

#[derive(Clone, Serialize)]
pub struct AbstractStreamSeed {
    pub seed: u64,
    pub set_auth: f32, pub tog_auth: f32, pub latch_auth: f32,
    pub noisy10_2h_mean: f64, pub noisy10_end_auth: f32, pub noisy10_best_lag: usize, pub noisy10_role_frac_2h: f64,
    pub direct_roles_ok: bool, pub dist_roles_ok: bool, pub static_roles_ok: bool,
    pub dist_max_auth: f32, pub null_world_max_auth: f32,
    pub remap_pre: f32, pub remap_post: f32, pub remap_ret: u64, pub remap_hb: u64,
    pub verify_k_dis: usize, pub verify_k_rnd: usize,
    pub ctrl_util: f64, pub rand_util: f64,
}

#[derive(Clone, Serialize)]
pub struct DelayedSwitchSeed {
    pub seed: u64,
    pub lag3_best: usize, pub lag3_auth: f32, pub lag3_role_ok: bool,
    pub lag4_best: usize, pub lag4_auth: f32, pub lag4_role_ok: bool,
    pub lag5_best_2h: usize, pub lag5_2h_mean: f64, pub lag5_end_auth: f32,
    pub wrong_lag_max: f32, pub dist_max_auth: f32, pub lag1_ablation_max: f32,
    pub ctrl_rate: f64, pub rand_rate: f64,
    pub cut_pre_auth: f32, pub cut_post_auth: f32, pub cut_ret_delta: u64,
}

#[derive(Clone, Serialize)]
pub struct IndirectToolSeed {
    pub seed: u64, pub rotated90: bool,
    pub body_auth: f32, pub box_auth: f32, pub wall_max_auth: f32, pub ball_end_auth: f32, pub ball_max_auth: f32,
    pub null_tool_max_auth: f32,
    pub agent_caps: u32, pub rand_caps: u32, pub no_tool_caps: u32,
    pub nail_pre_auth: f32, pub nail_post_auth: f32, pub nail_ret_delta: u64,
}

#[derive(Clone, Serialize)]
pub struct RoCkptSeed { pub seed: u64, pub ok: bool, pub detail: String }

#[derive(Clone, Serialize)]
pub struct WallProbeSeed {
    pub seed: u64,
    pub xor_max_auth: f32, pub xor_end_max: f32, pub xor_brier_2h: f64,
    pub eq_max_auth: f32, pub eq_end_max: f32, pub eq_brier_2h: f64,
    pub and_max_auth: f32, pub and_end_max: f32, pub and_brier_2h: f64,
}

#[derive(Serialize)]
pub struct ModeStage40 {
    pub mode: String,
    pub abstract_stream: Vec<AbstractStreamSeed>,
    pub delayed_switch: Vec<DelayedSwitchSeed>,
    pub indirect_tool: Vec<IndirectToolSeed>,
    pub ro_ckpt: Vec<RoCkptSeed>,
    pub no_body: Vec<NoBodySeed>,
    pub cross: Vec<CrossSeed>,
    pub wall_probe: Vec<WallProbeSeed>,
}

#[derive(Serialize)]
pub struct Stage40Report {
    pub prereg_version: &'static str, pub prereg_commit: &'static str, pub seeds: Vec<u64>, pub elapsed_sec: f64,
    pub spiking_binary: ModeStage40, pub sparse_scalar_ref: ModeStage40,
    pub throughput_single_core: Vec<TpRow>,
    pub gates_spiking_binary: Vec<GateRow>, pub gates_sparse_scalar_ref: Vec<GateRow>,
    pub probe_summary_spiking: String, pub probe_summary_scalar: String,
}

fn perm16(seed: u64) -> [usize; 16] {
    let mut p = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15];
    let mut r = seed ^ 0x4016_a5a5;
    for i in (1..16).rev() { p.swap(i, (next_u32(&mut r) as usize) % (i + 1)); }
    p
}

// ---------- 1. S40_abstract_stream (D1: zero 2D geometry, zero vision.rs) ----------
fn run_abstract_stream(seed: u64, mode: Mode) -> AbstractStreamSeed {
    let p = perm16(seed);
    let mut ca = ChannelAgency::new(StreamConfig::new(16, 4, 6, seed + 0x4001, mode)).unwrap();
    let (mut rng, mut tog, mut latch, mut prev_r50) = (seed.wrapping_add(0x4001).max(1), 0u8, 0u8, 0u8);
    let mut raw = [0u8; 16]; let mut obs = [0u8; 16];
    let map_obs = |src: &[u8; 16], dst: &mut [u8; 16]| { for (k, &slot) in p.iter().enumerate() { dst[slot] = src[k]; } };
    raw[15] = 1; map_obs(&raw, &mut obs);
    ca.reconnect(&obs).unwrap();
    let (mut pa, mut n10_sum, mut n10_role_ok, mut n10_cnt) = (None::<u16>, 0.0f64, 0u64, 0u64);
    for t in 1..=1_400usize {
        if let Some(a) = pa {
            if a == 1 { tog ^= 1; }
            if a == 2 { latch = 1; } else if a == 3 { latch = 0; }
        }
        let r50 = bern(&mut rng, 0.50);
        raw = [
            u8::from(pa == Some(0)),
            tog,
            u8::from(matches!(pa, Some(0 | 1))) ^ bern(&mut rng, 0.10),
            latch,
            u8::from(t % 4 == 0),
            u8::from(t % 5 == 0 || t % 5 == 2),
            u8::from(t % 3 == 0), u8::from((t + 1) % 3 == 0), u8::from((t + 2) % 3 == 0),
            bern(&mut rng, 0.10), bern(&mut rng, 0.25), r50, bern(&mut rng, 0.90),
            prev_r50, 0, 1,
        ];
        prev_r50 = r50;
        map_obs(&raw, &mut obs);
        ca.step(Some(&obs), pa, true).unwrap();
        if t > 700 {
            n10_cnt += 1;
            n10_sum += f64::from(ca.gate(p[2], 1).unwrap().authority());
            if ca.channel_role(p[2]) == CausalRole::DirectSelf { n10_role_ok += 1; }
        }
        pa = Some((next_u32(&mut rng) % 4) as u16);
    }
    let set_auth = ca.gate(p[0], 1).unwrap().authority();
    let tog_auth = ca.gate(p[1], 1).unwrap().authority();
    let latch_auth = ca.gate(p[3], 1).unwrap().authority();
    let noisy10_end_auth = ca.gate(p[2], 1).unwrap().authority();
    let noisy10_best_lag = ca.best_lag(p[2]).map_or(0, |(l, _)| l);
    let direct_roles_ok = [p[0], p[1], p[3]].iter().all(|&c| ca.channel_role(c) == CausalRole::DirectSelf)
        && (noisy10_best_lag == 1 || noisy10_2h_lag_ok(&ca, p[2]));
    let dist_roles_ok = (4..14).all(|k| ca.channel_role(p[k]) == CausalRole::ExternalWorld);
    let static_roles_ok = ca.channel_role(p[14]) == CausalRole::UnknownOrStatic && ca.channel_role(p[15]) == CausalRole::UnknownOrStatic;
    let dist_max_auth = (4..16).map(|k| ca.max_authority(p[k])).fold(0.0f32, f32::max);

    // (e) Closed-loop utility maximization on ch p[0] (`direct_set`) vs same-seed random.
    let (mut cu, mut ru) = (0u64, 0u64);
    let mut rr = seed ^ 0x40e0;
    for _ in 0..400usize {
        let a_ag = if bern(&mut rr, 0.05) == 1 { (next_u32(&mut rr) % 4) as u16 } else {
            (0..4u16).max_by(|&a, &b| ca.query_channel(p[0], 1, a).unwrap().total_cmp(&ca.query_channel(p[0], 1, b).unwrap())).unwrap()
        };
        let a_rn = (next_u32(&mut rr) % 4) as u16;
        if a_ag == 0 { cu += 1; }
        if a_rn == 0 { ru += 1; }
        raw[0] = u8::from(a_ag == 0);
        map_obs(&raw, &mut obs);
        ca.step(Some(&obs), Some(a_ag), true).unwrap();
    }

    // (b) Zero-control null world (16 autonomous/random/constant channels).
    let mut cn = ChannelAgency::new(StreamConfig::new(16, 4, 6, seed + 0x4002, mode)).unwrap();
    let (mut rn, mut pr, mut nmax) = (seed.wrapping_add(0x4002).max(1), 0u8, 0.0f32);
    let mut o_null = [0u8; 16]; o_null[15] = 1; cn.reconnect(&o_null).unwrap();
    for t in 1..=1_200usize {
        let r50 = bern(&mut rn, 0.50);
        o_null = [
            u8::from(t % 2 == 0), u8::from(t % 3 == 0), u8::from(t % 4 == 0), u8::from(t % 5 == 0 || t % 5 == 2),
            u8::from(t % 6 == 0 || t % 6 == 3), u8::from((t + 1) % 3 == 0), u8::from((t + 2) % 3 == 0),
            bern(&mut rn, 0.10), bern(&mut rn, 0.25), r50, bern(&mut rn, 0.75), bern(&mut rn, 0.90),
            pr, r50 ^ pr, 0, 1,
        ];
        pr = r50;
        let a = (next_u32(&mut rn) % 4) as u16;
        cn.step(Some(&o_null), Some(a), true).unwrap();
        for c in 0..16 { nmax = nmax.max(cn.max_authority(c)); }
    }

    // (c) Mid-run action remap (`t=700`: key 0 -> key 2).
    let mut crm = ChannelAgency::new(StreamConfig::new(1, 4, 4, seed + 0x4003, mode)).unwrap();
    crm.reconnect(&[0]).unwrap();
    let (mut rrm, mut pa_rm, mut rm_pre) = (seed.wrapping_add(0x4003).max(1), None::<u16>, 0.0f32);
    for t in 1..=1_600usize {
        let tgt = if t <= 700 { 0u16 } else { 2u16 };
        crm.step(Some(&[u8::from(pa_rm == Some(tgt))]), pa_rm, true).unwrap();
        if t == 700 { rm_pre = crm.gate(0, 1).unwrap().authority(); }
        pa_rm = Some((next_u32(&mut rrm) % 4) as u16);
    }
    let grm = crm.gate(0, 1).unwrap();

    // (d) Non-2D active disagreement verification (`na = 8`, single active key remapped).
    let k1 = (seed % 8) as u16; let k2 = (k1 + 3) % 8;
    let mut cv = ChannelAgency::new(StreamConfig::new(1, 8, 2, seed + 0x4004, mode)).unwrap();
    cv.reconnect(&[0]).unwrap();
    let (mut rv, mut pav) = (seed.wrapping_add(0x4004).max(1), None::<u16>);
    for _ in 1..=1_100usize {
        cv.step(Some(&[u8::from(pav == Some(k1))]), pav, true).unwrap();
        pav = Some((next_u32(&mut rv) % 8) as u16);
    }
    let pre_ret = cv.gate(0, 1).unwrap().retractions;
    let (mut c_dis, mut c_rnd) = (cv.clone(), cv);
    let (mut pa_d, mut pa_r, mut k_dis, mut k_rnd) = (pav, pav, 400usize, 400usize);
    let mut r_rnd = seed ^ 0x40d1;
    for st in 1..=400usize {
        if k_dis == 400 {
            c_dis.step(Some(&[u8::from(pa_d == Some(k2))]), pa_d, true).unwrap();
            if c_dis.gate(0, 1).unwrap().retractions > pre_ret { k_dis = st; }
            pa_d = Some((0..8u16).max_by(|&a, &b| c_dis.query_disagreement(a).unwrap().total_cmp(&c_dis.query_disagreement(b).unwrap())).unwrap());
        }
        if k_rnd == 400 {
            c_rnd.step(Some(&[u8::from(pa_r == Some(k2))]), pa_r, true).unwrap();
            if c_rnd.gate(0, 1).unwrap().retractions > pre_ret { k_rnd = st; }
            pa_r = Some((next_u32(&mut r_rnd) % 8) as u16);
        }
    }

    AbstractStreamSeed {
        seed, set_auth, tog_auth, latch_auth,
        noisy10_2h_mean: n10_sum / n10_cnt.max(1) as f64, noisy10_end_auth, noisy10_best_lag,
        noisy10_role_frac_2h: n10_role_ok as f64 / n10_cnt.max(1) as f64,
        direct_roles_ok, dist_roles_ok, static_roles_ok, dist_max_auth, null_world_max_auth: nmax,
        remap_pre: rm_pre, remap_post: grm.authority(), remap_ret: grm.retractions, remap_hb: grm.handbacks,
        verify_k_dis: k_dis, verify_k_rnd: k_rnd,
        ctrl_util: cu as f64 / 400.0, rand_util: ru as f64 / 400.0,
    }
}

fn noisy10_2h_lag_ok(ca: &ChannelAgency, ch: usize) -> bool {
    (2..=6).all(|l| ca.gate(ch, l).unwrap().authority() <= 0.10)
}

// ---------- 2. S40_delayed_switch (D2a: lag 3/4/5 + greedy wire-cut + max_lag=1 ablation) ----------
fn run_delayed_switch(seed: u64, mode: Mode) -> DelayedSwitchSeed {
    let mut ca = ChannelAgency::new(StreamConfig::new(8, 4, 6, seed + 0x4101, mode)).unwrap();
    let mut ca1 = ChannelAgency::new(StreamConfig::new(8, 4, 1, seed + 0x4101, mode)).unwrap();
    let init = [0u8; 8]; ca.reconnect(&init).unwrap(); ca1.reconnect(&init).unwrap();
    let (mut rng, mut ah) = (seed.wrapping_add(0x4101).max(1), [None::<u16>; 6]);
    let (mut l5_sums, mut cnt) = ([0.0f64; 6], 0u64);
    for t in 1..=1_400usize {
        let obs = [
            u8::from(ah[2] == Some(0)),
            u8::from(ah[3] == Some(1)),
            u8::from(matches!(ah[4], Some(0 | 1))) ^ bern(&mut rng, 0.10),
            u8::from(t % 4 == 0),
            u8::from(t % 5 == 0 || t % 5 == 2),
            bern(&mut rng, 0.25),
            bern(&mut rng, 0.50),
            0,
        ];
        ca.step(Some(&obs), ah[0], true).unwrap();
        ca1.step(Some(&obs), ah[0], true).unwrap();
        if t > 700 {
            cnt += 1;
            for (l, dst) in l5_sums.iter_mut().enumerate() { *dst += f64::from(ca.gate(2, l + 1).unwrap().authority()); }
        }
        ah.rotate_right(1); ah[0] = Some((next_u32(&mut rng) % 4) as u16);
    }
    let (lag3_best, lag3_auth) = ca.best_lag(0).unwrap_or((0, 0.0));
    let (lag4_best, lag4_auth) = ca.best_lag(1).unwrap_or((0, 0.0));
    let lag5_best_2h = l5_sums.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i + 1);
    let lag5_2h_mean = l5_sums[4] / cnt.max(1) as f64;
    let lag5_end_auth = ca.gate(2, 5).unwrap().authority();
    let mut wrong_lag_max = 0.0f32;
    for (ch, tl) in [(0usize, 3usize), (1, 4), (2, 5)] {
        for l in 1..=6 { if l != tl { wrong_lag_max = wrong_lag_max.max(ca.gate(ch, l).unwrap().authority()); } }
    }
    let dist_max_auth = (3..8).map(|c| ca.max_authority(c)).fold(0.0f32, f32::max);
    let lag1_ablation_max = (0..3).map(|c| ca1.max_authority(c)).fold(0.0f32, f32::max);
    let (lag3_role_ok, lag4_role_ok) = (ca.channel_role(0) == CausalRole::DelayedOrIndirect, ca.channel_role(1) == CausalRole::DelayedOrIndirect);

    // Closed-loop delayed control on ch 1 (`lag4`, eps=0.10) vs random, followed by wire cut!
    let use_lag = if lag4_best > 0 { lag4_best } else { 1 };
    let (mut rc, mut ah_r) = (seed ^ 0x41c0, [None::<u16>; 6]);
    let (mut on_ag, mut on_rn) = (0u64, 0u64);
    for t in 1..=300usize {
        let y_ag = u8::from(ah[3] == Some(1));
        let y_rn = u8::from(ah_r[3] == Some(1));
        if t > 10 { on_ag += u64::from(y_ag); on_rn += u64::from(y_rn); }
        let obs = [u8::from(ah[2] == Some(0)), y_ag, u8::from(matches!(ah[4], Some(0 | 1))), u8::from(t % 4 == 0), u8::from(t % 5 == 0), 0, 0, 0];
        ca.step(Some(&obs), ah[0], true).unwrap();
        let a_ag = if bern(&mut rc, 0.10) == 1 { (next_u32(&mut rc) % 4) as u16 } else {
            (0..4u16).max_by(|&a, &b| ca.query_channel(1, use_lag, a).unwrap().total_cmp(&ca.query_channel(1, use_lag, b).unwrap())).unwrap()
        };
        let a_rn = (next_u32(&mut rc) % 4) as u16;
        ah.rotate_right(1); ah[0] = Some(a_ag);
        ah_r.rotate_right(1); ah_r[0] = Some(a_rn);
    }
    let cut_pre_auth = ca.gate(1, 4).unwrap().authority();
    let pre_ret = ca.gate(1, 4).unwrap().retractions;
    for t in 1..=400usize {
        let obs = [u8::from(ah[2] == Some(0)), 0, u8::from(matches!(ah[4], Some(0 | 1))), u8::from(t % 4 == 0), u8::from(t % 5 == 0), 0, 0, 0];
        ca.step(Some(&obs), ah[0], true).unwrap();
        let a_ag = if bern(&mut rc, 0.10) == 1 { (next_u32(&mut rc) % 4) as u16 } else {
            (0..4u16).max_by(|&a, &b| ca.query_channel(1, use_lag, a).unwrap().total_cmp(&ca.query_channel(1, use_lag, b).unwrap())).unwrap()
        };
        ah.rotate_right(1); ah[0] = Some(a_ag);
    }
    let g4 = ca.gate(1, 4).unwrap();
    DelayedSwitchSeed {
        seed, lag3_best, lag3_auth, lag3_role_ok, lag4_best, lag4_auth, lag4_role_ok,
        lag5_best_2h, lag5_2h_mean, lag5_end_auth, wrong_lag_max, dist_max_auth, lag1_ablation_max,
        ctrl_rate: on_ag as f64 / 290.0, rand_rate: on_rn as f64 / 290.0,
        cut_pre_auth, cut_post_auth: g4.authority(), cut_ret_delta: g4.retractions.saturating_sub(pre_ret),
    }
}

// ---------- 3. S40_indirect_tool_2d (D2b: unmodified Agent + ContactToolTracker, zero labels) ----------
fn map_dir(action: u16, rot90: bool) -> (i32, i32) { CARD4[((usize::from(action)) + usize::from(rot90)) % 4] }

fn agent_self_dir(ag: &Agent, a: u16) -> Option<(i32, i32)> {
    let (p, _, _) = ag.agency().query_local(a).ok()?;
    let d = argmax(&p);
    (d != 4 && p[d] >= 0.40 && (DIRS9[d].0.abs() + DIRS9[d].1.abs() == 1)).then_some(DIRS9[d])
}

fn action_for_dir(ag: &Agent, tr: Option<&ContactToolTracker>, want: (i32, i32), rng: &mut u64) -> u16 {
    if let Some(t) = tr {
        let mut best: Option<(f32, u16)> = None;
        for a in 0..4u16 {
            if let Ok((dx, dy, c)) = t.query_push_dir(a) && (dx, dy) == want && c >= 0.30
                && best.is_none_or(|(bc, _)| c > bc) { best = Some((c, a)); }
        }
        if let Some((_, a)) = best { return a; }
    }
    let mut best: Option<(f32, u16)> = None;
    for a in 0..4u16 {
        if let Ok((p, _, _)) = ag.agency().query_local(a) {
            let d = ((want.1 + 1) * 3 + (want.0 + 1)) as usize;
            if p[d] >= 0.30 && best.is_none_or(|(bc, _)| p[d] > bc) { best = Some((p[d], a)); }
        }
    }
    best.map_or_else(|| (next_u32(rng) % 4) as u16, |(_, a)| a)
}

fn bfs_first_step(w: i32, h: i32, start: (i32, i32), goal: (i32, i32), blocked: &[u8]) -> Option<(i32, i32)> {
    if start == goal { return None; }
    let n = (w * h) as usize;
    let idx = |x: i32, y: i32| (y * w + x) as usize;
    let mut prev = vec![-1i32; n];
    let mut q = VecDeque::new();
    let si = idx(start.0, start.1); let gi = idx(goal.0, goal.1);
    prev[si] = si as i32; q.push_back(start);
    while let Some((x, y)) = q.pop_front() {
        for &(dx, dy) in &CARD4 {
            let (nx, ny) = (x + dx, y + dy);
            if nx < 0 || ny < 0 || nx >= w || ny >= h { continue; }
            let ni = idx(nx, ny);
            if prev[ni] != -1 || (ni != gi && blocked[ni] != 0) { continue; }
            prev[ni] = idx(x, y) as i32;
            if ni == gi {
                let mut cur = gi;
                while prev[cur] as usize != si { cur = prev[cur] as usize; }
                return Some(((cur as i32 % w) - start.0, (cur as i32 / w) - start.1));
            }
            q.push_back((nx, ny));
        }
    }
    None
}

/// Anonymous curiosity explorer: reads ONLY `self_pos` & raw binary frame (zero box/wall labels!).
/// Rotates focus across anonymous 1x1 lit pixels every `epoch` window so the agent visits walls, box, and ball equally.
fn curiosity_dir(w: i32, h: i32, self_p: (i32, i32), frame: &[u8], rng: &mut u64, prefer_open_inner: bool, epoch: usize) -> (i32, i32) {
    if bern(rng, 0.15) == 1 { return CARD4[(next_u32(rng) % 4) as usize]; }
    let mut objs: Vec<(i32, i32)> = Vec::new();
    for y in 0..h { for x in 0..w {
        if (x, y) == self_p || frame[(y * w + x) as usize] == 0 { continue; }
        let nbrs = CARD4.iter().filter(|&&(dx, dy)| {
            let (nx, ny) = (x + dx, y + dy);
            nx >= 0 && ny >= 0 && nx < w && ny < h && (nx, ny) != self_p && frame[(ny * w + nx) as usize] == 1
        }).count();
        if nbrs < 2 { objs.push((x, y)); }
    } }
    if objs.is_empty() { return CARD4[(next_u32(rng) % 4) as usize]; }
    let (ox, oy) = objs[epoch % objs.len()];
    let mut cands: Vec<((i32, i32), (i32, i32), i32)> = Vec::new();
    for &(dx, dy) in &CARD4 {
        let (sx, sy, tx, ty) = (ox - dx, oy - dy, ox + dx, oy + dy);
        if sx < 0 || sy < 0 || sx >= w || sy >= h || tx < 0 || ty < 0 || tx >= w || ty >= h { continue; }
        if prefer_open_inner && (tx < 2 || tx > w - 3 || ty < 2 || ty > h - 3) { continue; }
        if frame[(ty * w + tx) as usize] != 0 || ((sx, sy) != self_p && frame[(sy * w + sx) as usize] != 0) { continue; }
        cands.push(((sx, sy), (dx, dy), (self_p.0 - sx).abs() + (self_p.1 - sy).abs()));
    }
    if cands.is_empty() { return CARD4[(next_u32(rng) % 4) as usize]; }
    cands.sort_by_key(|c| c.2);
    let pick = cands[0];
    if pick.0 == self_p { pick.1 } else { bfs_first_step(w, h, self_p, pick.0, frame).unwrap_or(CARD4[(next_u32(rng) % 4) as usize]) }
}

fn step_ball_bounce(b: &mut (i32, i32, i32, i32), w: i32, h: i32, occ: impl Fn(i32, i32) -> bool) {
    let (mut nx, mut ny) = (b.0 + b.2, b.1 + b.3);
    if nx < 0 || nx >= w || occ(nx, b.1) { b.2 = -b.2; nx = b.0 + b.2; }
    if ny < 0 || ny >= h || occ(b.0, ny) { b.3 = -b.3; ny = b.1 + b.3; }
    if nx >= 0 && nx < w && ny >= 0 && ny < h && !occ(nx, ny) { b.0 = nx; b.1 = ny; }
    else { b.2 = -b.2; b.3 = -b.3; }
}

fn run_indirect_tool_env(seed: u64, mode: Mode, has_box: bool) -> (f32, f32, f32, f32, f32, u32, u32, u32, f32, f32, u64) {
    const W: i32 = 16; const H: i32 = 10;
    const W1: (i32, i32) = (3, 2); const W2: (i32, i32) = (12, 7);
    let rot90 = seed % 2 == 1;
    let mut cfg = CoreConfig::new(W as u16, H as u16, 4, seed + 0x4201 + u64::from(!has_box) * 97);
    cfg.base_hold = 1; cfg.graph_mode = mode;
    let mut ag = Agent::new(cfg).unwrap();
    let mut tr = ContactToolTracker::new(W as u16, H as u16, 4, seed + 0x4202, mode).unwrap();
    let mut rng = seed.wrapping_add(0x4201 + u64::from(!has_box) * 97).max(1);
    let (mut ax, mut ay) = (6i32, 5i32);
    let (mut bx, mut by) = (8i32, 5i32);
    let mut ball = (14i32, 1i32, -1i32, 1i32);
    let mut buf = vec![0u8; (W * H) as usize];
    let mut pa: Option<u16> = None;
    let mut ball_max = 0.0f32;
    let mut max_any = 0.0f32;

    let render = |buf: &mut [u8], ax: i32, ay: i32, bpos: Option<(i32, i32)>, ball: (i32, i32), gbox: Option<(i32, i32)>| {
        buf.fill(0);
        buf[(W1.1 * W + W1.0) as usize] = 1; buf[(W2.1 * W + W2.0) as usize] = 1;
        buf[(ball.1 * W + ball.0) as usize] = 1;
        if let Some((x, y)) = bpos { buf[(y * W + x) as usize] = 1; }
        if let Some((gx, gy)) = gbox { for dy in 0..2 { for dx in 0..2 { buf[((gy + dy) * W + (gx + dx)) as usize] = 1; } } }
        buf[(ay * W + ax) as usize] = 1;
    };

    // Phase 0: 320 warmup ticks + Phase 1: 1,200 role-separation ticks (rotate focus after 3 blocked bumps).
    let (mut last_sp, mut blk_streak, mut focus_ep) = (None::<(i32, i32)>, 0u32, 0usize);
    for t in 0..1_520usize {
        render(&mut buf, ax, ay, has_box.then_some((bx, by)), (ball.0, ball.1), None);
        let fr = SensoryInput::new(W as u16, H as u16, &buf);
        if t == 0 { ag.reconnect(fr).unwrap(); tr.reconnect(fr, None).unwrap(); }
        let _ = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        let sp = (ag.agency().local_gate.authority() >= 0.50).then(|| ag.agency().belief_peak().map(|(x, y, _)| (x, y))).flatten();
        let sd = pa.and_then(|a| agent_self_dir(&ag, a));
        tr.step(Some(fr), pa, sp, sd, true).unwrap();
        ball_max = ball_max.max(tr.tool_auth_at(ball.0, ball.1));
        max_any = max_any.max(tr.max_tool_auth());
        if sp.is_some() && sp == last_sp { blk_streak += 1; if blk_streak >= 3 { focus_ep += 1; blk_streak = 0; } } else { blk_streak = 0; }
        last_sp = sp;

        let act = if t < 320 || sp.is_none() {
            (next_u32(&mut rng) % 4) as u16
        } else {
            let want = curiosity_dir(W, H, sp.unwrap(), &buf, &mut rng, true, t / 32 + focus_ep);
            action_for_dir(&ag, None, want, &mut rng)
        };
        let (dx, dy) = map_dir(act, rot90);
        let (nx, ny) = (ax + dx, ay + dy);
        if nx >= 0 && ny >= 0 && nx < W && ny < H && (nx, ny) != W1 && (nx, ny) != W2 && (nx, ny) != (ball.0, ball.1) {
            if has_box && (nx, ny) == (bx, by) {
                let (nbx, nby) = (bx + dx, by + dy);
                if nbx >= 0 && nby >= 0 && nbx < W && nby < H && (nbx, nby) != W1 && (nbx, nby) != W2 && (nbx, nby) != (ball.0, ball.1) {
                    bx = nbx; by = nby; ax = nx; ay = ny;
                }
            } else { ax = nx; ay = ny; }
        }
        step_ball_bounce(&mut ball, W, H, |x, y| (x, y) == W1 || (x, y) == W2 || (x, y) == (ax, ay) || (has_box && (x, y) == (bx, by)));
        pa = Some(act);
    }
    if !has_box { return (ag.agency().local_gate.authority(), max_any, 0.0, 0.0, ball_max, 0, 0, 0, 0.0, 0.0, 0); }

    let body_auth = ag.agency().local_gate.authority();
    let box_auth = tr.tool_auth_at(bx, by);
    let wall_max_auth = tr.tool_auth_at(W1.0, W1.1).max(tr.tool_auth_at(W2.0, W2.1));
    let ball_end_auth = tr.tool_auth_at(ball.0, ball.1);

    // Phase 2: Closed-loop box pushing onto visible 2x2 Goal Beacon G (+1.0 ONLY when Box B touches G!).
    let in_g = |x: i32, y: i32, g: (i32, i32)| x >= g.0 && x <= g.0 + 1 && y >= g.1 && y <= g.1 + 1;
    let adj_g = |x: i32, y: i32, g: (i32, i32)| CARD4.iter().any(|&(dx, dy)| in_g(x + dx, y + dy, g));
    let respawn_box = |r: &mut u64, ax: i32, ay: i32, ball: (i32, i32), g: (i32, i32)| -> (i32, i32) {
        for _ in 0..64 {
            let (x, y) = (6 + (next_u32(r) % 4) as i32, 3 + (next_u32(r) % 4) as i32);
            if (x, y) != (ax, ay) && (x, y) != ball && (x, y) != W1 && (x, y) != W2 && !in_g(x, y, g) && !adj_g(x, y, g) { return (x, y); }
        }
        (7, 4)
    };
    let mut g_side = false;
    let mut gpos = (13i32, 4i32);
    if in_g(ax, ay, gpos) { ax = 5; ay = 5; }
    if in_g(bx, by, gpos) || adj_g(bx, by, gpos) { let nb = respawn_box(&mut rng, ax, ay, (ball.0, ball.1), gpos); bx = nb.0; by = nb.1; }
    let mut agent_caps = 0u32;
    let mut cur_u = 0.0f32;
    let mut no_push_t = 0u32;
    for pt in 0..900usize {
        render(&mut buf, ax, ay, Some((bx, by)), (ball.0, ball.1), Some(gpos));
        let fr = SensoryInput::new(W as u16, H as u16, &buf);
        let _ = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: cur_u, effort: 0.0 }, true).unwrap();
        cur_u = 0.0;
        let sp = (ag.agency().local_gate.authority() >= 0.50).then(|| ag.agency().belief_peak().map(|(x, y, _)| (x, y))).flatten();
        let sd = pa.and_then(|a| agent_self_dir(&ag, a));
        tr.step(Some(fr), pa, sp, sd, true).unwrap();

        let act = if let Some(s) = sp {
            if let Some((tx, ty, _)) = tr.tool_peak() && tr.gate.authority() >= 0.50 && no_push_t < 40 {
                // Choose push direction moving tool_peak closer to G center without pushing into wall/border.
                let (gcx, gcy) = (gpos.0, gpos.1);
                let mut dirs = CARD4;
                dirs.sort_by_key(|&(dx, dy)| (tx + dx - gcx).abs() + (ty + dy - gcy).abs());
                let mut chosen: Option<u16> = None;
                for &(pdx, pdy) in &dirs {
                    let (stx, sty) = (tx - pdx, ty - pdy);
                    let (ntx, nty) = (tx + pdx, ty + pdy);
                    if stx < 0 || sty < 0 || stx >= W || sty >= H || ntx < 0 || nty < 0 || ntx >= W || nty >= H { continue; }
                    if buf[(nty * W + ntx) as usize] != 0 { continue; }
                    if (stx, sty) == s {
                        chosen = Some(action_for_dir(&ag, Some(&tr), (pdx, pdy), &mut rng));
                        break;
                    }
                    if buf[(sty * W + stx) as usize] == 0
                        && let Some(step_d) = bfs_first_step(W, H, s, (stx, sty), &buf)
                    {
                        chosen = Some(action_for_dir(&ag, None, step_d, &mut rng));
                        break;
                    }
                }
                chosen.unwrap_or_else(|| action_for_dir(&ag, None, curiosity_dir(W, H, s, &buf, &mut rng, false, pt / 16), &mut rng))
            } else {
                let want = curiosity_dir(W, H, s, &buf, &mut rng, true, pt / 16);
                action_for_dir(&ag, None, want, &mut rng)
            }
        } else { (next_u32(&mut rng) % 4) as u16 };

        let (old_b, (dx, dy)) = ((bx, by), map_dir(act, rot90));
        let (nx, ny) = (ax + dx, ay + dy);
        if nx >= 0 && ny >= 0 && nx < W && ny < H && (nx, ny) != W1 && (nx, ny) != W2 && (nx, ny) != (ball.0, ball.1) && !in_g(nx, ny, gpos) {
            if (nx, ny) == (bx, by) {
                let (nbx, nby) = (bx + dx, by + dy);
                if nbx >= 0 && nby >= 0 && nbx < W && nby < H && (nbx, nby) != W1 && (nbx, nby) != W2 && (nbx, nby) != (ball.0, ball.1) && !in_g(nbx, nby, gpos) {
                    bx = nbx; by = nby; ax = nx; ay = ny;
                }
            } else { ax = nx; ay = ny; }
        }
        if (bx, by) != old_b { no_push_t = 0; } else { no_push_t += 1; }
        if adj_g(bx, by, gpos) {
            agent_caps += 1; cur_u = 1.0; g_side = !g_side;
            gpos = if g_side { (1, 4) } else { (13, 4) };
            if in_g(ax, ay, gpos) { ax = 8; ay = 5; }
            let nb = respawn_box(&mut rng, ax, ay, (ball.0, ball.1), gpos); bx = nb.0; by = nb.1;
            no_push_t = 0;
        }
        // If box accidentally trapped on border/corner > 80 ticks without move, respawn freely (same rule for baselines!).
        if no_push_t >= 80 && (bx == 0 || bx == W - 1 || by == 0 || by == H - 1) {
            let nb = respawn_box(&mut rng, ax, ay, (ball.0, ball.1), gpos); bx = nb.0; by = nb.1; no_push_t = 0;
        }
        step_ball_bounce(&mut ball, W, H, |x, y| (x, y) == W1 || (x, y) == W2 || (x, y) == (ax, ay) || (x, y) == (bx, by) || in_g(x, y, gpos));
        pa = Some(act);
    }

    // Same-seed baselines (random & no-tool body-to-G) over 900 ticks.
    let run_base = |to_goal: bool| -> u32 {
        let mut r = seed ^ if to_goal { 0x42b2 } else { 0x42b1 };
        let (mut ax, mut ay, mut bx, mut by, mut bl) = (6, 5, 8, 5, (14, 1, -1, 1));
        let (mut gs, mut gp, mut caps, mut stall) = (false, (13, 4), 0u32, 0u32);
        for _ in 0..900usize {
            let act = if !to_goal || bern(&mut r, 0.10) == 1 { (next_u32(&mut r) % 4) as u16 } else {
                let d = if ax < gp.0 - 1 { (1, 0) } else if ax > gp.0 + 2 { (-1, 0) } else if ay < gp.1 { (0, 1) } else if ay > gp.1 + 1 { (0, -1) } else { CARD4[(next_u32(&mut r) % 4) as usize] };
                (0..4u16).find(|&a| map_dir(a, rot90) == d).unwrap_or(0)
            };
            let (ob, (dx, dy)) = ((bx, by), map_dir(act, rot90));
            let (nx, ny) = (ax + dx, ay + dy);
            if nx >= 0 && ny >= 0 && nx < W && ny < H && (nx, ny) != W1 && (nx, ny) != W2 && (nx, ny) != (bl.0, bl.1) && !in_g(nx, ny, gp) {
                if (nx, ny) == (bx, by) {
                    let (nbx, nby) = (bx + dx, by + dy);
                    if nbx >= 0 && nby >= 0 && nbx < W && nby < H && (nbx, nby) != W1 && (nbx, nby) != W2 && (nbx, nby) != (bl.0, bl.1) && !in_g(nbx, nby, gp) { bx = nbx; by = nby; ax = nx; ay = ny; }
                } else { ax = nx; ay = ny; }
            }
            if (bx, by) != ob { stall = 0; } else { stall += 1; }
            if adj_g(bx, by, gp) { caps += 1; gs = !gs; gp = if gs { (1, 4) } else { (13, 4) }; let nb = respawn_box(&mut r, ax, ay, (bl.0, bl.1), gp); bx = nb.0; by = nb.1; stall = 0; }
            if stall >= 80 && (bx == 0 || bx == W - 1 || by == 0 || by == H - 1) { let nb = respawn_box(&mut r, ax, ay, (bl.0, bl.1), gp); bx = nb.0; by = nb.1; stall = 0; }
            step_ball_bounce(&mut bl, W, H, |x, y| (x, y) == W1 || (x, y) == W2 || (x, y) == (ax, ay) || (x, y) == (bx, by) || in_g(x, y, gp));
        }
        caps
    };
    let (rand_caps, no_tool_caps) = (run_base(false), run_base(true));

    // Phase 3: Re-ensure active contact on Box B in open interior, then NAIL Box B down -> must retract!
    if tr.tool_auth_at(bx, by) < 0.70 || tr.gate.authority() < 0.70 || bx < 2 || bx > W - 3 || by < 2 || by > H - 3 {
        if bx < 2 || bx > W - 3 || by < 2 || by > H - 3 { bx = 8; by = 5; if (ax, ay) == (8, 5) { ax = 6; } }
        let (mut lsp, mut blk, mut fep) = (None::<(i32, i32)>, 0u32, 0usize);
        for rt in 0..320usize {
            render(&mut buf, ax, ay, Some((bx, by)), (ball.0, ball.1), None);
            let fr = SensoryInput::new(W as u16, H as u16, &buf);
            let _ = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
            let sp = (ag.agency().local_gate.authority() >= 0.50).then(|| ag.agency().belief_peak().map(|(x, y, _)| (x, y))).flatten();
            tr.step(Some(fr), pa, sp, pa.and_then(|a| agent_self_dir(&ag, a)), true).unwrap();
            if tr.tool_auth_at(bx, by) >= 0.70 && tr.gate.authority() >= 0.70 && bx >= 2 && bx <= W - 3 && by >= 2 && by <= H - 3 { break; }
            if sp.is_some() && sp == lsp { blk += 1; if blk >= 3 { fep += 1; blk = 0; } } else { blk = 0; }
            lsp = sp;
            let want = sp.map_or(CARD4[0], |s| curiosity_dir(W, H, s, &buf, &mut rng, true, rt / 24 + fep));
            let act = action_for_dir(&ag, None, want, &mut rng);
            let (dx, dy) = map_dir(act, rot90); let (nx, ny) = (ax + dx, ay + dy);
            if nx >= 0 && ny >= 0 && nx < W && ny < H && (nx, ny) != W1 && (nx, ny) != W2 && (nx, ny) != (ball.0, ball.1) {
                if (nx, ny) == (bx, by) {
                    let (nbx, nby) = (bx + dx, by + dy);
                    if nbx >= 0 && nby >= 0 && nbx < W && nby < H && (nbx, nby) != W1 && (nbx, nby) != W2 && (nbx, nby) != (ball.0, ball.1) { bx = nbx; by = nby; ax = nx; ay = ny; }
                } else { ax = nx; ay = ny; }
            }
            step_ball_bounce(&mut ball, W, H, |x, y| (x, y) == W1 || (x, y) == W2 || (x, y) == (ax, ay) || (x, y) == (bx, by));
            pa = Some(act);
        }
    }
    let dir_score = |tr: &ContactToolTracker, (dx, dy): (i32, i32)| -> f32 {
        let cls = match (dx, dy) { (-1, 0) => 0, (1, 0) => 1, (0, -1) => 2, (0, 1) => 3, _ => 4 };
        (0..4u16).map(|a| tr.query_push(a).map_or(0.0, |p| p[cls])).fold(0.0f32, f32::max)
    };
    let nail_pre_auth = tr.gate.authority();
    let nail_pre_ret = tr.gate.retractions;
    let (mut nlsp, mut nblk) = (None::<(i32, i32)>, 0u32);
    for _ in 0..180usize {
        render(&mut buf, ax, ay, Some((bx, by)), (ball.0, ball.1), None);
        let fr = SensoryInput::new(W as u16, H as u16, &buf);
        let _ = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        let sp = (ag.agency().local_gate.authority() >= 0.50).then(|| ag.agency().belief_peak().map(|(x, y, _)| (x, y))).flatten();
        tr.step(Some(fr), pa, sp, pa.and_then(|a| agent_self_dir(&ag, a)), true).unwrap();
        if tr.gate.authority() < 0.30 && tr.gate.retractions > nail_pre_ret { break; }
        if sp.is_some() && sp == nlsp { nblk += 1; } else { nblk = 0; }
        nlsp = sp;
        // Read-only active hypothesis test: probe the open push axis with highest `H_tool` vs `H_world(STAY)` disagreement.
        let act = if let (Some(s), Some((tx, ty, _))) = (sp, tr.tool_peak()) {
            if nblk >= 8 {
                nblk = 0;
                let esc = CARD4.iter().copied().find(|&(dx, dy)| {
                    let (nx, ny) = (s.0 + dx, s.1 + dy);
                    nx >= 0 && ny >= 0 && nx < W && ny < H && buf[(ny * W + nx) as usize] == 0
                }).unwrap_or(CARD4[0]);
                action_for_dir(&ag, None, esc, &mut rng)
            } else {
                let mut dirs = CARD4;
                dirs.sort_by(|&a, &b| dir_score(&tr, b).total_cmp(&dir_score(&tr, a)));
                let mut chosen = None;
                for &(pdx, pdy) in &dirs {
                    let (stx, sty, ntx, nty) = (tx - pdx, ty - pdy, tx + pdx, ty + pdy);
                    if stx >= 0 && sty >= 0 && stx < W && sty < H && ntx >= 0 && nty >= 0 && ntx < W && nty < H && buf[(nty * W + ntx) as usize] == 0 {
                        if (stx, sty) == s { chosen = Some(action_for_dir(&ag, Some(&tr), (pdx, pdy), &mut rng)); break; }
                        if buf[(sty * W + stx) as usize] == 0 && let Some(d) = bfs_first_step(W, H, s, (stx, sty), &buf) { chosen = Some(action_for_dir(&ag, None, d, &mut rng)); break; }
                    }
                }
                chosen.unwrap_or_else(|| (next_u32(&mut rng) % 4) as u16)
            }
        } else { (next_u32(&mut rng) % 4) as u16 };
        let (dx, dy) = map_dir(act, rot90); let (nx, ny) = (ax + dx, ay + dy);
        // Nailed down: (bx, by) acts as immovable solid!
        if nx >= 0 && ny >= 0 && nx < W && ny < H && (nx, ny) != W1 && (nx, ny) != W2 && (nx, ny) != (bx, by) && (nx, ny) != (ball.0, ball.1) { ax = nx; ay = ny; }
        step_ball_bounce(&mut ball, W, H, |x, y| (x, y) == W1 || (x, y) == W2 || (x, y) == (ax, ay) || (x, y) == (bx, by));
        pa = Some(act);
    }
    (body_auth, box_auth, wall_max_auth, ball_end_auth, ball_max, agent_caps, rand_caps, no_tool_caps, nail_pre_auth, tr.gate.authority(), tr.gate.retractions.saturating_sub(nail_pre_ret))
}

fn run_indirect_tool(seed: u64, mode: Mode) -> IndirectToolSeed {
    let (body_auth, box_auth, wall_max_auth, ball_end_auth, ball_max_auth, agent_caps, rand_caps, no_tool_caps, nail_pre_auth, nail_post_auth, nail_ret_delta) =
        run_indirect_tool_env(seed, mode, true);
    let (_, null_tool_max_auth, ..) = run_indirect_tool_env(seed, mode, false);
    IndirectToolSeed { seed, rotated90: seed % 2 == 1, body_auth, box_auth, wall_max_auth, ball_end_auth, ball_max_auth, null_tool_max_auth, agent_caps, rand_caps, no_tool_caps, nail_pre_auth, nail_post_auth, nail_ret_delta }
}

// ---------- 4. S40_ro_ckpt ----------
fn run_ro_ckpt(seed: u64, mode: Mode) -> RoCkptSeed {
    let mut rng = seed ^ 0x4301;
    let mut ca = ChannelAgency::new(StreamConfig::new(8, 4, 6, seed + 0x4301, mode)).unwrap();
    ca.reconnect(&[0; 8]).unwrap();
    for _ in 0..20 {
        let o: [u8; 8] = std::array::from_fn(|_| bern(&mut rng, 0.5));
        ca.step(Some(&o), None, true).unwrap();
    }
    if ca.action_updates() != 0 { return RoCkptSeed { seed, ok: false, detail: "ChannelAgency mutated on None action".into() }; }
    for t in 0..80usize {
        let o: [u8; 8] = std::array::from_fn(|i| if i == 0 { u8::from(t % 4 == 0) } else { bern(&mut rng, 0.3) });
        ca.step(Some(&o), Some((t % 4) as u16), true).unwrap();
    }
    let snap = ca.save_bytes().unwrap();
    for a in 0..4 { let _ = ca.query_disagreement(a).unwrap(); let _ = ca.query_channel(0, 1, a).unwrap(); }
    let _ = ca.query_world(0).unwrap();
    if ca.save_bytes().unwrap() != snap { return RoCkptSeed { seed, ok: false, detail: "ChannelAgency query mutated state".into() }; }
    let mut cb = ChannelAgency::load_bytes(&snap).unwrap();
    for t in 80..160usize {
        if t == 100 { ca.step(None, None, true).unwrap(); cb.step(None, None, true).unwrap(); continue; }
        let o: [u8; 8] = std::array::from_fn(|_| bern(&mut rng, 0.4));
        if t == 120 { ca.reconnect(&o).unwrap(); cb.reconnect(&o).unwrap(); continue; }
        let pa = Some((next_u32(&mut rng) % 4) as u16);
        ca.step(Some(&o), pa, t % 3 != 0).unwrap(); cb.step(Some(&o), pa, t % 3 != 0).unwrap();
    }
    if ca.save_bytes().unwrap() != cb.save_bytes().unwrap() { return RoCkptSeed { seed, ok: false, detail: "ChannelAgency ckpt diverged".into() }; }

    let mut ta = ContactToolTracker::new(10, 6, 4, seed + 0x4302, mode).unwrap();
    let f0 = vec![0u8; 60];
    ta.reconnect(SensoryInput::new(10, 6, &f0), Some((2, 2))).unwrap();
    for _ in 0..10 { ta.step(Some(SensoryInput::new(10, 6, &f0)), None, Some((2, 2)), Some((1, 0)), true).unwrap(); }
    if ta.action_updates() != 0 { return RoCkptSeed { seed, ok: false, detail: "ContactToolTracker mutated on None action".into() }; }
    let mk = |ax: usize, bx: usize| { let mut f = vec![0u8; 60]; f[20 + ax] = 1; f[20 + bx] = 1; f };
    for r in 0..24usize {
        let (ax, bx) = (1 + r % 4, 2 + r % 4);
        let fr = mk(ax, bx);
        if r % 4 == 0 { ta.reconnect(SensoryInput::new(10, 6, &fr), Some((ax as i32, 2))).unwrap(); }
        else { ta.step(Some(SensoryInput::new(10, 6, &fr)), Some(1), Some((ax as i32, 2)), Some((1, 0)), true).unwrap(); }
    }
    let tsnap = ta.save_bytes().unwrap();
    for a in 0..4 { let _ = ta.query_push(a).unwrap(); let _ = ta.query_push_dir(a).unwrap(); }
    if ta.save_bytes().unwrap() != tsnap { return RoCkptSeed { seed, ok: false, detail: "ContactToolTracker query mutated state".into() }; }
    let mut tb = ContactToolTracker::load_bytes(&tsnap).unwrap();
    for r in 24..60usize {
        if r == 33 { ta.step(None, None, None, None, true).unwrap(); tb.step(None, None, None, None, true).unwrap(); continue; }
        let (ax, bx) = (1 + r % 4, 2 + r % 4);
        let fr = mk(ax, bx);
        ta.step(Some(SensoryInput::new(10, 6, &fr)), Some(1), Some((ax as i32, 2)), Some((1, 0)), r % 2 == 0).unwrap();
        tb.step(Some(SensoryInput::new(10, 6, &fr)), Some(1), Some((ax as i32, 2)), Some((1, 0)), r % 2 == 0).unwrap();
    }
    if ta.save_bytes().unwrap() != tb.save_bytes().unwrap() { return RoCkptSeed { seed, ok: false, detail: "ContactToolTracker ckpt diverged".into() }; }
    RoCkptSeed { seed, ok: true, detail: "ok".into() }
}

// ---------- 6. S40_conjunctive_wall_probe (EXPLICIT DIAGNOSTIC PROBE — NOT a tweaked gate!) ----------
fn run_wall_probe(seed: u64, mode: Mode) -> WallProbeSeed {
    let mut ca = ChannelAgency::new(StreamConfig::new(3, 4, 6, seed + 0x4401, mode)).unwrap();
    ca.reconnect(&[0, 0, 0]).unwrap();
    let (mut rng, mut ah) = (seed.wrapping_add(0x4401).max(1), [None::<u16>; 6]);
    let (mut mx, mut bsum, mut bcnt) = ([0.0f32; 3], [0.0f64; 3], 0u64);
    for t in 1..=1_600usize {
        let obs = [
            match (ah[0], ah[3]) { (Some(a), Some(b)) => ((a & 1) ^ (b & 1)) as u8, _ => 0 },
            match (ah[1], ah[4]) { (Some(a), Some(b)) => u8::from(a == b), _ => 0 },
            u8::from(ah[0] == Some(0) && ah[3] == Some(0)),
        ];
        if t > 800 {
            bcnt += 1;
            for (c, &y) in obs.iter().enumerate() {
                let p = ah[0].map_or(0.5, |a| ca.query_channel(c, 1, a).unwrap());
                bsum[c] += f64::from((p - f32::from(y)).powi(2));
            }
        }
        ca.step(Some(&obs), ah[0], true).unwrap();
        for (c, dst) in mx.iter_mut().enumerate() { *dst = dst.max(ca.max_authority(c)); }
        ah.rotate_right(1); ah[0] = Some((next_u32(&mut rng) % 4) as u16);
    }
    WallProbeSeed {
        seed,
        xor_max_auth: mx[0], xor_end_max: ca.max_authority(0), xor_brier_2h: bsum[0] / bcnt.max(1) as f64,
        eq_max_auth: mx[1], eq_end_max: ca.max_authority(1), eq_brier_2h: bsum[1] / bcnt.max(1) as f64,
        and_max_auth: mx[2], and_end_max: ca.max_authority(2), and_brier_2h: bsum[2] / bcnt.max(1) as f64,
    }
}

fn bench_stream_tp(mode: Mode, label: &str) -> TpRow {
    const TICKS: usize = 32_768;
    let mut ca = ChannelAgency::new(StreamConfig::new(16, 4, 6, 5340, mode)).unwrap();
    let mut obs = [0u8; 16]; ca.reconnect(&obs).unwrap();
    let t0 = Instant::now();
    for t in 0..TICKS {
        let a = (t & 3) as u16;
        obs[0] = u8::from(a == 0); obs[4] = u8::from(t % 4 == 0);
        ca.step(Some(&obs), Some(a), true).unwrap();
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-9);
    TpRow { mode: label.into(), task: "stream_16ch_lag6".into(), ticks: TICKS, ticks_per_sec: TICKS as f64 / dt, us_per_tick: 1e6 * dt / TICKS as f64 }
}

fn bench_tool_tp(mode: Mode, label: &str) -> TpRow {
    const TICKS: usize = 65_536;
    let mut tr = ContactToolTracker::new(16, 10, 4, 5340, mode).unwrap();
    let mut buf = vec![0u8; 160]; buf[80 + 4] = 1; buf[80 + 5] = 1;
    tr.reconnect(SensoryInput::new(16, 10, &buf), Some((4, 5))).unwrap();
    let t0 = Instant::now();
    for t in 0..TICKS {
        let ax = 2 + (t % 10); buf.fill(0); buf[80 + ax] = 1; buf[80 + ax + 1] = 1;
        tr.step(Some(SensoryInput::new(16, 10, &buf)), Some(1), Some((ax as i32, 5)), Some((1, 0)), true).unwrap();
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-9);
    TpRow { mode: label.into(), task: "contact_tool_16x10".into(), ticks: TICKS, ticks_per_sec: TICKS as f64 / dt, us_per_tick: 1e6 * dt / TICKS as f64 }
}

fn eval_gates(m: &ModeStage40) -> Vec<GateRow> {
    let mut g = Vec::new();
    let abs_ok = m.abstract_stream.iter().filter(|x| {
        x.direct_roles_ok && x.dist_roles_ok && x.static_roles_ok
            && x.set_auth >= 0.70 && x.tog_auth >= 0.70 && x.latch_auth >= 0.70 && x.noisy10_2h_mean >= 0.60
            && x.dist_max_auth <= 0.10 && x.null_world_max_auth <= 0.10
            && x.remap_pre >= 0.70 && x.remap_post >= 0.70 && x.remap_ret >= 1 && x.remap_hb >= 1
            && x.ctrl_util >= 2.0 * x.rand_util
    }).count();
    let null_ok = m.abstract_stream.iter().filter(|x| x.null_world_max_auth <= 0.10).count();
    let (kd, kr) = (mean(m.abstract_stream.iter().map(|x| x.verify_k_dis as f64)), mean(m.abstract_stream.iter().map(|x| x.verify_k_rnd as f64)));
    g.push(GateRow {
        id: "S40_abstract_stream".into(),
        pass: abs_ok >= 11 && null_ok == 12 && kd < 0.5 * kr,
        detail: format!("{abs_ok}/12 (need >=11/12), null={null_ok}/12 (max={:.4}); set={:.2} tog={:.2} latch={:.2} n10_2h={:.2}(end={:.2},rf={:.2}) dist_max={:.4} | remap_hb={}/12 | verify k={kd:.1} vs rnd={kr:.1} | ctrl={:.3} vs rnd={:.3}",
            m.abstract_stream.iter().map(|x| x.null_world_max_auth).fold(0.0f32, f32::max),
            mean(m.abstract_stream.iter().map(|x| f64::from(x.set_auth))),
            mean(m.abstract_stream.iter().map(|x| f64::from(x.tog_auth))),
            mean(m.abstract_stream.iter().map(|x| f64::from(x.latch_auth))),
            mean(m.abstract_stream.iter().map(|x| x.noisy10_2h_mean)),
            mean(m.abstract_stream.iter().map(|x| f64::from(x.noisy10_end_auth))),
            mean(m.abstract_stream.iter().map(|x| x.noisy10_role_frac_2h)),
            m.abstract_stream.iter().map(|x| x.dist_max_auth).fold(0.0f32, f32::max),
            m.abstract_stream.iter().filter(|x| x.remap_ret >= 1 && x.remap_hb >= 1 && x.remap_post >= 0.70).count(),
            mean(m.abstract_stream.iter().map(|x| x.ctrl_util)),
            mean(m.abstract_stream.iter().map(|x| x.rand_util))),
    });

    let del_ok = m.delayed_switch.iter().filter(|x| {
        x.lag3_role_ok && x.lag3_best == 3 && x.lag3_auth >= 0.70
            && x.lag4_role_ok && x.lag4_best == 4 && x.lag4_auth >= 0.70
            && x.lag5_best_2h == 5 && x.lag5_2h_mean >= 0.55
            && x.wrong_lag_max <= 0.10 && x.dist_max_auth <= 0.10
            && x.ctrl_rate >= 0.75 && x.ctrl_rate >= 2.5 * x.rand_rate
            && x.cut_post_auth < 0.30 && x.cut_ret_delta >= 1
    }).count();
    let l1_ok = m.delayed_switch.iter().filter(|x| x.lag1_ablation_max <= 0.10).count();
    g.push(GateRow {
        id: "S40_delayed_switch".into(),
        pass: del_ok >= 11 && l1_ok == 12,
        detail: format!("{del_ok}/12 (need >=11/12), lag1_abl={l1_ok}/12 (max={:.4}); l3={:.2} l4={:.2} l5_2h={:.2}(end={:.2}) wrong_max={:.4} dist_max={:.4} | ctrl={:.3} vs rnd={:.3} | cut={:.2}->{:.2}({}/12 ret)",
            m.delayed_switch.iter().map(|x| x.lag1_ablation_max).fold(0.0f32, f32::max),
            mean(m.delayed_switch.iter().map(|x| f64::from(x.lag3_auth))),
            mean(m.delayed_switch.iter().map(|x| f64::from(x.lag4_auth))),
            mean(m.delayed_switch.iter().map(|x| x.lag5_2h_mean)),
            mean(m.delayed_switch.iter().map(|x| f64::from(x.lag5_end_auth))),
            m.delayed_switch.iter().map(|x| x.wrong_lag_max).fold(0.0f32, f32::max),
            m.delayed_switch.iter().map(|x| x.dist_max_auth).fold(0.0f32, f32::max),
            mean(m.delayed_switch.iter().map(|x| x.ctrl_rate)),
            mean(m.delayed_switch.iter().map(|x| x.rand_rate)),
            mean(m.delayed_switch.iter().map(|x| f64::from(x.cut_pre_auth))),
            mean(m.delayed_switch.iter().map(|x| f64::from(x.cut_post_auth))),
            m.delayed_switch.iter().filter(|x| x.cut_post_auth < 0.30 && x.cut_ret_delta >= 1).count()),
    });

    let tool_seed_ok = |x: &IndirectToolSeed| {
        x.body_auth >= 0.70 && x.box_auth >= 0.70 && x.wall_max_auth <= 0.10 && x.ball_end_auth <= 0.10
            && x.agent_caps >= 4 && (x.agent_caps as f64) >= 3.0 * (x.rand_caps as f64)
            && x.nail_post_auth < 0.30 && x.nail_ret_delta >= 1
    };
    let tool_ok = m.indirect_tool.iter().filter(|x| tool_seed_ok(x)).count();
    let id_ok = m.indirect_tool.iter().filter(|x| !x.rotated90 && tool_seed_ok(x)).count();
    let rot_ok = m.indirect_tool.iter().filter(|x| x.rotated90 && tool_seed_ok(x)).count();
    let tnull_ok = m.indirect_tool.iter().filter(|x| x.null_tool_max_auth <= 0.10).count();
    g.push(GateRow {
        id: "S40_indirect_tool_2d".into(),
        pass: tool_ok >= 11 && tnull_ok == 12,
        detail: format!("{tool_ok}/12 (id={id_ok}/6, rot90={rot_ok}/6; need >=11/12), null_tool={tnull_ok}/12 (max={:.4}); body={:.2} box={:.2} wall_max={:.4} ball_end_max={:.4}(peak={:.4}) | caps={:.1} vs rnd={:.1} vs notool={:.1} | nail={:.2}->{:.2}({}/12 ret)",
            m.indirect_tool.iter().map(|x| x.null_tool_max_auth).fold(0.0f32, f32::max),
            mean(m.indirect_tool.iter().map(|x| f64::from(x.body_auth))),
            mean(m.indirect_tool.iter().map(|x| f64::from(x.box_auth))),
            m.indirect_tool.iter().map(|x| x.wall_max_auth).fold(0.0f32, f32::max),
            m.indirect_tool.iter().map(|x| x.ball_end_auth).fold(0.0f32, f32::max),
            m.indirect_tool.iter().map(|x| x.ball_max_auth).fold(0.0f32, f32::max),
            mean(m.indirect_tool.iter().map(|x| f64::from(x.agent_caps))),
            mean(m.indirect_tool.iter().map(|x| f64::from(x.rand_caps))),
            mean(m.indirect_tool.iter().map(|x| f64::from(x.no_tool_caps))),
            mean(m.indirect_tool.iter().map(|x| f64::from(x.nail_pre_auth))),
            mean(m.indirect_tool.iter().map(|x| f64::from(x.nail_post_auth))),
            m.indirect_tool.iter().filter(|x| x.nail_post_auth < 0.30 && x.nail_ret_delta >= 1).count()),
    });

    let ro_ok = m.ro_ckpt.iter().filter(|x| x.ok).count();
    g.push(GateRow { id: "S40_ro_ckpt".into(), pass: ro_ok == 12, detail: format!("{ro_ok}/12 (need 12/12)") });

    let nb_ok = m.no_body.iter().filter(|x| x.false_self_frac == 0.0 && x.max_local_auth <= 0.10 && x.max_ego_auth <= 0.10 && x.jit_max_local <= 0.10 && x.jit_max_ego <= 0.10 && x.auto_max_ego <= 0.10).count();
    let cr_ok = m.cross.iter().filter(|x| x.true_self_frac >= 0.90 && x.wrong_on_dist <= 0.05 && x.end_local_auth >= 0.70).count();
    g.push(GateRow {
        id: "S40_core_regression".into(),
        pass: nb_ok == 12 && cr_ok >= 10,
        detail: format!("no_body={nb_ok}/12 (need 12/12, max_fs={:.4}), cross={cr_ok}/12 (need >=10/12, true={:.4})",
            m.no_body.iter().map(|x| x.false_self_frac).fold(0.0f64, f64::max),
            mean(m.cross.iter().map(|x| x.true_self_frac))),
    });
    g
}

fn fmt_probe(w: &[WallProbeSeed]) -> String {
    format!("ExpectedWall (single-lag diagnostic): xor_1_4 max={:.4}(end={:.4}, brier={:.4}) | eq_2_5 max={:.4}(end={:.4}, brier={:.4}) | and_1_4 max={:.4}(end_m={:.4}, brier={:.4})",
        w.iter().map(|x| x.xor_max_auth).fold(0.0f32, f32::max),
        w.iter().map(|x| x.xor_end_max).fold(0.0f32, f32::max),
        mean(w.iter().map(|x| x.xor_brier_2h)),
        w.iter().map(|x| x.eq_max_auth).fold(0.0f32, f32::max),
        w.iter().map(|x| x.eq_end_max).fold(0.0f32, f32::max),
        mean(w.iter().map(|x| x.eq_brier_2h)),
        w.iter().map(|x| x.and_max_auth).fold(0.0f32, f32::max),
        mean(w.iter().map(|x| f64::from(x.and_end_max))),
        mean(w.iter().map(|x| x.and_brier_2h)))
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage40 {
    ModeStage40 {
        mode: label.into(),
        abstract_stream: pmap(&SEEDS, th, |&s| run_abstract_stream(s, mode)),
        delayed_switch: pmap(&SEEDS, th, |&s| run_delayed_switch(s, mode)),
        indirect_tool: pmap(&SEEDS, th, |&s| run_indirect_tool(s, mode)),
        ro_ckpt: pmap(&SEEDS, th, |&s| run_ro_ckpt(s, mode)),
        no_body: pmap(&SEEDS, th, |&s| run_no_body(s, mode)),
        cross: pmap(&SEEDS, th, |&s| run_cross_cfg(s, mode, false)),
        wall_probe: pmap(&SEEDS, th, |&s| run_wall_probe(s, mode)),
    }
}

pub fn run_stage40(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let (sb, ss) = (run_mode(Mode::SpikingBinary, "SpikingBinary", threads), run_mode(Mode::SparseScalar, "SparseScalar", threads));
    let tp = vec![
        bench_stream_tp(Mode::SpikingBinary, "SpikingBinary"), bench_tool_tp(Mode::SpikingBinary, "SpikingBinary"),
        bench_stream_tp(Mode::SparseScalar, "SparseScalar"), bench_tool_tp(Mode::SparseScalar, "SparseScalar"),
    ];
    let (ps, pr) = (fmt_probe(&sb.wall_probe), fmt_probe(&ss.wall_probe));
    let report = Stage40Report {
        prereg_version: "stage4-0-v2-frozen-a1f6452", prereg_commit: "a1f6452",
        seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(),
        gates_spiking_binary: eval_gates(&sb), gates_sparse_scalar_ref: eval_gates(&ss),
        probe_summary_spiking: ps, probe_summary_scalar: pr,
        spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp,
    };
    let (psb, pss) = (report.gates_spiking_binary.iter().filter(|x| x.pass).count(), report.gates_sparse_scalar_ref.iter().filter(|x| x.pass).count());
    println!("=== Stage 4.0 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary ({psb}/{} PASS):", report.gates_spiking_binary.len());
    for g in &report.gates_spiking_binary { println!("  {:<25} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("  {:<25} WALL {}", "S40_conjunctive_probe", report.probe_summary_spiking);
    println!("[REFERENCE ONLY] Mode::SparseScalar ({pss}/{} PASS):", report.gates_sparse_scalar_ref.len());
    for g in &report.gates_sparse_scalar_ref { println!("  {:<25} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("  {:<25} WALL {}", "S40_conjunctive_probe", report.probe_summary_scalar);
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core { println!("  {:<14} {:<18} {:>9.0} ticks/s ({:.2} us/tick)", r.mode, r.task, r.ticks_per_sec, r.us_per_tick); }
    if let Some(path) = out_path {
        if let Some(p) = std::path::Path::new(path).parent() && !p.as_os_str().is_empty() { std::fs::create_dir_all(p).map_err(|e| e.to_string())?; }
        std::fs::write(path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        println!("WROTE {path}");
    }
    Ok(())
}
