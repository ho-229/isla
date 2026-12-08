//! Stage 3.1 frozen bare-graph second-order crucibles (`Zone` + emergent `Assembly`).
//!
//! Unseen seeds `3740..=3751` (Stage 3.1 v4). Reports `Mode::SpikingBinary` (primary) and
//! `Mode::SparseScalar` (isomorphic continuous reference) separately.

use isla_core::graph::Mode;
use isla_core::zone::{ZoneAblations, ZoneGraph, ZoneGraphConfig};
use serde::Serialize;
use std::collections::BTreeMap;
use std::time::Instant;

const SEEDS: [u64; 12] = [3740, 3741, 3742, 3743, 3744, 3745, 3746, 3747, 3748, 3749, 3750, 3751];
const ARMS: [&str; 9] = ["full", "no_dend", "no_delay", "with_z2_fb", "z1_only", "z1_4trace", "no_rec", "fixed_z2", "no_td_ctx"];

#[derive(Clone, Copy)]
struct Rng(u64);
impl Rng {
    fn new(seed: u64, salt: u64) -> Self { Self(seed.wrapping_add(salt.wrapping_mul(0x9e37_79b9_7f4a_7c15))) }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn bit(&mut self) -> u8 { (self.next_u64() & 1) as u8 }
}

fn make_graph(arm: &str, d: usize, na: u16, seed: u64, mode: Mode) -> ZoneGraph {
    let cfg = match arm {
        "z1_only" => ZoneGraphConfig::single_zone(d, na, seed, mode, vec![1.0, 0.5]),
        "z1_4trace" => ZoneGraphConfig::single_zone(d, na, seed, mode, vec![1.0, 0.25, 0.0625, 0.015_625]),
        "no_dend" => ZoneGraphConfig::two_zone(d, na, seed, mode).with_ablations(ZoneAblations { no_dend_gate: true, ..Default::default() }),
        "no_delay" => ZoneGraphConfig::two_zone(d, na, seed, mode).with_ablations(ZoneAblations { no_delay: true, ..Default::default() }),
        "no_rec" => ZoneGraphConfig::two_zone(d, na, seed, mode).with_ablations(ZoneAblations { no_rec: true, ..Default::default() }),
        "no_hebb_rec" => ZoneGraphConfig::two_zone(d, na, seed, mode).with_ablations(ZoneAblations { no_hebb_rec: true, ..Default::default() }),
        "with_hebb" => { let mut c = ZoneGraphConfig::two_zone(d, na, seed, mode); c.zones[1].hebb_rec = true; c },
        "fixed_z2" => ZoneGraphConfig::two_zone(d, na, seed, mode).with_ablations(ZoneAblations { fixed_upper: true, ..Default::default() }),
        "with_z2_fb" => ZoneGraphConfig::two_zone(d, na, seed, mode).with_ablations(ZoneAblations { with_upper_fb: true, ..Default::default() }),
        "no_td_ctx" => ZoneGraphConfig::two_zone(d, na, seed, mode).with_ablations(ZoneAblations { no_td_ctx: true, ..Default::default() }),
        _ => ZoneGraphConfig::two_zone(d, na, seed, mode),
    };
    ZoneGraph::new(cfg).unwrap()
}

fn jaccard(a: &[(usize, f32)], b: &[(usize, f32)]) -> f64 {
    if a.is_empty() && b.is_empty() { return 1.0; }
    let inter = a.iter().filter(|&&(i, _)| b.iter().any(|&(j, _)| j == i)).count();
    let uni = a.len() + b.len() - inter;
    if uni == 0 { 0.0 } else { inter as f64 / uni as f64 }
}

#[derive(Clone, Serialize)]
pub struct T1Seed {
    pub seed: u64, pub arm: String, pub acc_512: f64, pub acc_2048: f64, pub brier_2048: f64,
    pub swap_flip: f64, pub mute_acc: f64,
    pub active_cov: f64, pub reuse_frac: f64, pub jac_same: f64, pub jac_diff: f64,
    pub query_ro_ok: bool, pub ckpt_ok: bool,
    pub sg_y: f32, pub sg_noise_max: f32,
}

#[derive(Clone, Serialize)]
pub struct T2Seed {
    pub seed: u64, pub arm: String, pub acc_512: f64, pub acc_2048: f64, pub brier_2048: f64,
    pub swap_flip: f64, pub mute_acc: f64,
    pub jac_same_rule_diff_pair: f64, pub jac_diff_rule_half_overlap: f64,
    pub active_cov: f64, pub reuse_frac: f64, pub jac_same: f64, pub jac_diff: f64,
}

#[derive(Clone, Serialize)]
pub struct T3Seed {
    pub seed: u64, pub arm: String, pub full_acc: f64, pub partial_acc: f64,
    pub jac_same: f64, pub jac_other: f64, pub jac_gap: f64, pub washout_gap: f64,
}

#[derive(Clone, Serialize)]
pub struct ThroughputRow {
    pub mode: String, pub task: String, pub ticks: usize, pub elapsed_sec: f64,
    pub ticks_per_sec: f64, pub us_per_tick: f64, pub mean_edge_visits: f64,
}

#[derive(Clone, Serialize)]
pub struct GateRow { pub id: String, pub pass: bool, pub detail: String }

#[derive(Serialize)]
pub struct ModeReport {
    pub mode: String,
    pub t1: BTreeMap<String, Vec<T1Seed>>,
    pub t2: BTreeMap<String, Vec<T2Seed>>,
    pub t3: BTreeMap<String, Vec<T3Seed>>,
}

#[derive(Serialize)]
pub struct Stage3Report {
    pub prereg_version: &'static str,
    pub seeds: Vec<u64>,
    pub elapsed_sec: f64,
    pub spiking_binary: ModeReport,
    pub sparse_scalar_ref: ModeReport,
    pub throughput_single_core: Vec<ThroughputRow>,
    pub gates_spiking_binary: Vec<GateRow>,
    pub gates_sparse_scalar_ref: Vec<GateRow>,
}

fn noise_frame<const D: usize>(rng: &mut Rng, n_start: usize, n_end: usize) -> [u8; D] {
    let mut o = [0u8; D];
    for x in &mut o[n_start..n_end] { *x = rng.bit(); }
    o
}

fn assembly_audit(h_dim: usize, sets_a: &[Vec<(usize, f32)>], sets_b: &[Vec<(usize, f32)>]) -> (f64, f64, f64, f64) {
    let (mut ca, mut cb) = (vec![0usize; h_dim], vec![0usize; h_dim]);
    for s in sets_a { for &(j, _) in s { ca[j] += 1; } }
    for s in sets_b { for &(j, _) in s { cb[j] += 1; } }
    let tot = (sets_a.len() + sets_b.len()).max(1);
    let min_cnt = (tot / 100).max(1);
    let mut active = 0usize;
    let mut reused = 0usize;
    for j in 0..h_dim {
        if ca[j] + cb[j] >= min_cnt {
            active += 1;
            if ca[j] >= min_cnt && cb[j] >= min_cnt { reused += 1; }
        }
    }
    let m = sets_a.len().min(sets_b.len()).min(48);
    let (mut js, mut jd, mut cs, mut cd) = (0.0, 0.0, 0usize, 0usize);
    for i in 0..m {
        for k in (i + 1)..m {
            js += jaccard(&sets_a[i], &sets_a[k]) + jaccard(&sets_b[i], &sets_b[k]);
            cs += 2;
        }
        for k in 0..m {
            jd += jaccard(&sets_a[i], &sets_b[k]);
            cd += 1;
        }
    }
    (active as f64 / h_dim as f64, reused as f64 / active.max(1) as f64, js / cs.max(1) as f64, jd / cd.max(1) as f64)
}

// ---------- T1: Identical immediate frame, opposite temporal order (AB vs BA) ----------
fn eval_t1(base: &ZoneGraph, seed: u64, salt: u64, do_probes: bool) -> (f64, f64, f64, f64, (f64, f64, f64, f64)) {
    const D: usize = 8;
    const GAP: usize = 2;
    const HOLD: usize = 6;
    const PAIRS: usize = 128;
    let mut rng = Rng::new(seed, salt);
    let has_z2 = base.num_zones() >= 2;
    let (mut ok, mut tot, mut brier) = (0usize, 0usize, 0.0f64);
    let (mut sw_ok, mut sw_tot, mut mt_ok, mut mt_tot) = (0usize, 0usize, 0usize, 0usize);
    let (mut sets_ab, mut sets_ba) = (Vec::new(), Vec::new());

    for pi in 0..PAIRS {
        let mut ga = base.clone();
        let mut gb = base.clone();
        let open = noise_frame::<D>(&mut rng, 3, 6);
        ga.reconnect(&open).unwrap();
        gb.reconnect(&open).unwrap();
        let mut pa = u16::from(rng.bit());
        // Washout 6 noise ticks
        for _ in 0..6 {
            let nf = noise_frame::<D>(&mut rng, 3, 6);
            ga.step(Some(&nf), Some(pa), false).unwrap();
            gb.step(Some(&nf), Some(pa), false).unwrap();
            pa = u16::from(rng.bit());
        }
        // First pulse: A on ga, B on gb (shared noise)
        let n0 = noise_frame::<D>(&mut rng, 3, 6);
        let (mut fa, mut fb) = (n0, n0);
        fa[0] = 1; fb[1] = 1;
        ga.step(Some(&fa), Some(pa), false).unwrap();
        gb.step(Some(&fb), Some(pa), false).unwrap();
        pa = u16::from(rng.bit());
        for _ in 0..GAP {
            let nf = noise_frame::<D>(&mut rng, 3, 6);
            ga.step(Some(&nf), Some(pa), false).unwrap();
            gb.step(Some(&nf), Some(pa), false).unwrap();
            pa = u16::from(rng.bit());
        }
        // Second pulse: B on ga, A on gb
        let n1 = noise_frame::<D>(&mut rng, 3, 6);
        let (mut fa, mut fb) = (n1, n1);
        fa[1] = 1; fb[0] = 1;
        ga.step(Some(&fa), Some(pa), false).unwrap();
        gb.step(Some(&fb), Some(pa), false).unwrap();
        pa = u16::from(rng.bit());
        // Shared noise hold
        for _ in 0..HOLD {
            let nf = noise_frame::<D>(&mut rng, 3, 6);
            ga.step(Some(&nf), Some(pa), false).unwrap();
            gb.step(Some(&nf), Some(pa), false).unwrap();
            pa = u16::from(rng.bit());
        }
        let mut go = noise_frame::<D>(&mut rng, 3, 6);
        go[2] = 1;
        let act = u16::from(rng.bit());
        let (ya, yb) = (1u8 ^ act as u8, act as u8);

        if do_probes && has_z2 {
            let (za, zb) = (ga.zone_state(1), gb.zone_state(1));
            let (mut gas, mut gbs) = (ga.clone(), gb.clone());
            gas.set_zone_state(1, zb);
            gbs.set_zone_state(1, za);
            gas.step(Some(&go), Some(pa), false).unwrap();
            gbs.step(Some(&go), Some(pa), false).unwrap();
            sw_ok += usize::from(u8::from(gas.query(act).unwrap()[7] >= 0.5) == yb);
            sw_ok += usize::from(u8::from(gbs.query(act).unwrap()[7] >= 0.5) == ya);
            sw_tot += 2;

            let (mut gam, mut gbm) = (ga.clone(), gb.clone());
            gam.set_zone_muted(1, true);
            gbm.set_zone_muted(1, true);
            gam.step(Some(&go), Some(pa), false).unwrap();
            gbm.step(Some(&go), Some(pa), false).unwrap();
            mt_ok += usize::from(u8::from(gam.query(act).unwrap()[7] >= 0.5) == ya);
            mt_ok += usize::from(u8::from(gbm.query(act).unwrap()[7] >= 0.5) == yb);
            mt_tot += 2;
        }

        ga.step(Some(&go), Some(pa), false).unwrap();
        gb.step(Some(&go), Some(pa), false).unwrap();
        if do_probes && has_z2 && pi < 64 {
            sets_ab.push(ga.zone_spikes(1).to_vec());
            sets_ba.push(gb.zone_spikes(1).to_vec());
        }
        let (p_a, p_b) = (f64::from(ga.query(act).unwrap()[7]), f64::from(gb.query(act).unwrap()[7]));
        ok += usize::from(u8::from(p_a >= 0.5) == ya) + usize::from(u8::from(p_b >= 0.5) == yb);
        brier += (p_a - f64::from(ya)).powi(2) + (p_b - f64::from(yb)).powi(2);
        tot += 2;
    }
    let audit = if do_probes && has_z2 { assembly_audit(base.zone_dim(1), &sets_ab, &sets_ba) } else { (0.0, 0.0, 0.0, 0.0) };
    (ok as f64 / tot as f64, brier / tot as f64,
     if sw_tot > 0 { sw_ok as f64 / sw_tot as f64 } else { 0.0 },
     if mt_tot > 0 { mt_ok as f64 / mt_tot as f64 } else { 0.0 }, audit)
}

fn run_t1_seed(seed: u64, mode: Mode, arm: &str) -> T1Seed {
    const D: usize = 8;
    const GAP: usize = 2;
    const HOLD: usize = 6;
    const WASH: usize = 8;
    const FULL: usize = 2_048;
    let mut g = make_graph(arm, D, 2, seed, mode);
    let mut rng = Rng::new(seed, 0x3101);
    let open = noise_frame::<D>(&mut rng, 3, 6);
    g.reconnect(&open).unwrap();
    let mut pa = u16::from(rng.bit());
    let mut acc_512 = 0.0;
    let (mut query_ro_ok, mut ckpt_ok) = (true, true);

    for tr in 0..FULL {
        let is_ab = rng.bit() == 1;
        let mut f0 = noise_frame::<D>(&mut rng, 3, 6);
        f0[usize::from(!is_ab)] = 1;
        g.step(Some(&f0), Some(pa), true).unwrap();
        pa = u16::from(rng.bit());
        for _ in 0..GAP {
            let nf = noise_frame::<D>(&mut rng, 3, 6);
            g.step(Some(&nf), Some(pa), true).unwrap();
            pa = u16::from(rng.bit());
        }
        let mut f1 = noise_frame::<D>(&mut rng, 3, 6);
        f1[usize::from(is_ab)] = 1;
        g.step(Some(&f1), Some(pa), true).unwrap();
        pa = u16::from(rng.bit());
        for _ in 0..HOLD {
            let nf = noise_frame::<D>(&mut rng, 3, 6);
            g.step(Some(&nf), Some(pa), true).unwrap();
            pa = u16::from(rng.bit());
        }
        let mut go = noise_frame::<D>(&mut rng, 3, 6);
        go[2] = 1;
        g.step(Some(&go), Some(pa), true).unwrap();
        let act = u16::from(rng.bit());
        let mut ans = noise_frame::<D>(&mut rng, 3, 6);
        ans[7] = u8::from(is_ab) ^ act as u8;
        g.step(Some(&ans), Some(act), true).unwrap();
        pa = u16::from(rng.bit());
        for _ in 0..WASH {
            let nf = noise_frame::<D>(&mut rng, 3, 6);
            g.step(Some(&nf), Some(pa), true).unwrap();
            pa = u16::from(rng.bit());
        }
        if tr + 1 == 512 { acc_512 = eval_t1(&g, seed, 0x3151, false).0; }
        if arm == "full" && tr == 1024 {
            let before = g.save_bytes().unwrap();
            let _ = g.query(0).unwrap();
            let _ = g.query(1).unwrap();
            if g.save_bytes().unwrap() != before { query_ro_ok = false; }
            let mut copy = ZoneGraph::load_bytes(&before).unwrap();
            let probe = [1, 0, 0, 1, 0, 1, 0, 0];
            if g.clone().step(Some(&probe), Some(1), true).unwrap() != copy.step(Some(&probe), Some(1), true).unwrap() {
                ckpt_ok = false;
            }
        }
    }
    let (acc_2048, brier_2048, swap_flip, mute_acc, (active_cov, reuse_frac, jac_same, jac_diff)) =
        eval_t1(&g, seed, 0x3199, arm == "full");
    let sg = g.skill_gates();
    T1Seed {
        seed, arm: arm.into(), acc_512, acc_2048, brier_2048, swap_flip, mute_acc,
        active_cov, reuse_frac, jac_same, jac_diff, query_ro_ok, ckpt_ok,
        sg_y: sg[7], sg_noise_max: sg[3..6].iter().copied().fold(0.0f32, f32::max),
    }
}

// ---------- T2: Higher-order delayed relation binding y = q ^ (c1 ^ c2) ^ a ----------
fn eval_t2(base: &ZoneGraph, seed: u64, salt: u64, do_probes: bool) -> (f64, f64, f64, f64, f64, f64, (f64, f64, f64, f64)) {
    const D: usize = 10;
    const HOLD: usize = 6;
    const PAIRS: usize = 128;
    let mut rng = Rng::new(seed, salt);
    let has_z2 = base.num_zones() >= 2;
    let (mut ok, mut tot, mut brier) = (0usize, 0usize, 0.0f64);
    let (mut sw_ok, mut sw_tot, mut mt_ok, mut mt_tot) = (0usize, 0usize, 0usize, 0usize);
    let (mut j_sr_dp, mut j_dr_ho, mut jc) = (0.0, 0.0, 0usize);
    let (mut sets_same, mut sets_diff) = (Vec::new(), Vec::new());

    for pi in 0..PAIRS {
        let mut gs = [base.clone(), base.clone(), base.clone(), base.clone()]; // 00, 11 (SAME), 01, 10 (DIFF)
        let open = noise_frame::<D>(&mut rng, 6, 9);
        for g in &mut gs { g.reconnect(&open).unwrap(); }
        let mut pa = u16::from(rng.bit());
        for _ in 0..4 {
            let nf = noise_frame::<D>(&mut rng, 6, 9);
            for g in &mut gs { g.step(Some(&nf), Some(pa), false).unwrap(); }
            pa = u16::from(rng.bit());
        }
        let n0 = noise_frame::<D>(&mut rng, 6, 9);
        for (idx, &(c1, c2)) in [(0usize, 0usize), (1, 1), (0, 1), (1, 0)].iter().enumerate() {
            let mut f = n0;
            f[c1] = 1; f[2 + c2] = 1;
            gs[idx].step(Some(&f), Some(pa), false).unwrap();
        }
        pa = u16::from(rng.bit());
        for _ in 0..HOLD {
            let nf = noise_frame::<D>(&mut rng, 6, 9);
            for g in &mut gs { g.step(Some(&nf), Some(pa), false).unwrap(); }
            pa = u16::from(rng.bit());
        }
        if do_probes && has_z2 {
            // Right before q: measure pure abstract relation representation in Z2!
            j_sr_dp += jaccard(gs[0].zone_spikes(1), gs[1].zone_spikes(1)); // (0,0) vs (1,1): 0 raw cue overlap, SAME rule
            j_dr_ho += 0.5 * (jaccard(gs[0].zone_spikes(1), gs[2].zone_spikes(1)) + jaccard(gs[0].zone_spikes(1), gs[3].zone_spikes(1))); // 50% raw overlap, DIFF rule
            jc += 1;
            if pi < 64 {
                sets_same.push(gs[pi % 2].zone_spikes(1).to_vec());
                sets_diff.push(gs[2 + (pi % 2)].zone_spikes(1).to_vec());
            }
        }
        let q = rng.bit();
        let act = u16::from(rng.bit());
        let mut fq = noise_frame::<D>(&mut rng, 6, 9);
        fq[4 + usize::from(q)] = 1;
        let (y_same, y_diff) = (q ^ act as u8, q ^ 1 ^ act as u8);

        let si = pi % 2;
        let di = 2 + ((pi / 2) % 2);
        if do_probes && has_z2 {
            let (zs, zd) = (gs[si].zone_state(1), gs[di].zone_state(1));
            let (mut gss, mut gds) = (gs[si].clone(), gs[di].clone());
            gss.set_zone_state(1, zd);
            gds.set_zone_state(1, zs);
            gss.step(Some(&fq), Some(pa), false).unwrap();
            gds.step(Some(&fq), Some(pa), false).unwrap();
            sw_ok += usize::from(u8::from(gss.query(act).unwrap()[9] >= 0.5) == y_diff);
            sw_ok += usize::from(u8::from(gds.query(act).unwrap()[9] >= 0.5) == y_same);
            sw_tot += 2;

            let (mut gsm, mut gdm) = (gs[si].clone(), gs[di].clone());
            gsm.set_zone_muted(1, true);
            gdm.set_zone_muted(1, true);
            gsm.step(Some(&fq), Some(pa), false).unwrap();
            gdm.step(Some(&fq), Some(pa), false).unwrap();
            mt_ok += usize::from(u8::from(gsm.query(act).unwrap()[9] >= 0.5) == y_same);
            mt_ok += usize::from(u8::from(gdm.query(act).unwrap()[9] >= 0.5) == y_diff);
            mt_tot += 2;
        }
        gs[si].step(Some(&fq), Some(pa), false).unwrap();
        gs[di].step(Some(&fq), Some(pa), false).unwrap();
        let (ps, pd) = (f64::from(gs[si].query(act).unwrap()[9]), f64::from(gs[di].query(act).unwrap()[9]));
        ok += usize::from(u8::from(ps >= 0.5) == y_same) + usize::from(u8::from(pd >= 0.5) == y_diff);
        brier += (ps - f64::from(y_same)).powi(2) + (pd - f64::from(y_diff)).powi(2);
        tot += 2;
    }
    let audit = if do_probes && has_z2 { assembly_audit(base.zone_dim(1), &sets_same, &sets_diff) } else { (0.0, 0.0, 0.0, 0.0) };
    (ok as f64 / tot as f64, brier / tot as f64,
     if sw_tot > 0 { sw_ok as f64 / sw_tot as f64 } else { 0.0 },
     if mt_tot > 0 { mt_ok as f64 / mt_tot as f64 } else { 0.0 },
     j_sr_dp / jc.max(1) as f64, j_dr_ho / jc.max(1) as f64, audit)
}

fn run_t2_seed(seed: u64, mode: Mode, arm: &str) -> T2Seed {
    const D: usize = 10;
    const HOLD: usize = 6;
    const WASH: usize = 8;
    const FULL: usize = 2_048;
    let mut g = make_graph(arm, D, 2, seed, mode);
    let mut rng = Rng::new(seed, 0x3202);
    let open = noise_frame::<D>(&mut rng, 6, 9);
    g.reconnect(&open).unwrap();
    let mut pa = u16::from(rng.bit());
    let mut acc_512 = 0.0;

    for tr in 0..FULL {
        let (c1, c2, q) = (rng.bit(), rng.bit(), rng.bit());
        let mut fc = noise_frame::<D>(&mut rng, 6, 9);
        fc[usize::from(c1)] = 1; fc[2 + usize::from(c2)] = 1;
        g.step(Some(&fc), Some(pa), true).unwrap();
        pa = u16::from(rng.bit());
        for _ in 0..HOLD {
            let nf = noise_frame::<D>(&mut rng, 6, 9);
            g.step(Some(&nf), Some(pa), true).unwrap();
            pa = u16::from(rng.bit());
        }
        let mut fq = noise_frame::<D>(&mut rng, 6, 9);
        fq[4 + usize::from(q)] = 1;
        g.step(Some(&fq), Some(pa), true).unwrap();
        let act = u16::from(rng.bit());
        let mut ans = noise_frame::<D>(&mut rng, 6, 9);
        ans[9] = q ^ (c1 ^ c2) ^ act as u8;
        g.step(Some(&ans), Some(act), true).unwrap();
        pa = u16::from(rng.bit());
        for _ in 0..WASH {
            let nf = noise_frame::<D>(&mut rng, 6, 9);
            g.step(Some(&nf), Some(pa), true).unwrap();
            pa = u16::from(rng.bit());
        }
        if tr + 1 == 512 { acc_512 = eval_t2(&g, seed, 0x3252, false).0; }
    }
    let (acc_2048, brier_2048, swap_flip, mute_acc, jsr, jdr, (active_cov, reuse_frac, jac_same, jac_diff)) =
        eval_t2(&g, seed, 0x3298, arm == "full");
    T2Seed {
        seed, arm: arm.into(), acc_512, acc_2048, brier_2048, swap_flip, mute_acc,
        jac_same_rule_diff_pair: jsr, jac_diff_rule_half_overlap: jdr,
        active_cov, reuse_frac, jac_same, jac_diff,
    }
}

// ---------- T3: Overlapping prototypes, 50% partial cue completion & 16-tick dark washout ----------
fn run_t3_seed(seed: u64, mode: Mode, arm: &str) -> T3Seed {
    const D: usize = 16; // 0..12 cue bits, 12..16 prototype label bits
    const PROTOS: [[usize; 4]; 4] = [
        [0, 1, 2, 3],
        [3, 4, 5, 6],
        [6, 7, 8, 9],
        [9, 10, 11, 0],
    ];
    let mut g = make_graph(arm, D, 2, seed, mode);
    let mut rng = Rng::new(seed, 0x3303);
    let dark = [0u8; D];
    g.reconnect(&dark).unwrap();
    for tr in 0..512usize {
        let p = (tr + (rng.next_u64() as usize)) % 4;
        let mut fp = dark;
        for &b in &PROTOS[p] { fp[b] = 1; }
        g.step(Some(&fp), Some(0), true).unwrap();
        g.step(Some(&fp), Some(0), true).unwrap();
        for _ in 0..4 { g.step(Some(&dark), Some(0), true).unwrap(); }
        let mut ans = dark; ans[12 + p] = 1;
        g.step(Some(&ans), Some(1), true).unwrap();
        for _ in 0..8 { g.step(Some(&dark), Some(0), true).unwrap(); }
    }

    let mut full_refs = Vec::new();
    let mut full_ok = 0usize;
    for (p, bits) in PROTOS.iter().enumerate() {
        let mut gc = g.clone();
        gc.reconnect(&dark).unwrap();
        let mut fp = dark; for &b in bits { fp[b] = 1; }
        gc.step(Some(&fp), Some(0), false).unwrap();
        gc.step(Some(&fp), Some(0), false).unwrap();
        for _ in 0..4 { gc.step(Some(&dark), Some(0), false).unwrap(); }
        let pr = gc.query(1).unwrap();
        let argmax = (0..4).max_by(|&i, &j| pr[12 + i].total_cmp(&pr[12 + j])).unwrap();
        if argmax == p { full_ok += 1; }
        full_refs.push(gc.zone_spikes(1).to_vec());
    }

    // All 6 half-cues (choose 2 of 4 bits) per prototype = 24 partial trials
    let (mut p_ok, mut p_tot, mut js, mut jo, mut ws, mut wo) = (0usize, 0usize, 0.0, 0.0, 0.0, 0.0);
    for (p, bits) in PROTOS.iter().enumerate() {
        for i in 0..4 {
            for j in (i + 1)..4 {
                let mut gc = g.clone();
                gc.reconnect(&dark).unwrap();
                let mut fp = dark; fp[bits[i]] = 1; fp[bits[j]] = 1;
                gc.step(Some(&fp), Some(0), false).unwrap();
                for _ in 0..4 { gc.step(Some(&dark), Some(0), false).unwrap(); }
                let pr = gc.query(1).unwrap();
                let argmax = (0..4).max_by(|&a, &b| pr[12 + a].total_cmp(&pr[12 + b])).unwrap();
                if argmax == p { p_ok += 1; }
                let sp = gc.zone_spikes(1);
                js += jaccard(sp, &full_refs[p]);
                jo += (0..4).filter(|&q| q != p).map(|q| jaccard(sp, &full_refs[q])).sum::<f64>() / 3.0;
                // 16 more dark ticks: verify no runaway infinite hallucination lock
                for _ in 0..16 { gc.step(Some(&dark), Some(0), false).unwrap(); }
                let spw = gc.zone_spikes(1);
                ws += jaccard(spw, &full_refs[p]);
                wo += (0..4).filter(|&q| q != p).map(|q| jaccard(spw, &full_refs[q])).sum::<f64>() / 3.0;
                p_tot += 1;
            }
        }
    }
    let (js_m, jo_m) = (js / p_tot as f64, jo / p_tot as f64);
    T3Seed {
        seed, arm: arm.into(), full_acc: full_ok as f64 / 4.0, partial_acc: p_ok as f64 / p_tot as f64,
        jac_same: js_m, jac_other: jo_m, jac_gap: js_m - jo_m, washout_gap: (ws - wo) / p_tot as f64,
    }
}

fn bench_mode(mode: Mode, label: &str) -> ThroughputRow {
    const TICKS: usize = 32_768;
    let mut g = ZoneGraph::new(ZoneGraphConfig::two_zone(10, 2, 3740, mode)).unwrap();
    let mut rng = Rng::new(3740, 0x3505);
    g.reconnect(&[0u8; 10]).unwrap();
    let mut visits = 0u64;
    let t0 = Instant::now();
    for t in 0..TICKS {
        let mut o = noise_frame::<10>(&mut rng, 6, 9);
        if t % 17 == 0 { o[usize::from(rng.bit())] = 1; o[2 + usize::from(rng.bit())] = 1; }
        if t % 17 == 7 { o[4 + usize::from(rng.bit())] = 1; }
        if t % 17 == 8 { o[9] = rng.bit(); }
        visits += u64::from(g.step(Some(&o), Some(u16::from(rng.bit())), true).unwrap().edge_visits);
    }
    let dt = t0.elapsed().as_secs_f64();
    let tps = TICKS as f64 / dt.max(1e-9);
    ThroughputRow {
        mode: label.into(), task: "t2_two_zone".into(), ticks: TICKS, elapsed_sec: dt,
        ticks_per_sec: tps, us_per_tick: 1e6 / tps.max(1e-9), mean_edge_visits: visits as f64 / TICKS as f64,
    }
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

fn mean(it: impl Iterator<Item = f64>) -> f64 {
    let v: Vec<f64> = it.collect();
    if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 }
}

fn run_mode(mode: Mode, label: &str, threads: usize) -> ModeReport {
    let (mut t1, mut t2, mut t3) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
    for arm in ARMS {
        t1.insert(arm.into(), pmap(&SEEDS, threads, |&s| run_t1_seed(s, mode, arm)));
        t2.insert(arm.into(), pmap(&SEEDS, threads, |&s| run_t2_seed(s, mode, arm)));
    }
    for arm in ["full", "no_rec", "no_dend", "no_delay", "with_hebb"] {
        t3.insert(arm.into(), pmap(&SEEDS, threads, |&s| run_t3_seed(s, mode, arm)));
    }
    ModeReport { mode: label.into(), t1, t2, t3 }
}

fn eval_gates(r: &ModeReport) -> Vec<GateRow> {
    let mut g = Vec::new();
    let t1f = &r.t1["full"];
    let t1z1 = &r.t1["z1_only"];
    let t1_ok = t1f.iter().zip(t1z1).filter(|(a, b)| a.acc_2048 >= 0.85 && (a.acc_2048 - b.acc_2048) >= 0.25).count();
    g.push(GateRow {
        id: "S3_T1_order".into(), pass: t1_ok >= 10,
        detail: format!("{t1_ok}/12 (need >=10); full={:.4} (@512={:.4}) no_dend={:.4} no_del={:.4} w_fb={:.4} z1={:.4} z1_4t={:.4} no_rec={:.4} fix_z2={:.4} no_td={:.4} sg_y={:.2} sg_n={:.2}",
            mean(t1f.iter().map(|x| x.acc_2048)), mean(t1f.iter().map(|x| x.acc_512)),
            mean(r.t1["no_dend"].iter().map(|x| x.acc_2048)), mean(r.t1["no_delay"].iter().map(|x| x.acc_2048)),
            mean(r.t1["with_z2_fb"].iter().map(|x| x.acc_2048)),
            mean(t1z1.iter().map(|x| x.acc_2048)), mean(r.t1["z1_4trace"].iter().map(|x| x.acc_2048)),
            mean(r.t1["no_rec"].iter().map(|x| x.acc_2048)), mean(r.t1["fixed_z2"].iter().map(|x| x.acc_2048)),
            mean(r.t1["no_td_ctx"].iter().map(|x| x.acc_2048)),
            mean(t1f.iter().map(|x| f64::from(x.sg_y))), mean(t1f.iter().map(|x| f64::from(x.sg_noise_max)))),
    });
    let t1s_ok = t1f.iter().filter(|x| x.swap_flip >= 0.80 && x.mute_acc <= 0.60).count();
    g.push(GateRow {
        id: "S3_T1_swap".into(), pass: t1s_ok >= 10,
        detail: format!("{t1s_ok}/12 (need >=10); swap_flip={:.4} mute_acc={:.4}",
            mean(t1f.iter().map(|x| x.swap_flip)), mean(t1f.iter().map(|x| x.mute_acc))),
    });
    let t2f = &r.t2["full"];
    let t2z1 = &r.t2["z1_only"];
    let t2_ok = t2f.iter().zip(t2z1).filter(|(a, b)| a.acc_2048 >= 0.80 && (a.acc_2048 - b.acc_2048) >= 0.20).count();
    g.push(GateRow {
        id: "S3_T2_rel".into(), pass: t2_ok >= 9,
        detail: format!("{t2_ok}/12 (need >=9); full={:.4} (@512={:.4}) no_dend={:.4} no_del={:.4} w_fb={:.4} z1={:.4} z1_4t={:.4} no_rec={:.4} fix_z2={:.4} no_td={:.4} j_sameR={:.3} j_diffR={:.3}",
            mean(t2f.iter().map(|x| x.acc_2048)), mean(t2f.iter().map(|x| x.acc_512)),
            mean(r.t2["no_dend"].iter().map(|x| x.acc_2048)), mean(r.t2["no_delay"].iter().map(|x| x.acc_2048)),
            mean(r.t2["with_z2_fb"].iter().map(|x| x.acc_2048)),
            mean(t2z1.iter().map(|x| x.acc_2048)), mean(r.t2["z1_4trace"].iter().map(|x| x.acc_2048)),
            mean(r.t2["no_rec"].iter().map(|x| x.acc_2048)), mean(r.t2["fixed_z2"].iter().map(|x| x.acc_2048)),
            mean(r.t2["no_td_ctx"].iter().map(|x| x.acc_2048)),
            mean(t2f.iter().map(|x| x.jac_same_rule_diff_pair)), mean(t2f.iter().map(|x| x.jac_diff_rule_half_overlap))),
    });
    let t2s_ok = t2f.iter().filter(|x| x.swap_flip >= 0.70 && x.mute_acc <= 0.60).count();
    g.push(GateRow {
        id: "S3_T2_swap".into(), pass: t2s_ok >= 9,
        detail: format!("{t2s_ok}/12 (need >=9); swap_flip={:.4} mute_acc={:.4}",
            mean(t2f.iter().map(|x| x.swap_flip)), mean(t2f.iter().map(|x| x.mute_acc))),
    });
    let (t3f, t3nr, t3ng, t3nd, t3wh) = (&r.t3["full"], &r.t3["no_rec"], &r.t3["no_dend"], &r.t3["no_delay"], &r.t3["with_hebb"]);
    let t3_ok = t3f.iter().filter(|x| x.partial_acc >= 0.85 && x.jac_gap >= 0.15).count();
    let (mpf, mpnr, mwg) = (mean(t3f.iter().map(|x| x.partial_acc)), mean(t3nr.iter().map(|x| x.partial_acc)), mean(t3f.iter().map(|x| x.washout_gap)));
    g.push(GateRow {
        id: "S3_T3_complete".into(), pass: t3_ok >= 10 && mpf > mpnr && mwg < 0.15,
        detail: format!("{t3_ok}/12 (need >=10); full_cue={:.4} partial={mpf:.4} no_rec={mpnr:.4} no_dend={:.4} no_del={:.4} with_hebb={:.4} jac_gap={:.3} (nr={:.3}) washout_gap={mwg:.3}",
            mean(t3f.iter().map(|x| x.full_acc)), mean(t3ng.iter().map(|x| x.partial_acc)), mean(t3nd.iter().map(|x| x.partial_acc)), mean(t3wh.iter().map(|x| x.partial_acc)),
            mean(t3f.iter().map(|x| x.jac_gap)), mean(t3nr.iter().map(|x| x.jac_gap))),
    });
    let a1_ok = t1f.iter().filter(|x| x.active_cov >= 0.50 && x.reuse_frac >= 0.25 && (x.jac_same - x.jac_diff) >= 0.12 && x.query_ro_ok && x.ckpt_ok).count();
    let a2_ok = t2f.iter().filter(|x| x.active_cov >= 0.50 && x.reuse_frac >= 0.25 && (x.jac_same - x.jac_diff) >= 0.12).count();
    let ro_ok = t1f.iter().filter(|x| x.query_ro_ok && x.ckpt_ok).count();
    g.push(GateRow {
        id: "S3_T4_assembly".into(), pass: a1_ok >= 10 && a2_ok >= 10 && ro_ok == 12,
        detail: format!("T1={a1_ok}/12 (cov={:.2} reuse={:.2} jgap={:.3}) T2={a2_ok}/12 (cov={:.2} reuse={:.2} jgap={:.3}) ro_ckpt={ro_ok}/12",
            mean(t1f.iter().map(|x| x.active_cov)), mean(t1f.iter().map(|x| x.reuse_frac)), mean(t1f.iter().map(|x| x.jac_same - x.jac_diff)),
            mean(t2f.iter().map(|x| x.active_cov)), mean(t2f.iter().map(|x| x.reuse_frac)), mean(t2f.iter().map(|x| x.jac_same - x.jac_diff))),
    });
    g
}

pub fn run_stage3(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let spiking_binary = run_mode(Mode::SpikingBinary, "SpikingBinary", threads);
    let sparse_scalar_ref = run_mode(Mode::SparseScalar, "SparseScalar", threads);
    let throughput = vec![
        bench_mode(Mode::SpikingBinary, "SpikingBinary"),
        bench_mode(Mode::SparseScalar, "SparseScalar"),
    ];
    let report = Stage3Report {
        prereg_version: "stage3-1-v4-frozen-1007b83",
        seeds: SEEDS.to_vec(),
        elapsed_sec: t0.elapsed().as_secs_f64(),
        gates_spiking_binary: eval_gates(&spiking_binary),
        gates_sparse_scalar_ref: eval_gates(&sparse_scalar_ref),
        spiking_binary,
        sparse_scalar_ref,
        throughput_single_core: throughput,
    };
    println!("=== Stage 3.1 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary:");
    for g in &report.gates_spiking_binary { println!("  {:<18} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("[REFERENCE ONLY] Mode::SparseScalar:");
    for g in &report.gates_sparse_scalar_ref { println!("  {:<18} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core {
        println!("  {:<14} {:<12} {:>9.0} ticks/s ({:.2} us/tick) edge_visits={:.1}",
            r.mode, r.task, r.ticks_per_sec, r.us_per_tick, r.mean_edge_visits);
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
