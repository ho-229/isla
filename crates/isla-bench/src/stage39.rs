//! Stage 3.9 frozen confirmatory benchmarks on fresh unseen seeds `5140..=5151` (prereg `2302bb4`):
//! Lightweight patch deletion — disjoint sparse `K=8` action assemblies + complete removal of
//! `let inertial = base_hold > 1` fork inside `agency.rs`, with same-seed `random_action_hash` ablation.

use crate::env::arcade::CourtKind;
use crate::stage36::{ArcadeSeed, CrossSeed, GateRow, OffscreenSeed, TpRow, bench_tp, pmap, run_arcade_rh, run_cross_rh, run_offscreen_rh};
use crate::stage37::{CalibSeed, NoiseShiftSeed, run_calib, run_noise_shift};
use crate::stage38::{ModeStage38, eval_s38_gates_prefixed, run_mode_s38_seeds};
use isla_core::agency::{AgencyConfig, ReafferenceField};
use isla_core::graph::Mode;
use isla_core::{Agent, CoreConfig, SensoryInput, StepInput};
use serde::Serialize;
use std::time::Instant;

const SEEDS: [u64; 12] = [5240, 5241, 5242, 5243, 5244, 5245, 5246, 5247, 5248, 5249, 5250, 5251];

#[derive(Clone, Serialize)]
pub struct CrosstalkSeed {
    pub seed: u64,
    pub max_leak_disjoint: f32,
    pub max_leak_rand_hash: f32,
    pub rh_leaked_frac: f64,
    pub na12_true_self: f64, pub na12_end_auth: f32, pub na12_null_max_p: f32, pub na12_null_stay_mean: f32,
    pub na12_rh_true_self: f64, pub na12_rh_end_auth: f32, pub na12_rh_null_max_p: f32,
}

#[derive(Serialize)]
pub struct ModeStage39 {
    pub mode: String,
    pub crosstalk: Vec<CrosstalkSeed>,
    pub ablation_cross_rh: Vec<CrossSeed>,
    pub ablation_offscreen_rh: Vec<OffscreenSeed>,
    pub ablation_wb_rh: Vec<ArcadeSeed>,
    pub s38: ModeStage38,
}

#[derive(Serialize)]
pub struct Stage39Report {
    pub prereg_version: &'static str, pub prereg_commit: &'static str, pub seeds: Vec<u64>, pub elapsed_sec: f64,
    pub noise_vs_shift: Vec<NoiseShiftSeed>, pub calibration: Vec<CalibSeed>,
    pub spiking_binary: ModeStage39, pub sparse_scalar_ref: ModeStage39,
    pub throughput_single_core: Vec<TpRow>,
    pub gates_spiking_binary: Vec<GateRow>, pub gates_sparse_scalar_ref: Vec<GateRow>,
}

fn next_u32(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }

fn measure_leak(seed: u64, na: u16, mode: Mode, random_hash: bool) -> (f32, u64, u64) {
    let mut acfg = AgencyConfig::new(12, 8, na, seed + u64::from(na) * 17, mode);
    acfg.random_action_hash = random_hash;
    let mut rf = ReafferenceField::new(acfg).unwrap();
    let (mut buf, mut x, mut pa) = (vec![0u8; 96], 5i32, None);
    for t in 0..200usize {
        buf.fill(0); buf[4 * 12 + x as usize] = 1;
        let fr = SensoryInput::new(12, 8, &buf);
        if t == 0 { rf.reconnect(fr).unwrap(); }
        let _ = rf.step(Some(fr), pa, true).unwrap();
        let a = if x <= 2 { 2 } else if x >= 9 { 0 } else if t % 2 == 0 { 2 } else { 0 };
        x += if a == 2 { 1 } else { -1 };
        pa = Some(a);
    }
    let (mut mx, mut leaked, mut tot) = (0.0f32, 0u64, 0u64);
    for b in 0..na {
        if b == 0 || b == 2 { continue; }
        tot += 1;
        let p = rf.query_local(b).unwrap().0;
        let pm = p.iter().copied().fold(0.0f32, f32::max);
        mx = mx.max(pm);
        if pm > 1e-6 { leaked += 1; }
    }
    (mx, leaked, tot)
}

fn run_na12(seed: u64, mode: Mode, random_hash: bool) -> (f64, f32, f32, f32) {
    const W: i32 = 16; const H: i32 = 10; const TICKS: usize = 2_048;
    let mut cfg = CoreConfig::new(W as u16, H as u16, 12, seed + 0x3912);
    cfg.base_hold = 1; cfg.graph_mode = mode; cfg.random_action_hash = random_hash;
    let mut ag = Agent::new(cfg).unwrap();
    let (mut rng, mut buf, mut bx, mut by, mut pa) = (seed.wrapping_add(0x3912).max(1), vec![0u8; (W * H) as usize], 8i32, 5i32, None);
    let rot = (seed % 4) as u16;
    let (mut ok, mut tot) = (0u64, 0u64);
    for t in 0..TICKS {
        buf.fill(0); buf[(by * W + bx) as usize] = 1;
        let fr = SensoryInput::new(W as u16, H as u16, &buf);
        if t == 0 { ag.reconnect(fr).unwrap(); }
        let _ = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        if t >= 512 { tot += 1; if ag.agency().belief_peak().map(|(x, y, _)| (x, y)) == Some((bx, by)) { ok += 1; } }
        let a = (next_u32(&mut rng) % 12) as u16;
        if a < 4 {
            let (dx, dy) = match (a + rot) % 4 { 0 => (0, -1), 1 => (1, 0), 2 => (0, 1), _ => (-1, 0) };
            bx = (bx + dx).clamp(0, W - 1); by = (by + dy).clamp(0, H - 1);
        }
        pa = Some(a);
    }
    // Check max spurious *directional* (k != STAY=4) leakage on executed neutral keys, plus learned p[STAY].
    let null_mx = (4..12u16).map(|b| ag.agency().query_local(b).unwrap().0.iter().enumerate().filter(|&(k, _)| k != 4).map(|(_, &v)| v).fold(0.0f32, f32::max)).fold(0.0f32, f32::max);
    let stay_m = (4..12u16).map(|b| ag.agency().query_local(b).unwrap().0[4]).sum::<f32>() / 8.0;
    (ok as f64 / tot.max(1) as f64, ag.agency().local_gate.authority(), null_mx, stay_m)
}

fn run_crosstalk(seed: u64, mode: Mode) -> CrosstalkSeed {
    let (mut md, mut mr, mut lk, mut tot) = (0.0f32, 0.0f32, 0u64, 0u64);
    for na in [3u16, 4, 8, 16] {
        md = md.max(measure_leak(seed, na, mode, false).0);
        let (rm, rl, rt) = measure_leak(seed, na, mode, true);
        mr = mr.max(rm); lk += rl; tot += rt;
    }
    let (dt, da, dn, ds) = run_na12(seed, mode, false);
    let (rt, ra, rn, _) = run_na12(seed, mode, true);
    CrosstalkSeed {
        seed, max_leak_disjoint: md, max_leak_rand_hash: mr, rh_leaked_frac: lk as f64 / tot.max(1) as f64,
        na12_true_self: dt, na12_end_auth: da, na12_null_max_p: dn, na12_null_stay_mean: ds,
        na12_rh_true_self: rt, na12_rh_end_auth: ra, na12_rh_null_max_p: rn,
    }
}

fn eval_s39_gates(ns: &[NoiseShiftSeed], cal: &[CalibSeed], m: &ModeStage39) -> Vec<GateRow> {
    let mut g = Vec::new();
    let ct_ok = m.crosstalk.iter().filter(|x| {
        x.max_leak_disjoint <= 1e-6 && x.na12_true_self >= 0.90 && x.na12_end_auth >= 0.70 && x.na12_null_max_p <= 0.05
    }).count();
    let (dn, rn) = (mean(m.crosstalk.iter().map(|x| f64::from(x.na12_null_max_p))), mean(m.crosstalk.iter().map(|x| f64::from(x.na12_rh_null_max_p))));
    let (dt, rt) = (mean(m.crosstalk.iter().map(|x| x.na12_true_self)), mean(m.crosstalk.iter().map(|x| x.na12_rh_true_self)));
    g.push(GateRow {
        id: "S39_zero_crosstalk".into(),
        pass: ct_ok == 12 && dn < rn && dt >= rt,
        detail: format!("{ct_ok}/12 (need 12/12); leak={:.6} vs rh={:.3}({:.1}% keys) | na12: true={dt:.4}(a={:.2},dir_null={dn:.4},stay={:.2}) vs rh={rt:.4}(a={:.2},dir_null={rn:.3})",
            m.crosstalk.iter().map(|x| x.max_leak_disjoint).fold(0.0f32, f32::max),
            mean(m.crosstalk.iter().map(|x| f64::from(x.max_leak_rand_hash))),
            100.0 * mean(m.crosstalk.iter().map(|x| x.rh_leaked_frac)),
            mean(m.crosstalk.iter().map(|x| f64::from(x.na12_end_auth))),
            mean(m.crosstalk.iter().map(|x| f64::from(x.na12_null_stay_mean))),
            mean(m.crosstalk.iter().map(|x| f64::from(x.na12_rh_end_auth)))),
    });
    let mut base = eval_s38_gates_prefixed(ns, cal, &m.s38, "S39");
    let cr_rh = m.ablation_cross_rh.iter().filter(|x| x.true_self_frac >= 0.90 && x.wrong_on_dist <= 0.05 && x.end_local_auth >= 0.70).count();
    let os_rh = m.ablation_offscreen_rh.iter().filter(|x| x.off_exact >= 0.85 && x.off_decoy_margin >= 0.30 && x.occ_exact >= 0.85 && x.blind_ret_agent >= 0.90 && x.blind_ret_agent > x.blind_ret_rand).count();
    let wb_rh = mean(m.ablation_wb_rh.iter().map(|x| x.rate_2h));
    let wb_rh_sf = mean(m.ablation_wb_rh.iter().map(|x| x.self_found_frac));
    for r in &mut base {
        if r.id == "S39_agent_cross" { r.detail.push_str(&format!(" [rh={cr_rh}/12]")); }
        if r.id == "S39_agent_offscreen" { r.detail.push_str(&format!(" [rh={os_rh}/12]")); }
        if r.id == "S39_agent_arcade" { r.detail.push_str(&format!(" [rh_wb={wb_rh:.4}(sf={wb_rh_sf:.3})]")); }
    }
    g.extend(base);
    g
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage39 {
    ModeStage39 {
        mode: label.into(),
        crosstalk: pmap(&SEEDS, th, |&s| run_crosstalk(s, mode)),
        ablation_cross_rh: pmap(&SEEDS, th, |&s| run_cross_rh(s, mode, false, true)),
        ablation_offscreen_rh: pmap(&SEEDS, th, |&s| run_offscreen_rh(s, mode, true)),
        ablation_wb_rh: pmap(&SEEDS, th, |&s| run_arcade_rh(CourtKind::WallBottom, s, mode, false, false, true)),
        s38: run_mode_s38_seeds(&SEEDS, mode, label, th),
    }
}

pub fn run_stage39(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let (ns, cal) = (pmap(&SEEDS, threads, |&s| run_noise_shift(s)), pmap(&SEEDS, threads, |&s| run_calib(s)));
    let (sb, ss) = (run_mode(Mode::SpikingBinary, "SpikingBinary", threads), run_mode(Mode::SparseScalar, "SparseScalar", threads));
    let tp = vec![
        bench_tp(Mode::SpikingBinary, "SpikingBinary", false), bench_tp(Mode::SpikingBinary, "SpikingBinary", true),
        bench_tp(Mode::SparseScalar, "SparseScalar", false), bench_tp(Mode::SparseScalar, "SparseScalar", true),
    ];
    let report = Stage39Report {
        prereg_version: "stage3-9-v2-frozen-30d05c6", prereg_commit: "30d05c6",
        seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(),
        gates_spiking_binary: eval_s39_gates(&ns, &cal, &sb),
        gates_sparse_scalar_ref: eval_s39_gates(&ns, &cal, &ss),
        noise_vs_shift: ns, calibration: cal, spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp,
    };
    let (psb, pss) = (report.gates_spiking_binary.iter().filter(|x| x.pass).count(), report.gates_sparse_scalar_ref.iter().filter(|x| x.pass).count());
    println!("=== Stage 3.9 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary ({psb}/{} PASS):", report.gates_spiking_binary.len());
    for g in &report.gates_spiking_binary { println!("  {:<25} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("[REFERENCE ONLY] Mode::SparseScalar ({pss}/{} PASS):", report.gates_sparse_scalar_ref.len());
    for g in &report.gates_sparse_scalar_ref { println!("  {:<25} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core { println!("  {:<14} {:<16} {:>9.0} ticks/s ({:.2} us/tick)", r.mode, r.task, r.ticks_per_sec, r.us_per_tick); }
    if let Some(path) = out_path {
        if let Some(p) = std::path::Path::new(path).parent() && !p.as_os_str().is_empty() { std::fs::create_dir_all(p).map_err(|e| e.to_string())?; }
        std::fs::write(path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        println!("WROTE {path}");
    }
    Ok(())
}
