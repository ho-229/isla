//! Stage 3.7 frozen confirmatory benchmarks on fresh unseen seeds `4740..=4751` (prereg `cd459c5`):
//! Second-order expected/unexpected uncertainty `AuthorityGate` + uniform `agency.rs` scaling,
//! with same-seed `first_order_gate` causal ablation on synthetic noise, `cross`, and `ArcadeWorld`.

use crate::env::arcade::CourtKind;
use crate::stage34::{RevokeSeed, run_l3_revoke};
use crate::stage36::{
    ArcadeSeed, CrossSeed, GateRow, ModeStage36, TpRow, bench_tp, eval_gates_prefixed, pmap,
    run_arcade_cfg, run_cross_cfg, run_mode_seeds,
};
use isla_core::graph::Mode;
use isla_core::percept::AuthorityGate;
use serde::Serialize;
use std::time::Instant;

const SEEDS: [u64; 12] = [4840, 4841, 4842, 4843, 4844, 4845, 4846, 4847, 4848, 4849, 4850, 4851];

#[derive(Clone, Serialize)]
pub struct NoiseShiftSeed {
    pub seed: u64,
    pub p0_mean: f64, pub p0_shift_k: u32,
    pub p10_mean: f64, pub p10_sf: f64, pub p10_ret: u64, pub p10_fo_mean: f64, pub p10_fo_sf: f64, pub p10_fo_ret: u64,
    pub p10_shift_k: u32, pub p10_noisy_shift_k: u32,
    pub p15_mean: f64, pub p15_sf: f64, pub p15_ret: u64, pub p15_fo_mean: f64, pub p15_fo_sf: f64, pub p15_fo_ret: u64,
    pub p45_mean: f64, pub p45_end: f32,
    pub drift_end: f32, pub eq_auth: f32, pub eq_dist: u64,
}

#[derive(Clone, Serialize)]
pub struct CalibSeed {
    pub seed: u64,
    pub err_mae: f64, pub var_mae: f64,
    pub est_err: [f64; 4], pub est_var: [f64; 4],
    pub end_err_mae: f64,
    pub conf_hi_auth: f32, pub conf_lo_auth: f32,
    pub base_vol_mean: f64, pub shift_vol_1: f32, pub shift_vol_mean: f64, pub shift_vol_peak: f32,
    pub brier_clean: f32, pub brier_wrong: f32,
}

#[derive(Serialize)]
pub struct ModeStage37 {
    pub mode: String,
    pub l3_revoke: Vec<RevokeSeed>,
    pub unified: ModeStage36,
    pub ablation_wb_first_order: Vec<ArcadeSeed>,
    pub ablation_cross_first_order: Vec<CrossSeed>,
}

#[derive(Serialize)]
pub struct Stage37Report {
    pub prereg_version: &'static str,
    pub prereg_commit: &'static str,
    pub seeds: Vec<u64>,
    pub elapsed_sec: f64,
    pub noise_vs_shift: Vec<NoiseShiftSeed>,
    pub calibration: Vec<CalibSeed>,
    pub spiking_binary: ModeStage37,
    pub sparse_scalar_ref: ModeStage37,
    pub throughput_single_core: Vec<TpRow>,
    pub gates_spiking_binary: Vec<GateRow>,
    pub gates_sparse_scalar_ref: Vec<GateRow>,
}

fn next_unit(s: &mut u64) -> f64 {
    *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}
fn mean(it: impl Iterator<Item = f64>) -> f64 {
    let v: Vec<f64> = it.collect();
    if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 }
}

fn step_stream(g: &mut AuthorityGate, tick: u64, is_loss: bool, conf: f32) {
    let (me, ae) = if is_loss { (1.0, 0.0) } else { (0.0, 1.0) };
    let p_ok = 0.5 + 0.5 * conf;
    let y_ok = if is_loss { 0.0 } else { 1.0 };
    g.observe(tick, me, ae, conf, is_loss, Some(f64::from((p_ok - y_ok).powi(2))));
}

fn run_stat_pair(seed: u64, tag: u64, p_loss: f64, n: usize, warm: usize) -> (AuthorityGate, f64, f64, AuthorityGate, f64, f64, u64) {
    let mut rng = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(tag).max(1);
    let (mut g2, mut g1) = (AuthorityGate::new(4), AuthorityGate::new_first_order(4));
    let (mut s2, mut sf2, mut s1, mut sf1, mut cnt) = (0.0, 0u64, 0.0, 0u64, 0u64);
    let mut tick = 1u64;
    for t in 0..n {
        let loss = next_unit(&mut rng) < p_loss;
        step_stream(&mut g2, tick, loss, 0.85);
        step_stream(&mut g1, tick, loss, 0.85);
        if t >= warm {
            cnt += 1;
            s2 += f64::from(g2.authority()); if g2.authority() >= 0.30 { sf2 += 1; }
            s1 += f64::from(g1.authority()); if g1.authority() >= 0.30 { sf1 += 1; }
        }
        tick += 5;
    }
    let d = cnt.max(1) as f64;
    (g2, s2 / d, sf2 as f64 / d, g1, s1 / d, sf1 as f64 / d, tick)
}

pub(crate) fn run_noise_shift(seed: u64) -> NoiseShiftSeed {
    const N: usize = 1_000; const WARM: usize = 40;
    // 0% clean
    let (mut g0, p0_mean, _, _, _, _, mut t0) = run_stat_pair(seed, 0x3700, 0.0, 400, WARM);
    let mut p0_shift_k = 0u32;
    while g0.authority() >= 0.30 && p0_shift_k < 20 { step_stream(&mut g0, t0, true, 0.85); t0 += 5; p0_shift_k += 1; }
    // 10% stationary vs 1st-order + abrupt 100% shift from mature state
    let (mut g10, p10_mean, p10_sf, f10, p10_fo_mean, p10_fo_sf, mut t10) = run_stat_pair(seed, 0x3710, 0.10, N, WARM);
    let p10_ret = g10.retractions;
    let mut rng_s = seed.wrapping_add(0x3711).max(1);
    for _ in 0..200 { if g10.authority() >= 0.65 { break; } step_stream(&mut g10, t10, next_unit(&mut rng_s) < 0.10, 0.85); t10 += 5; }
    let mut g10n = g10.clone(); let mut t10n = t10;
    let mut p10_shift_k = 0u32;
    while g10.authority() >= 0.30 && p10_shift_k < 20 { step_stream(&mut g10, t10, true, 0.85); t10 += 5; p10_shift_k += 1; }
    let mut p10_noisy_shift_k = 0u32;
    while g10n.authority() >= 0.30 && p10_noisy_shift_k < 25 { step_stream(&mut g10n, t10n, next_unit(&mut rng_s) < 0.85, 0.85); t10n += 5; p10_noisy_shift_k += 1; }
    // 15% stationary vs 1st-order
    let (g15, p15_mean, p15_sf, f15, p15_fo_mean, p15_fo_sf, _) = run_stat_pair(seed, 0x3715, 0.15, N, WARM);
    // 45% unreliable coin-flip
    let (g45, p45_mean, _, _, _, _, _) = run_stat_pair(seed, 0x3745, 0.45, N, WARM);
    // Gradual drift 5% -> 48%
    let mut rng_d = seed.wrapping_add(0x37d0).max(1);
    let (mut gd, mut td) = (AuthorityGate::new(4), 1u64);
    for _ in 0..120 { step_stream(&mut gd, td, next_unit(&mut rng_d) < 0.05, 0.85); td += 5; }
    for t in 0..240 { let pt = 0.05 + 0.43 * (t as f64 / 239.0); step_stream(&mut gd, td, next_unit(&mut rng_d) < pt, 0.85); td += 5; }
    for _ in 0..80 { step_stream(&mut gd, td, next_unit(&mut rng_d) < 0.48, 0.85); td += 5; }
    // Equal predictions: strictly zero gain
    let mut geq = AuthorityGate::new(4);
    for t in 1..=500u64 { geq.observe(t, 0.25, 0.25, 0.90, false, Some(0.0)); }
    NoiseShiftSeed {
        seed, p0_mean, p0_shift_k,
        p10_mean, p10_sf, p10_ret, p10_fo_mean, p10_fo_sf, p10_fo_ret: f10.retractions,
        p10_shift_k, p10_noisy_shift_k,
        p15_mean, p15_sf, p15_ret: g15.retractions, p15_fo_mean, p15_fo_sf, p15_fo_ret: f15.retractions,
        p45_mean, p45_end: g45.authority(),
        drift_end: gd.authority(), eq_auth: geq.authority(), eq_dist: geq.distinguishable,
    }
}

pub(crate) fn run_calib(seed: u64) -> CalibSeed {
    let rates = [0.0f64, 0.10, 0.15, 0.45];
    let (mut est_err, mut est_var, mut end_mae) = ([0.0; 4], [0.0; 4], 0.0);
    let (mut base_vol_mean, mut shift_vol_1, mut shift_vol_mean, mut shift_vol_peak) = (0.0, 0.0f32, 0.0, 0.0f32);
    for (idx, &p) in rates.iter().enumerate() {
        let mut rng = seed.wrapping_mul(0x517c_c1b7_2722_0a95).wrapping_add(idx as u64 * 131 + 7).max(1);
        let (mut g, mut es, mut vs, mut vols, mut cnt, mut tick) = (AuthorityGate::new(4), 0.0, 0.0, 0.0, 0u64, 1u64);
        for t in 0..1_000usize {
            step_stream(&mut g, tick, next_unit(&mut rng) < p, 0.85);
            if t >= 100 { cnt += 1; es += f64::from(g.expected_err()); vs += f64::from(g.err_var()); vols += f64::from(g.volatility()); }
            tick += 5;
        }
        est_err[idx] = es / cnt as f64; est_var[idx] = vs / cnt as f64;
        end_mae += (f64::from(g.expected_err()) - p).abs();
        if idx == 1 {
            base_vol_mean = vols / cnt as f64;
            for _ in 0..200 { if g.authority() >= 0.65 && g.volatility() < 0.05 { break; } step_stream(&mut g, tick, next_unit(&mut rng) < 0.10, 0.85); tick += 5; }
            let (mut sv_sum, mut sv_n) = (0.0f64, 0u32);
            for k in 0..4 {
                let r0 = g.retractions;
                step_stream(&mut g, tick, true, 0.85); tick += 5;
                let triggered = g.retractions > r0;
                let v = if triggered { 1.0 } else { g.volatility() };
                if k == 0 { shift_vol_1 = v; }
                shift_vol_peak = shift_vol_peak.max(v);
                sv_sum += f64::from(v); sv_n += 1;
                if triggered { break; }
            }
            shift_vol_mean = sv_sum / f64::from(sv_n.max(1));
        }
    }
    let err_mae = (0..4).map(|i| (est_err[i] - rates[i]).abs()).sum::<f64>() / 4.0;
    let var_mae = (0..4).map(|i| (est_var[i] - rates[i] * (1.0 - rates[i])).abs()).sum::<f64>() / 4.0;
    let (mut ghi, mut glo) = (AuthorityGate::new(4), AuthorityGate::new(4));
    for i in 0..8u64 { step_stream(&mut ghi, 1 + i * 5, false, 0.95); step_stream(&mut glo, 1 + i * 5, false, 0.10); }
    let mut gb = AuthorityGate::new(4);
    for i in 0..100u64 { step_stream(&mut gb, 1 + i * 5, false, 0.90); }
    let brier_clean = gb.brier_ema();
    for i in 100..120u64 { step_stream(&mut gb, 1 + i * 5, true, 0.90); }
    let brier_wrong = gb.brier_ema();
    CalibSeed {
        seed, err_mae, var_mae, est_err, est_var, end_err_mae: end_mae / 4.0,
        conf_hi_auth: ghi.authority(), conf_lo_auth: glo.authority(),
        base_vol_mean, shift_vol_1, shift_vol_mean, shift_vol_peak, brier_clean, brier_wrong,
    }
}

fn eval_s37_gates(ns: &[NoiseShiftSeed], cal: &[CalibSeed], m: &ModeStage37) -> Vec<GateRow> {
    let mut g = Vec::new();
    let ns_noisy_k = mean(ns.iter().map(|x| f64::from(x.p10_noisy_shift_k)));
    let ns_ok = ns.iter().filter(|x| {
        x.p0_mean >= 0.95 && x.p0_shift_k <= 3
            && x.p10_mean >= 0.78 && x.p10_sf >= 0.88
            && (x.p10_ret as f64) < 0.35 * (x.p10_fo_ret.max(1) as f64)
            && x.p10_shift_k <= 4
            && x.p15_mean >= 0.60 && x.p15_sf >= 0.78 && x.p15_mean > x.p15_fo_mean && x.p15_sf > x.p15_fo_sf
            && x.p45_mean <= 0.15 && x.p45_end <= 0.15
            && x.drift_end < 0.30 && x.eq_auth == 0.0 && x.eq_dist == 0
    }).count();
    g.push(GateRow {
        id: "S37_noise_vs_shift".into(),
        pass: ns_ok == 12 && ns_noisy_k <= 5.0,
        detail: format!("{ns_ok}/12 (need 12/12); p0={:.3}(k={:.1}) p10={:.3}/sf={:.3}/ret={:.1} vs fo={:.3}/{:.3}/{:.1} k={:.1}/n85={ns_noisy_k:.2} | p15={:.3}/sf={:.3} vs fo={:.3}/{:.3} | p45={:.4} drift={:.3}",
            mean(ns.iter().map(|x| x.p0_mean)), mean(ns.iter().map(|x| f64::from(x.p0_shift_k))),
            mean(ns.iter().map(|x| x.p10_mean)), mean(ns.iter().map(|x| x.p10_sf)), mean(ns.iter().map(|x| x.p10_ret as f64)),
            mean(ns.iter().map(|x| x.p10_fo_mean)), mean(ns.iter().map(|x| x.p10_fo_sf)), mean(ns.iter().map(|x| x.p10_fo_ret as f64)),
            mean(ns.iter().map(|x| f64::from(x.p10_shift_k))),
            mean(ns.iter().map(|x| x.p15_mean)), mean(ns.iter().map(|x| x.p15_sf)),
            mean(ns.iter().map(|x| x.p15_fo_mean)), mean(ns.iter().map(|x| x.p15_fo_sf)),
            mean(ns.iter().map(|x| x.p45_mean)), mean(ns.iter().map(|x| f64::from(x.drift_end)))),
    });
    let cal_ok = cal.iter().filter(|x| {
        x.err_mae <= 0.06 && x.var_mae <= 0.05 && x.conf_hi_auth > x.conf_lo_auth
            && (x.shift_vol_mean - x.base_vol_mean) >= 0.30
            && x.brier_clean < 0.10 && x.brier_wrong > 0.30
    }).count();
    g.push(GateRow {
        id: "S37_calibration".into(),
        pass: cal_ok == 12,
        detail: format!("{cal_ok}/12 (need 12/12); err_mae={:.4} var_mae={:.4} conf=({:.3}>{:.3}) vol=({:.3}->1L:{:.3}/mean:{:.3}/pk:{:.2}) brier=({:.4}->{:.3})",
            mean(cal.iter().map(|x| x.err_mae)), mean(cal.iter().map(|x| x.var_mae)),
            mean(cal.iter().map(|x| f64::from(x.conf_hi_auth))), mean(cal.iter().map(|x| f64::from(x.conf_lo_auth))),
            mean(cal.iter().map(|x| x.base_vol_mean)), mean(cal.iter().map(|x| f64::from(x.shift_vol_1))),
            mean(cal.iter().map(|x| x.shift_vol_mean)), mean(cal.iter().map(|x| f64::from(x.shift_vol_peak))),
            mean(cal.iter().map(|x| f64::from(x.brier_clean))), mean(cal.iter().map(|x| f64::from(x.brier_wrong)))),
    });
    let rv_ok = m.l3_revoke.iter().filter(|x| x.pre_s2_auth >= 0.70 && x.min_auth_s2 < 0.30 && x.retractions >= 1 && x.handbacks >= 1 && x.end_auth_s3 >= 0.70).count();
    let (s2f, s2a) = (mean(m.l3_revoke.iter().map(|x| x.s2_catch_full)), mean(m.l3_revoke.iter().map(|x| x.s2_catch_always_on)));
    g.push(GateRow {
        id: "S37_l3_revoke".into(),
        pass: rv_ok >= 11 && s2f > s2a,
        detail: format!("{rv_ok}/12 (need >=11); s2={s2f:.4} vs always_on={s2a:.4} | pre={:.2} min={:.2} s3={:.2} ret={:.1} hb={:.1}",
            mean(m.l3_revoke.iter().map(|x| f64::from(x.pre_s2_auth))), mean(m.l3_revoke.iter().map(|x| f64::from(x.min_auth_s2))),
            mean(m.l3_revoke.iter().map(|x| f64::from(x.end_auth_s3))), mean(m.l3_revoke.iter().map(|x| x.retractions as f64)), mean(m.l3_revoke.iter().map(|x| x.handbacks as f64))),
    });
    let mut ug = eval_gates_prefixed(&m.unified, "S37");
    let fo_cr = m.ablation_cross_first_order.iter().filter(|x| x.true_self_frac >= 0.90 && x.wrong_on_dist <= 0.05 && x.end_local_auth >= 0.70).count();
    let fo_wb_r = mean(m.ablation_wb_first_order.iter().map(|x| x.rate_2h));
    let fo_wb_sf = mean(m.ablation_wb_first_order.iter().map(|x| x.self_found_frac));
    let fo_wb_p = mean(m.ablation_wb_first_order.iter().map(|x| x.paddle_hit_rate));
    for row in &mut ug {
        if row.id == "S37_agent_cross" { row.detail.push_str(&format!(" [fo={fo_cr}/12 la={:.3}]", mean(m.ablation_cross_first_order.iter().map(|x| f64::from(x.end_local_auth))))); }
        if row.id == "S37_agent_arcade" { row.detail.push_str(&format!(" [fo_wb={fo_wb_r:.4}(pad={fo_wb_p:.3},sf={fo_wb_sf:.3})]")); }
    }
    g.extend(ug);
    g
}

pub(crate) fn eval_s37_gates_prefixed(ns: &[NoiseShiftSeed], cal: &[CalibSeed], m: &ModeStage37, pfx: &str) -> Vec<GateRow> {
    eval_s37_gates(ns, cal, m).into_iter().map(|mut r| { r.id = r.id.replacen("S37", pfx, 1); r }).collect()
}

pub(crate) fn run_mode_s37_seeds(seeds: &[u64; 12], mode: Mode, label: &str, th: usize) -> ModeStage37 {
    ModeStage37 {
        mode: label.into(),
        l3_revoke: pmap(seeds, th, |&s| run_l3_revoke(s, mode)),
        unified: run_mode_seeds(seeds, mode, label, th),
        ablation_wb_first_order: pmap(seeds, th, |&s| run_arcade_cfg(CourtKind::WallBottom, s, mode, false, true)),
        ablation_cross_first_order: pmap(seeds, th, |&s| run_cross_cfg(s, mode, true)),
    }
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage37 { run_mode_s37_seeds(&SEEDS, mode, label, th) }

pub fn run_stage37(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let ns = pmap(&SEEDS, threads, |&s| run_noise_shift(s));
    let cal = pmap(&SEEDS, threads, |&s| run_calib(s));
    let (sb, ss) = (run_mode(Mode::SpikingBinary, "SpikingBinary", threads), run_mode(Mode::SparseScalar, "SparseScalar", threads));
    let tp = vec![
        bench_tp(Mode::SpikingBinary, "SpikingBinary", false), bench_tp(Mode::SpikingBinary, "SpikingBinary", true),
        bench_tp(Mode::SparseScalar, "SparseScalar", false), bench_tp(Mode::SparseScalar, "SparseScalar", true),
    ];
    let report = Stage37Report {
        prereg_version: "stage3-7-v2-frozen-5755b20", prereg_commit: "5755b20",
        seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(),
        gates_spiking_binary: eval_s37_gates(&ns, &cal, &sb),
        gates_sparse_scalar_ref: eval_s37_gates(&ns, &cal, &ss),
        noise_vs_shift: ns, calibration: cal, spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp,
    };
    let p_sb = report.gates_spiking_binary.iter().filter(|x| x.pass).count();
    let p_ss = report.gates_sparse_scalar_ref.iter().filter(|x| x.pass).count();
    println!("=== Stage 3.7 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary ({p_sb}/{} PASS):", report.gates_spiking_binary.len());
    for g in &report.gates_spiking_binary { println!("  {:<24} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("[REFERENCE ONLY] Mode::SparseScalar ({p_ss}/{} PASS):", report.gates_sparse_scalar_ref.len());
    for g in &report.gates_sparse_scalar_ref { println!("  {:<24} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core { println!("  {:<14} {:<16} {:>9.0} ticks/s ({:.2} us/tick)", r.mode, r.task, r.ticks_per_sec, r.us_per_tick); }
    if let Some(path) = out_path {
        if let Some(p) = std::path::Path::new(path).parent() && !p.as_os_str().is_empty() { std::fs::create_dir_all(p).map_err(|e| e.to_string())?; }
        std::fs::write(path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        println!("WROTE {path}");
    }
    Ok(())
}
