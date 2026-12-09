//! Confirmatory Continuous-Life Multi-Object Interactive Sandbox (`isla-bench sandbox`).
//!
//! Frozen unseen seeds: `9040..=9051` (`docs/unification-v1-prereg-zh.md`).
//! Runs ONE unified default [`EmbodiedAgent`] (`PlayerConfig::new`, ZERO per-phase switches,
//! ZERO resets, ZERO `terminal` flags) across 4,800 continuous ticks (4 unbroken phases of
//! 1,200 ticks), compared against matched `no_memory` and `random` controls.

use crate::env::Environment;
use crate::env::sandbox::{PHASE_TICKS, SANDBOX_H, SANDBOX_LEN, SANDBOX_W, SandboxWorld, TOTAL_LIFE_TICKS};
use crate::regress::{GateRow, TpRow, nu, pmap};
use isla_core::graph::Mode;
use isla_embodied::{EmbodiedAgent, PlayerConfig, StepInput};
use serde::Serialize;
use std::time::Instant;

const SEEDS: [u64; 12] = [9040, 9041, 9042, 9043, 9044, 9045, 9046, 9047, 9048, 9049, 9050, 9051];

#[derive(Clone, Serialize)]
pub struct PhaseMetrics {
    pub u_total: f64,
    pub u_first_half: f64,
    pub u_second_half: f64,
    pub pos_hits: u32,
    pub neg_hits: u32,
    pub hce_count: u32,
    pub verify_episodes_delta: u64,
}

#[derive(Clone, Serialize)]
pub struct ArmLife {
    pub phases: [PhaseMetrics; 4],
    pub lifetime_net: f64,
    pub end_body_auth: f32,
    pub end_valence_auth: f32,
}

#[derive(Clone, Serialize)]
pub struct SandboxSeed {
    pub seed: u64,
    pub full: ArmLife,
    pub no_memory: ArmLife,
    pub random: ArmLife,
    pub ed_parity_ok: bool,
    pub ro_ckpt_ok: bool,
}

fn run_life(seed: u64, mode: Mode, arm: u8, check_invariants: bool) -> (ArmLife, bool, bool) {
    let mut world = SandboxWorld::new(seed);
    let mut buf = vec![0u8; SANDBOX_LEN];
    let mut rng_rand = seed ^ 0x5a0d_b001;

    let mk_agent = |ed: bool| -> Option<EmbodiedAgent> {
        if arm == 2 { return None; }
        let mut cfg = PlayerConfig::new(SANDBOX_W, SANDBOX_H, 4, seed).with_mode(mode);
        cfg.use_event_driven = ed;
        if arm == 1 {
            // `no_memory`: disable episodic memory and cortical valence memory cleanly.
            cfg.use_episodic = false;
            cfg.use_cortical_memory = false;
            cfg.use_plastic_cortex = false;
            cfg.use_neural_replay = false;
        }
        Some(EmbodiedAgent::new(cfg).unwrap())
    };

    let mut ag = mk_agent(true);
    let mut ag_dense = if check_invariants && arm == 0 { mk_agent(false) } else { None };
    let mut ckpt_shadow: Option<(EmbodiedAgent, SandboxWorld, Option<u16>, f32)> = None;
    if let Some(a) = ag.as_mut() { a.reconnect(world.sensory_view(&mut buf)).unwrap(); }
    if let Some(d) = ag_dense.as_mut() { d.reconnect(world.sensory_view(&mut buf)).unwrap(); }

    let mut phases: [PhaseMetrics; 4] = std::array::from_fn(|_| PhaseMetrics {
        u_total: 0.0, u_first_half: 0.0, u_second_half: 0.0,
        pos_hits: 0, neg_hits: 0, hce_count: 0, verify_episodes_delta: 0,
    });
    let (mut pa, mut u, mut lifetime_net) = (None::<u16>, 0.0f32, 0.0f64);
    let (mut ed_ok, mut ro_ok) = (true, true);
    let mut phase_ve_start = 0u64;

    for t in 0..TOTAL_LIFE_TICKS {
        let ph = t / PHASE_TICKS;
        let pt = t % PHASE_TICKS;
        if pt == 0 {
            phase_ve_start = ag.as_ref().map_or(0, |a| a.monitor().verify_episodes);
        }
        // Mid-life checkpoint & read-only query invariance check inside Phase 3 (t == 2700).
        if check_invariants && arm == 0 && t == 2_700 && let Some(a) = ag.as_ref() {
            let snap = a.save_bytes().unwrap();
            for c in 0..4 {
                ro_ok &= a.query(c).is_ok() && a.query_disagreement(c).is_ok();
            }
            ro_ok &= a.query_plan_2d(world.sensory_view(&mut buf)).is_ok();
            ro_ok &= a.save_bytes().unwrap() == snap;
            let restored = EmbodiedAgent::load_bytes(&snap).unwrap();
            ckpt_shadow = Some((restored, world.clone(), pa, u));
        }

        let fr = world.sensory_view(&mut buf);
        let inp = StepInput { frame: Some(fr), prev_action: pa, utility: u, effort: 0.0 };
        let (act, hce) = if let Some(a) = ag.as_mut() {
            let (chosen, st) = a.step(inp, true).unwrap();
            if let Some(d) = ag_dense.as_mut() && t < 320 {
                let r_d = d.step(inp, true).unwrap();
                if r_d != (chosen, st) { ed_ok = false; }
            }
            if let Some((ref mut sa, ref mut sw, ref mut spa, ref mut su)) = ckpt_shadow {
                let mut sb = vec![0u8; SANDBOX_LEN];
                let sfr = sw.sensory_view(&mut sb);
                let sr = sa.step(StepInput { frame: Some(sfr), prev_action: *spa, utility: *su, effort: 0.0 }, true).unwrap();
                if sr != (chosen, st) { ro_ok = false; }
                let srec = sw.step(sr.0).unwrap();
                *spa = Some(srec.accepted_key);
                *su = srec.utility;
            }
            (chosen, st.high_conf_error)
        } else {
            ((nu(&mut rng_rand) % 4) as u16, false)
        };
        if hce { phases[ph].hce_count += 1; }

        let rec = world.step(act).unwrap();
        let du = f64::from(rec.utility);
        lifetime_net += du;
        phases[ph].u_total += du;
        if pt < PHASE_TICKS / 2 { phases[ph].u_first_half += du; } else { phases[ph].u_second_half += du; }
        if rec.meta.positive_event { phases[ph].pos_hits += 1; }
        if rec.meta.negative_event { phases[ph].neg_hits += 1; }
        if pt + 1 == PHASE_TICKS {
            let ve_end = ag.as_ref().map_or(0, |a| a.monitor().verify_episodes);
            phases[ph].verify_episodes_delta = ve_end.saturating_sub(phase_ve_start);
        }
        pa = Some(rec.accepted_key);
        u = rec.utility;
    }
    if let (Some(a), Some((sa, _, _, _))) = (ag.as_ref(), ckpt_shadow.as_ref()) {
        ro_ok &= a.save_bytes().unwrap() == sa.save_bytes().unwrap();
    }
    let end_body_auth = ag.as_ref().map_or(0.0, |a| a.agency().local_gate.authority());
    let end_valence_auth = ag.as_ref().map_or(0.0, |a| a.monitor().valence.authority());
    (ArmLife { phases, lifetime_net, end_body_auth, end_valence_auth }, ed_ok, ro_ok)
}

fn run_seed(seed: u64, mode: Mode) -> SandboxSeed {
    let (full, ed_parity_ok, ro_ckpt_ok) = run_life(seed, mode, 0, true);
    let (no_memory, _, _) = run_life(seed, mode, 1, false);
    let (random, _, _) = run_life(seed, mode, 2, false);
    SandboxSeed { seed, full, no_memory, random, ed_parity_ok, ro_ckpt_ok }
}

fn mean(xs: &[f64]) -> f64 { if xs.is_empty() { 0.0 } else { xs.iter().sum::<f64>() / xs.len() as f64 } }

#[derive(Serialize)]
struct ModeSandbox {
    mode: String,
    seeds: Vec<SandboxSeed>,
}

fn eval_gates(m: &ModeSandbox) -> Vec<GateRow> {
    let p1_u2 = mean(&m.seeds.iter().map(|s| s.full.phases[0].u_second_half).collect::<Vec<_>>());
    let p1_rand = mean(&m.seeds.iter().map(|s| s.random.phases[0].u_second_half).collect::<Vec<_>>());
    let p1_ok = m.seeds.iter().filter(|s| s.full.phases[0].u_second_half >= 6.0 && s.full.phases[0].u_second_half >= s.random.phases[0].u_second_half + 5.0).count();
    let g1 = p1_u2 >= 6.0 && p1_u2 >= p1_rand + 5.0 && p1_ok >= 9;

    let p2_u2 = mean(&m.seeds.iter().map(|s| s.full.phases[1].u_second_half).collect::<Vec<_>>());
    let p2_nm = mean(&m.seeds.iter().map(|s| s.no_memory.phases[1].u_second_half).collect::<Vec<_>>());
    let p2_hce = mean(&m.seeds.iter().map(|s| f64::from(s.full.phases[1].hce_count)).collect::<Vec<_>>());
    let p2_ok = m.seeds.iter().filter(|s| s.full.phases[1].u_second_half >= 4.0 && s.full.phases[1].u_second_half >= s.no_memory.phases[1].u_second_half + 3.0).count();
    let g2 = p2_u2 >= 4.0 && p2_u2 >= p2_nm + 3.0 && p2_hce >= 1.0 && p2_ok >= 9;

    let p3_u2 = mean(&m.seeds.iter().map(|s| s.full.phases[2].u_second_half).collect::<Vec<_>>());
    let p3_rand = mean(&m.seeds.iter().map(|s| s.random.phases[2].u_second_half).collect::<Vec<_>>());
    let p3_ve = m.seeds.iter().filter(|s| s.full.phases[2].verify_episodes_delta >= 1).count();
    let p3_ok = m.seeds.iter().filter(|s| s.full.phases[2].u_second_half >= 4.0 && s.full.phases[2].u_second_half >= s.random.phases[2].u_second_half + 3.0).count();
    let g3 = p3_u2 >= 4.0 && p3_u2 >= p3_rand + 3.0 && p3_ve >= 9 && p3_ok >= 9;

    let p4_u2 = mean(&m.seeds.iter().map(|s| s.full.phases[3].u_second_half).collect::<Vec<_>>());
    let lt_full = mean(&m.seeds.iter().map(|s| s.full.lifetime_net).collect::<Vec<_>>());
    let lt_nm = mean(&m.seeds.iter().map(|s| s.no_memory.lifetime_net).collect::<Vec<_>>());
    let lt_rand = mean(&m.seeds.iter().map(|s| s.random.lifetime_net).collect::<Vec<_>>());
    let ed_n = m.seeds.iter().filter(|s| s.ed_parity_ok).count();
    let ro_n = m.seeds.iter().filter(|s| s.ro_ckpt_ok).count();
    let p4_ok = m.seeds.iter().filter(|s| s.full.phases[3].u_second_half >= 5.0 && s.full.lifetime_net >= s.no_memory.lifetime_net + 15.0 && s.full.lifetime_net >= s.random.lifetime_net + 20.0).count();
    let g4 = p4_u2 >= 5.0 && lt_full >= lt_nm + 15.0 && lt_full >= lt_rand + 20.0 && ed_n == 12 && ro_n == 12 && p4_ok >= 9;

    vec![
        GateRow { id: "S_P1_bootstrap_foraging".into(), pass: g1, detail: format!("p1_u2={p1_u2:.2} rand={p1_rand:.2} per_seed={p1_ok}/12") },
        GateRow { id: "S_P2_valence_reversal_readapt".into(), pass: g2, detail: format!("p2_u2={p2_u2:.2} nomem={p2_nm:.2} hce={p2_hce:.2} per_seed={p2_ok}/12") },
        GateRow { id: "S_P3_remap_shift_recovery".into(), pass: g3, detail: format!("p3_u2={p3_u2:.2} rand={p3_rand:.2} verify_ep={p3_ve}/12 per_seed={p3_ok}/12") },
        GateRow { id: "S_P4_distractor_storm_and_lifetime".into(), pass: g4, detail: format!("p4_u2={p4_u2:.2} life={lt_full:.1}(nomem={lt_nm:.1},rand={lt_rand:.1}) ed={ed_n}/12 ro={ro_n}/12 per_seed={p4_ok}/12") },
    ]
}

fn bench_sandbox_tp(mode: Mode, label: &str) -> TpRow {
    let mut world = SandboxWorld::new(9900);
    let mut ag = EmbodiedAgent::new(PlayerConfig::new(SANDBOX_W, SANDBOX_H, 4, 9900).with_mode(mode)).unwrap();
    let (mut buf, mut pa, mut u) = (vec![0u8; SANDBOX_LEN], None, 0.0f32);
    ag.reconnect(world.sensory_view(&mut buf)).unwrap();
    let t0 = Instant::now();
    for _ in 0..TOTAL_LIFE_TICKS {
        let (a, _) = ag.step(StepInput { frame: Some(world.sensory_view(&mut buf)), prev_action: pa, utility: u, effort: 0.0 }, true).unwrap();
        let rec = world.step(a).unwrap();
        pa = Some(rec.accepted_key); u = rec.utility;
    }
    let tps = TOTAL_LIFE_TICKS as f64 / t0.elapsed().as_secs_f64().max(1e-9);
    TpRow { mode: label.into(), task: "continuous_sandbox_4800".into(), ticks: TOTAL_LIFE_TICKS, ticks_per_sec: tps, us_per_tick: 1e6 / tps.max(1e-9) }
}

#[derive(Serialize)]
struct SandboxReport {
    prereg_version: &'static str,
    seeds: Vec<u64>,
    elapsed_sec: f64,
    gates_spiking_binary: Vec<GateRow>,
    gates_sparse_scalar_ref: Vec<GateRow>,
    spiking_binary: ModeSandbox,
    sparse_scalar_ref: ModeSandbox,
    throughput_single_core: Vec<TpRow>,
}

pub fn run_sandbox(out: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let sb = ModeSandbox { mode: "SpikingBinary".into(), seeds: pmap(&SEEDS, threads, |&s| run_seed(s, Mode::SpikingBinary)) };
    let ss = ModeSandbox { mode: "SparseScalar".into(), seeds: pmap(&SEEDS, threads, |&s| run_seed(s, Mode::SparseScalar)) };
    let tp = vec![
        bench_sandbox_tp(Mode::SpikingBinary, "SpikingBinary"),
        bench_sandbox_tp(Mode::SparseScalar, "SparseScalar"),
    ];
    let g_sb = eval_gates(&sb);
    let g_ss = eval_gates(&ss);
    let rep = SandboxReport {
        prereg_version: "unification-v1-sandbox",
        seeds: SEEDS.to_vec(),
        elapsed_sec: t0.elapsed().as_secs_f64(),
        gates_spiking_binary: g_sb.clone(),
        gates_sparse_scalar_ref: g_ss.clone(),
        spiking_binary: sb,
        sparse_scalar_ref: ss,
        throughput_single_core: tp,
    };
    if let Some(p) = out {
        let json = serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?;
        std::fs::write(p, json).map_err(|e| format!("write {p}: {e}"))?;
    }
    println!("=== SANDBOX (unification-v1, unseen 9040..=9051) elapsed={:.2}s ===", rep.elapsed_sec);
    for (tag, gs) in [("PRIMARY SpikingBinary", &g_sb), ("REF SparseScalar", &g_ss)] {
        let np = gs.iter().filter(|g| g.pass).count();
        println!("-- {tag}: {np}/{} PASS --", gs.len());
        for g in gs { println!("  [{}] {} :: {}", if g.pass { "PASS" } else { "FAIL" }, g.id, g.detail); }
    }
    for row in &rep.throughput_single_core {
        println!("  TP {} {:<24} {:>8.0} ticks/s ({:.1} us/tick)", row.mode, row.task, row.ticks_per_sec, row.us_per_tick);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Design-seed sanity check on `9900` ONLY (never touches confirmatory seeds `9040..=9051`).
    #[test]
    fn design_seed_9900_sandbox_invariants_and_behavior() {
        let s = run_seed(9900, Mode::SpikingBinary);
        assert!(s.ed_parity_ok, "sandbox ED parity failed on design seed 9900");
        assert!(s.ro_ckpt_ok, "sandbox RO/checkpoint invariance failed on design seed 9900");
        assert!(s.full.lifetime_net > s.no_memory.lifetime_net);
        assert!(s.full.lifetime_net > s.random.lifetime_net);
    }
}
