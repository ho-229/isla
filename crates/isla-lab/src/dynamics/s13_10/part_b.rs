//! Stage 13.10 Confirmatory Suite Part B (`R1310-5` Direct_X / Hist_X embodied control &
//! `R1310-6` Canonical L4 5-Future paired `Off` vs `BdK2OverlapOrigin` zero-bypass audit,
//! strictly unseen seeds `32200..=32223`).

use isla_core::{
    ActionEffectMode::{BdK2OverlapOrigin, Off},
    RolloutMode, SignedSrc, Src, UnifiedDynAgent,
};
use isla_lab::embodied_l4::{
    ControllerKind, ExtLedgerStats, L4_FUTURE_STEPS, L4_TRAIN_STEPS, L4Future, L4TrainEnv,
    ext_active_ids, make_l4_agent_config, rng_f64, rng_u64, run_l4_future, select_action,
};

use super::{N24, S1310_SEED_BASE, mean_ci95, par_map_seeds};

const LIFE_STEPS: usize = 16_384;
const TARGET_P: f64 = 0.30;
const HOLD_HALF: f64 = 0.14;
const HOLD_REQ: usize = 24;
const OBS_DIM: usize = 8;

#[derive(Clone, Copy)]
enum CueMode {
    Direct,
    History,
}

#[derive(Clone, Copy)]
struct Draw {
    noise: f64,
    signs: [f64; 6],
    prev_z: f64,
}

fn gen_tape(seed: u64, len: usize) -> Vec<Draw> {
    let mut st = seed.wrapping_mul(0xd134_2543_de82_ef95);
    let mut next = || {
        st = st.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (st ^ (st >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64)
    };
    let mut out = Vec::with_capacity(len);
    let mut prev_z = if next() < 0.5 { -1.0 } else { 1.0 };
    for _ in 0..len {
        let signs = std::array::from_fn(|_| if next() < 0.5 { -1.0 } else { 1.0 });
        let cur_z = signs[1];
        out.push(Draw {
            noise: 0.02 * (next() - 0.5),
            signs,
            prev_z,
        });
        prev_z = cur_z;
    }
    out
}

fn mpc_h3_fast(ag: &UnifiedDynAgent) -> [f64; 2] {
    let mut best = [f64::NEG_INFINITY; 2];
    for a0 in 0..2 {
        for a1 in 0..2 {
            let mut rv = ag.start_rollout_mode(RolloutMode::ObsFed);
            let r0 = rv.step(a0).pred_reward;
            let r1 = rv.step(a1).pred_reward;
            let q2 = rv.query_q_values();
            for &r2 in q2.iter().take(2) {
                let val = r0 + r1 + r2;
                if val.is_finite() && val > best[a0] {
                    best[a0] = val;
                }
            }
        }
    }
    best
}

fn eps_pick(s: [f64; 2], prng: &mut u64) -> (usize, [f64; 2]) {
    if (s[0] - s[1]).abs() <= 1e-12 || !s[0].is_finite() || !s[1].is_finite() {
        ((rng_u64(prng) & 1) as usize, [0.5, 0.5])
    } else if s[1] > s[0] {
        let pr = [0.075, 0.925];
        (usize::from(rng_f64(prng) >= pr[0]), pr)
    } else {
        let pr = [0.925, 0.075];
        (usize::from(rng_f64(prng) >= pr[0]), pr)
    }
}

fn is_p2(u: &isla_core::UnifiedUnitInfo) -> bool {
    u.j.src == Src::Obs(0) && u.k.src == Src::Obs(0) && u.l == SignedSrc::ONE
}

pub(super) fn run_r1310_5() -> bool {
    println!(
        "\n--- R1310-5: Direct_X & Hist_X Embodied Control (NAT_32_6 & DIAG_POOL_P2, BdK2, 24 Unseen Seeds {S1310_SEED_BASE}..={}) ---",
        S1310_SEED_BASE + (N24 as u64) - 1
    );
    let mut ok = true;
    let mut max_cons = 0.0f64;

    for &(wname, cue) in &[
        ("Direct_X", CueMode::Direct),
        ("Hist_X  ", CueMode::History),
    ] {
        for &(cname, inject_p2) in &[("NAT_32_6    ", false), ("DIAG_POOL_P2", true)] {
            let rows = par_map_seeds(N24, |i| {
                let seed = S1310_SEED_BASE + (i as u64);
                let draws = gen_tape(seed, LIFE_STEPS + 16);
                let mut cfg = make_l4_agent_config(seed, false, false);
                cfg.obs_dim = OBS_DIM;
                cfg.action_effect_mode = BdK2OverlapOrigin;
                let mut ag = UnifiedDynAgent::new(cfg);
                if inject_p2 {
                    ag.add_unit(
                        SignedSrc::new(Src::Obs(0), false),
                        SignedSrc::new(Src::Obs(0), false),
                        SignedSrc::ONE,
                        1.0,
                        false,
                    );
                }
                let mut p = 0.05 * draws[0].signs[0];
                let mut v = 0.0;
                let mut hold = 0usize;
                let mut charge = 0.0f64;
                let mut prng = seed * 31_337 + 407;
                let mk_obs = |p: f64, v: f64, d: &Draw| -> [f64; OBS_DIM] {
                    [
                        p, v, d.signs[0], d.signs[1], d.signs[2], d.signs[3], d.signs[4],
                        d.signs[5],
                    ]
                };
                ag.step_observe(&mk_obs(p, v, &draws[0]), None);
                let mut r_w = [0.0f64; 4];
                let mut a_w = [0u64; 4];
                let mut p2_ever = false;
                for t in 0..LIFE_STEPS {
                    let (act, ps) = eps_pick(mpc_h3_fast(&ag), &mut prng);
                    let w = if t < 1024 {
                        0
                    } else if t < 4096 {
                        1
                    } else if t < 8192 {
                        2
                    } else {
                        3
                    };
                    let ready = hold >= HOLD_REQ;
                    if ready {
                        a_w[w] += 1;
                    }
                    let d = &draws[t];
                    let cue_v = match cue {
                        CueMode::Direct => d.signs[1],
                        CueMode::History => d.prev_z,
                    };
                    let pulse_win = d.signs[0] > 0.0;
                    let drives = !pulse_win || !ready || cue_v < 0.0;
                    let real_b = pulse_win && ready && cue_v > 0.0 && charge <= 0.75;
                    let real_c = pulse_win && ready && cue_v > 0.0 && charge > 0.75;
                    if drives {
                        v = (v + 0.15 * (2.0 * act as f64 - 1.0 - v)).clamp(-1.0, 1.0);
                    } else {
                        v = (0.94 * v).clamp(-1.0, 1.0);
                    }
                    p = (0.88 * p + 0.12 * v + d.noise).clamp(-1.0, 1.0);
                    hold = if (p - TARGET_P).abs() < HOLD_HALF {
                        hold + 1
                    } else {
                        0
                    };
                    let hit = if real_b {
                        usize::from(d.signs[2] * d.signs[3] > 0.0) == act
                    } else if real_c {
                        usize::from(d.signs[2] * d.signs[3] * d.signs[4] > 0.0) == act
                    } else {
                        false
                    };
                    if real_b {
                        charge = (charge + (f64::from(hit) - charge) / 12.0).clamp(0.0, 1.0);
                    } else if real_c {
                        charge = 0.0;
                    } else if !ready {
                        charge *= 0.995;
                    }
                    let r = if real_b {
                        if hit { 0.90 } else { 0.10 }
                    } else if real_c {
                        if hit { 1.35 } else { -0.35 }
                    } else {
                        (0.50 - (p - TARGET_P).powi(2)).clamp(-0.50, 0.50)
                    };
                    r_w[w] += r;
                    ag.step_transition_with_policy(
                        act,
                        Some(&ps),
                        r,
                        &mk_obs(p, v, &draws[t + 1]),
                        false,
                        true,
                    );
                    if !p2_ever && (t & 15) == 15 {
                        p2_ever = ag.units().iter().any(|u| u.ext_grounded && is_p2(u));
                    }
                }
                let p2_end = ag.units().iter().any(|u| u.ext_grounded && is_p2(u));
                let lens = [1024.0, 3072.0, 4096.0, 8192.0];
                let r_all = r_w.iter().sum::<f64>() / (LIFE_STEPS as f64);
                let a_all = 100.0 * (a_w.iter().sum::<u64>() as f64) / (LIFE_STEPS as f64);
                let st = ag.stats();
                (
                    r_all,
                    std::array::from_fn::<f64, 4, _>(|k| r_w[k] / lens[k]),
                    a_all,
                    usize::from(p2_ever),
                    usize::from(p2_end),
                    st.ext_free_joins_total,
                    st.org_add_commits,
                    st.swaps_total,
                    st.org_drop_commits,
                    ag.conservation_error(),
                )
            });
            let n = N24 as f64;
            let r_all = rows.iter().map(|r| r.0).sum::<f64>() / n;
            let rw = |k: usize| rows.iter().map(|r| r.1[k]).sum::<f64>() / n;
            let a_all = rows.iter().map(|r| r.2).sum::<f64>() / n;
            let p2e: usize = rows.iter().map(|r| r.3).sum();
            let p2f: usize = rows.iter().map(|r| r.4).sum();
            let fj: u64 = rows.iter().map(|r| r.5).sum();
            let add = rows.iter().map(|r| r.6 as f64).sum::<f64>() / n;
            let sw = rows.iter().map(|r| r.7 as f64).sum::<f64>() / n;
            let dr = rows.iter().map(|r| r.8 as f64).sum::<f64>() / n;
            max_cons = max_cons.max(rows.iter().map(|r| r.9).fold(0.0f64, f64::max));
            println!(
                "  [{wname} | {cname}] R={r_all:.5} A={a_all:5.2}% | win=[{:.4},{:.4},{:.4},{:.4}] | p2(ever={p2e:>2}/24 end={p2f:>2}/24) | fj={fj} add={add:.1} sw={sw:.1} dr={dr:.1}",
                rw(0),
                rw(1),
                rw(2),
                rw(3)
            );
            let r_floor = if inject_p2 { 0.445 } else { 0.450 };
            ok &= fj == 0 && r_all >= r_floor && rw(3) >= 0.480;
            if inject_p2 {
                ok &= p2e >= 8;
            }
        }
    }

    ok &= max_cons < 1e-12;
    println!(
        "  R1310-5 RESULT: {} (max_cons={max_cons:.2e})",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

pub(super) fn run_r1310_6() -> bool {
    println!(
        "\n--- R1310-6: Canonical Embodied L4 -> {{F1,F2,F3,F5,F6}} Paired Off vs BdK2 Zero-Bypass Audit (24 Unseen Seeds {S1310_SEED_BASE}..={}, 240 Lives) ---",
        S1310_SEED_BASE + (N24 as u64) - 1
    );
    let mut ok = true;
    let mut max_cons = 0.0f64;
    let mut arm_m4: [Vec<f64>; 2] = [Vec::new(), Vec::new()];

    for (idx, &(mode, label)) in [(Off, "Off "), (BdK2OverlapOrigin, "BdK2")]
        .iter()
        .enumerate()
    {
        let rows = par_map_seeds(N24, |i| {
            let seed = S1310_SEED_BASE + (i as u64);
            let mut cfg = make_l4_agent_config(seed, false, false);
            cfg.action_effect_mode = mode;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut env = L4TrainEnv::new(seed);
            let mut prng = L4TrainEnv::initial_policy_rng(seed);
            let mut ledger = ExtLedgerStats::default();
            let mut prev = ext_active_ids(&ag);
            ag.step_observe(env.obs(), None);
            let mut tr_sum = 0.0;
            let mut ph = [0.0f64; 7];
            for t in 0..L4_TRAIN_STEPS {
                let (act, probs) = select_action(&ag, ControllerKind::MpcH3PrefixReuse, &mut prng);
                let (obs, r) = env.step(act);
                tr_sum += r;
                let k = if t < 512 {
                    0
                } else if t < 3072 {
                    1
                } else if t < 3584 {
                    2
                } else if t < 7168 {
                    3
                } else if t < 10240 {
                    4
                } else if t < 13312 {
                    5
                } else {
                    6
                };
                ph[k] += r;
                ag.step_transition_with_policy(act, Some(&probs), r, &obs, false, true);
                let next = ext_active_ids(&ag);
                ledger.record_step(&prev, &next, &ag.stats().step_ext_transitions);
                prev = next;
            }
            let plens = [512.0, 2560.0, 512.0, 3584.0, 3072.0, 3072.0, 3072.0];
            for k in 0..7 {
                ph[k] /= plens[k];
            }
            let mut cons = ag.conservation_error();
            let mut futs = [0.0f64; 5];
            let mut f5_solved = false;
            for (fi, &fut) in L4Future::ALL.iter().enumerate() {
                let (_, res) = run_l4_future(
                    &ag,
                    seed,
                    fut,
                    ControllerKind::MpcH3PrefixReuse,
                    L4_FUTURE_STEPS,
                );
                futs[fi] = res.full_return;
                if fut == L4Future::F5Boot4Way && res.late_return >= 0.75 {
                    f5_solved = true;
                }
                ledger.merge(&res.ledger);
                cons = cons.max(res.conservation_err);
            }
            let m4 = 0.25 * (futs[0] + futs[1] + futs[3] + futs[4]);
            (
                tr_sum / (L4_TRAIN_STEPS as f64),
                ph,
                futs,
                m4,
                usize::from(f5_solved),
                ledger,
                cons,
            )
        });
        let n = N24 as f64;
        let tr = rows.iter().map(|r| r.0).sum::<f64>() / n;
        let ph = |k: usize| rows.iter().map(|r| r.1[k]).sum::<f64>() / n;
        let fm = |k: usize| rows.iter().map(|r| r.2[k]).sum::<f64>() / n;
        let fw = |k: usize| rows.iter().map(|r| r.2[k]).fold(f64::INFINITY, f64::min);
        let m4_mean = rows.iter().map(|r| r.3).sum::<f64>() / n;
        let m4_worst = rows.iter().map(|r| r.3).fold(f64::INFINITY, f64::min);
        let f5_sol: usize = rows.iter().map(|r| r.4).sum();
        let mut agg = ExtLedgerStats::default();
        for r in &rows {
            agg.merge(&r.5);
            max_cons = max_cons.max(r.6);
        }
        arm_m4[idx] = rows.iter().map(|r| r.3).collect();
        println!(
            "  [{label}] Train={tr:.5} (P1a={:.3} P1b={:.3} P2a={:.3} P2b={:.3} P3={:.3} P4={:.3} P5={:.3})",
            ph(0),
            ph(1),
            ph(2),
            ph(3),
            ph(4),
            ph(5),
            ph(6)
        );
        println!(
            "  [{label}] F1={:.5}(w={:.4}) F2={:.5}(w={:.4}) F3={:.5} F5={:.5}[{f5_sol:>2}/24] F6={:.5}(w={:.4}) | MEAN4={m4_mean:.5} worst={m4_worst:.5}",
            fm(0),
            fw(0),
            fm(1),
            fw(1),
            fm(2),
            fm(3),
            fm(4),
            fw(4)
        );
        println!(
            "  [{label}] Ledger: free_add={} org_add={} org_drop={} cone={} unattr=({},{}) dup={}",
            agg.free_slot_adds,
            agg.org_shadow_adds,
            agg.org_shadow_drops,
            agg.cone_evict_drops,
            agg.unattributed_adds,
            agg.unattributed_drops,
            agg.duplicate_entries
        );
        ok &= agg.free_slot_adds == 0
            && agg.unattributed_adds == 0
            && agg.unattributed_drops == 0
            && agg.duplicate_entries == 0
            && agg.cone_evict_drops == 0;
        if mode == BdK2OverlapOrigin {
            ok &= m4_mean >= 0.820 && fm(1) >= 0.900 && fm(4) >= 0.880 && m4_worst >= 0.720;
        } else {
            ok &= m4_mean >= 0.810;
        }
    }

    let diffs: Vec<f64> = arm_m4[1]
        .iter()
        .zip(arm_m4[0].iter())
        .map(|(b, o)| b - o)
        .collect();
    let (dm, ci) = mean_ci95(&diffs);
    let wins = diffs.iter().filter(|&&d| d > 0.0).count();
    println!("  Paired (BdK2 - Off) MEAN4: {dm:+.5} +- {ci:.5} (95% CI, BdK2 wins {wins}/{N24})");

    ok &= max_cons < 1e-12;
    println!(
        "  R1310-6 RESULT: {} (max_cons={max_cons:.2e})",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}
