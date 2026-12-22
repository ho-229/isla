//! Stage 13.3 Targeted Follow-Up Diagnostics (ZERO changes to `crates/isla-core/`):
//!   - Diag A: Aging Ossification / `P6:CueWake` active-slot saturation audit (`cap=6` vs `cap=12`
//!             vs `predict_obs=false` vs i.i.d. pre-cue) + exact active unit inventory.
//!   - Diag B: True Zero-Newborn Frontier Expansion (`obs_dim=10`, 4 signal + 6 distractors,
//!             `C(10,4)=210`) testing `D1 -> D2 -> D3` + Pre-C & Frozen layer-by-layer ablations.
//!   - Diag C: Why `H1` vs `H2` showed identical `r_lam ≈ 0.955` (`beta` trajectory across
//!             flipping vs calm-stationary vs noisy-stationary worlds).

use isla_core::{RolloutMode, Src, UnifiedDynAgent, UnifiedDynConfig, load_bytes, save_bytes};
use isla_lab::par_map_seeds;
use serde_json::{Value, json};

#[inline]
fn rng_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = 0x9e37_79b9_7f4a_7c15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[inline]
fn rng_f64(state: &mut u64) -> f64 {
    ((rng_u64(state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn rng_sign(state: &mut u64) -> f64 {
    if (rng_u64(state) & 1) == 0 { -1.0 } else { 1.0 }
}

#[derive(Clone, Copy)]
struct Wp {
    act_sign: f64,
    goal: f64,
    noise_uni: f64,
    kick_prob: f64,
    kick_amp: f64,
    cue_goal: bool,
    cue_period: u64,
}

impl Wp {
    fn base() -> Self {
        Self {
            act_sign: 1.0,
            goal: 0.40,
            noise_uni: 0.04,
            kick_prob: 1.0 / 32.0,
            kick_amp: 0.25,
            cue_goal: false,
            cue_period: 32,
        }
    }
}

struct Env {
    p: f64,
    v: f64,
    cue: f64,
    t: u64,
    rng: u64,
}

impl Env {
    fn new(seed: u64) -> Self {
        let mut rng = seed ^ 0xa5a5_5a5a_1234_5678;
        let cue = rng_sign(&mut rng);
        Self {
            p: 0.0,
            v: 0.0,
            cue,
            t: 0,
            rng,
        }
    }

    fn obs(&self) -> [f64; 2] {
        [self.p.clamp(-0.99, 0.99), self.cue]
    }

    fn step(&mut self, act: usize, wp: &Wp) -> ([f64; 2], f64) {
        let u = if act == 1 { 1.0 } else { -1.0 };
        let mut xi = wp.noise_uni * (2.0 * rng_f64(&mut self.rng) - 1.0);
        if wp.kick_prob > 0.0 && rng_f64(&mut self.rng) < wp.kick_prob {
            xi += wp.kick_amp * rng_sign(&mut self.rng);
        }
        let nv = (0.85 * self.v + 0.12 * wp.act_sign * u + xi).clamp(-1.2, 1.2);
        let np = (0.88 * self.p + 0.12 * nv).clamp(-0.95, 0.95);
        let g = if wp.cue_goal {
            wp.goal.abs() * self.cue
        } else {
            wp.goal
        };
        let r = (1.0 - 2.0 * (np - g).powi(2)).clamp(-1.5, 1.0);
        self.p = np;
        self.v = nv;
        self.t += 1;
        if wp.cue_period <= 1 || self.t.is_multiple_of(wp.cue_period) {
            self.cue = rng_sign(&mut self.rng);
        }
        (self.obs(), r)
    }
}

fn plan_act(ag: &UnifiedDynAgent, eps: f64, rng: &mut u64) -> (usize, f64) {
    let mut best_a0 = 0usize;
    let mut best_ret = f64::NEG_INFINITY;
    let mut b0 = f64::NEG_INFINITY;
    let mut b1 = f64::NEG_INFINITY;
    for mask in 0..8usize {
        let mut rv = ag.start_rollout_mode(RolloutMode::Auto);
        let mut ret = 0.0;
        for k in 0..3 {
            ret += rv.step((mask >> k) & 1).pred_reward.clamp(-2.0, 2.0);
        }
        let a0 = mask & 1;
        if a0 == 0 && ret > b0 {
            b0 = ret;
        }
        if a0 == 1 && ret > b1 {
            b1 = ret;
        }
        if ret > best_ret {
            best_ret = ret;
            best_a0 = a0;
        }
    }
    if (b0 - b1).abs() <= 1e-12 {
        return ((rng_u64(rng) & 1) as usize, 0.5);
    }
    let a = if rng_f64(rng) < eps {
        (rng_u64(rng) & 1) as usize
    } else {
        best_a0
    };
    let mu = if a == best_a0 {
        1.0 - 0.5 * eps
    } else {
        0.5 * eps
    };
    (a, mu)
}

fn eff_lambdas(ag: &UnifiedDynAgent) -> (f64, f64) {
    let v: Value = serde_json::from_slice(&save_bytes(ag).expect("save")).expect("json");
    let adapt = v["model"]["cfg"]["enable_adaptive_rls"]
        .as_bool()
        .unwrap_or(false);
    let fixed = v["model"]["cfg"]["readout_lambda"]
        .as_f64()
        .unwrap_or(0.9992);
    if !adapt {
        return (fixed, fixed);
    }
    let get_lam = |h: &Value| (1.0 - h["beta"].as_f64().unwrap_or(-4.5).exp()).clamp(0.92, 0.9995);
    let r_arr = v["model"]["r_core"].as_array().expect("r_core");
    let rl = r_arr.iter().map(get_lam).sum::<f64>() / (r_arr.len().max(1) as f64);
    let mut ol = 0.0;
    let mut oc = 0.0;
    if let Some(oa) = v["model"]["obs_core"].as_array() {
        for row in oa {
            if let Some(ds) = row.as_array() {
                for h in ds {
                    ol += get_lam(h);
                    oc += 1.0;
                }
            }
        }
    }
    (rl, if oc > 0.0 { ol / oc } else { rl })
}

fn active_has_cross_p_cue(ag: &UnifiedDynAgent) -> bool {
    let units = ag.units();
    let mut memo: Vec<(u64, bool, bool)> = Vec::new();
    // Compute transitive input mask (touches Obs(0), touches Obs(1)) for each unit
    for u in &units {
        memo.push((u.id, false, false));
    }
    for _ in 0..4 {
        let prev = memo.clone();
        for (i, u) in units.iter().enumerate() {
            let mut t0 = false;
            let mut t1 = false;
            for src in [u.j.src, u.k.src, u.l.src] {
                match src {
                    Src::Obs(0) => t0 = true,
                    Src::Obs(1) => t1 = true,
                    Src::Unit(pid) => {
                        if let Some((_, p0, p1)) = prev.iter().find(|(id, _, _)| *id == pid) {
                            t0 |= *p0;
                            t1 |= *p1;
                        }
                    }
                    _ => {}
                }
            }
            memo[i].1 = t0;
            memo[i].2 = t1;
        }
    }
    units
        .iter()
        .enumerate()
        .any(|(i, u)| u.c > 0.0 && memo[i].1 && memo[i].2)
}

#[test]
fn s133_diag_a_aging_ossification() {
    const N_SEEDS: usize = 16;
    const BASE: u64 = 793_300;
    println!("\n================================================================================");
    println!("DIAG A: Aging Ossification / CueWake Active-Slot Saturation Audit (N={N_SEEDS})");
    println!("================================================================================");
    println!(
        "{:<26} | {:>7} {:>7} {:>7} | {:>5} {:>6} {:>7} {:>8}",
        "Condition", "EarlyR", "LateR", "L_RMse", "Act", "Swaps", "P*Cue", "r_lam"
    );

    let cases: [(&str, usize, usize, bool, u64, bool); 6] = [
        ("Newborn (cap=6, Default)  ", 0, 6, true, 32, false),
        ("Aged8k  (cap=6, Default)  ", 8192, 6, true, 32, false),
        ("Aged8k  (cap=12, Default) ", 8192, 12, true, 32, false),
        ("Aged8k  (noPredObs, cap=6)", 8192, 6, false, 32, false),
        ("Aged8k  (iidPreCue, cap=6)", 8192, 6, true, 1, false),
        ("Aged8k  (cap=12, AdaptB)  ", 8192, 12, true, 32, true),
    ];

    for (name, pre_steps, cap, pred_obs, pre_cue_per, adapt) in cases {
        let mut early_r = 0.0;
        let mut late_r = 0.0;
        let mut late_rmse = 0.0;
        let mut end_act = 0.0;
        let mut swaps_cue = 0.0;
        let mut p_cue_hits = 0usize;
        let mut r_lam_sum = 0.0;

        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE + s as u64;
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24.max(cap * 3);
            cfg.max_active_units = cap;
            cfg.predict_obs = pred_obs;
            cfg.enable_gating = true;
            cfg.enable_adaptive_rls = adapt;
            cfg.enable_adaptive_alpha = adapt;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut env = Env::new(seed);
            let mut prng = seed * 31337 + 5;
            let mut wp_pre = Wp::base();
            wp_pre.cue_period = pre_cue_per;
            ag.step_observe(&env.obs(), None);

            for _ in 0..pre_steps {
                let (a, mu) = plan_act(&ag, 0.15, &mut prng);
                let (no, r) = env.step(a, &wp_pre);
                ag.step_transition_with_prob(a, Some(mu), r, &no, false, true);
            }

            let mut seed0_lines = Vec::new();
            if s == 0 && pre_steps > 0 && cap == 6 && pred_obs && pre_cue_per == 32 {
                seed0_lines.push("  [Seed 0 active units at end of 8k BaseA (cap=6)]:".to_string());
                for u in ag.units().into_iter().filter(|u| u.c > 0.0) {
                    seed0_lines.push(format!(
                        "    id={:>3} j={:?} k={:?} l={:?} alpha={:.3} act_pr={} pred_g={:.4} act_g={:.4}",
                        u.id,
                        u.j,
                        u.k,
                        u.l,
                        u.alpha,
                        u.act_proven,
                        u.pred_gain_mean,
                        u.act_gain_mean
                    ));
                }
            }

            let sw0 = ag.stats().swaps_total;
            let mut wp_cue = Wp::base();
            wp_cue.cue_goal = true;
            wp_cue.cue_period = 32;
            let mut er = 0.0;
            let mut lr = 0.0;
            let mut lrm = 0.0;
            for t in 0..4096usize {
                let (a, mu) = plan_act(&ag, 0.15, &mut prng);
                let pr = ag.query_reward(a);
                let (no, r) = env.step(a, &wp_cue);
                if t < 512 {
                    er += r;
                }
                if t >= 3072 {
                    lr += r;
                    lrm += (pr - r).powi(2);
                }
                ag.step_transition_with_prob(a, Some(mu), r, &no, false, true);
            }
            (
                er / 512.0,
                lr / 1024.0,
                lrm / 1024.0,
                ag.stats().active_unit_count as f64,
                (ag.stats().swaps_total - sw0) as f64,
                usize::from(active_has_cross_p_cue(&ag)),
                eff_lambdas(&ag).0,
                seed0_lines,
            )
        });
        for (er, lr, lrm, act, sw, p_cue, rl, lines) in rows {
            for line in lines {
                println!("{line}");
            }
            early_r += er;
            late_r += lr;
            late_rmse += lrm;
            end_act += act;
            swaps_cue += sw;
            p_cue_hits += p_cue;
            r_lam_sum += rl;
        }
        let n = N_SEEDS as f64;
        println!(
            "{:<26} | {:>7.4} {:>7.4} {:>7.4} | {:>5.2} {:>6.2} {:>3}/{:<3} {:>8.4}",
            name,
            early_r / n,
            late_r / n,
            late_rmse / n,
            end_act / n,
            swaps_cue / n,
            p_cue_hits,
            N_SEEDS,
            r_lam_sum / n
        );
    }
}

fn unit_depths(ag: &UnifiedDynAgent) -> Vec<(u64, usize)> {
    let units = ag.units();
    let mut depths: Vec<(u64, usize)> = units.iter().map(|u| (u.id, 1usize)).collect();
    for _ in 0..units.len().min(8) {
        let prev = depths.clone();
        for (idx, u) in units.iter().enumerate() {
            let mut max_p = 0usize;
            for src in [u.j.src, u.k.src, u.l.src] {
                if let Src::Unit(pid) = src
                    && pid != u.id
                    && let Some((_, pd)) = prev.iter().find(|(id, _)| *id == pid)
                {
                    max_p = max_p.max(*pd);
                }
            }
            depths[idx].1 = 1 + max_p;
        }
    }
    depths
}

fn shrink_lin_rls(head: &mut Value, keep_cols: &[usize]) {
    let old_dim = head["dim"].as_u64().unwrap_or(1) as usize;
    let new_dim = keep_cols.len();
    let old_w: Vec<f64> = head["w"]
        .as_array()
        .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect())
        .unwrap_or_default();
    let old_h: Vec<f64> = head["h"]
        .as_array()
        .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect())
        .unwrap_or_default();
    let old_p: Vec<f64> = head["p"]
        .as_array()
        .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect())
        .unwrap_or_default();
    let old_cs: Vec<f64> = head["col_scale"]
        .as_array()
        .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(1.0)).collect())
        .unwrap_or_default();
    let ridge = head["ridge"].as_f64().unwrap_or(0.02);
    let mut nw = Vec::with_capacity(new_dim);
    let mut nh = Vec::with_capacity(new_dim);
    let mut ncs = Vec::with_capacity(new_dim);
    let mut np = vec![0.0f64; new_dim * new_dim];
    for (ni, &oi) in keep_cols.iter().enumerate() {
        nw.push(old_w.get(oi).copied().unwrap_or(0.0));
        nh.push(old_h.get(oi).copied().unwrap_or(0.0));
        ncs.push(old_cs.get(oi).copied().unwrap_or(1.0));
        for (nj, &oj) in keep_cols.iter().enumerate() {
            np[ni * new_dim + nj] = if oi < old_dim && oj < old_dim {
                old_p.get(oi * old_dim + oj).copied().unwrap_or(0.0)
            } else if ni == nj {
                1.0 / ridge.max(1e-6)
            } else {
                0.0
            };
        }
    }
    head["dim"] = json!(new_dim);
    head["w"] = json!(nw);
    head["h"] = json!(nh);
    head["col_scale"] = json!(ncs);
    head["p"] = json!(np);
}

fn remove_units_cone(ag: &UnifiedDynAgent, seed_remove: &[u64]) -> UnifiedDynAgent {
    let units_info = ag.units();
    let mut rem: Vec<u64> = seed_remove.to_vec();
    loop {
        let mut added = false;
        for u in &units_info {
            if rem.contains(&u.id) {
                continue;
            }
            if [u.j.src, u.k.src, u.l.src]
                .iter()
                .any(|s| matches!(s, Src::Unit(pid) if rem.contains(pid)))
            {
                rem.push(u.id);
                added = true;
            }
        }
        if !added {
            break;
        }
    }
    let mut v: Value = serde_json::from_slice(&save_bytes(ag).expect("save")).expect("json");
    let old_active: Vec<u64> = v["model"]["active_ids"]
        .as_array()
        .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
        .unwrap_or_default();
    let old_ext: Vec<u64> = v["model"]["ext_active_ids"]
        .as_array()
        .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
        .unwrap_or_default();
    let old_bg: Vec<u64> = v["model"]["bg_ids"]
        .as_array()
        .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
        .unwrap_or_default();
    let mut ka_cols = vec![0usize];
    let mut ka_pos = Vec::new();
    let mut new_active = Vec::new();
    for (idx, &aid) in old_active.iter().enumerate() {
        if !rem.contains(&aid) {
            ka_cols.push(1 + idx);
            ka_pos.push(idx);
            new_active.push(aid);
        }
    }
    let mut ke_cols = vec![0usize];
    let mut new_ext = Vec::new();
    for (idx, &eid) in old_ext.iter().enumerate() {
        if !rem.contains(&eid) {
            ke_cols.push(1 + idx);
            new_ext.push(eid);
        }
    }
    let mut kb_cols = vec![0usize];
    let mut new_bg = Vec::new();
    for (idx, &bid) in old_bg.iter().enumerate() {
        if !rem.contains(&bid) {
            kb_cols.push(1 + idx);
            new_bg.push(bid);
        }
    }
    let d_ext = ke_cols.len();
    let mut ev_pb = 0.0;
    if let Some(units) = v["model"]["units"].as_array_mut() {
        units.retain(|u| {
            let uid = u["id"].as_u64().unwrap_or(0);
            if rem.contains(&uid) {
                ev_pb += u["pass_buf"].as_f64().unwrap_or(0.0);
                false
            } else {
                true
            }
        });
        for u in units.iter_mut() {
            u["q_proj"] = json!(vec![0.0f64; d_ext]);
            let ridge = u["phi_proj"]["ridge"].as_f64().unwrap_or(0.02);
            let mut p = vec![0.0f64; d_ext * d_ext];
            for i in 0..d_ext {
                p[i * d_ext + i] = 1.0 / ridge.max(1e-6);
            }
            u["phi_proj"]["dim"] = json!(d_ext);
            u["phi_proj"]["p"] = json!(p);
            if u["swap_target"]
                .as_u64()
                .is_some_and(|tid| rem.contains(&tid))
            {
                u["swap_target"] = Value::Null;
            }
            if let Some(st) = u["state_trials"].as_array_mut() {
                st.retain(|t| {
                    t["target_id"]
                        .as_u64()
                        .is_none_or(|tid| !rem.contains(&tid))
                });
            }
        }
    }
    let cur_ev = v["model"]["evicted_pass_buf_total"]["sum"]
        .as_f64()
        .unwrap_or(0.0);
    v["model"]["evicted_pass_buf_total"]["sum"] = json!(cur_ev + ev_pb);
    v["model"]["active_ids"] = json!(new_active);
    v["model"]["ext_active_ids"] = json!(new_ext);
    v["model"]["bg_ids"] = json!(new_bg);
    if let Some(rr) = v["model"]["retained_roots"].as_array_mut() {
        rr.retain(|x| x.as_u64().is_none_or(|id| !rem.contains(&id)));
    }
    if let Some(arr) = v["model"]["r_core"].as_array_mut() {
        for h in arr {
            shrink_lin_rls(h, &ke_cols);
        }
    }
    if let Some(arr) = v["model"]["u_core"].as_array_mut() {
        for h in arr {
            shrink_lin_rls(h, &ke_cols);
        }
    }
    shrink_lin_rls(&mut v["model"]["v_state"], &ke_cols);
    shrink_lin_rls(&mut v["model"]["v_bg"], &kb_cols);
    if let Some(acts) = v["model"]["obs_core"].as_array_mut() {
        for row in acts {
            if let Some(dims) = row.as_array_mut() {
                for h in dims {
                    shrink_lin_rls(h, &ke_cols);
                }
            }
        }
    }
    if let Some(acts) = v["model"]["state_core"].as_array_mut() {
        for row in acts {
            if let Some(dims) = row.as_array_mut() {
                let mut kept = Vec::with_capacity(ka_pos.len());
                for &pos in &ka_pos {
                    if let Some(mut h) = dims.get(pos).cloned() {
                        shrink_lin_rls(&mut h, &ka_cols);
                        kept.push(h);
                    }
                }
                *dims = kept;
            }
        }
    }
    if let Some(slots) = v["model"]["dormant"]["inc_slots"].as_array_mut() {
        slots.retain(|s| s["unit_id"].as_u64().is_none_or(|id| !rem.contains(&id)));
    }
    if let Some(entries) = v["model"]["dormant"]["entries"].as_array_mut() {
        entries.retain(|e| e["unit_id"].as_u64().is_none_or(|id| !rem.contains(&id)));
    }
    if let Some(ret) = v["model"]["dormant"]["active_returnees"].as_array_mut() {
        ret.retain(|x| x.as_u64().is_none_or(|id| !rem.contains(&id)));
    }
    let ep = v["model"]["active_epoch"].as_u64().unwrap_or(0);
    v["model"]["active_epoch"] = json!(ep + 1);
    v["arbiter_ticket"] = Value::Null;
    v["composite_ticket"] = Value::Null;
    for key in ["states", "v_states", "last_gates"] {
        if let Some(arr) = v["rt"][key].as_array_mut() {
            arr.retain(|e| {
                e.as_array()
                    .and_then(|p| p.first())
                    .and_then(|x| x.as_u64())
                    .is_none_or(|id| !rem.contains(&id))
            });
        }
    }
    if let Some(snaps) = v["rt"]["last_substep_states"].as_array_mut() {
        for snap in snaps {
            if let Some(arr) = snap.as_array_mut() {
                arr.retain(|e| {
                    e.as_array()
                        .and_then(|p| p.first())
                        .and_then(|x| x.as_u64())
                        .is_none_or(|id| !rem.contains(&id))
                });
            }
        }
    }
    load_bytes(&serde_json::to_vec(&v).expect("enc")).expect("load")
}

fn run_10ch_stage(
    ag: &mut UnifiedDynAgent,
    stage: usize,
    cum: bool,
    steps: usize,
    rng: &mut u64,
    learn: bool,
) -> f64 {
    let eval_start = steps.saturating_sub(1024);
    let mut hits = 0usize;
    let mut n = 0usize;
    let eps = if learn { 0.25 } else { 0.0 };
    for t in 0..steps {
        let mut obs = [0.0f64; 10];
        for x in &mut obs {
            *x = rng_sign(rng);
        }
        ag.step_observe(&obs, None);
        let q = ag.query_q_values();
        let best = if (q[1] - q[0]).abs() <= 1e-12 {
            (rng_u64(rng) & 1) as usize
        } else {
            usize::from(q[1] > q[0])
        };
        let act = if learn && rng_f64(rng) < eps {
            (rng_u64(rng) & 1) as usize
        } else {
            best
        };
        let mu = if (q[1] - q[0]).abs() <= 1e-12 {
            0.5
        } else if act == best {
            1.0 - 0.5 * eps
        } else {
            0.5 * eps
        };
        let u = if act == 1 { 1.0 } else { -1.0 };
        let s01 = obs[0] * obs[1];
        let s012 = s01 * obs[2];
        let s0123 = s012 * obs[3];
        let target = match stage {
            0 => s01,
            1 => s012,
            2 => s0123,
            _ => rng_sign(rng),
        };
        let r = if stage == 1 && cum {
            u * (0.35 * s01 + 0.65 * s012)
        } else {
            u * target
        };
        if t >= eval_start {
            let bu = if best == 1 { 1.0 } else { -1.0 };
            if bu * target > 0.0 {
                hits += 1;
            }
            n += 1;
        }
        ag.step_transition_with_prob(act, Some(mu), r, &obs, false, learn);
    }
    (hits as f64) / (n.max(1) as f64)
}

#[test]
fn s133_diag_b_true_frontier_10ch() {
    const N_SEEDS: usize = 16;
    const BASE: u64 = 793_400;
    println!("\n================================================================================");
    println!("DIAG B: True Zero-Newborn Frontier (10 channels, C(10,4)=210, 4,096 steps/stage)");
    println!("================================================================================");
    for (name, cum) in [("10ch PureShift ", false), ("10ch CumulMix  ", true)] {
        let mut aa = 0.0;
        let mut ab = 0.0;
        let mut sc = 0.0;
        let mut nb = 0.0;
        let mut ns = 0.0;
        let mut dl2 = 0.0;
        let mut dun = 0.0;
        let mut sc_ok = 0usize;
        let mut nb_ok = 0usize;
        let mut ns_ok = 0usize;
        let mut dl2_ok = 0usize;
        let mut dun_ok = 0usize;
        let mut b_ok = 0usize;

        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE + s as u64;
            let mut cfg = UnifiedDynConfig::new(10, 2, seed);
            cfg.substeps = 3;
            cfg.max_units = 48;
            cfg.max_active_units = 8;
            cfg.predict_obs = false;
            cfg.enable_gating = false;
            cfg.alpha_pool = vec![1.0, 0.5];

            let mut ag = UnifiedDynAgent::new(cfg.clone());
            let mut r = seed * 91117 + 1;
            let a_acc = run_10ch_stage(&mut ag, 0, cum, 4096, &mut r, true);
            let b_acc = run_10ch_stage(&mut ag, 1, cum, 4096, &mut r, true);

            let end_b = ag.clone();
            let depths_b = unit_depths(&end_b);
            let l2_ids: Vec<u64> = depths_b
                .iter()
                .filter(|(_, d)| *d >= 2)
                .map(|(id, _)| *id)
                .collect();
            let ub = end_b.units();
            let act_b: Vec<u64> = ub.iter().filter(|u| u.c > 0.0).map(|u| u.id).collect();
            let mut anc = act_b.clone();
            for u in &ub {
                if act_b.contains(&u.id) {
                    for src in [u.j.src, u.k.src, u.l.src] {
                        if let Src::Unit(pid) = src {
                            anc.push(pid);
                        }
                    }
                }
            }
            let unrel: Vec<u64> = ub
                .iter()
                .filter(|u| !anc.contains(&u.id))
                .take(l2_ids.len().max(1))
                .map(|u| u.id)
                .collect();

            let c_seed = seed * 93337 + 17;
            let c_sc = run_10ch_stage(
                &mut end_b.clone(),
                2,
                false,
                4096,
                &mut c_seed.clone(),
                true,
            );
            let c_nb = run_10ch_stage(
                &mut UnifiedDynAgent::new(cfg.clone()),
                2,
                false,
                4096,
                &mut c_seed.clone(),
                true,
            );
            let mut ag_ns = UnifiedDynAgent::new(cfg.clone());
            let _ = run_10ch_stage(&mut ag_ns, 9, false, 8192, &mut (seed * 95557 + 23), true);
            let c_ns = run_10ch_stage(&mut ag_ns, 2, false, 4096, &mut c_seed.clone(), true);
            let c_dl2 = run_10ch_stage(
                &mut remove_units_cone(&end_b, &l2_ids),
                2,
                false,
                4096,
                &mut c_seed.clone(),
                true,
            );
            let c_dun = run_10ch_stage(
                &mut remove_units_cone(&end_b, &unrel),
                2,
                false,
                4096,
                &mut c_seed.clone(),
                true,
            );
            (a_acc, b_acc, c_sc, c_nb, c_ns, c_dl2, c_dun)
        });
        for (a_acc, b_acc, c_sc, c_nb, c_ns, c_dl2, c_dun) in rows {
            aa += a_acc;
            ab += b_acc;
            if b_acc >= 0.85 {
                b_ok += 1;
            }
            sc += c_sc;
            nb += c_nb;
            ns += c_ns;
            dl2 += c_dl2;
            dun += c_dun;
            if c_sc >= 0.85 {
                sc_ok += 1;
            }
            if c_nb >= 0.85 {
                nb_ok += 1;
            }
            if c_ns >= 0.85 {
                ns_ok += 1;
            }
            if c_dl2 >= 0.85 {
                dl2_ok += 1;
            }
            if c_dun >= 0.85 {
                dun_ok += 1;
            }
        }
        let n = N_SEEDS as f64;
        println!(
            "{name} | A={:.4} B={:.4} ({b_ok:>2}/{N_SEEDS}) | C: Scaf={:.4} ({sc_ok:>2}/{N_SEEDS}) Newb={:.4} ({nb_ok:>2}/{N_SEEDS}) NoiseAge={:.4} ({ns_ok:>2}/{N_SEEDS}) | PreC: DropL2={:.4} ({dl2_ok:>2}/{N_SEEDS}) DropUnrel={:.4} ({dun_ok:>2}/{N_SEEDS})",
            aa / n,
            ab / n,
            sc / n,
            nb / n,
            ns / n,
            dl2 / n,
            dun / n
        );
    }
}

#[test]
fn s133_diag_c_beta_trajectory() {
    const N_SEEDS: usize = 8;
    const BASE: u64 = 793_500;
    println!("\n================================================================================");
    println!("DIAG C: Adaptive RLS `eff_lambda` Trajectory (Stationary Calm vs Noisy vs Flipping)");
    println!("================================================================================");

    let regimes = ["Calm_Stat  ", "Base_Kick  ", "Heavy_Exog ", "Flip_512   "];
    for (ri, rname) in regimes.iter().enumerate() {
        let mut r_tr = [0.0f64; 8];
        let mut o_tr = [0.0f64; 8];
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE + s as u64;
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 6;
            cfg.predict_obs = true;
            cfg.enable_gating = true;
            cfg.enable_adaptive_rls = true;
            cfg.enable_adaptive_alpha = true;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut env = Env::new(seed);
            let mut prng = seed * 31337 + 7;
            let mut wp = Wp::base();
            match ri {
                0 => {
                    wp.noise_uni = 0.005;
                    wp.kick_prob = 0.0;
                }
                1 => {}
                2 => {
                    wp.noise_uni = 0.12;
                    wp.kick_prob = 0.25;
                    wp.kick_amp = 0.45;
                }
                _ => {}
            }
            ag.step_observe(&env.obs(), None);
            let mut sr = [0.0f64; 8];
            let mut so = [0.0f64; 8];
            for blk in 0..8usize {
                for t in 0..2048usize {
                    if ri == 3 {
                        let sub = (blk * 2048 + t) / 512;
                        wp.act_sign = if sub % 2 == 0 { 1.0 } else { -1.0 };
                        wp.goal = if (sub / 2) % 2 == 0 { 0.40 } else { -0.40 };
                    }
                    let (a, mu) = plan_act(&ag, 0.15, &mut prng);
                    let (no, r) = env.step(a, &wp);
                    ag.step_transition_with_prob(a, Some(mu), r, &no, false, true);
                }
                let (rl, ol) = eff_lambdas(&ag);
                sr[blk] = rl;
                so[blk] = ol;
            }
            (sr, so)
        });
        for (sr, so) in rows {
            for blk in 0..8usize {
                r_tr[blk] += sr[blk];
                o_tr[blk] += so[blk];
            }
        }
        let n = N_SEEDS as f64;
        print!("{rname} r_lam:");
        for x in r_tr {
            print!(" {:.4}", x / n);
        }
        println!();
        print!("            o_lam:");
        for x in o_tr {
            print!(" {:.4}", x / n);
        }
        println!();
    }
}

fn ablate_frozen_units(ag: &UnifiedDynAgent, silence_ids: &[u64]) -> UnifiedDynAgent {
    let mut v: Value = serde_json::from_slice(&save_bytes(ag).expect("save")).expect("json");
    if let Some(units) = v["model"]["units"].as_array_mut() {
        for u in units {
            let uid = u["id"].as_u64().unwrap_or(0);
            if silence_ids.contains(&uid) {
                u["alpha"] = json!(0.0);
                u["c"] = json!(0.0);
            }
        }
    }
    for key in ["states", "v_states"] {
        if let Some(arr) = v["rt"][key].as_array_mut() {
            for ent in arr {
                if let Some(pair) = ent.as_array_mut()
                    && pair
                        .first()
                        .and_then(|x| x.as_u64())
                        .is_some_and(|id| silence_ids.contains(&id))
                {
                    pair[1] = json!(0.0);
                }
            }
        }
    }
    load_bytes(&serde_json::to_vec(&v).expect("enc")).expect("load_bytes ablate_frozen")
}

fn run_4ch_stage(
    ag: &mut UnifiedDynAgent,
    stage: usize,
    cum: bool,
    steps: usize,
    rng: &mut u64,
    learn: bool,
) -> f64 {
    let eval_start = steps.saturating_sub(1024);
    let mut hits = 0usize;
    let mut n = 0usize;
    let eps = if learn { 0.25 } else { 0.0 };
    for t in 0..steps {
        let obs = [rng_sign(rng), rng_sign(rng), rng_sign(rng), rng_sign(rng)];
        ag.step_observe(&obs, None);
        let q = ag.query_q_values();
        let best = if (q[1] - q[0]).abs() <= 1e-12 {
            (rng_u64(rng) & 1) as usize
        } else {
            usize::from(q[1] > q[0])
        };
        let act = if learn && rng_f64(rng) < eps {
            (rng_u64(rng) & 1) as usize
        } else {
            best
        };
        let mu = if (q[1] - q[0]).abs() <= 1e-12 {
            0.5
        } else if act == best {
            1.0 - 0.5 * eps
        } else {
            0.5 * eps
        };
        let u = if act == 1 { 1.0 } else { -1.0 };
        let s01 = obs[0] * obs[1];
        let s012 = s01 * obs[2];
        let s0123 = s012 * obs[3];
        let target = match stage {
            0 => s01,
            1 => s012,
            2 => s0123,
            _ => rng_sign(rng),
        };
        let r = if stage == 1 && cum {
            u * (0.35 * s01 + 0.65 * s012)
        } else {
            u * target
        };
        if t >= eval_start {
            let bu = if best == 1 { 1.0 } else { -1.0 };
            if bu * target > 0.0 {
                hits += 1;
            }
            n += 1;
        }
        ag.step_transition_with_prob(act, Some(mu), r, &obs, false, learn);
    }
    (hits as f64) / (n.max(1) as f64)
}

#[test]
fn s133_exp3b_parity_frontier_4ch_and_frozen_ablation() {
    const N_SEEDS: usize = 16;
    const BASE: u64 = 793_200;
    println!("\n================================================================================");
    println!("EXP 3B (4ch): Compositional Frontier (D1->D2->D3) + Pre-C & Frozen Layer Ablation");
    println!("================================================================================");
    for (name, cum, arls) in [
        ("4ch PureShift Default ", false, false),
        ("4ch CumulMix  Default ", true, false),
        ("4ch CumulMix  AdaptRLS", true, true),
    ] {
        let mut sc = 0.0;
        let mut nb = 0.0;
        let mut ns = 0.0;
        let mut dl2 = 0.0;
        let mut frz_n = 0usize;
        let mut fi = 0.0;
        let mut f1 = 0.0;
        let mut f2 = 0.0;
        let mut fu = 0.0;
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE + 100 + s as u64;
            let mut cfg = UnifiedDynConfig::new(4, 2, seed);
            cfg.substeps = 3;
            cfg.max_units = 40;
            cfg.max_active_units = 8;
            cfg.predict_obs = false;
            cfg.enable_gating = false;
            cfg.enable_adaptive_rls = arls;
            cfg.alpha_pool = vec![1.0, 0.5];

            let mut ag = UnifiedDynAgent::new(cfg.clone());
            let mut r = seed * 91117 + 1;
            let _ = run_4ch_stage(&mut ag, 0, cum, 4096, &mut r, true);
            let _ = run_4ch_stage(&mut ag, 1, cum, 4096, &mut r, true);
            let end_b = ag.clone();
            let l2_ids: Vec<u64> = unit_depths(&end_b)
                .into_iter()
                .filter(|(_, d)| *d >= 2)
                .map(|(id, _)| id)
                .collect();

            let c_seed = seed * 93337 + 17;
            let mut ag_c = end_b.clone();
            let ac = run_4ch_stage(&mut ag_c, 2, false, 4096, &mut c_seed.clone(), true);
            let nb_v = run_4ch_stage(
                &mut UnifiedDynAgent::new(cfg.clone()),
                2,
                false,
                4096,
                &mut c_seed.clone(),
                true,
            );
            let mut ag_ns = UnifiedDynAgent::new(cfg.clone());
            let _ = run_4ch_stage(&mut ag_ns, 9, false, 8192, &mut (seed * 95557 + 23), true);
            let ns_v = run_4ch_stage(&mut ag_ns, 2, false, 4096, &mut c_seed.clone(), true);
            let dl2_v = run_4ch_stage(
                &mut remove_units_cone(&end_b, &l2_ids),
                2,
                false,
                4096,
                &mut c_seed.clone(),
                true,
            );
            let frz = if ac >= 0.85 {
                let dc = unit_depths(&ag_c);
                let uc = ag_c.units();
                let mut anc: Vec<u64> = uc.iter().filter(|u| u.c > 0.0).map(|u| u.id).collect();
                for _ in 0..4 {
                    for u in &uc {
                        if anc.contains(&u.id) {
                            for src in [u.j.src, u.k.src, u.l.src] {
                                if let Src::Unit(pid) = src
                                    && !anc.contains(&pid)
                                {
                                    anc.push(pid);
                                }
                            }
                        }
                    }
                }
                let l1: Vec<u64> = anc
                    .iter()
                    .copied()
                    .filter(|id| dc.iter().any(|(uid, d)| uid == id && *d == 1))
                    .collect();
                let l2: Vec<u64> = anc
                    .iter()
                    .copied()
                    .filter(|id| dc.iter().any(|(uid, d)| uid == id && *d == 2))
                    .collect();
                let un: Vec<u64> = uc
                    .iter()
                    .filter(|u| !anc.contains(&u.id))
                    .take(l1.len().max(1))
                    .map(|u| u.id)
                    .collect();
                let fs = seed * 97777 + 31;
                Some((
                    run_4ch_stage(&mut ag_c.clone(), 2, false, 1024, &mut fs.clone(), false),
                    run_4ch_stage(
                        &mut ablate_frozen_units(&ag_c, &l1),
                        2,
                        false,
                        1024,
                        &mut fs.clone(),
                        false,
                    ),
                    run_4ch_stage(
                        &mut ablate_frozen_units(&ag_c, &l2),
                        2,
                        false,
                        1024,
                        &mut fs.clone(),
                        false,
                    ),
                    run_4ch_stage(
                        &mut ablate_frozen_units(&ag_c, &un),
                        2,
                        false,
                        1024,
                        &mut fs.clone(),
                        false,
                    ),
                ))
            } else {
                None
            };
            (ac, nb_v, ns_v, dl2_v, frz)
        });
        for (ac, nb_v, ns_v, dl2_v, frz) in rows {
            sc += ac;
            nb += nb_v;
            ns += ns_v;
            dl2 += dl2_v;
            if let Some((v_fi, v_f1, v_f2, v_fu)) = frz {
                frz_n += 1;
                fi += v_fi;
                f1 += v_f1;
                f2 += v_f2;
                fu += v_fu;
            }
        }
        let n = N_SEEDS as f64;
        let fc = frz_n.max(1) as f64;
        println!(
            "{name} | Scaf={:.4} Newb={:.4} Noise={:.4} DropL2={:.4} | Frz(n={frz_n}): Int={:.4} AblL1={:.4} AblL2={:.4} AblUnr={:.4}",
            sc / n,
            nb / n,
            ns / n,
            dl2 / n,
            fi / fc,
            f1 / fc,
            f2 / fc,
            fu / fc
        );
    }
}
