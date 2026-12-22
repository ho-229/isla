//! Stage 13.3 Long-Life Continuous Embodied Observatory (ZERO changes to `crates/isla-core/`).
//!
//! Strictly exploratory/diagnostic suite on disjoint dev seeds (`793000..=793299`) observing
//! frozen Stage 13.2 `UnifiedDynAgent` (`1792bd4`) across:
//!   - Exp 1: Long-life continuous embodied world with 6 distinct root causes sharing similar
//!            surface failure (fixed diagnostic curriculum + randomized lives) across the 2x2
//!            matrix of `enable_adaptive_rls` x `enable_adaptive_alpha`.
//!   - Exp 2: Equal-age spiral accumulation (`H1: A->B->C->A->D'` vs `H2: A->A->A->A->D'`) into
//!            contrasting futures (`D'_stab` vs `D'_plast`) with full JSON checkpoint forks
//!            (`Newborn`, `Full`, `KnowledgeOnly`, `PlasticityOnly`, `StructNoW`, `ShuffledBeta`,
//!            and cross-history `CrossBeta`).
//!   - Exp 3: Unprompted continuous-life recursive scaffolding (`3A` embodied inertia->nonlinear->cue,
//!            `3B` strict zero-marginal `D1->D2->D3` frontier expansion) + pre-C and frozen
//!            layer-by-layer causal ablations.

use isla_core::{RolloutMode, Src, UnifiedDynAgent, UnifiedDynConfig, load_bytes, save_bytes};
use isla_lab::par_map_seeds;
use serde_json::{Value, json};

// ============================================================================
// Deterministic xorshift64 RNG (matching isla-lab/src/dynamics/mod.rs)
// ============================================================================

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

// ============================================================================
// Continuous Embodied Inertial World (2 sensory channels: [p_obs, cue])
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct WorldParams {
    gamma_v: f64,
    gamma_p: f64,
    act_gain: f64,
    act_sign: f64,
    goal: f64,
    sensor_shift: f64,
    noise_uni: f64,
    kick_prob: f64,
    kick_amp: f64,
    cue_goal: bool,
    nonlinear_drag: f64,
}

impl WorldParams {
    fn base() -> Self {
        Self {
            gamma_v: 0.85,
            gamma_p: 0.88,
            act_gain: 0.12,
            act_sign: 1.0,
            goal: 0.40,
            sensor_shift: 0.0,
            noise_uni: 0.04,
            kick_prob: 1.0 / 32.0,
            kick_amp: 0.25,
            cue_goal: false,
            nonlinear_drag: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
struct EmbodiedWorld {
    p: f64,
    v: f64,
    cue: f64,
    cue_timer: u64,
    rng: u64,
}

impl EmbodiedWorld {
    fn new(seed: u64) -> Self {
        let mut rng = seed ^ 0xa5a5_5a5a_1234_5678;
        let cue = rng_sign(&mut rng);
        Self {
            p: 0.0,
            v: 0.0,
            cue,
            cue_timer: 0,
            rng,
        }
    }

    fn obs(&self, wp: &WorldParams) -> [f64; 2] {
        [(self.p + wp.sensor_shift).clamp(-0.99, 0.99), self.cue]
    }

    fn active_goal(&self, wp: &WorldParams) -> f64 {
        if wp.cue_goal {
            wp.goal.abs() * self.cue
        } else {
            wp.goal
        }
    }

    fn step(&mut self, act: usize, wp: &WorldParams) -> ([f64; 2], f64) {
        let u = if act == 1 { 1.0 } else { -1.0 };
        let mut xi = wp.noise_uni * (2.0 * rng_f64(&mut self.rng) - 1.0);
        if rng_f64(&mut self.rng) < wp.kick_prob {
            xi += wp.kick_amp * rng_sign(&mut self.rng);
        }
        let drag = wp.nonlinear_drag * self.v * self.p * self.p;
        let nv = (wp.gamma_v * self.v - drag + wp.act_gain * wp.act_sign * u + xi).clamp(-1.2, 1.2);
        let np = (wp.gamma_p * self.p + 0.12 * nv).clamp(-0.95, 0.95);
        let g = self.active_goal(wp);
        let reward = (1.0 - 2.0 * (np - g).powi(2)).clamp(-1.5, 1.0);
        self.p = np;
        self.v = nv;
        self.cue_timer += 1;
        if self.cue_timer.is_multiple_of(32) {
            self.cue = rng_sign(&mut self.rng);
        }
        (self.obs(wp), reward)
    }

    fn oracle_action(&self, wp: &WorldParams, horizon: usize) -> usize {
        let n_plans = 1usize << horizon;
        let g = self.active_goal(wp);
        let mut best_a0 = 0usize;
        let mut best_ret = f64::NEG_INFINITY;
        for mask in 0..n_plans {
            let mut tp = self.p;
            let mut tv = self.v;
            let mut ret = 0.0;
            for k in 0..horizon {
                let a = (mask >> k) & 1;
                let u = if a == 1 { 1.0 } else { -1.0 };
                let drag = wp.nonlinear_drag * tv * tp * tp;
                tv = (wp.gamma_v * tv - drag + wp.act_gain * wp.act_sign * u).clamp(-1.2, 1.2);
                tp = (wp.gamma_p * tp + 0.12 * tv).clamp(-0.95, 0.95);
                ret += (1.0 - 2.0 * (tp - g).powi(2)).clamp(-1.5, 1.0);
            }
            if ret > best_ret {
                best_ret = ret;
                best_a0 = mask & 1;
            }
        }
        best_a0
    }
}

/// Model-based online planner strictly using the agent's own learned `RolloutView`
/// (`pred_reward` along imagined trajectories — zero oracle goal access).
fn plan_agent_action(
    ag: &UnifiedDynAgent,
    horizon: usize,
    eps: f64,
    pol_rng: &mut u64,
) -> (usize, f64) {
    let n_plans = 1usize << horizon;
    let mut best_a0 = 0usize;
    let mut best_ret = f64::NEG_INFINITY;
    let mut best_ret_0 = f64::NEG_INFINITY;
    let mut best_ret_1 = f64::NEG_INFINITY;
    for mask in 0..n_plans {
        let mut rv = ag.start_rollout_mode(RolloutMode::Auto);
        let mut ret = 0.0;
        for k in 0..horizon {
            let a = (mask >> k) & 1;
            let st = rv.step(a);
            ret += st.pred_reward.clamp(-2.0, 2.0);
        }
        let a0 = mask & 1;
        if a0 == 0 && ret > best_ret_0 {
            best_ret_0 = ret;
        }
        if a0 == 1 && ret > best_ret_1 {
            best_ret_1 = ret;
        }
        if ret > best_ret {
            best_ret = ret;
            best_a0 = a0;
        }
    }
    let tied = (best_ret_0 - best_ret_1).abs() <= 1e-12;
    if tied {
        let a = (rng_u64(pol_rng) & 1) as usize;
        return (a, 0.5);
    }
    let u = rng_f64(pol_rng);
    let act = if u < eps {
        (rng_u64(pol_rng) & 1) as usize
    } else {
        best_a0
    };
    let mu = if act == best_a0 {
        1.0 - 0.5 * eps
    } else {
        0.5 * eps
    };
    (act, mu)
}

/// Measure 3-step deterministic rollout physics MSE (zero noise) from current true state.
fn measure_physics_rollout_mse(
    ag: &UnifiedDynAgent,
    world: &EmbodiedWorld,
    wp: &WorldParams,
    horizon: usize,
) -> f64 {
    // Evaluate two contrasting open-loop plans: [0, 0, 0] and [1, 1, 1]
    let plans: [&[usize]; 2] = [&[0, 0, 0], &[1, 1, 1]];
    let mut se = 0.0;
    let mut n = 0.0;
    for plan in plans {
        let mut rv = ag.start_rollout_mode(RolloutMode::Auto);
        let mut tp = world.p;
        let mut tv = world.v;
        for &a in plan.iter().take(horizon) {
            let st = rv.step(a);
            let u = if a == 1 { 1.0 } else { -1.0 };
            let drag = wp.nonlinear_drag * tv * tp * tp;
            tv = (wp.gamma_v * tv - drag + wp.act_gain * wp.act_sign * u).clamp(-1.2, 1.2);
            tp = (wp.gamma_p * tp + 0.12 * tv).clamp(-0.95, 0.95);
            let true_p_obs = (tp + wp.sensor_shift).clamp(-0.99, 0.99);
            let pred_p_obs = st.pred_obs.as_ref().map_or(0.0, |v| v[0]);
            let d = pred_p_obs - true_p_obs;
            se += d * d;
            n += 1.0;
        }
    }
    if n > 0.0 { se / n } else { 0.0 }
}

// ============================================================================
// Lossless JSON Checkpoint Introspection & Surgical Fork Utilities
// (Strict ZERO-byte diff in crates/isla-core/)
// ============================================================================

fn lin_rls_eff_lambda(head: &Value) -> f64 {
    let beta = head["beta"].as_f64().unwrap_or(-4.5);
    (1.0 - beta.exp()).clamp(0.92, 0.9995)
}

fn inspect_plasticity_summary(ag: &UnifiedDynAgent) -> (f64, f64, f64) {
    let bytes = save_bytes(ag).expect("save_bytes");
    let v: Value = serde_json::from_slice(&bytes).expect("parse json");
    let adapt_rls = v["model"]["cfg"]["enable_adaptive_rls"]
        .as_bool()
        .unwrap_or(false);
    let fixed_lam = v["model"]["cfg"]["readout_lambda"]
        .as_f64()
        .unwrap_or(0.9992);
    let active_units: Vec<_> = ag.units().into_iter().filter(|u| u.c > 0.0).collect();
    let mean_alpha = if active_units.is_empty() {
        0.0
    } else {
        active_units.iter().map(|u| u.alpha).sum::<f64>() / (active_units.len() as f64)
    };
    if !adapt_rls {
        return (fixed_lam, fixed_lam, mean_alpha);
    }
    let r_heads = v["model"]["r_core"].as_array().expect("r_core");
    let mut r_lam_sum = 0.0;
    let mut r_cnt = 0.0;
    for h in r_heads {
        r_lam_sum += lin_rls_eff_lambda(h);
        r_cnt += 1.0;
    }
    let mut o_lam_sum = 0.0;
    let mut o_cnt = 0.0;
    if let Some(obs_acts) = v["model"]["obs_core"].as_array() {
        for act_row in obs_acts {
            if let Some(dims) = act_row.as_array() {
                for h in dims {
                    o_lam_sum += lin_rls_eff_lambda(h);
                    o_cnt += 1.0;
                }
            }
        }
    }
    (
        if r_cnt > 0.0 { r_lam_sum / r_cnt } else { 0.0 },
        if o_cnt > 0.0 { o_lam_sum / o_cnt } else { 0.0 },
        mean_alpha,
    )
}

fn reset_lin_rls_plasticity_only(head: &mut Value) {
    head["beta"] = json!(-4.5);
    if let Some(dim) = head["dim"].as_u64() {
        head["h"] = json!(vec![0.0f64; dim as usize]);
    }
}

fn reset_lin_rls_weights_keep_beta(head: &mut Value) {
    let dim = head["dim"].as_u64().unwrap_or(1) as usize;
    let ridge = head["ridge"].as_f64().unwrap_or(0.02);
    let mut p = vec![0.0f64; dim * dim];
    let diag = 1.0 / ridge.max(1e-6);
    for i in 0..dim {
        p[i * dim + i] = diag;
    }
    head["w"] = json!(vec![0.0f64; dim]);
    head["p"] = json!(p);
    head["h"] = json!(vec![0.0f64; dim]);
    head["e2_ema"] = json!(0.0);
    head["n"] = json!(0u64);
}

fn visit_all_lin_rls_mut<F: FnMut(&mut Value)>(model: &mut Value, mut f: F) {
    if let Some(arr) = model["r_core"].as_array_mut() {
        for h in arr {
            f(h);
        }
    }
    if let Some(arr) = model["u_core"].as_array_mut() {
        for h in arr {
            f(h);
        }
    }
    if model.get("v_state").is_some() {
        f(&mut model["v_state"]);
    }
    if model.get("v_bg").is_some() {
        f(&mut model["v_bg"]);
    }
    if let Some(acts) = model["obs_core"].as_array_mut() {
        for row in acts {
            if let Some(dims) = row.as_array_mut() {
                for h in dims {
                    f(h);
                }
            }
        }
    }
    if let Some(acts) = model["state_core"].as_array_mut() {
        for row in acts {
            if let Some(dims) = row.as_array_mut() {
                for h in dims {
                    f(h);
                }
            }
        }
    }
}

/// Fork 3: Preserve ALL learned structures, unit alphas, and RLS weights; reset ONLY readout
/// meta-plasticity (`beta = -4.5`, `h = 0`) across all heads (`r_core`, `obs_core`, `state_core`, ...).
fn fork_knowledge_only(ag: &UnifiedDynAgent) -> UnifiedDynAgent {
    let bytes = save_bytes(ag).expect("save");
    let mut v: Value = serde_json::from_slice(&bytes).expect("json");
    visit_all_lin_rls_mut(&mut v["model"], reset_lin_rls_plasticity_only);
    let out = serde_json::to_vec(&v).expect("encode");
    load_bytes(&out).expect("load_bytes KnowledgeOnly")
}

/// Fork 4a: Fresh empty-pool Newborn receiving ONLY the learned scalar `beta` values of `r_core`
/// and `obs_core` from `src` (strictly ZERO graph topology and ZERO learned weights).
fn fork_plasticity_only(src: &UnifiedDynAgent, fresh_cfg: UnifiedDynConfig) -> UnifiedDynAgent {
    let src_v: Value = serde_json::from_slice(&save_bytes(src).expect("save src")).expect("json");
    let fresh = UnifiedDynAgent::new(fresh_cfg);
    let mut dst_v: Value =
        serde_json::from_slice(&save_bytes(&fresh).expect("save fresh")).expect("json");
    if let (Some(sr), Some(dr)) = (
        src_v["model"]["r_core"].as_array(),
        dst_v["model"]["r_core"].as_array_mut(),
    ) {
        for (sh, dh) in sr.iter().zip(dr.iter_mut()) {
            dh["beta"] = sh["beta"].clone();
        }
    }
    if let (Some(so), Some(do_)) = (
        src_v["model"]["obs_core"].as_array(),
        dst_v["model"]["obs_core"].as_array_mut(),
    ) {
        for (srow, drow) in so.iter().zip(do_.iter_mut()) {
            if let (Some(sd), Some(dd)) = (srow.as_array(), drow.as_array_mut()) {
                for (sh, dh) in sd.iter().zip(dd.iter_mut()) {
                    dh["beta"] = sh["beta"].clone();
                }
            }
        }
    }
    let out = serde_json::to_vec(&dst_v).expect("encode");
    load_bytes(&out).expect("load_bytes PlasticityOnly")
}

/// Fork 4b: Preserve graph topology, unit alphas, and learned `beta`, but zero out all linear
/// readout weights `w`, covariances `p`, and baselines (isolates graph identity from weights).
fn fork_struct_no_weights(ag: &UnifiedDynAgent) -> UnifiedDynAgent {
    let bytes = save_bytes(ag).expect("save");
    let mut v: Value = serde_json::from_slice(&bytes).expect("json");
    visit_all_lin_rls_mut(&mut v["model"], reset_lin_rls_weights_keep_beta);
    if let Some(br) = v["model"]["base_r"].as_array_mut() {
        for x in br {
            *x = json!(0.0);
        }
    }
    if let Some(ob) = v["model"]["obs_base"].as_array_mut() {
        for row in ob {
            if let Some(dims) = row.as_array_mut() {
                for x in dims {
                    *x = json!(0.0);
                }
            }
        }
    }
    let out = serde_json::to_vec(&v).expect("encode");
    load_bytes(&out).expect("load_bytes StructNoW")
}

/// Fork 5a: Keep full model, preserve exact marginal multiset of `beta` across `r_core` and
/// `obs_core`, but randomly permute which head owns which `beta`.
fn fork_shuffled_beta(ag: &UnifiedDynAgent, rng: &mut u64) -> UnifiedDynAgent {
    let bytes = save_bytes(ag).expect("save");
    let mut v: Value = serde_json::from_slice(&bytes).expect("json");
    let mut betas: Vec<f64> = Vec::new();
    if let Some(arr) = v["model"]["r_core"].as_array() {
        for h in arr {
            betas.push(h["beta"].as_f64().unwrap_or(-4.5));
        }
    }
    if let Some(acts) = v["model"]["obs_core"].as_array() {
        for row in acts {
            if let Some(dims) = row.as_array() {
                for h in dims {
                    betas.push(h["beta"].as_f64().unwrap_or(-4.5));
                }
            }
        }
    }
    // Fisher-Yates shuffle + guaranteed cyclic shift so pairing actually changes
    let n = betas.len();
    for i in (1..n).rev() {
        let j = (rng_u64(rng) as usize) % (i + 1);
        betas.swap(i, j);
    }
    if n > 1 {
        betas.rotate_left(1);
    }
    let mut idx = 0usize;
    if let Some(arr) = v["model"]["r_core"].as_array_mut() {
        for h in arr {
            h["beta"] = json!(betas[idx]);
            idx += 1;
        }
    }
    if let Some(acts) = v["model"]["obs_core"].as_array_mut() {
        for row in acts {
            if let Some(dims) = row.as_array_mut() {
                for h in dims {
                    h["beta"] = json!(betas[idx]);
                    idx += 1;
                }
            }
        }
    }
    let out = serde_json::to_vec(&v).expect("encode");
    load_bytes(&out).expect("load_bytes ShuffledBeta")
}

/// Fork 5b: Cross-swap readout `beta` (all `r_core` & `obs_core` heads) from `beta_src` into `host`.
fn fork_cross_beta(host: &UnifiedDynAgent, beta_src: &UnifiedDynAgent) -> UnifiedDynAgent {
    let mut hv: Value =
        serde_json::from_slice(&save_bytes(host).expect("save host")).expect("json");
    let sv: Value = serde_json::from_slice(&save_bytes(beta_src).expect("save src")).expect("json");
    if let (Some(sr), Some(dr)) = (
        sv["model"]["r_core"].as_array(),
        hv["model"]["r_core"].as_array_mut(),
    ) {
        for (sh, dh) in sr.iter().zip(dr.iter_mut()) {
            dh["beta"] = sh["beta"].clone();
        }
    }
    if let (Some(so), Some(do_)) = (
        sv["model"]["obs_core"].as_array(),
        hv["model"]["obs_core"].as_array_mut(),
    ) {
        for (srow, drow) in so.iter().zip(do_.iter_mut()) {
            if let (Some(sd), Some(dd)) = (srow.as_array(), drow.as_array_mut()) {
                for (sh, dh) in sd.iter().zip(dd.iter_mut()) {
                    dh["beta"] = sh["beta"].clone();
                }
            }
        }
    }
    let out = serde_json::to_vec(&hv).expect("encode");
    load_bytes(&out).expect("load_bytes CrossBeta")
}

/// Compute structural depth of every living unit:
///   depth = 1 if j,k,l reference ONLY raw inputs/Const/PrevAct/Outcome (no Src::Unit);
///   depth = 1 + max(depth(parent)) for Src::Unit references (cycle-guarded).
#[allow(dead_code)]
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
    let mut new_w = Vec::with_capacity(new_dim);
    let mut new_h = Vec::with_capacity(new_dim);
    let mut new_cs = Vec::with_capacity(new_dim);
    let mut new_p = vec![0.0f64; new_dim * new_dim];
    for (ni, &oi) in keep_cols.iter().enumerate() {
        new_w.push(old_w.get(oi).copied().unwrap_or(0.0));
        new_h.push(old_h.get(oi).copied().unwrap_or(0.0));
        new_cs.push(old_cs.get(oi).copied().unwrap_or(1.0));
        for (nj, &oj) in keep_cols.iter().enumerate() {
            let pv = if oi < old_dim && oj < old_dim {
                old_p.get(oi * old_dim + oj).copied().unwrap_or(0.0)
            } else if ni == nj {
                1.0 / ridge.max(1e-6)
            } else {
                0.0
            };
            new_p[ni * new_dim + nj] = pv;
        }
    }
    head["dim"] = json!(new_dim);
    head["w"] = json!(new_w);
    head["h"] = json!(new_h);
    head["col_scale"] = json!(new_cs);
    head["p"] = json!(new_p);
}

fn shrink_proj_cov(pc: &mut Value, new_dim: usize) {
    let ridge = pc["ridge"].as_f64().unwrap_or(0.02);
    let mut p = vec![0.0f64; new_dim * new_dim];
    let diag = 1.0 / ridge.max(1e-6);
    for i in 0..new_dim {
        p[i * new_dim + i] = diag;
    }
    pc["dim"] = json!(new_dim);
    pc["p"] = json!(p);
}

/// Surgical pre-learning unit removal (removes `remove_ids` AND their downstream dependency cone,
/// mirroring `evict_cone`, cleanly shrinking `active_ids`, `bg_ids`, `r_core`, `obs_core`,
/// `state_core`, `phi_proj`, `q_proj`, `rt`, and accounting `pass_buf` into `evicted_pass_buf_total`).
fn remove_units_cone(ag: &UnifiedDynAgent, seed_remove: &[u64]) -> UnifiedDynAgent {
    let units_info = ag.units();
    let mut rem: Vec<u64> = seed_remove.to_vec();
    loop {
        let mut added = false;
        for u in &units_info {
            if rem.contains(&u.id) {
                continue;
            }
            let dep = [u.j.src, u.k.src, u.l.src]
                .iter()
                .any(|s| matches!(s, Src::Unit(pid) if rem.contains(pid)));
            if dep {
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

    let mut keep_active_cols = vec![0usize];
    let mut keep_active_pos = Vec::new();
    let mut new_active = Vec::new();
    for (idx, &aid) in old_active.iter().enumerate() {
        if !rem.contains(&aid) {
            keep_active_cols.push(1 + idx);
            keep_active_pos.push(idx);
            new_active.push(aid);
        }
    }
    let mut keep_ext_cols = vec![0usize];
    let mut new_ext = Vec::new();
    for (idx, &eid) in old_ext.iter().enumerate() {
        if !rem.contains(&eid) {
            keep_ext_cols.push(1 + idx);
            new_ext.push(eid);
        }
    }
    let mut keep_bg_cols = vec![0usize];
    let mut new_bg = Vec::new();
    for (idx, &bid) in old_bg.iter().enumerate() {
        if !rem.contains(&bid) {
            keep_bg_cols.push(1 + idx);
            new_bg.push(bid);
        }
    }

    // Account evicted pass_buf for energy ledger hygiene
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
        let new_q_len = 1 + new_ext.len();
        for u in units.iter_mut() {
            u["q_proj"] = json!(vec![0.0f64; new_q_len]);
            shrink_proj_cov(&mut u["phi_proj"], new_q_len);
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
            shrink_lin_rls(h, &keep_ext_cols);
        }
    }
    if let Some(arr) = v["model"]["u_core"].as_array_mut() {
        for h in arr {
            shrink_lin_rls(h, &keep_ext_cols);
        }
    }
    shrink_lin_rls(&mut v["model"]["v_state"], &keep_ext_cols);
    shrink_lin_rls(&mut v["model"]["v_bg"], &keep_bg_cols);
    if let Some(acts) = v["model"]["obs_core"].as_array_mut() {
        for row in acts {
            if let Some(dims) = row.as_array_mut() {
                for h in dims {
                    shrink_lin_rls(h, &keep_ext_cols);
                }
            }
        }
    }
    if let Some(acts) = v["model"]["state_core"].as_array_mut() {
        for row in acts {
            if let Some(dims) = row.as_array_mut() {
                let mut kept = Vec::with_capacity(keep_active_pos.len());
                for &pos in &keep_active_pos {
                    if let Some(mut h) = dims.get(pos).cloned() {
                        shrink_lin_rls(&mut h, &keep_active_cols);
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
            arr.retain(|ent| {
                ent.as_array()
                    .and_then(|p| p.first())
                    .and_then(|x| x.as_u64())
                    .is_none_or(|id| !rem.contains(&id))
            });
        }
    }
    if let Some(snaps) = v["rt"]["last_substep_states"].as_array_mut() {
        for snap in snaps {
            if let Some(arr) = snap.as_array_mut() {
                arr.retain(|ent| {
                    ent.as_array()
                        .and_then(|p| p.first())
                        .and_then(|x| x.as_u64())
                        .is_none_or(|id| !rem.contains(&id))
                });
            }
        }
    }
    let out = serde_json::to_vec(&v).expect("encode");
    load_bytes(&out).expect("load_bytes remove_units_cone")
}

fn make_embodied_cfg(seed: u64, adapt_rls: bool, adapt_alpha: bool) -> UnifiedDynConfig {
    let mut cfg = UnifiedDynConfig::new(2, 2, seed);
    cfg.substeps = 2;
    cfg.max_units = 24;
    cfg.max_active_units = 6;
    cfg.predict_obs = true;
    cfg.enable_gating = true;
    cfg.enable_adaptive_rls = adapt_rls;
    cfg.enable_adaptive_alpha = adapt_alpha;
    cfg
}

// ============================================================================
// Self-check: Verify JSON Checkpoint Surgery Integrity (Zero Core Edits)
// ============================================================================

#[test]
fn s133_0_checkpoint_surgery_roundtrip_check() {
    let cfg = make_embodied_cfg(793_000, true, true);
    let mut ag = UnifiedDynAgent::new(cfg.clone());
    let mut w = EmbodiedWorld::new(793_000);
    let wp = WorldParams::base();
    let mut prng = 793_000u64 ^ 0x1337;
    ag.step_observe(&w.obs(&wp), None);
    for _ in 0..1024 {
        let (a, mu) = plan_agent_action(&ag, 3, 0.20, &mut prng);
        let (no, r) = w.step(a, &wp);
        ag.step_transition_with_prob(a, Some(mu), r, &no, false, true);
    }

    // 1. KnowledgeOnly preserves exact immediate prediction while resetting beta -> -4.5
    let ko = fork_knowledge_only(&ag);
    let s0 = ag.rollout_plan_mode(&[0, 1], RolloutMode::Auto);
    let s1 = ko.rollout_plan_mode(&[0, 1], RolloutMode::Auto);
    assert!((s0[0].pred_reward - s1[0].pred_reward).abs() < 1e-12);
    assert!((s0[1].pred_reward - s1[1].pred_reward).abs() < 1e-12);
    let (r_lam_ko, o_lam_ko, _) = inspect_plasticity_summary(&ko);
    let default_lam = (1.0 - (-4.5f64).exp()).clamp(0.92, 0.9995);
    assert!((r_lam_ko - default_lam).abs() < 1e-12);
    assert!((o_lam_ko - default_lam).abs() < 1e-12);

    // 2. PlasticityOnly has zero units and matches source betas exactly
    let po = fork_plasticity_only(&ag, cfg.clone());
    assert_eq!(po.units().len(), 0);
    let (r_lam_src, o_lam_src, _) = inspect_plasticity_summary(&ag);
    let (r_lam_po, o_lam_po, _) = inspect_plasticity_summary(&po);
    assert!((r_lam_src - r_lam_po).abs() < 1e-12);
    assert!((o_lam_src - o_lam_po).abs() < 1e-12);

    // 3. StructNoW, ShuffledBeta, CrossBeta, remove_units_cone all deserialize and step cleanly
    let mut snw = fork_struct_no_weights(&ag);
    let mut sb = fork_shuffled_beta(&ag, &mut prng);
    let mut cb = fork_cross_beta(&ag, &ko);
    let first_id = ag.units().first().map(|u| u.id).unwrap_or(1);
    let mut pru = remove_units_cone(&ag, &[first_id]);
    let obs = w.obs(&wp);
    for x in [&mut snw, &mut sb, &mut cb, &mut pru] {
        x.step_observe(&obs, None);
        x.step_transition_with_prob(0, Some(0.5), 0.5, &obs, false, true);
        assert!(x.conservation_error().is_finite());
        assert!(x.conservation_error() < 1e-9);
    }
    println!(
        "s133_0_checkpoint_surgery_roundtrip_check PASS (src r_lam={r_lam_src:.5}, o_lam={o_lam_src:.5}, units={})",
        ag.units().len()
    );
}

// ============================================================================
// Experiment 1: Long-Life Multi-Root-Cause Continuous Embodied Observatory
// ============================================================================

#[derive(Clone, Default)]
struct PhaseMetrics {
    early_r: f64,
    late_r: f64,
    all_r: f64,
    oracle_r: f64,
    rand_r: f64,
    early_obs_mse: f64,
    late_obs_mse: f64,
    late_roll3_mse: f64,
    late_r_mse: f64,
    end_active: f64,
    end_units: f64,
    muts_in_phase: f64,
    evicts_in_phase: f64,
    end_r_lam: f64,
    end_o_lam: f64,
    end_alpha: f64,
    cue_active_hit: usize,
    n_seeds: usize,
}

fn run_embodied_phase(
    ag: &mut UnifiedDynAgent,
    world: &mut EmbodiedWorld,
    oracle_world: &mut EmbodiedWorld,
    rand_world: &mut EmbodiedWorld,
    wp: &WorldParams,
    steps: usize,
    pol_rng: &mut u64,
    rand_rng: &mut u64,
) -> PhaseMetrics {
    const H: usize = 3;
    const EPS: f64 = 0.15;
    let early_len = 512usize.min(steps);
    let late_start = steps.saturating_sub(1024);

    let st_before = ag.stats();
    let mut m = PhaseMetrics {
        n_seeds: 1,
        ..Default::default()
    };
    let mut late_roll_n = 0.0f64;

    for t in 0..steps {
        let (a, mu) = plan_agent_action(ag, H, EPS, pol_rng);
        let pred_obs0 = ag.query_next_obs(a).map_or(0.0, |v| v[0]);
        let pred_r = ag.query_reward(a);

        // Step agent world
        let (no, r) = world.step(a, wp);
        let e_obs = (pred_obs0 - no[0]).powi(2);
        let e_r = (pred_r - r).powi(2);

        // Matched oracle & random worlds (independent copies experiencing identical phase)
        let oa = oracle_world.oracle_action(wp, H);
        let (_, or_r) = oracle_world.step(oa, wp);
        let ra = (rng_u64(rand_rng) & 1) as usize;
        let (_, rr_r) = rand_world.step(ra, wp);

        m.all_r += r;
        m.oracle_r += or_r;
        m.rand_r += rr_r;
        if t < early_len {
            m.early_r += r;
            m.early_obs_mse += e_obs;
        }
        if t >= late_start {
            m.late_r += r;
            m.late_obs_mse += e_obs;
            m.late_r_mse += e_r;
        }

        ag.step_transition_with_prob(a, Some(mu), r, &no, false, true);

        if t >= late_start && t % 16 == 0 {
            m.late_roll3_mse += measure_physics_rollout_mse(ag, world, wp, 3);
            late_roll_n += 1.0;
        }
    }

    let st_after = ag.stats();
    let (r_lam, o_lam, mean_a) = inspect_plasticity_summary(ag);
    let late_len = (steps - late_start).max(1) as f64;
    m.early_r /= early_len.max(1) as f64;
    m.early_obs_mse /= early_len.max(1) as f64;
    m.late_r /= late_len;
    m.late_obs_mse /= late_len;
    m.late_r_mse /= late_len;
    m.late_roll3_mse /= late_roll_n.max(1.0);
    m.all_r /= steps.max(1) as f64;
    m.oracle_r /= steps.max(1) as f64;
    m.rand_r /= steps.max(1) as f64;
    m.end_active = st_after.active_unit_count as f64;
    m.end_units = st_after.unit_count as f64;
    m.muts_in_phase = (st_after.mutations_total - st_before.mutations_total) as f64;
    m.evicts_in_phase = (st_after.evictions_total - st_before.evictions_total) as f64;
    m.end_r_lam = r_lam;
    m.end_o_lam = o_lam;
    m.end_alpha = mean_a;

    // Check if any active unit (or ancestor of an active unit) reads Obs(1) (the cue channel)
    let units = ag.units();
    let mut active_set: Vec<u64> = units.iter().filter(|u| u.c > 0.0).map(|u| u.id).collect();
    let mut expanded = true;
    while expanded {
        expanded = false;
        for u in &units {
            if active_set.contains(&u.id) {
                for src in [u.j.src, u.k.src, u.l.src] {
                    if let Src::Unit(pid) = src
                        && !active_set.contains(&pid)
                    {
                        active_set.push(pid);
                        expanded = true;
                    }
                }
            }
        }
    }
    let touches_cue = units.iter().any(|u| {
        active_set.contains(&u.id)
            && [u.j.src, u.k.src, u.l.src]
                .iter()
                .any(|s| matches!(s, Src::Obs(1)))
    });
    m.cue_active_hit = usize::from(touches_cue);
    m
}

fn accum_phase(acc: &mut PhaseMetrics, x: &PhaseMetrics) {
    acc.early_r += x.early_r;
    acc.late_r += x.late_r;
    acc.all_r += x.all_r;
    acc.oracle_r += x.oracle_r;
    acc.rand_r += x.rand_r;
    acc.early_obs_mse += x.early_obs_mse;
    acc.late_obs_mse += x.late_obs_mse;
    acc.late_roll3_mse += x.late_roll3_mse;
    acc.late_r_mse += x.late_r_mse;
    acc.end_active += x.end_active;
    acc.end_units += x.end_units;
    acc.muts_in_phase += x.muts_in_phase;
    acc.evicts_in_phase += x.evicts_in_phase;
    acc.end_r_lam += x.end_r_lam;
    acc.end_o_lam += x.end_o_lam;
    acc.end_alpha += x.end_alpha;
    acc.cue_active_hit += x.cue_active_hit;
    acc.n_seeds += x.n_seeds;
}

#[test]
fn s133_exp1_long_life_six_causes() {
    const N_SEEDS: usize = 16;
    const BASE_SEED: u64 = 793_000;

    let configs = [
        ("Default    ", false, false),
        ("AdaptRLS   ", true, false),
        ("AdaptAlpha ", false, true),
        ("AdaptBoth  ", true, true),
    ];

    // ------------------------------------------------------------------------
    // 1A: Fixed 8-phase continuous life (32,768 steps, ZERO resets/notices)
    //     covering all 6 distinct root causes sharing similar surface failure.
    // ------------------------------------------------------------------------
    let mut wp_goal = WorldParams::base();
    wp_goal.goal = -0.40;

    let mut wp_tflip_on = wp_goal;
    wp_tflip_on.act_sign = -1.0;

    let mut wp_pflip = wp_goal;
    wp_pflip.act_sign = -1.0;

    let mut wp_sensor = wp_pflip;
    wp_sensor.sensor_shift = 0.25;

    let mut wp_noise = wp_sensor;
    wp_noise.noise_uni = 0.12;
    wp_noise.kick_prob = 0.25;
    wp_noise.kick_amp = 0.45;

    let mut wp_cue = WorldParams::base();
    wp_cue.cue_goal = true;

    let schedule: [(&str, WorldParams, usize); 9] = [
        ("P0:BaseA     ", WorldParams::base(), 4096),
        ("P1:GoalShift ", wp_goal, 4096),
        ("P2a:TempFlip ", wp_tflip_on, 512),
        ("P2b:TempRecov", wp_goal, 3584),
        ("P3:PermFlip  ", wp_pflip, 4096),
        ("P4:SensShift ", wp_sensor, 4096),
        ("P5:ExogNoise ", wp_noise, 4096),
        ("P6:CueWake   ", wp_cue, 4096),
        ("P7:ReturnA   ", WorldParams::base(), 4096),
    ];

    println!("\n================================================================================");
    println!("EXP 1A: Fixed Long-Life Continuous World (32,768 steps, N={N_SEEDS} dev seeds)");
    println!("        Zero resets, zero phase notices, online RolloutView(H=3) control");
    println!("================================================================================");

    for (cname, arls, aalpha) in configs {
        let mut agg: Vec<PhaseMetrics> = (0..schedule.len())
            .map(|_| PhaseMetrics::default())
            .collect();
        let mut max_cons = 0.0f64;

        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + s as u64;
            let cfg = make_embodied_cfg(seed, arls, aalpha);
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut w = EmbodiedWorld::new(seed);
            let mut ow = EmbodiedWorld::new(seed);
            let mut rw = EmbodiedWorld::new(seed);
            let mut prng = seed * 31337 + 11;
            let mut rrng = seed * 19937 + 29;
            ag.step_observe(&w.obs(&schedule[0].1), None);

            let mut pms = Vec::with_capacity(schedule.len());
            for (_, wp, steps) in &schedule {
                pms.push(run_embodied_phase(
                    &mut ag, &mut w, &mut ow, &mut rw, wp, *steps, &mut prng, &mut rrng,
                ));
            }
            (pms, ag.conservation_error())
        });
        for (pms, cons) in rows {
            for (pi, pm) in pms.iter().enumerate() {
                accum_phase(&mut agg[pi], pm);
            }
            max_cons = max_cons.max(cons);
        }

        let n = N_SEEDS as f64;
        let mean_all_r = agg.iter().map(|m| m.all_r / n).sum::<f64>() / (schedule.len() as f64);
        let mean_orc_r = agg.iter().map(|m| m.oracle_r / n).sum::<f64>() / (schedule.len() as f64);
        let mean_rnd_r = agg.iter().map(|m| m.rand_r / n).sum::<f64>() / (schedule.len() as f64);
        println!(
            "\n--- Config: {cname} | LifeAvg r={mean_all_r:.4} (Oracle={mean_orc_r:.4}, Rand={mean_rnd_r:.4}) | max_cons={max_cons:.2e} ---"
        );
        println!(
            "{:<14} {:>7} {:>7} {:>7} {:>7} | {:>8} {:>8} {:>7} | {:>4} {:>5} {:>5} | {:>6} {:>6} {:>5} {:>4}",
            "Phase",
            "EarlyR",
            "LateR",
            "OrclR",
            "RandR",
            "L_ObsMSE",
            "L_Rol3M",
            "L_RMse",
            "Act",
            "Muts",
            "Evic",
            "r_lam",
            "o_lam",
            "alpha",
            "Cue"
        );
        for (pi, (pname, _, _)) in schedule.iter().enumerate() {
            let m = &agg[pi];
            println!(
                "{:<14} {:>7.4} {:>7.4} {:>7.4} {:>7.4} | {:>8.5} {:>8.5} {:>7.4} | {:>4.2} {:>5.1} {:>5.1} | {:>6.4} {:>6.4} {:>5.3} {:>2}/{:<2}",
                pname,
                m.early_r / n,
                m.late_r / n,
                m.oracle_r / n,
                m.rand_r / n,
                m.late_obs_mse / n,
                m.late_roll3_mse / n,
                m.late_r_mse / n,
                m.end_active / n,
                m.muts_in_phase / n,
                m.evicts_in_phase / n,
                m.end_r_lam / n,
                m.end_o_lam / n,
                m.end_alpha / n,
                m.cue_active_hit,
                N_SEEDS
            );
        }
    }

    // ------------------------------------------------------------------------
    // 1B: Randomized-order, randomized-duration, randomized-parameter continuous lives
    //     (checks generalization beyond any fixed curriculum)
    // ------------------------------------------------------------------------
    println!("\n================================================================================");
    println!("EXP 1B: Randomized Continuous Lives (Order/Duration/Params per seed, N={N_SEEDS})");
    println!("================================================================================");
    println!(
        "{:<12} | {:>8} {:>8} {:>8} | {:>8} {:>8} {:>8} | {:>5} {:>6} {:>6} | {:>8}",
        "Config",
        "LifeR",
        "OracleR",
        "RandR",
        "RelGain",
        "ObsMSE",
        "Roll3M",
        "Act",
        "r_lam",
        "o_lam",
        "CueHit"
    );

    for (cname, arls, aalpha) in configs {
        let mut life_r = 0.0;
        let mut orc_r = 0.0;
        let mut rnd_r = 0.0;
        let mut obs_mse = 0.0;
        let mut roll3 = 0.0;
        let mut end_act = 0.0;
        let mut end_rl = 0.0;
        let mut end_ol = 0.0;
        let mut cue_hits = 0usize;

        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + 50 + s as u64;
            let mut trng = seed * 99991 + 7;
            let base_gv = 0.80 + 0.08 * rng_f64(&mut trng);
            let base_goal = (0.32 + 0.16 * rng_f64(&mut trng)) * rng_sign(&mut trng);
            let base_shift = (0.18 + 0.14 * rng_f64(&mut trng)) * rng_sign(&mut trng);

            let mut base_wp = WorldParams::base();
            base_wp.gamma_v = base_gv;
            base_wp.goal = base_goal;

            let mut order = [0usize, 1, 2, 3, 4, 5];
            for i in (1..order.len()).rev() {
                let j = (rng_u64(&mut trng) as usize) % (i + 1);
                order.swap(i, j);
            }

            let cfg = make_embodied_cfg(seed, arls, aalpha);
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut w = EmbodiedWorld::new(seed);
            let mut ow = EmbodiedWorld::new(seed);
            let mut rw = EmbodiedWorld::new(seed);
            let mut prng = seed * 31337 + 19;
            let mut rrng = seed * 19937 + 41;
            ag.step_observe(&w.obs(&base_wp), None);

            // Start with randomized base warm-up (2048..4096 steps)
            let warm_len = 2048 + ((rng_u64(&mut trng) as usize) % 2049);
            let mut cur_wp = base_wp;
            let mut total_steps = 0.0;
            let mut s_r = 0.0;
            let mut s_or = 0.0;
            let mut s_rr = 0.0;
            let mut s_om = 0.0;
            let mut s_r3 = 0.0;
            let mut n_ph = 0.0;

            let pm0 = run_embodied_phase(
                &mut ag, &mut w, &mut ow, &mut rw, &cur_wp, warm_len, &mut prng, &mut rrng,
            );
            s_r += pm0.all_r * (warm_len as f64);
            s_or += pm0.oracle_r * (warm_len as f64);
            s_rr += pm0.rand_r * (warm_len as f64);
            s_om += pm0.late_obs_mse;
            s_r3 += pm0.late_roll3_mse;
            total_steps += warm_len as f64;
            n_ph += 1.0;

            let mut seed_cue_hit = 0usize;
            for &kind in &order {
                let dur = 2048 + ((rng_u64(&mut trng) as usize) % 3073);
                match kind {
                    0 => {
                        // GoalShift
                        cur_wp.cue_goal = false;
                        cur_wp.goal = -cur_wp.goal;
                    }
                    1 => {
                        // TempFlip (short burst 384..640 then restore)
                        let burst = 384 + ((rng_u64(&mut trng) as usize) % 257);
                        let mut flip_wp = cur_wp;
                        flip_wp.act_sign = -cur_wp.act_sign;
                        let pmb = run_embodied_phase(
                            &mut ag, &mut w, &mut ow, &mut rw, &flip_wp, burst, &mut prng,
                            &mut rrng,
                        );
                        s_r += pmb.all_r * (burst as f64);
                        s_or += pmb.oracle_r * (burst as f64);
                        s_rr += pmb.rand_r * (burst as f64);
                        total_steps += burst as f64;
                    }
                    2 => {
                        // PermFlip
                        cur_wp.act_sign = -cur_wp.act_sign;
                    }
                    3 => {
                        // SensorShift
                        cur_wp.sensor_shift = if cur_wp.sensor_shift.abs() < 0.01 {
                            base_shift
                        } else {
                            0.0
                        };
                    }
                    4 => {
                        // ExogNoise burst for this phase
                        let mut nwp = cur_wp;
                        nwp.noise_uni = 0.12;
                        nwp.kick_prob = 0.25;
                        nwp.kick_amp = 0.45;
                        let pmn = run_embodied_phase(
                            &mut ag, &mut w, &mut ow, &mut rw, &nwp, dur, &mut prng, &mut rrng,
                        );
                        s_r += pmn.all_r * (dur as f64);
                        s_or += pmn.oracle_r * (dur as f64);
                        s_rr += pmn.rand_r * (dur as f64);
                        s_om += pmn.late_obs_mse;
                        s_r3 += pmn.late_roll3_mse;
                        total_steps += dur as f64;
                        n_ph += 1.0;
                        continue;
                    }
                    _ => {
                        // CueWake
                        cur_wp.cue_goal = true;
                        cur_wp.sensor_shift = 0.0;
                    }
                }
                let pm = run_embodied_phase(
                    &mut ag, &mut w, &mut ow, &mut rw, &cur_wp, dur, &mut prng, &mut rrng,
                );
                if kind == 5 {
                    seed_cue_hit = pm.cue_active_hit;
                }
                s_r += pm.all_r * (dur as f64);
                s_or += pm.oracle_r * (dur as f64);
                s_rr += pm.rand_r * (dur as f64);
                s_om += pm.late_obs_mse;
                s_r3 += pm.late_roll3_mse;
                total_steps += dur as f64;
                n_ph += 1.0;
            }
            let (rl, ol, _) = inspect_plasticity_summary(&ag);
            (
                s_r / total_steps,
                s_or / total_steps,
                s_rr / total_steps,
                s_om / n_ph,
                s_r3 / n_ph,
                ag.stats().active_unit_count as f64,
                rl,
                ol,
                seed_cue_hit,
            )
        });
        for (lr_s, or_s, rr_s, om_s, r3_s, act_s, rl, ol, cue_h) in rows {
            life_r += lr_s;
            orc_r += or_s;
            rnd_r += rr_s;
            obs_mse += om_s;
            roll3 += r3_s;
            end_act += act_s;
            end_rl += rl;
            end_ol += ol;
            cue_hits += cue_h;
        }
        let n = N_SEEDS as f64;
        let lr = life_r / n;
        let or = orc_r / n;
        let rr = rnd_r / n;
        let rel = (lr - rr) / (or - rr).max(1e-6);
        println!(
            "{:<12} | {:>8.4} {:>8.4} {:>8.4} | {:>7.1}% {:>8.5} {:>8.5} | {:>5.2} {:>6.4} {:>6.4} | {:>2}/{:<2}",
            cname,
            lr,
            or,
            rr,
            100.0 * rel,
            obs_mse / n,
            roll3 / n,
            end_act / n,
            end_rl / n,
            end_ol / n,
            cue_hits,
            N_SEEDS
        );
    }
}

// ============================================================================
// Experiment 2: Equal-Age Spiral Accumulation + Contrasting Futures + 5-Way Fork
// ============================================================================

#[derive(Clone, Default)]
struct FutureEval {
    early_r: f64,
    all_r: f64,
    late_r: f64,
    obs_mse: f64,
}

fn eval_future_stab(ag_in: &UnifiedDynAgent, seed: u64, steps: usize) -> FutureEval {
    let mut ag = ag_in.clone();
    let mut w = EmbodiedWorld::new(seed ^ 0x57a8_0001);
    let mut wp = WorldParams::base();
    wp.goal = 0.25; // unseen novel goal
    wp.noise_uni = 0.12;
    wp.kick_prob = 0.25;
    wp.kick_amp = 0.45;
    let mut prng = seed * 41111 + 3;
    ag.step_observe(&w.obs(&wp), None);
    let early_len = 512usize.min(steps);
    let late_start = steps.saturating_sub(1024);
    let mut ev = FutureEval::default();
    for t in 0..steps {
        let (a, mu) = plan_agent_action(&ag, 3, 0.15, &mut prng);
        let pred_p = ag.query_next_obs(a).map_or(0.0, |v| v[0]);
        let (no, r) = w.step(a, &wp);
        ev.all_r += r;
        ev.obs_mse += (pred_p - no[0]).powi(2);
        if t < early_len {
            ev.early_r += r;
        }
        if t >= late_start {
            ev.late_r += r;
        }
        ag.step_transition_with_prob(a, Some(mu), r, &no, false, true);
    }
    ev.early_r /= early_len as f64;
    ev.all_r /= steps as f64;
    ev.late_r /= (steps - late_start).max(1) as f64;
    ev.obs_mse /= steps as f64;
    ev
}

fn eval_future_plast(ag_in: &UnifiedDynAgent, seed: u64, steps: usize) -> FutureEval {
    let mut ag = ag_in.clone();
    let mut w = EmbodiedWorld::new(seed ^ 0x91a5_0002);
    let mut wp = WorldParams::base();
    let mut prng = seed * 42221 + 5;
    ag.step_observe(&w.obs(&wp), None);
    let early_len = 512usize.min(steps);
    let late_start = steps.saturating_sub(1024);
    let mut ev = FutureEval::default();
    for t in 0..steps {
        // Flip BOTH action sign and goal every 512 steps (rewards fast re-adaptation!)
        let blk = t / 512;
        wp.act_sign = if blk % 2 == 0 { -1.0 } else { 1.0 };
        wp.goal = if (blk / 2) % 2 == 0 { -0.40 } else { 0.40 };
        let (a, mu) = plan_agent_action(&ag, 3, 0.15, &mut prng);
        let pred_p = ag.query_next_obs(a).map_or(0.0, |v| v[0]);
        let (no, r) = w.step(a, &wp);
        ev.all_r += r;
        ev.obs_mse += (pred_p - no[0]).powi(2);
        if t < early_len {
            ev.early_r += r;
        }
        if t >= late_start {
            ev.late_r += r;
        }
        ag.step_transition_with_prob(a, Some(mu), r, &no, false, true);
    }
    ev.early_r /= early_len as f64;
    ev.all_r /= steps as f64;
    ev.late_r /= (steps - late_start).max(1) as f64;
    ev.obs_mse /= steps as f64;
    ev
}

#[test]
fn s133_exp2_equal_age_spiral_and_forks() {
    const N_SEEDS: usize = 16;
    const BASE_SEED: u64 = 793_100;
    const PHASE_LEN: usize = 4096;
    const FUT_LEN: usize = 4096;

    let wp_a = WorldParams::base();
    let mut wp_b = WorldParams::base();
    wp_b.act_sign = -1.0;
    wp_b.goal = -0.40;
    let mut wp_c = WorldParams::base();
    wp_c.sensor_shift = 0.20;
    wp_c.cue_goal = true;

    println!("\n================================================================================");
    println!(
        "EXP 2: Equal-Age Spiral Accumulation (H1: A->B->C->A vs H2: A->A->A->A, 16,384 steps)"
    );
    println!("       Contrasting Futures D'_stab vs D'_plast + 5-Way JSON Checkpoint Forks");
    println!("================================================================================");

    for (cname, arls, aalpha) in [("Default  ", false, false), ("AdaptBoth", true, true)] {
        let mut h1_first_a_early = 0.0;
        let mut h1_ret_a_early = 0.0;
        let mut h1_ret_a_all = 0.0;
        let mut h2_last_a_all = 0.0;
        let mut h1_pl = (0.0, 0.0, 0.0, 0.0, 0.0);
        let mut h2_pl = (0.0, 0.0, 0.0, 0.0, 0.0);

        let fork_names = [
            "Newborn      ",
            "H1:Full      ",
            "H2:Full      ",
            "H1:KnowOnly  ",
            "H2:KnowOnly  ",
            "H1:PlastOnly ",
            "H2:PlastOnly ",
            "H1:StructNoW ",
            "H2:StructNoW ",
            "H1:ShufBeta  ",
            "H2:ShufBeta  ",
            "H1_k+H2_beta ",
            "H2_k+H1_beta ",
        ];
        let mut stab_acc: Vec<FutureEval> = vec![FutureEval::default(); fork_names.len()];
        let mut plast_acc: Vec<FutureEval> = vec![FutureEval::default(); fork_names.len()];
        let mut h1_beats_h2_stab = 0usize;
        let mut h1_beats_h2_plast = 0usize;
        let mut h1_ret_beats_first = 0usize;

        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + s as u64;
            let cfg = make_embodied_cfg(seed, arls, aalpha);

            // Run H1: A -> B -> C -> A
            let mut h1 = UnifiedDynAgent::new(cfg.clone());
            let mut w1 = EmbodiedWorld::new(seed);
            let mut ow1 = EmbodiedWorld::new(seed);
            let mut rw1 = EmbodiedWorld::new(seed);
            let mut p1 = seed * 51113 + 7;
            let mut r1 = seed * 61113 + 9;
            h1.step_observe(&w1.obs(&wp_a), None);
            let m_a1 = run_embodied_phase(
                &mut h1, &mut w1, &mut ow1, &mut rw1, &wp_a, PHASE_LEN, &mut p1, &mut r1,
            );
            let _ = run_embodied_phase(
                &mut h1, &mut w1, &mut ow1, &mut rw1, &wp_b, PHASE_LEN, &mut p1, &mut r1,
            );
            let _ = run_embodied_phase(
                &mut h1, &mut w1, &mut ow1, &mut rw1, &wp_c, PHASE_LEN, &mut p1, &mut r1,
            );
            let m_a2 = run_embodied_phase(
                &mut h1, &mut w1, &mut ow1, &mut rw1, &wp_a, PHASE_LEN, &mut p1, &mut r1,
            );

            // Run H2: A -> A -> A -> A (identical total age & compute!)
            let mut h2 = UnifiedDynAgent::new(cfg.clone());
            let mut w2 = EmbodiedWorld::new(seed);
            let mut ow2 = EmbodiedWorld::new(seed);
            let mut rw2 = EmbodiedWorld::new(seed);
            let mut p2 = seed * 51113 + 7;
            let mut r2 = seed * 61113 + 9;
            h2.step_observe(&w2.obs(&wp_a), None);
            let mut m_h2_last = PhaseMetrics::default();
            for _ in 0..4 {
                m_h2_last = run_embodied_phase(
                    &mut h2, &mut w2, &mut ow2, &mut rw2, &wp_a, PHASE_LEN, &mut p2, &mut r2,
                );
            }

            let (rl1, ol1, a1) = inspect_plasticity_summary(&h1);
            let st1 = h1.stats();
            let h1_p = (
                rl1,
                ol1,
                a1,
                st1.active_unit_count as f64,
                st1.proven_dormant_count as f64,
            );
            let (rl2, ol2, a2) = inspect_plasticity_summary(&h2);
            let st2 = h2.stats();
            let h2_p = (
                rl2,
                ol2,
                a2,
                st2.active_unit_count as f64,
                st2.proven_dormant_count as f64,
            );

            // Build all 13 checkpoint forks at step 16,384
            let mut srng = seed * 77773 + 13;
            let forks = [
                UnifiedDynAgent::new(cfg.clone()),
                h1.clone(),
                h2.clone(),
                fork_knowledge_only(&h1),
                fork_knowledge_only(&h2),
                fork_plasticity_only(&h1, cfg.clone()),
                fork_plasticity_only(&h2, cfg.clone()),
                fork_struct_no_weights(&h1),
                fork_struct_no_weights(&h2),
                fork_shuffled_beta(&h1, &mut srng),
                fork_shuffled_beta(&h2, &mut srng),
                fork_cross_beta(&h1, &h2),
                fork_cross_beta(&h2, &h1),
            ];
            let mut s_ev = Vec::with_capacity(forks.len());
            let mut p_ev = Vec::with_capacity(forks.len());
            for fk in &forks {
                s_ev.push(eval_future_stab(fk, seed, FUT_LEN));
                p_ev.push(eval_future_plast(fk, seed, FUT_LEN));
            }
            (
                m_a1.early_r,
                m_a2.early_r,
                m_a2.all_r,
                m_h2_last.all_r,
                h1_p,
                h2_p,
                s_ev,
                p_ev,
            )
        });
        for (a1_early, a2_early, a2_all, h2_all, h1_p, h2_p, s_ev, p_ev) in rows {
            h1_first_a_early += a1_early;
            h1_ret_a_early += a2_early;
            h1_ret_a_all += a2_all;
            if a2_early > a1_early {
                h1_ret_beats_first += 1;
            }
            h2_last_a_all += h2_all;
            h1_pl.0 += h1_p.0;
            h1_pl.1 += h1_p.1;
            h1_pl.2 += h1_p.2;
            h1_pl.3 += h1_p.3;
            h1_pl.4 += h1_p.4;
            h2_pl.0 += h2_p.0;
            h2_pl.1 += h2_p.1;
            h2_pl.2 += h2_p.2;
            h2_pl.3 += h2_p.3;
            h2_pl.4 += h2_p.4;
            for (fi, (es, ep)) in s_ev.iter().zip(p_ev.iter()).enumerate() {
                stab_acc[fi].early_r += es.early_r;
                stab_acc[fi].all_r += es.all_r;
                stab_acc[fi].late_r += es.late_r;
                stab_acc[fi].obs_mse += es.obs_mse;
                plast_acc[fi].early_r += ep.early_r;
                plast_acc[fi].all_r += ep.all_r;
                plast_acc[fi].late_r += ep.late_r;
                plast_acc[fi].obs_mse += ep.obs_mse;
            }
            if s_ev[1].all_r > s_ev[2].all_r {
                h1_beats_h2_stab += 1;
            }
            if p_ev[1].all_r > p_ev[2].all_r {
                h1_beats_h2_plast += 1;
            }
        }

        let n = N_SEEDS as f64;
        println!("\n--- Config: {cname} ---");
        println!(
            "  H1 First-A early512={:.4} vs Return-A early512={:.4} (Return>First: {h1_ret_beats_first}/{N_SEEDS}) | Return-A all={:.4} vs H2 4th-A all={:.4}",
            h1_first_a_early / n,
            h1_ret_a_early / n,
            h1_ret_a_all / n,
            h2_last_a_all / n
        );
        println!(
            "  End-of-Pre State | H1: r_lam={:.4} o_lam={:.4} alpha={:.3} act={:.2} dorm={:.2}",
            h1_pl.0 / n,
            h1_pl.1 / n,
            h1_pl.2 / n,
            h1_pl.3 / n,
            h1_pl.4 / n
        );
        println!(
            "                   | H2: r_lam={:.4} o_lam={:.4} alpha={:.3} act={:.2} dorm={:.2}",
            h2_pl.0 / n,
            h2_pl.1 / n,
            h2_pl.2 / n,
            h2_pl.3 / n,
            h2_pl.4 / n
        );
        println!(
            "  Head-to-Head Full: H1 > H2 on D'_stab = {h1_beats_h2_stab}/{N_SEEDS} | H1 > H2 on D'_plast = {h1_beats_h2_plast}/{N_SEEDS}"
        );
        println!(
            "  {:<14} | {:>7} {:>7} {:>7} {:>8} | {:>7} {:>7} {:>7} {:>8}",
            "Fork", "StabE", "StabAll", "StabL", "StabObs", "PlstE", "PlstAll", "PlstL", "PlstObs"
        );
        for (fi, fname) in fork_names.iter().enumerate() {
            let s = &stab_acc[fi];
            let p = &plast_acc[fi];
            println!(
                "  {:<14} | {:>7.4} {:>7.4} {:>7.4} {:>8.5} | {:>7.4} {:>7.4} {:>7.4} {:>8.5}",
                fname,
                s.early_r / n,
                s.all_r / n,
                s.late_r / n,
                s.obs_mse / n,
                p.early_r / n,
                p.all_r / n,
                p.late_r / n,
                p.obs_mse / n,
            );
        }
    }
}

// ============================================================================
// Experiment 3A: Embodied Continuous Scaffolding
//   (4ch/10ch parity frontier & ablations live in tests/stage13_3_diag.rs)
// ============================================================================

#[test]
fn s133_exp3a_embodied_scaffolding() {
    const N_SEEDS: usize = 16;
    const BASE_SEED: u64 = 793_200;

    // ------------------------------------------------------------------------
    // 3A: Embodied Continuous Inertia -> Nonlinear Drag -> Cue-Gated Nonlinear
    // ------------------------------------------------------------------------
    println!("\n================================================================================");
    println!(
        "EXP 3A: Embodied Continuous Scaffolding (A:Linear -> B:Drag -> C:Cue+Drag, N={N_SEEDS})"
    );
    println!("================================================================================");

    let wp_a = WorldParams::base();
    let mut wp_b = WorldParams::base();
    wp_b.goal = -0.35;
    wp_b.nonlinear_drag = 0.65;
    let mut wp_c = WorldParams::base();
    wp_c.goal = 0.40;
    wp_c.cue_goal = true;
    wp_c.nonlinear_drag = 0.65;

    for (cname, arls, aalpha) in [("Default  ", false, false), ("AdaptBoth", true, true)] {
        let mut scaf = PhaseMetrics::default();
        let mut newb = PhaseMetrics::default();
        let mut nois = PhaseMetrics::default();
        let mut scaf_beats_newb = 0usize;
        let mut scaf_beats_nois = 0usize;

        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + s as u64;
            let cfg = make_embodied_cfg(seed, arls, aalpha);

            // Scaffolded: A(4096) -> B(4096) -> C(4096)
            let mut ag_s = UnifiedDynAgent::new(cfg.clone());
            let mut ws = EmbodiedWorld::new(seed);
            let mut ows = EmbodiedWorld::new(seed);
            let mut rws = EmbodiedWorld::new(seed);
            let mut ps = seed * 81113 + 3;
            let mut rs = seed * 82113 + 5;
            ag_s.step_observe(&ws.obs(&wp_a), None);
            let _ = run_embodied_phase(
                &mut ag_s, &mut ws, &mut ows, &mut rws, &wp_a, 4096, &mut ps, &mut rs,
            );
            let _ = run_embodied_phase(
                &mut ag_s, &mut ws, &mut ows, &mut rws, &wp_b, 4096, &mut ps, &mut rs,
            );
            let mc_s = run_embodied_phase(
                &mut ag_s, &mut ws, &mut ows, &mut rws, &wp_c, 4096, &mut ps, &mut rs,
            );

            // Newborn directly into C(4096)
            let mut ag_n = UnifiedDynAgent::new(cfg.clone());
            let mut wn = EmbodiedWorld::new(seed ^ 0x1111);
            let mut own = EmbodiedWorld::new(seed ^ 0x1111);
            let mut rwn = EmbodiedWorld::new(seed ^ 0x1111);
            let mut pn = seed * 81113 + 3;
            let mut rn = seed * 82113 + 5;
            ag_n.step_observe(&wn.obs(&wp_c), None);
            let mc_n = run_embodied_phase(
                &mut ag_n, &mut wn, &mut own, &mut rwn, &wp_c, 4096, &mut pn, &mut rn,
            );

            // Equal-age Noise(8192) -> C(4096)
            let mut ag_z = UnifiedDynAgent::new(cfg.clone());
            let mut wz = EmbodiedWorld::new(seed ^ 0x2222);
            let mut owz = EmbodiedWorld::new(seed ^ 0x2222);
            let mut rwz = EmbodiedWorld::new(seed ^ 0x2222);
            let mut pz = seed * 81113 + 3;
            let mut rz = seed * 82113 + 5;
            let mut wp_noise = WorldParams::base();
            wp_noise.act_gain = 0.0;
            wp_noise.noise_uni = 0.35;
            wp_noise.kick_prob = 0.5;
            wp_noise.kick_amp = 0.5;
            ag_z.step_observe(&wz.obs(&wp_noise), None);
            let _ = run_embodied_phase(
                &mut ag_z, &mut wz, &mut owz, &mut rwz, &wp_noise, 8192, &mut pz, &mut rz,
            );
            let mc_z = run_embodied_phase(
                &mut ag_z, &mut wz, &mut owz, &mut rwz, &wp_c, 4096, &mut pz, &mut rz,
            );
            (mc_s, mc_n, mc_z)
        });
        for (mc_s, mc_n, mc_z) in rows {
            if mc_s.all_r > mc_n.all_r {
                scaf_beats_newb += 1;
            }
            if mc_s.all_r > mc_z.all_r {
                scaf_beats_nois += 1;
            }
            accum_phase(&mut scaf, &mc_s);
            accum_phase(&mut newb, &mc_n);
            accum_phase(&mut nois, &mc_z);
        }
        let n = N_SEEDS as f64;
        println!(
            "\n--- 3A Config: {cname} (Scaf>Newb: {scaf_beats_newb}/{N_SEEDS}, Scaf>NoiseAge: {scaf_beats_nois}/{N_SEEDS}) ---"
        );
        for (lbl, m) in [
            ("Scaffold A->B->C", &scaf),
            ("Newborn  ->C    ", &newb),
            ("NoiseAge ->C    ", &nois),
        ] {
            println!(
                "  {lbl} | EarlyR={:.4} AllR={:.4} LateR={:.4} (Orcl={:.4}) | ObsMSE={:.5} Roll3M={:.5} | Act={:.2} Cue={}/{}",
                m.early_r / n,
                m.all_r / n,
                m.late_r / n,
                m.oracle_r / n,
                m.late_obs_mse / n,
                m.late_roll3_mse / n,
                m.end_active / n,
                m.cue_active_hit,
                N_SEEDS
            );
        }
    }
}
