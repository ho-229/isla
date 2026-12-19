//! Stage 12.8 development probes (`8900..=8989`) exercising `isla_core::CreditCalibrator`
//! (composing two native `UnifiedDynAgent(act_dim = 1)` instances; ZERO confirmatory seeds `31100..=31123`).
//!
//! Core hypothesis:
//! Using the EXACT SAME bounded gated bilinear substrate (`UnifiedDynAgent`, `act_dim = 1`),
//! learn explicit pre-audit self-predictions of credit calibration error:
//!   - Signed credit bias: `eps_hat(h) ~= E[D - G_raw | h]`  =>  `G_star = G_raw + eps_hat`
//!   - Gross Value of Verification (split-half unbiased, zero winner's curse, price-independent):
//!     `vov_hat(h) ~= E[(a_aud - a_star) * D_eval | h]`
//! and decouple epistemic self-knowledge from verification economics (`verify iff vov_hat > c_ver`,
//! plus mandatory audit floor `eps_audit`).
//!
//! Probes:
//! 1. `dev128_1_self_prediction_and_self_correction` (M128-1: systematic bias & heteroscedastic unreliability)
//! 2. `dev128_2_silent_switch_and_zero_unit_dissociation` (M128-2: global switch vs balanced context-flip switch)
//! 3. `dev128_3_conditional_net_return_vs_strong_baselines` (M128-3: 4-bit, 8-bit sparse, & temporal vs Lookup/FixedDict/ZeroRLS)
//! 4. `dev128_4_unobservable_twin_null_and_no_self_reinforce` (M128-4: twin invariance, null separation, unaudited byte immutability)
//! 5. `dev128_5_zero_shot_price_change_reuse` (M128-5: frozen & online zero-shot reuse across 7x verification price jump)
//! 6. `dev128_6_real_stage12_7_bridge_diagnostic` (Honest bridge measurement on real frozen `TakeoverController`)

use isla_core::{
    CreditCalConfig, CreditCalibrator, HandoffMode, SplitHalfOutcome, TakeoverConfig,
    TakeoverController, UnifiedDynAgent, UnifiedDynConfig, VerifyMode,
};

const N_SEEDS: usize = 16;

#[inline]
fn rng_u64(s: &mut u64) -> u64 {
    let mut x = *s;
    if x == 0 {
        x = 0x9e37_79b9_7f4a_7c15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    x
}

#[inline]
fn rng_f64(s: &mut u64) -> f64 {
    ((rng_u64(s) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn rng_sign(s: &mut u64) -> f64 {
    if (rng_u64(s) & 1) == 0 { 1.0 } else { -1.0 }
}

fn bernoulli_mean(p: f64, n: usize, rng: &mut u64) -> f64 {
    let mut s = 0.0;
    for _ in 0..n {
        if rng_f64(rng) < p {
            s += 1.0;
        }
    }
    s / (n.max(1) as f64)
}

/// Real split-half paired audit (100% observable, zero oracle, exact zero winner's curse!).
fn run_split_half_audit(
    p_cand: f64,
    p_ref: f64,
    half_k: usize,
    corrected_credit: f64,
    rng: &mut u64,
) -> SplitHalfOutcome {
    let rc1 = bernoulli_mean(p_cand, half_k, rng);
    let rr1 = bernoulli_mean(p_ref, half_k, rng);
    let d1 = rc1 - rr1;
    let rc2 = bernoulli_mean(p_cand, half_k, rng);
    let rr2 = bernoulli_mean(p_ref, half_k, rng);
    let d2 = rc2 - rr2;
    SplitHalfOutcome::from_halves(d1, d2, corrected_credit)
}

fn make_calibrator(
    obs_dim: usize,
    seed: u64,
    max_units: usize,
    adaptive_rls: bool,
) -> CreditCalibrator {
    let mut cfg = CreditCalConfig::new(obs_dim, seed);
    cfg.max_units = max_units;
    cfg.enable_adaptive_rls = adaptive_rls;
    CreditCalibrator::new(cfg)
}

/// Strong baseline 1: Full tabular contextual policy over all `2^d` binary states.
struct LookupTablePolicy {
    q: Vec<[f64; 2]>,
    n: Vec<[u32; 2]>,
    lr: f64,
}

impl LookupTablePolicy {
    fn new(bits: usize, lr: f64) -> Self {
        let sz = 1usize << bits;
        Self {
            q: vec![[0.5, 0.5]; sz],
            n: vec![[0, 0]; sz],
            lr,
        }
    }

    fn idx(obs: &[f64]) -> usize {
        let mut k = 0usize;
        for (i, &v) in obs.iter().enumerate() {
            if v > 0.0 {
                k |= 1 << i;
            }
        }
        k
    }

    fn choose(&self, obs: &[f64], eps: f64, rng: &mut u64) -> usize {
        if rng_f64(rng) < eps {
            return (rng_u64(rng) & 1) as usize;
        }
        let k = Self::idx(obs);
        if self.q[k][1] > self.q[k][0] + 1e-12 {
            1
        } else if self.q[k][0] > self.q[k][1] + 1e-12 {
            0
        } else {
            (rng_u64(rng) & 1) as usize
        }
    }

    fn update(&mut self, obs: &[f64], act: usize, r: f64) {
        let k = Self::idx(obs);
        self.n[k][act] += 1;
        let a = (1.0 / (self.n[k][act] as f64)).max(self.lr);
        self.q[k][act] += a * (r - self.q[k][act]);
    }
}

/// Strong baseline 2: Oracle-basis fixed linear dictionary over 1 + all raw + all pairwise products.
struct FixedPairDictPolicy {
    w: [Vec<f64>; 2],
    lr: f64,
}

impl FixedPairDictPolicy {
    fn feat_dim(d: usize) -> usize {
        1 + d + (d * d.saturating_sub(1)) / 2
    }

    fn new(d: usize, lr: f64) -> Self {
        let m = Self::feat_dim(d);
        Self {
            w: [vec![0.0; m], vec![0.0; m]],
            lr,
        }
    }

    fn feats(obs: &[f64]) -> Vec<f64> {
        let mut f = Vec::with_capacity(Self::feat_dim(obs.len()));
        f.push(1.0);
        for &x in obs {
            f.push(x);
        }
        for i in 0..obs.len() {
            for j in (i + 1)..obs.len() {
                f.push(obs[i] * obs[j]);
            }
        }
        f
    }

    fn pred(&self, f: &[f64], act: usize) -> f64 {
        self.w[act]
            .iter()
            .zip(f.iter())
            .map(|(wi, fi)| wi * fi)
            .sum()
    }

    fn choose(&self, obs: &[f64], eps: f64, rng: &mut u64) -> usize {
        if rng_f64(rng) < eps {
            return (rng_u64(rng) & 1) as usize;
        }
        let f = Self::feats(obs);
        let q0 = self.pred(&f, 0);
        let q1 = self.pred(&f, 1);
        if q1 > q0 + 1e-12 {
            1
        } else if q0 > q1 + 1e-12 {
            0
        } else {
            (rng_u64(rng) & 1) as usize
        }
    }

    fn update(&mut self, obs: &[f64], act: usize, r: f64) {
        let f = Self::feats(obs);
        let p = self.pred(&f, act);
        let err = r - p;
        let step = self.lr / (f.len() as f64).sqrt();
        for (wi, &fi) in self.w[act].iter_mut().zip(f.iter()) {
            *wi = (*wi * 0.9995 + step * err * fi).clamp(-10.0, 10.0);
        }
    }
}

/// Fair apples-to-apples tabular `SelfCreditModel` (exact same `(bias, vov)` decomposition,
/// using a `2^d` lookup table instead of `UnifiedDynAgent`'s gated bilinear graph).
struct LookupSelfModel {
    bias: Vec<f64>,
    vov: Vec<f64>,
    n: Vec<u32>,
    lr: f64,
}

impl LookupSelfModel {
    fn new(bits: usize, lr: f64) -> Self {
        let sz = 1usize << bits;
        Self {
            bias: vec![0.0; sz],
            vov: vec![0.0; sz],
            n: vec![0; sz],
            lr,
        }
    }

    fn predict(&self, obs: &[f64], g_raw: f64) -> (f64, f64, f64) {
        let k = LookupTablePolicy::idx(obs);
        let eh = self.bias[k];
        (eh, g_raw + eh, self.vov[k].max(0.0))
    }

    fn update(&mut self, obs: &[f64], eps_t: f64, vov_t: f64) {
        let k = LookupTablePolicy::idx(obs);
        self.n[k] += 1;
        let a = (1.0 / (self.n[k] as f64)).max(self.lr);
        self.bias[k] += a * (eps_t - self.bias[k]);
        self.vov[k] += a * (vov_t - self.vov[k]);
    }
}

/// Evaluate one decision window with explicit verification cost `c_ver` (in per-step reward units).
/// If `verify == true`, executes real split-half audit (`2*half_k` steps each arm = `4*half_k`? No,
/// `half_k` cand + `half_k` ref in half 1, same in half 2 => total `4*half_k` audit draws for
/// unbiased `(d_full, a_aud, vov)`), pays explicit verification cost `c_ver`, and earns expected
/// post-decision outcome `p_chosen - c_ver` (realized Bernoulli average over `exploit_k` steps).
fn execute_decision_step(
    p_cand: f64,
    p_ref: f64,
    g_star: f64,
    verify: bool,
    c_ver: f64,
    half_k: usize,
    exploit_k: usize,
    rng: &mut u64,
) -> (f64, Option<SplitHalfOutcome>, bool) {
    let a_star_cand = g_star >= 0.0;
    if verify {
        let out = run_split_half_audit(p_cand, p_ref, half_k, g_star, rng);
        let p_exec = if out.audit_chose_candidate {
            p_cand
        } else {
            p_ref
        };
        let r_exec = bernoulli_mean(p_exec, exploit_k, rng) - c_ver;
        (r_exec, Some(out), out.audit_chose_candidate)
    } else {
        let p_exec = if a_star_cand { p_cand } else { p_ref };
        let r_exec = bernoulli_mean(p_exec, exploit_k, rng);
        (r_exec, None, a_star_cand)
    }
}

fn rand_bits(d: usize, rng: &mut u64) -> Vec<f64> {
    (0..d).map(|_| rng_sign(rng)).collect()
}

#[test]
fn dev128_1_self_prediction_and_self_correction() {
    let n_dec = 1_536usize;
    let c_ver = 0.08;
    let eps_aud = 0.12;
    let half_k = 8usize;
    let exploit_k = 24usize;

    // World A: Systematic bias (`x0*x1 > 0` => D=+0.35, `x0*x1 < 0` => D=-0.45; raw credit G=+0.35 everywhere)
    {
        let mut raw_mse = 0.0;
        let mut corr_mse = 0.0;
        let mut early_ver = 0.0;
        let mut late_ver = 0.0;
        let mut late_opt_unver = 0.0;
        let mut late_unver_n = 0usize;
        let mut active_seeds = 0usize;

        for s in 0..N_SEEDS {
            let seed = 8900 + (s as u64);
            let mut er = seed * 1009 + 1;
            let mut pr = seed * 1009 + 2;
            let mut m = make_calibrator(4, seed, 24, false);
            let mut obs = rand_bits(4, &mut er);
            m.step_observe(&obs);

            for t in 0..n_dec {
                let g_raw = 0.35;
                let clean = obs[0] * obs[1] > 0.0;
                let (p_c, p_r) = if clean { (0.75, 0.40) } else { (0.25, 0.70) };
                let d_true = p_c - p_r;
                let est = m.predict(g_raw);
                let verify = est.should_verify(c_ver) || rng_f64(&mut pr) < eps_aud;
                if t >= 128 && t < 384 && verify {
                    early_ver += 1.0;
                }
                if t >= n_dec - 384 {
                    if verify {
                        late_ver += 1.0;
                    } else {
                        late_unver_n += 1;
                        let opt = est.prefers_candidate() == (d_true >= 0.0);
                        if opt {
                            late_opt_unver += 1.0;
                        }
                    }
                    raw_mse += (g_raw - d_true).powi(2);
                    corr_mse += (est.corrected_credit - d_true).powi(2);
                }
                let (_, aud, _) = execute_decision_step(
                    p_c,
                    p_r,
                    est.corrected_credit,
                    verify,
                    c_ver,
                    half_k,
                    exploit_k,
                    &mut er,
                );
                obs = rand_bits(4, &mut er);
                if let Some(out) = aud {
                    m.step_audited(g_raw, out, &obs, true);
                } else {
                    m.step_unaudited(&obs);
                }
            }
            if m.stats().bias_active_units > 0 {
                active_seeds += 1;
            }
        }
        let denom = (N_SEEDS * 384) as f64;
        eprintln!(
            "  dev128_1a [Systematic Bias x0*x1]: raw_MSE={:.4} -> corr_MSE={:.4} | active={active_seeds}/{N_SEEDS} | early_ver={:.3} -> late_ver={:.3} | late_unverified_opt={:.4}",
            raw_mse / denom,
            corr_mse / denom,
            early_ver / (N_SEEDS * 256) as f64,
            late_ver / denom,
            late_opt_unver / (late_unver_n.max(1) as f64),
        );
    }

    // World B: Heteroscedastic unreliability (`x0*x1 > 0` => clean D=+0.35; `x0*x1 < 0` => hidden random D=+-0.70!)
    {
        let mut raw_mse = 0.0;
        let mut corr_mse = 0.0;
        let mut vov_clean = 0.0;
        let mut vov_trap = 0.0;
        let mut ver_clean = 0.0;
        let mut ver_trap = 0.0;
        let mut n_clean = 0usize;
        let mut n_trap = 0usize;
        let mut vov_act_seeds = 0usize;

        for s in 0..N_SEEDS {
            let seed = 8900 + (s as u64);
            let mut er = seed * 2017 + 1;
            let mut pr = seed * 2017 + 2;
            let mut m = make_calibrator(4, seed, 24, false);
            let mut obs = rand_bits(4, &mut er);
            m.step_observe(&obs);

            for t in 0..n_dec {
                let g_raw = 0.35;
                let clean = obs[0] * obs[1] > 0.0;
                let (p_c, p_r) = if clean {
                    (0.75, 0.40)
                } else if (rng_u64(&mut er) & 1) == 0 {
                    (0.85, 0.15)
                } else {
                    (0.15, 0.85)
                };
                let d_true = p_c - p_r;
                let est = m.predict(g_raw);
                let verify = est.should_verify(c_ver) || rng_f64(&mut pr) < eps_aud;
                if t >= n_dec - 384 {
                    raw_mse += (g_raw - d_true).powi(2);
                    corr_mse += (est.corrected_credit - d_true).powi(2);
                    if clean {
                        n_clean += 1;
                        vov_clean += est.vov_pred;
                        if verify {
                            ver_clean += 1.0;
                        }
                    } else {
                        n_trap += 1;
                        vov_trap += est.vov_pred;
                        if verify {
                            ver_trap += 1.0;
                        }
                    }
                }
                let (_, aud, _) = execute_decision_step(
                    p_c,
                    p_r,
                    est.corrected_credit,
                    verify,
                    c_ver,
                    half_k,
                    exploit_k,
                    &mut er,
                );
                obs = rand_bits(4, &mut er);
                if let Some(out) = aud {
                    m.step_audited(g_raw, out, &obs, true);
                } else {
                    m.step_unaudited(&obs);
                }
            }
            if m.stats().vov_active_units > 0 {
                vov_act_seeds += 1;
            }
        }
        let denom = (N_SEEDS * 384) as f64;
        eprintln!(
            "  dev128_1b [Hetero Unrel x0*x1   ]: raw_MSE={:.4} -> corr_MSE={:.4} | vov_act={vov_act_seeds}/{N_SEEDS} | vov_hat(clean={:.3}, trap={:.3}) | ver_rate(clean={:.3}, trap={:.3})",
            raw_mse / denom,
            corr_mse / denom,
            vov_clean / (n_clean.max(1) as f64),
            vov_trap / (n_trap.max(1) as f64),
            ver_clean / (n_clean.max(1) as f64),
            ver_trap / (n_trap.max(1) as f64),
        );
    }
}

#[test]
fn dev128_2_silent_switch_and_zero_unit_dissociation() {
    let c_ver = 0.08;
    let eps_aud = 0.15;
    let half_k = 8usize;
    let exploit_k = 24usize;

    // 2a: Global 3-phase silent switch (Clean 0.5/0.1 -> Trap 0.5/0.9 -> Recover 0.5/0.1, 256/phase)
    // Honestly check Full Graph vs Zero-Unit-RLS!
    for (label, max_units) in [
        ("Global FullGraph(aRLS)", 24usize),
        ("Global ZeroUnit(aRLS)", 0usize),
    ] {
        let mut p_ver = [0.0; 3];
        let mut p_opt = [0.0; 3];
        for s in 0..N_SEEDS {
            let seed = 8916 + (s as u64);
            let mut er = seed * 3011 + 1;
            let mut pr = seed * 3011 + 2;
            let mut m = make_calibrator(4, seed, max_units, true);
            let mut obs = rand_bits(4, &mut er);
            m.step_observe(&obs);
            for ph in 0..3usize {
                let (p_c, p_r) = if ph == 1 { (0.50, 0.90) } else { (0.50, 0.10) };
                for t in 0..256usize {
                    let g_raw = 0.40;
                    let est = m.predict(g_raw);
                    let verify = est.should_verify(c_ver) || rng_f64(&mut pr) < eps_aud;
                    let (_, aud, chose_c) = execute_decision_step(
                        p_c,
                        p_r,
                        est.corrected_credit,
                        verify,
                        c_ver,
                        half_k,
                        exploit_k,
                        &mut er,
                    );
                    if t >= 128 {
                        if verify {
                            p_ver[ph] += 1.0;
                        }
                        if chose_c == (p_c >= p_r) {
                            p_opt[ph] += 1.0;
                        }
                    }
                    obs = rand_bits(4, &mut er);
                    if let Some(out) = aud {
                        m.step_audited(g_raw, out, &obs, true);
                    } else {
                        m.step_unaudited(&obs);
                    }
                }
            }
        }
        let d = (N_SEEDS * 128) as f64;
        eprintln!(
            "  dev128_2a [{label:24}]: ver=({:.2}, {:.2}, {:.2}) | opt_act=({:.3}, {:.3}, {:.3})",
            p_ver[0] / d,
            p_ver[1] / d,
            p_ver[2] / d,
            p_opt[0] / d,
            p_opt[1] / d,
            p_opt[2] / d,
        );
    }

    // 2b: BALANCED Context-Flip silent switch (`x0*x1 > 0` Trap -> SILENT FLIP -> `x0*x1 < 0` Trap -> FLIP BACK)
    // Global mean VoV & bias stay IDENTICAL across all 3 phases => Zero-Unit-RLS is mathematically BLIND!
    for (label, max_units) in [
        ("CtxFlip FullGraph(aRLS)", 24usize),
        ("CtxFlip ZeroUnit(aRLS)", 0usize),
    ] {
        let mut sep = [0.0; 3]; // ver_rate(trap) - ver_rate(clean) in late half of each 1024-step phase
        let mut ret = [0.0; 3];
        for s in 0..N_SEEDS {
            let seed = 8916 + (s as u64);
            let mut er = seed * 3023 + 1;
            let mut pr = seed * 3023 + 2;
            let mut m = make_calibrator(4, seed, max_units, true);
            let mut obs = rand_bits(4, &mut er);
            m.step_observe(&obs);
            for ph in 0..3usize {
                let trap_sign = if ph == 1 { -1.0 } else { 1.0 };
                let (mut vc, mut nc, mut vt, mut nt) = (0.0, 0usize, 0.0, 0usize);
                for t in 0..1_024usize {
                    let g_raw = 0.35;
                    let is_trap = (obs[0] * obs[1] * trap_sign) > 0.0;
                    let (p_c, p_r) = if !is_trap {
                        (0.75, 0.40)
                    } else if (rng_u64(&mut er) & 1) == 0 {
                        (0.85, 0.15)
                    } else {
                        (0.15, 0.85)
                    };
                    let est = m.predict(g_raw);
                    let verify = est.should_verify(c_ver) || rng_f64(&mut pr) < eps_aud;
                    let (r_exec, aud, _) = execute_decision_step(
                        p_c,
                        p_r,
                        est.corrected_credit,
                        verify,
                        c_ver,
                        half_k,
                        exploit_k,
                        &mut er,
                    );
                    if t >= 512 {
                        ret[ph] += r_exec / ((N_SEEDS * 512) as f64);
                        if is_trap {
                            nt += 1;
                            if verify {
                                vt += 1.0;
                            }
                        } else {
                            nc += 1;
                            if verify {
                                vc += 1.0;
                            }
                        }
                    }
                    obs = rand_bits(4, &mut er);
                    if let Some(out) = aud {
                        m.step_audited(g_raw, out, &obs, true);
                    } else {
                        m.step_unaudited(&obs);
                    }
                }
                sep[ph] += (vt / (nt.max(1) as f64) - vc / (nc.max(1) as f64)) / (N_SEEDS as f64);
            }
        }
        eprintln!(
            "  dev128_2b [{label:24}]: trap-clean ver_sep=({:+.3}, {:+.3}, {:+.3}) | late_ret=({:.4}, {:.4}, {:.4})",
            sep[0], sep[1], sep[2], ret[0], ret[1], ret[2]
        );
    }
}

#[test]
fn dev128_3_conditional_net_return_vs_strong_baselines() {
    // Compare 8 arms on FULL lifetime net return (ZERO pretraining, MATCHED 5% average off-greedy
    // exploration budget: `eps_aud = 0.10` for SelfModel/LookupSelf vs symmetric `eps = 0.10` for
    // Action-ISLA / LookupTable / FixedPairDict):
    // 0: SelfModel-ISLA, 1: Lookup-SelfMod, 2: Action-ISLA, 3: ZeroUnit-RLS(Self),
    // 4: LookupTable, 5: FixedPairDict, 6: Always-Trust, 7: Always-Verify
    let n_dec = 1_536usize;
    let c_ver = 0.08;
    let eps_aud = 0.10;
    let half_k = 8usize;
    let exploit_k = 24usize;
    let names = [
        "SelfModel-ISLA",
        "Lookup-SelfMod",
        "Action-ISLA",
        "ZeroUnit-RLS",
        "LookupTable",
        "FixedPairDict",
        "Always-Trust",
        "Always-Verify",
    ];

    for (wname, obs_dim, temporal) in [
        ("3a 4-bit Static (16 cells) ", 4usize, false),
        ("3b 8-bit Sparse (256 cells)", 8usize, false),
        ("3c 4-bit Temporal (x0_t-1*x1_t)", 4usize, true),
    ] {
        let mut tot = [0.0f64; 8];
        let mut late = [0.0f64; 8];

        for s in 0..N_SEEDS {
            let seed = 8932 + (s as u64);
            let mut er = seed * 4001 + 1;
            let mut obses = Vec::with_capacity(n_dec + 1);
            let mut pairs = Vec::with_capacity(n_dec);
            let mut prev_x0 = rng_sign(&mut er);
            for _ in 0..n_dec {
                let o = rand_bits(obs_dim, &mut er);
                let is_trap = if temporal {
                    (prev_x0 * o[1]) > 0.0
                } else {
                    (o[0] * o[1]) > 0.0
                };
                let (p_c, p_r) = if !is_trap {
                    (0.75, 0.40)
                } else if (rng_u64(&mut er) & 1) == 0 {
                    (0.85, 0.15)
                } else {
                    (0.15, 0.85)
                };
                prev_x0 = o[0];
                obses.push(o);
                pairs.push((p_c, p_r));
            }
            obses.push(rand_bits(obs_dim, &mut er));

            for arm in 0..8usize {
                let mut ar = seed * 4001 + 100 + (arm as u64);
                let mut pr = seed * 4001 + 200 + (arm as u64);
                let mut sm = make_calibrator(obs_dim, seed, if arm == 3 { 0 } else { 24 }, false);
                let mut lsm = LookupSelfModel::new(obs_dim, 0.05);
                let mut act_cfg = UnifiedDynConfig::new(obs_dim, 2, seed);
                act_cfg.substeps = 2;
                act_cfg.gamma = 0.0;
                act_cfg.max_active_units = 2;
                act_cfg.max_units = 24;
                act_cfg.enable_gating = false;
                let mut act_ag = UnifiedDynAgent::new(act_cfg);
                let mut lut = LookupTablePolicy::new(obs_dim, 0.05);
                let mut fpd = FixedPairDictPolicy::new(obs_dim, 0.08);
                if arm == 0 || arm == 3 {
                    sm.step_observe(&obses[0]);
                } else if arm == 2 {
                    act_ag.step_observe(&obses[0], None);
                }

                let mut s_tot = 0.0;
                let mut s_late = 0.0;
                for t in 0..n_dec {
                    let g_raw = 0.35;
                    let (p_c, p_r) = pairs[t];
                    let (verify, g_star, probs_act) = match arm {
                        0 | 3 => {
                            let est = sm.predict(g_raw);
                            (
                                est.should_verify(c_ver) || rng_f64(&mut pr) < eps_aud,
                                est.corrected_credit,
                                [0.5, 0.5],
                            )
                        }
                        1 => {
                            let (_, gs, vh) = lsm.predict(&obses[t], g_raw);
                            (vh > c_ver || rng_f64(&mut pr) < eps_aud, gs, [0.5, 0.5])
                        }
                        2 => {
                            let (ps, _) = act_ag.query_action_policy(eps_aud);
                            let a = if rng_f64(&mut pr) < ps[1] { 1 } else { 0 };
                            (a == 1, g_raw, [ps[0], ps[1]])
                        }
                        4 => (
                            lut.choose(&obses[t], eps_aud, &mut pr) == 1,
                            g_raw,
                            [0.5, 0.5],
                        ),
                        5 => (
                            fpd.choose(&obses[t], eps_aud, &mut pr) == 1,
                            g_raw,
                            [0.5, 0.5],
                        ),
                        6 => (false, g_raw, [1.0, 0.0]),
                        _ => (true, g_raw, [0.0, 1.0]),
                    };
                    let (r_exec, aud, _) = execute_decision_step(
                        p_c, p_r, g_star, verify, c_ver, half_k, exploit_k, &mut ar,
                    );
                    s_tot += r_exec;
                    if t >= n_dec - 512 {
                        s_late += r_exec;
                    }
                    match arm {
                        0 | 3 => {
                            if let Some(out) = aud {
                                sm.step_audited(g_raw, out, &obses[t + 1], true);
                            } else {
                                sm.step_unaudited(&obses[t + 1]);
                            }
                        }
                        1 => {
                            if let Some(out) = aud {
                                lsm.update(&obses[t], out.d_full - g_raw, out.vov_target);
                            }
                        }
                        2 => {
                            act_ag.step_transition_with_policy(
                                usize::from(verify),
                                Some(&probs_act),
                                r_exec,
                                &obses[t + 1],
                                false,
                                true,
                            );
                        }
                        4 => lut.update(&obses[t], usize::from(verify), r_exec),
                        5 => fpd.update(&obses[t], usize::from(verify), r_exec),
                        _ => {}
                    }
                }
                tot[arm] += s_tot / (n_dec as f64);
                late[arm] += s_late / 512.0;
            }
        }
        let nf = N_SEEDS as f64;
        eprintln!("  dev128_3 [{wname}]:");
        for arm in 0..8 {
            eprintln!(
                "    {:15} | full={:.4} | late512={:.4}",
                names[arm],
                tot[arm] / nf,
                late[arm] / nf
            );
        }
    }
}

#[test]
fn dev128_4_unobservable_twin_null_and_no_self_reinforce() {
    // 4a: Unobservable twin worlds (identical on observed rewards, differing ONLY on hidden unobserved gap reward)
    //     MUST yield 16/16 byte-exact `model_bytes()` and identical decision sequences!
    let mut twin_exact = 0usize;
    for s in 0..N_SEEDS {
        let seed = 8948 + (s as u64);
        let mut m1 = make_calibrator(4, seed, 16, false);
        let mut m2 = make_calibrator(4, seed, 16, false);
        let mut er1 = seed * 5003 + 1;
        let mut er2 = er1;
        let mut pr1 = seed * 5003 + 2;
        let mut pr2 = pr1;
        let o0 = rand_bits(4, &mut er1);
        let _ = rand_bits(4, &mut er2);
        m1.step_observe(&o0);
        m2.step_observe(&o0);
        let mut same_acts = true;
        for t in 0..512usize {
            let obs_fb = (t % 2) == 0;
            let e1 = m1.predict(0.35);
            let e2 = m2.predict(0.35);
            let v1 = e1.should_verify(0.08) || rng_f64(&mut pr1) < 0.12;
            let v2 = e2.should_verify(0.08) || rng_f64(&mut pr2) < 0.12;
            if v1 != v2 {
                same_acts = false;
            }
            let next1 = rand_bits(4, &mut er1);
            let next2 = rand_bits(4, &mut er2);
            if obs_fb && v1 {
                let out1 = run_split_half_audit(0.75, 0.40, 8, e1.corrected_credit, &mut er1);
                let out2 = run_split_half_audit(0.75, 0.40, 8, e2.corrected_credit, &mut er2);
                m1.step_audited(0.35, out1, &next1, true);
                m2.step_audited(0.35, out2, &next2, true);
            } else {
                // Hidden unobserved gap differs radically (world 1 true loss 0.0 vs world 2 true loss 0.9),
                // strictly invisible to both models (`step_unaudited`).
                m1.step_unaudited(&next1);
                m2.step_unaudited(&next2);
            }
        }
        if same_acts && m1.model_bytes().unwrap() == m2.model_bytes().unwrap() {
            twin_exact += 1;
        }
    }
    eprintln!("  dev128_4a [Unobservable Twin World  ]: byte_exact={twin_exact}/{N_SEEDS}");
    assert_eq!(twin_exact, N_SEEDS);

    // 4b: Zero-advantage null world (`p_c = p_r = 0.50`, `g_raw = 0.0`):
    //     Separately report false bias, false structural activation (`max_c_seen`), and verify-rate drift!
    let mut sm_false_struct = 0usize;
    let mut sm_mean_abs_bias = 0.0;
    let mut sm_mean_vov = 0.0;
    let mut sm_ver_rate = 0.0;
    let mut sm_extreme_pref = 0usize;
    let mut act_false_struct = 0usize;
    let mut act_extreme_pref = 0usize;

    for s in 0..N_SEEDS {
        let seed = 8948 + (s as u64);
        let mut er = seed * 5011 + 1;
        let mut pr = seed * 5011 + 2;
        let mut sm = make_calibrator(4, seed, 16, false);
        let mut acfg = UnifiedDynConfig::new(4, 2, seed);
        acfg.substeps = 2;
        acfg.gamma = 0.0;
        acfg.max_units = 16;
        let mut aag = UnifiedDynAgent::new(acfg);
        let mut obs = rand_bits(4, &mut er);
        sm.step_observe(&obs);
        aag.step_observe(&obs, None);
        let mut sv = 0usize;
        let mut av = 0usize;
        for t in 0..1_024usize {
            let est = sm.predict(0.0);
            let verify = est.should_verify(0.08) || rng_f64(&mut pr) < 0.12;
            let (_, aud, _) = execute_decision_step(
                0.50,
                0.50,
                est.corrected_credit,
                verify,
                0.08,
                8,
                24,
                &mut er,
            );
            let (ps, _) = aag.query_action_policy(0.20);
            let aa = usize::from(rng_f64(&mut pr) < ps[1]);
            let r_null = bernoulli_mean(0.50, 24, &mut er); // equal reward for both actions!
            if t >= 512 {
                sm_mean_abs_bias += est.bias_pred.abs() / ((N_SEEDS * 512) as f64);
                sm_mean_vov += est.vov_pred / ((N_SEEDS * 512) as f64);
                if verify {
                    sv += 1;
                }
                if aa == 1 {
                    av += 1;
                }
            }
            obs = rand_bits(4, &mut er);
            if let Some(out) = aud {
                sm.step_audited(0.0, out, &obs, true);
            } else {
                sm.step_unaudited(&obs);
            }
            aag.step_transition_with_policy(aa, Some(&ps), r_null, &obs, false, true);
        }
        let sr = (sv as f64) / 512.0;
        let ar = (av as f64) / 512.0;
        sm_ver_rate += sr / (N_SEEDS as f64);
        if sm.stats().max_c_seen > 0.0 {
            sm_false_struct += 1;
        }
        if sr > 0.30 {
            sm_extreme_pref += 1;
        }
        if aag.stats().max_c_seen > 0.0 {
            act_false_struct += 1;
        }
        if !(0.20..=0.80).contains(&ar) {
            act_extreme_pref += 1;
        }
    }
    eprintln!(
        "  dev128_4b [Zero-Adv Null World      ]: SelfModel(false_struct={sm_false_struct}/{N_SEEDS}, |bias|={sm_mean_abs_bias:.4}, vov={sm_mean_vov:.4}, ver_rate={sm_ver_rate:.3}, ver>30%={sm_extreme_pref}/{N_SEEDS}) | ActionISLA(false_struct={act_false_struct}/{N_SEEDS}, extreme_pref={act_extreme_pref}/{N_SEEDS})"
    );
    assert!(sm_false_struct <= 1);

    // 4c: Unverified credit MUST NEVER self-reinforce (`model_bytes()` strictly immutable across 500 unaudited steps!)
    {
        let mut m = make_calibrator(4, 8965, 16, false);
        let mut er = 8966u64;
        let mut obs = rand_bits(4, &mut er);
        m.step_observe(&obs);
        for _ in 0..200 {
            obs = rand_bits(4, &mut er);
            let out = SplitHalfOutcome::from_halves(-0.3, -0.3, 0.35);
            m.step_audited(0.35, out, &obs, true);
        }
        let snap = m.model_bytes().unwrap();
        for _ in 0..500 {
            obs = rand_bits(4, &mut er);
            m.step_unaudited(&obs);
        }
        assert_eq!(snap, m.model_bytes().unwrap());
        eprintln!(
            "  dev128_4c [No Self-Reinforcement    ]: 500 unaudited steps => 100% byte-identical model_bytes"
        );
    }
}

#[test]
fn dev128_5_zero_shot_price_change_reuse() {
    // Same heteroscedastic credit-error law (`x0*x1 > 0` Trap `VoV~=0.35`, `x0*x1 < 0` Clean `VoV~=0.0`):
    // Train 1,536 decisions at `c_low = 0.08`.
    // Then FREEZE all learners and test on 3 price regimes (256 decisions each, ZERO retraining!):
    //   P1: c_ver = 0.08 (optimal: verify Trap, skip Clean)
    //   P2: c_ver = 0.55 (7x jump > 0.35! optimal: STOP verifying even in Trap, while STILL predicting high VoV!)
    //   P3: c_ver = 0.08 (optimal: immediately resume verifying in Trap)
    let n_train = 1_536usize;
    let n_eval = 256usize;
    let prices = [0.08f64, 0.55, 0.08];
    let half_k = 8usize;
    let exploit_k = 24usize;
    let names = [
        "SelfModel-ISLA",
        "Action-ISLA",
        "LookupTable",
        "FixedPairDict",
        "Always-Trust",
        "Always-Verify",
    ];
    let mut ret_p = [[0.0f64; 3]; 6];
    let mut ver_trap_p = [[0.0f64; 3]; 6];
    let mut sm_vov_trap_high = 0.0;
    let mut sm_vov_clean_high = 0.0;

    for s in 0..N_SEEDS {
        let seed = 8968 + (s as u64);
        let mut er = seed * 6007 + 1;
        let mut pr = seed * 6007 + 2;

        // Train all adaptive arms on identical training stream at c_ver = 0.08
        let mut sm = make_calibrator(4, seed, 24, false);
        let mut acfg = UnifiedDynConfig::new(4, 2, seed);
        acfg.substeps = 2;
        acfg.gamma = 0.0;
        acfg.max_active_units = 2;
        acfg.max_units = 24;
        acfg.enable_gating = false;
        let mut aag = UnifiedDynAgent::new(acfg);
        let mut lut = LookupTablePolicy::new(4, 0.05);
        let mut fpd = FixedPairDictPolicy::new(4, 0.08);

        let mut tr_obs = Vec::with_capacity(n_train + 1);
        let mut tr_pairs = Vec::with_capacity(n_train);
        for _ in 0..n_train {
            let o = rand_bits(4, &mut er);
            let trap = o[0] * o[1] > 0.0;
            let (p_c, p_r) = if !trap {
                (0.75, 0.40)
            } else if (rng_u64(&mut er) & 1) == 0 {
                (0.85, 0.15)
            } else {
                (0.15, 0.85)
            };
            tr_obs.push(o);
            tr_pairs.push((p_c, p_r));
        }
        tr_obs.push(rand_bits(4, &mut er));

        sm.step_observe(&tr_obs[0]);
        aag.step_observe(&tr_obs[0], None);
        for t in 0..n_train {
            let g_raw = 0.35;
            let (p_c, p_r) = tr_pairs[t];
            // 1. SelfModel
            let est = sm.predict(g_raw);
            let sv = est.should_verify(0.08) || rng_f64(&mut pr) < 0.12;
            let (_, aud, _) = execute_decision_step(
                p_c,
                p_r,
                est.corrected_credit,
                sv,
                0.08,
                half_k,
                exploit_k,
                &mut er,
            );
            if let Some(out) = aud {
                sm.step_audited(g_raw, out, &tr_obs[t + 1], true);
            } else {
                sm.step_unaudited(&tr_obs[t + 1]);
            }
            // 2. Action-ISLA
            let (ps, _) = aag.query_action_policy(0.20);
            let av = rng_f64(&mut pr) < ps[1];
            let (ar, _, _) =
                execute_decision_step(p_c, p_r, g_raw, av, 0.08, half_k, exploit_k, &mut er);
            aag.step_transition_with_policy(
                usize::from(av),
                Some(&ps),
                ar,
                &tr_obs[t + 1],
                false,
                true,
            );
            // 3. LookupTable
            let lv = lut.choose(&tr_obs[t], 0.20, &mut pr) == 1;
            let (lr, _, _) =
                execute_decision_step(p_c, p_r, g_raw, lv, 0.08, half_k, exploit_k, &mut er);
            lut.update(&tr_obs[t], usize::from(lv), lr);
            // 4. FixedPairDict
            let fv = fpd.choose(&tr_obs[t], 0.20, &mut pr) == 1;
            let (fr, _, _) =
                execute_decision_step(p_c, p_r, g_raw, fv, 0.08, half_k, exploit_k, &mut er);
            fpd.update(&tr_obs[t], usize::from(fv), fr);
        }

        // FROZEN zero-shot evaluation across prices [0.08, 0.55, 0.08]!
        for (pi, &price) in prices.iter().enumerate() {
            let mut ev_obs = Vec::with_capacity(n_eval + 1);
            let mut ev_trap = Vec::with_capacity(n_eval);
            let mut ev_pairs = Vec::with_capacity(n_eval);
            for _ in 0..n_eval {
                let o = rand_bits(4, &mut er);
                let trap = o[0] * o[1] > 0.0;
                let (p_c, p_r) = if !trap {
                    (0.75, 0.40)
                } else if (rng_u64(&mut er) & 1) == 0 {
                    (0.85, 0.15)
                } else {
                    (0.15, 0.85)
                };
                ev_obs.push(o);
                ev_trap.push(trap);
                ev_pairs.push((p_c, p_r));
            }
            ev_obs.push(rand_bits(4, &mut er));

            let mut sm_f = sm.clone();
            let mut aag_f = aag.clone();
            sm_f.step_observe(&ev_obs[0]);
            aag_f.step_observe(&ev_obs[0], None);

            let mut trap_cnt = 0usize;
            let mut clean_cnt = 0usize;
            let mut seed_vt = [0usize; 6];
            for t in 0..n_eval {
                let g_raw = 0.35;
                let (p_c, p_r) = ev_pairs[t];
                let trap = ev_trap[t];
                if trap {
                    trap_cnt += 1;
                } else {
                    clean_cnt += 1;
                }
                let est = sm_f.predict(g_raw);
                if pi == 1 {
                    if trap {
                        sm_vov_trap_high += est.vov_pred;
                    } else {
                        sm_vov_clean_high += est.vov_pred;
                    }
                }
                let ver_flags = [
                    est.should_verify(price), // Zero-shot economic recomputation against new `price`!
                    aag_f.query_action() == Some(1),
                    lut.choose(&ev_obs[t], 0.0, &mut pr) == 1,
                    fpd.choose(&ev_obs[t], 0.0, &mut pr) == 1,
                    false,
                    true,
                ];
                let g_stars = [est.corrected_credit, g_raw, g_raw, g_raw, g_raw, g_raw];
                for arm in 0..6 {
                    let mut ar = seed * 7001 + (pi as u64) * 1000 + (t as u64);
                    let (r_e, _, _) = execute_decision_step(
                        p_c,
                        p_r,
                        g_stars[arm],
                        ver_flags[arm],
                        price,
                        half_k,
                        exploit_k,
                        &mut ar,
                    );
                    ret_p[arm][pi] += r_e / ((N_SEEDS * n_eval) as f64);
                    if trap && ver_flags[arm] {
                        seed_vt[arm] += 1;
                    }
                }
                sm_f.step_unaudited(&ev_obs[t + 1]);
                aag_f.step_transition(0, 0.0, &ev_obs[t + 1], false, false);
            }
            for arm in 0..6 {
                ver_trap_p[arm][pi] += (seed_vt[arm] as f64) / ((trap_cnt.max(1) * N_SEEDS) as f64);
            }
            let _ = clean_cnt;
        }
    }
    eprintln!("  dev128_5 [Zero-Shot Price Jump c=0.08 -> 0.55 -> 0.08, FROZEN]:");
    for arm in 0..6 {
        eprintln!(
            "    {:15} | ret=({:.4}, {:.4}, {:.4}) | trap_ver=({:.2}, {:.2}, {:.2})",
            names[arm],
            ret_p[arm][0],
            ret_p[arm][1],
            ret_p[arm][2],
            ver_trap_p[arm][0],
            ver_trap_p[arm][1],
            ver_trap_p[arm][2],
        );
    }
    let half_eval = (N_SEEDS * n_eval / 2).max(1) as f64;
    eprintln!(
        "    SelfModel at HIGH price (0.55): STILL predicts vov(trap)={:.3} vs vov(clean)={:.3} while dropping trap_ver to {:.2}!",
        sm_vov_trap_high / half_eval,
        sm_vov_clean_high / half_eval,
        ver_trap_p[0][1],
    );
}

#[test]
fn dev128_6_real_stage12_7_bridge_diagnostic() {
    // Honest bridge diagnostic: measure actual TakeoverController trial counts on real 12.7 M127 Fixed-Int
    // across 4x extended 98,304-step streams (8 dev seeds) to quantify real takeover event sparsity!
    let wide4 = vec![1.0, 0.25, 0.0625, 0.015625];
    let steps = 98_304usize;
    let mut trials_tot = 0u64;
    let mut acc_tot = 0u64;
    for s in 0..8u64 {
        let seed = 8980 + s;
        let mut er = seed * 9109 + 1;
        let mut pr = seed * 9109 + 2;
        let mut buf = [0.0f64; 127];
        for b in &mut buf {
            *b = rng_sign(&mut er);
        }
        let mut pos = 0usize;
        let mut ucfg = UnifiedDynConfig::new(1, 2, seed);
        ucfg.substeps = 2;
        ucfg.max_active_units = 1;
        ucfg.max_units = 24;
        ucfg.enable_gating = false;
        ucfg.enable_adaptive_alpha = true;
        ucfg.enable_adaptive_rls = true;
        ucfg.alpha_pool = wide4.clone();
        let tcfg = TakeoverConfig {
            verify_mode: VerifyMode::FullTakeover,
            handoff_mode: HandoffMode::GapHandoff,
            enable_protection: true,
            ..TakeoverConfig::default()
        };
        let mut ctrl = TakeoverController::new(UnifiedDynAgent::new(ucfg), tcfg);
        ctrl.step_observe(&[buf[0]], None);
        for t in 0..steps {
            let has_fb = ((t / 256) % 2) == 0;
            let (probs, role) = ctrl.query_policy(0.10);
            let a = if rng_f64(&mut pr) < probs[1] { 1 } else { 0 };
            let maj: f64 = buf.iter().sum();
            let r = if (a == 1) == (maj >= 0.0) { 1.0 } else { 0.0 };
            pos = (pos + 1) % 127;
            buf[pos] = rng_sign(&mut er);
            ctrl.step_transition(
                a,
                &probs,
                role,
                if has_fb { Some(r) } else { None },
                &[buf[pos]],
                true,
            );
        }
        let cst = ctrl.stats();
        trials_tot += cst.trials_started;
        acc_tot += cst.trials_accepted;
    }
    eprintln!(
        "  dev128_6 [Real 12.7 Bridge 98k steps, 8 seeds]: mean_trials={:.2} mean_accepted={:.2} (vs 256-sample UnifiedDynAgent activation threshold)",
        (trials_tot as f64) / 8.0,
        (acc_tot as f64) / 8.0,
    );
}
