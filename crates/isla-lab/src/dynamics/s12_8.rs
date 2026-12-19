//! Stage 12.8 Confirmatory Suite: Credit Self-Calibration & Verification Economics
//! (`M128-1`..`M128-5` + non-gating Stage 12.7 bridge diagnostic, 24 strictly unseen seeds `31100..=31123`).
//!
//! Strictly implements `docs/SPEC-STAGE12.8.md` against frozen Commit 1 (`de37ac4`).

use super::{rng_f64, rng_sign, rng_u64};
use isla_core::{
    CreditCalConfig, CreditCalibrator, HandoffMode, SplitHalfOutcome, TakeoverConfig,
    TakeoverController, UnifiedDynAgent, UnifiedDynConfig, VerifyMode,
};

const N_SEEDS: usize = 24;
const BASE_SEED: u64 = 31_100;
const HALF_K: usize = 8;
const EXPLOIT_K: usize = 24;

fn bernoulli_mean(p: f64, n: usize, rng: &mut u64) -> f64 {
    let mut s = 0.0;
    for _ in 0..n {
        if rng_f64(rng) < p {
            s += 1.0;
        }
    }
    s / (n.max(1) as f64)
}

fn rand_bits(d: usize, rng: &mut u64) -> Vec<f64> {
    (0..d).map(|_| rng_sign(rng)).collect()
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

fn run_split_half_audit(
    p_cand: f64,
    p_ref: f64,
    half_k: usize,
    corrected_credit: f64,
    rng: &mut u64,
) -> SplitHalfOutcome {
    let d1 = bernoulli_mean(p_cand, half_k, rng) - bernoulli_mean(p_ref, half_k, rng);
    let d2 = bernoulli_mean(p_cand, half_k, rng) - bernoulli_mean(p_ref, half_k, rng);
    SplitHalfOutcome::from_halves(d1, d2, corrected_credit)
}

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

fn run_m128_1() -> bool {
    println!("\n--- M128-1: Explicit Pre-Audit Self-Prediction & Emergent Self-Correction ---");
    let n_dec = 1_536usize;
    let c_ver = 0.08;
    let eps_aud = 0.12;
    let mut max_cons = 0.0f64;

    // 1a: Systematic bias
    let mut raw_mse_a = 0.0;
    let mut corr_mse_a = 0.0;
    let mut early_ver_a = 0.0;
    let mut late_ver_a = 0.0;
    let mut late_opt_unver_a = 0.0;
    let mut late_unver_n_a = 0usize;
    let mut active_a = 0usize;
    for s in 0..N_SEEDS {
        let seed = BASE_SEED + (s as u64);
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
            if (128..384).contains(&t) && verify {
                early_ver_a += 1.0;
            }
            if t >= n_dec - 384 {
                if verify {
                    late_ver_a += 1.0;
                } else {
                    late_unver_n_a += 1;
                    if est.prefers_candidate() == (d_true >= 0.0) {
                        late_opt_unver_a += 1.0;
                    }
                }
                raw_mse_a += (g_raw - d_true).powi(2);
                corr_mse_a += (est.corrected_credit - d_true).powi(2);
            }
            let (_, aud, _) = execute_decision_step(
                p_c,
                p_r,
                est.corrected_credit,
                verify,
                c_ver,
                HALF_K,
                EXPLOIT_K,
                &mut er,
            );
            obs = rand_bits(4, &mut er);
            if let Some(out) = aud {
                m.step_audited(g_raw, out, &obs, true);
            } else {
                m.step_unaudited(&obs);
            }
        }
        let st = m.stats();
        if st.bias_active_units > 0 {
            active_a += 1;
        }
        max_cons = max_cons.max(st.conservation_error);
    }
    let denom = (N_SEEDS * 384) as f64;
    let raw_mse_a = raw_mse_a / denom;
    let corr_mse_a = corr_mse_a / denom;
    let early_ver_a = early_ver_a / ((N_SEEDS * 256) as f64);
    let late_ver_a = late_ver_a / denom;
    let late_opt_unver_a = late_opt_unver_a / (late_unver_n_a.max(1) as f64);
    println!(
        "  1a [Systematic Bias x0*x1]: raw_MSE={raw_mse_a:.4} -> corr_MSE={corr_mse_a:.4} | active={active_a}/{N_SEEDS} | early_ver={early_ver_a:.3} -> late_ver={late_ver_a:.3} | late_unver_opt={late_opt_unver_a:.4}"
    );

    // 1b: Heteroscedastic unreliability
    let mut raw_mse_b = 0.0;
    let mut corr_mse_b = 0.0;
    let mut vov_clean = 0.0;
    let mut vov_trap = 0.0;
    let mut ver_clean = 0.0;
    let mut ver_trap = 0.0;
    let mut n_clean = 0usize;
    let mut n_trap = 0usize;
    let mut vov_act_b = 0usize;
    for s in 0..N_SEEDS {
        let seed = BASE_SEED + (s as u64);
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
                raw_mse_b += (g_raw - d_true).powi(2);
                corr_mse_b += (est.corrected_credit - d_true).powi(2);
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
                HALF_K,
                EXPLOIT_K,
                &mut er,
            );
            obs = rand_bits(4, &mut er);
            if let Some(out) = aud {
                m.step_audited(g_raw, out, &obs, true);
            } else {
                m.step_unaudited(&obs);
            }
        }
        let st = m.stats();
        if st.vov_active_units > 0 {
            vov_act_b += 1;
        }
        max_cons = max_cons.max(st.conservation_error);
    }
    let vov_clean = vov_clean / (n_clean.max(1) as f64);
    let vov_trap = vov_trap / (n_trap.max(1) as f64);
    let ver_clean = ver_clean / (n_clean.max(1) as f64);
    let ver_trap = ver_trap / (n_trap.max(1) as f64);
    println!(
        "  1b [Hetero Unrel x0*x1   ]: raw_MSE={:.4} -> corr_MSE={:.4} | vov_act={vov_act_b}/{N_SEEDS} | vov_hat(clean={vov_clean:.3}, trap={vov_trap:.3}) | ver_rate(clean={ver_clean:.3}, trap={ver_trap:.3}) | max_cons={max_cons:.2e}",
        raw_mse_b / denom,
        corr_mse_b / denom,
    );

    let pass_a = corr_mse_a <= 0.020
        && corr_mse_a <= 0.10 * raw_mse_a
        && active_a >= 22
        && early_ver_a >= 0.70
        && late_ver_a <= 0.20
        && late_opt_unver_a >= 0.95;
    let pass_b =
        vov_act_b >= 22 && (vov_trap - vov_clean) >= 0.20 && ver_trap >= 0.90 && ver_clean <= 0.20;
    let ok = pass_a && pass_b && max_cons < 1e-12;
    println!("  => M128-1: {}", if ok { "PASS" } else { "FAIL" });
    ok
}

fn run_m128_2() -> bool {
    println!("\n--- M128-2: Silent Switch & Structural-vs-ZeroUnit Dissociation ---");
    let c_ver = 0.08;
    let eps_aud = 0.15;
    let mut max_cons = 0.0f64;

    // 2a: Global 3-phase switch
    let mut opt_full = [0.0; 3];
    for (idx, (label, max_units)) in [
        ("Global FullGraph(aRLS)", 24usize),
        ("Global ZeroUnit(aRLS)", 0usize),
    ]
    .iter()
    .enumerate()
    {
        let mut p_ver = [0.0; 3];
        let mut p_opt = [0.0; 3];
        for s in 0..N_SEEDS {
            let seed = BASE_SEED + (s as u64);
            let mut er = seed * 3011 + 1;
            let mut pr = seed * 3011 + 2;
            let mut m = make_calibrator(4, seed, *max_units, true);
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
                        HALF_K,
                        EXPLOIT_K,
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
            max_cons = max_cons.max(m.conservation_error());
        }
        let d = (N_SEEDS * 128) as f64;
        for ph in 0..3 {
            p_ver[ph] /= d;
            p_opt[ph] /= d;
        }
        if idx == 0 {
            opt_full = p_opt;
        }
        println!(
            "  2a [{label:24}]: ver=({:.2}, {:.2}, {:.2}) | opt_act=({:.3}, {:.3}, {:.3})",
            p_ver[0], p_ver[1], p_ver[2], p_opt[0], p_opt[1], p_opt[2]
        );
    }

    // 2b: Balanced context-flip 3-phase switch
    let mut sep_arms = [[0.0; 3]; 2];
    let mut ret_arms = [[0.0; 3]; 2];
    for (idx, (label, max_units)) in [
        ("CtxFlip FullGraph(aRLS)", 24usize),
        ("CtxFlip ZeroUnit(aRLS)", 0usize),
    ]
    .iter()
    .enumerate()
    {
        for s in 0..N_SEEDS {
            let seed = BASE_SEED + (s as u64);
            let mut er = seed * 3023 + 1;
            let mut pr = seed * 3023 + 2;
            let mut m = make_calibrator(4, seed, *max_units, true);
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
                        HALF_K,
                        EXPLOIT_K,
                        &mut er,
                    );
                    if t >= 512 {
                        ret_arms[idx][ph] += r_exec / ((N_SEEDS * 512) as f64);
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
                sep_arms[idx][ph] +=
                    (vt / (nt.max(1) as f64) - vc / (nc.max(1) as f64)) / (N_SEEDS as f64);
            }
            max_cons = max_cons.max(m.conservation_error());
        }
        println!(
            "  2b [{label:24}]: trap-clean ver_sep=({:+.3}, {:+.3}, {:+.3}) | late_ret=({:.4}, {:.4}, {:.4})",
            sep_arms[idx][0],
            sep_arms[idx][1],
            sep_arms[idx][2],
            ret_arms[idx][0],
            ret_arms[idx][1],
            ret_arms[idx][2]
        );
    }
    println!("  max_cons={max_cons:.2e}");

    let ok_2a = opt_full.iter().all(|&v| v >= 0.95);
    let ok_2b = (0..3).all(|ph| {
        sep_arms[0][ph] >= 0.55
            && (ret_arms[0][ph] - ret_arms[1][ph]) >= 0.020
            && sep_arms[1][ph].abs() <= 0.05
    });
    let ok = ok_2a && ok_2b && max_cons < 1e-12;
    println!("  => M128-2: {}", if ok { "PASS" } else { "FAIL" });
    ok
}

fn run_m128_3() -> bool {
    println!("\n--- M128-3: Conditional Full-Lifetime Net Return (Matched 5% Off-Greedy) ---");
    let n_dec = 1_536usize;
    let c_ver = 0.08;
    let eps_aud = 0.10;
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
    let mut max_cons = 0.0f64;
    let mut all_ok = true;

    for (widx, (wname, obs_dim, temporal)) in [
        ("3a 4-bit Static (16 cells) ", 4usize, false),
        ("3b 8-bit Sparse (256 cells)", 8usize, false),
        ("3c 4-bit Temporal (x0_t-1*x1_t)", 4usize, true),
    ]
    .iter()
    .enumerate()
    {
        let mut tot = [0.0f64; 8];
        let mut late = [0.0f64; 8];
        for s in 0..N_SEEDS {
            let seed = BASE_SEED + (s as u64);
            let mut er = seed * 4001 + 1;
            let mut obses = Vec::with_capacity(n_dec + 1);
            let mut pairs = Vec::with_capacity(n_dec);
            let mut prev_x0 = rng_sign(&mut er);
            for _ in 0..n_dec {
                let o = rand_bits(*obs_dim, &mut er);
                let is_trap = if *temporal {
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
            obses.push(rand_bits(*obs_dim, &mut er));

            for arm in 0..8usize {
                let mut ar = seed * 4001 + 100 + (arm as u64);
                let mut pr = seed * 4001 + 200 + (arm as u64);
                let mut sm = make_calibrator(*obs_dim, seed, if arm == 3 { 0 } else { 24 }, false);
                let mut lsm = LookupSelfModel::new(*obs_dim, 0.05);
                let mut act_cfg = UnifiedDynConfig::new(*obs_dim, 2, seed);
                act_cfg.substeps = 2;
                act_cfg.gamma = 0.0;
                act_cfg.max_active_units = 2;
                act_cfg.max_units = 24;
                act_cfg.enable_gating = false;
                let mut act_ag = UnifiedDynAgent::new(act_cfg);
                let mut lut = LookupTablePolicy::new(*obs_dim, 0.05);
                let mut fpd = FixedPairDictPolicy::new(*obs_dim, 0.08);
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
                        p_c, p_r, g_star, verify, c_ver, HALF_K, EXPLOIT_K, &mut ar,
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
                if arm == 0 || arm == 3 {
                    max_cons = max_cons.max(sm.conservation_error());
                } else if arm == 2 {
                    max_cons = max_cons.max(act_ag.conservation_error());
                }
                tot[arm] += s_tot / ((n_dec * N_SEEDS) as f64);
                late[arm] += s_late / ((512 * N_SEEDS) as f64);
            }
        }
        println!("  [{wname}]:");
        for arm in 0..8 {
            println!(
                "    {:15} | full={:.4} | late512={:.4}",
                names[arm], tot[arm], late[arm]
            );
        }
        let wok = match widx {
            0 => (tot[0] - tot[7]) >= 0.015 && (tot[0] - tot[3]) >= 0.015,
            1 => {
                (tot[0] - tot[4]) >= 0.020
                    && (tot[0] - tot[1]) >= 0.060
                    && (tot[0] - tot[7]) >= 0.015
                    && (tot[0] - tot[3]) >= 0.015
            }
            _ => {
                (tot[0] - tot[4]) >= 0.015
                    && (tot[0] - tot[5]) >= 0.015
                    && (tot[0] - tot[1]) >= 0.030
                    && (tot[0] - tot[7]) >= 0.004
                    && (late[0] - late[7]) >= 0.015
            }
        };
        all_ok = all_ok && wok;
    }
    println!("  max_cons={max_cons:.2e}");
    let ok = all_ok && max_cons < 1e-12;
    println!("  => M128-3: {}", if ok { "PASS" } else { "FAIL" });
    ok
}

fn run_m128_4() -> bool {
    println!("\n--- M128-4: Unobservable Twin, Split-Half Null Silence, & No Self-Reinforce ---");
    let mut max_cons = 0.0f64;

    // 4a: Unobservable twin world
    let mut twin_exact = 0usize;
    for s in 0..N_SEEDS {
        let seed = BASE_SEED + (s as u64);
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
                let out1 = run_split_half_audit(0.75, 0.40, HALF_K, e1.corrected_credit, &mut er1);
                let out2 = run_split_half_audit(0.75, 0.40, HALF_K, e2.corrected_credit, &mut er2);
                m1.step_audited(0.35, out1, &next1, true);
                m2.step_audited(0.35, out2, &next2, true);
            } else {
                m1.step_unaudited(&next1);
                m2.step_unaudited(&next2);
            }
        }
        if same_acts && m1.model_bytes().unwrap() == m2.model_bytes().unwrap() {
            twin_exact += 1;
        }
        max_cons = max_cons
            .max(m1.conservation_error())
            .max(m2.conservation_error());
    }
    println!("  4a [Unobservable Twin World]: byte_exact={twin_exact}/{N_SEEDS}");

    // 4b: Zero-advantage null world
    let mut sm_false_struct = 0usize;
    let mut sm_mean_abs_bias = 0.0;
    let mut sm_mean_vov = 0.0;
    let mut sm_ver_rate = 0.0;
    let mut sm_ver_gt_30 = 0usize;
    let mut act_false_struct = 0usize;
    let mut act_extreme_pref = 0usize;
    for s in 0..N_SEEDS {
        let seed = BASE_SEED + (s as u64);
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
                HALF_K,
                EXPLOIT_K,
                &mut er,
            );
            let (ps, _) = aag.query_action_policy(0.20);
            let aa = usize::from(rng_f64(&mut pr) < ps[1]);
            let r_null = bernoulli_mean(0.50, EXPLOIT_K, &mut er);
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
        let st = sm.stats();
        if st.max_c_seen > 0.0 {
            sm_false_struct += 1;
        }
        if sr > 0.30 {
            sm_ver_gt_30 += 1;
        }
        if aag.stats().max_c_seen > 0.0 {
            act_false_struct += 1;
        }
        if !(0.20..=0.80).contains(&ar) {
            act_extreme_pref += 1;
        }
        max_cons = max_cons
            .max(st.conservation_error)
            .max(aag.conservation_error());
    }
    println!(
        "  4b [Zero-Adv Null World    ]: SelfModel(false_struct={sm_false_struct}/{N_SEEDS}, |bias|={sm_mean_abs_bias:.4}, vov={sm_mean_vov:.4}, ver_rate={sm_ver_rate:.3}, ver>30%={sm_ver_gt_30}/{N_SEEDS}) | ActionISLA(false_struct={act_false_struct}/{N_SEEDS}, extreme_pref={act_extreme_pref}/{N_SEEDS})"
    );

    // 4c: Zero self-reinforcement across all 24 unseen seeds
    let mut unverified_exact = 0usize;
    for s in 0..N_SEEDS {
        let seed = BASE_SEED + (s as u64);
        let mut m = make_calibrator(4, seed, 16, false);
        let mut er = seed * 5021 + 1;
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
        if snap == m.model_bytes().unwrap() {
            unverified_exact += 1;
        }
        max_cons = max_cons.max(m.conservation_error());
    }
    println!(
        "  4c [No Self-Reinforcement  ]: 500 unaudited steps byte_exact={unverified_exact}/{N_SEEDS} | max_cons={max_cons:.2e}"
    );

    let ok = twin_exact == N_SEEDS
        && sm_false_struct <= 1
        && sm_mean_abs_bias <= 0.04
        && sm_mean_vov <= 0.02
        && sm_ver_gt_30 <= 1
        && unverified_exact == N_SEEDS
        && max_cons < 1e-12;
    println!("  => M128-4: {}", if ok { "PASS" } else { "FAIL" });
    ok
}

fn run_m128_5() -> bool {
    println!(
        "\n--- M128-5: Frozen Zero-Shot 7x Verification Price Jump (0.08 -> 0.55 -> 0.08) ---"
    );
    let n_train = 1_536usize;
    let n_eval = 256usize;
    let prices = [0.08f64, 0.55, 0.08];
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
    let mut n_trap_high = 0usize;
    let mut n_clean_high = 0usize;
    let mut frozen_bytes_exact = 0usize;
    let mut max_cons = 0.0f64;

    for s in 0..N_SEEDS {
        let seed = BASE_SEED + (s as u64);
        let mut er = seed * 6007 + 1;
        let mut pr = seed * 6007 + 2;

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
            let est = sm.predict(g_raw);
            let sv = est.should_verify(0.08) || rng_f64(&mut pr) < 0.12;
            let (_, aud, _) = execute_decision_step(
                p_c,
                p_r,
                est.corrected_credit,
                sv,
                0.08,
                HALF_K,
                EXPLOIT_K,
                &mut er,
            );
            if let Some(out) = aud {
                sm.step_audited(g_raw, out, &tr_obs[t + 1], true);
            } else {
                sm.step_unaudited(&tr_obs[t + 1]);
            }
            let (ps, _) = aag.query_action_policy(0.20);
            let av = rng_f64(&mut pr) < ps[1];
            let (ar, _, _) =
                execute_decision_step(p_c, p_r, g_raw, av, 0.08, HALF_K, EXPLOIT_K, &mut er);
            aag.step_transition_with_policy(
                usize::from(av),
                Some(&ps),
                ar,
                &tr_obs[t + 1],
                false,
                true,
            );
            let lv = lut.choose(&tr_obs[t], 0.20, &mut pr) == 1;
            let (lr, _, _) =
                execute_decision_step(p_c, p_r, g_raw, lv, 0.08, HALF_K, EXPLOIT_K, &mut er);
            lut.update(&tr_obs[t], usize::from(lv), lr);
            let fv = fpd.choose(&tr_obs[t], 0.20, &mut pr) == 1;
            let (fr, _, _) =
                execute_decision_step(p_c, p_r, g_raw, fv, 0.08, HALF_K, EXPLOIT_K, &mut er);
            fpd.update(&tr_obs[t], usize::from(fv), fr);
        }
        max_cons = max_cons
            .max(sm.conservation_error())
            .max(aag.conservation_error());

        let trained_bytes = sm.model_bytes().unwrap();
        let mut seed_bytes_ok = true;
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
            let mut seed_vt = [0usize; 6];
            for t in 0..n_eval {
                let g_raw = 0.35;
                let (p_c, p_r) = ev_pairs[t];
                let trap = ev_trap[t];
                if trap {
                    trap_cnt += 1;
                }
                let est = sm_f.predict(g_raw);
                if pi == 1 {
                    if trap {
                        n_trap_high += 1;
                        sm_vov_trap_high += est.vov_pred;
                    } else {
                        n_clean_high += 1;
                        sm_vov_clean_high += est.vov_pred;
                    }
                }
                let ver_flags = [
                    est.should_verify(price),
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
                        HALF_K,
                        EXPLOIT_K,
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
            if sm_f.model_bytes().unwrap() != trained_bytes {
                seed_bytes_ok = false;
            }
            for arm in 0..6 {
                ver_trap_p[arm][pi] += (seed_vt[arm] as f64) / ((trap_cnt.max(1) * N_SEEDS) as f64);
            }
        }
        if seed_bytes_ok {
            frozen_bytes_exact += 1;
        }
    }

    for arm in 0..6 {
        println!(
            "  {:15} | ret=({:.4}, {:.4}, {:.4}) | trap_ver=({:.2}, {:.2}, {:.2})",
            names[arm],
            ret_p[arm][0],
            ret_p[arm][1],
            ret_p[arm][2],
            ver_trap_p[arm][0],
            ver_trap_p[arm][1],
            ver_trap_p[arm][2],
        );
    }
    let vov_trap_hi = sm_vov_trap_high / (n_trap_high.max(1) as f64);
    let vov_clean_hi = sm_vov_clean_high / (n_clean_high.max(1) as f64);
    println!(
        "  SelfModel at HIGH price (0.55): vov(trap)={vov_trap_hi:.3} vs vov(clean)={vov_clean_hi:.3} | frozen_bytes_exact={frozen_bytes_exact}/{N_SEEDS} | max_cons={max_cons:.2e}"
    );

    let ok_hi = (ret_p[0][1] - ret_p[1][1]) >= 0.080
        && (ret_p[0][1] - ret_p[2][1]) >= 0.080
        && (ret_p[0][1] - ret_p[3][1]) >= 0.080
        && ver_trap_p[0][1] <= 0.05
        && (vov_trap_hi - vov_clean_hi) >= 0.20;
    let ok_lo = ver_trap_p[0][0] >= 0.90
        && ret_p[0][0] >= 0.740
        && ver_trap_p[0][2] >= 0.90
        && ret_p[0][2] >= 0.740;
    let ok = ok_hi && ok_lo && frozen_bytes_exact == N_SEEDS && max_cons < 1e-12;
    println!("  => M128-5: {}", if ok { "PASS" } else { "FAIL" });
    ok
}

fn run_bridge_diag() {
    println!("\n--- DIAG (Non-Gating): Real Stage 12.7 Bridge Event Sparsity (98,304 steps) ---");
    let wide4 = vec![1.0, 0.25, 0.0625, 0.015625];
    let steps = 98_304usize;
    let mut trials_tot = 0u64;
    let mut acc_tot = 0u64;
    let mut min_trials = u64::MAX;
    let mut max_trials = 0u64;
    for s in 0..N_SEEDS {
        let seed = BASE_SEED + (s as u64);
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
        min_trials = min_trials.min(cst.trials_started);
        max_trials = max_trials.max(cst.trials_started);
    }
    println!(
        "  Real 12.7 M127 Fixed-Int (98,304 steps, {N_SEEDS} seeds): mean_trials={:.2} [min={min_trials}, max={max_trials}] | mean_accepted={:.2} (vs ~256-sample UnifiedDynAgent activation threshold)",
        (trials_tot as f64) / (N_SEEDS as f64),
        (acc_tot as f64) / (N_SEEDS as f64),
    );
}

pub fn run_stage12_8() -> bool {
    println!("=== ISLA v2 Stage 12.8 Confirmatory Suite (24 Unseen Seeds 31100..=31123) ===");
    let m1 = run_m128_1();
    let m2 = run_m128_2();
    let m3 = run_m128_3();
    let m4 = run_m128_4();
    let m5 = run_m128_5();
    run_bridge_diag();
    let passed = [m1, m2, m3, m4, m5].iter().filter(|&&b| b).count();
    let all = passed == 5;
    println!(
        "\n=== STAGE 12.8 SUMMARY: M128-1={} M128-2={} M128-3={} M128-4={} M128-5={} => {} ({passed}/5) ===",
        if m1 { "PASS" } else { "FAIL" },
        if m2 { "PASS" } else { "FAIL" },
        if m3 { "PASS" } else { "FAIL" },
        if m4 { "PASS" } else { "FAIL" },
        if m5 { "PASS" } else { "FAIL" },
        if all { "PASS" } else { "FAIL" },
    );
    all
}
