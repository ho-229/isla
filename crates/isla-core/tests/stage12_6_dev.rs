//! Stage 12.6 Round-2 development probes on strictly disjoint dev seeds (`8700..=8789`).
//! Confirmatory unseen seeds (`30900..=30923`) are NEVER touched here.
//!
//! Directly tests the 5 scientific questions for Stage 12.6:
//! - `dev126_1_wn_silence_and_weak_signal`:
//!     White-noise silence (fair 50/50 + 5% sparse skewed) + genuine weak-signal detection (60/40)
//!     + exact reward-scale invariance (1e-3x / 1x / 1e+3x).
//! - `dev126_2_plasticity_swap_component_decomposition`:
//!     Component-level causal swap decomposition (`beta`-only, `P`-only, `(P, beta)`, full) with
//!     bit-exact step-1 identity + truly continuous-stream unit `alpha` 2x2 swap.
//! - `dev126_3_adaptive_rls_vs_strong_fixed_lambdas`:
//!     Adaptive RLS vs 5 strong fixed-lambda controls `{0.92, 0.96, 0.99, 0.997, 0.9992}` over
//!     FULL-LIFETIME cumulative real return (zero skipped ticks) on fast-flip, high-noise stationary
//!     (60/40), and both bidirectional orders (`Flip -> Noisy40` and `Noisy40 -> Flip`).
//! - `dev126_4_adaptive_alpha_vs_equal_range_pools`:
//!     Local `m - v` alpha adaptation vs equal-range 4-tier `[1, 1/4, 1/16, 1/64]` and 7-tier fixed
//!     pools across in-range `F <-> M31`, beyond-grid `F <-> M127`, 4-ch distractor search, and
//!     stable non-switching environments (full 32,768-step lifetime net return).

use isla_core::{SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig};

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

fn sample_from_probs(probs: &[f64], pr: &mut u64) -> usize {
    let u = rng_f64(pr);
    let mut acc = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if u < acc {
            return i;
        }
    }
    probs.len().saturating_sub(1)
}

#[test]
fn dev126_1_wn_silence_and_weak_signal() {
    // 1. Fair 50/50 & 5% sparse skewed 5-ch 3-action full-policy + active_probe WN silence (24 seeds).
    for (label, sparse, adapt) in [
        ("fair50 base", false, false),
        ("fair50 adapt", false, true),
        ("sparse5% adapt", true, true),
    ] {
        let mut silent = 0usize;
        let mut probe_sum = 0.0;
        let mut max_cons = 0.0f64;
        for s in 0..24u64 {
            let seed = 8700 + s;
            let mut env = seed * 6007 + 1;
            let mut pol = seed * 6007 + 2;
            let mut cfg = UnifiedDynConfig::new(5, 3, seed);
            cfg.enable_active_probe = true;
            cfg.enable_adaptive_rls = adapt;
            cfg.enable_adaptive_alpha = adapt;
            let mut wn = UnifiedDynAgent::new(cfg);
            let rand5 = |r: &mut u64| {
                [
                    rng_sign(r),
                    rng_sign(r),
                    rng_sign(r),
                    rng_sign(r),
                    rng_sign(r),
                ]
            };
            let o0 = rand5(&mut env);
            wn.step_observe(&o0, None);
            let mut pcnt = 0usize;
            for _ in 0..6_000 {
                let (probs, probed) = wn.query_action_policy(0.20);
                if probed {
                    pcnt += 1;
                }
                let a = sample_from_probs(&probs, &mut pol);
                let r = if sparse {
                    if rng_f64(&mut env) < 0.05 { 1.0 } else { 0.0 }
                } else if (rng_u64(&mut env) & 1) == 0 {
                    1.0
                } else {
                    0.0
                };
                let no = rand5(&mut env);
                wn.step_transition_with_policy(a, Some(&probs), r, &no, false, true);
                assert!(wn.active_set_consistent());
            }
            max_cons = max_cons.max(wn.conservation_error());
            probe_sum += (pcnt as f64) / 6_000.0;
            let st = wn.stats();
            if st.max_c_seen == 0.0
                && st.active_steps_total == 0
                && st.swaps_total == 0
                && st.ext_injected_total <= 1e-9
            {
                silent += 1;
            }
        }
        let m_probe = probe_sum / 24.0;
        eprintln!(
            "  dev126_1 [WN {label}]: silent={silent}/24 probe_rate={m_probe:.5} max_cons={max_cons:.2e}"
        );
        assert!(silent >= 23, "WN silence failed for {label}: {silent}/24");
        assert!(m_probe <= 0.005);
        assert!(max_cons < 1e-12);
    }

    // 2. Genuine weak-signal detection (65/35 & 70/30 Bernoulli noisy action effect, 5-ch with 4 distractors,
    //    12 dev seeds, 12,000 steps) to prove empirical variance floor does NOT blind real weak signals!
    for (p_hi, eps) in [(0.60, 0.50), (0.65, 0.25), (0.70, 0.20)] {
        for (label, adapt) in [("base", false), ("adapt_rls+alpha", true)] {
            let mut active_ok = 0usize;
            let mut acc_sum = 0.0;
            let mut max_cons = 0.0f64;
            for s in 0..12u64 {
                let seed = 8700 + s;
                let mut env = seed * 6133 + 1;
                let mut pol = seed * 6133 + 2;
                let mut cfg = UnifiedDynConfig::new(5, 2, seed);
                cfg.enable_adaptive_rls = adapt;
                cfg.enable_adaptive_alpha = adapt;
                let mut ag = UnifiedDynAgent::new(cfg);
                let rand5 = |r: &mut u64| {
                    [
                        rng_sign(r),
                        rng_sign(r),
                        rng_sign(r),
                        rng_sign(r),
                        rng_sign(r),
                    ]
                };
                let mut x = rand5(&mut env);
                ag.step_observe(&x, None);
                for _ in 0..12_000 {
                    let (probs, _) = ag.query_action_policy(eps);
                    let a = sample_from_probs(&probs, &mut pol);
                    let right = (a == 1) == (x[0] > 0.0);
                    let p_rew = if right { p_hi } else { 1.0 - p_hi };
                    let r = if rng_f64(&mut env) < p_rew { 1.0 } else { 0.0 };
                    x = rand5(&mut env);
                    ag.step_transition_with_policy(a, Some(&probs), r, &x, false, true);
                    assert!(ag.active_set_consistent());
                }
                max_cons = max_cons.max(ag.conservation_error());
                if ag.stats().active_unit_count > 0 {
                    active_ok += 1;
                }
                let mut fz = ag.clone();
                fz.reset_episode();
                let mut er = seed * 6133 + 99;
                let mut fx = rand5(&mut er);
                fz.step_observe(&fx, None);
                let mut ok = 0usize;
                for _ in 0..1_000 {
                    let a = fz.query_action().unwrap_or(0);
                    if (a == 1) == (fx[0] > 0.0) {
                        ok += 1;
                    }
                    fx = rand5(&mut er);
                    fz.step_transition(a, 0.0, &fx, false, false);
                }
                acc_sum += (ok as f64) / 1_000.0;
            }
            eprintln!(
                "  dev126_1 [Weak {p_hi:.2}/{:.2} eps={eps:.2} 5ch {label}]: active={active_ok}/12 frozen_acc={:.4} max_cons={max_cons:.2e}",
                1.0 - p_hi,
                acc_sum / 12.0
            );
        }
    }

    // 3. Exact reward-scale invariance (1e-3x, 1x, 1e+3x).
    let mut lam_by_scale = Vec::new();
    let mut alpha_by_scale = Vec::new();
    for scale in [1e-3f64, 1.0, 1e3] {
        let seed = 8723u64;
        let mut cfg = UnifiedDynConfig::new(2, 2, seed);
        cfg.substeps = 1;
        cfg.enable_evolution = false;
        cfg.enable_adaptive_rls = true;
        cfg.enable_adaptive_alpha = true;
        let mut ag = UnifiedDynAgent::new(cfg);
        let uid = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            0.25,
            true,
        );
        let mut env = seed * 9001 + 1;
        let mut pol = seed * 9001 + 2;
        let mut hist = vec![0.0f64; 31];
        let mut y = rng_sign(&mut env);
        hist[0] = y;
        ag.step_observe(&[y, rng_sign(&mut env)], None);
        for t in 1..4_000usize {
            let probs = [0.5, 0.5];
            let a = sample_from_probs(&probs, &mut pol);
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let maj = if hist.iter().sum::<f64>() >= 0.0 {
                1.0
            } else {
                -1.0
            };
            let r = scale * (0.5 + 0.5 * a_sign * maj);
            y = rng_sign(&mut env);
            hist[t % 31] = y;
            ag.step_transition_with_policy(
                a,
                Some(&probs),
                r,
                &[y, rng_sign(&mut env)],
                false,
                true,
            );
        }
        let lams = ag.readout_lambdas();
        lam_by_scale.push(0.5 * (lams[0] + lams[1]));
        alpha_by_scale.push(ag.unit_alpha(uid).unwrap());
    }
    let lam_spread = (lam_by_scale[0] - lam_by_scale[1])
        .abs()
        .max((lam_by_scale[2] - lam_by_scale[1]).abs());
    let alpha_spread = (alpha_by_scale[0] - alpha_by_scale[1])
        .abs()
        .max((alpha_by_scale[2] - alpha_by_scale[1]).abs());
    eprintln!(
        "  dev126_1 [Scale invariance 1e-3 / 1 / 1e+3]: lam_spread={lam_spread:.2e} alpha_spread={alpha_spread:.2e}"
    );
    assert!(lam_spread < 1e-12);
    assert!(alpha_spread < 1e-12);
}

fn make_rls_agent(
    seed: u64,
    n_units: usize,
    adaptive_rls: bool,
    fixed_lam: f64,
) -> UnifiedDynAgent {
    let obs_dim = (n_units + 1).max(2);
    let mut cfg = UnifiedDynConfig::new(obs_dim, 2, seed);
    cfg.enable_evolution = false;
    cfg.enable_adaptive_rls = adaptive_rls;
    cfg.readout_lambda = fixed_lam;
    let mut ag = UnifiedDynAgent::new(cfg);
    // Unit 0: signal `x0 * x1`; extra units (if n_units > 1): independent distractor channels `x_i`.
    let _ = ag.add_unit(
        SignedSrc::new(Src::Obs(0), false),
        SignedSrc::new(Src::Obs(1), false),
        SignedSrc::ONE,
        1.0,
        true,
    );
    for u in 1..n_units {
        let _ = ag.add_unit(
            SignedSrc::new(Src::Obs(1 + u), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
    }
    ag
}

fn run_rls_regime(
    ag: &mut UnifiedDynAgent,
    env: &mut u64,
    pol: &mut u64,
    obs_dim: usize,
    regime: u8,
    steps: usize,
    eps: f64,
    cur_x: &mut Vec<f64>,
) -> f64 {
    // Regimes:
    //   0: Flip200 (deterministic +/-0.25 around 0.5, flips every 200 steps, ends +1 if steps%400==0)
    //   1: Noisy20% (stationary +1, 20% independent sign flips, +/-0.25)
    //   2: Noisy40% (stationary 60/40 Bernoulli {0, 1}, SNR = 0.20)
    //   3: SustainedFlip (-1 deterministic +/-0.25)
    //   4: Blip40ThenNoisy20 (40 steps -1, 160 steps +1 with 20% noise; FULL 200 steps)
    let mut rsum = 0.0;
    for t in 0..steps {
        let (probs, _) = ag.query_action_policy(eps);
        let a = sample_from_probs(&probs, pol);
        let a_sign = if a == 1 { 1.0 } else { -1.0 };
        let sig = cur_x[0] * cur_x[1];
        let r = match regime {
            0 => {
                let law = if ((t / 200) % 2) == 1 { 1.0 } else { -1.0 };
                0.5 + 0.25 * law * a_sign * sig
            }
            1 => {
                let law = if rng_f64(env) < 0.20 { -1.0 } else { 1.0 };
                0.5 + 0.25 * law * a_sign * sig
            }
            2 => {
                let right = a_sign * sig > 0.0;
                let p = if right { 0.60 } else { 0.40 };
                if rng_f64(env) < p { 1.0 } else { 0.0 }
            }
            3 => 0.5 - 0.25 * a_sign * sig,
            _ => {
                let law = if t < 40 {
                    -1.0
                } else if rng_f64(env) < 0.20 {
                    -1.0
                } else {
                    1.0
                };
                0.5 + 0.25 * law * a_sign * sig
            }
        };
        rsum += r;
        for v in cur_x.iter_mut().take(obs_dim) {
            *v = rng_sign(env);
        }
        ag.step_transition_with_policy(a, Some(&probs), r, cur_x, false, true);
    }
    rsum / (steps as f64)
}

#[derive(Clone, Copy)]
enum FmWorld {
    Fast,
    Maj31,
    Maj127,
}

#[derive(Clone)]
struct FmStream {
    rng: u64,
    buf: Vec<f64>,
    pos: usize,
}

impl FmStream {
    fn new(seed: u64) -> Self {
        let mut s = Self {
            rng: seed,
            buf: vec![0.0; 256],
            pos: 0,
        };
        for _ in 0..160 {
            let _ = s.next_bit();
        }
        s
    }

    fn next_bit(&mut self) -> f64 {
        let y = rng_sign(&mut self.rng);
        self.pos = (self.pos + 1) % self.buf.len();
        self.buf[self.pos] = y;
        y
    }

    fn current_bit(&self) -> f64 {
        self.buf[self.pos]
    }

    fn target(&self, w: FmWorld) -> f64 {
        let len = self.buf.len();
        match w {
            FmWorld::Fast => self.buf[self.pos],
            FmWorld::Maj31 => {
                let mut sum = 0.0;
                for k in 0..31 {
                    sum += self.buf[(self.pos + len - k) % len];
                }
                if sum >= 0.0 { 1.0 } else { -1.0 }
            }
            FmWorld::Maj127 => {
                let mut sum = 0.0;
                for k in 0..127 {
                    sum += self.buf[(self.pos + len - k) % len];
                }
                if sum >= 0.0 { 1.0 } else { -1.0 }
            }
        }
    }
}

fn run_fm_phase_ch(
    ag: &mut UnifiedDynAgent,
    stream: &mut FmStream,
    dist_rng: &mut u64,
    pol: &mut u64,
    obs_dim: usize,
    world: FmWorld,
    steps: usize,
    eps: f64,
) -> (f64, f64) {
    let mut r_all = 0.0;
    let mut r_tail = 0.0;
    let tail_start = steps.saturating_sub(4_096);
    let mut obs = vec![0.0; obs_dim];
    for t in 0..steps {
        let (probs, _) = ag.query_action_policy(eps);
        let a = sample_from_probs(&probs, pol);
        let a_sign = if a == 1 { 1.0 } else { -1.0 };
        let tgt = stream.target(world);
        let r = if a_sign == tgt { 1.0 } else { 0.0 };
        r_all += r;
        if t >= tail_start {
            r_tail += r;
        }
        obs[0] = stream.next_bit();
        for v in obs.iter_mut().skip(1) {
            *v = rng_sign(dist_rng);
        }
        ag.step_transition_with_policy(a, Some(&probs), r, &obs, false, true);
    }
    (
        r_all / (steps as f64),
        r_tail / (steps - tail_start).max(1) as f64,
    )
}

#[test]
fn dev126_2_plasticity_swap_component_decomposition() {
    // Part A: Component-level causal decomposition of readout plasticity swap (16 seeds).
    let n_seeds = 16usize;
    let mut comp_ret = [0.0f64; 5]; // [W2-own, +beta, +P, +(P,beta), +full]
    let comp_names = [
        "W2-own",
        "+beta_only",
        "+P_only",
        "+(P,beta)",
        "+full(P,h,b,e2)",
    ];

    for s in 0..n_seeds {
        let seed = 8724 + (s as u64);
        let mut ag_w1 = make_rls_agent(seed, 1, true, 0.9992);
        let mut ag_w2 = make_rls_agent(seed, 1, true, 0.9992);
        let mut e1 = seed * 9101 + 1;
        let mut p1 = seed * 9101 + 2;
        let mut x1 = vec![rng_sign(&mut e1), rng_sign(&mut e1)];
        ag_w1.step_observe(&x1, None);
        let _ = run_rls_regime(&mut ag_w1, &mut e1, &mut p1, 2, 0, 4_000, 0.10, &mut x1);

        let mut e2 = seed * 9101 + 1;
        let mut p2 = seed * 9101 + 2;
        let mut x2 = vec![rng_sign(&mut e2), rng_sign(&mut e2)];
        ag_w2.step_observe(&x2, None);
        let _ = run_rls_regime(&mut ag_w2, &mut e2, &mut p2, 2, 1, 4_000, 0.10, &mut x2);

        let base_q = ag_w2.query_q_values();
        let base_a = ag_w2.query_action();
        let mut variants = [
            ag_w2.clone(),
            ag_w2.clone(),
            ag_w2.clone(),
            ag_w2.clone(),
            ag_w2.clone(),
        ];
        variants[1].swap_readout_beta_only_from(&ag_w1);
        variants[2].swap_readout_p_only_from(&ag_w1);
        variants[3].swap_readout_p_and_beta_from(&ag_w1);
        variants[4].swap_readout_plasticity_from(&ag_w1);

        for (vi, v) in variants.iter_mut().enumerate() {
            assert_eq!(v.query_q_values(), base_q);
            assert_eq!(v.query_action(), base_a);
            let mut ef = seed * 9101 + 70;
            let mut pf = seed * 9101 + 71;
            let mut xf = x2.clone();
            comp_ret[vi] += run_rls_regime(v, &mut ef, &mut pf, 2, 3, 400, 0.05, &mut xf);
        }
    }
    let nf = n_seeds as f64;
    eprintln!("  dev126_2A [Readout swap component decomposition on 400-Flip (fixed w=W2)]:");
    for i in 0..5 {
        eprintln!(
            "    {:18} | ret={:.5} (delta vs W2-own = {:+.5})",
            comp_names[i],
            comp_ret[i] / nf,
            (comp_ret[i] - comp_ret[0]) / nf
        );
    }

    // Part B: Truly CONTINUOUS-STREAM unit alpha 2x2 swap (NO FmStream reset at swap!).
    let m_seeds = 16usize;
    let mut swap_ret = [[0.0f64; 2]; 2];
    let mut dir_ok = 0usize;
    for s in 0..m_seeds {
        let seed = 8724 + (s as u64);
        let mk = || {
            let mut cfg = UnifiedDynConfig::new(1, 2, seed);
            cfg.substeps = 1;
            cfg.enable_evolution = false;
            cfg.enable_adaptive_alpha = true;
            let mut ag = UnifiedDynAgent::new(cfg);
            let uid = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                0.25,
                true,
            );
            (ag, uid)
        };
        let (mut ag_f, uid_f) = mk();
        let (mut ag_m, uid_m) = mk();
        let mut sf = FmStream::new(seed * 7001 + 1);
        let mut sm = sf.clone(); // identical continuous white-noise stream!
        let mut df = seed * 7001 + 3;
        let mut dm = seed * 7001 + 3;
        let mut pf = seed * 7001 + 2;
        let mut pm = seed * 7001 + 2;
        ag_f.step_observe(&[sf.current_bit()], None);
        ag_m.step_observe(&[sm.current_bit()], None);
        let _ = run_fm_phase_ch(
            &mut ag_f,
            &mut sf,
            &mut df,
            &mut pf,
            1,
            FmWorld::Fast,
            16_384,
            0.10,
        );
        let _ = run_fm_phase_ch(
            &mut ag_m,
            &mut sm,
            &mut dm,
            &mut pm,
            1,
            FmWorld::Maj31,
            16_384,
            0.10,
        );
        // `sf` and `sm` are at the EXACT SAME continuous stream position now!
        assert_eq!(sf.current_bit(), sm.current_bit());
        let alphas = [
            ag_f.unit_alpha(uid_f).unwrap(),
            ag_m.unit_alpha(uid_m).unwrap(),
        ];
        for (mi, base) in [&ag_f, &ag_m].into_iter().enumerate() {
            let uid = if mi == 0 { uid_f } else { uid_m };
            let mut c0 = base.clone();
            let mut c1 = base.clone();
            c0.set_unit_alpha(uid, alphas[0]);
            c1.set_unit_alpha(uid, alphas[1]);
            assert_eq!(c0.query_q_values(), c1.query_q_values());
            assert_eq!(c0.query_action(), c1.query_action());
            let mut r_pair = [0.0; 2];
            for (ri, ag_ref) in [c0, c1].into_iter().enumerate() {
                let mut ag_run = ag_ref;
                let mut st_cont = sf.clone(); // CONTINUOUS stream (NO reset!)
                let mut d_cont = df;
                let mut p_cont = seed * 7001 + 200;
                let (r_live, _) = run_fm_phase_ch(
                    &mut ag_run,
                    &mut st_cont,
                    &mut d_cont,
                    &mut p_cont,
                    1,
                    FmWorld::Maj31,
                    16_384,
                    0.10,
                );
                swap_ret[mi][ri] += r_live;
                r_pair[ri] = r_live;
            }
            if r_pair[1] > r_pair[0] {
                dir_ok += 1;
            }
        }
    }
    let mf = m_seeds as f64;
    eprintln!(
        "  dev126_2B [Continuous-stream unit alpha 2x2 swap into M31]: (m=F,a=F)={:.4} (m=F,a=M)={:.4} | (m=M,a=F)={:.4} (m=M,a=M)={:.4} | a=M>a=F: {dir_ok}/{}",
        swap_ret[0][0] / mf,
        swap_ret[0][1] / mf,
        swap_ret[1][0] / mf,
        swap_ret[1][1] / mf,
        2 * m_seeds
    );
}

#[test]
fn dev126_3_adaptive_rls_vs_strong_fixed_lambdas() {
    // Compare Adaptive RLS vs 5 strong fixed-lambda baselines over FULL-LIFETIME return (zero skipped ticks!)
    // Test BOTH d=1 (1 active unit) and d=4 (1 signal + 3 distractor active units) so estimation-variance
    // vs tracking-speed frontier is cleanly visible!
    let n_seeds = 16usize;
    let lams: [(bool, f64, &str); 6] = [
        (true, 0.9992, "Adaptive-RLS"),
        (false, 0.92, "Fixed 0.92"),
        (false, 0.96, "Fixed 0.96"),
        (false, 0.99, "Fixed 0.99"),
        (false, 0.997, "Fixed 0.997"),
        (false, 0.9992, "Fixed 0.9992"),
    ];

    for n_units in [1usize, 4usize] {
        let obs_dim = (n_units + 1).max(2);
        let mut pure_flip = [0.0f64; 6];
        let mut pure_noisy40 = [0.0f64; 6];
        let mut bi_f2n = [0.0f64; 6]; // Flip200(4k) -> Noisy40%(12k): FULL 16k return
        let mut bi_n2f = [0.0f64; 6]; // Noisy40%(12k) -> Flip200(4k): FULL 16k return
        let mut bi_n2f_p2 = [0.0f64; 6]; // Phase 2 of Noisy40 -> Flip200 (how fast does it wake up?)

        for s in 0..n_seeds {
            let seed = 8740 + (s as u64);
            for (ci, &(adapt, flam, _)) in lams.iter().enumerate() {
                // 1. Pure Flip200 (8,000 steps)
                {
                    let mut ag = make_rls_agent(seed, n_units, adapt, flam);
                    let mut env = seed * 3301 + 1;
                    let mut pol = seed * 3301 + 2;
                    let mut x: Vec<f64> = (0..obs_dim).map(|_| rng_sign(&mut env)).collect();
                    ag.step_observe(&x, None);
                    pure_flip[ci] += run_rls_regime(
                        &mut ag, &mut env, &mut pol, obs_dim, 0, 8_000, 0.05, &mut x,
                    );
                }
                // 2. Pure Noisy40% (60/40 stationary, 12,000 steps)
                {
                    let mut ag = make_rls_agent(seed, n_units, adapt, flam);
                    let mut env = seed * 3307 + 1;
                    let mut pol = seed * 3307 + 2;
                    let mut x: Vec<f64> = (0..obs_dim).map(|_| rng_sign(&mut env)).collect();
                    ag.step_observe(&x, None);
                    pure_noisy40[ci] += run_rls_regime(
                        &mut ag, &mut env, &mut pol, obs_dim, 2, 12_000, 0.05, &mut x,
                    );
                }
                // 3. Bidirectional Order A: Flip200(4k) -> Noisy40%(12k) FULL 16k lifetime
                {
                    let mut ag = make_rls_agent(seed, n_units, adapt, flam);
                    let mut env = seed * 3313 + 1;
                    let mut pol = seed * 3313 + 2;
                    let mut x: Vec<f64> = (0..obs_dim).map(|_| rng_sign(&mut env)).collect();
                    ag.step_observe(&x, None);
                    let r1 = run_rls_regime(
                        &mut ag, &mut env, &mut pol, obs_dim, 0, 4_000, 0.05, &mut x,
                    );
                    let r2 = run_rls_regime(
                        &mut ag, &mut env, &mut pol, obs_dim, 2, 12_000, 0.05, &mut x,
                    );
                    bi_f2n[ci] += (4_000.0 * r1 + 12_000.0 * r2) / 16_000.0;
                }
                // 4. Bidirectional Order B: Noisy40%(12k) -> Flip200(4k) FULL 16k lifetime
                {
                    let mut ag = make_rls_agent(seed, n_units, adapt, flam);
                    let mut env = seed * 3319 + 1;
                    let mut pol = seed * 3319 + 2;
                    let mut x: Vec<f64> = (0..obs_dim).map(|_| rng_sign(&mut env)).collect();
                    ag.step_observe(&x, None);
                    let r1 = run_rls_regime(
                        &mut ag, &mut env, &mut pol, obs_dim, 2, 12_000, 0.05, &mut x,
                    );
                    let r2 = run_rls_regime(
                        &mut ag, &mut env, &mut pol, obs_dim, 0, 4_000, 0.05, &mut x,
                    );
                    bi_n2f[ci] += (12_000.0 * r1 + 4_000.0 * r2) / 16_000.0;
                    bi_n2f_p2[ci] += r2;
                }
            }
        }
        let nf = n_seeds as f64;
        eprintln!(
            "  dev126_3 [Full-Lifetime Readout Comparison (n_units={n_units}, {n_seeds} seeds)]:"
        );
        for ci in 0..6 {
            let comb = 0.5 * (bi_f2n[ci] + bi_n2f[ci]) / nf;
            eprintln!(
                "    {:13} | Flip200={:.5} | Noisy60/40={:.5} | F->N(16k)={:.5} | N->F(16k)={:.5} (P2={:.5}) | MeanBi={:.5}",
                lams[ci].2,
                pure_flip[ci] / nf,
                pure_noisy40[ci] / nf,
                bi_f2n[ci] / nf,
                bi_n2f[ci] / nf,
                bi_n2f_p2[ci] / nf,
                comb
            );
        }
    }
}

#[test]
fn dev126_4_adaptive_alpha_vs_equal_range_pools() {
    // Directly test Codex's ALPHAS counterexample & beyond-grid / multi-channel / stable regimes!
    // All runs: substeps=2, enable_adaptive_rls=false, FULL 32,768-step lifetime return (zero skipped ticks).
    let pools: [(&str, Vec<f64>); 3] = [
        ("Orig-4 [1..1/8]", vec![1.0, 0.5, 0.25, 0.125]),
        ("Wide-4 [1..1/64]", vec![1.0, 0.25, 0.0625, 0.015625]),
        (
            "Wide-7 [1..1/64]",
            vec![1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625],
        ),
    ];
    let scenarios: [(&str, usize, FmWorld, FmWorld); 7] = [
        ("1ch F->M31", 1, FmWorld::Fast, FmWorld::Maj31),
        ("1ch M31->F", 1, FmWorld::Maj31, FmWorld::Fast),
        (
            "1ch F->M127 (beyond-grid)",
            1,
            FmWorld::Fast,
            FmWorld::Maj127,
        ),
        (
            "1ch M127->F (beyond-grid)",
            1,
            FmWorld::Maj127,
            FmWorld::Fast,
        ),
        ("4ch F->M31 (distractors)", 4, FmWorld::Fast, FmWorld::Maj31),
        ("1ch Stable-M31 (32k)", 1, FmWorld::Maj31, FmWorld::Maj31),
        ("1ch Stable-M127 (32k)", 1, FmWorld::Maj127, FmWorld::Maj127),
    ];
    let n_seeds = 12usize;

    for (sc_name, obs_dim, w1, w2) in scenarios {
        eprintln!("  dev126_4 [{sc_name}, {n_seeds} seeds, FULL 32,768-step return]:");
        for (p_name, pool) in &pools {
            let mut ret_fix = 0.0;
            let mut ret_adp = 0.0;
            let mut tail_fix = 0.0;
            let mut tail_adp = 0.0;
            let mut ea_fix = 0.0;
            let mut ea_adp = 0.0;
            let mut win_cnt = 0usize;
            for s in 0..n_seeds {
                let seed = 8756 + (s as u64);
                let mut pair = [0.0; 2];
                for (ai, adapt) in [false, true].into_iter().enumerate() {
                    let mut cfg = UnifiedDynConfig::new(obs_dim, 2, seed);
                    cfg.substeps = 2;
                    cfg.max_active_units = 1;
                    cfg.max_units = 16;
                    cfg.enable_gating = false;
                    cfg.enable_adaptive_rls = false;
                    cfg.enable_adaptive_alpha = adapt;
                    cfg.alpha_pool = pool.clone();
                    let mut ag = UnifiedDynAgent::new(cfg);
                    let mut st = FmStream::new(seed * 8111 + 1);
                    let mut dr = seed * 8111 + 3;
                    let mut pol = seed * 8111 + 2;
                    let mut obs0 = vec![0.0; obs_dim];
                    obs0[0] = st.current_bit();
                    for v in obs0.iter_mut().skip(1) {
                        *v = rng_sign(&mut dr);
                    }
                    ag.step_observe(&obs0, None);
                    let (r1, _) = run_fm_phase_ch(
                        &mut ag, &mut st, &mut dr, &mut pol, obs_dim, w1, 16_384, 0.10,
                    );
                    let (r2, t2) = run_fm_phase_ch(
                        &mut ag, &mut st, &mut dr, &mut pol, obs_dim, w2, 16_384, 0.10,
                    );
                    let end_a = ag
                        .units()
                        .into_iter()
                        .find(|u| u.c > 0.0)
                        .map_or(0.0, |u| u.alpha);
                    let full = 0.5 * (r1 + r2);
                    pair[ai] = full;
                    if ai == 0 {
                        ret_fix += full;
                        tail_fix += t2;
                        ea_fix += end_a;
                    } else {
                        ret_adp += full;
                        tail_adp += t2;
                        ea_adp += end_a;
                    }
                }
                if pair[1] > pair[0] {
                    win_cnt += 1;
                }
            }
            let nf = n_seeds as f64;
            eprintln!(
                "    {:18} | Fixed={:.5}(t2={:.4},a={:.4}) | Adapt={:.5}(t2={:.4},a={:.4}) | delta={:+.5} (adp>fix: {win_cnt}/{n_seeds})",
                p_name,
                ret_fix / nf,
                tail_fix / nf,
                ea_fix / nf,
                ret_adp / nf,
                tail_adp / nf,
                ea_adp / nf,
                (ret_adp - ret_fix) / nf
            );
        }
    }
}
