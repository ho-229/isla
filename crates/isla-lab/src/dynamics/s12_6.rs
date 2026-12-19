//! Stage 12.6 confirmatory suite (`D126-1..D126-5`) on 24 strictly unseen seeds (`30900..=30923`).
//! Matches `docs/SPEC-STAGE12.6.md` Section 4 word-for-word against frozen Commit 1 (`9e51608`).

use isla_core::{SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig};

use super::{rng_f64, rng_sign, rng_u64};

const SEED_START: u64 = 30900;
const SEED_COUNT: usize = 24;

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

#[allow(clippy::too_many_arguments)]
fn run_rls_regime(
    ag: &mut UnifiedDynAgent,
    env: &mut u64,
    pol: &mut u64,
    obs_dim: usize,
    regime: u8,
    steps: usize,
    eps: f64,
    cur_x: &mut [f64],
) -> f64 {
    // Regimes:
    //   0: Flip200 (deterministic +/-0.25 around 0.5, flips every 200 steps)
    //   1: Noisy20% (stationary +1, 20% independent sign flips, +/-0.25)
    //   2: Noisy40% (stationary 60/40 Bernoulli {0, 1})
    //   3: SustainedFlip (-1 deterministic +/-0.25)
    //   4: Flip200-80/20 (flips every 200 steps WITH 20% i.i.d. noise, matched to Noisy20%)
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
                let p = if a_sign * sig > 0.0 { 0.60 } else { 0.40 };
                if rng_f64(env) < p { 1.0 } else { 0.0 }
            }
            3 => 0.5 - 0.25 * a_sign * sig,
            _ => {
                let base = if ((t / 200) % 2) == 1 { 1.0 } else { -1.0 };
                let law = if rng_f64(env) < 0.20 { -base } else { base };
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

#[allow(clippy::too_many_arguments)]
fn run_fm_phase(
    ag: &mut UnifiedDynAgent,
    stream: &mut FmStream,
    dist_rng: &mut u64,
    pol: &mut u64,
    obs_dim: usize,
    world: FmWorld,
    steps: usize,
    eps: f64,
    learn: bool,
) -> (f64, bool) {
    let mut r_all = 0.0;
    let mut inv_ok = true;
    let mut obs = vec![0.0; obs_dim];
    for _ in 0..steps {
        let (probs, _) = ag.query_action_policy(eps);
        let a = sample_from_probs(&probs, pol);
        let a_sign = if a == 1 { 1.0 } else { -1.0 };
        let tgt = stream.target(world);
        let r = if a_sign == tgt { 1.0 } else { 0.0 };
        r_all += r;
        obs[0] = stream.next_bit();
        for v in obs.iter_mut().skip(1) {
            *v = rng_sign(dist_rng);
        }
        ag.step_transition_with_policy(a, Some(&probs), r, &obs, false, learn);
        if !ag.active_set_consistent() || ag.dangling_ref_count() != 0 {
            inv_ok = false;
        }
    }
    (r_all / (steps as f64), inv_ok)
}

fn run_d126_1() -> bool {
    // D126-1a: 5ch 3-act full-policy + active_probe WN silence (fair50 base/adapt + sparse5% adapt).
    let mut pass_1a = true;
    for (label, sparse, adapt) in [
        ("fair50 base", false, false),
        ("fair50 adapt", false, true),
        ("sparse5% adapt", true, true),
    ] {
        let mut silent = 0usize;
        let mut probe_sum = 0.0;
        let mut inv_ok = 0usize;
        let mut max_cons = 0.0f64;
        for i in 0..SEED_COUNT {
            let seed = SEED_START + (i as u64);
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
            let mut s_inv = wn.active_set_consistent() && wn.dangling_ref_count() == 0;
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
                if !wn.active_set_consistent() || wn.dangling_ref_count() != 0 {
                    s_inv = false;
                }
            }
            let ce = wn.conservation_error();
            max_cons = max_cons.max(ce);
            if ce >= 1e-12 {
                s_inv = false;
            }
            if s_inv {
                inv_ok += 1;
            }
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
        let m_probe = probe_sum / (SEED_COUNT as f64);
        let ok = silent >= 22 && m_probe <= 0.005 && inv_ok == SEED_COUNT;
        if !ok {
            pass_1a = false;
        }
        println!(
            "  D126-1a [WN {label:14}]: silent={silent}/24 probe_rate={m_probe:.5} inv={inv_ok}/24 max_cons={max_cons:.2e} => {}",
            if ok { "PASS" } else { "FAIL" }
        );
    }

    // D126-1b: Weak-signal detection (70/30 @ eps=0.20, 65/35 @ eps=0.25; plus 60/40 DIAG)
    //          + pre-seeded local reward-scale invariance (1e-3 / 1 / 1e+3).
    let mut pass_1b = true;
    for (p_hi, eps, gating, min_act_base, min_acc_base, min_act_adp, min_acc_adp) in [
        (0.70, 0.20, true, 22usize, 0.92, 22usize, 0.92),
        (0.65, 0.25, true, 20usize, 0.90, 18usize, 0.85),
        (0.60, 0.50, false, 0usize, 0.0, 0usize, 0.0),
    ] {
        for (label, adapt, min_act, min_acc) in [
            ("base", false, min_act_base, min_acc_base),
            ("adapt", true, min_act_adp, min_acc_adp),
        ] {
            let mut active_ok = 0usize;
            let mut acc_sum = 0.0;
            let mut inv_ok = 0usize;
            let mut max_cons = 0.0f64;
            for i in 0..SEED_COUNT {
                let seed = SEED_START + (i as u64);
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
                let mut s_inv = ag.active_set_consistent() && ag.dangling_ref_count() == 0;
                for _ in 0..12_000 {
                    let (probs, _) = ag.query_action_policy(eps);
                    let a = sample_from_probs(&probs, &mut pol);
                    let p_rew = if (a == 1) == (x[0] > 0.0) {
                        p_hi
                    } else {
                        1.0 - p_hi
                    };
                    let r = if rng_f64(&mut env) < p_rew { 1.0 } else { 0.0 };
                    x = rand5(&mut env);
                    ag.step_transition_with_policy(a, Some(&probs), r, &x, false, true);
                    if !ag.active_set_consistent() || ag.dangling_ref_count() != 0 {
                        s_inv = false;
                    }
                }
                let ce = ag.conservation_error();
                max_cons = max_cons.max(ce);
                if ce >= 1e-12 {
                    s_inv = false;
                }
                if s_inv {
                    inv_ok += 1;
                }
                if ag.stats().active_unit_count > 0 {
                    active_ok += 1;
                }
                let mut fz = ag.clone();
                fz.reset_episode();
                let mut er = seed * 6133 + 99;
                let mut fx = rand5(&mut er);
                fz.step_observe(&fx, None);
                let mut ok_c = 0usize;
                for _ in 0..1_000 {
                    let a = fz.query_action().unwrap_or(0);
                    if (a == 1) == (fx[0] > 0.0) {
                        ok_c += 1;
                    }
                    fx = rand5(&mut er);
                    fz.step_transition(a, 0.0, &fx, false, false);
                }
                acc_sum += (ok_c as f64) / 1_000.0;
            }
            let mean_acc = acc_sum / (SEED_COUNT as f64);
            let ok = active_ok >= min_act && mean_acc >= min_acc && inv_ok == SEED_COUNT;
            if gating && !ok {
                pass_1b = false;
            }
            println!(
                "  D126-1b [Weak {p_hi:.2}/{:.2} eps={eps:.2} {label:5}]: active={active_ok}/24 frozen_acc={mean_acc:.4} inv={inv_ok}/24 max_cons={max_cons:.2e} => {}",
                1.0 - p_hi,
                if !gating {
                    "DIAG"
                } else if ok {
                    "PASS"
                } else {
                    "FAIL"
                }
            );
        }
    }

    // Pre-seeded local reward-scale invariance across 1e-3 / 1.0 / 1e+3 on all 24 seeds.
    let mut scale_ok = 0usize;
    let mut max_l_sp = 0.0f64;
    let mut max_a_sp = 0.0f64;
    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let mut lams = [0.0; 3];
        let mut alphas = [0.0; 3];
        for (si, scale) in [1e-3f64, 1.0, 1e3].into_iter().enumerate() {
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
            let mut hist = [0.0f64; 31];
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
            let ls = ag.readout_lambdas();
            lams[si] = 0.5 * (ls[0] + ls[1]);
            alphas[si] = ag.unit_alpha(uid).unwrap();
        }
        let lsp = (lams[0] - lams[1]).abs().max((lams[2] - lams[1]).abs());
        let asp = (alphas[0] - alphas[1])
            .abs()
            .max((alphas[2] - alphas[1]).abs());
        max_l_sp = max_l_sp.max(lsp);
        max_a_sp = max_a_sp.max(asp);
        if lsp < 1e-12 && asp < 1e-12 {
            scale_ok += 1;
        }
    }
    let ok_scale = scale_ok == SEED_COUNT;
    if !ok_scale {
        pass_1b = false;
    }
    println!(
        "  D126-1b [Pre-seeded scale 1e-3/1/1e+3]: ok={scale_ok}/24 max_lam_spread={max_l_sp:.2e} max_alpha_spread={max_a_sp:.2e} => {}",
        if ok_scale { "PASS" } else { "FAIL" }
    );
    pass_1a && pass_1b
}

fn run_d126_2() -> bool {
    // D126-2a: Readout component swap decomposition on 400-Flip (fixed w=W2).
    let mut comp_ret = [0.0f64; 5];
    let mut bit_exact_2a = 0usize;
    let mut full_wins = 0usize;
    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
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
        let mut vars = [
            ag_w2.clone(),
            ag_w2.clone(),
            ag_w2.clone(),
            ag_w2.clone(),
            ag_w2.clone(),
        ];
        vars[1].swap_readout_beta_only_from(&ag_w1);
        vars[2].swap_readout_p_only_from(&ag_w1);
        vars[3].swap_readout_p_and_beta_from(&ag_w1);
        vars[4].swap_readout_plasticity_from(&ag_w1);

        let mut s_exact = true;
        let mut s_ret = [0.0; 5];
        for (vi, v) in vars.iter_mut().enumerate() {
            if v.query_q_values() != base_q || v.query_action() != base_a {
                s_exact = false;
            }
            let mut ef = seed * 9101 + 70;
            let mut pf = seed * 9101 + 71;
            let mut xf = x2.clone();
            s_ret[vi] = run_rls_regime(v, &mut ef, &mut pf, 2, 3, 400, 0.05, &mut xf);
            comp_ret[vi] += s_ret[vi];
        }
        if s_exact {
            bit_exact_2a += 1;
        }
        if s_ret[4] > s_ret[0] {
            full_wins += 1;
        }
    }
    let nf = SEED_COUNT as f64;
    let m0 = comp_ret[0] / nf;
    let d_beta = (comp_ret[1] - comp_ret[0]) / nf;
    let d_p = (comp_ret[2] - comp_ret[0]) / nf;
    let d_pb = (comp_ret[3] - comp_ret[0]) / nf;
    let d_full = (comp_ret[4] - comp_ret[0]) / nf;
    let cond_beta_given_p = (comp_ret[3] - comp_ret[2]) / nf;
    let pass_2a = bit_exact_2a == SEED_COUNT
        && d_full >= 0.15
        && d_beta >= 0.08
        && d_p >= 0.15
        && full_wins >= 23;
    println!(
        "  D126-2a [Readout swap 400-Flip, fixed w=W2]: base={m0:.5} | +beta={d_beta:+.5} +P={d_p:+.5} +(P,beta)={d_pb:+.5} +full={d_full:+.5} (beta|P={cond_beta_given_p:+.5}) | bit_exact={bit_exact_2a}/24 full>own={full_wins}/24 => {}",
        if pass_2a { "PASS" } else { "FAIL" }
    );

    // D126-2b: Truly continuous-stream unit alpha 2x2 swap into M31 (substeps=1, NO stream reset).
    let mut af_sum = 0.0;
    let mut am_sum = 0.0;
    let mut swap_ret = [[0.0f64; 2]; 2];
    let mut bit_exact_2b = 0usize;
    let mut dir_ok = 0usize;
    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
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
        let mut sm = sf.clone();
        let mut df = seed * 7001 + 3;
        let mut dm = seed * 7001 + 3;
        let mut pf = seed * 7001 + 2;
        let mut pm = seed * 7001 + 2;
        ag_f.step_observe(&[sf.current_bit()], None);
        ag_m.step_observe(&[sm.current_bit()], None);
        let _ = run_fm_phase(
            &mut ag_f,
            &mut sf,
            &mut df,
            &mut pf,
            1,
            FmWorld::Fast,
            16_384,
            0.10,
            true,
        );
        let _ = run_fm_phase(
            &mut ag_m,
            &mut sm,
            &mut dm,
            &mut pm,
            1,
            FmWorld::Maj31,
            16_384,
            0.10,
            true,
        );
        let af = ag_f.unit_alpha(uid_f).unwrap();
        let am = ag_m.unit_alpha(uid_m).unwrap();
        af_sum += af;
        am_sum += am;
        let alphas = [af, am];
        let mut s_exact = true;
        for (mi, base) in [&ag_f, &ag_m].into_iter().enumerate() {
            let uid = if mi == 0 { uid_f } else { uid_m };
            let mut c0 = base.clone();
            let mut c1 = base.clone();
            c0.set_unit_alpha(uid, alphas[0]);
            c1.set_unit_alpha(uid, alphas[1]);
            if c0.query_q_values() != c1.query_q_values() || c0.query_action() != c1.query_action()
            {
                s_exact = false;
            }
            let mut rp = [0.0; 2];
            for (ri, mut ag_run) in [c0, c1].into_iter().enumerate() {
                let mut st_cont = sf.clone();
                let mut d_cont = df;
                let mut p_cont = seed * 7001 + 200;
                let (r_live, _) = run_fm_phase(
                    &mut ag_run,
                    &mut st_cont,
                    &mut d_cont,
                    &mut p_cont,
                    1,
                    FmWorld::Maj31,
                    16_384,
                    0.10,
                    true,
                );
                swap_ret[mi][ri] += r_live;
                rp[ri] = r_live;
            }
            if rp[1] > rp[0] {
                dir_ok += 1;
            }
        }
        if s_exact {
            bit_exact_2b += 1;
        }
    }
    let m_af = af_sum / nf;
    let m_am = am_sum / nf;
    let lift_f = (swap_ret[0][1] - swap_ret[0][0]) / nf;
    let lift_m = (swap_ret[1][1] - swap_ret[1][0]) / nf;
    let mean_lift = 0.5 * (lift_f + lift_m);
    let pass_2b = bit_exact_2b == SEED_COUNT
        && (m_af - m_am) >= 0.75
        && dir_ok >= 44
        && lift_f >= 0.03
        && lift_m >= 0.03
        && mean_lift >= 0.04;
    println!(
        "  D126-2b [Continuous-stream unit alpha 2x2 into M31]: aF={m_af:.4} aM={m_am:.4} | (mF: {:.4}->{:.4} {lift_f:+.4}) (mM: {:.4}->{:.4} {lift_m:+.4}) | bit_exact={bit_exact_2b}/24 aM>aF={dir_ok}/48 => {}",
        swap_ret[0][0] / nf,
        swap_ret[0][1] / nf,
        swap_ret[1][0] / nf,
        swap_ret[1][1] / nf,
        if pass_2b { "PASS" } else { "FAIL" }
    );
    pass_2a && pass_2b
}

fn run_d126_3() -> bool {
    let configs: [(bool, f64, &str); 8] = [
        (true, 0.9992, "Adaptive"),
        (false, 0.92, "Fix 0.92"),
        (false, 0.94, "Fix 0.94"),
        (false, 0.96, "Fix 0.96"),
        (false, 0.975, "Fix 0.975"),
        (false, 0.99, "Fix 0.99"),
        (false, 0.997, "Fix 0.997"),
        (false, 0.9992, "Fix 0.9992"),
    ];
    let mut pass_all = true;

    for (n_units, min_gap, min_wins, require_both_dirs) in [
        (1usize, 0.003, 18usize, false),
        (4usize, 0.008, 20usize, true),
    ] {
        let obs_dim = (n_units + 1).max(2);
        let mut pure_flip = [0.0f64; 8];
        let mut pure_noisy = [0.0f64; 8];
        let mut bi_f2n = [0.0f64; 8];
        let mut bi_n2f = [0.0f64; 8];
        let mut seed_bi = vec![[0.0f64; 8]; SEED_COUNT];
        // Matched-noise 80/20 DIAG (Flip200-80/20 <-> Stationary-80/20)
        let mut diag_match = [0.0f64; 8];

        for i in 0..SEED_COUNT {
            let seed = SEED_START + (i as u64);
            for (ci, &(adapt, flam, _)) in configs.iter().enumerate() {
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
                {
                    let mut ag = make_rls_agent(seed, n_units, adapt, flam);
                    let mut env = seed * 3307 + 1;
                    let mut pol = seed * 3307 + 2;
                    let mut x: Vec<f64> = (0..obs_dim).map(|_| rng_sign(&mut env)).collect();
                    ag.step_observe(&x, None);
                    pure_noisy[ci] += run_rls_regime(
                        &mut ag, &mut env, &mut pol, obs_dim, 2, 12_000, 0.05, &mut x,
                    );
                }
                let r_f2n = {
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
                    (4_000.0 * r1 + 12_000.0 * r2) / 16_000.0
                };
                let r_n2f = {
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
                    (12_000.0 * r1 + 4_000.0 * r2) / 16_000.0
                };
                bi_f2n[ci] += r_f2n;
                bi_n2f[ci] += r_n2f;
                seed_bi[i][ci] = 0.5 * (r_f2n + r_n2f);

                // Matched-noise 80/20 boundary DIAG (both directions averaged)
                let m1 = {
                    let mut ag = make_rls_agent(seed, n_units, adapt, flam);
                    let mut env = seed * 3323 + 1;
                    let mut pol = seed * 3323 + 2;
                    let mut x: Vec<f64> = (0..obs_dim).map(|_| rng_sign(&mut env)).collect();
                    ag.step_observe(&x, None);
                    let a1 = run_rls_regime(
                        &mut ag, &mut env, &mut pol, obs_dim, 4, 4_000, 0.05, &mut x,
                    );
                    let a2 = run_rls_regime(
                        &mut ag, &mut env, &mut pol, obs_dim, 1, 12_000, 0.05, &mut x,
                    );
                    (4_000.0 * a1 + 12_000.0 * a2) / 16_000.0
                };
                let m2 = {
                    let mut ag = make_rls_agent(seed, n_units, adapt, flam);
                    let mut env = seed * 3329 + 1;
                    let mut pol = seed * 3329 + 2;
                    let mut x: Vec<f64> = (0..obs_dim).map(|_| rng_sign(&mut env)).collect();
                    ag.step_observe(&x, None);
                    let a1 = run_rls_regime(
                        &mut ag, &mut env, &mut pol, obs_dim, 1, 12_000, 0.05, &mut x,
                    );
                    let a2 = run_rls_regime(
                        &mut ag, &mut env, &mut pol, obs_dim, 4, 4_000, 0.05, &mut x,
                    );
                    (12_000.0 * a1 + 4_000.0 * a2) / 16_000.0
                };
                diag_match[ci] += 0.5 * (m1 + m2);
            }
        }
        let nf = SEED_COUNT as f64;
        let adp_bi = 0.5 * (bi_f2n[0] + bi_n2f[0]) / nf;
        let adp_f2n = bi_f2n[0] / nf;
        let adp_n2f = bi_n2f[0] / nf;
        let mut best_fix_idx = 1usize;
        let mut best_fix_bi = f64::NEG_INFINITY;
        let mut best_fix_f2n = f64::NEG_INFINITY;
        let mut best_fix_n2f = f64::NEG_INFINITY;
        let mut best_match_fix = f64::NEG_INFINITY;
        for ci in 1..8 {
            let mbi = 0.5 * (bi_f2n[ci] + bi_n2f[ci]) / nf;
            if mbi > best_fix_bi {
                best_fix_bi = mbi;
                best_fix_idx = ci;
            }
            best_fix_f2n = best_fix_f2n.max(bi_f2n[ci] / nf);
            best_fix_n2f = best_fix_n2f.max(bi_n2f[ci] / nf);
            best_match_fix = best_match_fix.max(diag_match[ci] / nf);
        }
        let wins_vs_best = seed_bi
            .iter()
            .filter(|row| row[0] > row[best_fix_idx])
            .count();
        let gap = adp_bi - best_fix_bi;
        let both_dirs_ok = !require_both_dirs || (adp_f2n > best_fix_f2n && adp_n2f > best_fix_n2f);
        let ok = gap >= min_gap && wins_vs_best >= min_wins && both_dirs_ok;
        if !ok {
            pass_all = false;
        }
        println!(
            "  D126-3 [Readout n_units={n_units}]: Adaptive(Flip={:.5} Noisy={:.5} F->N={adp_f2n:.5} N->F={adp_n2f:.5} MeanBi={adp_bi:.5}) vs BestFix={}({best_fix_bi:.5}, maxF->N={best_fix_f2n:.5}, maxN->F={best_fix_n2f:.5}) | gap={gap:+.5} wins={wins_vs_best}/24 => {}",
            pure_flip[0] / nf,
            pure_noisy[0] / nf,
            configs[best_fix_idx].2,
            if ok { "PASS" } else { "FAIL" }
        );
        println!(
            "  D126-3 [DIAG matched-80/20 n_units={n_units}]: Adaptive={:.5} vs BestFix={best_match_fix:.5} (delta={:+.5}) => DIAG",
            diag_match[0] / nf,
            diag_match[0] / nf - best_match_fix
        );
    }
    pass_all
}

fn eval_pool_scenario(
    obs_dim: usize,
    w1: FmWorld,
    w2: FmWorld,
    pool: &[f64],
) -> (f64, f64, usize, usize, f64) {
    let mut ret_fix = 0.0;
    let mut ret_adp = 0.0;
    let mut win_cnt = 0usize;
    let mut inv_ok = 0usize;
    let mut max_cons = 0.0f64;
    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let mut pair = [0.0; 2];
        let mut s_inv = true;
        for (ai, adapt) in [false, true].into_iter().enumerate() {
            let mut cfg = UnifiedDynConfig::new(obs_dim, 2, seed);
            cfg.substeps = 2;
            cfg.max_active_units = 1;
            cfg.max_units = 16;
            cfg.enable_gating = false;
            cfg.enable_adaptive_rls = false;
            cfg.enable_adaptive_alpha = adapt;
            cfg.alpha_pool = pool.to_vec();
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
            let (r1, ok1) = run_fm_phase(
                &mut ag, &mut st, &mut dr, &mut pol, obs_dim, w1, 16_384, 0.10, true,
            );
            let (r2, ok2) = run_fm_phase(
                &mut ag, &mut st, &mut dr, &mut pol, obs_dim, w2, 16_384, 0.10, true,
            );
            let ce = ag.conservation_error();
            max_cons = max_cons.max(ce);
            if !ok1 || !ok2 || ce >= 1e-12 {
                s_inv = false;
            }
            let full = 0.5 * (r1 + r2);
            pair[ai] = full;
            if ai == 0 {
                ret_fix += full;
            } else {
                ret_adp += full;
            }
        }
        if pair[1] > pair[0] {
            win_cnt += 1;
        }
        if s_inv {
            inv_ok += 1;
        }
    }
    let nf = SEED_COUNT as f64;
    (ret_fix / nf, ret_adp / nf, win_cnt, inv_ok, max_cons)
}

fn run_d126_4() -> bool {
    let orig4 = [1.0, 0.5, 0.25, 0.125];
    let wide4 = [1.0, 0.25, 0.0625, 0.015625];
    let wide7 = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625];

    // Gating scenarios (Wide-4 & Wide-7)
    let (w4_f31_fix, w4_f31_adp, w4_f31_w, inv1, c1) =
        eval_pool_scenario(1, FmWorld::Fast, FmWorld::Maj31, &wide4);
    let (w4_31f_fix, w4_31f_adp, w4_31f_w, inv2, c2) =
        eval_pool_scenario(1, FmWorld::Maj31, FmWorld::Fast, &wide4);
    let (w7_f31_fix, w7_f31_adp, w7_f31_w, inv3, c3) =
        eval_pool_scenario(1, FmWorld::Fast, FmWorld::Maj31, &wide7);
    let (w7_31f_fix, w7_31f_adp, w7_31f_w, inv4, c4) =
        eval_pool_scenario(1, FmWorld::Maj31, FmWorld::Fast, &wide7);

    let (w4_s127_fix, w4_s127_adp, w4_s127_w, inv5, c5) =
        eval_pool_scenario(1, FmWorld::Maj127, FmWorld::Maj127, &wide4);
    let (w4_127f_fix, w4_127f_adp, w4_127f_w, inv6, c6) =
        eval_pool_scenario(1, FmWorld::Maj127, FmWorld::Fast, &wide4);
    let (w4_f127_fix, w4_f127_adp, w4_f127_w, inv7, c7) =
        eval_pool_scenario(1, FmWorld::Fast, FmWorld::Maj127, &wide4);
    let (w7_f127_fix, w7_f127_adp, w7_f127_w, inv8, c8) =
        eval_pool_scenario(1, FmWorld::Fast, FmWorld::Maj127, &wide7);

    // Non-gating DIAG references (Orig-4 F<->M31 & 4ch F->M31)
    let (o4_f31_fix, o4_f31_adp, o4_f31_w, _, _) =
        eval_pool_scenario(1, FmWorld::Fast, FmWorld::Maj31, &orig4);
    let (o4_31f_fix, o4_31f_adp, o4_31f_w, _, _) =
        eval_pool_scenario(1, FmWorld::Maj31, FmWorld::Fast, &orig4);
    let (c4_w4_fix, c4_w4_adp, c4_w4_w, _, _) =
        eval_pool_scenario(4, FmWorld::Fast, FmWorld::Maj31, &wide4);
    let (c4_w7_fix, c4_w7_adp, c4_w7_w, _, _) =
        eval_pool_scenario(4, FmWorld::Fast, FmWorld::Maj31, &wide7);

    let d_w4_f31 = w4_f31_adp - w4_f31_fix;
    let d_w4_31f = w4_31f_adp - w4_31f_fix;
    let d_w7_bi = 0.5 * ((w7_f31_adp - w7_f31_fix) + (w7_31f_adp - w7_31f_fix));
    let d_w4_s127 = w4_s127_adp - w4_s127_fix;
    let d_w4_127f = w4_127f_adp - w4_127f_fix;
    let d_w4_f127 = w4_f127_adp - w4_f127_fix;
    let d_w7_f127 = w7_f127_adp - w7_f127_fix;

    let inv_all = inv1 == SEED_COUNT
        && inv2 == SEED_COUNT
        && inv3 == SEED_COUNT
        && inv4 == SEED_COUNT
        && inv5 == SEED_COUNT
        && inv6 == SEED_COUNT
        && inv7 == SEED_COUNT
        && inv8 == SEED_COUNT;
    let max_cons = [c1, c2, c3, c4, c5, c6, c7, c8]
        .into_iter()
        .fold(0.0f64, f64::max);

    let ok_inrange = d_w4_f31 >= -0.003 && d_w4_31f >= -0.003 && d_w7_bi >= 0.004;
    let ok_beyond = d_w4_s127 >= 0.020
        && w4_s127_w >= 18
        && d_w4_127f >= 0.005
        && w4_127f_w >= 16
        && d_w7_f127 >= 0.010
        && w7_f127_w >= 17;
    let pass = ok_inrange && ok_beyond && inv_all;

    println!(
        "  D126-4a [In-range F<->M31]: Wide4(F->M: {w4_f31_fix:.5}->{w4_f31_adp:.5} {d_w4_f31:+.5} [{w4_f31_w}/24] | M->F: {w4_31f_fix:.5}->{w4_31f_adp:.5} {d_w4_31f:+.5} [{w4_31f_w}/24]) | Wide7(F->M: {w7_f31_fix:.5}->{w7_f31_adp:.5} [{w7_f31_w}/24], M->F: {w7_31f_fix:.5}->{w7_31f_adp:.5} [{w7_31f_w}/24], mean_d={d_w7_bi:+.5}) => {}",
        if ok_inrange { "PASS" } else { "FAIL" }
    );
    println!(
        "  D126-4b [Beyond-grid M127]: Wide4(Stable: {w4_s127_fix:.5}->{w4_s127_adp:.5} {d_w4_s127:+.5} [{w4_s127_w}/24] | M->F: {w4_127f_fix:.5}->{w4_127f_adp:.5} {d_w4_127f:+.5} [{w4_127f_w}/24] | F->M: {w4_f127_fix:.5}->{w4_f127_adp:.5} {d_w4_f127:+.5} [{w4_f127_w}/24]) | Wide7(F->M: {w7_f127_fix:.5}->{w7_f127_adp:.5} {d_w7_f127:+.5} [{w7_f127_w}/24]) | max_cons={max_cons:.2e} => {}",
        if ok_beyond && inv_all { "PASS" } else { "FAIL" }
    );
    println!(
        "  D126-4c [DIAG Orig4 & 4ch]: Orig4(F->M: {o4_f31_fix:.5}->{o4_f31_adp:.5} [{o4_f31_w}/24], M->F: {o4_31f_fix:.5}->{o4_31f_adp:.5} [{o4_31f_w}/24]) | 4ch F->M31(W4: {c4_w4_fix:.5}->{c4_w4_adp:.5} [{c4_w4_w}/24], W7: {c4_w7_fix:.5}->{c4_w7_adp:.5} [{c4_w7_w}/24]) => DIAG"
    );
    pass
}

fn run_d126_5() -> bool {
    let wide4 = [1.0, 0.25, 0.0625, 0.015625];

    // D126-5a: Stable non-switching Wide-4 Stable-M31 (32,768 steps, zero jitter penalty).
    let (s31_fix, s31_adp, s31_w, inv_5a, cons_5a) =
        eval_pool_scenario(1, FmWorld::Maj31, FmWorld::Maj31, &wide4);
    let d_5a = s31_adp - s31_fix;
    let pass_5a = d_5a >= -0.003 && inv_5a == SEED_COUNT && cons_5a < 1e-12;
    println!(
        "  D126-5a [Stable-M31 Wide-4 32k]: Fixed={s31_fix:.5} Adapt={s31_adp:.5} (delta={d_5a:+.5}, adp>fix={s31_w}/24) inv={inv_5a}/24 max_cons={cons_5a:.2e} => {}",
        if pass_5a { "PASS" } else { "FAIL" }
    );

    // D126-5b: Forked Continue-Learning vs Frozen-State Dissociation on Wide-4 Stable-M127
    //          (32,768 train -> fork from exact same checkpoint for 8,192 continuous steps).
    // Arms:
    //   0: All-Fixed     (alpha=F, rls=F)
    //   1: Alpha-Only    (alpha=T, rls=F)
    //   2: RLS-Only      (alpha=F, rls=T)
    //   3: Both          (alpha=T, rls=T)
    //   4: Zero-Unit-RLS (max_units=0, evo=F, rls=T)
    let arm_specs: [(&str, bool, bool, bool); 5] = [
        ("All-Fixed", false, false, true),
        ("Alpha-Only", true, false, true),
        ("RLS-Only", false, true, true),
        ("Both", true, true, true),
        ("Zero-Unit-RLS", false, true, false),
    ];
    let mut online_sum = [0.0f64; 5];
    let mut frozen_sum = [0.0f64; 5];
    let mut active_cnt = [0usize; 5];
    let mut alpha_beats_fix_fz = 0usize;
    let mut alpha_beats_zero_fz = 0usize;
    let mut inv_5b = 0usize;
    let mut max_cons_5b = 0.0f64;

    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let mut s_inv = true;
        let mut s_fz = [0.0; 5];
        for (ai, &(_, adp_a, adp_r, has_units)) in arm_specs.iter().enumerate() {
            let mut cfg = UnifiedDynConfig::new(1, 2, seed);
            cfg.substeps = 2;
            cfg.max_active_units = 1;
            cfg.max_units = if has_units { 16 } else { 0 };
            cfg.enable_evolution = has_units;
            cfg.enable_gating = false;
            cfg.enable_adaptive_alpha = adp_a;
            cfg.enable_adaptive_rls = adp_r;
            cfg.alpha_pool = wide4.to_vec();
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut st = FmStream::new(seed * 8221 + 1);
            let mut dr = seed * 8221 + 3;
            let mut pol = seed * 8221 + 2;
            ag.step_observe(&[st.current_bit()], None);
            let (_, ok_tr) = run_fm_phase(
                &mut ag,
                &mut st,
                &mut dr,
                &mut pol,
                1,
                FmWorld::Maj127,
                32_768,
                0.10,
                true,
            );
            if ag.stats().active_unit_count > 0 {
                active_cnt[ai] += 1;
            }
            // Fork identical checkpoint into continue-learning vs frozen-state (obs advancing state!)
            let mut ag_on = ag.clone();
            let mut ag_fz = ag;
            let mut st_on = st.clone();
            let mut st_fz = st;
            let mut dr_on = dr;
            let mut dr_fz = dr;
            let mut p_on = seed * 8221 + 99;
            let mut p_fz = seed * 8221 + 99;
            let (r_on, ok_on) = run_fm_phase(
                &mut ag_on,
                &mut st_on,
                &mut dr_on,
                &mut p_on,
                1,
                FmWorld::Maj127,
                8_192,
                0.10,
                true,
            );
            let (r_fz, ok_fz) = run_fm_phase(
                &mut ag_fz,
                &mut st_fz,
                &mut dr_fz,
                &mut p_fz,
                1,
                FmWorld::Maj127,
                8_192,
                0.10,
                false,
            );
            let ce = ag_on.conservation_error().max(ag_fz.conservation_error());
            max_cons_5b = max_cons_5b.max(ce);
            if !ok_tr || !ok_on || !ok_fz || ce >= 1e-12 {
                s_inv = false;
            }
            online_sum[ai] += r_on;
            frozen_sum[ai] += r_fz;
            s_fz[ai] = r_fz;
        }
        if s_fz[1] > s_fz[0] {
            alpha_beats_fix_fz += 1;
        }
        if s_fz[1] > s_fz[4] {
            alpha_beats_zero_fz += 1;
        }
        if s_inv {
            inv_5b += 1;
        }
    }
    let nf = SEED_COUNT as f64;
    let mut on_m = [0.0; 5];
    let mut fz_m = [0.0; 5];
    for ai in 0..5 {
        on_m[ai] = online_sum[ai] / nf;
        fz_m[ai] = frozen_sum[ai] / nf;
    }
    let alpha_vs_fix = fz_m[1] - fz_m[0];
    let alpha_vs_zero = fz_m[1] - fz_m[4];
    let pass_5b = alpha_vs_fix >= 0.040
        && alpha_beats_fix_fz >= 18
        && alpha_vs_zero >= 0.080
        && alpha_beats_zero_fz >= 22
        && on_m[4] >= 0.72
        && fz_m[4] <= 0.54
        && inv_5b == SEED_COUNT;
    println!(
        "  D126-5b [Forked Online vs Frozen Stable-M127 Wide-4]: inv={inv_5b}/24 max_cons={max_cons_5b:.2e}"
    );
    for ai in 0..5 {
        println!(
            "    {:14} | online={:.5} | frozen={:.5} | active={}/24",
            arm_specs[ai].0, on_m[ai], fz_m[ai], active_cnt[ai]
        );
    }
    println!(
        "  D126-5b [Gates]: Alpha-Fixed_fz={alpha_vs_fix:+.5} ({alpha_beats_fix_fz}/24) | Alpha-Zero_fz={alpha_vs_zero:+.5} ({alpha_beats_zero_fz}/24) | ZeroUnit(on={:.5}, fz={:.5}) => {}",
        on_m[4],
        fz_m[4],
        if pass_5b { "PASS" } else { "FAIL" }
    );
    pass_5a && pass_5b
}

pub fn run_stage12_6() -> bool {
    println!("=== ISLA v2 Stage 12.6 Confirmatory Suite (24 Unseen Seeds: 30900..=30923) ===");
    let r1 = run_d126_1();
    let r2 = run_d126_2();
    let r3 = run_d126_3();
    let r4 = run_d126_4();
    let r5 = run_d126_5();
    let passed = [r1, r2, r3, r4, r5].into_iter().filter(|&b| b).count();
    let all = r1 && r2 && r3 && r4 && r5;
    println!(
        "STAGE 12.6 SUMMARY: {passed}/5 passed (D126-1={} D126-2={} D126-3={} D126-4={} D126-5={}) => {}",
        if r1 { "PASS" } else { "FAIL" },
        if r2 { "PASS" } else { "FAIL" },
        if r3 { "PASS" } else { "FAIL" },
        if r4 { "PASS" } else { "FAIL" },
        if r5 { "PASS" } else { "FAIL" },
        if all { "PASS" } else { "FAIL" },
    );
    all
}
