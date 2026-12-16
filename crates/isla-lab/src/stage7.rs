//! Stage 7 confirmatory suite (`M0..M3` on 24 strictly unseen seeds `26000..=26023`):
//! unified revocable relational hypotheses (`RelationAgent`) covering continuous variable
//! binding, 10x extrapolation, zero-shot composition & local revocation (`M0`), learned
//! 8D diagonal-metric predicates vs isotropic ceiling (`M1`), reward-free signed vector-residual
//! dynamics discovery vs scalar-surprise ablation (`M2`), and interventional 3-state equivalence
//! (`Unknown` gate + anti-forgetting + action-permutation symmetry + pure merge retention, `M3`).

use isla_core::expr::next_u32;
use isla_core::{EquivState, GeoPredKind, RelationAgent, RelationConfig};

const S7_SEEDS: std::ops::RangeInclusive<u64> = 26000..=26023;
const N_SEEDS: usize = 24;

pub fn run_stage7() -> bool {
    println!(
        "\n=== ISLA v2 Stage 7 Confirmatory Suite (24 strictly unseen seeds 26000..=26023) ==="
    );
    let m0 = run_m0_continuous_binding_composition_revocation();
    let m1 = run_m1_diagonal_metric_8d();
    let m2 = run_m2_reward_free_vector_dynamics();
    let m3 = run_m3_interventional_equivalence();
    let all = m0 && m1 && m2 && m3;
    println!(
        "\nSTAGE 7 SUMMARY: M0={} M1={} M2={} M3={} => {}",
        pf(m0),
        pf(m1),
        pf(m2),
        pf(m3),
        if all { "ALL PASS" } else { "PARTIAL / FAIL" }
    );
    all
}

fn pf(b: bool) -> &'static str {
    if b { "PASS" } else { "FAIL" }
}

fn gauss_f64(rng: &mut u64) -> f64 {
    let u1 = (f64::from(next_u32(rng)) + 1.0) / (f64::from(u32::MAX) + 2.0);
    let u2 = (f64::from(next_u32(rng)) + 1.0) / (f64::from(u32::MAX) + 2.0);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn unif_f64(rng: &mut u64, lo: f64, hi: f64) -> f64 {
    let u = f64::from(next_u32(rng)) / f64::from(u32::MAX);
    lo + u * (hi - lo)
}

fn r2_score(preds: &[f64], trues: &[f64]) -> (f64, f64) {
    let n = preds.len().max(1) as f64;
    let mean = trues.iter().sum::<f64>() / n;
    let ss_res: f64 = preds
        .iter()
        .zip(trues.iter())
        .map(|(p, t)| (p - t).powi(2))
        .sum();
    let ss_tot: f64 = trues.iter().map(|t| (t - mean).powi(2)).sum();
    let rmse = (ss_res / n).sqrt();
    let r2 = if ss_tot <= 1e-12 {
        1.0
    } else {
        1.0 - ss_res / ss_tot
    };
    (rmse, r2)
}

struct M0Env {
    c_slot: usize,
    cue_bit: usize,
    cue_pol: u8,
    tog_a: u16,
    noop_a: u16,
}

impl M0Env {
    fn from_rng(rng: &mut u64) -> Self {
        let tog_a = (next_u32(rng) & 1) as u16;
        Self {
            c_slot: (next_u32(rng) as usize) % 3,
            cue_bit: (next_u32(rng) as usize) % 3,
            cue_pol: (next_u32(rng) & 1) as u8,
            tog_a,
            noop_a: 1 - tog_a,
        }
    }

    fn disc(&self, cue_on: bool, rng: &mut u64) -> [u8; 3] {
        let mut d = [
            (next_u32(rng) & 1) as u8,
            (next_u32(rng) & 1) as u8,
            (next_u32(rng) & 1) as u8,
        ];
        d[self.cue_bit] = if cue_on {
            self.cue_pol
        } else {
            1 - self.cue_pol
        };
        d
    }

    fn cont(&self, val: f64, rng: &mut u64) -> [f64; 3] {
        let mut v = [gauss_f64(rng), gauss_f64(rng), gauss_f64(rng)];
        v[self.c_slot] = val;
        v
    }
}

fn eval_m0_range(
    ag: &mut RelationAgent,
    env: &M0Env,
    lo: f64,
    hi: f64,
    with_delay: bool,
    n_eps: usize,
    rng: &mut u64,
) -> (f64, f64, f64, f64) {
    let (mut p0, mut t0, mut p1, mut t1) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut pall, mut tall) = (Vec::new(), Vec::new());
    for ep in 0..n_eps {
        ag.reset_runtime();
        let sc = if (next_u32(rng) & 1) == 0 { -1.0 } else { 1.0 };
        let sx = if (next_u32(rng) & 1) == 0 { -1.0 } else { 1.0 };
        let c = sc * unif_f64(rng, lo, hi);
        let x = sx * unif_f64(rng, lo, hi);
        let delay = if with_delay {
            1 + (next_u32(rng) as usize % 5)
        } else {
            0
        };
        let mut q = 0u8;
        let _ = ag.step_frozen(&env.cont(c, rng), &env.disc(true, rng), None, None);
        let mut pa = if delay == 0 {
            if (ep & 1) == 1 { env.tog_a } else { env.noop_a }
        } else {
            (next_u32(rng) & 1) as u16
        };
        for _ in 0..delay {
            if pa == env.tog_a {
                q ^= 1;
            }
            let _ = ag.step_frozen(
                &env.cont(gauss_f64(rng), rng),
                &env.disc(false, rng),
                Some(pa),
                None,
            );
            pa = (next_u32(rng) & 1) as u16;
        }
        if delay > 0 {
            let want_q = (ep & 1) as u8;
            pa = if q == want_q { env.noop_a } else { env.tog_a };
        }
        if pa == env.tog_a {
            q ^= 1;
        }
        let cx = env.cont(x, rng);
        let dx = env.disc(false, rng);
        let qp = ag.query(&cx, &dx, Some(pa), None);
        let fp = ag.step_frozen(&cx, &dx, Some(pa), None);
        assert_eq!(qp, fp, "M0 query != step_frozen");
        let y = if q == 0 { x } else { 2.0 * c - x };
        pall.push(fp.values[0]);
        tall.push(y);
        if q == 0 {
            p0.push(fp.values[0]);
            t0.push(y);
        } else {
            p1.push(fp.values[0]);
            t1.push(y);
        }
    }
    let (r0, _) = r2_score(&p0, &t0);
    let (r1, _) = r2_score(&p1, &t1);
    let (rall, r2all) = r2_score(&pall, &tall);
    (r0, r1, rall, r2all)
}

fn eval_m0_seed(seed: u64) -> (bool, bool, bool, bool, f64, f64, usize) {
    let mut rng = seed ^ 0x7000_0001;
    let env = M0Env::from_rng(&mut rng);
    let mut ag = RelationAgent::new(RelationConfig::continuous(3, 3, 2, 1, seed ^ 0x7010));
    let mut ag_nl = RelationAgent::new(RelationConfig {
        enable_latch: false,
        ..RelationConfig::continuous(3, 3, 2, 1, seed ^ 0x7010)
    });
    let mut ag_nm = RelationAgent::new(RelationConfig {
        enable_modes: false,
        ..RelationConfig::continuous(3, 3, 2, 1, seed ^ 0x7010)
    });

    for _ in 0..600 {
        ag.reset_episode();
        ag_nl.reset_episode();
        ag_nm.reset_episode();
        let c = unif_f64(&mut rng, -5.0, 5.0);
        let delay = 1 + (next_u32(&mut rng) as usize % 5);
        let mut q = 0u8;
        let (c0, d0) = (env.cont(c, &mut rng), env.disc(true, &mut rng));
        let _ = ag.observe(&c0, &d0, None, None, None, true);
        let _ = ag_nl.observe(&c0, &d0, None, None, None, true);
        let _ = ag_nm.observe(&c0, &d0, None, None, None, true);
        let mut pa = (next_u32(&mut rng) & 1) as u16;
        for _ in 0..delay {
            if pa == env.tog_a {
                q ^= 1;
            }
            let (cd, dd) = (
                env.cont(gauss_f64(&mut rng), &mut rng),
                env.disc(false, &mut rng),
            );
            let _ = ag.observe(&cd, &dd, Some(pa), None, None, true);
            let _ = ag_nl.observe(&cd, &dd, Some(pa), None, None, true);
            let _ = ag_nm.observe(&cd, &dd, Some(pa), None, None, true);
            pa = (next_u32(&mut rng) & 1) as u16;
        }
        if pa == env.tog_a {
            q ^= 1;
        }
        let x = unif_f64(&mut rng, -5.0, 5.0);
        let y = [if q == 0 { x } else { 2.0 * c - x }];
        let (cx, dx) = (env.cont(x, &mut rng), env.disc(false, &mut rng));
        let _ = ag.observe(&cx, &dx, Some(pa), None, Some(&y), true);
        let _ = ag_nl.observe(&cx, &dx, Some(pa), None, Some(&y), true);
        let _ = ag_nm.observe(&cx, &dx, Some(pa), None, Some(&y), true);
    }

    let snap = ag.model_bytes().unwrap();
    let (r0_in, r1_in, _, _) = eval_m0_range(&mut ag, &env, 0.0, 5.0, true, 100, &mut rng);
    let (_, _, r_oo, r2_oo) = eval_m0_range(&mut ag, &env, 15.0, 50.0, false, 100, &mut rng);
    let (nl0, nl1, _, _) = eval_m0_range(&mut ag_nl, &env, 0.0, 5.0, true, 100, &mut rng);
    let (nm0, nm1, _, _) = eval_m0_range(&mut ag_nm, &env, 0.0, 5.0, true, 100, &mut rng);
    let nl_pass = nl0 < 0.05 && nl1 < 0.05;
    let nm_pass = nm0 < 0.05 && nm1 < 0.05;

    // M0e: Strictly frozen zero-shot composition F_d(F_c(x)) = x + 2(d - c).
    let (mut cp, mut ct) = (Vec::with_capacity(100), Vec::with_capacity(100));
    for _ in 0..100 {
        ag.reset_runtime();
        let (c, d, x) = (
            unif_f64(&mut rng, -25.0, 25.0),
            unif_f64(&mut rng, -25.0, 25.0),
            unif_f64(&mut rng, -25.0, 25.0),
        );
        let _ = ag.step_frozen(
            &env.cont(c, &mut rng),
            &env.disc(true, &mut rng),
            None,
            None,
        );
        let x1 = ag
            .step_frozen(
                &env.cont(x, &mut rng),
                &env.disc(false, &mut rng),
                Some(env.tog_a),
                None,
            )
            .values[0];
        let _ = ag.step_frozen(
            &env.cont(d, &mut rng),
            &env.disc(true, &mut rng),
            Some(env.noop_a),
            None,
        );
        let x2 = ag
            .step_frozen(
                &env.cont(x1, &mut rng),
                &env.disc(false, &mut rng),
                Some(env.noop_a),
                None,
            )
            .values[0];
        cp.push(x2);
        ct.push(x + 2.0 * (d - c));
    }
    assert_eq!(snap, ag.model_bytes().unwrap(), "M0 frozen mutated model");
    let (r_cmp, r2_cmp) = r2_score(&cp, &ct);
    let pre_modes = ag.n_modes();
    let pre_latches = ag.latched_slots();

    // M0f: Phase 2 local shift on q=1 ONLY (2c - x -> c + x) while q=0 stays y = x.
    let (mut sum_q0, mut max_q0, mut n_chk) = (0.0f64, 0.0f64, 0usize);
    for ep in 1..=400usize {
        ag.reset_episode();
        let (c, x) = (unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0));
        let q = (ep & 1) as u8;
        let _ = ag.observe(
            &env.cont(c, &mut rng),
            &env.disc(true, &mut rng),
            None,
            None,
            None,
            true,
        );
        let a = if q == 1 { env.tog_a } else { env.noop_a };
        let y = [if q == 0 { x } else { c + x }];
        let _ = ag.observe(
            &env.cont(x, &mut rng),
            &env.disc(false, &mut rng),
            Some(a),
            None,
            Some(&y),
            true,
        );
        if ep % 20 == 0 {
            let mut pr = ag.clone();
            let mut sq = 0.0f64;
            for _ in 0..20 {
                pr.reset_runtime();
                let (cc, xx) = (unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0));
                let _ = pr.step_frozen(
                    &env.cont(cc, &mut rng),
                    &env.disc(true, &mut rng),
                    None,
                    None,
                );
                let p = pr.step_frozen(
                    &env.cont(xx, &mut rng),
                    &env.disc(false, &mut rng),
                    Some(env.noop_a),
                    None,
                );
                sq += (p.values[0] - xx).powi(2);
            }
            let rq0 = (sq / 20.0).sqrt();
            sum_q0 += rq0;
            max_q0 = max_q0.max(rq0);
            n_chk += 1;
        }
    }
    let mean_q0 = sum_q0 / n_chk.max(1) as f64;
    let mut sq1 = 0.0f64;
    for _ in 0..100 {
        ag.reset_runtime();
        let sc = if (next_u32(&mut rng) & 1) == 0 {
            -1.0
        } else {
            1.0
        };
        let sx = if (next_u32(&mut rng) & 1) == 0 {
            -1.0
        } else {
            1.0
        };
        let (c, x) = (
            sc * unif_f64(&mut rng, 15.0, 50.0),
            sx * unif_f64(&mut rng, 15.0, 50.0),
        );
        let _ = ag.step_frozen(
            &env.cont(c, &mut rng),
            &env.disc(true, &mut rng),
            None,
            None,
        );
        let p = ag.step_frozen(
            &env.cont(x, &mut rng),
            &env.disc(false, &mut rng),
            Some(env.tog_a),
            None,
        );
        sq1 += (p.values[0] - (c + x)).powi(2);
    }
    let r1_new = (sq1 / 100.0).sqrt();

    // Pure continuous white-noise negative control.
    let mut ag_wn = RelationAgent::new(RelationConfig::continuous(3, 3, 2, 1, seed ^ 0x7020));
    let mut pa_w = None;
    for _ in 0..1000 {
        let cv = [
            gauss_f64(&mut rng),
            gauss_f64(&mut rng),
            gauss_f64(&mut rng),
        ];
        let dv = [
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let y = [gauss_f64(&mut rng)];
        let _ = ag_wn.observe(&cv, &dv, pa_w, None, Some(&y), true);
        pa_w = Some((next_u32(&mut rng) & 1) as u16);
    }
    let wn_ok = ag_wn.stats().promoted_relations == 0
        && ag_wn.n_modes() == 1
        && ag_wn.stats().max_modes_seen == 1;

    let ok = pre_modes == 2
        && pre_latches >= 1
        && r0_in < 0.05
        && r1_in < 0.05
        && r_oo < 0.15
        && r2_oo >= 0.999
        && r_cmp < 0.25
        && r2_cmp >= 0.999
        && mean_q0 < 0.05
        && max_q0 < 0.15
        && r1_new < 0.15
        && wn_ok;
    if !ok {
        println!(
            "  MISS seed {seed}: st={pre_modes} l={pre_latches} in=({r0_in:.3},{r1_in:.3}) oo=({r_oo:.3},R2={r2_oo:.4}) cmp=({r_cmp:.3},R2={r2_cmp:.4}) p2=(m0={mean_q0:.3},max0={max_q0:.3},q1n={r1_new:.3}) wn={wn_ok}"
        );
    }
    (ok, nl_pass, nm_pass, wn_ok, r_oo, r_cmp, pre_latches)
}

fn run_m0_continuous_binding_composition_revocation() -> bool {
    println!(
        "\n-- M0: Continuous Binding, 10x Extrapolation, Zero-Shot F_d(F_c(x)) & Local Revocation --"
    );
    let (mut passed, mut nl_n, mut nm_n, mut wn_n) = (0usize, 0usize, 0usize, 0usize);
    let (mut s_oo, mut s_cmp, mut s_lat) = (0.0f64, 0.0f64, 0usize);
    for seed in S7_SEEDS {
        let (ok, nl, nm, wn, oo, cmp, lat) = eval_m0_seed(seed);
        passed += usize::from(ok);
        nl_n += usize::from(nl);
        nm_n += usize::from(nm);
        wn_n += usize::from(wn);
        s_oo += oo;
        s_cmp += cmp;
        s_lat += lat;
    }
    let ok = passed >= 20 && nl_n <= 1 && nm_n <= 1;
    println!(
        "M0 RESULT: {passed}/{N_SEEDS} (need >=20) | ablations: no_latch={nl_n}/{N_SEEDS} no_modes={nm_n}/{N_SEEDS} (need <=1) | wn_zero_fp={wn_n}/{N_SEEDS} | means=(oo_rmse={:.4}, cmp_rmse={:.4}, latches={:.2}) => {}",
        s_oo / N_SEEDS as f64,
        s_cmp / N_SEEDS as f64,
        s_lat as f64 / N_SEEDS as f64,
        pf(ok)
    );
    ok
}

fn run_m1_diagonal_metric_8d() -> bool {
    println!(
        "\n-- M1: Learned Diagonal-Metric Predicates in 8D (6 Noise Dims) + White-Noise Immunity --"
    );
    let (mut passed, mut iso_90, mut wn_ok_n, mut diag_kind_n) = (0usize, 0usize, 0usize, 0usize);
    let (mut s_1a, mut s_iso, mut s_1b) = (0.0f64, 0.0f64, 0.0f64);
    for seed in S7_SEEDS {
        let mut rng = seed ^ 0x7100_0001;
        let i1 = (next_u32(&mut rng) as usize) % 8;
        let i2 = (i1 + 1 + (next_u32(&mut rng) as usize % 7)) % 8;
        let mu1 = unif_f64(&mut rng, -0.5, 0.5);
        let mu2 = unif_f64(&mut rng, -0.5, 0.5);
        let r2 = 2.0 * 2.0f64.ln() + 0.65 * (mu1 * mu1 + mu2 * mu2);

        let mut ag1a = RelationAgent::new(RelationConfig::binary(8, 0, 0, seed ^ 0x7101));
        let mut ag1a_iso = RelationAgent::new(RelationConfig {
            isotropic_metric_only: true,
            ..RelationConfig::binary(8, 0, 0, seed ^ 0x7101)
        });
        for _ in 0..1500 {
            let x: Vec<f64> = (0..8).map(|_| gauss_f64(&mut rng)).collect();
            let y = [f64::from(u8::from(
                (x[i1] - mu1).powi(2) + (x[i2] - mu2).powi(2) < r2,
            ))];
            let _ = ag1a.observe(&x, &[], None, None, Some(&y), true);
            let _ = ag1a_iso.observe(&x, &[], None, None, Some(&y), true);
        }
        let snap1a = ag1a.model_bytes().unwrap();
        let (mut ok1a, mut ok_iso) = (0usize, 0usize);
        for _ in 0..400 {
            let x: Vec<f64> = (0..8).map(|_| gauss_f64(&mut rng)).collect();
            let y = (x[i1] - mu1).powi(2) + (x[i2] - mu2).powi(2) < r2;
            let qp = ag1a.query(&x, &[], None, None);
            let fp = ag1a.step_frozen(&x, &[], None, None);
            assert_eq!(qp, fp, "M1a query != step_frozen");
            ok1a += usize::from((fp.values[0] >= 0.5) == y);
            ok_iso += usize::from((ag1a_iso.query(&x, &[], None, None).values[0] >= 0.5) == y);
        }
        assert_eq!(
            snap1a,
            ag1a.model_bytes().unwrap(),
            "M1a frozen mutated model"
        );

        let ang = unif_f64(&mut rng, 0.0, std::f64::consts::TAU);
        let (w1, w2) = (ang.cos(), ang.sin());
        let thr = unif_f64(&mut rng, -0.25, 0.25);
        let mut ag1b = RelationAgent::new(RelationConfig::binary(8, 0, 0, seed ^ 0x7102));
        for _ in 0..1000 {
            let x: Vec<f64> = (0..8).map(|_| gauss_f64(&mut rng)).collect();
            let y = [f64::from(u8::from(w1 * x[i1] + w2 * x[i2] > thr))];
            let _ = ag1b.observe(&x, &[], None, None, Some(&y), true);
        }
        let snap1b = ag1b.model_bytes().unwrap();
        let mut ok1b = 0usize;
        for _ in 0..400 {
            let x: Vec<f64> = (0..8).map(|_| gauss_f64(&mut rng)).collect();
            let y = w1 * x[i1] + w2 * x[i2] > thr;
            ok1b += usize::from((ag1b.step_frozen(&x, &[], None, None).values[0] >= 0.5) == y);
        }
        assert_eq!(
            snap1b,
            ag1b.model_bytes().unwrap(),
            "M1b frozen mutated model"
        );

        let mut ag1c = RelationAgent::new(RelationConfig::binary(8, 0, 0, seed ^ 0x7103));
        for _ in 0..1500 {
            let x: Vec<f64> = (0..8).map(|_| gauss_f64(&mut rng)).collect();
            let y = [f64::from((next_u32(&mut rng) & 1) as u8)];
            let _ = ag1c.observe(&x, &[], None, None, Some(&y), true);
        }
        let acc1a = ok1a as f64 / 400.0;
        let acc_iso = ok_iso as f64 / 400.0;
        let acc1b = ok1b as f64 / 400.0;
        let wn_ok = ag1c.stats().promoted_predicates == 0;
        s_1a += acc1a;
        s_iso += acc_iso;
        s_1b += acc1b;
        iso_90 += usize::from(acc_iso >= 0.90);
        wn_ok_n += usize::from(wn_ok);
        diag_kind_n += usize::from(ag1a.active_geo_kind() == Some(GeoPredKind::DiagBall));
        let ok = acc1a >= 0.90 && acc1b >= 0.93 && wn_ok;
        passed += usize::from(ok);
        if !ok {
            println!(
                "  MISS seed {seed}: M1a={acc1a:.3} ({:?}) iso={acc_iso:.3} M1b={acc1b:.3} ({:?}) wn_prom={}",
                ag1a.active_geo_kind(),
                ag1b.active_geo_kind(),
                ag1c.stats().promoted_predicates
            );
        }
    }
    let ok = passed >= 20 && iso_90 == 0;
    println!(
        "M1 RESULT: {passed}/{N_SEEDS} (need >=20) | M1a_mean={:.3} (DiagBall={diag_kind_n}/{N_SEEDS}) vs iso_mean={:.3} (iso>=0.90: {iso_90}/{N_SEEDS}, need 0) | M1b_mean={:.3} | M1c_zero_fp={wn_ok_n}/{N_SEEDS} => {}",
        s_1a / N_SEEDS as f64,
        s_iso / N_SEEDS as f64,
        s_1b / N_SEEDS as f64,
        pf(ok)
    );
    ok
}

fn run_m2_reward_free_vector_dynamics() -> bool {
    println!(
        "\n-- M2: Reward-Free Signed Vector-Residual Hidden Dynamics Discovery (+ Ablation) --"
    );
    let (mut passed, mut sc_pass, mut wn_ok_n) = (0usize, 0usize, 0usize);
    let (mut s_dir, mut s_rmse) = (0.0f64, 0.0f64);
    for seed in S7_SEEDS {
        let mut rng = seed ^ 0x7200_0001;
        let theta = unif_f64(&mut rng, 0.0, std::f64::consts::TAU);
        let (vx, vy) = (theta.cos(), theta.sin());
        let p_slot = (next_u32(&mut rng) as usize) % 3;
        let p_inv = (next_u32(&mut rng) & 1) as u8;
        let mut ag = RelationAgent::new(RelationConfig::continuous(2, 3, 2, 2, seed ^ 0x7201));
        let mut ag_sc = RelationAgent::new(RelationConfig {
            scalar_surprise_only: true,
            ..RelationConfig::continuous(2, 3, 2, 2, seed ^ 0x7201)
        });
        let (mut q, mut pos, mut prev_a) = (0u8, [0.0f64, 0.0f64], None);
        for _ in 0..1200 {
            let pulse = (next_u32(&mut rng) & 1) as u8;
            q ^= pulse;
            let mut disc = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            disc[p_slot] = pulse ^ p_inv;
            let act = (next_u32(&mut rng) & 1) as u16;
            let sgn = (if q == 0 { 1.0 } else { -1.0 }) * (if act == 1 { 1.0 } else { -1.0 });
            let dx = [
                sgn * vx + 0.02 * gauss_f64(&mut rng),
                sgn * vy + 0.02 * gauss_f64(&mut rng),
            ];
            let _ = ag.observe(&pos, &disc, prev_a, Some(act), Some(&dx), true);
            let _ = ag_sc.observe(&pos, &disc, prev_a, Some(act), Some(&dx), true);
            prev_a = Some(act);
            pos[0] = (pos[0] + dx[0]).clamp(-5.0, 5.0);
            pos[1] = (pos[1] + dx[1]).clamp(-5.0, 5.0);
        }
        let snap = ag.model_bytes().unwrap();
        let (mut dir_ok, mut sq) = (0usize, 0.0f64);
        for _ in 0..300 {
            let pulse = (next_u32(&mut rng) & 1) as u8;
            q ^= pulse;
            let mut disc = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            disc[p_slot] = pulse ^ p_inv;
            let act = (next_u32(&mut rng) & 1) as u16;
            let sgn = (if q == 0 { 1.0 } else { -1.0 }) * (if act == 1 { 1.0 } else { -1.0 });
            let dx = [sgn * vx, sgn * vy];
            let qp = ag.query(&pos, &disc, prev_a, Some(act));
            let fp = ag.step_frozen(&pos, &disc, prev_a, Some(act));
            assert_eq!(qp, fp, "M2 query != step_frozen");
            prev_a = Some(act);
            dir_ok += usize::from(fp.values[0] * dx[0] + fp.values[1] * dx[1] > 0.5);
            sq += 0.5 * ((fp.values[0] - dx[0]).powi(2) + (fp.values[1] - dx[1]).powi(2));
        }
        assert_eq!(snap, ag.model_bytes().unwrap(), "M2 frozen mutated model");
        let dir_acc = dir_ok as f64 / 300.0;
        let rmse = (sq / 300.0).sqrt();

        let mut ag_wn = RelationAgent::new(RelationConfig::continuous(2, 3, 2, 2, seed ^ 0x7202));
        let mut paw = None;
        for _ in 0..1200 {
            let disc = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let act = (next_u32(&mut rng) & 1) as u16;
            let dx = [gauss_f64(&mut rng), gauss_f64(&mut rng)];
            let _ = ag_wn.observe(&[0.0, 0.0], &disc, paw, Some(act), Some(&dx), true);
            paw = Some(act);
        }
        let wn_ok = ag_wn.n_modes() == 1 && ag_wn.stats().max_modes_seen == 1;
        wn_ok_n += usize::from(wn_ok);
        sc_pass += usize::from(ag_sc.n_modes() >= 2);
        s_dir += dir_acc;
        s_rmse += rmse;
        let ok = ag.n_modes() == 2 && dir_acc >= 0.99 && rmse < 0.10 && wn_ok;
        passed += usize::from(ok);
        if !ok {
            println!(
                "  MISS seed {seed}: st={} dir={dir_acc:.3} rmse={rmse:.4} wn={wn_ok} sc_st={}",
                ag.n_modes(),
                ag_sc.n_modes()
            );
        }
    }
    let ok = passed >= 20 && sc_pass <= 1;
    println!(
        "M2 RESULT: {passed}/{N_SEEDS} (need >=20, dir={:.3}, rmse={:.4}) | scalar_surprise_only={sc_pass}/{N_SEEDS} (need <=1) | wn_zero_spike={wn_ok_n}/{N_SEEDS} => {}",
        s_dir / N_SEEDS as f64,
        s_rmse / N_SEEDS as f64,
        pf(ok)
    );
    ok
}

fn eval_m3a_seed(seed: u64) -> (bool, f64, u64, usize) {
    let mut rng = seed ^ 0x7300_0001;
    let p_slot = (next_u32(&mut rng) as usize) % 3;
    let p_inv = (next_u32(&mut rng) & 1) as u8;
    let mut ag = RelationAgent::new(RelationConfig::binary(0, 3, 2, seed ^ 0x7301));
    let (mut h, mut pa, mut rew) = (0u8, None, 0.0);
    for _ in 0..1200 {
        let s = (next_u32(&mut rng) & 1) as u8;
        h ^= s;
        let mut disc = [
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        disc[p_slot] = s ^ p_inv;
        let a = ag.step_control(&[], &disc, pa, rew, 100, true);
        pa = Some(a);
        rew = f64::from(u8::from(a == u16::from(h)));
    }
    let pre_m = ag.stats().bisim_merged;
    let mut ok_n = 0usize;
    for t in 0..2400usize {
        let s = (next_u32(&mut rng) & 1) as u8;
        h ^= s;
        let mut disc = [
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        disc[p_slot] = s ^ p_inv;
        let g = ag.query_action(&[], &disc, pa);
        let a = ag.step_control(&[], &disc, pa, rew, 5, true);
        if t >= 1200 && g == Some(u16::from(h)) {
            ok_n += 1;
        }
        pa = Some(a);
        rew = f64::from(u8::from(a == u16::from(h)));
    }
    let acc = ok_n as f64 / 1200.0;
    let dm = ag.stats().bisim_merged - pre_m;
    let syms = ag.validated_symmetries().len();
    let ok = ag.n_modes() == 2 && dm == 0 && acc >= 0.98 && syms >= 1;
    if !ok {
        println!(
            "  MISS(M3a) seed {seed}: st={} false_merges={dm} acc={acc:.3} syms={syms}",
            ag.n_modes()
        );
    }
    (ok, acc, dm, syms)
}

fn eval_m3b_seed(seed: u64) -> (bool, u64) {
    let mut rng = seed ^ 0x7310_0001;
    let mut ag = RelationAgent::new(RelationConfig::binary(0, 3, 2, seed ^ 0x7302));
    let (mut h, mut pa, mut rew) = (0u8, None, 0.0);
    for _ in 0..600 {
        let s = (next_u32(&mut rng) & 1) as u8;
        h ^= s;
        let disc = [
            s,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let _ = ag.step_control(&[], &disc, pa, rew, 0, true);
        let a = if h == 0 {
            (next_u32(&mut rng) & 1) as u16
        } else {
            0
        };
        pa = Some(a);
        rew = f64::from(u8::from(h == 0 && a == 0));
    }
    for _ in 0..320 {
        let s = (next_u32(&mut rng) & 1) as u8;
        h ^= s;
        let disc = [
            s,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let _ = ag.step_control(&[], &disc, pa, rew, 0, true);
        let a = if h == 0 {
            (next_u32(&mut rng) & 1) as u16
        } else {
            0
        };
        pa = Some(a);
        rew = f64::from(u8::from(a == 0));
    }
    let unk_blocks = ag.stats().unknown_blocks;
    let unk_ok = ag.n_modes() == 2
        && matches!(
            ag.classify_pair(0, 1),
            EquivState::Unknown {
                probe_action: 1,
                ..
            }
        )
        && ag.distinguishing_probe().is_some_and(|(_, a)| a == 1);

    let (mut br_a, mut br_b) = (ag.clone(), ag.clone());
    let (mut ha, mut paa, mut rewa) = (h, pa, rew);
    let (mut hb, mut pab, mut rewb) = (h, pa, rew);
    for _ in 0..160 {
        let s = (next_u32(&mut rng) & 1) as u8;
        ha ^= s;
        hb ^= s;
        let disc = [
            s,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let _ = br_a.step_control(&[], &disc, paa, rewa, 0, true);
        let _ = br_b.step_control(&[], &disc, pab, rewb, 0, true);
        let a = if ha == 1 {
            1
        } else {
            (next_u32(&mut rng) & 1) as u16
        };
        paa = Some(a);
        pab = Some(a);
        rewa = f64::from(u8::from(a == 0));
        rewb = f64::from(u8::from(a == 0 || hb == 1));
    }
    let ok = unk_ok && br_a.n_modes() == 1 && br_b.n_modes() == 2;
    if !ok {
        println!(
            "  MISS(M3b) seed {seed}: unk={unk_ok} br_a={} br_b={}",
            br_a.n_modes(),
            br_b.n_modes()
        );
    }
    (ok, unk_blocks)
}

fn eval_m3c_seed(seed: u64) -> (bool, bool) {
    let mut rng = seed ^ 0x7320_0001;
    let pat = [1u8, 0, 0];
    let mut p3 = RelationAgent::new(RelationConfig::binary(0, 1, 0, seed ^ 0x7303));
    let mut p3_off = RelationAgent::new(RelationConfig {
        enable_bisim: false,
        ..RelationConfig::binary(0, 1, 0, seed ^ 0x7303)
    });
    for t in 0..600usize {
        let o = [pat[t % 3]];
        let y = [f64::from(pat[(t + 1) % 3])];
        let _ = p3.observe(&[], &o, None, None, Some(&y), true);
        let _ = p3_off.observe(&[], &o, None, None, Some(&y), true);
    }
    let (p3_pre, p3_ps) = (p3.n_modes(), p3.stats());
    for t in 600..1200usize {
        let o = [pat[t % 3]];
        let _ = p3.observe(&[], &o, None, None, Some(&[0.0]), true);
        let _ = p3_off.observe(&[], &o, None, None, Some(&[0.0]), true);
    }
    let mut ic = RelationAgent::new(RelationConfig::binary(0, 3, 2, seed ^ 0x7304));
    let mut ic_off = RelationAgent::new(RelationConfig {
        enable_bisim: false,
        ..RelationConfig::binary(0, 3, 2, seed ^ 0x7304)
    });
    let (mut h, mut pa, mut rew) = (0u8, None, 0.0);
    for _ in 0..600 {
        let s = (next_u32(&mut rng) & 1) as u8;
        h ^= s;
        let disc = [
            s,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let a = ic.step_control(&[], &disc, pa, rew, 100, true);
        let _ = ic_off.step_control(&[], &disc, pa, rew, 100, true);
        pa = Some(a);
        rew = f64::from(u8::from(a == u16::from(h)));
    }
    let (ic_pre, ic_ps) = (ic.n_modes(), ic.stats());
    for _ in 0..600 {
        let s = (next_u32(&mut rng) & 1) as u8;
        let disc = [
            s,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let a = ic.step_control(&[], &disc, pa, rew, 100, true);
        let _ = ic_off.step_control(&[], &disc, pa, rew, 100, true);
        pa = Some(a);
        rew = 0.0;
    }
    let ok = p3_pre == 3
        && p3.n_modes() == 1
        && p3.stats().bisim_merged - p3_ps.bisim_merged >= 2
        && p3.stats().pruned_unreachable == p3_ps.pruned_unreachable
        && ic_pre == 2
        && ic.n_modes() == 1
        && ic.stats().bisim_merged - ic_ps.bisim_merged >= 1
        && ic.stats().pruned_unreachable == ic_ps.pruned_unreachable;
    let off_collapsed = p3_off.n_modes() <= 2 || ic_off.n_modes() <= 1;
    if !ok {
        println!(
            "  MISS(M3c) seed {seed}: p3=({p3_pre}->{},db={},dp={}) ic=({ic_pre}->{},db={},dp={}) off=({},{})",
            p3.n_modes(),
            p3.stats().bisim_merged - p3_ps.bisim_merged,
            p3.stats().pruned_unreachable - p3_ps.pruned_unreachable,
            ic.n_modes(),
            ic.stats().bisim_merged - ic_ps.bisim_merged,
            ic.stats().pruned_unreachable - ic_ps.pruned_unreachable,
            p3_off.n_modes(),
            ic_off.n_modes()
        );
    }
    (ok, off_collapsed)
}

fn run_m3_interventional_equivalence() -> bool {
    println!(
        "\n-- M3: Interventional Equivalence (Anti-Forgetting, Unknown Gate, Symmetry & Pure Merge) --"
    );
    let (mut ok_a, mut ok_b, mut ok_c, mut off_c) = (0usize, 0usize, 0usize, 0usize);
    let (mut s_acc, mut tot_false_m, mut tot_unk_blk, mut sym_n) = (0.0f64, 0u64, 0u64, 0usize);
    for seed in S7_SEEDS {
        let (pa, acc, dm, syms) = eval_m3a_seed(seed);
        let (pb, ublk) = eval_m3b_seed(seed);
        let (pc, off) = eval_m3c_seed(seed);
        ok_a += usize::from(pa);
        ok_b += usize::from(pb);
        ok_c += usize::from(pc);
        off_c += usize::from(off);
        s_acc += acc;
        tot_false_m += dm;
        tot_unk_blk += ublk;
        sym_n += usize::from(syms >= 1);
    }
    let ok = ok_a >= 21 && ok_b == N_SEEDS && ok_c >= 20 && off_c <= 2;
    println!(
        "M3 RESULT: M3a={ok_a}/{N_SEEDS} (need >=21, acc={:.3}, false_merges={tot_false_m}, syms={sym_n}/{N_SEEDS}) | M3b={ok_b}/{N_SEEDS} (need 24/24, unk_blocks={tot_unk_blk}) | M3c={ok_c}/{N_SEEDS} (need >=20) bisim_off={off_c}/{N_SEEDS} (need <=2) => {}",
        s_acc / N_SEEDS as f64,
        pf(ok)
    );
    ok
}
