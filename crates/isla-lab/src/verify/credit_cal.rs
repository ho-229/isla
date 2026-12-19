//! Stage 12.8 Credit Self-Calibration (`CreditCalibrator`) hard architectural invariant
//! verification (Check #7, dev seeds `8990..=8999`).

use super::next_u32;
use isla_core::{CreditCalConfig, CreditCalibrator, SplitHalfOutcome, load_bytes, save_bytes};

fn u01(r: &mut u64) -> f64 {
    (next_u32(r) as f64) / ((u32::MAX as f64) + 1.0)
}

fn sign(r: &mut u64) -> f64 {
    if (next_u32(r) & 1) == 0 { 1.0 } else { -1.0 }
}

fn rand4(r: &mut u64) -> [f64; 4] {
    [sign(r), sign(r), sign(r), sign(r)]
}

fn bernoulli_mean(p: f64, n: usize, r: &mut u64) -> f64 {
    let mut s = 0.0;
    for _ in 0..n {
        if u01(r) < p {
            s += 1.0;
        }
    }
    s / (n.max(1) as f64)
}

fn split_half_audit(
    p_cand: f64,
    p_ref: f64,
    half_k: usize,
    g_star: f64,
    r: &mut u64,
) -> SplitHalfOutcome {
    let d1 = bernoulli_mean(p_cand, half_k, r) - bernoulli_mean(p_ref, half_k, r);
    let d2 = bernoulli_mean(p_cand, half_k, r) - bernoulli_mean(p_ref, half_k, r);
    SplitHalfOutcome::from_halves(d1, d2, g_star)
}

pub(super) fn check_stage12_8_credit_calibration() -> bool {
    // 1. Read-only query, unaudited immutability (500 steps), learn=false immutability,
    //    mid-run save/load byte-exact continuation, & conservation (seed 8990).
    {
        let mut cal = CreditCalibrator::new(CreditCalConfig::new(4, 8990));
        let mut er = 8990u64 * 1009 + 1;
        let mut obs = rand4(&mut er);
        cal.step_observe(&obs);
        for _ in 0..240 {
            let est = cal.predict(0.35);
            let out = split_half_audit(0.25, 0.70, 8, est.corrected_credit, &mut er);
            obs = rand4(&mut er);
            cal.step_audited(0.35, out, &obs, true);
        }
        let full_snap = save_bytes(&cal).unwrap();
        let _ = cal.predict(0.35);
        let _ = cal.stats();
        let _ = cal.conservation_error();
        if full_snap != save_bytes(&cal).unwrap() {
            println!("  [FAIL] Stage 12.8 read-only query mutated CreditCalibrator");
            return false;
        }

        let m_snap = cal.model_bytes().unwrap();
        let mut cal_un = cal.clone();
        let mut er_un = er;
        for _ in 0..500 {
            let o = rand4(&mut er_un);
            cal_un.step_unaudited(&o);
        }
        if m_snap != cal_un.model_bytes().unwrap() || cal_un.stats().unaudited_steps != 500 {
            println!("  [FAIL] Stage 12.8 step_unaudited mutated model_bytes");
            return false;
        }
        let out_fz = split_half_audit(0.80, 0.20, 8, 0.35, &mut er_un);
        let o_fz = rand4(&mut er_un);
        cal_un.step_audited(0.35, out_fz, &o_fz, false);
        if m_snap != cal_un.model_bytes().unwrap() {
            println!("  [FAIL] Stage 12.8 step_audited(learn=false) mutated model_bytes");
            return false;
        }

        let mut copy: CreditCalibrator = load_bytes(&full_snap).unwrap();
        let mut er_c = er;
        for t in 0..64usize {
            let e1 = cal.predict(0.35);
            let e2 = copy.predict(0.35);
            if e1 != e2 {
                println!("  [FAIL] Stage 12.8 checkpoint prediction diverged");
                return false;
            }
            let o1 = rand4(&mut er);
            let o2 = rand4(&mut er_c);
            if t % 3 == 0 {
                let out1 = split_half_audit(0.75, 0.40, 8, e1.corrected_credit, &mut er);
                let out2 = split_half_audit(0.75, 0.40, 8, e2.corrected_credit, &mut er_c);
                cal.step_audited(0.35, out1, &o1, true);
                copy.step_audited(0.35, out2, &o2, true);
            } else {
                cal.step_unaudited(&o1);
                copy.step_unaudited(&o2);
            }
        }
        if save_bytes(&cal).unwrap() != save_bytes(&copy).unwrap()
            || cal.conservation_error() >= 1e-12
        {
            println!("  [FAIL] Stage 12.8 checkpoint continuation or conservation failed");
            return false;
        }
    }

    // 2. Unobservable twin-world invariance (seeds 8991..=8992).
    for seed in 8991u64..=8992 {
        let mut m1 = CreditCalibrator::new(CreditCalConfig::new(4, seed));
        let mut m2 = CreditCalibrator::new(CreditCalConfig::new(4, seed));
        let mut er1 = seed * 5003 + 1;
        let mut er2 = er1;
        let mut pr1 = seed * 5003 + 2;
        let mut pr2 = pr1;
        let o0 = rand4(&mut er1);
        let _ = rand4(&mut er2);
        m1.step_observe(&o0);
        m2.step_observe(&o0);
        for t in 0..512usize {
            let obs_fb = (t % 2) == 0;
            let e1 = m1.predict(0.35);
            let e2 = m2.predict(0.35);
            let v1 = e1.should_verify(0.08) || u01(&mut pr1) < 0.12;
            let v2 = e2.should_verify(0.08) || u01(&mut pr2) < 0.12;
            if v1 != v2 {
                println!("  [FAIL] Stage 12.8 unobservable twin diverged on decisions");
                return false;
            }
            let n1 = rand4(&mut er1);
            let n2 = rand4(&mut er2);
            if obs_fb && v1 {
                let out1 = split_half_audit(0.75, 0.40, 8, e1.corrected_credit, &mut er1);
                let out2 = split_half_audit(0.75, 0.40, 8, e2.corrected_credit, &mut er2);
                m1.step_audited(0.35, out1, &n1, true);
                m2.step_audited(0.35, out2, &n2, true);
            } else {
                m1.step_unaudited(&n1);
                m2.step_unaudited(&n2);
            }
        }
        if m1.model_bytes().unwrap() != m2.model_bytes().unwrap() {
            println!("  [FAIL] Stage 12.8 unobservable twin diverged on model_bytes");
            return false;
        }
    }

    // 3. Zero-advantage split-half null world silence (seeds 8993..=8994).
    for seed in 8993u64..=8994 {
        let mut cfg = CreditCalConfig::new(4, seed);
        cfg.max_units = 16;
        let mut cal = CreditCalibrator::new(cfg);
        let mut er = seed * 5011 + 1;
        let mut pr = seed * 5011 + 2;
        let mut obs = rand4(&mut er);
        cal.step_observe(&obs);
        let mut late_ver = 0usize;
        let mut late_bias = 0.0;
        let mut late_vov = 0.0;
        for t in 0..1_024usize {
            let est = cal.predict(0.0);
            let verify = est.should_verify(0.08) || u01(&mut pr) < 0.12;
            if t >= 512 {
                late_bias += est.bias_pred.abs() / 512.0;
                late_vov += est.vov_pred / 512.0;
                if verify {
                    late_ver += 1;
                }
            }
            obs = rand4(&mut er);
            if verify {
                let out = split_half_audit(0.50, 0.50, 8, est.corrected_credit, &mut er);
                cal.step_audited(0.0, out, &obs, true);
            } else {
                cal.step_unaudited(&obs);
            }
        }
        let st = cal.stats();
        let ver_rate = (late_ver as f64) / 512.0;
        if st.max_c_seen > 0.0
            || late_bias > 0.08
            || late_vov > 0.05
            || ver_rate > 0.25
            || st.conservation_error >= 1e-12
        {
            println!(
                "  [FAIL] Stage 12.8 null-world silence violated seed={seed} max_c={} bias={late_bias:.4} vov={late_vov:.4} ver={ver_rate:.3}",
                st.max_c_seen
            );
            return false;
        }
    }

    // 4. Frozen zero-shot 7x verification price jump invariance (seed 8995).
    {
        let seed = 8995u64;
        let mut cal = CreditCalibrator::new(CreditCalConfig::new(4, seed));
        let mut er = seed * 6007 + 1;
        let mut pr = seed * 6007 + 2;
        let mut obs = rand4(&mut er);
        cal.step_observe(&obs);
        for _ in 0..1_536usize {
            let trap = obs[0] * obs[1] > 0.0;
            let (p_c, p_r) = if !trap {
                (0.75, 0.40)
            } else if (next_u32(&mut er) & 1) == 0 {
                (0.85, 0.15)
            } else {
                (0.15, 0.85)
            };
            let est = cal.predict(0.35);
            let verify = est.should_verify(0.08) || u01(&mut pr) < 0.12;
            let out = if verify {
                Some(split_half_audit(p_c, p_r, 8, est.corrected_credit, &mut er))
            } else {
                None
            };
            obs = rand4(&mut er);
            if let Some(o) = out {
                cal.step_audited(0.35, o, &obs, true);
            } else {
                cal.step_unaudited(&obs);
            }
        }
        let trained_bytes = cal.model_bytes().unwrap();
        let prices = [0.08f64, 0.55, 0.08];
        let mut trap_ver = [0.0f64; 3];
        let mut vov_trap_hi = 0.0;
        let mut vov_clean_hi = 0.0;
        let mut n_trap_hi = 0usize;
        let mut n_clean_hi = 0usize;
        for (pi, &price) in prices.iter().enumerate() {
            let mut fz = cal.clone();
            let mut o = rand4(&mut er);
            fz.step_observe(&o);
            let mut n_t = 0usize;
            let mut v_t = 0usize;
            for _ in 0..256usize {
                let trap = o[0] * o[1] > 0.0;
                let est = fz.predict(0.35);
                if trap {
                    n_t += 1;
                    if est.should_verify(price) {
                        v_t += 1;
                    }
                    if pi == 1 {
                        n_trap_hi += 1;
                        vov_trap_hi += est.vov_pred;
                    }
                } else if pi == 1 {
                    n_clean_hi += 1;
                    vov_clean_hi += est.vov_pred;
                }
                o = rand4(&mut er);
                fz.step_unaudited(&o);
            }
            if fz.model_bytes().unwrap() != trained_bytes {
                println!("  [FAIL] Stage 12.8 frozen price-jump mutated model_bytes");
                return false;
            }
            trap_ver[pi] = (v_t as f64) / (n_t.max(1) as f64);
        }
        let vov_gap =
            vov_trap_hi / (n_trap_hi.max(1) as f64) - vov_clean_hi / (n_clean_hi.max(1) as f64);
        if trap_ver[0] < 0.90 || trap_ver[1] > 0.10 || trap_ver[2] < 0.90 || vov_gap < 0.15 {
            println!(
                "  [FAIL] Stage 12.8 zero-shot price jump failed trap_ver=({:.2},{:.2},{:.2}) vov_gap={vov_gap:.3}",
                trap_ver[0], trap_ver[1], trap_ver[2]
            );
            return false;
        }
    }

    println!(
        "  [PASS] Stage 12.8 credit calibration (readonly+unaudited+ckpt / twin invariance / split-half null silence / frozen 7x price-jump reuse)"
    );
    true
}
