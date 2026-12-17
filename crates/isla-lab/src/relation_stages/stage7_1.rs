//! Stage 7.1 confirmatory suite (`S71-E1`, `S71-E2`, `M4a`, `M4b`, `M4c` + `M4c-cold` diagnostic
//! on 24 strictly unseen seeds `27000..=27023`): scale invariance (`1e-3x`/`1e+3x`) & reference-drift
//! scalar-surprise decomposition, four-quadrant interventional equivalence (`Unknown`, bilateral/unilateral
//! missing, 25% noise real difference, fair-coin redundancy recovery), and unified continuous-to-action
//! closed-loop control (`1[x > 0]`, `1[x > c]`, and `1[x > c] ^ q`).

use isla_core::expr::next_u32;
use isla_core::{EquivState, RelationAgent, RelationConfig};

const S71_SEEDS: std::ops::RangeInclusive<u64> = 27000..=27023;
const N_SEEDS: usize = 24;

pub fn run_stage7_1() -> bool {
    println!(
        "\n=== ISLA v2 Stage 7.1 Confirmatory Suite (24 strictly unseen seeds 27000..=27023) ==="
    );
    let e1 = run_s71_e1_scale_and_scalar_decomp();
    let e2 = run_s71_e2_four_quadrant_equivalence();
    let m4a = run_m4a_continuous_action();
    let (m4b, m4c) = run_m4b_m4c_latch_geometry_and_mode_reuse();
    let all = e1 && e2 && m4a && m4b && m4c;
    println!(
        "\nSTAGE 7.1 SUMMARY: S71-E1={} S71-E2={} M4a={} M4b={} M4c={} (M4c-cold=DIAG) => {}",
        pf(e1),
        pf(e2),
        pf(m4a),
        pf(m4b),
        pf(m4c),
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

fn run_scaled_dynamics(
    seed: u64,
    scale: f64,
    zero_center: bool,
    dyn_scalar: bool,
    vx: f64,
    vy: f64,
    p_slot: usize,
    p_inv: u8,
    rng: &mut u64,
) -> (bool, usize, f64, f64, usize) {
    let mut ag = RelationAgent::new(RelationConfig {
        scalar_surprise_zero_center: zero_center,
        scalar_surprise_only: dyn_scalar,
        ..RelationConfig::continuous(2, 3, 2, 2, seed ^ 0x7110)
    });
    let (mut q, mut pa) = (0u8, None);
    for _ in 0..1200 {
        let p = (next_u32(rng) & 1) as u8;
        q ^= p;
        let mut d = [
            (next_u32(rng) & 1) as u8,
            (next_u32(rng) & 1) as u8,
            (next_u32(rng) & 1) as u8,
        ];
        d[p_slot] = p ^ p_inv;
        let a = (next_u32(rng) & 1) as u16;
        let s = (if q == 0 { 1.0 } else { -1.0 }) * (if a == 1 { 1.0 } else { -1.0 });
        let dx = [
            scale * (s * vx + 0.02 * gauss_f64(rng)),
            scale * (s * vy + 0.02 * gauss_f64(rng)),
        ];
        let _ = ag.observe(&[0.0, 0.0], &d, pa, Some(a), Some(&dx), true);
        pa = Some(a);
    }
    let snap = ag.model_bytes().unwrap();
    let (mut dir_ok, mut sq, mut out_len) = (0usize, 0.0f64, 0usize);
    for _ in 0..300 {
        let p = (next_u32(rng) & 1) as u8;
        q ^= p;
        let mut d = [
            (next_u32(rng) & 1) as u8,
            (next_u32(rng) & 1) as u8,
            (next_u32(rng) & 1) as u8,
        ];
        d[p_slot] = p ^ p_inv;
        let a = (next_u32(rng) & 1) as u16;
        let s = (if q == 0 { 1.0 } else { -1.0 }) * (if a == 1 { 1.0 } else { -1.0 });
        let dx = [scale * s * vx, scale * s * vy];
        let qp = ag.query(&[0.0, 0.0], &d, pa, Some(a));
        let fp = ag.step_frozen(&[0.0, 0.0], &d, pa, Some(a));
        assert_eq!(qp, fp, "S71-E1 query != step_frozen");
        pa = Some(a);
        out_len = fp.values.len();
        if out_len == 2 {
            dir_ok +=
                usize::from(fp.values[0] * dx[0] + fp.values[1] * dx[1] > 0.5 * scale * scale);
            sq += 0.5 * ((fp.values[0] - dx[0]).powi(2) + (fp.values[1] - dx[1]).powi(2));
        }
    }
    assert_eq!(
        snap,
        ag.model_bytes().unwrap(),
        "S71-E1 frozen mutated model"
    );
    let dir_acc = dir_ok as f64 / 300.0;
    let nrmse = (sq / 300.0).sqrt() / scale;
    let ok = ag.n_modes() == 2 && dir_acc >= 0.99 && nrmse < 0.10 && out_len == 2;
    (ok, ag.n_modes(), dir_acc, nrmse, out_len)
}

fn run_s71_e1_scale_and_scalar_decomp() -> bool {
    println!(
        "\n-- S71-E1: Scale Invariance (1e-3x / 1e+3x) & Scalar-Surprise Reference Decomposition --"
    );
    let (mut passed, mut zc_splits, mut dyn_splits, mut dyn_2d_ok) =
        (0usize, 0usize, 0usize, 0usize);
    let (mut s_lo, mut s_hi) = (0.0f64, 0.0f64);
    for seed in S71_SEEDS {
        let mut rng = seed ^ 0x7101_0001;
        let th = unif_f64(&mut rng, 0.0, std::f64::consts::TAU);
        let (vx, vy) = (th.cos(), th.sin());
        let p_slot = (next_u32(&mut rng) as usize) % 3;
        let p_inv = (next_u32(&mut rng) & 1) as u8;
        let (ok_lo, st_lo, d_lo, r_lo, _) =
            run_scaled_dynamics(seed, 1e-3, false, false, vx, vy, p_slot, p_inv, &mut rng);
        let (ok_hi, st_hi, d_hi, r_hi, _) =
            run_scaled_dynamics(seed, 1e3, false, false, vx, vy, p_slot, p_inv, &mut rng);
        let (_, zc_st, _, _, zc_len) =
            run_scaled_dynamics(seed, 1.0, true, false, vx, vy, p_slot, p_inv, &mut rng);
        let (_, dyn_st, _, _, dyn_len) =
            run_scaled_dynamics(seed, 1.0, false, true, vx, vy, p_slot, p_inv, &mut rng);
        s_lo += r_lo;
        s_hi += r_hi;
        zc_splits += usize::from(zc_st >= 2);
        dyn_splits += usize::from(dyn_st >= 2);
        dyn_2d_ok += usize::from(zc_len == 2 && dyn_len == 2);
        let ok = ok_lo && ok_hi && zc_len == 2 && dyn_len == 2;
        passed += usize::from(ok);
        if !ok {
            println!(
                "  MISS seed {seed}: lo=({st_lo},{d_lo:.3},{r_lo:.4}) hi=({st_hi},{d_hi:.3},{r_hi:.4}) lens=({zc_len},{dyn_len})"
            );
        }
    }
    let ok = passed >= 20 && zc_splits <= 1;
    println!(
        "S71-E1 RESULT: {passed}/{N_SEEDS} both 1e-3x & 1e+3x (need >=20, nrmse_lo={:.4}, nrmse_hi={:.4}) | zero_center={zc_splits}/{N_SEEDS} (need <=1) | dyn_mean_scalar={dyn_splits}/{N_SEEDS} (2D_out={dyn_2d_ok}/{N_SEEDS}) => {}",
        s_lo / N_SEEDS as f64,
        s_hi / N_SEEDS as f64,
        pf(ok)
    );
    ok
}

fn eval_e2a_bilateral(seed: u64, rng: &mut u64) -> bool {
    for visits in [0usize, 5usize] {
        let mut ag = RelationAgent::new(RelationConfig::binary(
            0,
            3,
            2,
            seed ^ 0x7120 ^ visits as u64,
        ));
        let (mut h, mut pa, mut rew) = (0u8, None, 0.0);
        for _ in 0..500 {
            let s = (next_u32(rng) & 1) as u8;
            h ^= s;
            let d = [s, (next_u32(rng) & 1) as u8, (next_u32(rng) & 1) as u8];
            let _ = ag.step_control(&[], &d, pa, rew, 0, true);
            pa = Some(0);
            rew = f64::from(u8::from(h == 0));
        }
        let (mut v0, mut v1) = (0usize, 0usize);
        for _ in 0..320 {
            let s = (next_u32(rng) & 1) as u8;
            h ^= s;
            let d = [s, (next_u32(rng) & 1) as u8, (next_u32(rng) & 1) as u8];
            let _ = ag.step_control(&[], &d, pa, rew, 0, true);
            let a = if h == 0 && v0 < visits {
                v0 += 1;
                1u16
            } else if h == 1 && v1 < visits {
                v1 += 1;
                1u16
            } else {
                0u16
            };
            pa = Some(a);
            rew = if a == 0 {
                1.0
            } else {
                f64::from(u8::from(h == 1))
            };
        }
        if ag.n_modes() != 2 {
            return false;
        }
    }
    true
}

fn eval_e2b_unilateral(seed: u64, rng: &mut u64) -> bool {
    let mut ag = RelationAgent::new(RelationConfig::binary(0, 3, 2, seed ^ 0x7121));
    let (mut h, mut pa, mut rew) = (0u8, None, 0.0);
    for _ in 0..600 {
        let s = (next_u32(rng) & 1) as u8;
        h ^= s;
        let d = [s, (next_u32(rng) & 1) as u8, (next_u32(rng) & 1) as u8];
        let _ = ag.step_control(&[], &d, pa, rew, 0, true);
        let a = if h == 0 {
            (next_u32(rng) & 1) as u16
        } else {
            0
        };
        pa = Some(a);
        rew = f64::from(u8::from(h == 0 && a == 0));
    }
    for _ in 0..320 {
        let s = (next_u32(rng) & 1) as u8;
        h ^= s;
        let d = [s, (next_u32(rng) & 1) as u8, (next_u32(rng) & 1) as u8];
        let _ = ag.step_control(&[], &d, pa, rew, 0, true);
        let a = if h == 0 {
            (next_u32(rng) & 1) as u16
        } else {
            0
        };
        pa = Some(a);
        rew = f64::from(u8::from(a == 0));
    }
    let unk = ag.n_modes() == 2
        && matches!(
            ag.classify_pair(0, 1),
            EquivState::Unknown {
                probe_action: 1,
                ..
            }
        )
        && ag.distinguishing_probe().is_some_and(|(_, a)| a == 1);
    let (mut ba, mut bb) = (ag.clone(), ag.clone());
    let (mut ha, mut paa, mut rwa, mut hb, mut pab, mut rwb) = (h, pa, rew, h, pa, rew);
    for _ in 0..160 {
        let s = (next_u32(rng) & 1) as u8;
        ha ^= s;
        hb ^= s;
        let d = [s, (next_u32(rng) & 1) as u8, (next_u32(rng) & 1) as u8];
        let _ = ba.step_control(&[], &d, paa, rwa, 0, true);
        let _ = bb.step_control(&[], &d, pab, rwb, 0, true);
        let a = if ha == 1 {
            1
        } else {
            (next_u32(rng) & 1) as u16
        };
        paa = Some(a);
        pab = Some(a);
        rwa = f64::from(u8::from(a == 0));
        rwb = f64::from(u8::from(a == 0 || hb == 1));
    }
    unk && ba.n_modes() == 1 && bb.n_modes() == 2
}

fn eval_e2cd_noisy_worlds(seed: u64, rng: &mut u64) -> (bool, f64, bool, bool) {
    let mut base = RelationAgent::new(RelationConfig::binary(0, 3, 2, seed ^ 0x7122));
    let mut wb_off = RelationAgent::new(RelationConfig {
        enable_bisim: false,
        ..RelationConfig::binary(0, 3, 2, seed ^ 0x7122)
    });
    let (mut h, mut pa, mut rw, mut pa_o, mut rw_o) = (0u8, None, 0.0, None, 0.0);
    for _ in 0..800 {
        let s = (next_u32(rng) & 1) as u8;
        h ^= s;
        let d = [s, (next_u32(rng) & 1) as u8, (next_u32(rng) & 1) as u8];
        let a = base.step_control(&[], &d, pa, rw, 100, true);
        let a_o = wb_off.step_control(&[], &d, pa_o, rw_o, 100, true);
        pa = Some(a);
        rw = f64::from(u8::from(a == u16::from(h)));
        pa_o = Some(a_o);
        rw_o = f64::from(u8::from(a_o == u16::from(h)));
    }
    // World A: 25% reward flip noise on hidden parity (real diff = 0.50).
    let mut wa = base.clone();
    let (mut ha, mut paa, mut rwa) = (h, pa, rw);
    let pre_ma = wa.stats().bisim_merged;
    for _ in 0..1200 {
        let s = (next_u32(rng) & 1) as u8;
        ha ^= s;
        let d = [s, (next_u32(rng) & 1) as u8, (next_u32(rng) & 1) as u8];
        let a = wa.step_control(&[], &d, paa, rwa, 100, true);
        let flip = (next_u32(rng) % 4) == 0;
        paa = Some(a);
        rwa = f64::from(u8::from((a == u16::from(ha)) ^ flip));
    }
    let snap_a = wa.model_bytes().unwrap();
    let mut wa_ok = 0usize;
    for _ in 0..200 {
        let s = (next_u32(rng) & 1) as u8;
        ha ^= s;
        let d = [s, (next_u32(rng) & 1) as u8, (next_u32(rng) & 1) as u8];
        let a = wa.select_action_frozen(&[], &d, paa);
        paa = Some(a.unwrap_or(0));
        wa_ok += usize::from(a == Some(u16::from(ha)));
    }
    assert_eq!(snap_a, wa.model_bytes().unwrap());
    let wa_acc = wa_ok as f64 / 200.0;
    let ok_c = wa.n_modes() == 2 && wa.stats().bisim_merged == pre_ma && wa_acc >= 0.98;

    // World B: fair 50/50 coin under random actions (true redundancy recovery).
    let mut wb = base;
    let (mut pab, mut rwb) = (pa, rw);
    let pre_b = wb.stats();
    for _ in 0..2000 {
        let s = (next_u32(rng) & 1) as u8;
        let d = [s, (next_u32(rng) & 1) as u8, (next_u32(rng) & 1) as u8];
        let a = wb.step_control(&[], &d, pab, rwb, 100, true);
        let a_o = wb_off.step_control(&[], &d, pa_o, rw_o, 100, true);
        let coin = f64::from((next_u32(rng) & 1) as u8);
        pab = Some(a);
        rwb = coin;
        pa_o = Some(a_o);
        rw_o = coin;
    }
    let ok_d = wb.n_modes() == 1
        && wb.stats().bisim_merged > pre_b.bisim_merged
        && wb.stats().pruned_unreachable == pre_b.pruned_unreachable;
    let off_col = wb_off.n_modes() < 2;
    (ok_c, wa_acc, ok_d, off_col)
}

fn run_s71_e2_four_quadrant_equivalence() -> bool {
    println!(
        "\n-- S71-E2: Four-Quadrant Equivalence (Bilateral, Unilateral, 25% Noise, Fair Coin) --"
    );
    let (mut a_ok, mut b_ok, mut c_ok, mut d_ok, mut off_c) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut s_wa = 0.0f64;
    for seed in S71_SEEDS {
        let mut rng = seed ^ 0x7102_0001;
        let pa = eval_e2a_bilateral(seed, &mut rng);
        let pb = eval_e2b_unilateral(seed, &mut rng);
        let (pc, wa_acc, pd, off) = eval_e2cd_noisy_worlds(seed, &mut rng);
        a_ok += usize::from(pa);
        b_ok += usize::from(pb);
        c_ok += usize::from(pc);
        d_ok += usize::from(pd);
        off_c += usize::from(off);
        s_wa += wa_acc;
        if !pa || !pb || !pc || !pd {
            println!("  MISS seed {seed}: a={pa} b={pb} c={pc}(acc={wa_acc:.3}) d={pd} off={off}");
        }
    }
    let ok = a_ok == N_SEEDS && b_ok == N_SEEDS && c_ok >= 21 && d_ok >= 20 && off_c <= 2;
    println!(
        "S71-E2 RESULT: bilateral={a_ok}/{N_SEEDS} (24/24) | unilateral={b_ok}/{N_SEEDS} (24/24) | worldA_25pct={c_ok}/{N_SEEDS} (need >=21, acc={:.3}) | worldB_coin={d_ok}/{N_SEEDS} (need >=20, bisim_off={off_c}/{N_SEEDS} <=2) => {}",
        s_wa / N_SEEDS as f64,
        pf(ok)
    );
    ok
}

fn run_m4a_continuous_action() -> bool {
    println!("\n-- M4a: Continuous Relation Directly Drives Action Selection (a* = 1[x > 0]) --");
    let (mut passed, mut s_acc, mut s_cov, mut s_flp) = (0usize, 0.0f64, 0.0f64, 0.0f64);
    for seed in S71_SEEDS {
        let mut rng = seed ^ 0x7141_0001;
        let x_slot = (next_u32(&mut rng) as usize) % 3;
        let pos_a = (next_u32(&mut rng) & 1) as u16;
        let neg_a = 1 - pos_a;
        let mut ag = RelationAgent::new(RelationConfig::binary(3, 0, 2, seed ^ 0x7141));
        let (mut pa, mut rw) = (None, 0.0);
        for _ in 0..1200 {
            let x = [
                gauss_f64(&mut rng),
                gauss_f64(&mut rng),
                gauss_f64(&mut rng),
            ];
            let xv = x[x_slot];
            let a = ag.step_control(&x, &[], pa, rw, 100, true);
            pa = Some(a);
            rw = f64::from(u8::from(a == if xv > 0.0 { pos_a } else { neg_a }));
        }
        let snap = ag.model_bytes().unwrap();
        let (mut ok_n, mut cov_n, mut flp_n) = (0usize, 0usize, 0usize);
        for _ in 0..200 {
            let xv = unif_f64(&mut rng, 0.05, 3.0);
            let mut xp = [
                gauss_f64(&mut rng),
                gauss_f64(&mut rng),
                gauss_f64(&mut rng),
            ];
            let mut xn = xp;
            xp[x_slot] = xv;
            xn[x_slot] = -xv;
            let qp = ag.query_action(&xp, &[], pa);
            let fp = ag.clone().select_action_frozen(&xp, &[], pa);
            assert_eq!(qp, fp, "M4a query_action != select_action_frozen");
            let qn = ag.query_action(&xn, &[], pa);
            cov_n += usize::from(qp.is_some()) + usize::from(qn.is_some());
            ok_n += usize::from(qp == Some(pos_a)) + usize::from(qn == Some(neg_a));
            flp_n += usize::from(qp.is_some() && qn.is_some() && qp != qn);
        }
        assert_eq!(snap, ag.model_bytes().unwrap(), "M4a frozen mutated model");
        let (acc, cov, flp) = (
            ok_n as f64 / 400.0,
            cov_n as f64 / 400.0,
            flp_n as f64 / 200.0,
        );
        s_acc += acc;
        s_cov += cov;
        s_flp += flp;
        let ok = acc >= 0.95 && cov >= 0.95 && flp >= 0.92;
        passed += usize::from(ok);
        if !ok {
            println!("  MISS seed {seed}: acc={acc:.3} cov={cov:.3} flip={flp:.3}");
        }
    }
    let ok = passed >= 22;
    println!(
        "M4a RESULT: {passed}/{N_SEEDS} (need >=22), means=(acc={:.3}, cov={:.3}, cf_flip={:.3}) => {}",
        s_acc / N_SEEDS as f64,
        s_cov / N_SEEDS as f64,
        s_flp / N_SEEDS as f64,
        pf(ok)
    );
    ok
}

struct M4Env {
    c_slot: usize,
    cue_bit: usize,
    cue_pol: u8,
    mode_bit: usize,
    mode_pol: u8,
    gt_a: u16,
    le_a: u16,
}

impl M4Env {
    fn from_rng(rng: &mut u64) -> Self {
        let cue_bit = (next_u32(rng) as usize) % 3;
        let mode_bit = (cue_bit + 1 + (next_u32(rng) as usize % 2)) % 3;
        let gt_a = (next_u32(rng) & 1) as u16;
        Self {
            c_slot: (next_u32(rng) as usize) % 3,
            cue_bit,
            cue_pol: (next_u32(rng) & 1) as u8,
            mode_bit,
            mode_pol: (next_u32(rng) & 1) as u8,
            gt_a,
            le_a: 1 - gt_a,
        }
    }

    fn cont(&self, val: f64, rng: &mut u64) -> [f64; 3] {
        let mut a = [gauss_f64(rng), gauss_f64(rng), gauss_f64(rng)];
        a[self.c_slot] = val;
        a
    }

    fn disc(&self, cue_on: bool, pulse: Option<u8>, rng: &mut u64) -> [u8; 3] {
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
        if let Some(p) = pulse {
            d[self.mode_bit] = if p == 1 {
                self.mode_pol
            } else {
                1 - self.mode_pol
            };
        }
        d
    }
}

fn eval_m4b_split(
    ag: &mut RelationAgent,
    env: &M4Env,
    lo: f64,
    hi: f64,
    rng: &mut u64,
) -> (f64, f64) {
    let snap = ag.model_bytes().unwrap();
    let (mut ok, mut sw) = (0usize, 0usize);
    for _ in 0..100 {
        let c = unif_f64(rng, lo, hi);
        let x = unif_f64(rng, lo, hi);
        let delay = 10 + (next_u32(rng) as usize % 11);
        ag.reset_runtime();
        let _ = ag.step_frozen(&env.cont(c, rng), &env.disc(true, None, rng), None, None);
        for _ in 0..delay {
            let _ = ag.step_frozen(
                &env.cont(gauss_f64(rng), rng),
                &env.disc(false, None, rng),
                None,
                None,
            );
        }
        let (cx, dx) = (env.cont(x, rng), env.disc(false, None, rng));
        let qa = ag.query_action(&cx, &dx, None);
        let a1 = ag.select_action_frozen(&cx, &dx, None);
        assert_eq!(qa, a1, "M4b query_action != select_action_frozen");
        ok += usize::from(a1 == Some(if x > c { env.gt_a } else { env.le_a }));

        ag.reset_runtime();
        let _ = ag.step_frozen(&env.cont(x, rng), &env.disc(true, None, rng), None, None);
        for _ in 0..delay {
            let _ = ag.step_frozen(
                &env.cont(gauss_f64(rng), rng),
                &env.disc(false, None, rng),
                None,
                None,
            );
        }
        let a2 = ag.select_action_frozen(&env.cont(c, rng), &env.disc(false, None, rng), None);
        sw += usize::from(a1.is_some() && a2.is_some() && a1 != a2);
    }
    assert_eq!(snap, ag.model_bytes().unwrap(), "M4b frozen mutated model");
    (ok as f64 / 100.0, sw as f64 / 100.0)
}

fn eval_m4c_frozen(ag: &mut RelationAgent, env: &M4Env, rng: &mut u64) -> (f64, f64, f64, f64) {
    let snap = ag.model_bytes().unwrap();
    let (mut q0_ok, mut q1_ok, mut sw_ok, mut mf_ok) = (0usize, 0usize, 0usize, 0usize);
    for ep in 0..60usize {
        let (c, x) = (unif_f64(rng, -25.0, 25.0), unif_f64(rng, -25.0, 25.0));
        let delay = 10 + (next_u32(rng) as usize % 11);
        let pulses: Vec<u8> = (0..delay).map(|_| (next_u32(rng) & 1) as u8).collect();
        let run_one =
            |a: &mut RelationAgent, cv: f64, xv: f64, end_q: u8, r: &mut u64| -> Option<u16> {
                a.reset_runtime();
                let mut q = 0u8;
                let _ = a.step_frozen(&env.cont(cv, r), &env.disc(true, Some(0), r), None, None);
                for &p in &pulses {
                    q ^= p;
                    let _ = a.step_frozen(
                        &env.cont(gauss_f64(r), r),
                        &env.disc(false, Some(p), r),
                        None,
                        None,
                    );
                }
                let last_p = q ^ end_q;
                a.select_action_frozen(&env.cont(xv, r), &env.disc(false, Some(last_p), r), None)
            };
        let a0 = run_one(ag, c, x, 0, rng);
        let a1 = run_one(ag, c, x, 1, rng);
        let a_sw = run_one(ag, x, c, (ep & 1) as u8, rng);
        let a_ref = if (ep & 1) == 0 { a0 } else { a1 };
        q0_ok += usize::from(a0 == Some(if x > c { env.gt_a } else { env.le_a }));
        q1_ok += usize::from(a1 == Some(if x <= c { env.gt_a } else { env.le_a }));
        mf_ok += usize::from(a0.is_some() && a1.is_some() && a0 != a1);
        sw_ok += usize::from(a_ref.is_some() && a_sw.is_some() && a_ref != a_sw);
    }
    assert_eq!(snap, ag.model_bytes().unwrap(), "M4c frozen mutated model");
    (
        q0_ok as f64 / 60.0,
        q1_ok as f64 / 60.0,
        sw_ok as f64 / 60.0,
        mf_ok as f64 / 60.0,
    )
}

fn train_m4c_episodes(ag: &mut RelationAgent, env: &M4Env, eps: usize, rng: &mut u64) {
    for _ in 0..eps {
        ag.reset_episode();
        let (c, x) = (unif_f64(rng, -5.0, 5.0), unif_f64(rng, -5.0, 5.0));
        let delay = 1 + (next_u32(rng) as usize % 5);
        let mut q = 0u8;
        let _ = ag.observe(
            &env.cont(c, rng),
            &env.disc(true, Some(0), rng),
            None,
            None,
            None,
            true,
        );
        for _ in 0..delay {
            let p = (next_u32(rng) & 1) as u8;
            q ^= p;
            let _ = ag.observe(
                &env.cont(gauss_f64(rng), rng),
                &env.disc(false, Some(p), rng),
                None,
                None,
                None,
                true,
            );
        }
        let pq = (next_u32(rng) & 1) as u8;
        q ^= pq;
        let (cx, dx) = (env.cont(x, rng), env.disc(false, Some(pq), rng));
        let want = if (x > c) ^ (q == 1) {
            env.gt_a
        } else {
            env.le_a
        };
        let a = ag.step_control(&cx, &dx, None, 0.0, 100, true);
        let _ = ag.step_control(
            &cx,
            &env.disc(false, Some(0), rng),
            Some(a),
            f64::from(u8::from(a == want)),
            0,
            true,
        );
    }
}

fn run_m4b_m4c_latch_geometry_and_mode_reuse() -> (bool, bool) {
    println!(
        "\n-- M4b & M4c: Latched Variable x Geometry (1[x > c]) -> Reuse Inside Hidden Mode (1[x > c] ^ q) --"
    );
    let (mut b_ok, mut b_nl, mut c_ok, mut cold_ok) = (0usize, 0usize, 0usize, 0usize);
    let (mut s_in, mut s_oo, mut s_swb) = (0.0f64, 0.0f64, 0.0f64);
    let (mut s_q0, mut s_q1, mut s_swc, mut s_mfc) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for seed in S71_SEEDS {
        let mut rng = seed ^ 0x7142_0001;
        let env = M4Env::from_rng(&mut rng);
        let mut ag = RelationAgent::new(RelationConfig::binary(3, 3, 2, seed ^ 0x7142));
        let mut ag_nl = RelationAgent::new(RelationConfig {
            enable_latch: false,
            ..RelationConfig::binary(3, 3, 2, seed ^ 0x7142)
        });
        for _ in 0..1000 {
            ag.reset_episode();
            ag_nl.reset_episode();
            let (c, x) = (unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0));
            let delay = 1 + (next_u32(&mut rng) as usize % 5);
            let (c0, d0) = (env.cont(c, &mut rng), env.disc(true, None, &mut rng));
            let _ = ag.observe(&c0, &d0, None, None, None, true);
            let _ = ag_nl.observe(&c0, &d0, None, None, None, true);
            for _ in 0..delay {
                let (cd, dd) = (
                    env.cont(gauss_f64(&mut rng), &mut rng),
                    env.disc(false, None, &mut rng),
                );
                let _ = ag.observe(&cd, &dd, None, None, None, true);
                let _ = ag_nl.observe(&cd, &dd, None, None, None, true);
            }
            let (cx, dx) = (env.cont(x, &mut rng), env.disc(false, None, &mut rng));
            let want = if x > c { env.gt_a } else { env.le_a };
            let a = ag.step_control(&cx, &dx, None, 0.0, 100, true);
            let _ = ag.step_control(&cx, &dx, Some(a), f64::from(u8::from(a == want)), 0, true);
            let a_nl = ag_nl.step_control(&cx, &dx, None, 0.0, 100, true);
            let _ = ag_nl.step_control(
                &cx,
                &dx,
                Some(a_nl),
                f64::from(u8::from(a_nl == want)),
                0,
                true,
            );
        }
        let (in_acc, _) = eval_m4b_split(&mut ag, &env, -5.0, 5.0, &mut rng);
        let (oo_acc, sw_b) = eval_m4b_split(&mut ag, &env, -25.0, 25.0, &mut rng);
        let (nl_in, _) = eval_m4b_split(&mut ag_nl, &env, -5.0, 5.0, &mut rng);
        s_in += in_acc;
        s_oo += oo_acc;
        s_swb += sw_b;
        let ok_b = ag.latched_slots() >= 1 && in_acc >= 0.92 && oo_acc >= 0.92 && sw_b >= 0.88;
        b_ok += usize::from(ok_b);
        b_nl += usize::from(nl_in >= 0.92);
        if !ok_b {
            println!(
                "  MISS(M4b) seed {seed}: lat={} in={in_acc:.3} oo={oo_acc:.3} sw={sw_b:.3}",
                ag.latched_slots()
            );
        }

        // Seamless M4c continuation!
        train_m4c_episodes(&mut ag, &env, 1000, &mut rng);
        let (q0, q1, swc, mfc) = eval_m4c_frozen(&mut ag, &env, &mut rng);
        s_q0 += q0;
        s_q1 += q1;
        s_swc += swc;
        s_mfc += mfc;
        let ok_c = ag.n_modes() == 2 && q0 >= 0.90 && q1 >= 0.90 && swc >= 0.85 && mfc >= 0.90;
        c_ok += usize::from(ok_c);
        if !ok_c {
            println!(
                "  MISS(M4c) seed {seed}: st={} q0={q0:.3} q1={q1:.3} sw={swc:.3} mf={mfc:.3}",
                ag.n_modes()
            );
        }

        // Honest non-gating M4c-cold diagnostic (zero-curriculum single-stage triple-XOR cold start).
        let mut ag_cold = RelationAgent::new(RelationConfig::binary(3, 3, 2, seed ^ 0x7143));
        train_m4c_episodes(&mut ag_cold, &env, 2000, &mut rng);
        let (cq0, cq1, csw, cmf) = eval_m4c_frozen(&mut ag_cold, &env, &mut rng);
        if ag_cold.n_modes() == 2 && cq0 >= 0.90 && cq1 >= 0.90 && csw >= 0.85 && cmf >= 0.90 {
            cold_ok += 1;
        }
    }
    let pass_b = b_ok >= 20 && b_nl <= 1;
    let pass_c = c_ok >= 20;
    println!(
        "M4b RESULT: {b_ok}/{N_SEEDS} (need >=20, in={:.3}, oo={:.3}, swap_flip={:.3}) | no_latch={b_nl}/{N_SEEDS} (need <=1) => {}",
        s_in / N_SEEDS as f64,
        s_oo / N_SEEDS as f64,
        s_swb / N_SEEDS as f64,
        pf(pass_b)
    );
    println!(
        "M4c RESULT: {c_ok}/{N_SEEDS} (need >=20, q0={:.3}, q1={:.3}, swap_flip={:.3}, mode_flip={:.3}) | M4c-cold DIAG={cold_ok}/{N_SEEDS} => {}",
        s_q0 / N_SEEDS as f64,
        s_q1 / N_SEEDS as f64,
        s_swc / N_SEEDS as f64,
        s_mfc / N_SEEDS as f64,
        pf(pass_c)
    );
    (pass_b, pass_c)
}
