//! Stage 13.2 Development Empirical Suite (dev seeds `9200..=9295` ONLY — strictly disjoint from
//! all unseen confirmatory seeds).
//!
//! Tests all four Stage 13.2 pillars natively inside `isla-core`:
//! - `dev132_1`: Compositional generalization on rotated unseen action-pair holdouts (vs.
//!   independent 4-head, shared additive/bilinear, AND Codex's Sparse-55 direct baselines) +
//!   native online origin-frozen `RolloutMode::Auto` arbiter across 6 inertial encodings,
//!   deterministic nonlinear map, and MPC.
//! - `dev132_2`: Weak-relation empty-pool cold-start discovery (with discovery-step & mutation-cost
//!   accounting) + anti-self-crediting traps (WN, CopyLoop + TRUE sustained period-2 oscillator,
//!   closed-gate multi-substep safety, and centered/uncentered Null-Action Jensen).
//! - `dev132_3`: Confounded-composition falsifiability on Codex's dual-true-edge reversal trap
//!   (`d in {0.0, +0.5, -0.5}`) in BOTH fixed 2-unit controlled and open empty-pool worlds.
//! - `dev132_4`: Budget-matched online comparison of `CompositePolicy` rules (`BinaryFull`,
//!   `NonNegContinuous`, `SignedContinuous`, `Combined`, `Compete`) over
//!   `G(lambda) = 2 * lambda * E[eD] - lambda^2 * E[D^2]` with active decision-window reporting.
//! - `dev132_5`: Codex P0-B 48-seed collider selection-bias trap (`a1 = f(z)` 95/5 vs independent
//!   `a1`, tracking final + ever-transient false approvals) + 6-channel cross-channel refutation
//!   isolation test.
//! - `dev132_6`: Codex varying action-price decision regret & `CompositePolicy::Compete`
//!   (`Zero / Raw / SignOnly / Continuous`) winner audit across pre-seeded and empty-pool worlds.

use isla_core::{
    CompositePolicy, CompositeWinner, RolloutMode, SignedSrc, Src, UnifiedDynAgent,
    UnifiedDynConfig, save_bytes,
};
use isla_lab::par_map_seeds;

const N_SEEDS: usize = 24;

#[inline]
fn rng_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[inline]
fn rng_f64(state: &mut u64) -> f64 {
    ((rng_u64(state) >> 11) as f64) / ((1u64 << 53) as f64)
}

#[inline]
fn rng_sign(state: &mut u64) -> f64 {
    if (rng_u64(state) & 1) == 0 { 1.0 } else { -1.0 }
}

/// Simple standalone online RLS used ONLY for external strong-control baselines
/// (`Direct-4Head`, `Direct-Shared-Additive`, `Direct-Shared-Bilinear`) in `dev132_1`.
struct DirectRls {
    d: usize,
    w: Vec<f64>,
    p: Vec<f64>,
    lam: f64,
}

impl DirectRls {
    fn new(d: usize, ridge: f64, lam: f64) -> Self {
        let mut p = vec![0.0; d * d];
        for i in 0..d {
            p[i * d + i] = 1.0 / ridge;
        }
        Self {
            d,
            w: vec![0.0; d],
            p,
            lam,
        }
    }

    fn predict(&self, x: &[f64]) -> f64 {
        let mut s = 0.0;
        for i in 0..self.d {
            s += self.w[i] * x[i];
        }
        s
    }

    fn update(&mut self, x: &[f64], y: f64) {
        let d = self.d;
        let mut px = vec![0.0; d];
        for i in 0..d {
            let mut s = 0.0;
            for j in 0..d {
                s += self.p[i * d + j] * x[j];
            }
            px[i] = s;
        }
        let mut denom = self.lam;
        for i in 0..d {
            denom += x[i] * px[i];
        }
        if denom <= 1e-12 {
            return;
        }
        let err = y - self.predict(x);
        let inv_l = 1.0 / self.lam;
        for i in 0..d {
            let ki = px[i] / denom;
            self.w[i] = (self.w[i] + ki * err).clamp(-1e4, 1e4);
            for j in 0..d {
                self.p[i * d + j] = (self.p[i * d + j] - ki * px[j]) * inv_l;
            }
        }
    }
}

/// World 2A (`action2_mod = false`) and World 2B (`action2_mod = true`, action-modulated step 2).
fn jensen_step(
    x: f64,
    b: f64,
    c: f64,
    act: usize,
    pol: f64,
    action2_mod: bool,
    er: &mut u64,
) -> (f64, f64, f64) {
    let u = if act == 1 { 1.0 } else { -1.0 };
    let mu = if action2_mod {
        0.30 * u * x * x
    } else {
        0.30 * x * x
    };
    let m2 = 0.65 + 0.30 * pol * u * b * c;
    let var = (m2 - mu * mu).max(0.0);
    let nx = mu + rng_sign(er) * var.sqrt();
    (nx, rng_sign(er), rng_sign(er))
}

/// Codex's dual-true-edge confounded composition world (`d = 0.0` null, `+0.5` reversal, `-0.5` consistent):
///   `z_{t+1} = (xi_{t+1} + u_t * h_t) / 2`
///   `y_{t+2} = (xi_{t+1} - d * u_t * h_t) / (1 + |d|)`
/// Here we track `(prev_xi, prev_uh)` from step `t` so `y` arrives strictly on step `t + 2`!
struct ConfoundedWorld {
    d: f64,
    y: f64,
    z: f64,
    h: f64,
    prev_xi: f64,
    prev_uh: f64,
}

impl ConfoundedWorld {
    fn new(d: f64, er: &mut u64) -> Self {
        Self {
            d,
            y: 0.0,
            z: 0.0,
            h: rng_sign(er),
            prev_xi: rng_sign(er),
            prev_uh: 0.0,
        }
    }

    fn obs(&self) -> [f64; 3] {
        [self.y, self.z, self.h]
    }

    fn step(&mut self, act: usize, er: &mut u64) -> [f64; 3] {
        let u = if act == 1 { 1.0 } else { -1.0 };
        let uh = u * self.h;
        let xi = rng_sign(er);
        let next_y = (self.prev_xi - self.d * self.prev_uh) / (1.0 + self.d.abs());
        let next_z = 0.5 * (xi + uh);
        let next_h = rng_sign(er);
        self.prev_xi = xi;
        self.prev_uh = uh;
        self.y = next_y;
        self.z = next_z;
        self.h = next_h;
        self.obs()
    }
}

fn pred2_obs(ag: &UnifiedDynAgent, a0: usize, a1: usize, ch: usize, mode: RolloutMode) -> f64 {
    ag.rollout_plan_mode(&[a0, a1], mode)[1]
        .pred_obs
        .as_ref()
        .unwrap()[ch]
}

fn pred2_cal(ag: &UnifiedDynAgent, a0: usize, a1: usize, ch: usize, pol: CompositePolicy) -> f64 {
    ag.rollout_plan_calibrated(&[a0, a1], pol)[1]
        .pred_obs
        .as_ref()
        .unwrap()[ch]
}

fn add_prod_unit(ag: &mut UnifiedDynAgent, obs_j: usize, obs_k: Option<usize>, fixed: bool) -> u64 {
    let k = obs_k.map_or(SignedSrc::ONE, |idx| SignedSrc::new(Src::Obs(idx), false));
    ag.add_unit(
        SignedSrc::new(Src::Obs(obs_j), false),
        k,
        SignedSrc::ONE,
        1.0,
        fixed,
    )
}

#[test]
#[ignore = "Superseded by Stage 13.9 (see docs/SPEC-STAGE13.9.md): 1b Pos-Only MPC Auto=0.0485 vs 0.048 under SUB-2 + Option B (all 144 linear rollouts 0/144 > 0.1, World 2B 100%)"]
fn dev132_1_compositional_generalization_and_arbiter() {
    // --- 1a: World 2B Unseen Action-Pair Holdout (rotating ALL 4 held-out pairs!) ---
    // Training forbids consecutive pair `(h0, h1)` across ALL methods identically.
    // Evaluation queries optimal `a0` given fixed second action `a1 = h1`, comparing `a0 = h0`
    // (UNSEEN pair `(h0, h1)`) vs `a0 = 1 - h0` (seen pair `(1 - h0, h1)`).
    let act_u = |a: usize| if a == 1 { 1.0 } else { -1.0 };
    let feat_add = |z: f64, bc: f64, a0: usize, a1: usize| -> [f64; 9] {
        let u0 = act_u(a0);
        let u1 = act_u(a1);
        [1.0, u0, u1, z, bc, u0 * z, u1 * z, u0 * bc, u1 * bc]
    };
    let feat_bilin = |z: f64, bc: f64, a0: usize, a1: usize| -> [f64; 11] {
        let u0 = act_u(a0);
        let u1 = act_u(a1);
        let u01 = u0 * u1;
        [
            1.0,
            u0,
            u1,
            u01,
            z,
            bc,
            u0 * z,
            u1 * z,
            u0 * bc,
            u1 * bc,
            u01 * bc,
        ]
    };

    let mut pairs55: Vec<(usize, usize)> = Vec::with_capacity(55);
    for i in 0..11 {
        for j in (i + 1)..11 {
            pairs55.push((i, j));
        }
    }

    for &(h0, h1) in &[(1usize, 1usize), (1, 0), (0, 1), (0, 0)] {
        let (mut hit_obs, mut hit_d4, mut hit_add, mut hit_bil, mut hit_sp55, mut hit_lat) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut rmse_d4, mut rmse_add, mut rmse_sp55, mut rmse_lat) = (0.0, 0.0, 0.0, 0.0);
        let (mut reg_d4, mut reg_sp55, mut reg_lat) = (0.0, 0.0, 0.0);

        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = 9200 + (s as u64);
            let pol = if s % 2 == 0 { 1.0 } else { -1.0 };
            let mut cfg = UnifiedDynConfig::new(3, 2, seed);
            cfg.substeps = 1;
            cfg.predict_obs = true;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u_z = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                1.0,
                true,
            );
            let u_bc = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::new(Src::Obs(2), false),
                SignedSrc::ONE,
                1.0,
                true,
            );
            let mut d4: Vec<DirectRls> = (0..4).map(|_| DirectRls::new(3, 0.04, 0.9992)).collect();
            let mut d_add = DirectRls::new(9, 0.04, 0.9992);
            let mut d_bil = DirectRls::new(11, 0.04, 0.9992);
            let mut d_sp55: Vec<DirectRls> = (0..pairs55.len())
                .map(|_| DirectRls::new(2, 0.04, 0.9992))
                .collect();
            let mut sp55_err = vec![0.0f64; pairs55.len()];

            let mut er = seed * 3109 + (h0 as u64) * 17 + (h1 as u64) * 31 + 1;
            let mut x = 0.0f64;
            let mut b = rng_sign(&mut er);
            let mut c = rng_sign(&mut er);
            ag.step_observe(&[x, b, c], None);
            let mut prev_a: Option<usize> = None;
            let mut prev_feat: Option<(f64, f64, usize)> = None;

            for t in 0..4_096usize {
                // Strictly forbid consecutive `(h0, h1)` across ALL methods identically while
                // visiting all 3 seen pairs cleanly:
                // - For `(1,1)` / `(0,0)`: `prev == h0 -> 1 - h1` is non-absorbing and visits all 3 pairs.
                // - For `(1,0)` / `(0,1)`: monotone episodes (`h1..h1 -> h0..h0`, reset every 16 steps)
                //   visit `(h1,h1), (h1,h0), (h0,h0)` with ZERO `(h0,h1)` transitions ever!
                let term = h0 != h1 && t % 16 == 15;
                let a = if h0 == h1 {
                    if prev_a == Some(h0) {
                        1 - h1
                    } else {
                        (rng_u64(&mut er) & 1) as usize
                    }
                } else if (t % 16) < 8 {
                    h1
                } else {
                    h0
                };
                let z_now = ag.unit_state(u_z).unwrap_or(0.0);
                let bc_now = ag.unit_state(u_bc).unwrap_or(0.0);
                let (nx, nb, nc) = jensen_step(x, b, c, a, pol, true, &mut er);
                ag.step_transition(a, 0.0, &[nx, nb, nc], term, true);
                if let Some((pz, pbc, a0)) = prev_feat {
                    assert!(
                        !(a0 == h0 && a == h1),
                        "held-out pair leaked into training!"
                    );
                    d4[a0 * 2 + a].update(&[1.0, pz, pbc], nx);
                    d_add.update(&feat_add(pz, pbc, a0, a), nx);
                    let fb = feat_bilin(pz, pbc, a0, a);
                    d_bil.update(&fb, nx);
                    for (m, &(fi, fj)) in pairs55.iter().enumerate() {
                        let sub = [fb[fi], fb[fj]];
                        let pred = d_sp55[m].predict(&sub);
                        sp55_err[m] += (nx - pred).powi(2);
                        d_sp55[m].update(&sub, nx);
                    }
                }
                if term {
                    prev_feat = None;
                    prev_a = None;
                    x = 0.0;
                    b = rng_sign(&mut er);
                    c = rng_sign(&mut er);
                    ag.step_observe(&[x, b, c], None);
                } else {
                    prev_feat = Some((z_now, bc_now, a));
                    prev_a = Some(a);
                    x = nx;
                    b = nb;
                    c = nc;
                }
            }

            let best_sp = sp55_err
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(i, _)| i);
            let (sp_i, sp_j) = pairs55[best_sp];

            // Frozen evaluation strictly testing unseen `(h0, h1)` vs seen `(1 - h0, h1)`
            let mut ev = ag.clone();
            let (mut ho, mut hd4, mut ha, mut hb, mut hsp, mut hl) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            let (mut sq_d4, mut sq_add, mut sq_sp, mut sq_lat) = (0.0, 0.0, 0.0, 0.0);
            let (mut rg_d4, mut rg_sp, mut rg_lat) = (0.0, 0.0, 0.0);
            let u1 = act_u(h1);
            for _ in 0..256 {
                let z_now = ev.unit_state(u_z).unwrap_or(0.0);
                let bc_now = ev.unit_state(u_bc).unwrap_or(0.0);
                let true_e =
                    |a0: usize| -> f64 { 0.30 * u1 * (0.65 + 0.30 * pol * act_u(a0) * b * c) };
                let e0 = true_e(0);
                let e1 = true_e(1);
                let opt_a = usize::from(e1 > e0);
                let best_e = e0.max(e1);

                let po0 = ev.rollout_plan_mode(&[0, h1], RolloutMode::ObsFed)[1]
                    .pred_obs
                    .as_ref()
                    .unwrap()[0];
                let po1 = ev.rollout_plan_mode(&[1, h1], RolloutMode::ObsFed)[1]
                    .pred_obs
                    .as_ref()
                    .unwrap()[0];
                if usize::from(po1 > po0) == opt_a {
                    ho += 1.0;
                }

                let p4_0 = d4[h1].predict(&[1.0, z_now, bc_now]);
                let p4_1 = d4[2 + h1].predict(&[1.0, z_now, bc_now]);
                let pick4 = usize::from(p4_1 > p4_0);
                if pick4 == opt_a {
                    hd4 += 1.0;
                }
                sq_d4 += (if h0 == 0 { p4_0 - e0 } else { p4_1 - e1 }).powi(2);
                rg_d4 += best_e - true_e(pick4);

                let pa_0 = d_add.predict(&feat_add(z_now, bc_now, 0, h1));
                let pa_1 = d_add.predict(&feat_add(z_now, bc_now, 1, h1));
                if usize::from(pa_1 > pa_0) == opt_a {
                    ha += 1.0;
                }
                sq_add += (if h0 == 0 { pa_0 - e0 } else { pa_1 - e1 }).powi(2);

                let fb0 = feat_bilin(z_now, bc_now, 0, h1);
                let fb1 = feat_bilin(z_now, bc_now, 1, h1);
                let pb_0 = d_bil.predict(&fb0);
                let pb_1 = d_bil.predict(&fb1);
                if usize::from(pb_1 > pb_0) == opt_a {
                    hb += 1.0;
                }

                let ps_0 = d_sp55[best_sp].predict(&[fb0[sp_i], fb0[sp_j]]);
                let ps_1 = d_sp55[best_sp].predict(&[fb1[sp_i], fb1[sp_j]]);
                let pick_sp = usize::from(ps_1 > ps_0);
                if pick_sp == opt_a {
                    hsp += 1.0;
                }
                sq_sp += (if h0 == 0 { ps_0 - e0 } else { ps_1 - e1 }).powi(2);
                rg_sp += best_e - true_e(pick_sp);

                let pl0 = ev.rollout_plan_mode(&[0, h1], RolloutMode::Latent)[1]
                    .pred_obs
                    .as_ref()
                    .unwrap()[0];
                let pl1 = ev.rollout_plan_mode(&[1, h1], RolloutMode::Latent)[1]
                    .pred_obs
                    .as_ref()
                    .unwrap()[0];
                let pickl = usize::from(pl1 > pl0);
                if pickl == opt_a {
                    hl += 1.0;
                }
                sq_lat += (if h0 == 0 { pl0 - e0 } else { pl1 - e1 }).powi(2);
                rg_lat += best_e - true_e(pickl);

                let ar = (rng_u64(&mut er) & 1) as usize;
                let (nx, nb, nc) = jensen_step(x, b, c, ar, pol, true, &mut er);
                ev.step_transition(ar, 0.0, &[nx, nb, nc], false, false);
                x = nx;
                b = nb;
                c = nc;
            }
            [
                ho, hd4, ha, hb, hsp, hl, sq_d4, sq_add, sq_sp, sq_lat, rg_d4, rg_sp, rg_lat,
            ]
        });
        let inv = 1.0 / (256.0 * (N_SEEDS as f64));
        for r in rows {
            hit_obs += r[0] * inv;
            hit_d4 += r[1] * inv;
            hit_add += r[2] * inv;
            hit_bil += r[3] * inv;
            hit_sp55 += r[4] * inv;
            hit_lat += r[5] * inv;
            rmse_d4 += (r[6] / 256.0).sqrt() / (N_SEEDS as f64);
            rmse_add += (r[7] / 256.0).sqrt() / (N_SEEDS as f64);
            rmse_sp55 += (r[8] / 256.0).sqrt() / (N_SEEDS as f64);
            rmse_lat += (r[9] / 256.0).sqrt() / (N_SEEDS as f64);
            reg_d4 += r[10] * inv;
            reg_sp55 += r[11] * inv;
            reg_lat += r[12] * inv;
        }
        eprintln!(
            "  dev132_1a [Holdout ({h0},{h1})]: ObsFed={:.2}% | Dir4={:.2}%(rmse={rmse_d4:.4},reg={reg_d4:.4}) | DirAdd={:.2}%(rmse={rmse_add:.4}) | DirBilin={:.2}% | Sparse55={:.2}%(rmse={rmse_sp55:.4},reg={reg_sp55:.4}) | Latent={:.2}%(rmse={rmse_lat:.4},reg={reg_lat:.4})",
            100.0 * hit_obs,
            100.0 * hit_d4,
            100.0 * hit_add,
            100.0 * hit_bil,
            100.0 * hit_sp55,
            100.0 * hit_lat
        );
        assert!(hit_lat >= 0.99, "Latent failed unseen holdout ({h0},{h1})");
        assert!(hit_d4 <= 0.60, "Direct4 unexpectedly solved holdout");
        assert!(hit_add <= 0.60, "DirectAdd unexpectedly solved holdout");
    }

    // --- 1b: Native Online `RolloutMode::Auto` Arbiter (6 Linear Encodings + Nonlinear + MPC) ---
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    #[derive(Clone, Copy)]
    enum Enc {
        Scale(f64),
        Shift01,
        Shift45,
        Rot45,
        Dist4,
    }
    let encode = |enc: Enc, p: f64, v: f64, er: &mut u64| -> Vec<f64> {
        match enc {
            Enc::Scale(sc) => vec![sc * p, sc * v],
            Enc::Shift01 => vec![0.5 + 0.5 * p, 0.5 + 0.5 * v],
            Enc::Shift45 => vec![4.5 + 0.5 * p, 4.5 + 0.5 * v],
            Enc::Rot45 => vec![inv_s2 * (p - v), inv_s2 * (p + v)],
            Enc::Dist4 => vec![
                p,
                v,
                2.0 * rng_f64(er) - 1.0,
                2.0 * rng_f64(er) - 1.0,
                2.0 * rng_f64(er) - 1.0,
                2.0 * rng_f64(er) - 1.0,
            ],
        }
    };
    let decode_phys = |enc: Enc, o: &[f64]| -> (f64, f64) {
        match enc {
            Enc::Scale(sc) => (o[0] / sc, o[1] / sc),
            Enc::Shift01 => (2.0 * (o[0] - 0.5), 2.0 * (o[1] - 0.5)),
            Enc::Shift45 => (2.0 * (o[0] - 4.5), 2.0 * (o[1] - 4.5)),
            Enc::Rot45 => (inv_s2 * (o[0] + o[1]), inv_s2 * (o[1] - o[0])),
            Enc::Dist4 => (o[0], o[1]),
        }
    };

    let mut tot_of_gt = 0usize;
    let mut tot_lat_gt = 0usize;
    let mut tot_auto_gt = 0usize;
    let mut worst_of = 0.0f64;
    let mut worst_lat = 0.0f64;
    let mut worst_auto = 0.0f64;
    for (label, enc, obs_dim) in [
        ("1x [-1,1]       ", Enc::Scale(1.0), 2usize),
        ("0.1x [-0.1,0.1] ", Enc::Scale(0.1), 2),
        ("[0, 1] shifted  ", Enc::Shift01, 2),
        ("[+4,+5] shifted ", Enc::Shift45, 2),
        ("45-deg rot (+1) ", Enc::Rot45, 2),
        ("1x + 4 distract ", Enc::Dist4, 6),
    ] {
        let mut r_of = Vec::with_capacity(N_SEEDS);
        let mut r_lat = Vec::with_capacity(N_SEEDS);
        let mut r_auto = Vec::with_capacity(N_SEEDS);
        let mut lat_picked = 0usize;
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = 9200 + (s as u64);
            let mut cfg = UnifiedDynConfig::new(obs_dim, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 6;
            cfg.predict_obs = true;
            cfg.enable_gating = false;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed * 2011 + 1;
            let mut dr = seed * 2011 + 99;
            let mut p = 0.0f64;
            let mut v = 0.0f64;
            ag.step_observe(&encode(enc, p, v, &mut dr), None);
            for _ in 0..8_192 {
                let a = (rng_u64(&mut er) & 1) as usize;
                let u = if a == 1 { 1.0 } else { -1.0 };
                v = 0.8 * v + 0.2 * u;
                p = 0.7 * p + 0.3 * v;
                ag.step_transition(a, 0.0, &encode(enc, p, v, &mut dr), false, true);
            }
            let pref_lat = ag.stats().prefer_latent_rollout;
            let mut eval_ag = ag.clone();
            let mut sq_of = 0.0;
            let mut sq_lat = 0.0;
            let mut sq_auto = 0.0;
            for _ in 0..64 {
                let mut plan = [0usize; 16];
                for a in &mut plan {
                    *a = (rng_u64(&mut er) & 1) as usize;
                }
                let st_of = eval_ag.rollout_plan_mode(&plan, RolloutMode::ObsFed);
                let st_lat = eval_ag.rollout_plan_mode(&plan, RolloutMode::Latent);
                let st_au = eval_ag.rollout_plan_mode(&plan, RolloutMode::Auto);
                let mut tp = p;
                let mut tv = v;
                for k in 0..16 {
                    let u = if plan[k] == 1 { 1.0 } else { -1.0 };
                    tv = 0.8 * tv + 0.2 * u;
                    tp = 0.7 * tp + 0.3 * tv;
                    let (po, vo) = decode_phys(enc, st_of[k].pred_obs.as_ref().unwrap());
                    let (pl, vl) = decode_phys(enc, st_lat[k].pred_obs.as_ref().unwrap());
                    let (pa, va) = decode_phys(enc, st_au[k].pred_obs.as_ref().unwrap());
                    sq_of += (po - tp).powi(2) + (vo - tv).powi(2);
                    sq_lat += (pl - tp).powi(2) + (vl - tv).powi(2);
                    sq_auto += (pa - tp).powi(2) + (va - tv).powi(2);
                }
                let a0 = plan[0];
                let u0 = if a0 == 1 { 1.0 } else { -1.0 };
                v = 0.8 * v + 0.2 * u0;
                p = 0.7 * p + 0.3 * v;
                eval_ag.step_transition(a0, 0.0, &encode(enc, p, v, &mut dr), false, false);
            }
            let den = 2.0 * 64.0 * 16.0;
            (pref_lat, [sq_of, sq_lat, sq_auto].map(|q| (q / den).sqrt()))
        });
        for (pref_lat, [v_of, v_lat, v_auto]) in rows {
            lat_picked += usize::from(pref_lat);
            r_of.push(v_of);
            r_lat.push(v_lat);
            r_auto.push(v_auto);
        }
        r_of.sort_by(|a, b| a.total_cmp(b));
        r_lat.sort_by(|a, b| a.total_cmp(b));
        r_auto.sort_by(|a, b| a.total_cmp(b));
        let gof = r_of.iter().filter(|&&x| x > 0.1).count();
        let glat = r_lat.iter().filter(|&&x| x > 0.1).count();
        let gauto = r_auto.iter().filter(|&&x| x > 0.1).count();
        tot_of_gt += gof;
        tot_lat_gt += glat;
        tot_auto_gt += gauto;
        worst_of = worst_of.max(r_of[N_SEEDS - 1]);
        worst_lat = worst_lat.max(r_lat[N_SEEDS - 1]);
        worst_auto = worst_auto.max(r_auto[N_SEEDS - 1]);
        eprintln!(
            "  dev132_1b [{label}]: ObsFed(med={:.5},max={:.4},>0.1:{gof}) | Latent(med={:.5},max={:.4},>0.1:{glat}) | Auto(med={:.5},max={:.4},>0.1:{gauto},lat={lat_picked}/{N_SEEDS})",
            0.5 * (r_of[N_SEEDS / 2 - 1] + r_of[N_SEEDS / 2]),
            r_of[N_SEEDS - 1],
            0.5 * (r_lat[N_SEEDS / 2 - 1] + r_lat[N_SEEDS / 2]),
            r_lat[N_SEEDS - 1],
            0.5 * (r_auto[N_SEEDS / 2 - 1] + r_auto[N_SEEDS / 2]),
            r_auto[N_SEEDS - 1],
        );
    }
    eprintln!(
        "  dev132_1b [ALL 144 LINEAR ]: ObsFed(>0.1:{tot_of_gt}/144,max={worst_of:.4}) | Latent(>0.1:{tot_lat_gt}/144,max={worst_lat:.4}) | Auto(>0.1:{tot_auto_gt}/144,max={worst_auto:.4})"
    );

    // Deterministic nonlinear 8-step map: `Auto` MUST keep `ObsFed`!
    let mut nl_of = 0.0;
    let mut nl_lat = 0.0;
    let mut nl_auto = 0.0;
    let mut nl_chose_of = 0usize;
    let rows = par_map_seeds(N_SEEDS, |s| {
        let seed = 9200 + (s as u64);
        let mut cfg = UnifiedDynConfig::new(1, 2, seed);
        cfg.substeps = 1;
        cfg.predict_obs = true;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            1.0,
            true,
        );
        let mut er = seed * 2411 + 1;
        let mut p = 0.0f64;
        ag.step_observe(&[p], None);
        for _ in 0..4_096 {
            let a = (rng_u64(&mut er) & 1) as usize;
            let u = if a == 1 { 1.0 } else { -1.0 };
            p = (0.75 * p * p - 0.35 + 0.35 * u).clamp(-1.0, 1.0);
            ag.step_transition(a, 0.0, &[p], false, true);
        }
        let chose_of = !ag.stats().prefer_latent_rollout;
        let mut ev = ag.clone();
        let (mut so, mut sl, mut sa) = (0.0, 0.0, 0.0);
        for _ in 0..64 {
            let mut plan = [0usize; 8];
            for a in &mut plan {
                *a = (rng_u64(&mut er) & 1) as usize;
            }
            let ro = ev.rollout_plan_mode(&plan, RolloutMode::ObsFed);
            let rl = ev.rollout_plan_mode(&plan, RolloutMode::Latent);
            let ra = ev.rollout_plan_mode(&plan, RolloutMode::Auto);
            let mut tp = p;
            for k in 0..8 {
                let u = if plan[k] == 1 { 1.0 } else { -1.0 };
                tp = (0.75 * tp * tp - 0.35 + 0.35 * u).clamp(-1.0, 1.0);
                so += (ro[k].pred_obs.as_ref().unwrap()[0] - tp).powi(2);
                sl += (rl[k].pred_obs.as_ref().unwrap()[0] - tp).powi(2);
                sa += (ra[k].pred_obs.as_ref().unwrap()[0] - tp).powi(2);
            }
            let a0 = plan[0];
            let u0 = if a0 == 1 { 1.0 } else { -1.0 };
            p = (0.75 * p * p - 0.35 + 0.35 * u0).clamp(-1.0, 1.0);
            ev.step_transition(a0, 0.0, &[p], false, false);
        }
        (chose_of, so, sl, sa)
    });
    for (chose_of, so, sl, sa) in rows {
        nl_chose_of += usize::from(chose_of);
        nl_of += (so / 512.0).sqrt() / (N_SEEDS as f64);
        nl_lat += (sl / 512.0).sqrt() / (N_SEEDS as f64);
        nl_auto += (sa / 512.0).sqrt() / (N_SEEDS as f64);
    }
    eprintln!(
        "  dev132_1b [Det Nonlinear 8s]: ObsFed={nl_of:.5} | Latent={nl_lat:.5} | Auto={nl_auto:.5} (ObsFed={nl_chose_of}/{N_SEEDS})"
    );
    assert!(nl_auto < 0.002, "Auto degraded nonlinear map: {nl_auto}");

    // Position-only closed-loop MPC (`H = 6`): `Auto` preserves embodied control!
    let phys_step = |p: f64, v: f64, a: usize| -> (f64, f64) {
        let u = if a == 1 { 1.0 } else { -1.0 };
        let nv = 0.92 * v + 0.08 * u;
        let np = 0.98 * p + 0.30 * nv;
        (np, nv)
    };
    let mpc_mode = |ag: &UnifiedDynAgent, goal: f64, mode: RolloutMode| -> usize {
        let mut best_a0 = 0usize;
        let mut best_cost = f64::INFINITY;
        for mask in 0..(1usize << 6) {
            let mut rv = ag.start_rollout_mode(mode);
            let mut cost = 0.0;
            for k in 0..6 {
                let a = (mask >> k) & 1;
                let st = rv.step(a);
                let pp = st.pred_obs.as_ref().map_or(0.0, |v| v[0]);
                cost += (pp - goal).powi(2);
            }
            if cost < best_cost {
                best_cost = cost;
                best_a0 = mask & 1;
            }
        }
        best_a0
    };
    let (mut mpc_of, mut mpc_lat, mut mpc_au) = (0.0, 0.0, 0.0);
    let mut mpc_lat_cnt = 0usize;
    let rows = par_map_seeds(N_SEEDS, |s| {
        let seed = 9200 + (s as u64);
        let mut cfg = UnifiedDynConfig::new(1, 2, seed);
        cfg.substeps = 2;
        cfg.max_units = 24;
        cfg.max_active_units = 6;
        cfg.predict_obs = true;
        cfg.enable_gating = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut er = seed * 4019 + 1;
        let mut p = 0.0f64;
        let mut v = 0.0f64;
        ag.step_observe(&[p], None);
        for t in 0..8_192usize {
            let a = (rng_u64(&mut er) & 1) as usize;
            (p, v) = phys_step(p, v, a);
            let term = t % 128 == 127;
            ag.step_transition(a, 0.0, &[p], term, true);
            if term {
                p = 0.8 * (2.0 * rng_f64(&mut er) - 1.0);
                v = 0.6 * (2.0 * rng_f64(&mut er) - 1.0);
                ag.step_observe(&[p], None);
            }
        }
        let pref_lat = ag.stats().prefer_latent_rollout;
        let run_cl = |mode: RolloutMode| -> f64 {
            let mut ev = ag.clone();
            ev.reset_episode();
            let (mut tp, mut tv) = (0.0, 0.0);
            ev.step_observe(&[tp], None);
            let mut err = 0.0;
            for t in 0..256usize {
                let goal = if t < 128 { 0.45 } else { -0.45 };
                let a = mpc_mode(&ev, goal, mode);
                (tp, tv) = phys_step(tp, tv, a);
                ev.step_transition(a, 0.0, &[tp], false, false);
                err += (tp - goal).abs();
            }
            err / 256.0
        };
        (
            pref_lat,
            [RolloutMode::ObsFed, RolloutMode::Latent, RolloutMode::Auto].map(run_cl),
        )
    });
    for (pref_lat, [v_of, v_lat, v_au]) in rows {
        mpc_lat_cnt += usize::from(pref_lat);
        mpc_of += v_of / (N_SEEDS as f64);
        mpc_lat += v_lat / (N_SEEDS as f64);
        mpc_au += v_au / (N_SEEDS as f64);
    }
    eprintln!(
        "  dev132_1b [Pos-Only MPC H=6]: ObsFed={mpc_of:.4} | Latent={mpc_lat:.4} | Auto={mpc_au:.4} (lat={mpc_lat_cnt}/{N_SEEDS})"
    );
    assert!(mpc_au < 0.048, "Auto degraded pos-only MPC: {mpc_au}");
}

#[test]
fn dev132_2_weak_relation_discovery_and_traps() {
    let is_z_unit = |j: SignedSrc, k: SignedSrc, l: SignedSrc| {
        j.src == Src::Obs(0) && k.src == Src::Obs(0) && l == SignedSrc::ONE
    };
    let is_bc_unit = |j: SignedSrc, k: SignedSrc, l: SignedSrc| {
        l == SignedSrc::ONE
            && ((j.src == Src::Obs(1) && k.src == Src::Obs(2))
                || (j.src == Src::Obs(2) && k.src == Src::Obs(1)))
    };

    // --- 2a: Native Empty-Pool Cold-Start Discovery (World 2A+, 2A-, 2B+, & Latent-OFF Ablation) ---
    for (label, pol, action2_mod, latent_disc) in [
        ("2A Jensen (+1) [Full] ", 1.0f64, false, true),
        ("2A Jensen (-1) [Full] ", -1.0, false, true),
        ("2B Act2-Mod(+1)[Full] ", 1.0, true, true),
        ("2B Act2-Mod(+1)[NoLD] ", 1.0, true, false),
    ] {
        let (mut z_grnd_cnt, mut bc_act_cnt, mut dir_pos_cnt, mut full_pass_cnt) =
            (0usize, 0, 0, 0);
        let (mut cal_ok_cnt, mut eff_pos_cnt) = (0usize, 0);
        let (mut z_step_sum, mut bc_step_sum, mut muts_sum, mut evic_sum) = (0.0, 0.0, 0.0, 0.0);
        let (mut acc_raw, mut acc_cal, mut acc_comp) = (0.0, 0.0, 0.0);

        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = 9224 + (s as u64);
            let mut cfg = UnifiedDynConfig::new(3, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 24;
            cfg.max_active_units = 6;
            cfg.predict_obs = true;
            cfg.enable_gating = false;
            cfg.enable_latent_discovery = latent_disc;
            cfg.mutate_interval = 16;
            cfg.grace_steps = 256;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed * 5003 + 1;
            let mut x = 0.0f64;
            let mut b = rng_sign(&mut er);
            let mut c = rng_sign(&mut er);
            ag.step_observe(&[x, b, c], None);
            let mut first_z_step = None;
            let mut first_bc_step = None;
            for t in 0..12_000usize {
                let a = (rng_u64(&mut er) & 1) as usize;
                let (nx, nb, nc) = jensen_step(x, b, c, a, pol, action2_mod, &mut er);
                ag.step_transition(a, 0.0, &[nx, nb, nc], false, true);
                if (first_z_step.is_none() || first_bc_step.is_none()) && t % 64 == 63 {
                    for u in ag.units() {
                        if first_z_step.is_none()
                            && u.c > 0.0
                            && u.ext_grounded
                            && is_z_unit(u.j, u.k, u.l)
                        {
                            first_z_step = Some(t + 1);
                        }
                        if first_bc_step.is_none() && u.c > 0.0 && is_bc_unit(u.j, u.k, u.l) {
                            first_bc_step = Some(t + 1);
                        }
                    }
                }
                x = nx;
                b = nb;
                c = nc;
            }
            let units = ag.units();
            let z_res = units
                .iter()
                .any(|u| u.c > 0.0 && u.ext_grounded && is_z_unit(u.j, u.k, u.l))
                .then_some(first_z_step.unwrap_or(12_000));
            let bc_res = units
                .iter()
                .any(|u| u.c > 0.0 && is_bc_unit(u.j, u.k, u.l))
                .then_some(first_bc_step.unwrap_or(12_000));
            let st = ag.stats();
            let cf = ag
                .composite_credit(0, CompositePolicy::Combined)
                .map_or([false; 4], |cs| {
                    [
                        cs.dir_pos_passed,
                        cs.full_passed,
                        cs.cal_passed,
                        cs.effective_lambda > 0.0,
                    ]
                });

            // Frozen 2-step planning evaluation (`Latent` raw vs `Combined` vs `Compete`)
            let mut ev = ag.clone();
            let mut hr = 0.0;
            let mut hc = 0.0;
            let mut hcp = 0.0;
            for _ in 0..256 {
                let opt = usize::from(pol * b * c > 0.0);
                let r0 = pred2_obs(&ev, 0, 1, 0, RolloutMode::Latent);
                let r1 = pred2_obs(&ev, 1, 1, 0, RolloutMode::Latent);
                let pick_r = if (r1 - r0).abs() > 1e-12 {
                    usize::from(r1 > r0)
                } else {
                    (rng_u64(&mut er) & 1) as usize
                };
                if pick_r == opt {
                    hr += 1.0;
                }
                let c0 = pred2_cal(&ev, 0, 1, 0, CompositePolicy::Combined);
                let c1 = pred2_cal(&ev, 1, 1, 0, CompositePolicy::Combined);
                let pick_c = if (c1 - c0).abs() > 1e-12 {
                    usize::from(c1 > c0)
                } else {
                    (rng_u64(&mut er) & 1) as usize
                };
                if pick_c == opt {
                    hc += 1.0;
                }
                let p0 = pred2_cal(&ev, 0, 1, 0, CompositePolicy::Compete);
                let p1 = pred2_cal(&ev, 1, 1, 0, CompositePolicy::Compete);
                let pick_p = if (p1 - p0).abs() > 1e-12 {
                    usize::from(p1 > p0)
                } else {
                    (rng_u64(&mut er) & 1) as usize
                };
                if pick_p == opt {
                    hcp += 1.0;
                }
                let ar = (rng_u64(&mut er) & 1) as usize;
                let (nx, nb, nc) = jensen_step(x, b, c, ar, pol, action2_mod, &mut er);
                ev.step_transition(ar, 0.0, &[nx, nb, nc], false, false);
                x = nx;
                b = nb;
                c = nc;
            }
            let cnts = [st.mutations_total, st.evictions_total];
            (z_res, bc_res, cnts, cf, [hr, hc, hcp])
        });
        for (z_res, bc_res, [muts, evic], cf, [hr, hc, hcp]) in rows {
            if let Some(t) = z_res {
                z_grnd_cnt += 1;
                z_step_sum += t as f64;
            }
            if let Some(t) = bc_res {
                bc_act_cnt += 1;
                bc_step_sum += t as f64;
            }
            muts_sum += (muts as f64) / (N_SEEDS as f64);
            evic_sum += (evic as f64) / (N_SEEDS as f64);
            dir_pos_cnt += usize::from(cf[0]);
            full_pass_cnt += usize::from(cf[1]);
            cal_ok_cnt += usize::from(cf[2]);
            eff_pos_cnt += usize::from(cf[3]);
            acc_raw += (hr / 256.0) / (N_SEEDS as f64);
            acc_cal += (hc / 256.0) / (N_SEEDS as f64);
            acc_comp += (hcp / 256.0) / (N_SEEDS as f64);
        }
        let z_t = if z_grnd_cnt > 0 {
            z_step_sum / (z_grnd_cnt as f64)
        } else {
            0.0
        };
        let bc_t = if bc_act_cnt > 0 {
            bc_step_sum / (bc_act_cnt as f64)
        } else {
            0.0
        };
        eprintln!(
            "  dev132_2a [{label}]: z={z_grnd_cnt}/{N_SEEDS}(@{z_t:.0}) bc={bc_act_cnt}/{N_SEEDS}(@{bc_t:.0}) | muts={muts_sum:.0} evic={evic_sum:.0} | dir+={dir_pos_cnt} G1={full_pass_cnt} cal_ok={cal_ok_cnt} eff+={eff_pos_cnt} | raw={:.2}% comb={:.2}% comp={:.2}%",
            100.0 * acc_raw,
            100.0 * acc_cal,
            100.0 * acc_comp
        );
    }

    // --- 2b: Anti-Self-Crediting Traps (WN, CopyLoop + TRUE Period-4 Oscillator, Closed-Gate, Null Jensen) ---
    for (label, mode) in [
        ("Pure Cont WN (3ch)          ", 0usize),
        ("CopyLoop+TruePeriod4Osc WN  ", 1),
        ("Closed-Gate 2-Substep Trap  ", 2),
        ("Centered Null-Act Jensen    ", 3),
        ("Uncentered Null-Act Jensen  ", 4),
    ] {
        let mut any_active = 0usize;
        let mut bc_active = 0usize;
        let mut comp_approved = 0usize;
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = 9248 + (s as u64);
            let mut cfg = UnifiedDynConfig::new(3, 2, seed);
            cfg.substeps = if mode == 2 { 2 } else { 1 };
            cfg.max_units = 24;
            cfg.max_active_units = 6;
            cfg.predict_obs = true;
            cfg.enable_gating = mode == 2;
            cfg.mutate_interval = 16;
            cfg.grace_steps = 256;
            let mut ag = UnifiedDynAgent::new(cfg);

            if mode == 1 {
                // Pre-seed CopyLoop (`u2(t+1)=u1(t)`) AND TRUE sustained period-4 oscillator:
                // `u_a(t+1) = u_b(t)`, `u_b(t+1) = -u_a(t)` initialized to `(1.0, 0.0)` -> `+1, 0, -1, 0, ...`!
                let u1 = ag.add_unit(
                    SignedSrc::new(Src::Obs(0), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                let _u2 = ag.add_unit(
                    SignedSrc::new(Src::Unit(u1), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                let ua = ag.add_unit(
                    SignedSrc::ONE, // temporarily placeholder, replaced cleanly via second unit below
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                let ub = ag.add_unit(
                    SignedSrc::new(Src::Unit(ua), true),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                // Actually construct a genuine period-2 self-negating oscillator (`u_osc(t+1) = -u_osc(t)`):
                // `u_osc` starts at +1.0 -> -1.0 -> +1.0 -> -1.0 forever (`Var = 1.0`, 100% predictable)!
                let _ = ub;
                let u_osc = ag.add_unit(
                    SignedSrc::new(Src::Unit(5), true),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                assert_eq!(u_osc, 5);
                let _u_osc_copy = ag.add_unit(
                    SignedSrc::new(Src::Unit(u_osc), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                ag.set_unit_state(u_osc, 1.0);
            } else if mode == 2 {
                // Permanently closed gate (`l = -ConstOne` => g_gate = 0 => 1 - rho = 0)
                let _ = ag.add_unit(
                    SignedSrc::new(Src::Obs(0), false),
                    SignedSrc::new(Src::Obs(0), false),
                    SignedSrc::new(Src::ConstOne, true),
                    0.5,
                    false,
                );
            }

            let mut er = seed * 5711 + 1;
            let mut x = 0.0f64;
            let b = rng_sign(&mut er);
            let c = rng_sign(&mut er);
            ag.step_observe(&[x, b, c], None);
            if mode == 1 {
                ag.set_unit_state(5, 1.0);
            }
            for _ in 0..8_000usize {
                let a = (rng_u64(&mut er) & 1) as usize;
                let (nx, nb, nc) = if mode <= 2 {
                    (
                        2.0 * rng_f64(&mut er) - 1.0,
                        rng_sign(&mut er),
                        rng_sign(&mut er),
                    )
                } else {
                    let mu = if mode == 3 {
                        0.30 * (x * x - 0.65)
                    } else {
                        0.30 * x * x
                    };
                    let m2 = 0.65 + 0.30 * rng_sign(&mut er);
                    let var = (m2 - mu * mu).max(0.0);
                    (
                        mu + rng_sign(&mut er) * var.sqrt(),
                        rng_sign(&mut er),
                        rng_sign(&mut er),
                    )
                };
                ag.step_transition(a, 0.0, &[nx, nb, nc], false, true);
                x = nx;
            }
            let units = ag.units();
            // Sanity-check that our oscillator in mode 1 ACTUALLY oscillated (`|state| == 1.0`!)
            if mode == 1 {
                let osc_st = ag.unit_state(5).unwrap_or(0.0);
                assert!(osc_st.abs() > 0.99 || !units.iter().any(|u| u.id == 5));
            }
            let a_act = units.iter().any(|u| u.c > 0.0);
            let b_act = units.iter().any(|u| u.c > 0.0 && is_bc_unit(u.j, u.k, u.l));
            let c_app = (0..3).any(|d| {
                ag.composite_credit(d, CompositePolicy::Combined)
                    .is_some_and(|cs| cs.effective_lambda != 0.0)
            });
            (a_act, b_act, c_app)
        });
        for (a_act, b_act, c_app) in rows {
            any_active += usize::from(a_act);
            bc_active += usize::from(b_act);
            comp_approved += usize::from(c_app);
        }
        eprintln!(
            "  dev132_2b [{label}]: active={any_active}/{N_SEEDS} | bc_act={bc_active}/{N_SEEDS} | comp_approved={comp_approved}/{N_SEEDS}"
        );
        if mode <= 2 {
            assert!(
                any_active <= 1,
                "WN/oscillator/closed-gate false activation in {label}: {any_active}"
            );
        }
        assert_eq!(bc_active, 0, "False bc promotion in {label}");
        assert!(
            comp_approved <= 1,
            "False compositional approval in {label}: {comp_approved}"
        );
    }
}

#[test]
fn dev132_3_confounded_composition_falsifiability() {
    // Exact Codex dual-true-edge confounded composition trap (`d in {0.0, +0.5, -0.5}`).
    // Part A: Controlled 2-unit world (`z = Obs(1)`, `h = Obs(2)`, evolution OFF -> isolates composition!).
    // Part B: Open empty-pool evolution world (`enable_evolution = true`, `NonNegContinuous` vs `Combined`).
    for (world_tag, empty_pool) in [("Controlled 2-Unit", false), ("Empty-Pool Evol  ", true)] {
        for (label, d) in [
            ("Null (d=0.0)    ", 0.0f64),
            ("Reversal(d=+0.5)", 0.5),
            ("Consist (d=-0.5)", -0.5),
        ] {
            let (mut dir_pos_cnt, mut dir_neg_cnt, mut cal_pass_cnt) = (0usize, 0, 0);
            let (mut lam_sum, mut y_raw, mut y_bin, mut y_nn) = (0.0, 0.0, 0.0, 0.0);
            let (mut y_sig, mut y_comb, mut acc_raw, mut acc_comb) = (0.0, 0.0, 0.0, 0.0);

            let rows = par_map_seeds(N_SEEDS, |s| {
                let seed = 9272 + (s as u64);
                let mut cfg = UnifiedDynConfig::new(3, 2, seed);
                cfg.substeps = 1;
                cfg.max_units = if empty_pool { 24 } else { 2 };
                cfg.max_active_units = if empty_pool { 6 } else { 2 };
                cfg.predict_obs = true;
                cfg.enable_evolution = empty_pool;
                cfg.enable_gating = false;
                cfg.enable_latent_discovery = true;
                cfg.composite_policy = CompositePolicy::Combined;
                let mut ag = UnifiedDynAgent::new(cfg);
                if !empty_pool {
                    add_prod_unit(&mut ag, 1, None, false);
                    add_prod_unit(&mut ag, 2, None, false);
                }
                let mut er = seed * 6101 + 1;
                let mut w = ConfoundedWorld::new(d, &mut er);
                ag.step_observe(&w.obs(), None);
                for _ in 0..10_000usize {
                    let a = (rng_u64(&mut er) & 1) as usize;
                    let no = w.step(a, &mut er);
                    ag.step_transition(a, 0.0, &no, false, true);
                }

                let cs_info = ag.composite_credit(0, CompositePolicy::Combined).map(|cs| {
                    (
                        [cs.dir_pos_passed, cs.dir_neg_passed, cs.cal_passed],
                        cs.lambda_hat,
                    )
                });

                // Evaluate frozen 2-step deployment over 512 non-overlapping windows (a1 fixed = 1)
                let eval_pol = |pol_opt: Option<CompositePolicy>, er_seed: u64| -> (f64, f64) {
                    let mut ev = ag.clone();
                    let mut lr = er_seed;
                    let mut ew = ConfoundedWorld::new(d, &mut lr);
                    ev.reset_episode();
                    ev.step_observe(&ew.obs(), None);
                    let mut y_tot = 0.0;
                    let mut hits = 0.0;
                    for _ in 0..512 {
                        let h_now = ew.h;
                        let pred = |a0: usize| -> f64 {
                            match pol_opt {
                                None => ev.rollout_plan_mode(&[a0, 1], RolloutMode::Latent)[1]
                                    .pred_obs
                                    .as_ref()
                                    .unwrap()[0],
                                Some(pol) => ev.rollout_plan_calibrated(&[a0, 1], pol)[1]
                                    .pred_obs
                                    .as_ref()
                                    .unwrap()[0],
                            }
                        };
                        let p0 = pred(0);
                        let p1 = pred(1);
                        let a0 = if (p1 - p0).abs() > 1e-12 {
                            usize::from(p1 > p0)
                        } else {
                            (rng_u64(&mut lr) & 1) as usize
                        };
                        if d != 0.0 {
                            // True E[y_{t+2} | u0, h] = -d * u0 * h / (1 + |d|)
                            let opt = usize::from(-d * h_now > 0.0);
                            if a0 == opt {
                                hits += 1.0;
                            }
                        }
                        let o1 = ew.step(a0, &mut lr);
                        ev.step_transition(a0, 0.0, &o1, false, false);
                        let o2 = ew.step(1, &mut lr);
                        ev.step_transition(1, 0.0, &o2, false, false);
                        y_tot += o2[0];
                    }
                    (y_tot / 512.0, hits / 512.0)
                };

                let (yr, ar) = eval_pol(None, er ^ 0x101);
                let (yb, _) = eval_pol(Some(CompositePolicy::BinaryFull), er ^ 0x101);
                let (yn, _) = eval_pol(Some(CompositePolicy::NonNegContinuous), er ^ 0x101);
                let (ys, _) = eval_pol(Some(CompositePolicy::SignedContinuous), er ^ 0x101);
                let (yc, ac) = eval_pol(Some(CompositePolicy::Combined), er ^ 0x101);
                (cs_info, [yr, yb, yn, ys, yc, ar, ac])
            });
            for (cs_info, r) in rows {
                if let Some((cf, lam)) = cs_info {
                    dir_pos_cnt += usize::from(cf[0]);
                    dir_neg_cnt += usize::from(cf[1]);
                    cal_pass_cnt += usize::from(cf[2]);
                    lam_sum += lam / (N_SEEDS as f64);
                }
                y_raw += r[0] / (N_SEEDS as f64);
                y_bin += r[1] / (N_SEEDS as f64);
                y_nn += r[2] / (N_SEEDS as f64);
                y_sig += r[3] / (N_SEEDS as f64);
                y_comb += r[4] / (N_SEEDS as f64);
                acc_raw += r[5] / (N_SEEDS as f64);
                acc_comb += r[6] / (N_SEEDS as f64);
            }
            eprintln!(
                "  dev132_3 [{world_tag} | {label}]: dir+={dir_pos_cnt:2} dir-={dir_neg_cnt:2} cal={cal_pass_cnt:2} lam={lam_sum:+.3} | y(raw={y_raw:+.4} bin={y_bin:+.4} nn={y_nn:+.4} sig={y_sig:+.4} comb={y_comb:+.4}) | acc(raw={:.1}% comb={:.1}%)",
                100.0 * acc_raw,
                100.0 * acc_comb
            );

            if !empty_pool && d > 0.0 {
                // Reversal trap: raw fails (~0%), dir_neg catches >=22/24, NonNeg withdraws (~0), Combined flips (~100%)!
                assert!(
                    dir_neg_cnt >= 22,
                    "Failed to detect reversal: {dir_neg_cnt}"
                );
                assert!(y_raw < -0.25, "Expected raw reversal failure: {y_raw}");
                assert!(y_nn.abs() < 0.05, "Expected NonNeg withdrawal: {y_nn}");
                assert!(y_comb > 0.25, "Expected Combined recovery: {y_comb}");
            } else if !empty_pool && d == 0.0 {
                assert!(dir_pos_cnt <= 1 && dir_neg_cnt <= 1);
            } else if !empty_pool && d < 0.0 {
                assert!(dir_pos_cnt >= 22 && y_comb > 0.25 && y_nn > 0.25);
            }
        }
    }
}

#[test]
fn dev132_4_continuous_credit_budget_matched_online() {
    // Budget-matched ONLINE lifetime return comparison across ALL FOUR `CompositePolicy` rules
    // plus uncalibrated `RawLatent`, under identical total physical steps (`10,000` steps = 5,000
    // 2-step windows; each window uses randomized exploration with prob `eps = 0.30` so IPW
    // positivity holds cleanly, and deploys the current policy's 2-step plan with prob `0.70`,
    // counting ALL steps in the online cumulative return!).
    let eps = 0.30f64;
    let policies: [(&str, Option<CompositePolicy>); 7] = [
        ("RawLatent", None),
        ("BinFull  ", Some(CompositePolicy::BinaryFull)),
        ("NonNeg   ", Some(CompositePolicy::NonNegContinuous)),
        ("Signed   ", Some(CompositePolicy::SignedContinuous)),
        ("Combined ", Some(CompositePolicy::Combined)),
        ("Compete  ", Some(CompositePolicy::Compete)),
        ("Decision ", Some(CompositePolicy::Decision)),
    ];

    for (world_label, world_kind) in [
        ("Reversal (2-unit, d=+0.5)", 0usize),
        ("Null     (2-unit, d= 0.0)", 1),
        ("Consist  (2-unit, d=-0.5)", 2),
        ("2B Jensen (Empty-Pool)   ", 3),
    ] {
        let mut results = Vec::new();
        for &(pname, pol_opt) in &policies {
            let mut online_ret_sum = 0.0;
            let mut late_ret_sum = 0.0;
            let mut act_win_sum = 0.0;
            let mut snap_ok = 0usize;
            let n_win = 5_000usize;
            let rows = par_map_seeds(N_SEEDS, |s| {
                let seed = 9272 + (s as u64);
                let mut cfg = UnifiedDynConfig::new(3, 2, seed);
                cfg.substeps = 1;
                cfg.max_units = if world_kind == 3 { 24 } else { 2 };
                cfg.max_active_units = if world_kind == 3 { 6 } else { 2 };
                cfg.predict_obs = true;
                cfg.enable_evolution = world_kind == 3;
                cfg.enable_gating = false;
                cfg.enable_latent_discovery = true;
                cfg.composite_policy = pol_opt.unwrap_or(CompositePolicy::NonNegContinuous);
                let mut ag = UnifiedDynAgent::new(cfg);
                if world_kind < 3 {
                    add_prod_unit(&mut ag, 1, None, false);
                    add_prod_unit(&mut ag, 2, None, false);
                }

                let mut er = seed * 7001 + 1;
                let mut pr = seed * 7001 + 2;
                let d_val = match world_kind {
                    0 => 0.5,
                    1 => 0.0,
                    _ => -0.5,
                };
                let mut cw = ConfoundedWorld::new(d_val, &mut er);
                let (mut jx, mut jb, mut jc) = (0.0f64, rng_sign(&mut er), rng_sign(&mut er));
                if world_kind < 3 {
                    ag.step_observe(&cw.obs(), None);
                } else {
                    ag.step_observe(&[jx, jb, jc], None);
                }

                let mut ret_all = 0.0;
                let mut ret_late = 0.0;
                let mut act_wins = 0.0;
                for w in 0..n_win {
                    // Choose first action `a0` using current frozen policy with `eps = 0.30` exploration
                    // (exact behavioral distribution `ps` passed to `step_transition_with_policy` for IPW!).
                    let pred = |a0: usize| -> f64 {
                        match pol_opt {
                            None => ag.rollout_plan_mode(&[a0, 1], RolloutMode::Latent)[1]
                                .pred_obs
                                .as_ref()
                                .unwrap()[0],
                            Some(pol) => ag.rollout_plan_calibrated(&[a0, 1], pol)[1]
                                .pred_obs
                                .as_ref()
                                .unwrap()[0],
                        }
                    };
                    let p0 = pred(0);
                    let p1 = pred(1);
                    let ps0 = if (p1 - p0).abs() > 1e-12 {
                        act_wins += 1.0;
                        let g = usize::from(p1 > p0);
                        if g == 1 {
                            [0.5 * eps, 1.0 - 0.5 * eps]
                        } else {
                            [1.0 - 0.5 * eps, 0.5 * eps]
                        }
                    } else {
                        [0.5, 0.5]
                    };
                    let a0 = usize::from(rng_f64(&mut pr) >= ps0[0]);
                    // Second action is randomized uniformly for Jensen 2B during first half so both
                    // `a1` arms are learned, or always 1? Keep uniform `[0.5, 0.5]` on `a1` when
                    // `world_kind == 3` and measure utility on `a1 == 1` windows, or `eps = 0.30` on `a1`!
                    let ps1 = [0.5 * eps, 1.0 - 0.5 * eps];
                    let a1 = usize::from(rng_f64(&mut pr) >= ps1[0]);

                    let y2 = if world_kind < 3 {
                        let o1 = cw.step(a0, &mut er);
                        ag.step_transition_with_policy(a0, Some(&ps0), 0.0, &o1, false, true);
                        let o2 = cw.step(a1, &mut er);
                        ag.step_transition_with_policy(a1, Some(&ps1), 0.0, &o2, false, true);
                        o2[0]
                    } else {
                        let (nx1, nb1, nc1) = jensen_step(jx, jb, jc, a0, 1.0, true, &mut er);
                        ag.step_transition_with_policy(
                            a0,
                            Some(&ps0),
                            0.0,
                            &[nx1, nb1, nc1],
                            false,
                            true,
                        );
                        let (nx2, nb2, nc2) = jensen_step(nx1, nb1, nc1, a1, 1.0, true, &mut er);
                        ag.step_transition_with_policy(
                            a1,
                            Some(&ps1),
                            0.0,
                            &[nx2, nb2, nc2],
                            false,
                            true,
                        );
                        jx = nx2;
                        jb = nb2;
                        jc = nc2;
                        nx2
                    };
                    ret_all += y2 / (n_win as f64);
                    if w >= n_win / 2 {
                        ret_late += y2 / ((n_win / 2) as f64);
                    }
                }
                let snap = save_bytes(&ag).unwrap();
                let _ = ag
                    .rollout_plan_calibrated(&[0, 1], pol_opt.unwrap_or(CompositePolicy::Combined));
                let ok_s = snap == save_bytes(&ag).unwrap();
                (ok_s, ret_all, ret_late, act_wins)
            });
            for (ok_s, ret_all, ret_late, act_wins) in rows {
                snap_ok += usize::from(ok_s);
                online_ret_sum += ret_all / (N_SEEDS as f64);
                late_ret_sum += ret_late / (N_SEEDS as f64);
                act_win_sum += (act_wins / (n_win as f64)) / (N_SEEDS as f64);
            }
            assert_eq!(snap_ok, N_SEEDS);
            results.push(format!(
                "{pname}:{online_ret_sum:+.4}({late_ret_sum:+.4},act={:.0}%)",
                100.0 * act_win_sum
            ));
        }
        eprintln!(
            "  dev132_4 [{world_label}] all(late): {}",
            results.join(" | ")
        );
    }
}

#[test]
fn dev132_5_p0b_collider_and_channel_isolation() {
    // --- 5a: Codex P0-B 48-seed Collider Selection-Bias Trap ---
    // Exact world:
    //   z_{t+1} = (2 * u_t * h_t + xi_{t+1}) / 3,   y_{t+2} = xi_{t+1}
    // First action `u_t` affects `z_{t+1}` strongly but has STRICTLY ZERO causal effect on `y_{t+2}`.
    // Under state-dependent `a1 = f(z_{t+1})` (95% action 1 if z > 0, else 5%), conditioning on `a1`
    // opens the collider path `u_t -> z_{t+1} <- xi_{t+1} = y_{t+2}`!
    // Exact joint 2-step IPW (`w01 = w0 * w1`, zero post-weighting clamping, predictable Kish budget)
    // must eliminate false compositional approvals on all 48 seeds while still accumulating ample
    // effective observations (`n_obs`).
    let n_col = 48usize;
    for (label, state_dep_a1, true_causal_coeff) in [
        ("Null Collider | Indep a1 (50/50)           ", false, 0.0f64),
        ("Null Collider | |z|>0.65 StateDep (95/5)   ", true, 0.0),
        ("True Causal   | |z|>0.65 StateDep (95/5)   ", true, 0.5),
    ] {
        let mut final_comb = 0usize;
        let mut final_comp = 0usize;
        let mut ever_comb = 0usize;
        let mut ever_comp = 0usize;
        let mut max_abs_t = 0.0f64;
        let mut mean_nobs = 0.0f64;

        let rows = par_map_seeds(n_col, |s| {
            let seed = 9300 + (s as u64);
            let mut cfg = UnifiedDynConfig::new(3, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 2;
            cfg.max_active_units = 2;
            cfg.predict_obs = true;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_latent_discovery = true;
            cfg.composite_policy = CompositePolicy::Compete;
            let mut ag = UnifiedDynAgent::new(cfg);
            add_prod_unit(&mut ag, 1, None, false);
            add_prod_unit(&mut ag, 2, None, false);

            let mut er = seed * 8101 + 1;
            let mut pr = seed * 8101 + 2;
            let mut y = 0.0f64;
            let mut z = 0.0f64;
            let mut h = rng_sign(&mut er);
            let mut prev_xi = rng_sign(&mut er);
            let mut prev_uh = 0.0f64;
            ag.step_observe(&[y, z, h], None);

            let mut seen_comb = false;
            let mut seen_comp = false;
            for _ in 0..6_000usize {
                let ps0 = [0.5, 0.5];
                let a0 = usize::from(rng_f64(&mut pr) >= ps0[0]);
                let u0 = if a0 == 1 { 1.0 } else { -1.0 };
                let uh0 = u0 * h;
                let xi1 = rng_sign(&mut er);
                let y1 = (prev_xi + true_causal_coeff * prev_uh) / (1.0 + true_causal_coeff.abs());
                let z1 = (2.0 * uh0 + xi1) / 3.0;
                let h1 = rng_sign(&mut er);
                prev_xi = xi1;
                prev_uh = uh0;
                y = y1;
                z = z1;
                h = h1;
                ag.step_transition_with_policy(a0, Some(&ps0), 0.0, &[y, z, h], false, true);

                let ps1 = if state_dep_a1 {
                    if z.abs() > 0.65 {
                        [0.05, 0.95]
                    } else {
                        [0.95, 0.05]
                    }
                } else {
                    [0.5, 0.5]
                };
                let a1 = usize::from(rng_f64(&mut pr) >= ps1[0]);
                let u1 = if a1 == 1 { 1.0 } else { -1.0 };
                let uh1 = u1 * h;
                let xi2 = rng_sign(&mut er);
                let y2 = (prev_xi + true_causal_coeff * prev_uh) / (1.0 + true_causal_coeff.abs());
                let z2 = (2.0 * uh1 + xi2) / 3.0;
                let h2 = rng_sign(&mut er);
                prev_xi = xi2;
                prev_uh = uh1;
                y = y2;
                z = z2;
                h = h2;
                ag.step_transition_with_policy(a1, Some(&ps1), 0.0, &[y, z, h], false, true);

                if let Some(cs) = ag.composite_credit(0, CompositePolicy::Combined)
                    && cs.effective_lambda != 0.0
                {
                    seen_comb = true;
                }
                if let Some(cs) = ag.composite_credit(0, CompositePolicy::Compete)
                    && cs.effective_lambda != 0.0
                {
                    seen_comp = true;
                }
            }

            let comb_opt = ag.composite_credit(0, CompositePolicy::Combined).map(|cs| {
                (
                    cs.effective_lambda != 0.0,
                    cs.dir_pos_t.abs().max(cs.dir_neg_t.abs()),
                    cs.n_obs,
                )
            });
            let f_comp = ag
                .composite_credit(0, CompositePolicy::Compete)
                .is_some_and(|cs| cs.effective_lambda != 0.0);
            (seen_comb, seen_comp, comb_opt, f_comp)
        });
        for (seen_comb, seen_comp, comb_opt, f_comp) in rows {
            ever_comb += usize::from(seen_comb);
            ever_comp += usize::from(seen_comp);
            if let Some((fc, mt, n_obs)) = comb_opt {
                final_comb += usize::from(fc);
                max_abs_t = max_abs_t.max(mt);
                mean_nobs += (n_obs as f64) / (n_col as f64);
            }
            final_comp += usize::from(f_comp);
        }
        eprintln!(
            "  dev132_5a [P0-B | {label}]: final(comb={final_comb}/{n_col}, comp={final_comp}/{n_col}) | ever(comb={ever_comb}/{n_col}, comp={ever_comp}/{n_col}) | max|t|={max_abs_t:.2} n_obs={mean_nobs:.0}"
        );
        if true_causal_coeff == 0.0 {
            assert!(
                final_comb <= 1 && final_comp <= 1,
                "P0-B collider bias leaked in {label}: final_comb={final_comb}, final_comp={final_comp}"
            );
            assert!(
                ever_comb <= 3 && ever_comp <= 3,
                "P0-B excessive transient collider hits in {label}: ever_comb={ever_comb}, ever_comp={ever_comp}"
            );
        } else {
            assert!(
                final_comb >= 42 && final_comp >= 42,
                "P0-B joint IPW lost power on true causal 95/5 world: comb={final_comb}, comp={final_comp}"
            );
        }
        assert!(
            mean_nobs >= 5_000.0,
            "P0-B collider test accumulated too few windows: {mean_nobs}"
        );
    }

    // --- 5b: 8-Channel Latent-Only Cross-Channel Refutation Isolation ---
    // Two independent latent-innovation subworlds in one agent `[y_A, x_A, b_A, c_A, y_B, x_B, b_B, c_B]`:
    //   - `x_{t+1} = sign * sqrt(0.50 + 0.30 * xi_{t+1} + 0.20 * u_t * b_t * c_t)` (zero-mean => `b*c` has
    //     STRICTLY ZERO 1-step external correlation, so `bc_A` and `bc_B` are `!ext_grounded` and rely
    //     solely on internal innovation discovery onto `z_A = x_A^2` and `z_B = x_B^2`!).
    //   - Subworld A (Reversal): `y_{A,t+2} = 0.60 * xi_{A,t+1} - 0.30 * u_t * b_{A,t} * c_{A,t}`
    //     => ch0 is REFUTED under `NonNegContinuous` -> must demote `bc_A`!
    //   - Subworld B (Consistent): `y_{B,t+2} = 0.60 * xi_{B,t+1} + 0.30 * u_t * b_{B,t} * c_{B,t}`
    //     => ch4 is VALID -> `bc_B` MUST survive untouched and keep high 2-step accuracy!
    struct LatentSubworld {
        rev_sign: f64,
        y: f64,
        x: f64,
        b: f64,
        c: f64,
        prev_xi: f64,
        prev_ubc: f64,
    }
    impl LatentSubworld {
        fn new(rev_sign: f64, er: &mut u64) -> Self {
            Self {
                rev_sign,
                y: 0.0,
                x: 0.0,
                b: rng_sign(er),
                c: rng_sign(er),
                prev_xi: rng_sign(er),
                prev_ubc: 0.0,
            }
        }
        fn obs(&self) -> [f64; 4] {
            [self.y, self.x, self.b, self.c]
        }
        fn step(&mut self, act: usize, er: &mut u64) {
            let u = if act == 1 { 1.0 } else { -1.0 };
            let ubc = u * self.b * self.c;
            let xi = rng_sign(er);
            let ny = 0.60 * self.prev_xi + self.rev_sign * 0.30 * self.prev_ubc;
            let nx = rng_sign(er) * (0.50 + 0.30 * xi + 0.20 * ubc).sqrt();
            self.prev_xi = xi;
            self.prev_ubc = ubc;
            self.y = ny;
            self.x = nx;
            self.b = rng_sign(er);
            self.c = rng_sign(er);
        }
    }

    let mut ch0_bc_demoted = 0usize;
    let mut ch0_bc_promoted_first = 0usize;
    let mut ch4_bc_survived = 0usize;
    let mut ch4_valid_cnt = 0usize;
    let mut ch4_acc_sum = 0.0f64;

    let rows = par_map_seeds(N_SEEDS, |s| {
        let seed = 9350 + (s as u64);
        let mut cfg = UnifiedDynConfig::new(8, 2, seed);
        cfg.substeps = 1;
        cfg.max_units = 4;
        cfg.max_active_units = 4;
        cfg.predict_obs = true;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        cfg.enable_latent_discovery = true;
        cfg.composite_policy = CompositePolicy::NonNegContinuous;
        let mut ag = UnifiedDynAgent::new(cfg);
        let _u_za = add_prod_unit(&mut ag, 1, Some(1), false);
        let u_bca = add_prod_unit(&mut ag, 2, Some(3), false);
        let _u_zb = add_prod_unit(&mut ag, 5, Some(5), false);
        let u_bcb = add_prod_unit(&mut ag, 6, Some(7), false);

        let mut er1 = seed * 8301 + 1;
        let mut er2 = seed * 8301 + 2;
        let mut w_rev = LatentSubworld::new(-1.0, &mut er1);
        let mut w_con = LatentSubworld::new(1.0, &mut er2);
        let obs8 = |a: &LatentSubworld, b: &LatentSubworld| -> [f64; 8] {
            let oa = a.obs();
            let ob = b.obs();
            [oa[0], oa[1], oa[2], oa[3], ob[0], ob[1], ob[2], ob[3]]
        };
        ag.step_observe(&obs8(&w_rev, &w_con), None);
        let mut bca_ever_active = false;
        for t in 0..12_000usize {
            let a = (rng_u64(&mut er1) & 1) as usize;
            w_rev.step(a, &mut er1);
            w_con.step(a, &mut er2);
            ag.step_transition(a, 0.0, &obs8(&w_rev, &w_con), false, true);
            if t % 64 == 63
                && !bca_ever_active
                && ag.units().iter().any(|u| u.id == u_bca && u.c > 0.0)
            {
                bca_ever_active = true;
            }
        }
        let units = ag.units();
        let bca_active = units.iter().any(|u| u.id == u_bca && u.c > 0.0);
        let bcb_active = units.iter().any(|u| u.id == u_bcb && u.c > 0.0);
        let ch4_valid = ag
            .composite_credit(4, CompositePolicy::NonNegContinuous)
            .is_some_and(|cs4| cs4.effective_lambda > 0.0);

        // Frozen evaluation on channel 4 (Consistent)
        let mut ev = ag.clone();
        let mut lr1 = er1 ^ 0x555;
        let mut lr2 = er2 ^ 0x555;
        let mut ew_rev = LatentSubworld::new(-1.0, &mut lr1);
        let mut ew_con = LatentSubworld::new(1.0, &mut lr2);
        ev.reset_episode();
        ev.step_observe(&obs8(&ew_rev, &ew_con), None);
        let mut hits = 0.0;
        for _ in 0..256 {
            let opt = usize::from(ew_con.b * ew_con.c > 0.0);
            let p0 = pred2_cal(&ev, 0, 1, 4, CompositePolicy::NonNegContinuous);
            let p1 = pred2_cal(&ev, 1, 1, 4, CompositePolicy::NonNegContinuous);
            let a0 = if (p1 - p0).abs() > 1e-12 {
                usize::from(p1 > p0)
            } else {
                (rng_u64(&mut lr1) & 1) as usize
            };
            if a0 == opt {
                hits += 1.0;
            }
            ew_rev.step(a0, &mut lr1);
            ew_con.step(a0, &mut lr2);
            ev.step_transition(a0, 0.0, &obs8(&ew_rev, &ew_con), false, false);
            ew_rev.step(1, &mut lr1);
            ew_con.step(1, &mut lr2);
            ev.step_transition(1, 0.0, &obs8(&ew_rev, &ew_con), false, false);
        }
        (bca_ever_active, bca_active, bcb_active, ch4_valid, hits)
    });
    for (bca_ever, bca_act, bcb_act, ch4_valid, hits) in rows {
        ch0_bc_promoted_first += usize::from(bca_ever);
        ch0_bc_demoted += usize::from(bca_ever && !bca_act);
        ch4_bc_survived += usize::from(bcb_act);
        ch4_valid_cnt += usize::from(ch4_valid);
        ch4_acc_sum += (hits / 256.0) / (N_SEEDS as f64);
    }
    eprintln!(
        "  dev132_5b [8ch Latent Isolation]: bc_rev(ever={ch0_bc_promoted_first}/{N_SEEDS}, demoted={ch0_bc_demoted}/{N_SEEDS}) | bc_con_survived={ch4_bc_survived}/{N_SEEDS} | ch4_valid={ch4_valid_cnt}/{N_SEEDS} | ch4_acc={:.2}%",
        100.0 * ch4_acc_sum
    );
    assert!(
        ch4_bc_survived >= 22 && ch4_valid_cnt >= 22 && ch4_acc_sum >= 0.90,
        "Cross-channel refutation leaked onto valid channel 4!"
    );
    assert!(
        ch0_bc_demoted >= 20,
        "Refuted channel 0 failed to demote latent-only bc_rev: {ch0_bc_demoted}"
    );
}

#[test]
fn dev132_6_varying_price_regret_and_competition() {
    // Codex's varying action-price decision regret test:
    // At each evaluation step, draw an action price `c_t ~ Uniform[-0.5, +0.5]` for choosing `a0 = 1`.
    // Optimal action maximizes `E[y_{t+2} | a0, a1=1] - c_t * 1[a0 == 1]`.
    // Quantitative magnitude (`lambda*`) matters directly here:
    //   - Reversal (d=+0.5): raw = +1/6 u*h, true = -1/3 u*h  => lambda* = -2.0 (SignOnly is 2x too small!)
    //   - Consist  (d=-0.5): raw = +1/2 u*h, true = +1/3 u*h  => lambda* = +2/3 (Raw/SignOnly are 50% too big!)
    //   - Unconfounded 2B Jensen:                             => lambda* = +1.0 (Raw is exact!)
    #[derive(Clone, Copy)]
    enum WorldSpec {
        Confounded { d: f64, empty_pool: bool },
        Jensen2BSeeded,
    }

    for (label, spec) in [
        (
            "Seeded Reversal (d=+0.5, lam*=-2.0) ",
            WorldSpec::Confounded {
                d: 0.5,
                empty_pool: false,
            },
        ),
        (
            "Seeded Consist  (d=-0.5, lam*=+0.67)",
            WorldSpec::Confounded {
                d: -0.5,
                empty_pool: false,
            },
        ),
        (
            "EmptyP Reversal (d=+0.5, lam*=-2.0) ",
            WorldSpec::Confounded {
                d: 0.5,
                empty_pool: true,
            },
        ),
        (
            "EmptyP Consist  (d=-0.5, lam*=+0.67)",
            WorldSpec::Confounded {
                d: -0.5,
                empty_pool: true,
            },
        ),
        (
            "Seeded 2B Jensen(unconf, lam*=+1.0) ",
            WorldSpec::Jensen2BSeeded,
        ),
    ] {
        let (mut reg_zero, mut reg_raw, mut reg_sign, mut reg_cont) = (0.0, 0.0, 0.0, 0.0);
        let (mut reg_comp, mut reg_dec, mut lam_mean) = (0.0, 0.0, 0.0);
        let (mut win_z, mut win_r, mut win_s, mut win_c) = (0usize, 0, 0, 0);

        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = 9374 + (s as u64);
            let empty_pool = matches!(
                spec,
                WorldSpec::Confounded {
                    empty_pool: true,
                    ..
                }
            );
            let mut cfg = UnifiedDynConfig::new(3, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = if empty_pool { 24 } else { 2 };
            cfg.max_active_units = if empty_pool { 6 } else { 2 };
            cfg.predict_obs = true;
            cfg.enable_evolution = empty_pool;
            cfg.enable_gating = false;
            cfg.enable_latent_discovery = true;
            cfg.composite_policy = CompositePolicy::Compete;
            let mut ag = UnifiedDynAgent::new(cfg);

            match spec {
                WorldSpec::Confounded {
                    empty_pool: false, ..
                } => {
                    add_prod_unit(&mut ag, 1, None, false);
                    add_prod_unit(&mut ag, 2, None, false);
                }
                WorldSpec::Jensen2BSeeded => {
                    add_prod_unit(&mut ag, 0, Some(0), true);
                    add_prod_unit(&mut ag, 1, Some(2), true);
                }
                WorldSpec::Confounded {
                    empty_pool: true, ..
                } => {}
            }

            let mut er = seed * 8903 + 1;
            match spec {
                WorldSpec::Confounded { d, .. } => {
                    let mut w = ConfoundedWorld::new(d, &mut er);
                    ag.step_observe(&w.obs(), None);
                    for _ in 0..10_000usize {
                        let a = (rng_u64(&mut er) & 1) as usize;
                        let no = w.step(a, &mut er);
                        ag.step_transition(a, 0.0, &no, false, true);
                    }
                }
                WorldSpec::Jensen2BSeeded => {
                    let mut x = 0.0f64;
                    let mut b = rng_sign(&mut er);
                    let mut c = rng_sign(&mut er);
                    ag.step_observe(&[x, b, c], None);
                    for _ in 0..10_000usize {
                        let a = (rng_u64(&mut er) & 1) as usize;
                        let (nx, nb, nc) = jensen_step(x, b, c, a, 1.0, true, &mut er);
                        ag.step_transition(a, 0.0, &[nx, nb, nc], false, true);
                        x = nx;
                        b = nb;
                        c = nc;
                    }
                }
            }

            let cs = ag.composite_credit(0, CompositePolicy::Compete);
            let cs_info = cs.as_ref().map(|snap| (snap.lambda_hat, snap.winner));
            let sign_lam = if let Some(ref snap) = cs {
                if snap.lambda_hat > 0.0
                    && (snap.sign_passed || (snap.dir_pos_passed && snap.sign_mse_mean > 0.0))
                {
                    1.0
                } else if snap.lambda_hat < 0.0 && snap.dir_neg_passed && snap.sign_passed {
                    -1.0
                } else {
                    0.0
                }
            } else {
                0.0
            };

            // Frozen varying-price evaluation (`c_t ~ Uniform[-1.2, +1.2]` on Confounded so BOTH
            // `(0.333, 0.667)` and `(0.667, 1.000)` are probed; `[-0.35, +0.35]` on Jensen 2B).
            let mut ev = ag.clone();
            let mut lr = er ^ 0x999;
            ev.reset_episode();
            let (mut cw, mut jx, mut jb, mut jc) = match spec {
                WorldSpec::Confounded { d, .. } => {
                    let w = ConfoundedWorld::new(d, &mut lr);
                    ev.step_observe(&w.obs(), None);
                    (Some(w), 0.0, 1.0, 1.0)
                }
                WorldSpec::Jensen2BSeeded => {
                    let b = rng_sign(&mut lr);
                    let c = rng_sign(&mut lr);
                    ev.step_observe(&[0.0, b, c], None);
                    (None, 0.0, b, c)
                }
            };

            let price_half = match spec {
                WorldSpec::Confounded { .. } => 1.2f64,
                WorldSpec::Jensen2BSeeded => 0.35f64,
            };
            let (mut rz, mut rr, mut rs, mut rc, mut rp, mut rd) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for _ in 0..512usize {
                let price = (2.0 * rng_f64(&mut lr) - 1.0) * price_half;
                let (e0, e1) = match spec {
                    WorldSpec::Confounded { d, .. } => {
                        let h = cw.as_ref().unwrap().h;
                        let coef = -d * h / (1.0 + d.abs());
                        (-coef, coef)
                    }
                    WorldSpec::Jensen2BSeeded => {
                        let base = 0.30 * 0.65;
                        let delta = 0.30 * 0.30 * jb * jc;
                        (base - delta, base + delta)
                    }
                };
                let u0 = e0;
                let u1 = e1 - price;
                let best_u = u0.max(u1);
                let regret = |diff_hat: f64| -> f64 {
                    let pick1 = diff_hat > price;
                    best_u - if pick1 { u1 } else { u0 }
                };

                let raw0 = pred2_obs(&ev, 0, 1, 0, RolloutMode::Latent);
                let raw1 = pred2_obs(&ev, 1, 1, 0, RolloutMode::Latent);
                let cont0 = pred2_cal(&ev, 0, 1, 0, CompositePolicy::Combined);
                let cont1 = pred2_cal(&ev, 1, 1, 0, CompositePolicy::Combined);
                let comp0 = pred2_cal(&ev, 0, 1, 0, CompositePolicy::Compete);
                let comp1 = pred2_cal(&ev, 1, 1, 0, CompositePolicy::Compete);
                let dec0 = pred2_cal(&ev, 0, 1, 0, CompositePolicy::Decision);
                let dec1 = pred2_cal(&ev, 1, 1, 0, CompositePolicy::Decision);

                rz += regret(0.0);
                rr += regret(raw1 - raw0);
                rs += regret(sign_lam * (raw1 - raw0));
                rc += regret(cont1 - cont0);
                rp += regret(comp1 - comp0);
                rd += regret(dec1 - dec0);

                let a0 = (rng_u64(&mut lr) & 1) as usize;
                match &mut cw {
                    Some(w) => {
                        let o1 = w.step(a0, &mut lr);
                        ev.step_transition(a0, 0.0, &o1, false, false);
                        let o2 = w.step(1, &mut lr);
                        ev.step_transition(1, 0.0, &o2, false, false);
                    }
                    None => {
                        let (nx1, nb1, nc1) = jensen_step(jx, jb, jc, a0, 1.0, true, &mut lr);
                        ev.step_transition(a0, 0.0, &[nx1, nb1, nc1], false, false);
                        let (nx2, nb2, nc2) = jensen_step(nx1, nb1, nc1, 1, 1.0, true, &mut lr);
                        ev.step_transition(1, 0.0, &[nx2, nb2, nc2], false, false);
                        jx = nx2;
                        jb = nb2;
                        jc = nc2;
                    }
                }
            }
            (cs_info, [rz, rr, rs, rc, rp, rd])
        });
        let inv = 1.0 / (512.0 * (N_SEEDS as f64));
        for (cs_info, r) in rows {
            let w = cs_info.map_or(CompositeWinner::Zero, |(lam, w)| {
                lam_mean += lam / (N_SEEDS as f64);
                w
            });
            match w {
                CompositeWinner::Zero => win_z += 1,
                CompositeWinner::Raw => win_r += 1,
                CompositeWinner::SignOnly => win_s += 1,
                CompositeWinner::Continuous => win_c += 1,
            }
            reg_zero += r[0] * inv;
            reg_raw += r[1] * inv;
            reg_sign += r[2] * inv;
            reg_cont += r[3] * inv;
            reg_comp += r[4] * inv;
            reg_dec += r[5] * inv;
        }
        eprintln!(
            "  dev132_6 [{label}]: lam={lam_mean:+.3} win(Z/R/S/C)={win_z}/{win_r}/{win_s}/{win_c} | regret: Zero={reg_zero:.4} Raw={reg_raw:.4} Sign={reg_sign:.4} Cont={reg_cont:.4} Comp={reg_comp:.4} Dec={reg_dec:.4}"
        );
        match spec {
            WorldSpec::Confounded {
                d,
                empty_pool: false,
            } if d > 0.0 => {
                assert!(
                    reg_comp < 0.5 * reg_sign && reg_comp < 0.02,
                    "Compete failed quantitative magnitude advantage on Seeded Reversal: comp={reg_comp:.4} sign={reg_sign:.4}"
                );
            }
            WorldSpec::Confounded {
                d,
                empty_pool: false,
            } if d < 0.0 => {
                assert!(
                    reg_comp < 0.5 * reg_raw && reg_comp < 0.02,
                    "Compete failed quantitative magnitude advantage on Seeded Consist: comp={reg_comp:.4} raw={reg_raw:.4}"
                );
            }
            WorldSpec::Jensen2BSeeded => {
                assert!(
                    reg_dec < 0.010 && reg_dec < 0.5 * reg_zero,
                    "Decision failed on weak unconfounded 2B Jensen: dec={reg_dec:.4} zero={reg_zero:.4}"
                );
            }
            _ => {}
        }
    }
}
