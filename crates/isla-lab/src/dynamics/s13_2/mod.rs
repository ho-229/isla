//! Stage 13.2 Confirmatory Suite: Latent State Transitions, Origin-Frozen Rollout Arbitration,
//! Interval Compositional Credit `G(lambda) = 2*lambda*A - lambda^2*B`, & Epistemic vs. Rational
//! Action Separation (`R132-1`..`R132-4`, 24 strictly unseen seeds `31400..=31423`).
//!
//! Strictly implements `docs/SPEC-STAGE13.2.md`.

mod credit;

use super::{par_map_seeds, rng_f64, rng_sign, rng_u64};
use isla_core::{
    CompositePolicy, CompositeWinner, RolloutMode, SignedSrc, Src, UnifiedDynAgent,
    UnifiedDynConfig, save_bytes,
};

pub(super) const N_SEEDS: usize = 24;
pub(super) const BASE_SEED: u64 = 31_400;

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
        (0..self.d).map(|i| self.w[i] * x[i]).sum()
    }

    fn update(&mut self, x: &[f64], y: f64) {
        let d = self.d;
        let mut px = vec![0.0; d];
        for i in 0..d {
            px[i] = (0..d).map(|j| self.p[i * d + j] * x[j]).sum();
        }
        let denom: f64 = self.lam + (0..d).map(|i| x[i] * px[i]).sum::<f64>();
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

pub(super) fn add_obs_unit(
    ag: &mut UnifiedDynAgent,
    obs_j: usize,
    obs_k: Option<usize>,
    fixed: bool,
) -> u64 {
    let k = obs_k.map_or(SignedSrc::ONE, |idx| SignedSrc::new(Src::Obs(idx), false));
    ag.add_unit(
        SignedSrc::new(Src::Obs(obs_j), false),
        k,
        SignedSrc::ONE,
        1.0,
        fixed,
    )
}

pub(super) fn pred2_obs(
    ag: &UnifiedDynAgent,
    a0: usize,
    a1: usize,
    ch: usize,
    mode: RolloutMode,
) -> f64 {
    ag.rollout_plan_mode(&[a0, a1], mode)[1]
        .pred_obs
        .as_ref()
        .unwrap()[ch]
}

pub(super) fn pred2_cal(
    ag: &UnifiedDynAgent,
    a0: usize,
    a1: usize,
    ch: usize,
    pol: CompositePolicy,
) -> f64 {
    ag.rollout_plan_calibrated(&[a0, a1], pol)[1]
        .pred_obs
        .as_ref()
        .unwrap()[ch]
}

pub(super) fn jensen_step(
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

pub(super) struct ConfoundedWorld {
    d: f64,
    y: f64,
    z: f64,
    pub(super) h: f64,
    prev_xi: f64,
    prev_uh: f64,
}

impl ConfoundedWorld {
    pub(super) fn new(d: f64, er: &mut u64) -> Self {
        Self {
            d,
            y: 0.0,
            z: 0.0,
            h: rng_sign(er),
            prev_xi: rng_sign(er),
            prev_uh: 0.0,
        }
    }

    pub(super) fn obs(&self) -> [f64; 3] {
        [self.y, self.z, self.h]
    }

    pub(super) fn step(&mut self, act: usize, er: &mut u64) -> [f64; 3] {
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

fn run_r132_1(max_cons: &mut f64) -> bool {
    let mut ok = true;
    println!(
        "--- R132-1: Compositional Generalization, Origin-Frozen Arbiter, & Weak Discovery ---"
    );

    // 1a: World 2B Unseen Action-Pair Holdout (all 4 rotated pairs vs Dir4/DirAdd/DirBilin/Sparse55)
    let act_u = |a: usize| if a == 1 { 1.0 } else { -1.0 };
    let feat_add = |z: f64, bc: f64, a0: usize, a1: usize| -> [f64; 9] {
        let (u0, u1) = (act_u(a0), act_u(a1));
        [1.0, u0, u1, z, bc, u0 * z, u1 * z, u0 * bc, u1 * bc]
    };
    let feat_bilin = |z: f64, bc: f64, a0: usize, a1: usize| -> [f64; 11] {
        let (u0, u1) = (act_u(a0), act_u(a1));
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
        let (mut rmse_sp55, mut rmse_lat) = (0.0, 0.0);
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + (s as u64);
            let pol = if s % 2 == 0 { 1.0 } else { -1.0 };
            let mut cfg = UnifiedDynConfig::new(3, 2, seed);
            cfg.substeps = 1;
            cfg.predict_obs = true;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u_z = add_obs_unit(&mut ag, 0, Some(0), true);
            let u_bc = add_obs_unit(&mut ag, 1, Some(2), true);
            let mut d4: Vec<DirectRls> = (0..4).map(|_| DirectRls::new(3, 0.04, 0.9992)).collect();
            let mut d_add = DirectRls::new(9, 0.04, 0.9992);
            let mut d_bil = DirectRls::new(11, 0.04, 0.9992);
            let mut d_sp55: Vec<DirectRls> = (0..pairs55.len())
                .map(|_| DirectRls::new(2, 0.04, 0.9992))
                .collect();
            let mut sp55_err = vec![0.0f64; pairs55.len()];

            let mut er = seed * 3109 + (h0 as u64) * 17 + (h1 as u64) * 31 + 1;
            let (mut x, mut b, mut c) = (0.0f64, rng_sign(&mut er), rng_sign(&mut er));
            ag.step_observe(&[x, b, c], None);
            let mut prev_a: Option<usize> = None;
            let mut prev_feat: Option<(f64, f64, usize)> = None;

            for t in 0..4_096usize {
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
                    d4[a0 * 2 + a].update(&[1.0, pz, pbc], nx);
                    d_add.update(&feat_add(pz, pbc, a0, a), nx);
                    let fb = feat_bilin(pz, pbc, a0, a);
                    d_bil.update(&fb, nx);
                    for (m, &(fi, fj)) in pairs55.iter().enumerate() {
                        let sub = [fb[fi], fb[fj]];
                        sp55_err[m] += (nx - d_sp55[m].predict(&sub)).powi(2);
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
            let cons = ag.conservation_error();
            let best_sp = sp55_err
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(i, _)| i);
            let (sp_i, sp_j) = pairs55[best_sp];
            let mut ev = ag.clone();
            let (mut ho, mut hd4, mut ha, mut hb, mut hsp, mut hl) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            let (mut sq_sp, mut sq_lat) = (0.0, 0.0);
            let u1 = act_u(h1);
            for _ in 0..256 {
                let z_now = ev.unit_state(u_z).unwrap_or(0.0);
                let bc_now = ev.unit_state(u_bc).unwrap_or(0.0);
                let true_e =
                    |a0: usize| -> f64 { 0.30 * u1 * (0.65 + 0.30 * pol * act_u(a0) * b * c) };
                let (e0, e1) = (true_e(0), true_e(1));
                let opt_a = usize::from(e1 > e0);
                if usize::from(
                    pred2_obs(&ev, 1, h1, 0, RolloutMode::ObsFed)
                        > pred2_obs(&ev, 0, h1, 0, RolloutMode::ObsFed),
                ) == opt_a
                {
                    ho += 1.0;
                }
                if usize::from(
                    d4[2 + h1].predict(&[1.0, z_now, bc_now])
                        > d4[h1].predict(&[1.0, z_now, bc_now]),
                ) == opt_a
                {
                    hd4 += 1.0;
                }
                if usize::from(
                    d_add.predict(&feat_add(z_now, bc_now, 1, h1))
                        > d_add.predict(&feat_add(z_now, bc_now, 0, h1)),
                ) == opt_a
                {
                    ha += 1.0;
                }
                let fb0 = feat_bilin(z_now, bc_now, 0, h1);
                let fb1 = feat_bilin(z_now, bc_now, 1, h1);
                if usize::from(d_bil.predict(&fb1) > d_bil.predict(&fb0)) == opt_a {
                    hb += 1.0;
                }
                let ps_0 = d_sp55[best_sp].predict(&[fb0[sp_i], fb0[sp_j]]);
                let ps_1 = d_sp55[best_sp].predict(&[fb1[sp_i], fb1[sp_j]]);
                if usize::from(ps_1 > ps_0) == opt_a {
                    hsp += 1.0;
                }
                sq_sp += (if h0 == 0 { ps_0 - e0 } else { ps_1 - e1 }).powi(2);

                let pl0 = pred2_obs(&ev, 0, h1, 0, RolloutMode::Latent);
                let pl1 = pred2_obs(&ev, 1, h1, 0, RolloutMode::Latent);
                if usize::from(pl1 > pl0) == opt_a {
                    hl += 1.0;
                }
                sq_lat += (if h0 == 0 { pl0 - e0 } else { pl1 - e1 }).powi(2);

                let ar = (rng_u64(&mut er) & 1) as usize;
                let (nx, nb, nc) = jensen_step(x, b, c, ar, pol, true, &mut er);
                ev.step_transition(ar, 0.0, &[nx, nb, nc], false, false);
                x = nx;
                b = nb;
                c = nc;
            }
            (
                cons,
                [
                    ho,
                    hd4,
                    ha,
                    hb,
                    hsp,
                    hl,
                    (sq_sp / 256.0).sqrt(),
                    (sq_lat / 256.0).sqrt(),
                ],
            )
        });
        let inv = 1.0 / (256.0 * (N_SEEDS as f64));
        for (cons, m) in rows {
            *max_cons = max_cons.max(cons);
            hit_obs += m[0] * inv;
            hit_d4 += m[1] * inv;
            hit_add += m[2] * inv;
            hit_bil += m[3] * inv;
            hit_sp55 += m[4] * inv;
            hit_lat += m[5] * inv;
            rmse_sp55 += m[6] / (N_SEEDS as f64);
            rmse_lat += m[7] / (N_SEEDS as f64);
        }
        println!(
            "  1a [Holdout ({h0},{h1})]: ObsFed={:.2}% | Dir4={:.2}% | DirAdd={:.2}% | DirBilin={:.2}% | Sparse55={:.2}%(rmse={rmse_sp55:.4}) | Latent={:.2}%(rmse={rmse_lat:.4})",
            100.0 * hit_obs,
            100.0 * hit_d4,
            100.0 * hit_add,
            100.0 * hit_bil,
            100.0 * hit_sp55,
            100.0 * hit_lat
        );
        ok &= hit_lat >= 0.99 && hit_d4 <= 0.60 && hit_add <= 0.60;
    }

    // 1b: Origin-Frozen `RolloutMode::Auto` Arbiter (6 Linear + Nonlinear + Pos-Only MPC)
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
    let (mut tot_of_gt, mut tot_lat_gt, mut tot_auto_gt) = (0usize, 0usize, 0usize);
    let (mut worst_of, mut worst_lat, mut worst_auto) = (0.0f64, 0.0f64, 0.0f64);
    for (label, enc, obs_dim) in [
        ("1x [-1,1]      ", Enc::Scale(1.0), 2usize),
        ("0.1x [-0.1,0.1]", Enc::Scale(0.1), 2),
        ("[0, 1] shifted ", Enc::Shift01, 2),
        ("[+4,+5] shifted", Enc::Shift45, 2),
        ("45-deg rot (+1)", Enc::Rot45, 2),
        ("1x + 4 distract", Enc::Dist4, 6),
    ] {
        let (mut r_of, mut r_lat, mut r_auto) = (Vec::new(), Vec::new(), Vec::new());
        let mut lat_picked = 0usize;
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + (s as u64);
            let mut cfg = UnifiedDynConfig::new(obs_dim, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 6;
            cfg.predict_obs = true;
            cfg.enable_gating = false;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed * 2011 + 1;
            let mut dr = seed * 2011 + 99;
            let (mut p, mut v) = (0.0f64, 0.0f64);
            ag.step_observe(&encode(enc, p, v, &mut dr), None);
            for _ in 0..8_192 {
                let a = (rng_u64(&mut er) & 1) as usize;
                let u = if a == 1 { 1.0 } else { -1.0 };
                v = 0.8 * v + 0.2 * u;
                p = 0.7 * p + 0.3 * v;
                ag.step_transition(a, 0.0, &encode(enc, p, v, &mut dr), false, true);
            }
            let cons = ag.conservation_error();
            let pref_lat = ag.stats().prefer_latent_rollout;
            let mut eval_ag = ag.clone();
            let (mut sq_of, mut sq_lat, mut sq_auto) = (0.0, 0.0, 0.0);
            for _ in 0..64 {
                let mut plan = [0usize; 16];
                for a in &mut plan {
                    *a = (rng_u64(&mut er) & 1) as usize;
                }
                let st_of = eval_ag.rollout_plan_mode(&plan, RolloutMode::ObsFed);
                let st_lat = eval_ag.rollout_plan_mode(&plan, RolloutMode::Latent);
                let st_au = eval_ag.rollout_plan_mode(&plan, RolloutMode::Auto);
                let (mut tp, mut tv) = (p, v);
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
            (
                cons,
                pref_lat,
                (sq_of / den).sqrt(),
                (sq_lat / den).sqrt(),
                (sq_auto / den).sqrt(),
            )
        });
        for (cons, pref_lat, vof, vlat, vauto) in rows {
            *max_cons = max_cons.max(cons);
            if pref_lat {
                lat_picked += 1;
            }
            r_of.push(vof);
            r_lat.push(vlat);
            r_auto.push(vauto);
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
        println!(
            "  1b [{label}]: ObsFed(max={:.4},>0.1:{gof}) | Latent(max={:.4},>0.1:{glat}) | Auto(max={:.4},>0.1:{gauto},lat={lat_picked}/{N_SEEDS})",
            r_of[N_SEEDS - 1],
            r_lat[N_SEEDS - 1],
            r_auto[N_SEEDS - 1]
        );
    }
    println!(
        "  1b [ALL 144 LINEAR]: ObsFed(>0.1:{tot_of_gt}/144,max={worst_of:.4}) | Latent(>0.1:{tot_lat_gt}/144,max={worst_lat:.4}) | Auto(>0.1:{tot_auto_gt}/144,max={worst_auto:.4})"
    );
    ok &= tot_auto_gt <= 1 && worst_auto <= 0.10;

    // Nonlinear 8-step map
    let (mut nl_of, mut nl_lat, mut nl_auto, mut nl_chose_of) = (0.0, 0.0, 0.0, 0usize);
    let rows_nl = par_map_seeds(N_SEEDS, |s| {
        let seed = BASE_SEED + (s as u64);
        let mut cfg = UnifiedDynConfig::new(1, 2, seed);
        cfg.substeps = 1;
        cfg.predict_obs = true;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        add_obs_unit(&mut ag, 0, Some(0), true);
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
            p = (0.75 * p * p - 0.35 + 0.35 * if a0 == 1 { 1.0 } else { -1.0 }).clamp(-1.0, 1.0);
            ev.step_transition(a0, 0.0, &[p], false, false);
        }
        (
            chose_of,
            (so / 512.0).sqrt(),
            (sl / 512.0).sqrt(),
            (sa / 512.0).sqrt(),
        )
    });
    for (chose_of, ro, rl, ra) in rows_nl {
        if chose_of {
            nl_chose_of += 1;
        }
        nl_of += ro / (N_SEEDS as f64);
        nl_lat += rl / (N_SEEDS as f64);
        nl_auto += ra / (N_SEEDS as f64);
    }
    println!(
        "  1b [Det Nonlin 8s ]: ObsFed={nl_of:.5} | Latent={nl_lat:.5} | Auto={nl_auto:.5} (ObsFed={nl_chose_of}/{N_SEEDS})"
    );
    ok &= nl_chose_of >= 22 && nl_auto <= 0.002;

    // Position-only closed-loop MPC (`H = 6`)
    let phys_step = |p: f64, v: f64, a: usize| -> (f64, f64) {
        let nv = 0.92 * v + 0.08 * if a == 1 { 1.0 } else { -1.0 };
        (0.98 * p + 0.30 * nv, nv)
    };
    let mpc_mode = |ag: &UnifiedDynAgent, goal: f64, mode: RolloutMode| -> usize {
        let (mut best_a0, mut best_cost) = (0usize, f64::INFINITY);
        for mask in 0..(1usize << 6) {
            let mut rv = ag.start_rollout_mode(mode);
            let mut cost = 0.0;
            for k in 0..6 {
                let st = rv.step((mask >> k) & 1);
                cost += (st.pred_obs.as_ref().map_or(0.0, |v| v[0]) - goal).powi(2);
            }
            if cost < best_cost {
                best_cost = cost;
                best_a0 = mask & 1;
            }
        }
        best_a0
    };
    let (mut mpc_of, mut mpc_lat, mut mpc_au, mut mpc_lat_cnt) = (0.0, 0.0, 0.0, 0usize);
    let rows_mpc = par_map_seeds(N_SEEDS, |s| {
        let seed = BASE_SEED + (s as u64);
        let mut cfg = UnifiedDynConfig::new(1, 2, seed);
        cfg.substeps = 2;
        cfg.max_units = 24;
        cfg.max_active_units = 6;
        cfg.predict_obs = true;
        cfg.enable_gating = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut er = seed * 4019 + 1;
        let (mut p, mut v) = (0.0f64, 0.0f64);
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
        let cons = ag.conservation_error();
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
            cons,
            pref_lat,
            run_cl(RolloutMode::ObsFed),
            run_cl(RolloutMode::Latent),
            run_cl(RolloutMode::Auto),
        )
    });
    for (cons, pref_lat, vof, vlat, vau) in rows_mpc {
        *max_cons = max_cons.max(cons);
        if pref_lat {
            mpc_lat_cnt += 1;
        }
        mpc_of += vof / (N_SEEDS as f64);
        mpc_lat += vlat / (N_SEEDS as f64);
        mpc_au += vau / (N_SEEDS as f64);
    }
    println!(
        "  1b [PosOnly MPC 6 ]: ObsFed={mpc_of:.4} | Latent={mpc_lat:.4} | Auto={mpc_au:.4} (lat={mpc_lat_cnt}/{N_SEEDS})"
    );
    ok &= mpc_au <= 0.048;

    // 1c: Empty-Pool Weak-Relation Discovery (World 2B `+1` Full vs `NoLD` ablation)
    let is_z = |j: SignedSrc, k: SignedSrc, l: SignedSrc| {
        j.src == Src::Obs(0) && k.src == Src::Obs(0) && l == SignedSrc::ONE
    };
    let is_bc = |j: SignedSrc, k: SignedSrc, l: SignedSrc| {
        l == SignedSrc::ONE
            && ((j.src == Src::Obs(1) && k.src == Src::Obs(2))
                || (j.src == Src::Obs(2) && k.src == Src::Obs(1)))
    };
    for (label, latent_disc) in [
        ("2B EmptyPool [Full]", true),
        ("2B EmptyPool [NoLD]", false),
    ] {
        let (mut z_cnt, mut bc_cnt, mut acc_raw, mut acc_dec) = (0usize, 0usize, 0.0, 0.0);
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + (s as u64);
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
            let (mut x, mut b, mut c) = (0.0f64, rng_sign(&mut er), rng_sign(&mut er));
            ag.step_observe(&[x, b, c], None);
            for _ in 0..12_000usize {
                let a = (rng_u64(&mut er) & 1) as usize;
                let (nx, nb, nc) = jensen_step(x, b, c, a, 1.0, true, &mut er);
                ag.step_transition(a, 0.0, &[nx, nb, nc], false, true);
                x = nx;
                b = nb;
                c = nc;
            }
            let cons = ag.conservation_error();
            let units = ag.units();
            let has_z = units
                .iter()
                .any(|u| u.c > 0.0 && u.ext_grounded && is_z(u.j, u.k, u.l));
            let has_bc = units.iter().any(|u| u.c > 0.0 && is_bc(u.j, u.k, u.l));
            let mut ev = ag.clone();
            let (mut hr, mut hd) = (0.0, 0.0);
            for _ in 0..256 {
                let opt = usize::from(b * c > 0.0);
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
                let d0 = pred2_cal(&ev, 0, 1, 0, CompositePolicy::Decision);
                let d1 = pred2_cal(&ev, 1, 1, 0, CompositePolicy::Decision);
                let pick_d = if (d1 - d0).abs() > 1e-12 {
                    usize::from(d1 > d0)
                } else {
                    (rng_u64(&mut er) & 1) as usize
                };
                if pick_d == opt {
                    hd += 1.0;
                }
                let ar = (rng_u64(&mut er) & 1) as usize;
                let (nx, nb, nc) = jensen_step(x, b, c, ar, 1.0, true, &mut er);
                ev.step_transition(ar, 0.0, &[nx, nb, nc], false, false);
                x = nx;
                b = nb;
                c = nc;
            }
            (cons, has_z, has_bc, hr / 256.0, hd / 256.0)
        });
        for (cons, has_z, has_bc, ar, ad) in rows {
            *max_cons = max_cons.max(cons);
            if has_z {
                z_cnt += 1;
            }
            if has_bc {
                bc_cnt += 1;
            }
            acc_raw += ar / (N_SEEDS as f64);
            acc_dec += ad / (N_SEEDS as f64);
        }
        println!(
            "  1c [{label}]: z={z_cnt}/{N_SEEDS} bc={bc_cnt}/{N_SEEDS} | raw={:.2}% dec={:.2}%",
            100.0 * acc_raw,
            100.0 * acc_dec
        );
        if latent_disc {
            ok &= z_cnt >= 12 && bc_cnt >= 8 && acc_raw >= 0.65;
        } else {
            ok &= bc_cnt == 0 && acc_raw <= 0.55;
        }
    }

    ok &= *max_cons < 1e-12;
    println!("  => R132-1: {}", if ok { "PASS" } else { "FAIL" });
    ok
}

fn run_r132_4(max_cons: &mut f64) -> bool {
    let mut ok = true;
    println!("--- R132-4: Closed-Loop Net Behavioral Value & Varying-Price Regret ---");

    // 4a: Budget-matched online lifetime return (`5,000` 2-step windows, `eps = 0.30`, ALL steps counted!)
    let eps = 0.30f64;
    let policies: [(&str, Option<CompositePolicy>); 3] = [
        ("RawLatent", None),
        ("Compete  ", Some(CompositePolicy::Compete)),
        ("Decision ", Some(CompositePolicy::Decision)),
    ];
    for (world_label, world_kind) in [
        ("Reversal (2-unit, d=+0.5)", 0usize),
        ("Consist  (2-unit, d=-0.5)", 1),
        ("Pre-seeded Jensen 2B     ", 2),
        ("Empty-Pool Jensen 2B     ", 3),
    ] {
        let mut rets = [0.0f64; 3];
        let mut parts = Vec::new();
        for (pi, &(pname, pol_opt)) in policies.iter().enumerate() {
            let (mut ret_sum, mut late_sum, mut act_sum, mut snap_ok) = (0.0, 0.0, 0.0, 0usize);
            let rows = par_map_seeds(N_SEEDS, |s| {
                let seed = BASE_SEED + (s as u64);
                let mut cfg = UnifiedDynConfig::new(3, 2, seed);
                cfg.substeps = 1;
                cfg.max_units = if world_kind == 3 { 24 } else { 2 };
                cfg.max_active_units = if world_kind == 3 { 6 } else { 2 };
                cfg.predict_obs = true;
                cfg.enable_evolution = world_kind == 3;
                cfg.enable_gating = false;
                cfg.enable_latent_discovery = true;
                cfg.composite_policy = pol_opt.unwrap_or(CompositePolicy::Compete);
                let mut ag = UnifiedDynAgent::new(cfg);
                if world_kind < 2 {
                    add_obs_unit(&mut ag, 1, None, false);
                    add_obs_unit(&mut ag, 2, None, false);
                } else if world_kind == 2 {
                    add_obs_unit(&mut ag, 0, Some(0), true);
                    add_obs_unit(&mut ag, 1, Some(2), true);
                }
                let mut er = seed * 7001 + 1;
                let mut pr = seed * 7001 + 2;
                let mut cw =
                    ConfoundedWorld::new(if world_kind == 0 { 0.5 } else { -0.5 }, &mut er);
                let (mut jx, mut jb, mut jc) = (0.0f64, rng_sign(&mut er), rng_sign(&mut er));
                if world_kind < 2 {
                    ag.step_observe(&cw.obs(), None);
                } else {
                    ag.step_observe(&[jx, jb, jc], None);
                }
                let (mut ret_all, mut ret_late, mut act_w) = (0.0, 0.0, 0.0);
                let n_win = 5_000usize;
                for w in 0..n_win {
                    let (p0, p1) = match pol_opt {
                        None => (
                            pred2_obs(&ag, 0, 1, 0, RolloutMode::Latent),
                            pred2_obs(&ag, 1, 1, 0, RolloutMode::Latent),
                        ),
                        Some(pol) => (pred2_cal(&ag, 0, 1, 0, pol), pred2_cal(&ag, 1, 1, 0, pol)),
                    };
                    let ps0 = if (p1 - p0).abs() > 1e-12 {
                        act_w += 1.0;
                        if p1 > p0 {
                            [0.5 * eps, 1.0 - 0.5 * eps]
                        } else {
                            [1.0 - 0.5 * eps, 0.5 * eps]
                        }
                    } else {
                        [0.5, 0.5]
                    };
                    let a0 = usize::from(rng_f64(&mut pr) >= ps0[0]);
                    let ps1 = [0.5 * eps, 1.0 - 0.5 * eps];
                    let a1 = usize::from(rng_f64(&mut pr) >= ps1[0]);
                    let y2 = if world_kind < 2 {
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
                let cons = ag.conservation_error();
                let snap = save_bytes(&ag).unwrap();
                let _ = ag
                    .rollout_plan_calibrated(&[0, 1], pol_opt.unwrap_or(CompositePolicy::Compete));
                let s_ok = snap == save_bytes(&ag).unwrap();
                (cons, s_ok, ret_all, ret_late, act_w / (n_win as f64))
            });
            for (cons, s_ok, ret_all, ret_late, act_frac) in rows {
                *max_cons = max_cons.max(cons);
                if s_ok {
                    snap_ok += 1;
                }
                ret_sum += ret_all / (N_SEEDS as f64);
                late_sum += ret_late / (N_SEEDS as f64);
                act_sum += act_frac / (N_SEEDS as f64);
            }
            ok &= snap_ok == N_SEEDS;
            rets[pi] = ret_sum;
            parts.push(format!(
                "{pname}:{ret_sum:+.4}(late={late_sum:+.4},act={:.0}%)",
                100.0 * act_sum
            ));
        }
        println!("  4a [{world_label}]: {}", parts.join(" | "));
        match world_kind {
            0 => ok &= rets[2] >= 0.20 && rets[1] >= 0.17 && rets[0] < -0.18,
            1 => ok &= rets[2] >= 0.20 && rets[1] >= 0.15,
            2 => ok &= rets[2] > rets[1] + 0.015 && rets[2] >= rets[0] - 0.015,
            _ => ok &= rets[2] > rets[1] + 0.004,
        }
    }

    // 4b: Varying action-price decision regret
    #[derive(Clone, Copy)]
    enum PriceWorld {
        Confounded { d: f64, empty_pool: bool },
        Jensen2BSeeded,
    }
    for (label, spec) in [
        (
            "Seeded Reversal (lam*=-2.0) ",
            PriceWorld::Confounded {
                d: 0.5,
                empty_pool: false,
            },
        ),
        (
            "Seeded Consist  (lam*=+0.67)",
            PriceWorld::Confounded {
                d: -0.5,
                empty_pool: false,
            },
        ),
        (
            "EmptyP Reversal (lam*=-2.0) ",
            PriceWorld::Confounded {
                d: 0.5,
                empty_pool: true,
            },
        ),
        (
            "EmptyP Consist  (lam*=+0.67)",
            PriceWorld::Confounded {
                d: -0.5,
                empty_pool: true,
            },
        ),
        ("Seeded 2B Jensen(lam*=+1.0) ", PriceWorld::Jensen2BSeeded),
    ] {
        let (mut rz_s, mut rr_s, mut rs_s, mut rc_s, mut rp_s, mut rd_s) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut wz, mut wr, mut ws, mut wc) = (0usize, 0usize, 0usize, 0usize);
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + (s as u64);
            let empty_pool = matches!(
                spec,
                PriceWorld::Confounded {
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
                PriceWorld::Confounded {
                    empty_pool: false, ..
                } => {
                    add_obs_unit(&mut ag, 1, None, false);
                    add_obs_unit(&mut ag, 2, None, false);
                }
                PriceWorld::Jensen2BSeeded => {
                    add_obs_unit(&mut ag, 0, Some(0), true);
                    add_obs_unit(&mut ag, 1, Some(2), true);
                }
                _ => {}
            }
            let mut er = seed * 8903 + 1;
            match spec {
                PriceWorld::Confounded { d, .. } => {
                    let mut w = ConfoundedWorld::new(d, &mut er);
                    ag.step_observe(&w.obs(), None);
                    for _ in 0..10_000usize {
                        let a = (rng_u64(&mut er) & 1) as usize;
                        let no = w.step(a, &mut er);
                        ag.step_transition(a, 0.0, &no, false, true);
                    }
                }
                PriceWorld::Jensen2BSeeded => {
                    let (mut x, mut b, mut c) = (0.0f64, rng_sign(&mut er), rng_sign(&mut er));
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
            let cons = ag.conservation_error();
            let cs = ag.composite_credit_for(0, 1, CompositePolicy::Compete);
            let (w_tag, sign_lam) = if let Some(ref snap) = cs {
                let wt = match snap.winner {
                    CompositeWinner::Zero => 0u8,
                    CompositeWinner::Raw => 1,
                    CompositeWinner::SignOnly => 2,
                    CompositeWinner::Continuous => 3,
                };
                let sl = if snap.sign_passed && (snap.lambda_hat > 0.0 || snap.dir_neg_passed) {
                    snap.lambda_hat.signum()
                } else {
                    0.0
                };
                (wt, sl)
            } else {
                (0u8, 0.0)
            };

            let mut ev = ag.clone();
            let mut lr = er ^ 0x999;
            ev.reset_episode();
            let (mut cw, mut jx, mut jb, mut jc) = match spec {
                PriceWorld::Confounded { d, .. } => {
                    let w = ConfoundedWorld::new(d, &mut lr);
                    ev.step_observe(&w.obs(), None);
                    (Some(w), 0.0, 1.0, 1.0)
                }
                PriceWorld::Jensen2BSeeded => {
                    let (b, c) = (rng_sign(&mut lr), rng_sign(&mut lr));
                    ev.step_observe(&[0.0, b, c], None);
                    (None, 0.0, b, c)
                }
            };
            let price_half = match spec {
                PriceWorld::Confounded { .. } => 1.2f64,
                PriceWorld::Jensen2BSeeded => 0.35f64,
            };
            let (mut rz, mut rr, mut rs, mut rc, mut rp, mut rd) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for _ in 0..512usize {
                let price = (2.0 * rng_f64(&mut lr) - 1.0) * price_half;
                let (e0, e1) = match spec {
                    PriceWorld::Confounded { d, .. } => {
                        let coef = -d * cw.as_ref().unwrap().h / (1.0 + d.abs());
                        (-coef, coef)
                    }
                    PriceWorld::Jensen2BSeeded => {
                        let delta = 0.30 * 0.30 * jb * jc;
                        (0.30 * 0.65 - delta, 0.30 * 0.65 + delta)
                    }
                };
                let (u0, u1) = (e0, e1 - price);
                let best_u = u0.max(u1);
                let reg = |diff: f64| best_u - if diff > price { u1 } else { u0 };
                let raw_d = pred2_obs(&ev, 1, 1, 0, RolloutMode::Latent)
                    - pred2_obs(&ev, 0, 1, 0, RolloutMode::Latent);
                let cont_d = pred2_cal(&ev, 1, 1, 0, CompositePolicy::Combined)
                    - pred2_cal(&ev, 0, 1, 0, CompositePolicy::Combined);
                let comp_d = pred2_cal(&ev, 1, 1, 0, CompositePolicy::Compete)
                    - pred2_cal(&ev, 0, 1, 0, CompositePolicy::Compete);
                let dec_d = pred2_cal(&ev, 1, 1, 0, CompositePolicy::Decision)
                    - pred2_cal(&ev, 0, 1, 0, CompositePolicy::Decision);
                rz += reg(0.0);
                rr += reg(raw_d);
                rs += reg(sign_lam * raw_d);
                rc += reg(cont_d);
                rp += reg(comp_d);
                rd += reg(dec_d);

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
            (cons, w_tag, [rz, rr, rs, rc, rp, rd])
        });
        let inv = 1.0 / (512.0 * (N_SEEDS as f64));
        for (cons, w_tag, r) in rows {
            *max_cons = max_cons.max(cons);
            match w_tag {
                1 => wr += 1,
                2 => ws += 1,
                3 => wc += 1,
                _ => wz += 1,
            }
            rz_s += r[0] * inv;
            rr_s += r[1] * inv;
            rs_s += r[2] * inv;
            rc_s += r[3] * inv;
            rp_s += r[4] * inv;
            rd_s += r[5] * inv;
        }
        println!(
            "  4b [{label}]: win(Z/R/S/C)={wz}/{wr}/{ws}/{wc} | reg: Zero={rz_s:.4} Raw={rr_s:.4} Sign={rs_s:.4} Cont={rc_s:.4} Comp={rp_s:.4} Dec={rd_s:.4}"
        );
        match spec {
            PriceWorld::Confounded {
                d,
                empty_pool: false,
            } if d > 0.0 => ok &= rp_s < 0.5 * rs_s && rd_s < 0.015,
            PriceWorld::Confounded {
                d,
                empty_pool: false,
            } if d < 0.0 => ok &= rp_s < 0.5 * rr_s && rd_s < 0.015,
            PriceWorld::Confounded {
                empty_pool: true, ..
            } => ok &= rd_s < 0.010,
            PriceWorld::Jensen2BSeeded => ok &= rd_s < 0.5 * rz_s && rd_s < 0.010,
            _ => {}
        }
    }

    ok &= *max_cons < 1e-12;
    println!("  => R132-4: {}", if ok { "PASS" } else { "FAIL" });
    ok
}

pub fn run_stage13_2() -> bool {
    println!(
        "=== Stage 13.2 Confirmatory Suite (24 Unseen Seeds {BASE_SEED}..={}) ===",
        BASE_SEED + (N_SEEDS as u64) - 1
    );
    let mut max_cons = 0.0f64;
    let r1 = run_r132_1(&mut max_cons);
    let r2 = credit::run_r132_2(&mut max_cons);
    let r3 = credit::run_r132_3(&mut max_cons);
    let r4 = run_r132_4(&mut max_cons);
    let passed = [r1, r2, r3, r4].iter().filter(|&&b| b).count();
    let all = r1 && r2 && r3 && r4 && max_cons < 1e-12;
    println!(
        "STAGE 13.2 SUMMARY: R132-1={} R132-2={} R132-3={} R132-4={} | max_cons={max_cons:.3e} => {} ({passed}/4)",
        if r1 { "PASS" } else { "FAIL" },
        if r2 { "PASS" } else { "FAIL" },
        if r3 { "PASS" } else { "FAIL" },
        if r4 { "PASS" } else { "FAIL" },
        if all { "PASS" } else { "FAIL" }
    );
    all
}
