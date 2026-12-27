//! Core state structs for `MetaPhasePoolAgent`: continuous-time damped complex pole receptors,
//! bilinear gated dendritic units, `MiniRls` fixed-origin heads, channel stats, and assemblies.

use super::{
    COMPLEX_POLES, DELAYED_FEATS_PER_OBS, RLS_P_INIT, UNIT_TAUS, clamp_dt, dot_slice, next_f64,
    next_sign, phase_rho, sigmoid,
};
use serde::{Deserialize, Serialize};

/// Anonymous crystallized peer descriptor (ONE contiguous block `[lat_off + owner*lat_stride ..]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PeerSlot {
    pub(crate) owner: usize,
    pub(crate) has_util: bool,
    pub(crate) sp_ch: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ReceptorBank {
    pub(crate) obs_dim: usize,
    pub(crate) obs_mean: Vec<f64>,
    pub(crate) obs_x2: Vec<f64>,
    pub(crate) obs_n: Vec<u64>,
    pub(crate) obs_time: Vec<f64>,
    pub(crate) zx: Vec<f64>,
    pub(crate) zy: Vec<f64>,
    pub(crate) rx2: Vec<f64>,
    pub(crate) ry2: Vec<f64>,
}

impl ReceptorBank {
    pub(crate) fn new(od: usize) -> Self {
        let n = od * COMPLEX_POLES.len();
        Self {
            obs_dim: od,
            obs_mean: vec![0.0; od],
            obs_x2: vec![1e-4; od],
            obs_n: vec![0; od],
            obs_time: vec![0.0; od],
            zx: vec![0.0; n],
            zy: vec![0.0; n],
            rx2: vec![1e-4; n],
            ry2: vec![1e-4; n],
        }
    }

    pub(crate) fn validate_integrity(&self, od: usize) -> Result<(), String> {
        let n = od * COMPLEX_POLES.len();
        if self.obs_dim != od
            || self.obs_mean.len() != od
            || self.obs_x2.len() != od
            || self.obs_n.len() != od
            || self.obs_time.len() != od
            || self.zx.len() != n
            || self.zy.len() != n
            || self.rx2.len() != n
            || self.ry2.len() != n
        {
            return Err("ReceptorBank: dimension mismatch".to_string());
        }
        Ok(())
    }

    pub(crate) fn reset_states(&mut self) {
        self.zx.fill(0.0);
        self.zy.fill(0.0);
    }

    /// Strictly read-only pre-update normalization of `obs_opt` using pre-step `obs_x2`.
    /// Missing channels (`None`) produce `0.0` without altering normalization statistics.
    pub(crate) fn peek_norm_obs_masked(&self, obs_opt: &[Option<f64>]) -> Vec<f64> {
        let od = self.obs_dim;
        let mut norm_obs = Vec::with_capacity(od);
        for d in 0..od {
            let Some(v) = obs_opt.get(d).copied().flatten() else {
                norm_obs.push(0.0);
                continue;
            };
            let raw = v.clamp(-1.0, 1.0);
            let rms = self.obs_x2[d].sqrt().max(1e-3);
            let nraw = if raw.abs() <= 1e-12 {
                0.0
            } else {
                (raw / rms).clamp(-1.5, 1.5)
            };
            norm_obs.push(nraw);
        }
        norm_obs
    }

    /// Exact continuous-time ZOH complex damped pole integration over arbitrary `dt > 0`.
    /// For missing channels (`None`), normalization stats do NOT update with fake `0.0` and
    /// complex poles evolve via pure homogeneous autonomous decay `e^{lambda dt} z_old`.
    pub(crate) fn step_encode_masked_dt(
        &mut self,
        obs_opt: &[Option<f64>],
        dt_in: f64,
        upd: bool,
    ) -> (Vec<f64>, Vec<f64>) {
        let dt = clamp_dt(dt_in);
        let (od, np) = (self.obs_dim, COMPLEX_POLES.len());
        let dec_r = (-0.010 * dt).exp();
        let mut norm_obs = Vec::with_capacity(od);
        let mut delayed = Vec::with_capacity(od * DELAYED_FEATS_PER_OBS);
        for d in 0..od {
            let raw_opt = obs_opt
                .get(d)
                .copied()
                .flatten()
                .map(|v| v.clamp(-1.0, 1.0));
            if upd {
                if let Some(v) = raw_opt {
                    let first = self.obs_n[d] == 0;
                    self.obs_n[d] += 1;
                    self.obs_time[d] += dt;
                    let t_d = self.obs_time[d];
                    let eta_m = (1.0 - (-0.005 * dt).exp()).max((dt / t_d).min(1.0));
                    let eta_x = (1.0 - (-0.010 * dt).exp()).max((dt / t_d).min(1.0));
                    self.obs_mean[d] = if first {
                        v
                    } else {
                        self.obs_mean[d] + eta_m * (v - self.obs_mean[d])
                    };
                    self.obs_x2[d] = if first {
                        v * v
                    } else {
                        (1.0 - eta_x) * self.obs_x2[d] + eta_x * (v * v)
                    };
                }
            }
            let (nraw, cen_opt) = if let Some(raw) = raw_opt {
                let rms = self.obs_x2[d].sqrt().max(1e-3);
                let nr = if raw.abs() <= 1e-12 {
                    0.0
                } else {
                    (raw / rms).clamp(-1.5, 1.5)
                };
                (nr, Some(raw - self.obs_mean[d]))
            } else {
                (0.0, None)
            };
            norm_obs.push(nraw);
            for (p, &(a, w)) in COMPLEX_POLES.iter().enumerate() {
                let idx = d * np + p;
                let (ox, oy) = (self.zx[idx], self.zy[idx]);
                let (nx, ny) = if w <= 0.0 {
                    let dec = (-a * dt).exp();
                    match cen_opt {
                        Some(cen) => (dec * ox + (1.0 - dec) * cen, 0.0),
                        None => (dec * ox, 0.0),
                    }
                } else {
                    let dec = (-a * dt).exp();
                    let (st, ct) = (w * dt).sin_cos();
                    let (ex, ey) = (dec * ct, dec * st);
                    match cen_opt {
                        Some(cen) => {
                            let lam_abs = (a * a + w * w).sqrt();
                            let (dx, dy) = (ex - 1.0, ey);
                            let (qx, qy) = (-a / lam_abs, -w / lam_abs);
                            let bx = dx * qx - dy * qy;
                            let by = dx * qy + dy * qx;
                            (ex * ox - ey * oy + bx * cen, ey * ox + ex * oy + by * cen)
                        }
                        None => (ex * ox - ey * oy, ey * ox + ex * oy),
                    }
                };
                (self.zx[idx], self.zy[idx]) = (nx, ny);
                if upd && cen_opt.is_some() {
                    self.rx2[idx] = dec_r * self.rx2[idx] + (1.0 - dec_r) * nx * nx;
                    self.ry2[idx] = dec_r * self.ry2[idx] + (1.0 - dec_r) * ny * ny;
                }
                delayed.push((nx / self.rx2[idx].max(1e-6).sqrt()).clamp(-1.5, 1.5) / 1.5);
                if w > 0.0 {
                    delayed.push((ny / self.ry2[idx].max(1e-6).sqrt()).clamp(-1.5, 1.5) / 1.5);
                }
            }
        }
        (norm_obs, delayed)
    }

    pub(crate) fn step_encode_dt(
        &mut self,
        obs: &[f64],
        dt_in: f64,
        upd: bool,
    ) -> (Vec<f64>, Vec<f64>) {
        let masked: Vec<Option<f64>> = (0..self.obs_dim)
            .map(|d| Some(obs.get(d).copied().unwrap_or(0.0)))
            .collect();
        self.step_encode_masked_dt(&masked, dt_in, upd)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct DendUnit {
    pub(crate) tau: f64,
    pub(crate) rec_gain: f64,
    pub(crate) w: Vec<f64>,
    pub(crate) v: Vec<f64>,
    pub(crate) q: Vec<f64>,
    pub(crate) fb: Vec<f64>,
}

impl DendUnit {
    pub(crate) fn new(
        in_dim: usize,
        od: usize,
        act_off: usize,
        ad: usize,
        fb_dim: usize,
        tau: f64,
        rec_full_prior: bool,
        rec_gain: f64,
        rng: &mut u64,
    ) -> Self {
        let obs_end = 1 + od;
        let lat_off = act_off + ad;
        let rec_n = act_off.saturating_sub(obs_end);
        let sc_obs = (0.35 / (obs_end as f64 / 8.0).max(1.0).sqrt()).clamp(0.18, 0.28);
        let sc_rec = if rec_full_prior {
            (0.50 / (rec_n as f64 / 8.0).max(1.0).sqrt()).max(0.14)
        } else {
            0.04
        };
        let sc_lat = sc_obs;
        let mk = |mult: f64, r: &mut u64| {
            (0..in_dim)
                .map(|i| {
                    let sc = if i < obs_end {
                        sc_obs
                    } else if i < act_off {
                        sc_rec
                    } else if i < lat_off {
                        0.0
                    } else {
                        sc_lat
                    };
                    mult * sc * (2.0 * next_f64(r) - 1.0)
                })
                .collect::<Vec<_>>()
        };
        let (w, v, mut q) = (mk(1.0, rng), mk(1.0, rng), mk(0.7, rng));
        if tau > 1e-9 {
            q[0] = -0.5;
        }
        Self {
            tau,
            rec_gain,
            w,
            v,
            q,
            fb: (0..fb_dim).map(|_| next_sign(rng)).collect(),
        }
    }

    #[inline]
    pub(crate) fn dot_obs_masked(&self, weights: &[f64], norm_obs: &[f64], mask_d: usize) -> f64 {
        let mut acc = weights[0];
        for (d, &o) in norm_obs.iter().enumerate() {
            if d != mask_d {
                acc += weights[1 + d] * o.clamp(-1.5, 1.5);
            }
        }
        acc
    }

    #[inline]
    pub(crate) fn dot_prefix(
        &self,
        weights: &[f64],
        s: &[f64],
        obs_end: usize,
        act_off: usize,
        lat_off: usize,
    ) -> f64 {
        let mut acc = dot_slice(&weights[..obs_end], &s[..obs_end]);
        if self.rec_gain > 1e-9 {
            acc += self.rec_gain * dot_slice(&weights[obs_end..act_off], &s[obs_end..act_off]);
        }
        acc + dot_slice(&weights[act_off..lat_off], &s[act_off..lat_off])
    }

    #[inline]
    pub(crate) fn from_pre_dt(&self, du: f64, dv: f64, dq: f64, prev_z: f64, dt: f64) -> f64 {
        let (tu, tv, g) = (du.tanh(), dv.tanh(), sigmoid(dq));
        let d = tu * tv;
        if self.tau <= 1e-9 {
            g * d
        } else {
            let a = 1.0 - (-(g * dt) / self.tau).exp();
            (prev_z + a * (d - prev_z)).clamp(-1.0, 1.0)
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_active(
        &self,
        s: &[f64],
        obs_end: usize,
        act_off: usize,
        lat_off: usize,
        lat_stride: usize,
        peers: &[PeerSlot],
        mask_owner: Option<usize>,
        prev_z: f64,
        dt: f64,
    ) -> f64 {
        let mut du = self.dot_prefix(&self.w, s, obs_end, act_off, lat_off);
        let mut dv = self.dot_prefix(&self.v, s, obs_end, act_off, lat_off);
        let mut dq = self.dot_prefix(&self.q, s, obs_end, act_off, lat_off);
        for &p in peers {
            if mask_owner == Some(p.owner) {
                continue;
            }
            let off = lat_off + p.owner * lat_stride;
            for idx in 0..lat_stride {
                let bv = s[off + idx];
                if bv != 0.0 {
                    du += self.w[off + idx] * bv;
                    dv += self.v[off + idx] * bv;
                    dq += self.q[off + idx] * bv;
                }
            }
        }
        self.from_pre_dt(du, dv, dq, prev_z, dt)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct MiniRls {
    pub(crate) d: usize,
    pub(crate) p_init: f64,
    pub(crate) w: Vec<f64>,
    pub(crate) p: Vec<f64>,
}

impl MiniRls {
    pub(crate) fn new(d: usize, p_init: f64) -> Self {
        let mut p = vec![0.0; d * d];
        for i in 0..d {
            p[i * d + i] = p_init;
        }
        Self {
            d,
            p_init,
            w: vec![0.0; d],
            p,
        }
    }

    pub(crate) fn validate_integrity(&self, expected_d: usize) -> Result<(), String> {
        if self.d != expected_d
            || self.w.len() != expected_d
            || self.p.len() != expected_d * expected_d
        {
            return Err(format!(
                "MiniRls: invalid dimensions (d={}, w={}, p={}, expected d={expected_d})",
                self.d,
                self.w.len(),
                self.p.len()
            ));
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn pred(&self, norm_obs: &[f64], z: &[f64]) -> f64 {
        let mut s = self.w[0];
        let mut k = 1usize;
        for &o in norm_obs {
            if k < self.d {
                s += self.w[k] * o.clamp(-1.5, 1.5);
                k += 1;
            }
        }
        for &zj in z {
            if k < self.d {
                s += self.w[k] * zj;
                k += 1;
            }
        }
        s
    }

    #[inline]
    pub(crate) fn pred_masked(&self, norm_obs: &[f64], z: &[f64], mask_d: usize) -> f64 {
        let mut s = self.w[0];
        let mut k = 1usize;
        for (idx, &o) in norm_obs.iter().enumerate() {
            if k < self.d {
                if idx != mask_d {
                    s += self.w[k] * o.clamp(-1.5, 1.5);
                }
                k += 1;
            }
        }
        for &zj in z {
            if k < self.d {
                s += self.w[k] * zj;
                k += 1;
            }
        }
        s
    }

    #[inline]
    fn fill_phi(d: usize, norm_obs: &[f64], z: &[f64], out: &mut [f64]) {
        out[0] = 1.0;
        let mut k = 1usize;
        for &o in norm_obs {
            if k < d {
                out[k] = o.clamp(-1.5, 1.5);
                k += 1;
            }
        }
        for &zj in z {
            if k < d {
                out[k] = zj;
                k += 1;
            }
        }
        while k < d {
            out[k] = 0.0;
            k += 1;
        }
    }

    #[inline]
    fn fill_phi_masked(d: usize, norm_obs: &[f64], z: &[f64], mask_d: usize, out: &mut [f64]) {
        out[0] = 1.0;
        let mut k = 1usize;
        for (idx, &o) in norm_obs.iter().enumerate() {
            if k < d {
                out[k] = if idx == mask_d {
                    0.0
                } else {
                    o.clamp(-1.5, 1.5)
                };
                k += 1;
            }
        }
        for &zj in z {
            if k < d {
                out[k] = zj;
                k += 1;
            }
        }
        while k < d {
            out[k] = 0.0;
            k += 1;
        }
    }

    #[inline]
    pub(crate) fn quad_form(&self, norm_obs: &[f64], z: &[f64]) -> f64 {
        let d = self.d;
        let mut x_buf = [0.0f64; 32];
        let mut x_vec;
        let x: &mut [f64] = if d <= 32 {
            &mut x_buf[..d]
        } else {
            x_vec = vec![0.0; d];
            &mut x_vec[..d]
        };
        Self::fill_phi(d, norm_obs, z, x);
        let mut xpx = 0.0;
        for i in 0..d {
            let row = i * d;
            let mut s = 0.0;
            for j in 0..d {
                s += self.p[row + j] * x[j];
            }
            xpx += x[i] * s;
        }
        xpx.max(0.0)
    }

    pub(crate) fn update_err(
        &mut self,
        raw_obs: &[f64],
        z: &[f64],
        err: f64,
        eff_g: f64,
        eta_f: f64,
        dec_w: f64,
    ) {
        self.update_err_weighted_inner(raw_obs, z, None, err, 1.0, eff_g, eta_f, dec_w, false);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_err_masked(
        &mut self,
        raw_obs: &[f64],
        z: &[f64],
        mask_d: usize,
        err: f64,
        eff_g: f64,
        eta_f: f64,
        dec_w: f64,
    ) {
        self.update_err_weighted_inner(
            raw_obs,
            z,
            Some(mask_d),
            err,
            1.0,
            eff_g,
            eta_f,
            dec_w,
            false,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_err_weighted(
        &mut self,
        raw_obs: &[f64],
        z: &[f64],
        err: f64,
        z_sign: f64,
        eff_g: f64,
        eta_f: f64,
        dec_w: f64,
        decay_bias: bool,
    ) {
        self.update_err_weighted_inner(
            raw_obs, z, None, err, z_sign, eff_g, eta_f, dec_w, decay_bias,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn update_err_weighted_inner(
        &mut self,
        raw_obs: &[f64],
        z: &[f64],
        mask_d: Option<usize>,
        err: f64,
        z_sign: f64,
        eff_g: f64,
        eta_f: f64,
        dec_w: f64,
        decay_bias: bool,
    ) {
        let z2 = z_sign * z_sign;
        if eff_g <= 1e-6 || z2 <= 1e-24 {
            return;
        }
        let d = self.d;
        let relax = (eff_g * eta_f).clamp(0.0, 0.25);
        if relax > 0.0 {
            let keep = 1.0 - relax;
            for i in 0..d {
                let row = i * d;
                for j in 0..d {
                    self.p[row + j] *= keep;
                }
                self.p[row + i] += relax * self.p_init;
            }
        }
        let mut x_buf = [0.0f64; 32];
        let mut px_buf = [0.0f64; 32];
        let mut x_vec;
        let mut px_vec;
        let (x, px): (&mut [f64], &mut [f64]) = if d <= 32 {
            (&mut x_buf[..d], &mut px_buf[..d])
        } else {
            x_vec = vec![0.0; d];
            px_vec = vec![0.0; d];
            (&mut x_vec[..d], &mut px_vec[..d])
        };
        if let Some(md) = mask_d {
            Self::fill_phi_masked(d, raw_obs, z, md, x);
        } else {
            Self::fill_phi(d, raw_obs, z, x);
        }
        for i in 0..d {
            let row = i * d;
            let mut s = 0.0;
            for j in 0..d {
                s += self.p[row + j] * x[j];
            }
            px[i] = s;
        }
        let mut xpx = 0.0;
        for i in 0..d {
            xpx += x[i] * px[i];
        }
        let denom = (1.0 / eff_g.max(1e-6)) + z2 * xpx.max(0.0);
        let inv_d = 1.0 / denom;
        let d_fac = (1.0 - dec_w * z2.min(1.0)).clamp(0.95, 1.0);
        let step_e = (z_sign * err) * inv_d;
        self.w[0] = if decay_bias {
            d_fac * self.w[0]
        } else {
            self.w[0]
        } + px[0] * step_e;
        for i in 1..d {
            self.w[i] = d_fac * self.w[i] + px[i] * step_e;
        }
        if let Some(md) = mask_d {
            let mi = 1 + md;
            if mi < d {
                self.w[mi] = 0.0;
            }
        }
        for i in 0..d {
            let row = i * d;
            let ki = (z2 * px[i]) * inv_d;
            for j in 0..d {
                self.p[row + j] -= ki * px[j];
            }
        }
    }

    pub(crate) fn trace_step(&mut self, elig: &[f64], delta: f64, scale: f64) {
        let d = self.d;
        let mut pe_buf = [0.0f64; 32];
        let mut pe_vec;
        let pe: &mut [f64] = if d <= 32 {
            &mut pe_buf[..d]
        } else {
            pe_vec = vec![0.0; d];
            &mut pe_vec[..d]
        };
        let mut epe = 0.0;
        for i in 0..d {
            let row = i * d;
            let mut s = 0.0;
            for j in 0..d {
                s += self.p[row + j] * elig[j];
            }
            pe[i] = s;
            epe += elig[i] * s;
        }
        let inv = scale / (1.0 + epe.max(0.0));
        for i in 0..d {
            self.w[i] += pe[i] * inv * delta;
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ChannelStats {
    pub(crate) origin: f64,
    pub(crate) mean: f64,
    pub(crate) var: f64,
    pub(crate) var_slow: f64,
    pub(crate) mse_v: f64,
    pub(crate) mse: f64,
    pub(crate) pre_mean: f64,
    pub(crate) pre_var: f64,
    pub(crate) pre_mse_v: f64,
    pub(crate) pre_mse: f64,
    pub(crate) shift_streak: u8,
    pub(crate) shift_time: f64,
    pub(crate) shift_first: f64,
    pub(crate) shift_dsum: f64,
    pub(crate) shift_dsum2: f64,
    pub(crate) sim_time: f64,
    pub(crate) n: u64,
}

impl ChannelStats {
    pub(crate) fn new() -> Self {
        Self {
            origin: 0.0,
            mean: 0.0,
            var: 0.0,
            var_slow: 0.0,
            mse_v: 0.0,
            mse: 0.0,
            pre_mean: 0.0,
            pre_var: 0.0,
            pre_mse_v: 0.0,
            pre_mse: 0.0,
            shift_streak: 0,
            shift_time: 0.0,
            shift_first: 0.0,
            shift_dsum: 0.0,
            shift_dsum2: 0.0,
            sim_time: 0.0,
            n: 0,
        }
    }

    #[inline]
    pub(crate) fn r2(&self) -> f64 {
        if self.n < 16 || self.var <= 1e-24 {
            0.0
        } else {
            (1.0 - self.mse / self.var).clamp(0.0, 1.0)
        }
    }

    #[inline]
    pub(crate) fn r2_v(&self) -> f64 {
        if self.n < 16 || self.var <= 1e-24 {
            0.0
        } else {
            (1.0 - self.mse_v / self.var).clamp(0.0, 1.0)
        }
    }

    #[inline]
    pub(crate) fn r2_d_inc(&self) -> f64 {
        if self.n < 16 || self.var <= 1e-24 {
            0.0
        } else {
            ((self.mse_v.min(self.var) - self.mse) / self.var).clamp(0.0, 1.0)
        }
    }

    #[inline]
    pub(crate) fn stable_sd(&self) -> f64 {
        if self.shift_streak > 0 {
            self.pre_var.max(1e-24).sqrt()
        } else {
            self.var.max(1e-24).sqrt()
        }
    }

    #[inline]
    pub(crate) fn var_d(&self) -> f64 {
        self.mse_v.max(1e-4 * self.var).max(1e-24)
    }

    /// Updates continuous-time stats; returns `Some(origin_delta)` if `origin` moved/snapped.
    pub(crate) fn update_dt(
        &mut self,
        y: f64,
        pred_blind_ens: f64,
        pred_ens: f64,
        dt_in: f64,
        allow_origin_snap: bool,
    ) -> (bool, f64) {
        let dt = clamp_dt(dt_in);
        let old_origin = self.origin;
        let e = y - pred_ens;
        let ev = y - pred_blind_ens;
        let n = self.n + 1;
        let new_time = self.sim_time + dt;
        let eta_m = (dt / new_time).min(1.0).max(1.0 - 0.975f64.powf(dt));
        let eta_v = (dt / new_time).min(1.0).max(1.0 - 0.990f64.powf(dt));
        let eta_s = (dt / new_time).min(1.0).max(1.0 - 0.999f64.powf(dt));
        let mut snapped = false;
        if n == 1 {
            self.origin = y;
            self.mean = y;
            self.var = 0.0;
            self.var_slow = 0.0;
            self.mse_v = 0.0;
            self.mse = 0.0;
            self.pre_mean = y;
            self.pre_var = 0.0;
            self.pre_mse_v = 0.0;
            self.pre_mse = 0.0;
            self.shift_streak = 0;
            self.shift_time = 0.0;
            self.shift_first = y;
            self.shift_dsum = 0.0;
            self.shift_dsum2 = 0.0;
        } else {
            if allow_origin_snap && self.shift_streak > 0 {
                let pre_sd = self.pre_var.max(1e-24).sqrt();
                let cand_mean = self.shift_first + self.shift_dsum / self.shift_streak as f64;
                let dm_cand = cand_mean - self.pre_mean;
                let same_shift = (y - self.pre_mean).abs() > 8.0 * pre_sd
                    && (y - self.pre_mean) * dm_cand > 0.0
                    && (y - cand_mean).abs() < 0.25 * dm_cand.abs();
                if same_shift {
                    let d = y - self.shift_first;
                    self.shift_dsum += d;
                    self.shift_dsum2 += d * d;
                    self.shift_streak = self.shift_streak.saturating_add(1);
                    self.shift_time += dt;
                    if self.shift_streak >= 8 && self.shift_time >= 8.0 - 1e-9 {
                        let k = self.shift_streak as f64;
                        let dm_f = self.shift_dsum / k;
                        let new_o = self.shift_first + dm_f;
                        let cand_var = (self.shift_dsum2 / k - dm_f * dm_f).max(0.0);
                        self.origin = new_o;
                        self.mean = new_o;
                        self.var = 0.92 * self.pre_var + 0.08 * cand_var;
                        self.var_slow = self.var;
                        self.mse_v = 0.92 * self.pre_mse_v + 0.08 * cand_var;
                        self.mse = 0.92 * self.pre_mse + 0.08 * cand_var;
                        self.shift_streak = 0;
                        self.shift_time = 0.0;
                        snapped = true;
                    }
                } else {
                    self.shift_streak = 0;
                    self.shift_time = 0.0;
                }
            } else if allow_origin_snap && self.n >= 16 && self.var > 1e-24 {
                let sd_slow = self.var.max(self.var_slow).max(1e-24).sqrt();
                if (y - self.mean).abs() > 8.0 * sd_slow {
                    self.pre_mean = self.mean;
                    self.pre_var = self.var;
                    self.pre_mse_v = self.mse_v;
                    self.pre_mse = self.mse;
                    self.shift_first = y;
                    self.shift_dsum = 0.0;
                    self.shift_dsum2 = 0.0;
                    self.shift_streak = 1;
                    self.shift_time = dt;
                }
            } else if !allow_origin_snap {
                self.shift_streak = 0;
                self.shift_time = 0.0;
            }
            if !snapped {
                let dm_old = y - self.mean;
                let sq = if allow_origin_snap {
                    self.mean += eta_m * dm_old;
                    let dm_new = y - self.mean;
                    (dm_old * dm_new).max(0.0)
                } else {
                    (dm_old * dm_old).max(0.0)
                };
                self.var = (1.0 - eta_v) * self.var + eta_v * sq;
                self.var_slow = (1.0 - eta_s) * self.var_slow + eta_s * sq;
                self.mse_v = (1.0 - eta_v) * self.mse_v + eta_v * (ev * ev);
                self.mse = (1.0 - eta_v) * self.mse + eta_v * (e * e);
                if allow_origin_snap && new_time <= 32.0 + 1e-9 && n <= 32 {
                    self.origin = self.mean;
                } else if allow_origin_snap && self.shift_streak == 0 && self.var > 1e-24 {
                    let sd_slow = self.var.max(self.var_slow).max(1e-24).sqrt();
                    if (self.mean - self.origin).abs() > 8.0 * sd_slow {
                        self.origin = self.mean;
                        snapped = true;
                    }
                }
            }
        }
        self.sim_time = new_time;
        self.n = n;
        (snapped, self.origin - old_origin)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct WorldAsm {
    pub(crate) units: Vec<DendUnit>,
    pub(crate) rls_v: Vec<MiniRls>,
    pub(crate) rls_d: Vec<Vec<MiniRls>>,
    pub(crate) rls_sp: Vec<MiniRls>,
    pub(crate) rls_j: MiniRls,
    pub(crate) ch_mass: Vec<f64>,
    pub(crate) sp_mass: Vec<f64>,
    pub(crate) sp_updates: Vec<u64>,
    pub(crate) updates: u64,
}

impl WorldAsm {
    pub(crate) fn new(
        in_dim: usize,
        od: usize,
        act_off: usize,
        ad: usize,
        nu: usize,
        sp_enabled: bool,
        rng: &mut u64,
    ) -> Self {
        let n_ch = od + 1;
        let n_slow = (nu / 2).clamp(1, nu.saturating_sub(1));
        let units = (0..nu)
            .map(|i| {
                let tau = if i < n_slow {
                    UNIT_TAUS.get(i).copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                let rg = if i < n_slow { 1.0 } else { 0.20 };
                DendUnit::new(
                    in_dim,
                    od,
                    act_off,
                    ad,
                    n_ch * (ad + 1),
                    tau,
                    i < n_slow,
                    rg,
                    rng,
                )
            })
            .collect();
        let rls_d_dim = 1 + od + nu;
        let rls_v = (0..n_ch)
            .map(|_| MiniRls::new(rls_d_dim, RLS_P_INIT))
            .collect();
        let rls_d = (0..n_ch)
            .map(|_| {
                (0..ad)
                    .map(|_| MiniRls::new(rls_d_dim, RLS_P_INIT))
                    .collect()
            })
            .collect();
        let rls_sp = if sp_enabled {
            (0..od)
                .map(|_| MiniRls::new(rls_d_dim, RLS_P_INIT))
                .collect()
        } else {
            Vec::new()
        };
        let rls_j = MiniRls::new(rls_d_dim, RLS_P_INIT);
        Self {
            units,
            rls_v,
            rls_d,
            rls_sp,
            rls_j,
            ch_mass: vec![0.0; n_ch],
            sp_mass: if sp_enabled {
                vec![0.0; od]
            } else {
                Vec::new()
            },
            sp_updates: if sp_enabled { vec![0; od] } else { Vec::new() },
            updates: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn validate_integrity(
        &self,
        m: usize,
        in_dim: usize,
        n_ch: usize,
        od: usize,
        ad: usize,
        nu: usize,
        rls_d: usize,
        sp_en: bool,
    ) -> Result<(), String> {
        let fb_dim = n_ch * (ad + 1);
        if self.units.len() != nu
            || self.rls_v.len() != n_ch
            || self.rls_d.len() != n_ch
            || self.ch_mass.len() != n_ch
            || self.rls_sp.len() != if sp_en { od } else { 0 }
            || self.sp_mass.len() != if sp_en { od } else { 0 }
            || self.sp_updates.len() != if sp_en { od } else { 0 }
        {
            return Err(format!("WorldAsm[{m}]: array length mismatch"));
        }
        for u in &self.units {
            if u.w.len() != in_dim
                || u.v.len() != in_dim
                || u.q.len() != in_dim
                || u.fb.len() != fb_dim
            {
                return Err(format!("WorldAsm[{m}]: DendUnit weight length mismatch"));
            }
        }
        for h in &self.rls_v {
            h.validate_integrity(rls_d)?;
        }
        for hs in &self.rls_d {
            if hs.len() != ad {
                return Err(format!("WorldAsm[{m}]: rls_d action dim mismatch"));
            }
            for h in hs {
                h.validate_integrity(rls_d)?;
            }
        }
        for h in &self.rls_sp {
            h.validate_integrity(rls_d)?;
        }
        self.rls_j.validate_integrity(rls_d)?;
        Ok(())
    }

    #[inline]
    pub(crate) fn ch_rho(&self, c: usize, enabled: bool) -> f64 {
        if enabled {
            phase_rho(self.ch_mass[c], 400.0, 0.85)
        } else {
            0.0
        }
    }

    #[inline]
    pub(crate) fn sp_rho(&self, d: usize, enabled: bool) -> f64 {
        if enabled {
            phase_rho(self.sp_mass[d], 400.0, 0.85)
        } else {
            0.0
        }
    }

    #[inline]
    pub(crate) fn dend_rho(&self, enabled: bool) -> f64 {
        if !enabled {
            0.0
        } else {
            let mx = self
                .ch_mass
                .iter()
                .chain(self.sp_mass.iter())
                .copied()
                .fold(0.0f64, f64::max);
            phase_rho(mx, 400.0, 0.85)
        }
    }

    #[inline]
    pub(crate) fn total_mass(&self) -> f64 {
        self.ch_mass.iter().sum::<f64>() + self.sp_mass.iter().sum::<f64>()
    }

    #[inline]
    pub(crate) fn ch_maturity(&self, c: usize) -> f64 {
        self.ch_mass[c] / (self.ch_mass[c] + 64.0)
    }

    #[inline]
    pub(crate) fn sp_maturity(&self, d: usize) -> f64 {
        self.sp_mass[d] / (self.sp_mass[d] + 64.0)
    }

    #[inline]
    pub(crate) fn pred_v(&self, c: usize, raw_obs: &[f64], z: &[f64]) -> f64 {
        self.rls_v[c].pred(raw_obs, z)
    }

    #[inline]
    pub(crate) fn pred_sp(&self, d: usize, raw_obs: &[f64], z_sp: &[f64]) -> f64 {
        self.rls_sp[d].pred_masked(raw_obs, z_sp, d)
    }

    #[inline]
    pub(crate) fn pred_d_coord(&self, c: usize, raw_obs: &[f64], z: &[f64], i: usize) -> f64 {
        self.rls_d[c].get(i).map_or(0.0, |h| h.pred(raw_obs, z))
    }

    #[inline]
    pub(crate) fn pred_d_dot(&self, c: usize, raw_obs: &[f64], z: &[f64], u: &[f64]) -> f64 {
        let mut s = 0.0;
        for (i, h) in self.rls_d[c].iter().enumerate() {
            let ui = u.get(i).copied().unwrap_or(0.0);
            if ui.abs() > 1e-18 {
                s += ui * h.pred(raw_obs, z);
            }
        }
        s
    }

    #[inline]
    pub(crate) fn pred_j(&self, raw_obs: &[f64], z: &[f64]) -> f64 {
        self.rls_j.pred(raw_obs, z)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spatial_z_with_bus(
        &self,
        nobs_masked: &[f64],
        mask_d: usize,
        lat_off: usize,
        lat_stride: usize,
        ad: usize,
        sp_peers: &[(usize, usize)],
        self_m: usize,
        bus_d: &[f64],
        z_out: &mut [f64],
        mut tu_out: Option<&mut [f64]>,
        mut tv_out: Option<&mut [f64]>,
        mut g_out: Option<&mut [f64]>,
    ) {
        let has_bus = !bus_d.is_empty();
        for (j, u) in self.units.iter().enumerate() {
            let mut du = u.dot_obs_masked(&u.w, nobs_masked, mask_d);
            let mut dv = u.dot_obs_masked(&u.v, nobs_masked, mask_d);
            let mut dq = u.dot_obs_masked(&u.q, nobs_masked, mask_d);
            if has_bus {
                for &(ms, c_s) in sp_peers {
                    if ms == self_m || c_s == mask_d {
                        continue;
                    }
                    let boff = ms * lat_stride + ad;
                    let woff = lat_off + boff;
                    for k2 in 0..2 {
                        let bv = bus_d[boff + k2];
                        if bv != 0.0 {
                            du += u.w[woff + k2] * bv;
                            dv += u.v[woff + k2] * bv;
                            dq += u.q[woff + k2] * bv;
                        }
                    }
                }
            }
            let (tu, tv, g) = (du.tanh(), dv.tanh(), sigmoid(dq));
            z_out[j] = g * tu * tv;
            if let Some(ref mut out) = tu_out {
                out[j] = tu;
            }
            if let Some(ref mut out) = tv_out {
                out[j] = tv;
            }
            if let Some(ref mut out) = g_out {
                out[j] = g;
            }
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct AsmRt {
    pub(crate) z: Vec<f64>,
    pub(crate) prev_z: Vec<f64>,
    pub(crate) du: Vec<f64>,
    pub(crate) dv: Vec<f64>,
    pub(crate) dq: Vec<f64>,
    pub(crate) tu: Vec<f64>,
    pub(crate) tv: Vec<f64>,
    pub(crate) g: Vec<f64>,
    pub(crate) elig_j: Vec<f64>,
}

impl AsmRt {
    pub(crate) fn new(nu: usize, od: usize) -> Self {
        let d = 1 + od + nu;
        Self {
            z: vec![0.0; nu],
            prev_z: vec![0.0; nu],
            du: vec![0.0; nu],
            dv: vec![0.0; nu],
            dq: vec![0.0; nu],
            tu: vec![0.0; nu],
            tv: vec![0.0; nu],
            g: vec![0.0; nu],
            elig_j: vec![0.0; d],
        }
    }

    pub(crate) fn reset_states(&mut self) {
        self.z.fill(0.0);
        self.prev_z.fill(0.0);
        self.du.fill(0.0);
        self.dv.fill(0.0);
        self.dq.fill(0.0);
        self.tu.fill(0.0);
        self.tv.fill(0.0);
        self.g.fill(0.0);
        self.elig_j.fill(0.0);
    }
}

#[derive(Clone)]
pub(crate) struct FastRollout {
    pub(crate) receptors: ReceptorBank,
    pub(crate) active_ids: Vec<usize>,
    pub(crate) z_act: Vec<Vec<f64>>,
    pub(crate) act_ch: Vec<Vec<f64>>,
    pub(crate) act_d_ch: Vec<Vec<Vec<f64>>>,
    pub(crate) obs: Vec<f64>,
    pub(crate) norm_obs: Vec<f64>,
}

pub(crate) struct SpatialPreEval {
    pub(crate) p0: Vec<f64>,
    pub(crate) acts: Vec<Vec<f64>>,
    pub(crate) drives: Vec<Vec<f64>>,
    pub(crate) pred_m: Vec<Vec<f64>>,
    pub(crate) pred_tot: Vec<f64>,
    pub(crate) act_sum: Vec<f64>,
    pub(crate) pred_ens: Vec<f64>,
    pub(crate) sp_peers: Vec<(usize, usize)>,
    pub(crate) bus_d: Vec<Vec<f64>>,
}
