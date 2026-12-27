//! Anonymous peer propagation, read-only valuation/lesion probing, Thompson exploration,
//! continuous-time fast rollout, and diagnostics for `MetaPhasePoolAgent`.

use super::units::{FastRollout, PeerSlot, SpatialPreEval};
use super::{
    BASE_BETA, BASE_INHIB, MAX_UNITS_PER_ASM, MetaPhaseModel, MetaPhasePoolAgent, MetaPhaseRuntime,
    MetaPhaseStats, N_LAT_PASSES, PeerLesion, RLS_P_INIT, THOMPSON_SCALE, clamp_dt, gate_act,
    next_gauss, next_u64, sigmoid,
};

impl MetaPhasePoolAgent {
    pub(crate) fn acts_from_drives(drives: &[f64], k_active: usize, beta: f64) -> (f64, Vec<f64>) {
        let k = drives.len();
        let mut order: Vec<(usize, f64)> = drives.iter().copied().enumerate().collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut act = vec![0.0; k];
        let mut act_sum = 0.0f64;
        for &(m, sc) in order.iter().take(k_active.clamp(1, k)) {
            let am = gate_act(sc, beta);
            if am > 0.0 {
                act[m] = am;
                act_sum += am;
            }
        }
        if act_sum > 1.0 {
            let inv = 1.0 / act_sum;
            for a in &mut act {
                *a *= inv;
            }
            act_sum = 1.0;
        }
        ((1.0 - act_sum).clamp(0.0, 1.0), act)
    }

    pub(crate) fn channel_activities(
        model: &MetaPhaseModel,
        rt: &MetaPhaseRuntime,
        c: usize,
    ) -> (f64, Vec<f64>, Vec<f64>) {
        let drives_raw = rt.h_reflex[c].clone();
        let (p0, act) =
            Self::acts_from_drives(&drives_raw, model.cfg.k_active, BASE_BETA * BASE_INHIB);
        (p0, act, drives_raw)
    }

    pub(crate) fn all_activities(
        model: &MetaPhaseModel,
        rt: &MetaPhaseRuntime,
    ) -> (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let mut p0s = Vec::with_capacity(model.n_ch);
        let mut acts = Vec::with_capacity(model.n_ch);
        let mut drives = Vec::with_capacity(model.n_ch);
        for c in 0..model.n_ch {
            let (p0, a, d) = Self::channel_activities(model, rt, c);
            p0s.push(p0);
            acts.push(a);
            drives.push(d);
        }
        (p0s, acts, drives)
    }

    #[inline]
    pub(crate) fn action_gate_mat(rt: &MetaPhaseRuntime, c: usize) -> Vec<Vec<f64>> {
        rt.h_act[c]
            .iter()
            .map(|row| row.iter().map(|&hd| gate_act(hd, BASE_BETA)).collect())
            .collect()
    }

    #[inline]
    pub(crate) fn pred_d_gated_dot(
        asm: &super::units::WorldAsm,
        c: usize,
        norm_obs: &[f64],
        z: &[f64],
        u: &[f64],
        gates_m: &[f64],
    ) -> f64 {
        let mut s = 0.0;
        for (a, h) in asm.rls_d[c].iter().enumerate() {
            let ua = u.get(a).copied().unwrap_or(0.0);
            let ga = gates_m.get(a).copied().unwrap_or(0.0);
            if ua.abs() > 1e-18 && ga > 1e-6 {
                s += ua * ga * h.pred(norm_obs, z);
            }
        }
        s
    }

    /// Anonymous crystallized peers: each assembly with `ch_mass[uc] >= 64` and/or greedy-assigned
    /// dominant `sp_mass[d] >= 64` owns its contiguous block `[owner*lat_stride ..]`.
    pub(crate) fn active_peers(model: &MetaPhaseModel) -> Vec<PeerSlot> {
        if !model.cfg.enable_crystal_bus {
            return Vec::new();
        }
        let (od, k, uc) = (model.cfg.obs_dim, model.asms.len(), model.cfg.obs_dim);
        let mut sp_owner_of: Vec<Option<usize>> = vec![None; k];
        if model.sp_enabled {
            let mut ch_order: Vec<(usize, f64)> = (0..od)
                .filter(|&d| model.sp_stats[d].n >= 16)
                .filter_map(|d| {
                    let mx = model
                        .asms
                        .iter()
                        .map(|a| a.sp_mass[d])
                        .fold(0.0f64, f64::max);
                    (mx >= 64.0).then_some((d, mx))
                })
                .collect();
            ch_order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for (d, _) in ch_order {
                let best_m = model
                    .asms
                    .iter()
                    .enumerate()
                    .filter(|&(m, a)| sp_owner_of[m].is_none() && a.sp_mass[d] >= 64.0)
                    .max_by(|a, b| {
                        a.1.sp_mass[d]
                            .total_cmp(&b.1.sp_mass[d])
                            .then_with(|| b.0.cmp(&a.0))
                    })
                    .map(|(m, _)| m);
                if let Some(m) = best_m {
                    sp_owner_of[m] = Some(d);
                }
            }
        }
        let mut out = Vec::new();
        for (m, a) in model.asms.iter().enumerate() {
            let has_util = a.ch_mass[uc] >= 64.0;
            let sp_ch = sp_owner_of[m];
            if has_util || sp_ch.is_some() {
                out.push(PeerSlot {
                    owner: m,
                    has_util,
                    sp_ch,
                });
            }
        }
        out
    }

    #[inline]
    pub(crate) fn spatial_peer_list(peers: &[PeerSlot]) -> Vec<(usize, usize)> {
        peers
            .iter()
            .filter_map(|p| p.sp_ch.map(|d| (p.owner, d)))
            .collect()
    }

    /// Root-masked multi-hop spatial peer bus for target channel `mask_d` using strictly read-only
    /// pre-step `sp_x2_pre` and causal hold-out invariance `val_dep` (`theta_{t-1}` only -> BIT-EXACT
    /// `0.0` same-frame target leak and zero cross-peer `sp_x2` reflow!).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_masked_spatial_bus(
        model: &MetaPhaseModel,
        sp_x2_pre: &[[f64; 2]],
        sp_peers: &[(usize, usize)],
        obs: &[f64],
        obs_present: &[bool],
        nobs: &[f64],
        mask_d: usize,
        lesion: PeerLesion,
    ) -> Vec<f64> {
        if lesion.cut_all_lateral || lesion.cut_spatial_to_spatial {
            return Vec::new();
        }
        let has_other = sp_peers
            .iter()
            .any(|&(_, cs)| cs != mask_d && obs_present.get(cs).copied().unwrap_or(true));
        if !has_other {
            return Vec::new();
        }
        let (od, ad, k, nu, lat_off, lat_stride) = (
            model.cfg.obs_dim,
            model.cfg.act_dim,
            model.asms.len(),
            model.cfg.units_per_asm,
            model.lat_off,
            model.lat_stride,
        );
        let mut obs_m = vec![0.0; od];
        let mut nobs_m = vec![0.0; od];
        for i in 0..od {
            if i != mask_d && obs_present.get(i).copied().unwrap_or(true) {
                obs_m[i] = obs.get(i).copied().unwrap_or(0.0).clamp(-1.0, 1.0);
                nobs_m[i] = nobs.get(i).copied().unwrap_or(0.0);
            }
        }
        let mut bus = vec![0.0; k * lat_stride];
        let n_passes = if sp_peers.len() >= 2 { N_LAT_PASSES } else { 1 };
        let mut z_sp = [0.0f64; MAX_UNITS_PER_ASM];
        let mut z_pos = [0.0f64; MAX_UNITS_PER_ASM];
        let mut z_neg = [0.0f64; MAX_UNITS_PER_ASM];
        let mut val_dep = vec![0.0f64; sp_peers.len()];
        let d_idx = 1 + mask_d;
        for (pi, &(ms, c_s)) in sp_peers.iter().enumerate() {
            if c_s == mask_d || !obs_present.get(c_s).copied().unwrap_or(true) {
                continue;
            }
            let cs = &model.sp_stats[c_s];
            if cs.n < 16 || cs.var <= 1e-24 {
                continue;
            }
            let asm = &model.asms[ms];
            for (j, u) in asm.units.iter().enumerate() {
                let du0 = u.dot_obs_masked(&u.w, &nobs_m, mask_d);
                let dv0 = u.dot_obs_masked(&u.v, &nobs_m, mask_d);
                let dq0 = u.dot_obs_masked(&u.q, &nobs_m, mask_d);
                let (wd, vd, qd) = (u.w[d_idx], u.v[d_idx], u.q[d_idx]);
                z_pos[j] = sigmoid(dq0 + qd) * (du0 + wd).tanh() * (dv0 + vd).tanh();
                z_neg[j] = sigmoid(dq0 - qd) * (du0 - wd).tanh() * (dv0 - vd).tanh();
            }
            let w_lin_d = asm.rls_sp[c_s].w.get(d_idx).copied().unwrap_or(0.0);
            let p_pos = asm.pred_sp(c_s, &nobs_m, &z_pos[..nu]) + w_lin_d;
            let p_neg = asm.pred_sp(c_s, &nobs_m, &z_neg[..nu]) - w_lin_d;
            let sd_c = cs.var.max(cs.var_slow).max(1e-24).sqrt();
            let dep = (0.5 * (p_pos - p_neg)).abs() / sd_c;
            val_dep[pi] = (-6.0 * dep * dep).exp();
        }
        for _ in 0..n_passes {
            let mut next_bus = vec![0.0; k * lat_stride];
            for (pi, &(ms, c_s)) in sp_peers.iter().enumerate() {
                let vd = val_dep[pi];
                if c_s == mask_d || vd <= 1e-3 || !obs_present.get(c_s).copied().unwrap_or(true) {
                    continue;
                }
                let cs = &model.sp_stats[c_s];
                if cs.n < 16 || cs.var <= 1e-24 {
                    continue;
                }
                model.asms[ms].spatial_z_with_bus(
                    &nobs_m,
                    c_s,
                    lat_off,
                    lat_stride,
                    ad,
                    sp_peers,
                    ms,
                    &bus,
                    &mut z_sp[..nu],
                    None,
                    None,
                    None,
                );
                let pred_raw = cs.origin + model.asms[ms].pred_sp(c_s, &nobs_m, &z_sp[..nu]);
                let var_c = cs.var.max(cs.var_slow).max(1e-24);
                let dy_p = obs_m[c_s] - pred_raw;
                let dy_m = obs_m[c_s] - cs.mean;
                let v_raw = ((dy_p * dy_p - dy_m * dy_m) / (2.0 * var_c)).clamp(0.0, 3.0);
                let r_raw = (dy_p / var_c.sqrt()).clamp(-3.0, 3.0);
                let off = ms * lat_stride + ad;
                next_bus[off] = vd * (v_raw / sp_x2_pre[ms][0].sqrt().max(0.25)).clamp(0.0, 1.5);
                next_bus[off + 1] =
                    vd * (r_raw / sp_x2_pre[ms][1].sqrt().max(0.25)).clamp(-1.5, 1.5);
            }
            bus = next_bus;
        }
        bus
    }

    /// Read-only multi-hop within-frame spatial self-prediction strictly under pre-update `theta_{t-1}`.
    pub(crate) fn eval_spatial_pre(
        model: &MetaPhaseModel,
        rt: &MetaPhaseRuntime,
        next_obs_clamped: &[f64],
        next_obs_present: &[bool],
        next_nobs: &[f64],
    ) -> SpatialPreEval {
        let (od, ad, k, nu, lat_off, lat_stride) = (
            model.cfg.obs_dim,
            model.cfg.act_dim,
            model.asms.len(),
            model.cfg.units_per_asm,
            model.lat_off,
            model.lat_stride,
        );
        let peers = Self::active_peers(model);
        let sp_peers = Self::spatial_peer_list(&peers);
        let mut p0_sp = Vec::with_capacity(od);
        let mut acts_sp = Vec::with_capacity(od);
        let mut drives_sp = Vec::with_capacity(od);
        for d in 0..od {
            let dr = rt.h_reflex_sp[d].clone();
            let (p0, act) = Self::acts_from_drives(&dr, 1, BASE_BETA * BASE_INHIB);
            p0_sp.push(p0);
            acts_sp.push(act);
            drives_sp.push(dr);
        }
        let mut pred_m = vec![vec![0.0; k]; od];
        let mut pred_tot = vec![0.0; od];
        let mut act_sum = vec![0.0; od];
        let mut pred_ens = vec![0.0; od];
        let mut bus_d = vec![Vec::new(); od];
        let mut z_sp_buf = [0.0f64; MAX_UNITS_PER_ASM];
        let mut nobs_m = vec![0.0; od];
        for d in 0..od {
            if !next_obs_present.get(d).copied().unwrap_or(true) {
                continue;
            }
            bus_d[d] = Self::build_masked_spatial_bus(
                model,
                &rt.sp_bus_x2,
                &sp_peers,
                next_obs_clamped,
                next_obs_present,
                next_nobs,
                d,
                PeerLesion::default(),
            );
            nobs_m.copy_from_slice(next_nobs);
            nobs_m[d] = 0.0;
            let cs = &model.sp_stats[d];
            let mut pt = 0.0f64;
            let mut asum = 0.0f64;
            for m in 0..k {
                let pm = if model.asms[m].sp_updates[d] == 0 {
                    0.0
                } else {
                    model.asms[m].spatial_z_with_bus(
                        &nobs_m,
                        d,
                        lat_off,
                        lat_stride,
                        ad,
                        &sp_peers,
                        m,
                        &bus_d[d],
                        &mut z_sp_buf[..nu],
                        None,
                        None,
                        None,
                    );
                    model.asms[m].pred_sp(d, &nobs_m, &z_sp_buf[..nu])
                };
                pred_m[d][m] = pm;
                pt += acts_sp[d][m] * pm;
                asum += acts_sp[d][m];
            }
            pred_tot[d] = pt;
            act_sum[d] = asum;
            let tot_act = asum.clamp(0.0, 1.0);
            pred_ens[d] = tot_act * (cs.origin + pt) + (1.0 - tot_act) * cs.mean;
        }
        SpatialPreEval {
            p0: p0_sp,
            acts: acts_sp,
            drives: drives_sp,
            pred_m,
            pred_tot,
            act_sum,
            pred_ens,
            sp_peers,
            bus_d,
        }
    }

    pub fn stats(&self) -> MetaPhaseStats {
        let (od, k, uc, ph) = (
            self.model.cfg.obs_dim,
            self.model.asms.len(),
            self.model.cfg.obs_dim,
            self.model.cfg.enable_phase_transition,
        );
        let (p0s, acts, _) = Self::all_activities(&self.model, &self.rt);
        let act_d_u = Self::action_gate_mat(&self.rt, uc);
        let util_act_gate = (0..k)
            .map(|m| {
                let gmax = act_d_u[m].iter().copied().fold(0.0f64, f64::max);
                acts[uc][m] * gmax
            })
            .fold(0.0f64, f64::max);
        let channel_r2: Vec<f64> = (0..self.model.n_ch)
            .map(|c| self.model.ch_stats[c].r2())
            .collect();
        let spatial_r2: Vec<f64> = if self.model.sp_enabled {
            (0..od).map(|d| self.model.sp_stats[d].r2()).collect()
        } else {
            vec![0.0; od]
        };
        let mean_sens_r2 = if od == 0 {
            0.0
        } else {
            channel_r2[..od].iter().sum::<f64>() / od as f64
        };
        let mean_spatial_r2 = if od == 0 {
            0.0
        } else {
            spatial_r2.iter().sum::<f64>() / od as f64
        };
        let (mut sr_w, mut sr_sum, mut ur_w, mut ur_sum) = (0.0, 0.0, 0.0, 0.0);
        for c in 0..od {
            for m in 0..k {
                if acts[c][m] >= 0.10 {
                    sr_w += acts[c][m];
                    sr_sum += acts[c][m] * self.model.asms[m].ch_rho(c, ph);
                }
            }
        }
        for m in 0..k {
            if acts[uc][m] >= 0.10 {
                ur_w += acts[uc][m];
                ur_sum += acts[uc][m] * self.model.asms[m].ch_rho(uc, ph);
            }
        }
        let (mut n_so, mut n_uo, mut n_jt) = (0usize, 0usize, 0usize);
        for m in 0..k {
            let hs = (0..od).any(|c| self.model.asms[m].ch_mass[c] >= 16.0)
                || self.model.asms[m].sp_mass.iter().any(|&v| v >= 16.0);
            let hu = self.model.asms[m].ch_mass[uc] >= 16.0;
            match (hs, hu) {
                (true, false) => n_so += 1,
                (false, true) => n_uo += 1,
                (true, true) => n_jt += 1,
                _ => {}
            }
        }
        let peers = Self::active_peers(&self.model);
        let sp_senders = peers.iter().filter(|p| p.sp_ch.is_some()).count();
        let active_lateral_senders: usize = peers
            .iter()
            .map(|p| usize::from(p.has_util) + usize::from(p.sp_ch.is_some()) * 2)
            .sum();
        let asm_util_mass: Vec<f64> = self.model.asms.iter().map(|a| a.ch_mass[uc]).collect();
        let max_elig_j = self
            .rt
            .asm_rt
            .iter()
            .flat_map(|a| a.elig_j.iter())
            .map(|v| v.abs())
            .fold(0.0f64, f64::max);
        MetaPhaseStats {
            step: self.model.step,
            sim_time: self.model.sim_time,
            null_prob: p0s[uc],
            active_util: acts[uc].iter().filter(|&&v| v >= 0.15).count(),
            util_act_gate,
            channel_r2,
            spatial_r2,
            mean_sens_r2,
            mean_spatial_r2,
            util_r2: self.model.ch_stats[uc].r2(),
            util_r2_v: self.model.ch_stats[uc].r2_v(),
            util_r2_d: self.model.ch_stats[uc].r2_d_inc(),
            active_rho_sens: if sr_w > 1e-6 { sr_sum / sr_w } else { f64::NAN },
            active_rho_util: if ur_w > 1e-6 { ur_sum / ur_w } else { f64::NAN },
            active_lateral_senders,
            active_spatial_senders: sp_senders,
            asm_util_mass,
            n_sens_only: n_so,
            n_util_only: n_uo,
            n_joint: n_jt,
            confirmed_per_ch: (0..self.model.n_ch)
                .map(|c| {
                    (0..k)
                        .filter(|&m| self.model.asms[m].ch_mass[c] >= 16.0)
                        .count()
                })
                .collect(),
            applied_spont: self.rt.last_eff_spont,
            max_elig_j,
        }
    }

    /// Single source of truth for real-deployment ensemble blending shared between `step.rs`
    /// settlement (`pred_ens`) and read-only fixed-origin / deployed reward queries.
    #[inline]
    pub(crate) fn deploy_ens_pred(origin: f64, mean: f64, pred_dep_tot: f64, act_sum: f64) -> f64 {
        let tot_act = act_sum.clamp(0.0, 1.0);
        tot_act * (origin + pred_dep_tot) + (1.0 - tot_act) * mean
    }

    /// Read-only fixed-origin absolute reward prediction for action `act` at `(obs = 0, z = 0)`,
    /// sharing the exact `deploy_ens_pred` blending equation used during real settlement (`step.rs`).
    pub fn query_fixed_origin_abs_pred(&self, act: usize) -> f64 {
        let (uc, k) = (self.model.cfg.obs_dim, self.model.asms.len());
        let (_, acts, _) = Self::channel_activities(&self.model, &self.rt, uc);
        let acts_d = Self::action_gate_mat(&self.rt, uc);
        let cs = &self.model.ch_stats[uc];
        let mut pred_dep_tot = 0.0;
        let mut act_sum = 0.0;
        for m in 0..k {
            let am = acts[m];
            act_sum += am;
            if am <= 1e-9 {
                continue;
            }
            let v0 = self.model.asms[m].rls_v[uc].w[0];
            let ga = acts_d[m].get(act).copied().unwrap_or(0.0);
            let d0 = self.model.asms[m].rls_d[uc]
                .get(act)
                .map_or(0.0, |h| h.w[0]);
            pred_dep_tot += am * (v0 + ga * d0);
        }
        Self::deploy_ens_pred(cs.origin, cs.mean, pred_dep_tot, act_sum)
    }

    /// Read-only live deployed reward prediction for action vector `u` using the exact same
    /// `deploy_ens_pred` equation executed in `step_transition_masked_dt`.
    pub fn query_deployed_reward_pred(&self, u: &[f64]) -> f64 {
        let (uc, k) = (self.model.cfg.obs_dim, self.model.asms.len());
        let (_, acts, _) = Self::channel_activities(&self.model, &self.rt, uc);
        let acts_d = Self::action_gate_mat(&self.rt, uc);
        let cs = &self.model.ch_stats[uc];
        let mut pred_dep_tot = 0.0;
        let mut act_sum = 0.0;
        for m in 0..k {
            let am = acts[m];
            act_sum += am;
            if am <= 1e-9 {
                continue;
            }
            let vm = self.model.asms[m].pred_v(uc, &self.rt.last_norm_obs, &self.rt.asm_rt[m].z);
            let dm_dep = Self::pred_d_gated_dot(
                &self.model.asms[m],
                uc,
                &self.rt.last_norm_obs,
                &self.rt.asm_rt[m].z,
                u,
                &acts_d[m],
            );
            pred_dep_tot += am * (vm + dm_dep);
        }
        Self::deploy_ens_pred(cs.origin, cs.mean, pred_dep_tot, act_sum)
    }

    /// Read-only action-`act` effective deployment gate (`max_m acts[uc][m] * gate_act(h_act[uc][m][act])`).
    pub fn query_action_gate(&self, act: usize) -> f64 {
        let (uc, k) = (self.model.cfg.obs_dim, self.model.asms.len());
        let (_, acts, _) = Self::channel_activities(&self.model, &self.rt, uc);
        let acts_d = Self::action_gate_mat(&self.rt, uc);
        (0..k)
            .map(|m| acts[m] * acts_d[m].get(act).copied().unwrap_or(0.0))
            .fold(0.0f64, f64::max)
    }

    /// Read-only action-0/a `D` intercept vector across active assemblies (for fixed-origin audits).
    pub fn query_action_intercept(&self, act: usize) -> f64 {
        let (uc, k) = (self.model.cfg.obs_dim, self.model.asms.len());
        let (_, acts, _) = Self::channel_activities(&self.model, &self.rt, uc);
        let act_sum: f64 = acts.iter().sum();
        if act_sum <= 1e-6 {
            return 0.0;
        }
        (0..k)
            .map(|m| {
                let d0 = self.model.asms[m].rls_d[uc]
                    .get(act)
                    .map_or(0.0, |h| h.w[0]);
                (acts[m] / act_sum) * d0
            })
            .sum()
    }

    pub(crate) fn estimate_pi_from_q(
        model: &MetaPhaseModel,
        q_vals: &[f64],
    ) -> (Vec<f64>, Option<usize>) {
        let ad = model.cfg.act_dim;
        if ad == 1 {
            return (vec![model.act_ema[0]], None);
        }
        let mut seen_cnt = 0usize;
        let mut ema_sum = 0.0f64;
        for a in 0..ad {
            if model.act_seen[a] > 0 {
                seen_cnt += 1;
                ema_sum += model.act_ema[a].max(0.0);
            }
        }
        let mut best_a = None;
        let (mut top1, mut top2) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        let mut top1_idx = 0usize;
        for (a, &v) in q_vals.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            if v > top1 {
                top2 = top1;
                top1 = v;
                top1_idx = a;
            } else if v > top2 {
                top2 = v;
            }
        }
        let q_tol = 1e-9 * model.ch_stats[model.cfg.obs_dim].var.max(1e-24).sqrt();
        if top1.is_finite() && (top1 - top2) > q_tol {
            best_a = Some(top1_idx);
        }
        let mut pi = vec![0.0; ad];
        if seen_cnt == 0 {
            return (pi, best_a);
        }
        if seen_cnt == 1 {
            for a in 0..ad {
                if model.act_seen[a] > 0 {
                    pi[a] = 1.0;
                }
            }
            return (pi, best_a);
        }
        if let Some(ba) = best_a {
            if model.act_seen[ba] > 0 && model.greedy_n >= 8 {
                let p_best = model.greedy_match_ema.clamp(1.0 / seen_cnt as f64, 0.99);
                let p_other = (1.0 - p_best) / (seen_cnt - 1) as f64;
                for a in 0..ad {
                    if model.act_seen[a] > 0 {
                        pi[a] = if a == ba { p_best } else { p_other };
                    }
                }
                return (pi, best_a);
            }
        }
        if ema_sum > 1e-12 {
            for a in 0..ad {
                if model.act_seen[a] > 0 {
                    pi[a] = model.act_ema[a].max(0.0) / ema_sum;
                }
            }
        } else {
            let u = 1.0 / seen_cnt as f64;
            for a in 0..ad {
                if model.act_seen[a] > 0 {
                    pi[a] = u;
                }
            }
        }
        (pi, best_a)
    }

    /// Unified read-only continuous-time action-vector valuation (linear `O(d * |candidates|)`).
    pub fn query_action_values_dt(
        &self,
        candidates: &[&[f64]],
        depth: usize,
        dt_in: f64,
    ) -> Vec<f64> {
        self.query_action_values_lesioned_dt(candidates, depth, dt_in, PeerLesion::default())
    }

    /// Unified read-only valuation & rollout under arbitrary `PeerLesion` (shares the exact same
    /// per-action gated `eval_r0`, multi-step `FastRollout`, and TD future value path as normal
    /// inference; `PeerLesion::default()` and functionally identical `Some(N_LAT_PASSES)` are
    /// bit-exact identical).
    pub fn query_action_values_lesioned_dt(
        &self,
        candidates: &[&[f64]],
        depth: usize,
        dt_in: f64,
        lesion: PeerLesion,
    ) -> Vec<f64> {
        let dt = clamp_dt(dt_in);
        let (od, ad, k, uc) = (
            self.model.cfg.obs_dim,
            self.model.cfg.act_dim,
            self.model.asms.len(),
            self.model.cfg.obs_dim,
        );
        if candidates.is_empty() {
            return Vec::new();
        }
        let acts_d: Vec<Vec<Vec<f64>>> = (0..self.model.n_ch)
            .map(|c| Self::action_gate_mat(&self.rt, c))
            .collect();

        let z_lesioned_owned: Option<Vec<Vec<f64>>> = if lesion.is_noop() {
            None
        } else {
            let (act_off, lat_off, lat_stride) = (
                self.model.act_off,
                self.model.lat_off,
                self.model.lat_stride,
            );
            let obs_end = 1 + od;
            let peers = if lesion.cut_all_lateral {
                Vec::new()
            } else {
                Self::active_peers(&self.model)
            };
            let mut x2_ro = self.rt.sp_bus_x2.clone();
            let bus = Self::propagate_peers_lesioned(
                &self.model,
                &peers,
                &mut x2_ro,
                &self.rt.last_obs,
                &self.rt.last_obs_present,
                &self.rt.last_norm_obs,
                &self.rt.last_delayed,
                &self.rt.last_u,
                self.rt.last_dt,
                false,
                lesion,
                |ms| Some(self.rt.asm_rt[ms].prev_z.clone()),
            );
            let s1 = Self::build_input(
                &self.model,
                &self.rt.last_norm_obs,
                &self.rt.last_delayed,
                &bus,
                &self.rt.last_u,
            );
            let zs = (0..k)
                .map(|m| {
                    self.model.asms[m]
                        .units
                        .iter()
                        .enumerate()
                        .map(|(j, u)| {
                            u.step_active(
                                &s1,
                                obs_end,
                                act_off,
                                lat_off,
                                lat_stride,
                                &peers,
                                Some(m),
                                self.rt.asm_rt[m].prev_z[j],
                                self.rt.last_dt,
                            )
                        })
                        .collect()
                })
                .collect();
            Some(zs)
        };
        let (_, acts, _) = Self::all_activities(&self.model, &self.rt);
        let z_of = |m: usize| -> &[f64] {
            match &z_lesioned_owned {
                Some(zs) => &zs[m],
                None => &self.rt.asm_rt[m].z,
            }
        };

        let eval_r0 = |u: &[f64]| -> f64 {
            (0..k)
                .filter_map(|m| {
                    let am = acts[uc][m];
                    (am > 1e-6).then(|| {
                        am * Self::pred_d_gated_dot(
                            &self.model.asms[m],
                            uc,
                            &self.rt.last_norm_obs,
                            z_of(m),
                            u,
                            &acts_d[uc][m],
                        )
                    })
                })
                .sum()
        };

        let d_steps = depth.clamp(1, 3);
        let etd = self.model.cfg.enable_td;
        let has_sens_ctrl = (0..od).any(|d| {
            self.model.ch_stats[d].r2() > 0.05
                && (0..k).any(|m| {
                    acts[d][m] * acts_d[d][m].iter().copied().fold(0.0f64, f64::max) > 1e-6
                })
        });
        let need_future = has_sens_ctrl && (etd || d_steps > 1);
        if !need_future {
            return candidates.iter().map(|u| eval_r0(u)).collect();
        }

        let active_ids: Vec<usize> = (0..k)
            .filter(|&m| (0..self.model.n_ch).any(|c| acts[c][m] > 1e-3))
            .collect();
        if active_ids.is_empty() {
            return vec![0.0; candidates.len()];
        }
        let z_act: Vec<Vec<f64>> = active_ids.iter().map(|&m| z_of(m).to_vec()).collect();
        let act_ch: Vec<Vec<f64>> = (0..self.model.n_ch)
            .map(|c| active_ids.iter().map(|&m| acts[c][m]).collect())
            .collect();
        let act_d_ch: Vec<Vec<Vec<f64>>> = (0..self.model.n_ch)
            .map(|c| active_ids.iter().map(|&m| acts_d[c][m].clone()).collect())
            .collect();
        let root = FastRollout {
            receptors: self.rt.receptors.clone(),
            active_ids,
            z_act,
            act_ch,
            act_d_ch,
            obs: self.rt.last_obs.clone(),
            norm_obs: self.rt.last_norm_obs.clone(),
        };
        let gam = if etd {
            self.model.cfg.td_gamma.powf(dt)
        } else {
            1.0
        };
        let zero_u = vec![0.0f64; ad];

        let eval_future = |u0: &[f64]| -> f64 {
            let mut st = root.clone();
            let mut total = 0.0f64;
            let mut g_pow = gam;
            self.step_rollout_dt(&mut st, u0, dt, lesion);
            for _ in 1..d_steps {
                total += g_pow * self.eval_rollout_v(&st);
                self.step_rollout_dt(&mut st, &zero_u, dt, lesion);
                g_pow *= gam;
            }
            if etd {
                total += g_pow * self.eval_rollout_j(&st);
            }
            total
        };
        let blind_future = eval_future(&zero_u);
        candidates
            .iter()
            .map(|u| eval_r0(u) + (eval_future(u) - blind_future))
            .collect()
    }

    /// Strictly read-only frozen causal lesion query sharing the complete valuation + TD path.
    pub fn query_q_values_lesioned(&self, lesion: PeerLesion) -> Vec<f64> {
        self.query_plan_values_lesioned(1, lesion)
    }

    /// Strictly read-only frozen causal lesion multi-step plan query sharing the full rollout path.
    pub fn query_plan_values_lesioned(&self, horizon: usize, lesion: PeerLesion) -> Vec<f64> {
        let ad = self.model.cfg.act_dim;
        let basis: Vec<Vec<f64>> = (0..ad)
            .map(|a| {
                let mut v = vec![0.0; ad];
                v[a] = 1.0;
                v
            })
            .collect();
        let refs: Vec<&[f64]> = basis.iter().map(|v| v.as_slice()).collect();
        self.query_action_values_lesioned_dt(&refs, horizon.clamp(1, 3), self.rt.last_dt, lesion)
    }

    pub fn query_action_values(&self, candidates: &[&[f64]], depth: usize) -> Vec<f64> {
        self.query_action_values_dt(candidates, depth, self.rt.last_dt)
    }

    pub fn query_action_value(&self, u: &[f64], depth: usize) -> f64 {
        self.query_action_values(&[u], depth)
            .into_iter()
            .next()
            .unwrap_or(0.0)
    }

    pub fn query_q_values(&self) -> Vec<f64> {
        let ad = self.model.cfg.act_dim;
        let basis: Vec<Vec<f64>> = (0..ad)
            .map(|a| {
                let mut v = vec![0.0; ad];
                v[a] = 1.0;
                v
            })
            .collect();
        let refs: Vec<&[f64]> = basis.iter().map(|v| v.as_slice()).collect();
        self.query_action_values_dt(&refs, 1, self.rt.last_dt)
    }

    pub fn query_plan_values(&self, horizon: usize) -> Vec<f64> {
        let ad = self.model.cfg.act_dim;
        let basis: Vec<Vec<f64>> = (0..ad)
            .map(|a| {
                let mut v = vec![0.0; ad];
                v[a] = 1.0;
                v
            })
            .collect();
        let refs: Vec<&[f64]> = basis.iter().map(|v| v.as_slice()).collect();
        self.query_action_values_dt(&refs, horizon.clamp(1, 3), self.rt.last_dt)
    }

    fn candidate_post_stds(&self, candidates: &[&[f64]]) -> Vec<f64> {
        let (ad, k, uc) = (
            self.model.cfg.act_dim,
            self.model.asms.len(),
            self.model.cfg.obs_dim,
        );
        let (p0s, acts, _) = Self::all_activities(&self.model, &self.rt);
        let act_d = Self::action_gate_mat(&self.rt, uc);
        let cs = &self.model.ch_stats[uc];
        let noise_var = cs.mse.max(0.01 * cs.var).max(1e-24);
        let null_p2 = p0s[uc] * p0s[uc];
        let mut coord_qf = vec![0.0f64; ad];
        for a in 0..ad {
            let mut active_qf = 0.0f64;
            for m in 0..k {
                let g = acts[uc][m] * act_d[m][a];
                if g > 1e-6 {
                    active_qf += g
                        * g
                        * self.model.asms[m].rls_d[uc][a]
                            .quad_form(&self.rt.last_norm_obs, &self.rt.asm_rt[m].z);
                }
            }
            coord_qf[a] = active_qf + null_p2 * RLS_P_INIT;
        }
        candidates
            .iter()
            .map(|u| {
                let mut tot_qf = 0.0f64;
                for a in 0..ad {
                    let ua = u.get(a).copied().unwrap_or(0.0);
                    tot_qf += ua * ua * coord_qf[a];
                }
                (noise_var * tot_qf).sqrt()
            })
            .collect()
    }

    /// Zero-knob posterior exploration unified for BOTH discrete and continuous candidate sets.
    pub fn choose_action_vec_dt(
        &mut self,
        candidates: &[&[f64]],
        depth: usize,
        dt_in: f64,
    ) -> usize {
        let nc = candidates.len();
        if nc <= 1 {
            return 0;
        }
        let dt = clamp_dt(dt_in);
        let ad = self.model.cfg.act_dim;
        let vals = self.query_action_values_dt(candidates, depth, dt);
        let stds = self.candidate_post_stds(candidates);
        let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min_v = vals.iter().copied().fold(f64::INFINITY, f64::min);
        let q_tol = 1e-12
            * self.model.ch_stats[self.model.cfg.obs_dim]
                .var
                .max(1e-24)
                .sqrt();
        let tied = !max_v.is_finite() || (max_v - min_v).abs() <= q_tol;
        let best = vals
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i);

        let mut draws = Vec::with_capacity(nc);
        for i in 0..nc {
            draws.push(vals[i] + THOMPSON_SCALE * next_gauss(&mut self.rt.rt_rng) * stds[i]);
        }
        let pick = if tied {
            (next_u64(&mut self.rt.rt_rng) as usize) % nc
        } else {
            draws
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(i, _)| i)
        };

        let mut pi_cand = vec![1.0 / nc as f64; nc];
        if !tied && nc == 2 {
            let diff = vals[1] - vals[0];
            let s_tot =
                (THOMPSON_SCALE * THOMPSON_SCALE * (stds[0] * stds[0] + stds[1] * stds[1])).sqrt();
            let p1 = if s_tot <= 1e-18 {
                if diff > 0.0 { 1.0 } else { 0.0 }
            } else {
                sigmoid(1.702 * (diff / s_tot))
            };
            pi_cand = vec![1.0 - p1, p1];
        } else if !tied {
            let mut counts = vec![0.0; nc];
            let mut tmp_rng = self.rt.rt_rng ^ 0x51a3_c2f1;
            for _ in 0..32 {
                let mut best_s = f64::NEG_INFINITY;
                let mut best_i = 0usize;
                for i in 0..nc {
                    let s = vals[i] + THOMPSON_SCALE * next_gauss(&mut tmp_rng) * stds[i];
                    if s > best_s {
                        best_s = s;
                        best_i = i;
                    }
                }
                counts[best_i] += 1.0 / 32.0;
            }
            pi_cand = counts;
        }
        let mut mu = vec![0.0; ad];
        for (i, u) in candidates.iter().enumerate() {
            let p = pi_cand[i];
            for a in 0..ad {
                mu[a] += p * u.get(a).copied().unwrap_or(0.0);
            }
        }
        let p_best = pi_cand[best].clamp(0.0, 1.0);
        self.rt.last_eff_spont = if tied {
            1.0
        } else {
            ((1.0 - p_best) * nc as f64 / (nc - 1) as f64).clamp(0.0, 1.0)
        };
        self.rt.last_mu = Some(mu);
        pick
    }

    pub fn choose_action_dt(&mut self, horizon: usize, dt: f64) -> usize {
        let ad = self.model.cfg.act_dim;
        let basis: Vec<Vec<f64>> = (0..ad)
            .map(|a| {
                let mut v = vec![0.0; ad];
                v[a] = 1.0;
                v
            })
            .collect();
        let refs: Vec<&[f64]> = basis.iter().map(|v| v.as_slice()).collect();
        self.choose_action_vec_dt(&refs, horizon.clamp(1, 3), dt)
    }

    pub fn choose_action(&mut self, horizon: usize) -> usize {
        self.choose_action_dt(horizon, self.rt.last_dt)
    }

    #[inline]
    fn eval_rollout_v(&self, st: &FastRollout) -> f64 {
        let uc = self.model.cfg.obs_dim;
        st.active_ids
            .iter()
            .enumerate()
            .filter(|&(idx, _)| st.act_ch[uc][idx] > 1e-6)
            .map(|(idx, &m)| {
                st.act_ch[uc][idx] * self.model.asms[m].pred_v(uc, &st.norm_obs, &st.z_act[idx])
            })
            .sum()
    }

    #[inline]
    fn eval_rollout_j(&self, st: &FastRollout) -> f64 {
        let uc = self.model.cfg.obs_dim;
        st.active_ids
            .iter()
            .enumerate()
            .filter(|&(idx, _)| st.act_ch[uc][idx] > 1e-6)
            .map(|(idx, &m)| {
                st.act_ch[uc][idx] * self.model.asms[m].pred_j(&st.norm_obs, &st.z_act[idx])
            })
            .sum()
    }

    pub(crate) fn build_input(
        model: &MetaPhaseModel,
        norm_obs: &[f64],
        delayed: &[f64],
        bus: &[f64],
        pu: &[f64],
    ) -> Vec<f64> {
        let mut s = Vec::with_capacity(model.in_dim);
        s.push(1.0);
        for d in 0..model.cfg.obs_dim {
            s.push(norm_obs.get(d).copied().unwrap_or(0.0).clamp(-1.5, 1.5));
        }
        s.extend_from_slice(delayed);
        for a in 0..model.cfg.act_dim {
            s.push(pu.get(a).copied().unwrap_or(0.0).clamp(-1.5, 1.5));
        }
        s.extend_from_slice(bus);
        s
    }

    fn crystal_vec(model: &MetaPhaseModel, m: usize, norm_obs: &[f64], z: &[f64]) -> Vec<f64> {
        let (uc, ad) = (model.cfg.obs_dim, model.cfg.act_dim);
        let sd = model.ch_stats[uc].var.max(1e-24).sqrt();
        let preds: Vec<f64> = (0..ad)
            .map(|a| model.asms[m].pred_d_coord(uc, norm_obs, z, a))
            .collect();
        if ad >= 2 {
            let mean_p = preds.iter().sum::<f64>() / ad as f64;
            preds
                .into_iter()
                .map(|p| ((p - mean_p) / sd).tanh())
                .collect()
        } else {
            preds.into_iter().map(|p| (p / sd).tanh()).collect()
        }
    }

    /// Strictly read-only spatial broadcast computation using frame-start snapshot `sp_x2_pre`
    /// (P0-1 fix: ZERO cross-peer same-frame `sp_x2` reflow!). Returns `(out_v, out_r, v_raw, r_raw)`.
    #[allow(clippy::too_many_arguments)]
    fn spatial_broadcast_pair_ro(
        model: &MetaPhaseModel,
        sp_x2_pre: &[[f64; 2]],
        sp_peers: &[(usize, usize)],
        ms: usize,
        d: usize,
        obs: &[f64],
        obs_present: &[bool],
        nobs: &[f64],
        lesion: PeerLesion,
    ) -> (f64, f64, f64, f64) {
        if !model.sp_enabled
            || d >= model.cfg.obs_dim
            || !obs_present.get(d).copied().unwrap_or(true)
        {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let cs = &model.sp_stats[d];
        if cs.n < 16 || cs.var <= 1e-24 {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let (od, ad, nu, lat_off, lat_stride) = (
            model.cfg.obs_dim,
            model.cfg.act_dim,
            model.cfg.units_per_asm,
            model.lat_off,
            model.lat_stride,
        );
        let bus_d = Self::build_masked_spatial_bus(
            model,
            sp_x2_pre,
            sp_peers,
            obs,
            obs_present,
            nobs,
            d,
            lesion,
        );
        let mut nobs_m = vec![0.0; od];
        for i in 0..od {
            if i != d && obs_present.get(i).copied().unwrap_or(true) {
                nobs_m[i] = nobs[i];
            }
        }
        let mut z_sp = [0.0f64; MAX_UNITS_PER_ASM];
        model.asms[ms].spatial_z_with_bus(
            &nobs_m,
            d,
            lat_off,
            lat_stride,
            ad,
            sp_peers,
            ms,
            &bus_d,
            &mut z_sp[..nu],
            None,
            None,
            None,
        );
        let y_d = obs.get(d).copied().unwrap_or(0.0).clamp(-1.0, 1.0);
        let pred_raw = cs.origin + model.asms[ms].pred_sp(d, &nobs_m, &z_sp[..nu]);
        let var_d = cs.var.max(cs.var_slow).max(1e-24);
        let sd_d = var_d.sqrt();
        let dy_p = y_d - pred_raw;
        let dy_m = y_d - cs.mean;
        let v_raw = ((dy_p * dy_p - dy_m * dy_m) / (2.0 * var_d)).clamp(0.0, 3.0);
        let r_raw = (dy_p / sd_d).clamp(-3.0, 3.0);
        let out_v = (v_raw / sp_x2_pre[ms][0].sqrt().max(0.25)).clamp(0.0, 1.5);
        let out_r = (r_raw / sp_x2_pre[ms][1].sqrt().max(0.25)).clamp(-1.5, 1.5);
        (out_v, out_r, v_raw, r_raw)
    }

    /// Anonymous synchronous multi-hop peer propagation with frame-start `sp_x2_pre` snapshot
    /// (P0-1 fix: all peers read the identical pre-frame snapshot before any `sp_x2` update!).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn propagate_peers_lesioned<F>(
        model: &MetaPhaseModel,
        peers: &[PeerSlot],
        sp_x2: &mut [[f64; 2]],
        obs: &[f64],
        obs_present: &[bool],
        nobs: &[f64],
        delayed: &[f64],
        pu: &[f64],
        dt: f64,
        upd: bool,
        lesion: PeerLesion,
        mut prev_z_of: F,
    ) -> Vec<f64>
    where
        F: FnMut(usize) -> Option<Vec<f64>>,
    {
        let (od, ad, k, act_off, lat_off, lat_stride) = (
            model.cfg.obs_dim,
            model.cfg.act_dim,
            model.asms.len(),
            model.act_off,
            model.lat_off,
            model.lat_stride,
        );
        let obs_end = 1 + od;
        let mut bus = vec![0.0; k * lat_stride];
        if peers.is_empty() || lesion.cut_all_lateral {
            return bus;
        }
        let sp_peers = Self::spatial_peer_list(peers);
        let sp_x2_pre = sp_x2.to_vec();
        let mut sp_vals: Vec<(usize, usize, f64, f64, f64, f64)> =
            Vec::with_capacity(sp_peers.len());
        for &(ms, d) in &sp_peers {
            let (sv, sr, vr, rr) = Self::spatial_broadcast_pair_ro(
                model,
                &sp_x2_pre,
                &sp_peers,
                ms,
                d,
                obs,
                obs_present,
                nobs,
                lesion,
            );
            sp_vals.push((ms, d, sv, sr, vr, rr));
        }
        if upd {
            let dec_r = (-0.010 * dt).exp();
            for &(ms, d, _, _, vr, rr) in &sp_vals {
                if obs_present.get(d).copied().unwrap_or(true) {
                    sp_x2[ms][0] = dec_r * sp_x2_pre[ms][0] + (1.0 - dec_r) * vr * vr;
                    sp_x2[ms][1] = dec_r * sp_x2_pre[ms][1] + (1.0 - dec_r) * rr * rr;
                }
            }
        }
        let n_passes = lesion
            .max_lat_passes
            .unwrap_or(N_LAT_PASSES)
            .min(N_LAT_PASSES);
        for _pass in 0..n_passes {
            let s_pass = Self::build_input(model, nobs, delayed, &bus, pu);
            let mut next_bus = vec![0.0; k * lat_stride];
            for &(ms, _, sv, sr, _, _) in &sp_vals {
                let off = ms * lat_stride + ad;
                next_bus[off] = sv;
                next_bus[off + 1] = sr;
            }
            for &p in peers {
                if !p.has_util {
                    continue;
                }
                let Some(pz) = prev_z_of(p.owner) else {
                    continue;
                };
                let zb: Vec<f64> = model.asms[p.owner]
                    .units
                    .iter()
                    .enumerate()
                    .map(|(j, u)| {
                        u.step_active(
                            &s_pass,
                            obs_end,
                            act_off,
                            lat_off,
                            lat_stride,
                            peers,
                            Some(p.owner),
                            pz[j],
                            dt,
                        )
                    })
                    .collect();
                let cv = Self::crystal_vec(model, p.owner, nobs, &zb);
                let off = p.owner * lat_stride;
                next_bus[off..off + ad].copy_from_slice(&cv);
            }
            bus = next_bus;
        }
        bus
    }

    fn step_rollout_dt(&self, st: &mut FastRollout, u_vec: &[f64], dt_in: f64, lesion: PeerLesion) {
        let dt = clamp_dt(dt_in);
        let (od, ad, act_off, lat_off, lat_stride) = (
            self.model.cfg.obs_dim,
            self.model.cfg.act_dim,
            self.model.act_off,
            self.model.lat_off,
            self.model.lat_stride,
        );
        let obs_end = 1 + od;
        let dt_ratio = (dt / self.model.dt_ema.max(1e-4)).clamp(0.05, 4.0);
        let pred_obs: Vec<f64> = (0..od)
            .map(|d| {
                let cs = &self.model.ch_stats[d];
                let r2 = cs.r2();
                if r2 <= 0.05 {
                    cs.mean.clamp(-1.0, 1.0)
                } else {
                    let mut v_tot = 0.0f64;
                    let mut d_tot = 0.0f64;
                    for (idx, &m) in st.active_ids.iter().enumerate() {
                        let am = st.act_ch[d][idx];
                        if am <= 1e-6 {
                            continue;
                        }
                        v_tot += am * self.model.asms[m].pred_v(d, &st.norm_obs, &st.z_act[idx]);
                        d_tot += am
                            * Self::pred_d_gated_dot(
                                &self.model.asms[m],
                                d,
                                &st.norm_obs,
                                &st.z_act[idx],
                                u_vec,
                                &st.act_d_ch[d][idx],
                            );
                    }
                    let p_train = (cs.origin + v_tot + d_tot).clamp(-1.0, 1.0);
                    let p = (st.obs[d] + dt_ratio * (p_train - st.obs[d])).clamp(-1.0, 1.0);
                    (r2 * p + (1.0 - r2) * st.obs[d]).clamp(-1.0, 1.0)
                }
            })
            .collect();
        let (nobs, delayed) = st.receptors.step_encode_dt(&pred_obs, dt, false);
        let u_eff: Vec<f64> = (0..ad)
            .map(|a| {
                let mut mg = 0.0f64;
                for c in 0..self.model.n_ch {
                    for idx in 0..st.active_ids.len() {
                        mg = mg.max(st.act_ch[c][idx] * st.act_d_ch[c][idx][a]);
                    }
                }
                mg * u_vec.get(a).copied().unwrap_or(0.0)
            })
            .collect();
        let peers = if lesion.cut_all_lateral {
            Vec::new()
        } else {
            Self::active_peers(&self.model)
        };
        let mut x2_ro = self.rt.sp_bus_x2.clone();
        let all_present = vec![true; od];
        let bus = Self::propagate_peers_lesioned(
            &self.model,
            &peers,
            &mut x2_ro,
            &pred_obs,
            &all_present,
            &nobs,
            &delayed,
            &u_eff,
            dt,
            false,
            lesion,
            |ms| {
                st.active_ids
                    .iter()
                    .position(|&id| id == ms)
                    .map(|idx| st.z_act[idx].clone())
            },
        );
        let s1 = Self::build_input(&self.model, &nobs, &delayed, &bus, &u_eff);
        let mut z_next: Vec<Vec<f64>> = st.z_act.clone();
        for (idx, &m) in st.active_ids.iter().enumerate() {
            for (j, u) in self.model.asms[m].units.iter().enumerate() {
                z_next[idx][j] = u.step_active(
                    &s1,
                    obs_end,
                    act_off,
                    lat_off,
                    lat_stride,
                    &peers,
                    Some(m),
                    st.z_act[idx][j],
                    dt,
                );
            }
        }
        st.z_act = z_next;
        st.obs = pred_obs;
        st.norm_obs = nobs;
    }
}
