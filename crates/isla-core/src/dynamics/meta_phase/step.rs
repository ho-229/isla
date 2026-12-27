//! Continuous-time observation and learning step for `MetaPhasePoolAgent` (with P0-1 frame-start
//! snapshot, P0-2 deterministic-policy V/D/h_act identifiability protection, and P0-3 physical-time
//! eligibility decay + missing/terminal handling).

use super::units::MiniRls;
use super::{
    BASE_INHIB, BASE_PLAST, FIRE_THRESH, LAT_UNBORN_DEC, MAX_UNITS_PER_ASM, MEM_RHO,
    MetaPhaseModel, MetaPhasePoolAgent, MetaPhaseRuntime, PeerLesion, REST_FLOOR_GAP, RLS_P_INIT,
    TINY_NULL_BIAS, clamp_dt, lat_home_dec, sigmoid,
};

impl MetaPhasePoolAgent {
    fn advance_rt_masked_dt(
        model: &MetaPhaseModel,
        rt: &mut MetaPhaseRuntime,
        obs_opt: &[Option<f64>],
        pu: &[f64],
        dt_in: f64,
        upd: bool,
    ) {
        let dt = clamp_dt(dt_in);
        let (od, ad, act_off, lat_off, lat_stride) = (
            model.cfg.obs_dim,
            model.cfg.act_dim,
            model.act_off,
            model.lat_off,
            model.lat_stride,
        );
        let obs_end = 1 + od;
        let obs_present: Vec<bool> = (0..od)
            .map(|d| obs_opt.get(d).copied().flatten().is_some())
            .collect();
        let obs_clamped: Vec<f64> = (0..od)
            .map(|d| {
                obs_opt
                    .get(d)
                    .copied()
                    .flatten()
                    .map_or(0.0, |v| v.clamp(-1.0, 1.0))
            })
            .collect();
        let (nobs, delayed) = rt.receptors.step_encode_masked_dt(obs_opt, dt, upd);
        let peers = Self::active_peers(model);
        let prev_zs: Vec<Vec<f64>> = rt.asm_rt.iter().map(|a| a.z.clone()).collect();
        let bus = Self::propagate_peers_lesioned(
            model,
            &peers,
            &mut rt.sp_bus_x2,
            &obs_clamped,
            &obs_present,
            &nobs,
            &delayed,
            pu,
            dt,
            upd,
            PeerLesion::default(),
            |ms| Some(prev_zs[ms].clone()),
        );
        rt.c_bus = bus;
        rt.peers = peers;
        let s1 = Self::build_input(model, &nobs, &delayed, &rt.c_bus, pu);
        for (m, asm) in model.asms.iter().enumerate() {
            let art = &mut rt.asm_rt[m];
            art.prev_z.copy_from_slice(&art.z);
            for (j, u) in asm.units.iter().enumerate() {
                let mut du = u.dot_prefix(&u.w, &s1, obs_end, act_off, lat_off);
                let mut dv = u.dot_prefix(&u.v, &s1, obs_end, act_off, lat_off);
                let mut dq = u.dot_prefix(&u.q, &s1, obs_end, act_off, lat_off);
                for &p in &rt.peers {
                    if p.owner == m {
                        continue;
                    }
                    let off = lat_off + p.owner * lat_stride;
                    for idx in 0..lat_stride {
                        let bv = s1[off + idx];
                        if bv != 0.0 {
                            du += u.w[off + idx] * bv;
                            dv += u.v[off + idx] * bv;
                            dq += u.q[off + idx] * bv;
                        }
                    }
                }
                let (tu, tv, g) = (du.tanh(), dv.tanh(), sigmoid(dq));
                let z = u.from_pre_dt(du, dv, dq, art.prev_z[j], dt);
                art.du[j] = du;
                art.dv[j] = dv;
                art.dq[j] = dq;
                art.tu[j] = tu;
                art.tv[j] = tv;
                art.g[j] = g;
                art.z[j] = z;
            }
        }
        rt.last_obs = obs_clamped;
        rt.last_obs_present = obs_present;
        rt.last_norm_obs = nobs;
        rt.last_delayed = delayed;
        rt.last_s = s1;
        rt.last_dt = dt;
        rt.last_u.resize(ad, 0.0);
        for a in 0..ad {
            rt.last_u[a] = pu.get(a).copied().unwrap_or(0.0);
        }
        rt.has_obs = true;
    }

    pub fn step_observe_masked_dt(&mut self, obs_opt: &[Option<f64>], dt: f64) {
        let zero_u = vec![0.0f64; self.model.cfg.act_dim];
        Self::advance_rt_masked_dt(&self.model, &mut self.rt, obs_opt, &zero_u, dt, true);
    }

    pub fn step_observe_dt(&mut self, obs: &[f64], dt: f64) {
        let masked: Vec<Option<f64>> = (0..self.model.cfg.obs_dim)
            .map(|d| Some(obs.get(d).copied().unwrap_or(0.0)))
            .collect();
        self.step_observe_masked_dt(&masked, dt);
    }

    pub fn step_observe(&mut self, obs: &[f64]) {
        self.step_observe_dt(obs, 1.0);
    }

    pub fn step_transition(&mut self, act: usize, reward: f64, next_obs: &[f64], learn: bool) {
        self.step_transition_with_policy_dt(act, None, Some(reward), next_obs, 1.0, learn);
    }

    pub fn step_transition_opt(
        &mut self,
        act: usize,
        reward_opt: Option<f64>,
        next_obs: &[f64],
        learn: bool,
    ) {
        self.step_transition_with_policy_dt(act, None, reward_opt, next_obs, 1.0, learn);
    }

    pub fn step_transition_with_policy(
        &mut self,
        act: usize,
        pi_opt: Option<&[f64]>,
        reward_opt: Option<f64>,
        next_obs: &[f64],
        learn: bool,
    ) {
        self.step_transition_with_policy_dt(act, pi_opt, reward_opt, next_obs, 1.0, learn);
    }

    pub fn step_transition_with_policy_dt(
        &mut self,
        act: usize,
        pi_opt: Option<&[f64]>,
        reward_opt: Option<f64>,
        next_obs: &[f64],
        dt: f64,
        learn: bool,
    ) {
        let ad = self.model.cfg.act_dim;
        let mut u = vec![0.0f64; ad];
        if act < ad {
            u[act] = 1.0;
        }
        self.step_transition_vec_dt(&u, pi_opt, reward_opt, next_obs, dt, learn);
    }

    pub fn step_transition_vec(
        &mut self,
        u_in: &[f64],
        mu_opt: Option<&[f64]>,
        reward_opt: Option<f64>,
        next_obs: &[f64],
        learn: bool,
    ) {
        self.step_transition_vec_dt(u_in, mu_opt, reward_opt, next_obs, 1.0, learn);
    }

    pub fn step_transition_vec_dt(
        &mut self,
        u_in: &[f64],
        mu_opt: Option<&[f64]>,
        reward_opt: Option<f64>,
        next_obs: &[f64],
        dt_in: f64,
        learn: bool,
    ) {
        let masked: Vec<Option<f64>> = (0..self.model.cfg.obs_dim)
            .map(|d| Some(next_obs.get(d).copied().unwrap_or(0.0)))
            .collect();
        self.step_transition_masked_dt(u_in, mu_opt, reward_opt, &masked, dt_in, false, learn);
    }

    /// Full canonical transition API supporting arbitrary action vector `u_in`, optional policy
    /// mean `mu_opt`, optional reward `reward_opt`, per-channel missingness `next_obs_opt`,
    /// continuous physical elapsed time `dt_in`, explicit episodic `terminal`, and `learn`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_transition_masked_dt(
        &mut self,
        u_in: &[f64],
        mu_opt: Option<&[f64]>,
        reward_opt: Option<f64>,
        next_obs_opt: &[Option<f64>],
        dt_in: f64,
        terminal: bool,
        learn: bool,
    ) {
        let dt = clamp_dt(dt_in);
        if !self.rt.has_obs {
            if !terminal {
                self.step_observe_masked_dt(next_obs_opt, dt);
            }
            return;
        }
        let (od, ad, k, n_ch, uc, ph) = (
            self.model.cfg.obs_dim,
            self.model.cfg.act_dim,
            self.model.asms.len(),
            self.model.n_ch,
            self.model.cfg.obs_dim,
            self.model.cfg.enable_phase_transition,
        );
        let u_vec: Vec<f64> = (0..ad)
            .map(|a| u_in.get(a).copied().unwrap_or(0.0))
            .collect();
        let u_l1: f64 = u_vec.iter().map(|v| v.abs()).sum();
        let u_norm2: f64 = u_vec.iter().map(|v| v * v).sum();
        let discrete_act = if (u_l1 - 1.0).abs() <= 1e-9 {
            u_vec.iter().position(|&v| (v - 1.0).abs() <= 1e-9)
        } else {
            None
        };

        let q_pre_for_pi = if ad >= 2 {
            self.query_q_values()
        } else {
            Vec::new()
        };
        let (mu_est, best_q_pre) = Self::estimate_pi_from_q(&self.model, &q_pre_for_pi);
        let cached_mu = self.rt.last_mu.take();
        let (mu_t, z_act_vec) = if let Some(m_in) = mu_opt {
            let mu: Vec<f64> = (0..ad)
                .map(|a| m_in.get(a).copied().unwrap_or(0.0))
                .collect();
            let zv: Vec<f64> = (0..ad).map(|a| u_vec[a] - mu[a]).collect();
            (mu, zv)
        } else if let Some(cm) = cached_mu {
            let zv: Vec<f64> = (0..ad)
                .map(|a| u_vec[a] - cm.get(a).copied().unwrap_or(0.0))
                .collect();
            (cm, zv)
        } else if self.model.step == 0 {
            (u_vec.clone(), vec![0.0; ad])
        } else {
            let zv: Vec<f64> = (0..ad).map(|a| u_vec[a] - mu_est[a]).collect();
            (mu_est, zv)
        };
        let z_act_norm2: f64 = z_act_vec.iter().map(|v| v * v).sum();
        let has_unexecuted_seen =
            (0..ad).any(|a| u_vec[a].abs() <= 1e-12 && self.model.act_seen[a] > 0);
        // P0-2 identifiability split: when a deterministic policy (`z_act == 0, u != 0`) executes
        // only a subset of previously-seen actions, shared `V` and `h_reflex` are unidentifiable
        // from executed `D_a` — isolate error & withdrawal strictly to the executed coordinate(s)
        // so unexecuted actions keep bit-exact fixed-origin `V`, `D`, `Q`, and `abs_pred`!
        let isolate_det = z_act_norm2 <= 1e-12 && u_norm2 > 1e-12 && has_unexecuted_seen;

        let (p0_pre, acts_pre, drives_pre) = Self::all_activities(&self.model, &self.rt);
        let act_d_pre: Vec<Vec<Vec<f64>>> = (0..n_ch)
            .map(|c| Self::action_gate_mat(&self.rt, c))
            .collect();
        let u_load = (acts_pre[uc].iter().sum::<f64>() / self.model.cfg.k_active.max(1) as f64)
            .clamp(0.0, 1.0);
        let next_obs_present: Vec<bool> = (0..od)
            .map(|d| next_obs_opt.get(d).copied().flatten().is_some())
            .collect();
        let next_obs_clamped: Vec<f64> = (0..od)
            .map(|d| {
                next_obs_opt
                    .get(d)
                    .copied()
                    .flatten()
                    .map_or(0.0, |v| v.clamp(-1.0, 1.0))
            })
            .collect();
        let targets: Vec<Option<f64>> = (0..n_ch)
            .map(|c| {
                if c < od {
                    next_obs_present[c].then_some(next_obs_clamped[c])
                } else {
                    reward_opt
                }
            })
            .collect();

        // 1. Pre-update predictions + continuous-time layered competence (`h_reflex` & `h_act`)
        let (mut pred_m, mut pred_dep_m, mut pred_blind_m, mut d_cen_m, mut ew_ch) = (
            vec![vec![0.0; k]; n_ch],
            vec![vec![0.0; k]; n_ch],
            vec![vec![0.0; k]; n_ch],
            vec![vec![0.0; k]; n_ch],
            vec![vec![0.0; k]; n_ch],
        );
        let (
            mut pred_blind_tot,
            mut pred_dep_tot,
            mut pred_blind_ens_ch,
            mut pred_ens_ch,
            mut e_tot_ch,
        ) = (
            vec![0.0; n_ch],
            vec![0.0; n_ch],
            vec![0.0; n_ch],
            vec![0.0; n_ch],
            vec![0.0; n_ch],
        );
        for c in 0..n_ch {
            let Some(yc) = targets[c] else {
                continue;
            };
            let cs = &self.model.ch_stats[c];
            let mut act_sum_c = 0.0f64;
            for m in 0..k {
                let vm = self.model.asms[m].pred_v(c, &self.rt.last_norm_obs, &self.rt.asm_rt[m].z);
                let dm = self.model.asms[m].pred_d_dot(
                    c,
                    &self.rt.last_norm_obs,
                    &self.rt.asm_rt[m].z,
                    &u_vec,
                );
                let dm_mu = self.model.asms[m].pred_d_dot(
                    c,
                    &self.rt.last_norm_obs,
                    &self.rt.asm_rt[m].z,
                    &mu_t,
                );
                let dc = dm - dm_mu;
                let pm = vm + dm;
                let dm_dep = Self::pred_d_gated_dot(
                    &self.model.asms[m],
                    c,
                    &self.rt.last_norm_obs,
                    &self.rt.asm_rt[m].z,
                    &u_vec,
                    &act_d_pre[c][m],
                );
                let pm_dep = vm + dm_dep;
                let pm_blind = vm + dm_mu;
                pred_m[c][m] = pm;
                pred_dep_m[c][m] = pm_dep;
                pred_blind_m[c][m] = pm_blind;
                d_cen_m[c][m] = dc;
                pred_blind_tot[c] += acts_pre[c][m] * pm_blind;
                pred_dep_tot[c] += acts_pre[c][m] * pm_dep;
                act_sum_c += acts_pre[c][m];
            }
            let pred_blind_ens =
                Self::deploy_ens_pred(cs.origin, cs.mean, pred_blind_tot[c], act_sum_c);
            let pred_ens = Self::deploy_ens_pred(cs.origin, cs.mean, pred_dep_tot[c], act_sum_c);
            pred_blind_ens_ch[c] = pred_blind_ens;
            pred_ens_ch[c] = pred_ens;
            e_tot_ch[c] = yc - pred_ens;
            let var_c = cs.var.max(1e-24);
            let var_d = cs.var_d();
            let inv_2v = 0.5 / var_c;
            let inv_2vd = 0.5 / var_d;
            for m in 0..k {
                // Divisive-normalization Mixture-of-Experts LOO baseline (`sum a_m <= 1`):
                // each expert learns full `y - origin` and is scored against the re-normalized
                // remaining ensemble (zero multi-assembly double-counting).
                let r_base = pred_dep_tot[c] - acts_pre[c][m] * pred_dep_m[c][m];
                let pred_with = cs.origin + pred_m[c][m];
                ew_ch[c][m] = yc - pred_with;
                if cs.n >= 8 {
                    let other_act = (act_sum_c - acts_pre[c][m]).clamp(0.0, 1.0);
                    let other_w = if other_act > 1e-9 {
                        (other_act / (1.0 - acts_pre[c][m]).max(1e-9)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let other_pred = if other_act > 1e-9 {
                        cs.origin + r_base / other_act
                    } else {
                        cs.mean
                    };
                    let pred_base = other_w * other_pred + (1.0 - other_w) * cs.mean;
                    let (eb, ew, dp) = (yc - pred_base, ew_ch[c][m], pred_with - pred_base);
                    let (eb2, ew2) = (eb * eb, ew * ew);
                    let rel_ev = (((1.0 - TINY_NULL_BIAS) * eb2 - ew2) * inv_2v).clamp(-4.0, 2.0);
                    let dist = ((eb2 + ew2 + dp * dp) * inv_2v).clamp(0.05, 2.5);
                    let rate_m = ((1.0 - MEM_RHO) * 0.65 * dist).clamp(0.002, 0.35);
                    let rate_m_dt = 1.0 - (1.0 - rate_m).powf(dt);
                    if !isolate_det {
                        self.rt.h_reflex[c][m] = ((1.0 - rate_m_dt) * self.rt.h_reflex[c][m]
                            + rate_m_dt * rel_ev)
                            .clamp(-REST_FLOOR_GAP, 0.50);
                    }

                    // P0-2: action-coordinate competence compares expert `m`'s own `V + D`
                    // against its action-blind baseline `V + mu^T D`.
                    if z_act_norm2 > 1e-12 {
                        let pred_blind = cs.origin + pred_blind_m[c][m];
                        let dc = d_cen_m[c][m];
                        let pred_with_d = pred_blind + dc;
                        let (eb_d, ew_d) = (yc - pred_blind, yc - pred_with_d);
                        let (eb_d2, ew_d2) = (eb_d * eb_d, ew_d * ew_d);
                        let rel_ev_d =
                            (((1.0 - TINY_NULL_BIAS) * eb_d2 - ew_d2) * inv_2vd).clamp(-4.0, 2.0);
                        let dist_d = ((eb_d2 + ew_d2 + dc * dc) * inv_2vd).clamp(0.05, 2.5);
                        let rate_d = ((1.0 - MEM_RHO) * 0.65 * dist_d).clamp(0.002, 0.35);
                        let rate_d_dt = 1.0 - (1.0 - rate_d).powf(dt);
                        for a_i in 0..ad {
                            if z_act_vec[a_i].abs() > 1e-12 {
                                self.rt.h_act[c][m][a_i] = ((1.0 - rate_d_dt)
                                    * self.rt.h_act[c][m][a_i]
                                    + rate_d_dt * rel_ev_d)
                                    .clamp(-REST_FLOOR_GAP, 0.50);
                            }
                        }
                    } else if isolate_det {
                        for a_i in 0..ad {
                            if u_vec[a_i].abs() > 1e-12 {
                                self.rt.h_act[c][m][a_i] = ((1.0 - rate_m_dt)
                                    * self.rt.h_act[c][m][a_i]
                                    + rate_m_dt * rel_ev)
                                    .clamp(-REST_FLOOR_GAP, 0.50);
                            }
                        }
                    }
                }
            }
        }

        // 1a-sp. Unified pre-update multi-hop within-frame spatial self-prediction strictly under `theta_{t-1}`.
        let sp_enabled = self.model.sp_enabled;
        let nu = self.model.cfg.units_per_asm;
        let lat_stride = self.model.lat_stride;
        let next_nobs = if sp_enabled {
            self.rt.receptors.peek_norm_obs_masked(next_obs_opt)
        } else {
            Vec::new()
        };
        let sp_eval = if sp_enabled {
            Some(Self::eval_spatial_pre(
                &self.model,
                &self.rt,
                &next_obs_clamped,
                &next_obs_present,
                &next_nobs,
            ))
        } else {
            None
        };
        let mut e_sp_tot_ch = if sp_enabled {
            vec![0.0; od]
        } else {
            Vec::new()
        };
        let mut ew_sp_ch = if sp_enabled {
            vec![vec![0.0; k]; od]
        } else {
            Vec::new()
        };
        if let Some(ref spe) = sp_eval {
            for d in 0..od {
                if !next_obs_present[d] {
                    continue;
                }
                let yd = next_obs_clamped[d];
                let cs = &self.model.sp_stats[d];
                e_sp_tot_ch[d] = yd - spe.pred_ens[d];
                let var_d = cs.var.max(cs.var_slow).max(1e-24);
                let inv_2v = 0.5 / var_d;
                for m in 0..k {
                    let r_base = spe.pred_tot[d] - spe.acts[d][m] * spe.pred_m[d][m];
                    let pred_with = cs.origin + spe.pred_m[d][m];
                    ew_sp_ch[d][m] = yd - pred_with;
                    if cs.n >= 8 {
                        let other_act = (spe.act_sum[d] - spe.acts[d][m]).clamp(0.0, 1.0);
                        let other_w = if other_act > 1e-9 {
                            (other_act / (1.0 - spe.acts[d][m]).max(1e-9)).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let other_pred = if other_act > 1e-9 {
                            cs.origin + r_base / other_act
                        } else {
                            cs.mean
                        };
                        let pred_base = other_w * other_pred + (1.0 - other_w) * cs.mean;
                        let (eb, ew) = (yd - pred_base, ew_sp_ch[d][m]);
                        let (eb2, ew2) = (eb * eb, ew * ew);
                        let rel_ev =
                            (((1.0 - TINY_NULL_BIAS) * eb2 - ew2) * inv_2v).clamp(-4.0, 2.0);
                        let rate_sp_dt = 1.0 - (1.0 - 0.03f64).powf(dt);
                        self.rt.h_reflex_sp[d][m] =
                            ((1.0 - rate_sp_dt) * self.rt.h_reflex_sp[d][m] + rate_sp_dt * rel_ev)
                                .clamp(-REST_FLOOR_GAP, 0.50);
                    }
                }
            }
        }

        if !learn {
            if terminal {
                self.reset_episode();
            } else {
                Self::advance_rt_masked_dt(
                    &self.model,
                    &mut self.rt,
                    next_obs_opt,
                    &u_vec,
                    dt,
                    false,
                );
            }
            return;
        }

        // === LEARN = TRUE ===
        let pre_z: Vec<Vec<f64>> = self.rt.asm_rt.iter().map(|a| a.z.clone()).collect();
        let pre_tu: Vec<Vec<f64>> = self.rt.asm_rt.iter().map(|a| a.tu.clone()).collect();
        let pre_tv: Vec<Vec<f64>> = self.rt.asm_rt.iter().map(|a| a.tv.clone()).collect();
        let pre_g: Vec<Vec<f64>> = self.rt.asm_rt.iter().map(|a| a.g.clone()).collect();
        let (pre_s, pre_nobs, pre_peers) = (
            self.rt.last_s.clone(),
            self.rt.last_norm_obs.clone(),
            self.rt.peers.clone(),
        );
        let pre_j_m: Vec<f64> = if reward_opt.is_some() {
            (0..k)
                .map(|m| self.model.asms[m].pred_j(&pre_nobs, &pre_z[m]))
                .collect()
        } else {
            vec![0.0; k]
        };
        let pre_j_tot: f64 = if reward_opt.is_some() {
            (0..k)
                .filter(|&m| acts_pre[uc][m] > 1e-6)
                .map(|m| acts_pre[uc][m] * pre_j_m[m])
                .sum::<f64>()
        } else {
            0.0
        };

        Self::advance_rt_masked_dt(&self.model, &mut self.rt, next_obs_opt, &u_vec, dt, true);
        let (_, act_next_u, _) = Self::channel_activities(&self.model, &self.rt, uc);
        self.model.step += 1;
        self.model.sim_time += dt;
        let eta_dt = (1.0 / self.model.step as f64).max(0.02);
        self.model.dt_ema = if self.model.step == 1 {
            dt
        } else {
            self.model.dt_ema + eta_dt * (dt - self.model.dt_ema)
        };
        let eta_p = (dt / self.model.sim_time)
            .min(1.0)
            .max(1.0 - 0.990f64.powf(dt));
        for a in 0..ad {
            if u_vec[a].abs() > 1e-12 {
                self.model.act_seen[a] += 1;
            }
            self.model.act_ema[a] = if self.model.step == 1 {
                u_vec[a]
            } else {
                (1.0 - eta_p) * self.model.act_ema[a] + eta_p * u_vec[a]
            };
        }
        if let (Some(ba), Some(da)) = (best_q_pre, discrete_act) {
            self.model.greedy_n += 1;
            let eta_g = (1.0 / self.model.greedy_n as f64).max(0.02);
            let hit = if da == ba { 1.0 } else { 0.0 };
            self.model.greedy_match_ema += eta_g * (hit - self.model.greedy_match_ema);
        }

        let theta_split = 2.5 * BASE_INHIB;

        // 2. Per-channel symmetric residual recruitment (temporal+utility, then spatial)
        let mut gates = vec![vec![0.0; k]; n_ch];
        let mut claimed_virgin = vec![false; k];
        for c in 0..n_ch {
            if targets[c].is_none() || self.model.ch_stats[c].n == 0 {
                continue;
            }
            let cs = &self.model.ch_stats[c];
            let load_c = (acts_pre[c].iter().sum::<f64>() / self.model.cfg.k_active.max(1) as f64)
                .clamp(0.0, 1.0);
            let resid_frac = if cs.n >= 8 {
                (e_tot_ch[c] * e_tot_ch[c] / cs.var.max(1e-24)).clamp(0.0, 2.0)
            } else {
                1.0
            };
            let rec_drive = p0_pre[c].max(if resid_frac > 0.35 && load_c < 0.95 {
                0.55 * (1.0 - load_c)
            } else {
                0.0
            });
            let has_owner = (0..k).any(|m| self.model.asms[m].ch_mass[c] > 0.0);
            let first_v = (0..k)
                .find(|&m| self.model.asms[m].total_mass() <= 0.0 && !claimed_virgin[m])
                .or_else(|| (0..k).find(|&m| self.model.asms[m].total_mass() <= 0.0))
                .or_else(|| {
                    if !has_owner {
                        (0..k).min_by(|&a, &b| {
                            self.model.asms[a]
                                .total_mass()
                                .total_cmp(&self.model.asms[b].total_mass())
                                .then_with(|| a.cmp(&b))
                        })
                    } else {
                        None
                    }
                });
            let rec_m = if rec_drive >= 0.05 {
                let best = (0..k)
                    .filter(|&m| {
                        acts_pre[c][m] < 0.5
                            && (self.model.asms[m].ch_mass[c] > 0.0 || Some(m) == first_v)
                    })
                    .max_by(|&a, &b| {
                        let sc = |m: usize| {
                            let dm = drives_pre[c][m];
                            dm - theta_split
                                * self.model.asms[m].ch_maturity(c)
                                * (-dm - 0.10).max(0.0)
                        };
                        sc(a).total_cmp(&sc(b))
                    });
                if let Some(m) = best {
                    if self.model.asms[m].total_mass() <= 0.0 {
                        claimed_virgin[m] = true;
                    }
                }
                best
            } else {
                None
            };
            for m in 0..k {
                let g = acts_pre[c][m] + if Some(m) == rec_m { rec_drive } else { 0.0 };
                if g >= 0.02 {
                    gates[c][m] = g.min(1.0);
                }
            }
        }

        let mut gates_sp = if sp_enabled {
            vec![vec![0.0; k]; od]
        } else {
            Vec::new()
        };
        if let Some(ref spe) = sp_eval {
            let mut claimed_sp = vec![false; k];
            let is_sp_taken_by_other = |m: usize, d: usize| -> bool {
                let my_m = self.model.asms[m].sp_mass[d];
                (0..od).any(|d2| {
                    d2 != d
                        && self.model.asms[m].sp_mass[d2] >= 64.0
                        && (self.model.asms[m].sp_mass[d2] > my_m
                            || (self.model.asms[m].sp_mass[d2] == my_m && d2 < d))
                })
            };
            for d in 0..od {
                if !next_obs_present[d] || self.model.sp_stats[d].n == 0 {
                    continue;
                }
                let rec_drive = spe.p0[d];
                let has_free_owner = (0..k)
                    .any(|m| self.model.asms[m].sp_mass[d] > 0.0 && !is_sp_taken_by_other(m, d));
                let has_viable_owner = (0..k).any(|m| {
                    self.model.asms[m].sp_mass[d] >= 64.0
                        && !is_sp_taken_by_other(m, d)
                        && spe.drives[d][m] >= -0.15
                });
                let first_v = if has_viable_owner {
                    None
                } else {
                    (0..k)
                        .find(|&m| {
                            self.model.asms[m].total_mass() <= 0.0
                                && !claimed_virgin[m]
                                && !claimed_sp[m]
                        })
                        .or_else(|| {
                            (0..k)
                                .find(|&m| self.model.asms[m].total_mass() <= 0.0 && !claimed_sp[m])
                        })
                        .or_else(|| {
                            if !has_free_owner {
                                (0..k)
                                    .filter(|&m| !claimed_sp[m] && !is_sp_taken_by_other(m, d))
                                    .min_by(|&a, &b| {
                                        let sp_other = |m: usize| -> f64 {
                                            (0..od)
                                                .filter(|&d2| d2 != d)
                                                .map(|d2| self.model.asms[m].sp_mass[d2])
                                                .sum()
                                        };
                                        sp_other(a)
                                            .total_cmp(&sp_other(b))
                                            .then_with(|| {
                                                self.model.asms[a]
                                                    .total_mass()
                                                    .total_cmp(&self.model.asms[b].total_mass())
                                            })
                                            .then_with(|| a.cmp(&b))
                                    })
                            } else {
                                None
                            }
                        })
                };
                let rec_m = if rec_drive >= 0.05 {
                    let best = (0..k)
                        .filter(|&m| {
                            spe.acts[d][m] < 0.5
                                && ((self.model.asms[m].sp_mass[d] > 0.0
                                    && !is_sp_taken_by_other(m, d))
                                    || Some(m) == first_v)
                        })
                        .max_by(|&a, &b| {
                            let sc = |m: usize| {
                                let dm = spe.drives[d][m];
                                dm - theta_split
                                    * self.model.asms[m].sp_maturity(d)
                                    * (-dm - 0.10).max(0.0)
                            };
                            sc(a).total_cmp(&sc(b))
                        });
                    if let Some(m) = best {
                        if self.model.asms[m].total_mass() <= 0.0 {
                            claimed_virgin[m] = true;
                        }
                        claimed_sp[m] = true;
                    }
                    best
                } else {
                    None
                };
                for m in 0..k {
                    let g = spe.acts[d][m] + if Some(m) == rec_m { rec_drive } else { 0.0 };
                    if g >= 0.02 {
                        gates_sp[d][m] = g.min(1.0);
                    }
                }
            }
        }

        // 3. Unified `V_0 + u^T D` RLS + unconditional physical-time TD eligibility decay + local homeostasis
        let (mut j_target, mut delta_j_global) = (0.0, 0.0);
        let u_ready = self.model.ch_stats[uc].n >= 1;
        let sd_u = self.model.ch_stats[uc].var.max(1e-24).sqrt();
        // P0-3 fix: TD eligibility decays with physical time `dt` on EVERY step (even `reward = None`!).
        let gam_lam = (self.model.cfg.td_gamma * self.model.cfg.td_lambda).powf(dt);
        if self.model.cfg.enable_td {
            for art in &mut self.rt.asm_rt {
                for e in &mut art.elig_j {
                    *e *= gam_lam;
                }
            }
        }
        if let Some(reward) = reward_opt {
            if u_ready && self.model.cfg.enable_td {
                let r_net = if self.model.ch_stats[uc].n >= 8 {
                    reward - self.model.cfg.effort_cost * sd_u * u_load
                } else {
                    reward
                };
                let r_td = r_net - self.model.ch_stats[uc].origin;
                let gam = self.model.cfg.td_gamma.powf(dt);
                let next_j_tot: f64 = if terminal {
                    0.0
                } else {
                    (0..k)
                        .filter(|&m| act_next_u[m] > 1e-6)
                        .map(|m| {
                            act_next_u[m]
                                * self.model.asms[m]
                                    .pred_j(&self.rt.last_norm_obs, &self.rt.asm_rt[m].z)
                        })
                        .sum()
                };
                j_target = r_td
                    + gam
                        * if next_j_tot.is_finite() {
                            next_j_tot
                        } else {
                            0.0
                        };
                delta_j_global = j_target - pre_j_tot;
            }
        }

        let gate_sum_ch: Vec<f64> = (0..n_ch)
            .map(|c| gates[c].iter().sum::<f64>().max(1.0))
            .collect();
        let lat_off = self.model.lat_off;
        let fb_rest_w = (1.0 - u_l1).max(0.0);
        let dt_scale = dt.clamp(0.05, 4.0);
        let off_z = 1 + od;
        let mass_dec = 0.992f64.powf(dt);
        for m in 0..k {
            let tot_mass = self.model.asms[m].total_mass();
            let dend_rho = self.model.asms[m].dend_rho(ph);
            let lr_s_m =
                self.model.cfg.lr_synapse * 1.15 * (1.0 - 0.50 * dend_rho) * BASE_PLAST * dt_scale;
            let dec_s_m = 0.00020 * (0.10f64).powf(dend_rho);
            let mut dend_mod = vec![0.0; self.model.cfg.units_per_asm];
            let mut dend_gate = 0.0f64;

            for c in 0..n_ch {
                if targets[c].is_none() || self.model.ch_stats[c].n == 0 {
                    continue;
                }
                let gm = gates[c][m];
                let cs = &self.model.ch_stats[c];
                let var_c = cs.var.max(1e-24);
                if acts_pre[c][m] >= 0.25 && drives_pre[c][m] >= FIRE_THRESH {
                    if ph && cs.n >= 16 && cs.var > 1e-24 {
                        let rel_e2 = (e_tot_ch[c] * e_tot_ch[c]) / var_c;
                        if rel_e2 < 0.45 {
                            self.model.asms[m].ch_mass[c] =
                                (self.model.asms[m].ch_mass[c] + acts_pre[c][m] * dt).min(4096.0);
                        } else if rel_e2 > 0.60 {
                            self.model.asms[m].ch_mass[c] *= mass_dec;
                        }
                    } else {
                        self.model.asms[m].ch_mass[c] =
                            (self.model.asms[m].ch_mass[c] + acts_pre[c][m] * dt).min(4096.0);
                    }
                }
                if gm < 0.02 {
                    continue;
                }
                let rho_mc = self.model.asms[m].ch_rho(c, ph);
                let eta_f_1 = 0.015 * (1.0f64 / 30.0).powf(rho_mc);
                let eta_f = 1.0 - (1.0 - eta_f_1).powf(dt);
                let dec_w = 0.0006 * (0.10f64).powf(rho_mc) * gm * BASE_PLAST * dt_scale;
                let eff_g =
                    ((0.45 * gm * BASE_PLAST * (1.0 - 0.35 * rho_mc)) / gate_sum_ch[c]) * dt_scale;
                let ew_upd = if cs.n >= 16 && cs.var > 1e-24 {
                    let cap = 12.0 * cs.stable_sd();
                    ew_ch[c][m].clamp(-cap, cap)
                } else {
                    ew_ch[c][m]
                };
                if isolate_det {
                    // P0-2: deterministic policy (`z_act == 0, u != 0`) with previously-seen
                    // unexecuted actions: keep shared `V` untouched and route error strictly to
                    // executed `rls_d[c][a]`.
                    let inv_u2 = 1.0 / u_norm2.max(1e-12);
                    for a_i in 0..ad {
                        let ua = u_vec[a_i];
                        if ua.abs() > 1e-12 {
                            self.model.asms[m].rls_d[c][a_i].update_err_weighted(
                                &pre_nobs,
                                &pre_z[m],
                                ew_upd,
                                ua * inv_u2,
                                eff_g,
                                eta_f,
                                dec_w,
                                false,
                            );
                        }
                    }
                } else {
                    self.model.asms[m].rls_v[c].update_err_weighted(
                        &pre_nobs, &pre_z[m], ew_upd, 1.0, eff_g, eta_f, dec_w, false,
                    );
                    for a_i in 0..ad {
                        let za = z_act_vec[a_i];
                        if za.abs() > 1e-12 {
                            self.model.asms[m].rls_d[c][a_i].update_err_weighted(
                                &pre_nobs,
                                &pre_z[m],
                                ew_upd,
                                za,
                                2.0 * eff_g,
                                eta_f,
                                dec_w,
                                true,
                            );
                        }
                    }
                }

                let wg_mc = (1.0 - dend_rho) + dend_rho * cs.r2();
                let ch_share = (self.model.asms[m].ch_mass[c] + 16.0) / (tot_mass + 16.0);
                let eff_d = gm * wg_mc * ch_share;
                if eff_d > 1e-4 {
                    let sd_c = var_c.sqrt();
                    let err_n = (ew_ch[c][m] / sd_c).clamp(-4.0, 4.0);
                    let fb_base = c * (ad + 1);
                    let has_var = cs.var > 1e-24;
                    let wv = &self.model.asms[m].rls_v[c].w;
                    let n_slow = self.model.asms[m].units.len() / 2;
                    for (j, u) in self.model.asms[m].units.iter().enumerate() {
                        let w_norm = if has_var {
                            let mut loc_w = wv[off_z + j];
                            for a_i in 0..ad {
                                let ua = u_vec[a_i];
                                if ua.abs() > 1e-12 {
                                    loc_w += ua * self.model.asms[m].rls_d[c][a_i].w[off_z + j];
                                }
                            }
                            (loc_w / sd_c).clamp(-1.5, 1.5)
                        } else {
                            0.0
                        };
                        let fb_sym = if j < n_slow && (j & 1) == 0 {
                            u.fb[fb_base + ad]
                        } else {
                            let mut s = fb_rest_w * u.fb[fb_base + ad];
                            for a_i in 0..ad {
                                s += u_vec[a_i] * u.fb[fb_base + a_i];
                            }
                            s
                        };
                        let sig = (w_norm + 0.85 * fb_sym).clamp(-2.0, 2.0);
                        dend_mod[j] += eff_d * err_n * sig;
                    }
                    dend_gate = dend_gate.max(eff_d);
                }
            }

            if reward_opt.is_some() && u_ready && self.model.cfg.enable_td {
                let gm_u = gates[uc][m];
                let rho_u = self.model.asms[m].ch_rho(uc, ph);
                let eta_f_1 = 0.015 * (1.0f64 / 30.0).powf(rho_u);
                let eta_f = 1.0 - (1.0 - eta_f_1).powf(dt);
                let dec_j = 0.0006 * (0.10f64).powf(rho_u) * gm_u * BASE_PLAST * dt_scale;
                let cs_u = &self.model.ch_stats[uc];
                let j_cap = if cs_u.n >= 16 && cs_u.var > 1e-24 {
                    24.0 * cs_u.stable_sd()
                } else {
                    f64::INFINITY
                };
                let delta_m = (j_target - pre_j_m[m]).clamp(-j_cap, j_cap);
                let delta_g = delta_j_global.clamp(-j_cap, j_cap);
                let art = &mut self.rt.asm_rt[m];
                let trace_scale =
                    ((0.20 * BASE_PLAST * (1.0 - 0.35 * rho_u)) / gate_sum_ch[uc]) * dt_scale;
                let ej2: f64 = art.elig_j.iter().map(|&x| x * x).sum();
                if ej2 > 1e-24 {
                    self.model.asms[m]
                        .rls_j
                        .trace_step(&art.elig_j, delta_g, trace_scale);
                }
                if gm_u >= 0.02 {
                    let eff_j = ((0.45 * gm_u * BASE_PLAST * (1.0 - 0.35 * rho_u))
                        / gate_sum_ch[uc])
                        * dt_scale;
                    self.model.asms[m]
                        .rls_j
                        .update_err(&pre_nobs, &pre_z[m], delta_m, eff_j, eta_f, dec_j);
                    art.elig_j[0] = (art.elig_j[0] + gm_u * dt_scale).clamp(-3.0, 3.0);
                    let mut idx_e = 1usize;
                    for &ov in &pre_nobs {
                        if idx_e < art.elig_j.len() {
                            art.elig_j[idx_e] = (art.elig_j[idx_e]
                                + gm_u * dt_scale * ov.clamp(-1.5, 1.5))
                            .clamp(-3.0, 3.0);
                            idx_e += 1;
                        }
                    }
                    for &zv in &pre_z[m] {
                        if idx_e < art.elig_j.len() {
                            art.elig_j[idx_e] =
                                (art.elig_j[idx_e] + gm_u * dt_scale * zv).clamp(-3.0, 3.0);
                            idx_e += 1;
                        }
                    }
                    if cs_u.n >= 16 && cs_u.var > 1e-24 {
                        let wg_mu = (1.0 - dend_rho) + dend_rho * cs_u.r2();
                        let ch_share = (self.model.asms[m].ch_mass[uc] + 16.0) / (tot_mass + 16.0);
                        let eff_td = 0.50 * gm_u * wg_mu * ch_share;
                        let td_n = (delta_m / sd_u).clamp(-4.0, 4.0);
                        let wj = &self.model.asms[m].rls_j.w;
                        for j in 0..self.model.asms[m].units.len() {
                            let wj_n = (wj[off_z + j] / sd_u).clamp(-1.5, 1.5);
                            if wj_n.abs() > 1e-9 {
                                dend_mod[j] += eff_td * td_n * wj_n;
                            }
                        }
                        dend_gate = dend_gate.max(eff_td);
                    }
                }
            }

            // 4b. Multi-hop spatial RLS + masked dendritic local deltas under UNMUTATED `theta_{t-1}`
            let obs_end = 1 + od;
            let lat_dim = k * lat_stride;
            let mut sp_dec_obs: Vec<Vec<f64>> = Vec::new();
            let mut sp_dw_obs: Vec<Vec<f64>> = Vec::new();
            let mut sp_dv_obs: Vec<Vec<f64>> = Vec::new();
            let mut sp_dq_obs: Vec<Vec<f64>> = Vec::new();
            let mut sp_dec_lat: Vec<Vec<f64>> = Vec::new();
            let mut sp_dw_lat: Vec<Vec<f64>> = Vec::new();
            let mut sp_dv_lat: Vec<Vec<f64>> = Vec::new();
            let mut sp_dq_lat: Vec<Vec<f64>> = Vec::new();
            let mut sp_lat_active: Vec<bool> = Vec::new();
            let mut sp_unit_touched: Vec<bool> = Vec::new();
            if let Some(ref spe) = sp_eval {
                let gate_sum_sp_d = |d: usize| gates_sp[d].iter().sum::<f64>().max(1.0);
                let (mut z_sp, mut tu_sp, mut tv_sp, mut g_sp) = (
                    [0.0; MAX_UNITS_PER_ASM],
                    [0.0; MAX_UNITS_PER_ASM],
                    [0.0; MAX_UNITS_PER_ASM],
                    [0.0; MAX_UNITS_PER_ASM],
                );
                let mut nobs_m = vec![0.0; od];
                for d in 0..od {
                    if !next_obs_present[d] || self.model.sp_stats[d].n == 0 {
                        continue;
                    }
                    let gm = gates_sp[d][m];
                    let cs = &self.model.sp_stats[d];
                    let var_d = cs.var.max(cs.var_slow).max(1e-24);
                    if spe.acts[d][m] >= 0.25 && spe.drives[d][m] >= FIRE_THRESH {
                        if ph && cs.n >= 16 && cs.var > 1e-24 {
                            let rel_e2 = (e_sp_tot_ch[d] * e_sp_tot_ch[d]) / var_d;
                            if rel_e2 < 0.45 {
                                self.model.asms[m].sp_mass[d] = (self.model.asms[m].sp_mass[d]
                                    + spe.acts[d][m] * dt)
                                    .min(4096.0);
                            } else if rel_e2 > 0.60 {
                                self.model.asms[m].sp_mass[d] *= mass_dec;
                            }
                        } else {
                            self.model.asms[m].sp_mass[d] =
                                (self.model.asms[m].sp_mass[d] + spe.acts[d][m] * dt).min(4096.0);
                        }
                    }
                    if gm < 0.02 {
                        continue;
                    }
                    let rel_e2_m = if cs.n >= 16 && cs.var > 1e-24 {
                        (ew_sp_ch[d][m] * ew_sp_ch[d][m]) / var_d
                    } else {
                        0.0
                    };
                    if self.model.asms[m].sp_mass[d] >= 64.0 && rel_e2_m > 1.0 {
                        continue;
                    }
                    nobs_m.copy_from_slice(&next_nobs);
                    nobs_m[d] = 0.0;
                    self.model.asms[m].spatial_z_with_bus(
                        &nobs_m,
                        d,
                        lat_off,
                        lat_stride,
                        ad,
                        &spe.sp_peers,
                        m,
                        &spe.bus_d[d],
                        &mut z_sp[..nu],
                        Some(&mut tu_sp[..nu]),
                        Some(&mut tv_sp[..nu]),
                        Some(&mut g_sp[..nu]),
                    );
                    let rho_md = self.model.asms[m].sp_rho(d, ph);
                    let eta_f_1 = 0.003 * (1.0f64 / 30.0).powf(rho_md);
                    let eta_f = 1.0 - (1.0 - eta_f_1).powf(dt);
                    let dec_w = 0.0006 * (0.10f64).powf(rho_md) * gm * BASE_PLAST * dt_scale;
                    let eff_g = ((0.45 * gm * BASE_PLAST * (1.0 - 0.35 * rho_md))
                        / gate_sum_sp_d(d))
                        * dt_scale;
                    let ew_upd = if cs.n >= 16 && cs.var > 1e-24 {
                        let cap = 12.0 * cs.stable_sd();
                        ew_sp_ch[d][m].clamp(-cap, cap)
                    } else {
                        ew_sp_ch[d][m]
                    };
                    self.model.asms[m].rls_sp[d].update_err_masked(
                        &nobs_m,
                        &z_sp[..nu],
                        d,
                        ew_upd,
                        eff_g,
                        eta_f,
                        dec_w,
                    );
                    self.model.asms[m].sp_updates[d] += 1;

                    let wg_md = (1.0 - dend_rho) + dend_rho * cs.r2();
                    let ch_share = (self.model.asms[m].sp_mass[d] + 16.0) / (tot_mass + 16.0);
                    let eff_d = gm * wg_md * ch_share;
                    if eff_d > 1e-4 {
                        if sp_dec_obs.is_empty() {
                            sp_dec_obs = vec![vec![1.0; obs_end]; nu];
                            sp_dw_obs = vec![vec![0.0; obs_end]; nu];
                            sp_dv_obs = vec![vec![0.0; obs_end]; nu];
                            sp_dq_obs = vec![vec![0.0; obs_end]; nu];
                            sp_unit_touched = vec![false; nu];
                        }
                        let has_sp_bus = !spe.bus_d[d].is_empty();
                        if has_sp_bus && sp_dec_lat.is_empty() {
                            sp_dec_lat = vec![vec![1.0; lat_dim]; nu];
                            sp_dw_lat = vec![vec![0.0; lat_dim]; nu];
                            sp_dv_lat = vec![vec![0.0; lat_dim]; nu];
                            sp_dq_lat = vec![vec![0.0; lat_dim]; nu];
                            sp_lat_active = vec![false; lat_dim];
                        }
                        let sd_d = var_d.sqrt();
                        let err_n = (ew_sp_ch[d][m] / sd_d).clamp(-4.0, 4.0);
                        let fb_idx = d * (ad + 1) + ad;
                        let has_var = cs.var > 1e-24;
                        let dec_sp = (1.0 - dec_s_m * eff_d * BASE_PLAST).powf(dt);
                        let mask_i = 1 + d;
                        for j in 0..nu {
                            let w_sp_z = if has_var {
                                (self.model.asms[m].rls_sp[d].w[off_z + j] / sd_d).clamp(-1.5, 1.5)
                            } else {
                                0.0
                            };
                            let sig = (w_sp_z + 0.85 * self.model.asms[m].units[j].fb[fb_idx])
                                .clamp(-2.0, 2.0);
                            let mod_j = (eff_d * err_n * sig).clamp(-4.0, 4.0);
                            if mod_j.abs() <= 1e-9 {
                                continue;
                            }
                            sp_unit_touched[j] = true;
                            let (tu, tv, g) = (tu_sp[j], tv_sp[j], g_sp[j]);
                            let (kw, kv, kq) = (
                                lr_s_m * mod_j * g * tv * (1.0 - tu * tu),
                                lr_s_m * mod_j * g * tu * (1.0 - tv * tv),
                                lr_s_m * mod_j * (tu * tv) * g * (1.0 - g),
                            );
                            for i in 0..obs_end {
                                if i == mask_i {
                                    continue;
                                }
                                let si = if i == 0 {
                                    1.0
                                } else {
                                    nobs_m[i - 1].clamp(-1.5, 1.5)
                                };
                                sp_dec_obs[j][i] *= dec_sp;
                                sp_dw_obs[j][i] += kw * si;
                                sp_dv_obs[j][i] += kv * si;
                                sp_dq_obs[j][i] += kq * si;
                            }
                            if has_sp_bus {
                                for &(ms, c_s) in &spe.sp_peers {
                                    if ms == m || c_s == d {
                                        continue;
                                    }
                                    let boff = ms * lat_stride + ad;
                                    for k2 in 0..2 {
                                        let li = boff + k2;
                                        let si = spe.bus_d[d][li];
                                        if si == 0.0 {
                                            continue;
                                        }
                                        sp_lat_active[li] = true;
                                        sp_dec_lat[j][li] *= dec_sp
                                            * lat_home_dec(dend_rho, lr_s_m, mod_j.abs(), si);
                                        sp_dw_lat[j][li] += kw * si;
                                        sp_dv_lat[j][li] += kv * si;
                                        sp_dq_lat[j][li] += kq * si;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // 4c. Single unified commit of temporal + spatial dendritic deltas + local peer homeostasis
            let has_tmp_dend = dend_gate > 1e-4;
            let has_sp_dend = !sp_unit_touched.is_empty();
            let has_sp_lat = !sp_lat_active.is_empty();
            if has_tmp_dend || has_sp_dend {
                if has_tmp_dend {
                    self.model.asms[m].updates += 1;
                }
                let dec_s = if has_tmp_dend {
                    (1.0 - dec_s_m * dend_gate * BASE_PLAST).powf(dt)
                } else {
                    1.0
                };
                let mut is_active_slot = if has_tmp_dend {
                    vec![false; lat_dim]
                } else {
                    Vec::new()
                };
                if has_tmp_dend {
                    for &p in &pre_peers {
                        if p.owner == m {
                            continue;
                        }
                        let base = p.owner * lat_stride;
                        if p.has_util {
                            for idx in base..base + ad {
                                is_active_slot[idx] = true;
                            }
                        }
                        if p.sp_ch.is_some() {
                            for idx in base + ad..base + lat_stride {
                                is_active_slot[idx] = true;
                            }
                        }
                    }
                }
                let act_off = self.model.act_off;
                for (j, u) in self.model.asms[m].units.iter_mut().enumerate() {
                    let mod_j = if has_tmp_dend {
                        dend_mod[j].clamp(-4.0, 4.0)
                    } else {
                        0.0
                    };
                    let do_tmp = has_tmp_dend && mod_j.abs() > 1e-9;
                    let do_sp = has_sp_dend && sp_unit_touched[j];
                    if !do_tmp && !do_sp {
                        continue;
                    }
                    let (kw, kv, kq) = if do_tmp {
                        let (tu, tv, g) = (pre_tu[m][j], pre_tv[m][j], pre_g[m][j]);
                        (
                            lr_s_m * mod_j * g * tv * (1.0 - tu * tu),
                            lr_s_m * mod_j * g * tu * (1.0 - tv * tv),
                            lr_s_m * mod_j * (tu * tv) * g * (1.0 - g),
                        )
                    } else {
                        (0.0, 0.0, 0.0)
                    };
                    for i in 0..obs_end {
                        let mut dec_i = if do_tmp { dec_s } else { 1.0 };
                        let (mut dw_i, mut dv_i, mut dq_i) = if do_tmp {
                            let si = pre_s[i];
                            (kw * si, kv * si, kq * si)
                        } else {
                            (0.0, 0.0, 0.0)
                        };
                        if do_sp {
                            dec_i *= sp_dec_obs[j][i];
                            dw_i += sp_dw_obs[j][i];
                            dv_i += sp_dv_obs[j][i];
                            dq_i += sp_dq_obs[j][i];
                        }
                        u.w[i] = (dec_i * u.w[i] + dw_i).clamp(-6.0, 6.0);
                        u.v[i] = (dec_i * u.v[i] + dv_i).clamp(-6.0, 6.0);
                        u.q[i] = (dec_i * u.q[i] + dq_i).clamp(-6.0, 6.0);
                    }
                    if do_tmp {
                        if u.rec_gain > 1e-9 {
                            let rg = u.rec_gain;
                            for i in obs_end..act_off {
                                let si = rg * pre_s[i];
                                u.w[i] = (dec_s * u.w[i] + kw * si).clamp(-6.0, 6.0);
                                u.v[i] = (dec_s * u.v[i] + kv * si).clamp(-6.0, 6.0);
                                u.q[i] = (dec_s * u.q[i] + kq * si).clamp(-6.0, 6.0);
                            }
                        }
                        for i in act_off..lat_off {
                            let si = pre_s[i];
                            u.w[i] = (dec_s * u.w[i] + kw * si).clamp(-6.0, 6.0);
                            u.v[i] = (dec_s * u.v[i] + kv * si).clamp(-6.0, 6.0);
                            u.q[i] = (dec_s * u.q[i] + kq * si).clamp(-6.0, 6.0);
                        }
                    }
                    if do_tmp || do_sp {
                        let dec_unborn = if tot_mass >= 64.0 {
                            (1.0 - LAT_UNBORN_DEC * (1.0 - dend_rho) * BASE_PLAST).powf(dt)
                        } else {
                            1.0
                        };
                        for li in 0..lat_dim {
                            let t_act = do_tmp && is_active_slot[li];
                            let s_act = do_sp && has_sp_lat && sp_lat_active[li];
                            let i = lat_off + li;
                            if !t_act && !s_act {
                                let d_inact = dec_s * dec_unborn;
                                u.w[i] *= d_inact;
                                u.v[i] *= d_inact;
                                u.q[i] *= d_inact;
                                continue;
                            }
                            let mut dec_i = if do_tmp { dec_s } else { 1.0 };
                            let (mut dw_i, mut dv_i, mut dq_i) = if t_act {
                                let si = pre_s[i];
                                dec_i *= lat_home_dec(dend_rho, lr_s_m, mod_j.abs(), si);
                                (kw * si, kv * si, kq * si)
                            } else {
                                (0.0, 0.0, 0.0)
                            };
                            if s_act {
                                dec_i *= sp_dec_lat[j][li];
                                dw_i += sp_dw_lat[j][li];
                                dv_i += sp_dv_lat[j][li];
                                dq_i += sp_dq_lat[j][li];
                            }
                            u.w[i] = (dec_i * u.w[i] + dw_i).clamp(-6.0, 6.0);
                            u.v[i] = (dec_i * u.v[i] + dv_i).clamp(-6.0, 6.0);
                            u.q[i] = (dec_i * u.q[i] + dq_i).clamp(-6.0, 6.0);
                        }
                    }
                }
            }
        }

        // 5. Post-evaluation continuous-time channel stats + origin-preserving re-anchoring
        let rls_d = 1 + od + self.model.cfg.units_per_asm;
        for c in 0..n_ch {
            if let Some(yc) = targets[c] {
                let (snapped, delta_o) = self.model.ch_stats[c].update_dt(
                    yc,
                    pred_blind_ens_ch[c],
                    pred_ens_ch[c],
                    dt,
                    !isolate_det,
                );
                if snapped {
                    for m in 0..k {
                        if self.model.asms[m].ch_mass[c] <= 0.0 {
                            self.model.asms[m].rls_v[c] = MiniRls::new(rls_d, RLS_P_INIT);
                            for rls in &mut self.model.asms[m].rls_d[c] {
                                *rls = MiniRls::new(rls_d, RLS_P_INIT);
                            }
                            if c == uc {
                                self.model.asms[m].rls_j = MiniRls::new(rls_d, RLS_P_INIT);
                            }
                        } else if delta_o.abs() > 0.0 {
                            // Preserve existing assemblies' absolute origin prediction across shift snaps.
                            self.model.asms[m].rls_v[c].w[0] -= delta_o;
                        }
                    }
                }
            }
        }
        if let Some(ref spe) = sp_eval {
            for d in 0..od {
                if !next_obs_present[d] {
                    continue;
                }
                let yd = next_obs_clamped[d];
                let (snapped, delta_o) = self.model.sp_stats[d].update_dt(
                    yd,
                    spe.pred_ens[d],
                    spe.pred_ens[d],
                    dt,
                    true,
                );
                if snapped {
                    for m in 0..k {
                        if self.model.asms[m].sp_mass[d] <= 0.0 {
                            self.model.asms[m].rls_sp[d] = MiniRls::new(rls_d, RLS_P_INIT);
                            self.model.asms[m].sp_updates[d] = 0;
                        } else if delta_o.abs() > 0.0 {
                            self.model.asms[m].rls_sp[d].w[0] -= delta_o;
                        }
                    }
                }
            }
        }

        // P0-3: explicit episodic terminal clears transient eligibility & traces after settling.
        if terminal {
            self.reset_episode();
        }
    }
}
