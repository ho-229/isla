//! Pillar 3 of `UnifiedDynAgent`: conserved trophic economy, dependency cones, atomic cone
//! eviction, and `Propose != Validate` structural evolution.

use super::dormant::DormantMemoryState;
use super::{
    ACTIVATE_EVAL_BLOCKS, ACTIVATE_MIN_GAIN, ACTIVATE_T_STAT, ENERGY_DECAY, INIT_ENERGY, LIN_RIDGE,
    MAINT_COST, MIN_JOIN_BLOCKS, MIN_JOIN_EFF, NOMINATION_CANDIDATES, SURPLUS_DEADZONE,
    SURPLUS_EMA, UnifiedDynAgent,
};
use crate::dynamics::unified_nom::{
    NomView, canonical_tuple, coprime_obs_step, lookup_state, next_f64, next_u64, next_usize,
    pick_by_residual_unified, propose_second_order_single,
};
use crate::dynamics::unified_stats::{
    BlockStat, KahanSum, LinRls, ProjCov, TwoArmStat, UniUnit, cornish_fisher_t,
};
use crate::dynamics::{SignedSrc, Src};

impl UnifiedDynAgent {
    pub(super) fn sync_active_core_with_old_means(
        &mut self,
        old_means: &[f64],
        warm_r: &[(u64, Vec<f64>, Vec<f64>)],
        warm_u: &[(u64, Vec<f64>, Vec<f64>)],
        warm_obs: &[(u64, Vec<Vec<f64>>, Vec<f64>)],
    ) {
        let use_act_rank = self.model.cfg.enable_action_value && self.model.has_seen_ipw;
        let var_prior = self.arm_var_prior();
        let s_r = if self.model.r_var_n >= 2 && self.model.r_var_ema > 1e-12 {
            Some(self.model.r_var_ema)
        } else {
            None
        };
        let min_act = self.act_min_gain(s_r);
        let mut desired: Vec<(u64, f64, f64)> = self
            .model
            .units
            .iter()
            .filter(|u| u.c > 0.0)
            .map(|u| {
                let pred = if u.fixed_seed {
                    1e9
                } else {
                    u.stat.gain_mean()
                };
                let act_v = if u.fixed_seed {
                    1e9
                } else if use_act_rank
                    && (u.act_proven
                        || u.act_stat.passes_with_prior(
                            MIN_JOIN_BLOCKS,
                            MIN_JOIN_EFF,
                            min_act,
                            ACTIVATE_T_STAT,
                            var_prior,
                        ))
                {
                    u.act_stat.total_gain().max(min_act)
                } else {
                    0.0
                };
                (u.id, act_v, pred)
            })
            .collect();
        let cap = self.model.cfg.max_active_units.max(1);
        if desired.len() > cap {
            desired.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
                    .then_with(|| a.0.cmp(&b.0))
            });
            desired.truncate(cap);
        }
        let mut new_ids: Vec<u64> = desired.into_iter().map(|(id, _, _)| id).collect();
        new_ids.sort_unstable();
        for u in &mut self.model.units {
            if u.c > 0.0 && !new_ids.contains(&u.id) {
                u.c = 0.0;
                u.act_proven = false;
                u.ext_grounded = false;
            }
        }
        if !self.model.bg_ids.is_empty()
            && self.model.bg_ids.iter().any(|bid| new_ids.contains(bid))
        {
            let old_bg_means = self.unit_means_for(&self.model.bg_ids);
            let kept_bg: Vec<u64> = self
                .model
                .bg_ids
                .iter()
                .copied()
                .filter(|bid| !new_ids.contains(bid))
                .collect();
            self.model.v_bg = self.model.v_bg.rebuild_preserving(
                &self.model.bg_ids,
                &old_bg_means,
                &kept_bg,
                &[],
            );
            self.model.bg_ids = kept_bg;
        }
        if new_ids == self.model.active_ids {
            return;
        }
        let old_ids = self.model.active_ids.clone();
        let dirty_channels = self.affected_obs_channels(&old_ids, &new_ids);
        for (a, r) in self.model.r_core.iter_mut().enumerate() {
            let wa: Vec<(u64, f64, &[f64])> = warm_r
                .iter()
                .filter_map(|(id, ws, qp)| ws.get(a).copied().map(|w| (*id, w, qp.as_slice())))
                .collect();
            *r = r.rebuild_preserving(&old_ids, old_means, &new_ids, &wa);
        }
        for (a, u) in self.model.u_core.iter_mut().enumerate() {
            let wa: Vec<(u64, f64, &[f64])> = warm_u
                .iter()
                .filter_map(|(id, ws, qp)| ws.get(a).copied().map(|w| (*id, w, qp.as_slice())))
                .collect();
            *u = u.rebuild_preserving(&old_ids, old_means, &new_ids, &wa);
        }
        if self.model.cfg.gamma > 0.0 {
            self.model.v_state =
                self.model
                    .v_state
                    .rebuild_preserving(&old_ids, old_means, &new_ids, &[]);
        }
        for (a, heads_a) in self.model.obs_core.iter_mut().enumerate() {
            for (d, h) in heads_a.iter_mut().enumerate() {
                let wa: Vec<(u64, f64, &[f64])> = warm_obs
                    .iter()
                    .filter_map(|(id, wmat, qp)| {
                        wmat.get(a)
                            .and_then(|row| row.get(d))
                            .copied()
                            .map(|w| (*id, w, qp.as_slice()))
                    })
                    .collect();
                *h = h.rebuild_preserving(&old_ids, old_means, &new_ids, &wa);
            }
        }
        self.model.rebuild_state_core(&old_ids, old_means, &new_ids);
        // Rebuild shared FWL inverse covariance and preserve per-unit projections onto kept active slots.
        self.model.phi_proj = ProjCov::new(1 + new_ids.len(), LIN_RIDGE);
        for u in &mut self.model.units {
            let mut next_q = vec![0.0; 1 + new_ids.len()];
            next_q[0] = u.q_proj.first().copied().unwrap_or(u.x_mean);
            for (oi, &oid) in old_ids.iter().enumerate() {
                if let Some(&qk) = u.q_proj.get(1 + oi) {
                    if let Some(ni) = new_ids.iter().position(|&nid| nid == oid) {
                        next_q[1 + ni] = qk;
                    } else {
                        let mu = old_means.get(oi).copied().unwrap_or(0.0);
                        next_q[0] += qk * mu;
                    }
                }
            }
            u.q_proj = next_q;
        }
        self.model.active_ids = new_ids;
        self.model.reset_composite_channels(&dirty_channels);
        self.arbiter_ticket = None;
        self.composite_ticket = None;
    }

    /// Identify observation channels whose active 1-step (`obs_core`) or 2-step
    /// (`state_core -> obs_core`) prediction graph actually depends on units added to or removed
    /// from `active_ids`, so structural mutations in one subworld NEVER wipe unrelated channels.
    fn affected_obs_channels(&self, old_ids: &[u64], new_ids: &[u64]) -> Vec<bool> {
        let obs_dim = self.model.cfg.obs_dim;
        if !self.model.cfg.predict_obs || obs_dim == 0 {
            return Vec::new();
        }
        if old_ids.is_empty() || new_ids.is_empty() {
            return vec![true; obs_dim];
        }
        let mut dirty = vec![false; obs_dim];
        let act_dim = self.model.cfg.act_dim;
        let cur_step = self.model.step;
        let obs_std = |d: usize| {
            self.model
                .obs_var_ema
                .get(d)
                .copied()
                .unwrap_or(1.0)
                .max(1e-6)
                .sqrt()
        };
        let unit_std = |uid: u64| {
            self.model
                .units
                .iter()
                .find(|u| u.id == uid)
                .map_or(1.0, |u| u.x_var.max(1e-6).sqrt())
        };
        let stat_ok = |st: &BlockStat, min_g: f64| -> bool {
            st.blocks() >= ACTIVATE_EVAL_BLOCKS
                && st.gain_mean() > min_g
                && st.t_stat() >= cornish_fisher_t(ACTIVATE_T_STAT, st.eff_df())
        };
        let unit_predicts_ch = |uid: u64, d: usize| -> bool {
            self.model
                .units
                .iter()
                .find(|u| u.id == uid)
                .is_some_and(|u| {
                    u.obs_stat
                        .get(d)
                        .is_some_and(|st| stat_ok(st, ACTIVATE_MIN_GAIN))
                })
        };

        // 1. Removed active units: check validated statistical graph links (`obs_stat` /
        //    `state_trials` including newly-refuted `cooldown_until`) plus noise-safe (`> 0.15*std`)
        //    1-step/2-step readout weights so unrelated subworld channels stay untouched.
        for (oi, &oid) in old_ids.iter().enumerate() {
            if new_ids.contains(&oid) {
                continue;
            }
            let sx = unit_std(oid);
            let unit_opt = self.model.units.iter().find(|u| u.id == oid);
            for d in 0..obs_dim {
                if dirty[d] {
                    continue;
                }
                if unit_predicts_ch(oid, d) {
                    dirty[d] = true;
                    continue;
                }
                if let Some(u) = unit_opt
                    && u.state_trials.iter().any(|st| {
                        (st.cooldown_until > cur_step || stat_ok(&st.stat, ACTIVATE_MIN_GAIN))
                            && unit_predicts_ch(st.target_id, d)
                    })
                {
                    dirty[d] = true;
                    continue;
                }
                let thresh = 0.15 * obs_std(d);
                let direct = (0..act_dim)
                    .filter_map(|a| self.model.obs_core.get(a).and_then(|r| r.get(d)))
                    .map(|h| h.weight(1 + oi).abs() * sx)
                    .fold(0.0f64, f64::max);
                if direct > thresh {
                    dirty[d] = true;
                    continue;
                }
                let two_step = (0..old_ids.len())
                    .map(|j| {
                        let sw = (0..act_dim)
                            .filter_map(|a| self.model.state_core.get(a).and_then(|r| r.get(j)))
                            .map(|h| h.weight(1 + oi).abs() * sx)
                            .fold(0.0f64, f64::max);
                        let ow = (0..act_dim)
                            .filter_map(|a| self.model.obs_core.get(a).and_then(|r| r.get(d)))
                            .map(|h| h.weight(1 + j).abs())
                            .fold(0.0f64, f64::max);
                        sw * ow
                    })
                    .fold(0.0f64, f64::max);
                if two_step > thresh {
                    dirty[d] = true;
                }
            }
        }

        // 2. Added active units: check validated `obs_stat[d]` and `state_trials -> target` links
        //    (avoiding raw finite-sample RLS trial noise on unrelated channels).
        for &nid in new_ids {
            if old_ids.contains(&nid) {
                continue;
            }
            let Some(u) = self.model.units.iter().find(|x| x.id == nid) else {
                return vec![true; obs_dim];
            };
            if u.age < 16 {
                return vec![true; obs_dim];
            }
            for d in 0..obs_dim {
                if dirty[d] {
                    continue;
                }
                if unit_predicts_ch(nid, d) {
                    dirty[d] = true;
                    continue;
                }
                let thresh = 0.15 * obs_std(d);
                for st in &u.state_trials {
                    if !stat_ok(&st.stat, ACTIVATE_MIN_GAIN) {
                        continue;
                    }
                    if unit_predicts_ch(st.target_id, d) {
                        dirty[d] = true;
                        break;
                    }
                    if let Some(tpos) = old_ids.iter().position(|&oid| oid == st.target_id) {
                        let tsx = unit_std(st.target_id);
                        let tow = (0..act_dim)
                            .filter_map(|a| self.model.obs_core.get(a).and_then(|r| r.get(d)))
                            .map(|h| h.weight(1 + tpos).abs() * tsx)
                            .fold(0.0f64, f64::max);
                        if tow > thresh {
                            dirty[d] = true;
                            break;
                        }
                    }
                }
            }
        }
        dirty
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub(super) fn leave_one_active_out(
        &self,
        states_before: &[(u64, f64)],
        q_full: &[f64],
        r_pred: f64,
        obs_preds: &[f64],
        pred_obs_on: bool,
        act: usize,
        use_td: bool,
        gamma: f64,
    ) -> (
        Vec<Vec<f64>>,
        Vec<f64>,
        Vec<Vec<f64>>,
        Vec<bool>,
        Vec<(u64, f64, bool)>,
    ) {
        let act_dim = self.model.cfg.act_dim;
        let obs_dim = self.model.cfg.obs_dim;
        let n_active = self.model.active_ids.len();
        let mut q_minus_active: Vec<Vec<f64>> = Vec::with_capacity(n_active);
        let mut r_minus_active: Vec<f64> = Vec::with_capacity(n_active);
        let mut obs_minus_active: Vec<Vec<f64>> = Vec::with_capacity(n_active);
        let mut active_protected: Vec<bool> = Vec::with_capacity(n_active);
        let mut active_nonfixed: Vec<(u64, f64, bool)> = Vec::new();
        for (ap, &aid) in self.model.active_ids.iter().enumerate() {
            let (xc, c_b, fixed, act_prot, ag) =
                self.model.units.iter().find(|u| u.id == aid).map_or(
                    (0.0, 0.0, true, true, 0.0),
                    |u| {
                        (
                            lookup_state(states_before, u.id) - u.x_mean,
                            u.c,
                            u.fixed_seed,
                            u.fixed_seed || u.act_proven,
                            u.act_stat.total_gain(),
                        )
                    },
                );
            let qm: Vec<f64> = (0..act_dim)
                .map(|a| {
                    let wr = self.model.r_core[a].weight(1 + ap);
                    let wu = if use_td {
                        self.model.u_core[a].weight(1 + ap)
                    } else {
                        0.0
                    };
                    q_full[a] - c_b * (wr + gamma * wu) * xc
                })
                .collect();
            let rm = r_pred - c_b * self.model.r_core[act].weight(1 + ap) * xc;
            let om: Vec<f64> = if pred_obs_on {
                (0..obs_dim)
                    .map(|d| obs_preds[d] - c_b * self.model.obs_core[act][d].weight(1 + ap) * xc)
                    .collect()
            } else {
                Vec::new()
            };
            q_minus_active.push(qm);
            r_minus_active.push(rm);
            obs_minus_active.push(om);
            active_protected.push(act_prot);
            if !fixed {
                active_nonfixed.push((aid, ag, act_prot));
            }
        }
        active_nonfixed.sort_by(|a, b| {
            a.2.cmp(&b.2)
                .then_with(|| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| a.0.cmp(&b.0))
        });
        (
            q_minus_active,
            r_minus_active,
            obs_minus_active,
            active_protected,
            active_nonfixed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn adaptive_alpha_grad(
        r_core_act: &LinRls,
        obs_core_act: Option<&[LinRls]>,
        l_full_bg_ema: f64,
        ap: usize,
        c_before: f64,
        sens: f64,
        err_r_bg: f64,
        s_r_pre: Option<f64>,
        err_obs: &[f64],
        s_obs_pre: &[Option<f64>],
        active_obs_var_cnt: usize,
        inv_obs_var_cnt: f64,
    ) -> f64 {
        let mut grad_sum = 0.0;
        if let Some(sr) = s_r_pre {
            let wr = r_core_act.weight(1 + ap);
            grad_sum += err_r_bg * c_before * wr * sens / l_full_bg_ema.max(sr * 1e-6);
        }
        if let Some(obs_heads) = obs_core_act
            && active_obs_var_cnt > 0
        {
            for (d, &eo) in err_obs.iter().enumerate() {
                let Some(so) = s_obs_pre[d] else {
                    continue;
                };
                let wo = obs_heads[d].weight(1 + ap);
                grad_sum += (eo * c_before * wo * sens / so) * inv_obs_var_cnt;
            }
        }
        grad_sum.clamp(-2.0, 2.0)
    }

    fn reset_unit_swap_trackers(u: &mut UniUnit) {
        u.swap_target = None;
        u.swap_stat = TwoArmStat::new();
        u.pred_swap_stat = BlockStat::new();
        for s in &mut u.w_swap_sxx {
            *s = 0.0;
        }
    }

    #[allow(clippy::type_complexity)]
    pub(super) fn apply_membership_updates(
        &mut self,
        cur_step: u64,
        step_max_c: &mut f64,
        best_act_swap: Option<(u64, u64, f64, Vec<f64>, f64)>,
        best_pred_swap: Option<(u64, u64, f64, Vec<f64>, Vec<Vec<f64>>, f64)>,
        core_dirty: bool,
        newly_activated_warm: Vec<(u64, Vec<f64>, Vec<f64>, Vec<Vec<f64>>, Vec<f64>)>,
    ) {
        let old_active_ids = self.model.active_ids.clone();
        let old_active_means = self.unit_means_for(&old_active_ids);
        let had_dormant = self.model.units.iter().any(|u| u.c == 0.0 && u.proven);
        let d_mode = self.model.cfg.dormant_mode;
        let dorm_on = d_mode != crate::dynamics::unified_stats::DormantMode::Off;
        let zero_origin_qp = |q_proj: &[f64]| -> Vec<f64> {
            let mut qp = vec![0.0; 1 + old_active_ids.len()];
            for (k, slot) in qp.iter_mut().enumerate().skip(1) {
                *slot = q_proj.get(k).copied().unwrap_or(0.0);
            }
            qp
        };
        let mut pre_promo_meta: Vec<(u64, bool, Vec<f64>)> = Vec::new();
        if let Some((cand_id, victim_id, _, mut w_swap_warm, cand_mu)) = best_act_swap {
            let mut warm_qp = vec![cand_mu];
            if dorm_on && let Some(dw) = self.model.dormant.peek_promoted_warm_weights(cand_id) {
                w_swap_warm = dw;
                warm_qp = self
                    .model
                    .units
                    .iter()
                    .find(|u| u.id == cand_id)
                    .map_or_else(|| vec![0.0], |u| zero_origin_qp(&u.q_proj));
            }
            if let Some(vu) = self.model.units.iter_mut().find(|u| u.id == victim_id) {
                vu.c = 0.0;
                vu.act_proven = false;
                vu.ext_grounded = false;
                if dorm_on {
                    vu.w_trial.fill(0.0);
                    vu.w_sxx.fill(0.0);
                    vu.w_swap.fill(0.0);
                    vu.stat = BlockStat::new();
                }
                Self::reset_unit_swap_trackers(vu);
            }
            if let Some(cu) = self.model.units.iter_mut().find(|u| u.id == cand_id) {
                pre_promo_meta.push((cand_id, cu.proven, cu.w_mem.clone()));
                cu.c = 1.0;
                cu.act_proven = true;
                cu.ext_grounded = true;
                cu.last_active_step = cur_step;
                cu.act_stat = cu.swap_stat.clone();
                Self::reset_unit_swap_trackers(cu);
                if cu.c > *step_max_c {
                    *step_max_c = cu.c;
                }
            }
            self.model.swaps_total += 1;
            self.sync_active_core_with_old_means(
                &old_active_means,
                &[(cand_id, w_swap_warm, warm_qp)],
                &[],
                &[],
            );
        } else if let Some((cand_id, victim_id, _, mut w_swap_warm, w_obs_warm, cand_mu)) =
            best_pred_swap
        {
            let mut warm_qp = vec![cand_mu];
            if dorm_on && let Some(dw) = self.model.dormant.peek_promoted_warm_weights(cand_id) {
                w_swap_warm = dw;
                warm_qp = self
                    .model
                    .units
                    .iter()
                    .find(|u| u.id == cand_id)
                    .map_or_else(|| vec![0.0], |u| zero_origin_qp(&u.q_proj));
            }
            if let Some(vu) = self.model.units.iter_mut().find(|u| u.id == victim_id) {
                vu.c = 0.0;
                vu.act_proven = false;
                vu.ext_grounded = false;
                if dorm_on {
                    vu.w_trial.fill(0.0);
                    vu.w_sxx.fill(0.0);
                    vu.w_swap.fill(0.0);
                    vu.stat = BlockStat::new();
                }
                Self::reset_unit_swap_trackers(vu);
            }
            if let Some(cu) = self.model.units.iter_mut().find(|u| u.id == cand_id) {
                pre_promo_meta.push((cand_id, cu.proven, cu.w_mem.clone()));
                cu.c = 1.0;
                cu.ext_grounded = true;
                cu.last_active_step = cur_step;
                Self::reset_unit_swap_trackers(cu);
                if cu.c > *step_max_c {
                    *step_max_c = cu.c;
                }
            }
            self.model.swaps_total += 1;
            self.sync_active_core_with_old_means(
                &old_active_means,
                &[(cand_id, w_swap_warm, warm_qp)],
                &[],
                &[(cand_id, w_obs_warm, vec![cand_mu])],
            );
        } else if core_dirty {
            for u in &self.model.units {
                if u.c > 0.0 && !old_active_ids.contains(&u.id) {
                    pre_promo_meta.push((u.id, u.proven, u.w_mem.clone()));
                }
            }
            let mut wr: Vec<(u64, Vec<f64>, Vec<f64>)> = newly_activated_warm
                .iter()
                .map(|(id, w, _, _, qp)| (*id, w.clone(), qp.clone()))
                .collect();
            if dorm_on {
                for &(id, _, _) in &pre_promo_meta {
                    if let Some(dw) = self.model.dormant.peek_promoted_warm_weights(id) {
                        let qp_zero = self
                            .model
                            .units
                            .iter()
                            .find(|u| u.id == id)
                            .map_or_else(|| vec![0.0], |u| zero_origin_qp(&u.q_proj));
                        if let Some(entry) = wr.iter_mut().find(|(eid, _, _)| *eid == id) {
                            entry.1 = dw;
                            entry.2 = qp_zero;
                        } else {
                            wr.push((id, dw, qp_zero));
                        }
                    }
                }
            }
            let wu: Vec<(u64, Vec<f64>, Vec<f64>)> = newly_activated_warm
                .iter()
                .map(|(id, _, u, _, qp)| (*id, u.clone(), qp.clone()))
                .collect();
            let wo: Vec<(u64, Vec<Vec<f64>>, Vec<f64>)> = newly_activated_warm
                .into_iter()
                .map(|(id, _, _, o, qp)| (id, o, qp))
                .collect();
            self.sync_active_core_with_old_means(&old_active_means, &wr, &wu, &wo);
        }

        // Interface-independent promotion accounting driven strictly by final effective membership!
        let mut any_fresh_non_dormant = false;
        let final_active = self.model.active_ids.clone();
        for (ap, &pid) in final_active.iter().enumerate() {
            if old_active_ids.contains(&pid) {
                continue;
            }
            let (was_proven, old_wm) = pre_promo_meta
                .iter()
                .find(|(id, _, _)| *id == pid)
                .map_or_else(
                    || {
                        self.model
                            .units
                            .iter()
                            .find(|u| u.id == pid)
                            .map_or((false, Vec::new()), |u| (u.proven, u.w_mem.clone()))
                    },
                    |(_, p, wm)| (*p, wm.clone()),
                );
            if dorm_on {
                self.model
                    .dormant
                    .commit_effective_promotion(d_mode, pid, &old_wm);
            }
            let installed_w: Vec<f64> =
                self.model.r_core.iter().map(|h| h.weight(1 + ap)).collect();
            if let Some(cu) = self.model.units.iter_mut().find(|u| u.id == pid) {
                let seed_w = if installed_w.iter().any(|w| w.abs() > 1e-12) {
                    installed_w
                } else {
                    cu.w_trial.clone()
                };
                DormantMemoryState::seed_template_on_activation(cu, &seed_w);
            }
            if !was_proven {
                any_fresh_non_dormant = true;
            }
        }
        if dorm_on {
            if any_fresh_non_dormant {
                self.model
                    .dormant
                    .on_non_dormant_promotion(d_mode, had_dormant);
            }
            self.model.dormant.prune_active(&self.model.units);
        }
    }

    pub(super) fn ancestor_cone(&self, roots: &[u64]) -> Vec<u64> {
        let mut cone: Vec<u64> = roots.to_vec();
        loop {
            let mut added = false;
            let cur_len = cone.len();
            for ci in 0..cur_len {
                let uid = cone[ci];
                let Some(u) = self.model.units.iter().find(|x| x.id == uid) else {
                    continue;
                };
                for s in [u.j.src, u.k.src, u.l.src] {
                    if let Src::Unit(pid) = s
                        && !cone.contains(&pid)
                        && self.model.units.iter().any(|x| x.id == pid)
                    {
                        cone.push(pid);
                        added = true;
                    }
                }
            }
            if !added {
                break;
            }
        }
        cone
    }

    pub(super) fn update_economy(
        &mut self,
        step_actual_g: &[f64],
        step_act_g: &[f64],
        pred_valid_inactive: &[bool],
        unit_mastery_flags: &[bool],
        has_ipw: bool,
        mastery_silence: bool,
    ) {
        let dz = SURPLUS_DEADZONE;
        let n = self.model.units.len();
        let mut raw_pred = vec![0.0; n];
        let mut sum_pred = 0.0;
        let mut raw_act = vec![0.0; n];
        let mut sum_act = 0.0;
        let mut raw_inact_pred = vec![0.0; n];
        let mut sum_inact_pred = 0.0;
        let pred_surv_on = self.model.cfg.enable_predictive_survival && self.model.has_seen_ipw;

        for (idx, u) in self.model.units.iter_mut().enumerate() {
            u.surplus_ema = (1.0 - SURPLUS_EMA) * u.surplus_ema + SURPLUS_EMA * step_actual_g[idx];
            if has_ipw {
                u.act_surplus_ema =
                    (1.0 - SURPLUS_EMA) * u.act_surplus_ema + SURPLUS_EMA * step_act_g[idx];
            }
            if u.c > 0.0 {
                let pos = (u.surplus_ema - dz).max(0.0);
                raw_pred[idx] = pos;
                sum_pred += pos;
                if has_ipw && self.model.cfg.enable_action_value {
                    let apos = 0.25 * (u.act_surplus_ema - dz).max(0.0);
                    raw_act[idx] = apos;
                    sum_act += apos;
                }
            } else if pred_surv_on && pred_valid_inactive[idx] {
                let ipos = 0.25 * (u.stat.gain_mean() - dz).max(0.0);
                raw_inact_pred[idx] = ipos;
                sum_inact_pred += ipos;
            }
        }

        let ext_pred_cap = (self.model.ext_surplus_ema - dz).max(0.0);
        let scale_pred = if sum_pred > ext_pred_cap && sum_pred > 1e-12 {
            ext_pred_cap / sum_pred
        } else {
            1.0
        };
        let ext_act_cap = if has_ipw && self.model.cfg.enable_action_value {
            0.25 * (self.model.ext_act_surplus_ema - dz).max(0.0)
        } else {
            0.0
        };
        let scale_act = if sum_act > ext_act_cap && sum_act > 1e-12 {
            ext_act_cap / sum_act
        } else {
            1.0
        };
        let inact_pred_cap = if pred_surv_on {
            0.25 * (self.model.l_full_ema - dz).max(0.0)
        } else {
            0.0
        };
        let scale_inact = if sum_inact_pred > inact_pred_cap && sum_inact_pred > 1e-12 {
            inact_pred_cap / sum_inact_pred
        } else {
            1.0
        };

        let mut g_inj = vec![0.0; n];
        for i in 0..n {
            g_inj[i] =
                raw_pred[i] * scale_pred + raw_act[i] * scale_act + raw_inact_pred[i] * scale_inact;
            self.model.ext_injected_total.add(g_inj[i]);
        }

        let beta = self.model.cfg.trophic_share.clamp(0.0, 0.9);
        let mut kept = vec![0.0; n];
        let mut next_pass = vec![0.0; n];
        let mut trophic_in = vec![0.0; n];

        for i in 0..n {
            let pb = self.model.units[i].pass_buf;
            let f_i = g_inj[i] + pb;
            if f_i <= 0.0 {
                continue;
            }
            // Exact Knuth TwoSum remainder of `g_inj[i] + pb` so sub-ULP pass_buf tails conserve.
            let v_f = f_i - g_inj[i];
            let f_rem = (g_inj[i] - (f_i - v_f)) + (pb - v_f);
            let parents = if beta > 0.0 {
                self.model.units[i].distinct_unit_parents(&self.model.units)
            } else {
                Vec::new()
            };
            if parents.is_empty() {
                kept[i] = f_i;
                self.model.energy_gained_total.add(f_rem);
            } else {
                let share = (beta * f_i) / (parents.len() as f64);
                let mut passed = KahanSum::default();
                if self.model.cfg.probes.shuffle_trophic_recipient && n > 1 {
                    let src_id = self.model.units[i].id;
                    for pid in parents {
                        let cands: Vec<usize> = (0..n)
                            .filter(|&k| k != i && self.model.units[k].id != pid)
                            .collect();
                        let ridx = if !cands.is_empty() {
                            let mut h = self.model.cfg.seed
                                ^ src_id.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                                ^ pid.wrapping_mul(0xbf58_476d_1ce4_e5b9);
                            cands[(next_u64(&mut h) as usize) % cands.len()]
                        } else {
                            (i + 1) % n
                        };
                        let prev = next_pass[ridx];
                        let next = prev + share;
                        next_pass[ridx] = next;
                        let actual = next - prev;
                        trophic_in[ridx] += actual;
                        passed.add(actual);
                    }
                } else {
                    for pid in parents {
                        if let Some(pidx) = self.model.units.iter().position(|u| u.id == pid) {
                            let prev = next_pass[pidx];
                            let next = prev + share;
                            next_pass[pidx] = next;
                            let actual = next - prev;
                            trophic_in[pidx] += actual;
                            passed.add(actual);
                        }
                    }
                }
                kept[i] = (f_i - passed.total()).max(0.0);
                let k_rem = passed.split_residual(f_i, kept[i]);
                self.model.energy_gained_total.add(f_rem + k_rem);
            }
        }

        let mastery_cone: Vec<u64> = if mastery_silence {
            let roots: Vec<u64> = self
                .model
                .units
                .iter()
                .enumerate()
                .filter(|&(idx, _)| unit_mastery_flags.get(idx).copied().unwrap_or(false))
                .map(|(_, u)| u.id)
                .collect();
            self.ancestor_cone(&roots)
        } else {
            Vec::new()
        };

        let decay = 1.0 - ENERGY_DECAY;
        let cur_step = self.model.step;
        for i in 0..n {
            let u = &mut self.model.units[i];
            let harm = if u.c > 0.0 {
                let h_pred = (-u.surplus_ema - dz).max(0.0);
                let h_act = if has_ipw && self.model.cfg.enable_action_value {
                    0.25 * (-u.act_surplus_ema - dz).max(0.0)
                } else {
                    0.0
                };
                h_pred + h_act
            } else {
                0.0
            };
            u.pass_buf = next_pass[i];
            u.direct_gain_total += g_inj[i];
            u.trophic_in_total += trophic_in[i];
            if trophic_in[i] > 0.0 {
                u.last_active_step = cur_step;
            }
            if u.direct_gain_total + u.trophic_in_total > 1.0 {
                u.proven = true;
            }
            self.model.energy_gained_total.add(kept[i]);
            let pause_tax = mastery_silence && mastery_cone.contains(&u.id) && harm == 0.0;
            let eff_decay = if pause_tax { 1.0 } else { decay };
            let eff_maint = if pause_tax { 0.0 } else { MAINT_COST };
            u.energy = (u.energy * eff_decay + kept[i] - harm - eff_maint).clamp(0.0, 10.0);
        }
    }

    fn dependent_cone(&self, root_id: u64) -> Vec<u64> {
        let mut cone = vec![root_id];
        loop {
            let mut added = false;
            for u in &self.model.units {
                if cone.contains(&u.id) {
                    continue;
                }
                let refs_cone = [u.j.src, u.k.src, u.l.src]
                    .into_iter()
                    .any(|s| matches!(s, Src::Unit(pid) if cone.contains(&pid)));
                if refs_cone {
                    cone.push(u.id);
                    added = true;
                }
            }
            if !added {
                break;
            }
        }
        cone
    }

    fn evict_cone(&mut self, cone: &[u64]) {
        let mut active_removed = false;
        // P0-A fix: snapshot BOTH old active and bg means BEFORE removing evicted units!
        let old_active_means = self.unit_means_for(&self.model.active_ids);
        let old_bg_means = self.unit_means_for(&self.model.bg_ids);
        let mut i = 0usize;
        while i < self.model.units.len() {
            if cone.contains(&self.model.units[i].id) {
                let u = self.model.units.remove(i);
                self.model.evicted_pass_buf_total.add(u.pass_buf);
                if u.c > 0.0 {
                    active_removed = true;
                }
                self.model.evictions_total += 1;
            } else {
                i += 1;
            }
        }
        self.rt.states.retain(|(uid, _)| !cone.contains(uid));
        self.rt.v_states.retain(|(uid, _)| !cone.contains(uid));
        self.model.retained_roots.retain(|id| !cone.contains(id));
        self.model.dormant.prune_units(cone);
        for u in &mut self.model.units {
            if let Some(tid) = u.swap_target
                && cone.contains(&tid)
            {
                u.swap_target = None;
                u.swap_stat = TwoArmStat::new();
                u.pred_swap_stat = BlockStat::new();
            }
        }
        if !self.model.bg_ids.is_empty() && self.model.bg_ids.iter().any(|bid| cone.contains(bid)) {
            let kept_bg: Vec<u64> = self
                .model
                .bg_ids
                .iter()
                .copied()
                .filter(|bid| !cone.contains(bid))
                .collect();
            self.model.v_bg = self.model.v_bg.rebuild_preserving(
                &self.model.bg_ids,
                &old_bg_means,
                &kept_bg,
                &[],
            );
            self.model.bg_ids = kept_bg;
        }
        if active_removed {
            self.sync_active_core_with_old_means(&old_active_means, &[], &[], &[]);
        }
    }

    pub(super) fn evolve_step(&mut self) {
        if self.model.cfg.max_units == 0 {
            return;
        }
        if self.model.units.len() >= self.model.cfg.max_units {
            let grace = self.model.cfg.grace_steps;
            let hard_grace = grace.saturating_mul(3);
            let extended_grace = grace.saturating_mul(16);
            let retain_dormant = self.model.cfg.enable_dormant_retention;
            let dormant_cap = (self.model.cfg.max_units / 6).max(2);
            let dormant_count = self
                .model
                .units
                .iter()
                .filter(|u| u.c == 0.0 && u.proven)
                .count();

            let mut retained = self.retained_cone();
            if retain_dormant
                && self.model.cfg.dormant_mode != crate::dynamics::unified_stats::DormantMode::Off
            {
                let mut cons_roots: Vec<(u64, u64)> = self
                    .model
                    .units
                    .iter()
                    .filter(|u| u.c == 0.0 && u.proven && u.w_mem.iter().any(|w| w.abs() > 1e-4))
                    .map(|u| (u.id, u.last_active_step))
                    .collect();
                cons_roots.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let protected_roots: Vec<u64> = cons_roots
                    .into_iter()
                    .take(dormant_cap)
                    .map(|(id, _)| id)
                    .collect();
                if !protected_roots.is_empty() {
                    for pid in self.ancestor_cone(&protected_roots) {
                        if !retained.contains(&pid) {
                            retained.push(pid);
                        }
                    }
                }
            }
            // Bounded finite patience: exempt at most 2 top weak-signal promising candidates
            // (`blocks in 4..128 && t >= 1.0`, age `< 16 * grace`) so weak real signals (`R^2 ~ 3%`)
            // have enough finite lifetime (~80 blocks) to clear multiplicity-corrected `t >= 3.94`,
            // while never becoming permanent or blocking pool churn on white noise.
            let mut weak_promising: Vec<(u64, f64)> = self
                .model
                .units
                .iter()
                .filter_map(|u| {
                    if u.c != 0.0 || u.age >= extended_grace {
                        return None;
                    }
                    let ext_t = if u.stat.blocks() >= 4 && u.stat.blocks() < 128 {
                        u.stat.t_stat()
                    } else {
                        0.0
                    };
                    let obs_t = u
                        .obs_stat
                        .iter()
                        .filter(|st| st.blocks() >= 4 && st.blocks() < 128)
                        .map(|st| st.t_stat())
                        .fold(0.0f64, f64::max);
                    let st_t = u
                        .state_trials
                        .iter()
                        .filter(|st| st.stat.blocks() >= 4 && st.stat.blocks() < 128)
                        .map(|st| st.stat.t_stat())
                        .fold(0.0f64, f64::max);
                    let best_t = ext_t.max(obs_t).max(st_t);
                    if best_t >= 1.0 {
                        Some((u.id, best_t))
                    } else {
                        None
                    }
                })
                .collect();
            weak_promising.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let top_promising: Vec<u64> = weak_promising
                .into_iter()
                .take(2)
                .map(|(id, _)| id)
                .collect();
            let is_promising = |u: &UniUnit| -> bool {
                top_promising.contains(&u.id)
                    || (u.c == 0.0
                        && u.age < hard_grace
                        && u.stat.blocks() >= 2
                        && u.stat.t_stat() > 1.6)
            };
            let is_dead_const =
                |u: &UniUnit| -> bool { u.c == 0.0 && !u.proven && u.age >= 64 && u.x_var < 1e-14 };

            let victim = self
                .model
                .units
                .iter()
                .filter(|u| {
                    !u.fixed_seed
                        && u.c == 0.0
                        && !retained.contains(&u.id)
                        && (is_dead_const(u) || (u.age >= grace && !is_promising(u)))
                })
                .filter_map(|u| {
                    let cone = self.dependent_cone(u.id);
                    if !retained.is_empty() && cone.iter().any(|cid| retained.contains(cid)) {
                        return None;
                    }
                    let mut has_active_desc = false;
                    let mut proven_in_cone = usize::from(u.proven);
                    for &cid in &cone {
                        if cid == u.id {
                            continue;
                        }
                        let Some(c) = self.model.units.iter().find(|x| x.id == cid) else {
                            continue;
                        };
                        if c.fixed_seed
                            || (!is_dead_const(c) && c.age < grace)
                            || is_promising(c)
                            || (c.c == 0.0 && c.energy > INIT_ENERGY)
                        {
                            return None;
                        }
                        if c.c > 0.0 {
                            has_active_desc = true;
                        }
                        if c.proven {
                            proven_in_cone += 1;
                        }
                    }
                    if retain_dormant
                        && proven_in_cone > 0
                        && !has_active_desc
                        && dormant_count <= dormant_cap
                    {
                        return None;
                    }
                    let eligible = if is_dead_const(u) && !has_active_desc {
                        true
                    } else if has_active_desc {
                        u.energy <= 0.01
                    } else {
                        u.energy <= INIT_ENERGY
                    };
                    if eligible {
                        Some((u, cone, proven_in_cone))
                    } else {
                        None
                    }
                })
                .min_by(|(a, cone_a, pa), (b, cone_b, pb)| {
                    let key =
                        |u: &UniUnit, cone: &[u64], proven_n: usize| -> (u8, usize, f64, u64) {
                            if is_dead_const(u) {
                                return (0, cone.len(), 0.0, u.id);
                            }
                            if u.trophic_in_total > 0.05 && u.energy > 0.05 {
                                return (2, proven_n, u.energy, u.id);
                            }
                            if retain_dormant && proven_n > 0 {
                                return (2, proven_n, u.energy, u.last_active_step);
                            }
                            (1, cone.len(), 0.0, u.id)
                        };
                    let ka = key(a, cone_a, *pa);
                    let kb = key(b, cone_b, *pb);
                    ka.0.cmp(&kb.0)
                        .then_with(|| ka.1.cmp(&kb.1))
                        .then_with(|| ka.2.partial_cmp(&kb.2).unwrap_or(std::cmp::Ordering::Equal))
                        .then_with(|| ka.3.cmp(&kb.3))
                })
                .map(|(_, cone, _)| cone);
            let Some(vcone) = victim else {
                return;
            };
            self.evict_cone(&vcone);
        }

        let living_units: Vec<(u64, f64)> =
            self.model.units.iter().map(|u| (u.id, u.x_var)).collect();
        let existing_keys: Vec<(SignedSrc, SignedSrc, SignedSrc, u64)> = self
            .model
            .units
            .iter()
            .map(|u| canonical_tuple(u.j, u.k, u.l, u.alpha))
            .collect();
        let mut err_scales = Vec::with_capacity(1 + self.model.obs_var_ema.len());
        err_scales.push(self.model.r_var_ema);
        if self.model.cfg.predict_obs {
            err_scales.extend_from_slice(&self.model.obs_var_ema);
        }
        let obs_cursor = self.model.obs_cursor;
        let view = NomView {
            obs_dim: self.model.cfg.obs_dim,
            obs_cursor,
            act_dim: self.model.cfg.act_dim,
            enable_gating: self.model.cfg.enable_gating,
            shuffle_residual: self.model.cfg.probes.shuffle_nomination_residual,
            enable_second_order: self.model.cfg.enable_second_order_nomination,
            shuffle_s2_time: self.model.cfg.probes.shuffle_second_order_time,
            hist: &self.hist,
            hist_pos: self.hist_pos,
            err_scales: &err_scales,
            living_units: &living_units,
            existing_keys: &existing_keys,
        };

        let run_mode_b = self.model.cfg.enable_residual_nomination
            && self.model.cfg.enable_second_order_nomination
            && self.model.mutations_total % 3 == 1;
        let mode_b_cand = if run_mode_b {
            let res = propose_second_order_single(
                &view,
                &mut self.model.rr_cursor,
                &mut self.model.rng,
                &mut self.model.nomination_ops_total,
            );
            let step = coprime_obs_step(self.model.cfg.obs_dim);
            if step > 0 {
                self.model.obs_cursor = (self.model.obs_cursor + step) % self.model.cfg.obs_dim;
            }
            res
        } else {
            None
        };

        let chosen = if let Some(c) = mode_b_cand {
            c
        } else {
            let n_cands = if self.model.cfg.enable_residual_nomination {
                NOMINATION_CANDIDATES
            } else {
                1
            };
            let mut cands: Vec<(SignedSrc, SignedSrc, SignedSrc, f64)> =
                Vec::with_capacity(n_cands);
            for _ in 0..(n_cands * 4) {
                if cands.len() >= n_cands {
                    break;
                }
                let (j, k, l, alpha) = self.sample_mutant();
                let l_eff = if self.model.cfg.enable_gating {
                    l
                } else {
                    SignedSrc::ONE
                };
                let key = canonical_tuple(j, k, l_eff, alpha);
                if !existing_keys.contains(&key)
                    && cands
                        .iter()
                        .all(|&(cj, ck, cl, ca)| canonical_tuple(cj, ck, cl, ca) != key)
                {
                    cands.push((j, k, l_eff, alpha));
                }
            }
            if cands.is_empty() {
                return;
            }
            if self.model.cfg.enable_residual_nomination && self.hist.len() >= 24 {
                let obs_cursor_a = if self.model.cfg.obs_dim > 6 {
                    (self.model.obs_cursor
                        + (self.model.mutations_total as usize % self.model.cfg.obs_dim))
                        % self.model.cfg.obs_dim
                } else {
                    0
                };
                let view_a = NomView {
                    obs_dim: self.model.cfg.obs_dim,
                    obs_cursor: obs_cursor_a,
                    act_dim: self.model.cfg.act_dim,
                    enable_gating: self.model.cfg.enable_gating,
                    shuffle_residual: self.model.cfg.probes.shuffle_nomination_residual,
                    enable_second_order: self.model.cfg.enable_second_order_nomination,
                    shuffle_s2_time: self.model.cfg.probes.shuffle_second_order_time,
                    hist: &self.hist,
                    hist_pos: self.hist_pos,
                    err_scales: &err_scales,
                    living_units: &living_units,
                    existing_keys: &existing_keys,
                };
                pick_by_residual_unified(
                    &view_a,
                    &cands,
                    &mut self.model.rng,
                    &mut self.model.nomination_ops_total,
                )
            } else {
                cands[0]
            }
        };

        let id = self.model.next_unit_id;
        self.model.next_unit_id += 1;
        let use_td = self.model.cfg.gamma > 0.0;
        let pred_obs = self.model.cfg.predict_obs && self.model.cfg.obs_dim > 0;
        self.model.units.push(UniUnit::new(
            id,
            chosen.0,
            chosen.1,
            chosen.2,
            chosen.3,
            self.model.cfg.act_dim,
            self.model.cfg.obs_dim,
            self.model.active_ids.len(),
            pred_obs,
            use_td,
            INIT_ENERGY,
            false,
        ));
        self.rt.states.push((id, 0.0));
        self.rt.v_states.push((id, 0.0));
        self.model.mutations_total += 1;
    }

    fn sample_alpha(&mut self) -> f64 {
        if !self.model.cfg.alpha_pool.is_empty() {
            let idx = next_usize(&mut self.model.rng, self.model.cfg.alpha_pool.len());
            self.model.cfg.alpha_pool[idx].clamp(1e-4, 1.0)
        } else {
            1.0
        }
    }

    fn sample_external_src(&mut self, allow_neg: bool) -> SignedSrc {
        let obs_dim = self.model.cfg.obs_dim;
        let inputs = obs_dim + usize::from(self.model.cfg.observe_outcome);
        let act_dim = self.model.cfg.act_dim;
        let use_obs = inputs > 0 && (act_dim == 0 || next_f64(&mut self.model.rng) < 0.80);
        let src = if use_obs {
            let i = next_usize(&mut self.model.rng, inputs);
            if i == obs_dim {
                Src::Outcome
            } else {
                Src::Obs(i)
            }
        } else if act_dim > 0 {
            Src::Act(next_usize(&mut self.model.rng, act_dim))
        } else {
            Src::ConstOne
        };
        let neg = allow_neg && next_f64(&mut self.model.rng) < 0.5;
        SignedSrc::new(src, neg)
    }

    fn sample_any_src(&mut self, allow_neg: bool) -> SignedSrc {
        let n = self.model.units.len();
        if n > 0 && next_f64(&mut self.model.rng) < 0.55 {
            let id = self.model.units[next_usize(&mut self.model.rng, n)].id;
            let neg = allow_neg && next_f64(&mut self.model.rng) < 0.5;
            SignedSrc::new(Src::Unit(id), neg)
        } else {
            self.sample_external_src(allow_neg)
        }
    }

    fn sample_mutant(&mut self) -> (SignedSrc, SignedSrc, SignedSrc, f64) {
        let n = self.model.units.len();
        let roll = next_f64(&mut self.model.rng);
        let alpha = self.sample_alpha();
        if n == 0 || roll < 0.20 {
            let j = if n == 0 || next_f64(&mut self.model.rng) < 0.65 {
                self.sample_external_src(false)
            } else {
                self.sample_any_src(false)
            };
            return (j, SignedSrc::ONE, SignedSrc::ONE, alpha);
        }
        if self.model.cfg.enable_gating && roll < 0.42 {
            let j = if next_f64(&mut self.model.rng) < 0.75 {
                self.sample_external_src(false)
            } else {
                self.sample_any_src(false)
            };
            let l = self.sample_any_src(true);
            return (j, SignedSrc::ONE, l, alpha);
        }
        let j = self.sample_any_src(false);
        let k = self.sample_any_src(false);
        (j, k, SignedSrc::ONE, alpha)
    }
}
