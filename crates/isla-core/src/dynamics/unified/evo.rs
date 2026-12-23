//! Pillar 3 of `UnifiedDynAgent`: conserved trophic economy, dependency cones, atomic cone
//! eviction, and `Propose != Validate` structural evolution.

use super::dormant::DormantMemoryState;
use super::{
    ACTIVATE_EVAL_BLOCKS, ACTIVATE_MIN_GAIN, ACTIVATE_T_STAT, ENERGY_DECAY, INIT_ENERGY, LIN_RIDGE,
    MAINT_COST, MIN_JOIN_BLOCKS, MIN_JOIN_EFF, NOMINATION_CANDIDATES, SURPLUS_DEADZONE,
    SURPLUS_EMA, UnifiedDynAgent,
};
use crate::dynamics::unified_nom::{
    NomView, canonical_tuple, lookup_state, next_f64, next_u64, next_usize,
    pick_by_residual_unified,
};
use crate::dynamics::unified_stats::{
    BlockStat, ExtMembershipCommit, ExtTransitionSource, KahanSum, LinRls, ProjCov,
    TemplateSeedSource, UniUnit, cornish_fisher_t,
};
use crate::dynamics::{SignedSrc, Src};

pub(super) type WarmEntry1D = (u64, Vec<Option<f64>>, Vec<f64>);
pub(super) type WarmEntryObs = (u64, usize, Vec<Option<f64>>, Vec<f64>);

/// Readout installation payload passed into the single unified external-membership commit path.
pub(super) enum ExtReadoutInstall {
    WarmStart {
        warm_r: Vec<WarmEntry1D>,
        warm_u: Vec<WarmEntry1D>,
        warm_obs: Vec<WarmEntryObs>,
    },
    PlannedHeads {
        r_heads: Vec<LinRls>,
        obs_heads: Vec<Vec<LinRls>>,
        expected_ext: Vec<u64>,
    },
}

/// Explicit parity flags preserving bit-exact `b7bc172` semantics across commit sources so
/// architectural consolidation is cleanly separated from behavioral ablations.
#[derive(Clone, Copy, Debug)]
pub(super) struct ExtCommitParityOpts {
    pub(super) run_sync: bool,
    pub(super) run_dormant_accounting: bool,
    /// When `true` (`FreeSlotJoin`), near-zero installed `r_core` weights fall back to `u.w_trial`
    /// for initial dormant-template seeding; when `false` (`OrgShadow`), installed weights are used.
    pub(super) allow_w_trial_fallback: bool,
    /// When `true` (`OrgShadow`), dormant returns that certified skip `on_non_dormant_promotion`.
    pub(super) skip_non_dormant_if_cert: bool,
    /// When `true` (`FreeSlotJoin`), prune newly activated members from `dormant` immediately.
    pub(super) prune_dormant_after: bool,
}

impl UnifiedDynAgent {
    #[allow(clippy::too_many_arguments)]
    fn sync_active_core_with_old_means(
        &mut self,
        old_ext_means: &[f64],
        old_active_means: &[f64],
        desired_ext_ids: &[u64],
        warm_r: &[(u64, Vec<Option<f64>>, Vec<f64>)],
        warm_u: &[(u64, Vec<Option<f64>>, Vec<f64>)],
        warm_obs: &[(u64, usize, Vec<Option<f64>>, Vec<f64>)],
    ) {
        let use_act_rank = self.model.cfg.enable_action_value && self.model.has_seen_ipw;
        let var_prior = self.arm_var_prior();
        let s_r = if self.model.r_var_n >= 2 && self.model.r_var_ema > 1e-12 {
            Some(self.model.r_var_ema)
        } else {
            None
        };
        let min_act = self.act_min_gain(s_r);
        let mut desired: Vec<(u64, bool, f64, f64)> = self
            .model
            .units
            .iter()
            .filter(|u| u.c > 0.0)
            .map(|u| {
                let best_obs = u
                    .obs_stat
                    .iter()
                    .map(|st| st.gain_mean())
                    .fold(f64::NEG_INFINITY, f64::max);
                let best_st = u
                    .state_trials
                    .iter()
                    .map(|st| st.stat.gain_mean())
                    .fold(f64::NEG_INFINITY, f64::max);
                let pred = if u.fixed_seed {
                    1e9
                } else {
                    u.stat.gain_mean().max(best_obs).max(best_st)
                };
                let act_v = if u.fixed_seed {
                    1e9
                } else if use_act_rank
                    && desired_ext_ids.contains(&u.id)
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
                let is_inc = u.fixed_seed || self.model.active_ids.contains(&u.id);
                (u.id, is_inc, act_v, pred)
            })
            .collect();
        let cap = self.model.cfg.max_active_units.max(1);
        if desired.len() > cap {
            // Active incumbents NEVER get silently truncated by newly joining free-slot candidates;
            // replacing an incumbent at full capacity MUST go through unified `OrgProposal(Swap)`.
            desired.sort_by(|a, b| {
                b.1.cmp(&a.1)
                    .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
                    .then_with(|| b.3.partial_cmp(&a.3).unwrap_or(std::cmp::Ordering::Equal))
                    .then_with(|| a.0.cmp(&b.0))
            });
            desired.truncate(cap);
        }
        let mut new_ids: Vec<u64> = desired.into_iter().map(|(id, _, _, _)| id).collect();
        new_ids.sort_unstable();
        let mut new_ext: Vec<u64> = desired_ext_ids
            .iter()
            .copied()
            .filter(|id| new_ids.contains(id))
            .collect();
        new_ext.sort_unstable();
        new_ext.dedup();
        for u in &mut self.model.units {
            if u.c > 0.0 && !new_ids.contains(&u.id) {
                u.c = 0.0;
                u.act_proven = false;
            }
            if !new_ext.contains(&u.id) {
                u.act_proven = false;
            }
        }
        if !self.model.bg_ids.is_empty()
            && self.model.bg_ids.iter().any(|bid| new_ext.contains(bid))
        {
            let old_bg_means = self.unit_means_for(&self.model.bg_ids);
            let kept_bg: Vec<u64> = self
                .model
                .bg_ids
                .iter()
                .copied()
                .filter(|bid| !new_ext.contains(bid))
                .collect();
            self.model.v_bg = self.model.v_bg.rebuild_preserving(
                &self.model.bg_ids,
                &old_bg_means,
                &kept_bg,
                &[],
            );
            self.model.bg_ids = kept_bg;
        }
        let ext_changed = new_ext != self.model.ext_active_ids;
        let active_changed = new_ids != self.model.active_ids;
        if !ext_changed && !active_changed {
            return;
        }
        let old_ext = self.model.ext_active_ids.clone();
        let old_ids = self.model.active_ids.clone();
        let dirty_channels = self.affected_obs_channels(&old_ext, &new_ext, &old_ids, &new_ids);

        if ext_changed {
            let new_col_cov_seeds: Vec<(usize, Vec<f64>, f64)> = new_ext
                .iter()
                .enumerate()
                .filter_map(|(ni, &nid)| {
                    if old_ext.contains(&nid) {
                        return None;
                    }
                    let u = self.model.units.iter().find(|u| u.id == nid)?;
                    let mut q_new = vec![0.0; 1 + new_ext.len()];
                    let v_perp = if old_ext.is_empty() {
                        q_new[0] = u.x_mean;
                        u.x_var
                    } else {
                        q_new[0] = u.q_proj.first().copied().unwrap_or(u.x_mean);
                        for (oi, &oid) in old_ext.iter().enumerate() {
                            if let Some(&qk) = u.q_proj.get(1 + oi) {
                                if let Some(nk) = new_ext.iter().position(|&x| x == oid) {
                                    q_new[1 + nk] = qk;
                                } else {
                                    let mu = old_ext_means.get(oi).copied().unwrap_or(0.0);
                                    q_new[0] += qk * mu;
                                }
                            }
                        }
                        u.x_perp_var
                    };
                    Some((1 + ni, q_new, v_perp))
                })
                .collect();
            let ext_wo_drop: Vec<u64> = old_ext
                .iter()
                .copied()
                .filter(|id| new_ext.contains(id))
                .collect();
            let has_drop = ext_wo_drop.len() < old_ext.len();
            let zero_wo_means = vec![0.0; ext_wo_drop.len()];
            for (a, r) in self.model.r_core.iter_mut().enumerate() {
                let wa: Vec<(u64, f64, &[f64])> = warm_r
                    .iter()
                    .filter_map(|(id, ws, qp)| {
                        ws.get(a)
                            .copied()
                            .flatten()
                            .map(|w| (*id, w, qp.as_slice()))
                    })
                    .collect();
                let base = if has_drop {
                    r.contract_preserving_origin(&old_ext, &ext_wo_drop)
                } else {
                    r.clone()
                };
                *r = base.rebuild_preserving(&ext_wo_drop, &zero_wo_means, &new_ext, &wa);
                for (col, q_new, v_perp) in &new_col_cov_seeds {
                    r.seed_col_cov_from_proj(*col, q_new, *v_perp);
                }
            }
            for (a, u) in self.model.u_core.iter_mut().enumerate() {
                let wa: Vec<(u64, f64, &[f64])> = warm_u
                    .iter()
                    .filter_map(|(id, ws, qp)| {
                        ws.get(a)
                            .copied()
                            .flatten()
                            .map(|w| (*id, w, qp.as_slice()))
                    })
                    .collect();
                let base = if has_drop {
                    u.contract_preserving_origin(&old_ext, &ext_wo_drop)
                } else {
                    u.clone()
                };
                *u = base.rebuild_preserving(&ext_wo_drop, &zero_wo_means, &new_ext, &wa);
                for (col, q_new, v_perp) in &new_col_cov_seeds {
                    u.seed_col_cov_from_proj(*col, q_new, *v_perp);
                }
            }
            if self.model.cfg.gamma > 0.0 {
                let base = if has_drop {
                    self.model
                        .v_state
                        .contract_preserving_origin(&old_ext, &ext_wo_drop)
                } else {
                    self.model.v_state.clone()
                };
                self.model.v_state =
                    base.rebuild_preserving(&ext_wo_drop, &zero_wo_means, &new_ext, &[]);
            }
            for (a, heads_a) in self.model.obs_core.iter_mut().enumerate() {
                for (d, h) in heads_a.iter_mut().enumerate() {
                    let wa: Vec<(u64, f64, &[f64])> = warm_obs
                        .iter()
                        .filter(|(_, ch, _, _)| *ch == d)
                        .filter_map(|(id, _, ws, qp)| {
                            ws.get(a)
                                .copied()
                                .flatten()
                                .map(|w| (*id, w, qp.as_slice()))
                        })
                        .collect();
                    let base = if has_drop {
                        h.contract_preserving_origin(&old_ext, &ext_wo_drop)
                    } else {
                        h.clone()
                    };
                    *h = base.rebuild_preserving(&ext_wo_drop, &zero_wo_means, &new_ext, &wa);
                    for (col, q_new, v_perp) in &new_col_cov_seeds {
                        h.seed_col_cov_from_proj(*col, q_new, *v_perp);
                    }
                }
            }
            // Rebase each FWL fit strictly on `ext_active_ids` (`G_0`).
            for u in &mut self.model.units {
                let mut next_q = vec![0.0; 1 + new_ext.len()];
                next_q[0] = u.q_proj.first().copied().unwrap_or(u.x_mean);
                for (oi, &oid) in old_ext.iter().enumerate() {
                    if let Some(&qk) = u.q_proj.get(1 + oi) {
                        if let Some(ni) = new_ext.iter().position(|&nid| nid == oid) {
                            next_q[1 + ni] = qk;
                        } else {
                            let mu = old_ext_means.get(oi).copied().unwrap_or(0.0);
                            next_q[0] += qk * mu;
                        }
                    }
                }
                u.q_proj = next_q;
            }
            let new_ext_scales: Vec<f64> = new_ext
                .iter()
                .map(|&nid| self.model.linear_obs_scale(nid))
                .collect();
            let any_ext_added = new_ext.iter().any(|id| !old_ext.contains(id));
            for u in &mut self.model.units {
                let mut pc = ProjCov::new(1 + new_ext.len(), LIN_RIDGE);
                for (ni, &sc) in new_ext_scales.iter().enumerate() {
                    if sc > 1.0 {
                        pc.scale_column(1 + ni, sc);
                    }
                }
                u.phi_proj = pc;
                if any_ext_added
                    && !new_ext.contains(&u.id)
                    && !u.proven
                    && !u.w_obs_trial.is_empty()
                {
                    for row in &mut u.w_obs_trial {
                        row.fill(0.0);
                    }
                    u.w_n.fill(0);
                }
            }
            for (ni, &nid) in new_ext.iter().enumerate() {
                let sc = new_ext_scales[ni];
                if !old_ext.contains(&nid) && sc > 1.0 {
                    let col = 1 + ni;
                    for row in &mut self.model.obs_core {
                        for h in row {
                            h.init_new_col_scale(col, sc);
                        }
                    }
                    for h in &mut self.model.r_core {
                        h.init_new_col_scale(col, sc);
                    }
                }
            }
            self.model.ext_active_ids = new_ext;
            self.model.dormant.reset_incumbent_cal();
        }

        if active_changed {
            self.model
                .rebuild_state_core(&old_ids, old_active_means, &new_ids);
            let new_st_scales: Vec<f64> = new_ids
                .iter()
                .map(|&nid| self.model.linear_obs_scale(nid))
                .collect();
            for (ni, &nid) in new_ids.iter().enumerate() {
                let sc = new_st_scales[ni];
                if !old_ids.contains(&nid) && sc > 1.0 {
                    for row in &mut self.model.state_core {
                        for h in row {
                            h.init_new_col_scale(1 + ni, sc);
                        }
                    }
                }
            }
            self.model.active_ids = new_ids;
        }
        self.model.reset_composite_channels(&dirty_channels);
        self.arbiter_ticket = None;
        self.composite_ticket = None;
    }

    fn affected_obs_channels(
        &self,
        old_ext: &[u64],
        new_ext: &[u64],
        old_ids: &[u64],
        new_ids: &[u64],
    ) -> Vec<bool> {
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

        for (oi, &oid) in old_ids.iter().enumerate() {
            if new_ids.contains(&oid) && (old_ext.contains(&oid) == new_ext.contains(&oid)) {
                continue;
            }
            let sx = unit_std(oid);
            let unit_opt = self.model.units.iter().find(|u| u.id == oid);
            let old_ep = old_ext.iter().position(|&id| id == oid);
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
                if let Some(ep) = old_ep {
                    let direct = (0..act_dim)
                        .filter_map(|a| self.model.obs_core.get(a).and_then(|r| r.get(d)))
                        .map(|h| h.weight(1 + ep).abs() * sx)
                        .fold(0.0f64, f64::max);
                    if direct > thresh {
                        dirty[d] = true;
                        continue;
                    }
                }
                let two_step = old_ext
                    .iter()
                    .enumerate()
                    .filter_map(|(ej, &tid)| {
                        let sj = old_ids.iter().position(|&id| id == tid)?;
                        let sw = (0..act_dim)
                            .filter_map(|a| self.model.state_core.get(a).and_then(|r| r.get(sj)))
                            .map(|h| h.weight(1 + oi).abs() * sx)
                            .fold(0.0f64, f64::max);
                        let ow = (0..act_dim)
                            .filter_map(|a| self.model.obs_core.get(a).and_then(|r| r.get(d)))
                            .map(|h| h.weight(1 + ej).abs())
                            .fold(0.0f64, f64::max);
                        Some(sw * ow)
                    })
                    .fold(0.0f64, f64::max);
                if two_step > thresh {
                    dirty[d] = true;
                }
            }
        }

        for &nid in new_ids {
            if old_ids.contains(&nid) && (old_ext.contains(&nid) == new_ext.contains(&nid)) {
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
                    if let Some(ep) = old_ext.iter().position(|&oid| oid == st.target_id) {
                        let tsx = unit_std(st.target_id);
                        let tow = (0..act_dim)
                            .filter_map(|a| self.model.obs_core.get(a).and_then(|r| r.get(d)))
                            .map(|h| h.weight(1 + ep).abs() * tsx)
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

    /// Precompute exact zero-mean leave-one-active-out Q predictions for active unit IPW credit.
    pub(super) fn leave_one_active_q(
        &self,
        states_before: &[(u64, f64)],
        q_full: &[f64],
        use_td: bool,
        gamma: f64,
    ) -> Vec<Vec<f64>> {
        let act_dim = self.model.cfg.act_dim;
        let mut q_minus_active: Vec<Vec<f64>> = Vec::with_capacity(self.model.active_ids.len());
        for &aid in &self.model.active_ids {
            let (xc, c_b) = self
                .model
                .units
                .iter()
                .find(|u| u.id == aid)
                .map_or((0.0, 0.0), |u| {
                    (lookup_state(states_before, u.id) - u.x_mean, u.c)
                });
            let ext_pos = self.model.ext_active_ids.iter().position(|&id| id == aid);
            let qm: Vec<f64> = if let Some(ep) = ext_pos {
                (0..act_dim)
                    .map(|a| {
                        let wr = self.model.r_core[a].weight(1 + ep);
                        let wu = if use_td {
                            self.model.u_core[a].weight(1 + ep)
                        } else {
                            0.0
                        };
                        q_full[a] - c_b * (wr + gamma * wu) * xc
                    })
                    .collect()
            } else {
                q_full.to_vec()
            };
            q_minus_active.push(qm);
        }
        q_minus_active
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

    /// Single compile-time-enforced commit path for ALL external active membership (`ext_active_ids`)
    /// changes (`FixedSeedInit`, `FreeSlotJoin`, `OrgShadow`, `ConeEviction`). Unifies readout
    /// sync/installation, dormant return certification, template seeding provenance, and per-step
    /// audit emission so every external member add/drop is attributed with zero duplicates.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn commit_ext_membership_transition(
        &mut self,
        source: ExtTransitionSource,
        old_ext_ids: &[u64],
        old_ext_means: &[f64],
        old_active_means: &[f64],
        desired_ext: &[u64],
        had_dormant: bool,
        pre_promo_meta: &[(u64, bool, Vec<f64>)],
        readout_install: ExtReadoutInstall,
        opts: ExtCommitParityOpts,
    ) {
        if opts.run_sync {
            match readout_install {
                ExtReadoutInstall::WarmStart {
                    warm_r,
                    warm_u,
                    warm_obs,
                } => {
                    self.sync_active_core_with_old_means(
                        old_ext_means,
                        old_active_means,
                        desired_ext,
                        &warm_r,
                        &warm_u,
                        &warm_obs,
                    );
                }
                ExtReadoutInstall::PlannedHeads {
                    r_heads,
                    obs_heads,
                    expected_ext,
                } => {
                    self.sync_active_core_with_old_means(
                        old_ext_means,
                        old_active_means,
                        desired_ext,
                        &[],
                        &[],
                        &[],
                    );
                    if self.model.ext_active_ids == expected_ext {
                        for (a, nh) in r_heads.into_iter().enumerate() {
                            self.model.r_core[a] = nh;
                        }
                        let act_dim = self.model.cfg.act_dim;
                        if self.model.cfg.predict_obs && obs_heads.len() == act_dim {
                            for (a, row) in obs_heads.into_iter().enumerate() {
                                for (d, nh) in row.into_iter().enumerate() {
                                    self.model.obs_core[a][d] = nh;
                                }
                            }
                        }
                    }
                }
            }
        }

        let final_ext = self.model.ext_active_ids.clone();
        let added: Vec<u64> = final_ext
            .iter()
            .copied()
            .filter(|id| !old_ext_ids.contains(id))
            .collect();
        let dropped: Vec<u64> = old_ext_ids
            .iter()
            .copied()
            .filter(|id| !final_ext.contains(id))
            .collect();

        let d_mode = self.model.cfg.dormant_mode;
        let dorm_on = d_mode != crate::dynamics::unified_stats::DormantMode::Off;
        let mut template_seeds = Vec::with_capacity(added.len());
        let mut certified_dormant_returns = Vec::new();

        if opts.run_dormant_accounting {
            let mut any_fresh_non_dormant = false;
            let act_dim = self.model.cfg.act_dim;
            for &pid in &added {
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
                let cert = if dorm_on {
                    self.model
                        .dormant
                        .commit_effective_promotion(d_mode, pid, &old_wm)
                } else {
                    false
                };
                if cert {
                    certified_dormant_returns.push(pid);
                }
                if let Some(ep) = final_ext.iter().position(|&id| id == pid) {
                    let installed_w: Vec<f64> =
                        self.model.r_core.iter().map(|h| h.weight(1 + ep)).collect();
                    if let Some(cu) = self.model.units.iter_mut().find(|u| u.id == pid) {
                        let has_installed = installed_w.iter().any(|w| w.abs() > 1e-12);
                        let (seed_w, seed_src) = if has_installed {
                            (installed_w, TemplateSeedSource::InstalledReadout)
                        } else if opts.allow_w_trial_fallback {
                            let has_trial = cu.w_trial.iter().any(|w| w.abs() > 1e-12);
                            let src = if has_trial {
                                TemplateSeedSource::TrialFallback
                            } else if cu.w_mem.len() == act_dim
                                && cu.w_mem.iter().any(|w| w.abs() > 1e-12)
                            {
                                TemplateSeedSource::ExistingConsolidated
                            } else {
                                TemplateSeedSource::ZeroUnseeded
                            };
                            (cu.w_trial.clone(), src)
                        } else {
                            let src = if cu.w_mem.len() == act_dim
                                && cu.w_mem.iter().any(|w| w.abs() > 1e-12)
                            {
                                TemplateSeedSource::ExistingConsolidated
                            } else {
                                TemplateSeedSource::ZeroUnseeded
                            };
                            (installed_w, src)
                        };
                        DormantMemoryState::seed_template_on_activation(cu, &seed_w);
                        template_seeds.push((pid, seed_src));
                    }
                }
                if !was_proven && (!opts.skip_non_dormant_if_cert || !cert) {
                    any_fresh_non_dormant = true;
                }
            }
            if dorm_on {
                if any_fresh_non_dormant {
                    self.model
                        .dormant
                        .on_non_dormant_promotion(d_mode, had_dormant);
                }
                if opts.prune_dormant_after {
                    self.model
                        .dormant
                        .prune_active(&self.model.units, &self.model.ext_active_ids);
                }
            }
        }

        if !added.is_empty() || !dropped.is_empty() {
            match source {
                ExtTransitionSource::FreeSlotJoin => {
                    self.model.ext_free_joins_total += added.len() as u64;
                }
                ExtTransitionSource::ConeEviction => {
                    self.model.ext_cone_evicts_total += dropped.len() as u64;
                }
                ExtTransitionSource::FixedSeedInit | ExtTransitionSource::OrgShadow(_) => {}
            }
            self.model.step_ext_transitions.push(ExtMembershipCommit {
                step: self.model.step,
                source,
                added,
                dropped,
                template_seeds,
                certified_dormant_returns,
            });
        }
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub(super) fn apply_membership_updates(
        &mut self,
        core_dirty: bool,
        desired_ext: Vec<u64>,
        warm_r: Vec<(u64, Vec<Option<f64>>, Vec<f64>)>,
        warm_u: Vec<(u64, Vec<Option<f64>>, Vec<f64>)>,
        warm_obs: Vec<(u64, usize, Vec<Option<f64>>, Vec<f64>)>,
    ) {
        let old_ext_ids = self.model.ext_active_ids.clone();
        let old_active_ids = self.model.active_ids.clone();
        let old_ext_means = self.unit_means_for(&old_ext_ids);
        let old_active_means = self.unit_means_for(&old_active_ids);
        let had_dormant = self
            .model
            .units
            .iter()
            .any(|u| !old_ext_ids.contains(&u.id) && u.proven);
        let d_mode = self.model.cfg.dormant_mode;
        let dorm_on = d_mode != crate::dynamics::unified_stats::DormantMode::Off;
        let zero_origin_qp = |q_proj: &[f64]| -> Vec<f64> {
            let mut qp = vec![0.0; 1 + old_ext_ids.len()];
            for (k, slot) in qp.iter_mut().enumerate().skip(1) {
                *slot = q_proj.get(k).copied().unwrap_or(0.0);
            }
            qp
        };
        let mut pre_promo_meta: Vec<(u64, bool, Vec<f64>)> = Vec::new();
        let mut wr = warm_r;
        if core_dirty {
            for &eid in &desired_ext {
                if !old_ext_ids.contains(&eid)
                    && let Some(u) = self.model.units.iter().find(|x| x.id == eid)
                {
                    pre_promo_meta.push((u.id, u.proven, u.w_mem.clone()));
                }
            }
            if dorm_on {
                for &(id, _, _) in &pre_promo_meta {
                    if let Some(dw) = self.model.dormant.peek_promoted_warm_weights(id) {
                        let dw_opt: Vec<Option<f64>> = dw.into_iter().map(Some).collect();
                        let qp_zero = self
                            .model
                            .units
                            .iter()
                            .find(|u| u.id == id)
                            .map_or_else(|| vec![0.0], |u| zero_origin_qp(&u.q_proj));
                        if let Some(entry) = wr.iter_mut().find(|(eid, _, _)| *eid == id) {
                            entry.1 = dw_opt;
                            entry.2 = qp_zero;
                        } else {
                            wr.push((id, dw_opt, qp_zero));
                        }
                    }
                }
            }
        }
        self.commit_ext_membership_transition(
            ExtTransitionSource::FreeSlotJoin,
            &old_ext_ids,
            &old_ext_means,
            &old_active_means,
            &desired_ext,
            had_dormant,
            &pre_promo_meta,
            ExtReadoutInstall::WarmStart {
                warm_r: wr,
                warm_u,
                warm_obs,
            },
            ExtCommitParityOpts {
                run_sync: core_dirty,
                run_dormant_accounting: true,
                allow_w_trial_fallback: true,
                skip_non_dormant_if_cert: false,
                prune_dormant_after: true,
            },
        );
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
        let ext_ids = self.model.ext_active_ids.clone();
        for i in 0..n {
            let u = &mut self.model.units[i];
            let harm = if ext_ids.contains(&u.id) {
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
        let old_ext_means = self.unit_means_for(&self.model.ext_active_ids);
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
            let old_ext_ids = self.model.ext_active_ids.clone();
            let kept_ext: Vec<u64> = old_ext_ids
                .iter()
                .copied()
                .filter(|id| !cone.contains(id))
                .collect();
            self.commit_ext_membership_transition(
                ExtTransitionSource::ConeEviction,
                &old_ext_ids,
                &old_ext_means,
                &old_active_means,
                &kept_ext,
                false,
                &[],
                ExtReadoutInstall::WarmStart {
                    warm_r: Vec::new(),
                    warm_u: Vec::new(),
                    warm_obs: Vec::new(),
                },
                ExtCommitParityOpts {
                    run_sync: true,
                    run_dormant_accounting: false,
                    allow_w_trial_fallback: false,
                    skip_non_dormant_if_cert: false,
                    prune_dormant_after: false,
                },
            );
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
                        && ((u.stat.blocks() >= 2 && u.stat.t_stat() > 1.6)
                            || u.obs_stat
                                .iter()
                                .any(|st| st.blocks() >= 2 && st.t_stat() > 1.6)
                            || u.state_trials
                                .iter()
                                .any(|st| st.stat.blocks() >= 2 && st.stat.t_stat() > 1.6)))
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
                    let mut has_ext_active_desc = false;
                    let mut proven_in_cone = usize::from(u.proven);
                    for &cid in &cone {
                        if cid == u.id {
                            continue;
                        }
                        let Some(c) = self.model.units.iter().find(|x| x.id == cid) else {
                            continue;
                        };
                        if c.action_protected()
                            || (!is_dead_const(c) && c.age < grace)
                            || is_promising(c)
                            || (c.c == 0.0 && c.energy > INIT_ENERGY)
                        {
                            return None;
                        }
                        if c.c > 0.0 {
                            has_active_desc = true;
                            if self.model.ext_active_ids.contains(&cid) {
                                has_ext_active_desc = true;
                            }
                        }
                        if c.proven {
                            proven_in_cone += 1;
                        }
                    }
                    // Unified `OrgProposal` owns external active exits (when trophic flow is active),
                    // so pool eviction NEVER silently destroys a live externally active descendant;
                    // `OrgProposal` retires dead descendants first, then their parent can be recycled.
                    if has_ext_active_desc
                        && self.model.cfg.trophic_share > 0.0
                        && !self.model.cfg.probes.shuffle_trophic_recipient
                    {
                        return None;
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
        let chosen = {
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
                let view = NomView {
                    act_dim: self.model.cfg.act_dim,
                    shuffle_residual: self.model.cfg.probes.shuffle_nomination_residual,
                    enable_second_order: self.model.cfg.enable_second_order_nomination,
                    shuffle_s2_time: self.model.cfg.probes.shuffle_second_order_time,
                    hist: &self.hist,
                    hist_pos: self.hist_pos,
                    err_scales: &err_scales,
                    existing_keys: &existing_keys,
                };
                pick_by_residual_unified(
                    &view,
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
            self.model.ext_active_ids.len(),
            pred_obs,
            use_td,
            INIT_ENERGY,
            false,
        ));
        let ext_scales: Vec<f64> = self
            .model
            .ext_active_ids
            .iter()
            .map(|&aid| self.model.linear_obs_scale(aid))
            .collect();
        if let Some(nu) = self.model.units.last_mut() {
            for (ni, &sc) in ext_scales.iter().enumerate() {
                if sc > 1.0 {
                    nu.phi_proj.scale_column(1 + ni, sc);
                }
            }
        }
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
        let outcome_active = self.model.cfg.observe_outcome
            && self.model.r_var_n >= 2
            && self.model.r_var_ema > 1e-12;
        let inputs = obs_dim + usize::from(outcome_active);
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
