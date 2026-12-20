//! Pillar 3 of `UnifiedDynAgent`: conserved trophic economy, dependency cones, atomic cone
//! eviction, and `Propose != Validate` structural evolution.

use super::{
    ENERGY_DECAY, INIT_ENERGY, MAINT_COST, NOMINATION_CANDIDATES, SURPLUS_DEADZONE, SURPLUS_EMA,
    UnifiedDynAgent,
};
use crate::dynamics::unified_nom::{
    NomView, canonical_tuple, coprime_obs_step, next_f64, next_u64, next_usize,
    pick_by_residual_unified, propose_second_order_single,
};
use crate::dynamics::unified_stats::{BlockStat, TwoArmStat, UniUnit};
use crate::dynamics::{SignedSrc, Src};

impl UnifiedDynAgent {
    fn reset_unit_swap_trackers(u: &mut UniUnit) {
        u.swap_target = None;
        u.swap_stat = TwoArmStat::new();
        u.pred_swap_stat = BlockStat::new();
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
        let old_active_means = self.unit_means_for(&self.model.active_ids);
        if let Some((cand_id, victim_id, _, w_swap_warm, cand_mu)) = best_act_swap {
            if let Some(vu) = self.model.units.iter_mut().find(|u| u.id == victim_id) {
                vu.c = 0.0;
                vu.act_proven = false;
                Self::reset_unit_swap_trackers(vu);
            }
            if let Some(cu) = self.model.units.iter_mut().find(|u| u.id == cand_id) {
                cu.c = 1.0;
                cu.act_proven = true;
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
                &[(cand_id, w_swap_warm, vec![cand_mu])],
                &[],
                &[],
            );
        } else if let Some((cand_id, victim_id, _, w_swap_warm, w_obs_warm, cand_mu)) =
            best_pred_swap
        {
            if let Some(vu) = self.model.units.iter_mut().find(|u| u.id == victim_id) {
                vu.c = 0.0;
                vu.act_proven = false;
                Self::reset_unit_swap_trackers(vu);
            }
            if let Some(cu) = self.model.units.iter_mut().find(|u| u.id == cand_id) {
                cu.c = 1.0;
                cu.last_active_step = cur_step;
                Self::reset_unit_swap_trackers(cu);
                if cu.c > *step_max_c {
                    *step_max_c = cu.c;
                }
            }
            self.model.swaps_total += 1;
            self.sync_active_core_with_old_means(
                &old_active_means,
                &[(cand_id, w_swap_warm, vec![cand_mu])],
                &[],
                &[(cand_id, w_obs_warm, vec![cand_mu])],
            );
        } else if core_dirty {
            let wr: Vec<(u64, Vec<f64>, Vec<f64>)> = newly_activated_warm
                .iter()
                .map(|(id, w, _, _, qp)| (*id, w.clone(), qp.clone()))
                .collect();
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
        let mut step_injected = 0.0;
        for i in 0..n {
            g_inj[i] =
                raw_pred[i] * scale_pred + raw_act[i] * scale_act + raw_inact_pred[i] * scale_inact;
            step_injected += g_inj[i];
        }
        self.model.ext_injected_total.add(step_injected);

        let beta = self.model.cfg.trophic_share.clamp(0.0, 0.9);
        let mut kept = vec![0.0; n];
        let mut next_pass = vec![0.0; n];
        let mut trophic_in = vec![0.0; n];

        for i in 0..n {
            let f_i = g_inj[i] + self.model.units[i].pass_buf;
            if f_i <= 0.0 {
                continue;
            }
            let parents = if beta > 0.0 {
                self.model.units[i].distinct_unit_parents(&self.model.units)
            } else {
                Vec::new()
            };
            if parents.is_empty() {
                kept[i] = f_i;
            } else {
                kept[i] = (1.0 - beta) * f_i;
                let share = (beta * f_i) / (parents.len() as f64);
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
                        next_pass[ridx] += share;
                        trophic_in[ridx] += share;
                    }
                } else {
                    for pid in parents {
                        if let Some(pidx) = self.model.units.iter().position(|u| u.id == pid) {
                            next_pass[pidx] += share;
                            trophic_in[pidx] += share;
                        }
                    }
                }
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
            let retain_dormant = self.model.cfg.enable_dormant_retention;
            let dormant_cap = (self.model.cfg.max_units / 6).max(2);
            let dormant_count = self
                .model
                .units
                .iter()
                .filter(|u| u.c == 0.0 && u.proven)
                .count();

            let retained = self.retained_cone();
            let is_promising = |u: &UniUnit| -> bool {
                u.c == 0.0 && u.age < hard_grace && u.stat.blocks() >= 2 && u.stat.t_stat() > 1.6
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
