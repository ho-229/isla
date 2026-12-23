//! Candidate proposal construction (`build_proposal`) and nomination spawners
//! (`maybe_spawn_swap_proposal`, `maybe_spawn_expand_proposal`, `maybe_spawn_contract_proposal`)
//! for unified `OrgProposal(S -> S')`.

use super::{
    BlockStat, LinRls, MIN_X_VAR, OrgProposal, OrgShadowState, SHADOW_COOLDOWN, SWAP_COOLDOWN,
    SWAP_PERP_VAR_RATIO, TwoArmStat, UnifiedDynAgent, hist_ordered_recent,
};
use crate::dynamics::unified_nom::{HistFrame, lookup_state};

fn is_on_cooldown(st: &OrgShadowState, added: &[u64], dropped: &[u64], cur_step: u64) -> bool {
    let cd = if !added.is_empty() && !dropped.is_empty() {
        SWAP_COOLDOWN
    } else {
        SHADOW_COOLDOWN
    };
    st.recent.iter().any(|(a, d, t)| {
        a.as_slice() == added && d.as_slice() == dropped && cur_step.saturating_sub(*t) < cd
    })
}

fn next_round_robin_drop(
    st: &mut OrgShadowState,
    non_fixed: &[u64],
    cur_step: u64,
) -> Option<Vec<u64>> {
    let len = non_fixed.len();
    for k in 0..len {
        let idx = (st.drop_cursor + k) % len;
        let cand = vec![non_fixed[idx]];
        if !is_on_cooldown(st, &[], &cand, cur_step) {
            st.drop_cursor = (idx + 1) % len;
            return Some(cand);
        }
    }
    None
}

fn pair_2x2_joint_score(
    xs1: &[f64],
    xs2: &[f64],
    rows: &[&HistFrame],
    act_dim: usize,
    err_scales: &[f64],
) -> f64 {
    let n = rows.len();
    if n < 32 {
        return 0.0;
    }
    let (mut m1, mut m2) = (0.0, 0.0);
    for i in 0..n {
        m1 += xs1[i];
        m2 += xs2[i];
    }
    let inv_n = 1.0 / (n as f64);
    m1 *= inv_n;
    m2 *= inv_n;
    let (mut v11, mut v22, mut v12) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let d1 = xs1[i] - m1;
        let d2 = xs2[i] - m2;
        v11 += d1 * d1;
        v22 += d2 * d2;
        v12 += d1 * d2;
    }
    let det_g = v11 * v22 - v12 * v12;
    if v11 <= 1e-8 || v22 <= 1e-8 || det_g <= 2e-3 * v11 * v22 {
        return 0.0;
    }
    let mut best = 0.0f64;
    for (ch, &scale) in err_scales.iter().enumerate() {
        let mut ss_joint = 0.0;
        let mut ss_best1 = 0.0;
        for a in 0..act_dim {
            let (mut s11, mut s22, mut s12, mut c1, mut c2) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for i in 0..n {
                if rows[i].act != a {
                    continue;
                }
                let Some(&e) = rows[i].err_vec.get(ch) else {
                    continue;
                };
                let d1 = xs1[i] - m1;
                let d2 = xs2[i] - m2;
                s11 += d1 * d1;
                s22 += d2 * d2;
                s12 += d1 * d2;
                c1 += d1 * e;
                c2 += d2 * e;
            }
            let d = (s11 + 1e-4) * (s22 + 1e-4) - s12 * s12;
            if d > 1e-10 {
                let b1 = ((s22 + 1e-4) * c1 - s12 * c2) / d;
                let b2 = ((s11 + 1e-4) * c2 - s12 * c1) / d;
                ss_joint += (b1 * c1 + b2 * c2).max(0.0);
            }
            ss_best1 += (c1 * c1 / (s11 + 1e-4)).max(c2 * c2 / (s22 + 1e-4));
        }
        if scale <= 0.0 || !scale.is_finite() {
            continue;
        }
        let gain_over_single = (ss_joint - ss_best1).max(0.0);
        if gain_over_single > 0.05 * ss_joint {
            best = best.max((ss_joint + gain_over_single) / scale);
        }
    }
    best
}

impl UnifiedDynAgent {
    pub(super) fn build_proposal(&self, added: Vec<u64>, dropped: Vec<u64>) -> OrgProposal {
        let ext_wo_drop: Vec<u64> = self
            .model
            .ext_active_ids
            .iter()
            .copied()
            .filter(|id| !dropped.contains(id))
            .collect();
        let mut cand_ext = ext_wo_drop.clone();
        cand_ext.extend_from_slice(&added);
        cand_ext.sort_unstable();

        let zero_wo_means = vec![0.0; ext_wo_drop.len()];
        let has_ext_drop = ext_wo_drop.len() < self.model.ext_active_ids.len();
        let is_pure_drop = added.is_empty() && has_ext_drop;
        let dorm_on =
            self.model.cfg.dormant_mode != crate::dynamics::unified_stats::DormantMode::Off;
        let warm_r_add: Vec<(u64, Vec<f64>)> = if dorm_on && added.len() == 1 {
            self.model
                .dormant
                .peek_promoted_warm_weights(added[0])
                .map_or_else(Vec::new, |dw| vec![(added[0], dw)])
        } else {
            Vec::new()
        };

        // Every shadow head is born strictly under the incumbent's fixed-origin constraint
        // (`w[0], h[0], p[0,0]` pinned to live `r_core[a]` / `obs_core[a][d]`, zero cross-cov
        // `p[0, k] = p[k, 0] = 0`) so birth, learning, validation, and commit obey ONE contract.
        let build_r_head = |a: usize, h: &LinRls| -> LinRls {
            let mut nh = if is_pure_drop {
                h.contract_preserving_origin(&self.model.ext_active_ids, &ext_wo_drop)
            } else {
                let base = if has_ext_drop {
                    h.contract_preserving_origin(&self.model.ext_active_ids, &ext_wo_drop)
                } else {
                    h.clone()
                };
                let zero_qp = vec![0.0; 1 + ext_wo_drop.len()];
                let warm_slice: Vec<(u64, f64, &[f64])> = warm_r_add
                    .iter()
                    .filter_map(|(id, w)| w.get(a).map(|&wa| (*id, wa, zero_qp.as_slice())))
                    .collect();
                base.rebuild_preserving(&ext_wo_drop, &zero_wo_means, &cand_ext, &warm_slice)
            };
            nh.sync_origin_from(h);
            nh
        };
        let build_o_head = |h: &LinRls| -> LinRls {
            let mut nh = if is_pure_drop {
                h.contract_preserving_origin(&self.model.ext_active_ids, &ext_wo_drop)
            } else {
                let base = if has_ext_drop {
                    h.contract_preserving_origin(&self.model.ext_active_ids, &ext_wo_drop)
                } else {
                    h.clone()
                };
                base.rebuild_preserving(&ext_wo_drop, &zero_wo_means, &cand_ext, &[])
            };
            nh.sync_origin_from(h);
            nh
        };
        let mut r_heads: Vec<LinRls> = self
            .model
            .r_core
            .iter()
            .enumerate()
            .map(|(a, h)| build_r_head(a, h))
            .collect();
        let mut obs_heads: Vec<Vec<LinRls>> = if self.model.cfg.predict_obs {
            self.model
                .obs_core
                .iter()
                .map(|row| row.iter().map(build_o_head).collect())
                .collect()
        } else {
            Vec::new()
        };
        for (ni, &nid) in cand_ext.iter().enumerate() {
            if !self.model.ext_active_ids.contains(&nid) {
                let sc = self.model.linear_obs_scale(nid);
                if sc > 1.0 {
                    let col = 1 + ni;
                    for h in &mut r_heads {
                        h.init_new_col_scale(col, sc);
                    }
                    for row in &mut obs_heads {
                        for h in row {
                            h.init_new_col_scale(col, sc);
                        }
                    }
                }
            }
        }
        let obs_dim = self.model.cfg.obs_dim;
        let act_dim = self.model.cfg.act_dim;
        let n_add = added.len();
        let old_ext = self.model.ext_active_ids.clone();
        let old_d = 1 + old_ext.len();
        let union_d = old_d + n_add;
        let has_drop = !dropped.is_empty();
        let has_add = n_add > 0;
        OrgProposal {
            added,
            dropped,
            old_ext,
            cand_ext,
            r_heads,
            obs_heads,
            util_r_stat: BlockStat::new(),
            util_obs_stats: vec![BlockStat::new(); obs_dim],
            loo_r_stats: vec![BlockStat::new(); n_add],
            loo_obs_stats: vec![vec![BlockStat::new(); obs_dim]; n_add],
            act_stat: TwoArmStat::new(),
            n_act: vec![0; act_dim],
            n_act_obs: vec![0; act_dim],
            g_loc_r: if has_drop {
                vec![vec![0.0; old_d * old_d]; act_dim]
            } else {
                Vec::new()
            },
            g_loc_r_n: vec![0; act_dim],
            g_loc_obs: if has_drop && self.model.cfg.predict_obs {
                vec![vec![0.0; old_d * old_d]; act_dim]
            } else {
                Vec::new()
            },
            g_loc_obs_n: vec![0; act_dim],
            cov_union_r: if has_add {
                vec![vec![0.0; union_d * union_d]; act_dim]
            } else {
                Vec::new()
            },
            cov_union_r_n: vec![0; act_dim],
            cov_union_obs: if has_add && self.model.cfg.predict_obs {
                vec![vec![0.0; union_d * union_d]; act_dim]
            } else {
                Vec::new()
            },
            cov_union_obs_n: vec![0; act_dim],
            id_r: vec![0.0; act_dim],
            id_obs: vec![vec![0.0; obs_dim]; act_dim],
            last_id_progress_age: 0,
            ipw_valid_steps: 0,
            exc_steps: 0,
            age: 0,
        }
    }

    pub(super) fn maybe_spawn_swap_proposal(&mut self, cur_step: u64) {
        let act_ipw = self.model.cfg.enable_action_value && self.model.has_seen_ipw;
        let r_std = if self.model.r_var_n >= 2 && self.model.r_var_ema > 0.0 {
            self.model.r_var_ema.sqrt()
        } else {
            1.0
        };
        let mut victims: Vec<(u64, bool, f64)> = self
            .model
            .active_ids
            .iter()
            .filter_map(|&id| {
                let u = self.model.units.iter().find(|u| u.id == id)?;
                if u.fixed_seed || (u.action_protected() && !act_ipw) {
                    return None;
                }
                let obs_best = u
                    .obs_stat
                    .iter()
                    .map(|s| s.gain_mean())
                    .fold(0.0f64, f64::max);
                let act_norm = u.act_stat.total_gain().max(0.0) / r_std;
                let util = u.stat.gain_mean().max(obs_best) + act_norm;
                Some((id, u.action_protected(), util))
            })
            .collect();
        if victims.is_empty() {
            return;
        }
        victims.sort_by(|a, b| {
            a.1.cmp(&b.1)
                .then_with(|| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| a.0.cmp(&b.0))
        });

        let dorm_on =
            self.model.cfg.dormant_mode != crate::dynamics::unified_stats::DormantMode::Off;
        let rows = hist_ordered_recent(&self.hist, self.hist_pos, 96);
        let mut err_scales = vec![if self.model.r_var_n >= 2 && self.model.r_var_ema > 0.0 {
            self.model.r_var_ema
        } else {
            0.0
        }];
        if self.model.cfg.predict_obs {
            for (d, &v) in self.model.obs_var_ema.iter().enumerate() {
                err_scales.push(
                    if d < self.model.obs_var_n.len() && self.model.obs_var_n[d] >= 2 && v > 0.0 {
                        v
                    } else {
                        0.0
                    },
                );
            }
        }
        let act_dim = self.model.cfg.act_dim;
        let mut cands: Vec<(u64, f64)> = Vec::new();
        for u in &self.model.units {
            if self.model.active_ids.contains(&u.id) || u.fixed_seed || u.x_var < MIN_X_VAR {
                continue;
            }
            if !self.model.ext_active_ids.is_empty()
                && u.x_perp_var < SWAP_PERP_VAR_RATIO * u.x_var.max(MIN_X_VAR)
            {
                continue;
            }
            let awake_dorm = dorm_on
                && self
                    .model
                    .dormant
                    .peek_promoted_warm_weights(u.id)
                    .is_some();
            let mut score: f64 = if awake_dorm { 1e6 } else { 0.0 };
            if !awake_dorm && rows.len() >= 24 {
                let xs: Vec<f64> = rows
                    .iter()
                    .map(|r| lookup_state(&r.post_states, u.id))
                    .collect();
                let m = xs.iter().sum::<f64>() / (xs.len() as f64);
                for (ch, &scale) in err_scales.iter().enumerate() {
                    if scale <= 0.0 || !scale.is_finite() {
                        continue;
                    }
                    let mut ss = 0.0;
                    for a in 0..act_dim {
                        let (mut sxx, mut sxe) = (0.0, 0.0);
                        for (i, r) in rows.iter().enumerate() {
                            if r.act != a {
                                continue;
                            }
                            if let Some(&e) = r.err_vec.get(ch) {
                                let d = xs[i] - m;
                                sxx += d * d;
                                sxe += d * e;
                            }
                        }
                        ss += (sxe * sxe) / (sxx + 1e-4);
                    }
                    score = score.max(ss / scale);
                }
            }
            let stat_hint = u.stat.gain_mean().max(
                u.obs_stat
                    .iter()
                    .map(|s| s.gain_mean())
                    .fold(0.0f64, f64::max),
            );
            score += stat_hint.max(0.0) * 10.0;
            if score > 0.0 {
                cands.push((u.id, score));
            }
        }
        cands.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        for &(cid, sc) in cands.iter().take(4) {
            let awake_dorm = sc >= 1e5;
            for &(vid, _, _) in &victims {
                if awake_dorm || !is_on_cooldown(&self.model.org_shadow, &[cid], &[vid], cur_step) {
                    let prop = self.build_proposal(vec![cid], vec![vid]);
                    self.model.org_shadow.expand = Some(prop);
                    return;
                }
            }
        }
    }

    pub(super) fn maybe_spawn_expand_proposal(&mut self, cur_step: u64) {
        let cap = self.model.cfg.max_active_units.max(1);
        if self.model.active_ids.len() >= cap {
            self.maybe_spawn_swap_proposal(cur_step);
            return;
        }
        if !self.model.cfg.enable_org_shadow
            || self.model.active_ids.len() + 2 > cap
            || self.hist.len() < 48
        {
            return;
        }
        let cands: Vec<u64> = self
            .model
            .units
            .iter()
            .filter(|u| {
                !self.model.ext_active_ids.contains(&u.id) && !u.fixed_seed && u.x_var >= MIN_X_VAR
            })
            .map(|u| u.id)
            .collect();
        if cands.len() < 2 {
            return;
        }
        let rows = hist_ordered_recent(&self.hist, self.hist_pos, 128);
        if rows.len() < 48 {
            return;
        }
        let mut err_scales = vec![if self.model.r_var_n >= 2 && self.model.r_var_ema > 0.0 {
            self.model.r_var_ema
        } else {
            0.0
        }];
        if self.model.cfg.predict_obs {
            for (d, &v) in self.model.obs_var_ema.iter().enumerate() {
                err_scales.push(
                    if d < self.model.obs_var_n.len() && self.model.obs_var_n[d] >= 2 && v > 0.0 {
                        v
                    } else {
                        0.0
                    },
                );
            }
        }
        let traces: Vec<Vec<f64>> = cands
            .iter()
            .map(|&uid| {
                rows.iter()
                    .map(|r| lookup_state(&r.post_states, uid))
                    .collect()
            })
            .collect();

        let mut best_pair: Option<(Vec<u64>, f64)> = None;
        for i in 0..cands.len() {
            for j in (i + 1)..cands.len() {
                let p = if cands[i] < cands[j] {
                    vec![cands[i], cands[j]]
                } else {
                    vec![cands[j], cands[i]]
                };
                if is_on_cooldown(&self.model.org_shadow, &p, &[], cur_step) {
                    continue;
                }
                let score = pair_2x2_joint_score(
                    &traces[i],
                    &traces[j],
                    &rows,
                    self.model.cfg.act_dim,
                    &err_scales,
                );
                if score > 0.0 && best_pair.as_ref().is_none_or(|b| score > b.1) {
                    best_pair = Some((p, score));
                }
            }
        }
        if let Some((pair, _)) = best_pair {
            let prop = self.build_proposal(pair, Vec::new());
            self.model.org_shadow.expand = Some(prop);
        }
    }

    pub(super) fn maybe_spawn_contract_proposal(&mut self, cur_step: u64) {
        let non_fixed: Vec<u64> = self
            .model
            .ext_active_ids
            .iter()
            .copied()
            .filter(|&id| {
                self.model
                    .units
                    .iter()
                    .find(|u| u.id == id)
                    .is_some_and(|u| !u.fixed_seed)
            })
            .collect();
        if non_fixed.is_empty() {
            return;
        }
        let mut drop_ids: Option<Vec<u64>> = None;

        // Priority 1: correlated active pairs (catches exact/cancelling duplicate pairs).
        if non_fixed.len() >= 2 && self.hist.len() >= 32 {
            let rows = hist_ordered_recent(&self.hist, self.hist_pos, 96);
            let traces: Vec<Vec<f64>> = non_fixed
                .iter()
                .map(|&uid| {
                    rows.iter()
                        .map(|r| lookup_state(&r.post_states, uid))
                        .collect()
                })
                .collect();
            let mut best_corr = 0.70f64;
            let mut best_p: Option<Vec<u64>> = None;
            for i in 0..non_fixed.len() {
                for j in (i + 1)..non_fixed.len() {
                    let mut p = vec![non_fixed[i], non_fixed[j]];
                    p.sort_unstable();
                    if is_on_cooldown(&self.model.org_shadow, &[], &p, cur_step) {
                        continue;
                    }
                    let n = rows.len() as f64;
                    let m1 = traces[i].iter().sum::<f64>() / n;
                    let m2 = traces[j].iter().sum::<f64>() / n;
                    let (mut v1, mut v2, mut c) = (0.0, 0.0, 0.0);
                    for k in 0..rows.len() {
                        let d1 = traces[i][k] - m1;
                        let d2 = traces[j][k] - m2;
                        v1 += d1 * d1;
                        v2 += d2 * d2;
                        c += d1 * d2;
                    }
                    let r_abs = if v1 > 1e-12 && v2 > 1e-12 {
                        (c / (v1 * v2).sqrt()).abs()
                    } else {
                        0.0
                    };
                    if r_abs > best_corr {
                        best_corr = r_abs;
                        best_p = Some(p);
                    }
                }
            }
            drop_ids = best_p;
        }

        // Priority 2: round-robin single-column refit drop.
        if drop_ids.is_none() {
            drop_ids = next_round_robin_drop(&mut self.model.org_shadow, &non_fixed, cur_step);
        }
        if let Some(dids) = drop_ids {
            let prop = self.build_proposal(Vec::new(), dids);
            self.model.org_shadow.contract = Some(prop);
        }
    }
}
