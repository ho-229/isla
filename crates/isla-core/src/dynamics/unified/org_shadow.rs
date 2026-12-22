//! Stage 13.7 Whole-Organization Prequential Transition Evaluator (`S -> S'`).
//!
//! Strictly `Propose != Validate`: past experience frames (`hist`) are used ONLY to nominate
//! candidate organization transitions (`AddPair: S -> S U {u1, u2}` or `Drop: S -> S \ D`).
//! Every statistical acceptance/rejection decision is evaluated strictly prequentially on
//! UNSEEN FUTURE transitions BEFORE updating shadow RLS heads, preserving exact fixed-origin
//! cross-action invariance, white-noise silence, and zero self-crediting during imagination.

use serde::{Deserialize, Serialize};

use super::{
    ACTIVATE_EVAL_BLOCKS, ACTIVATE_MIN_GAIN, ACTIVATE_T_STAT, CANON_VAR, MIN_JOIN_BLOCKS,
    MIN_JOIN_EFF, MIN_X_VAR, UnifiedDynAgent, disagreement_arms, greedy_argmax, pair_positivity,
};
use crate::dynamics::unified_nom::{HIST_LEN, HistFrame, lookup_state};
use crate::dynamics::unified_stats::{BlockStat, LinRls, TwoArmStat, cornish_fisher_t};

const SHADOW_ADD_MAX_AGE: u64 = 1024;
const SHADOW_DROP_MAX_AGE: u64 = 1024;
const SHADOW_COOLDOWN: u64 = 384;
const SHADOW_WARMUP_ADD: u64 = 16;
const SHADOW_WARMUP_DROP: u64 = 32;
const DROP_MIN_EXC_STEPS: u64 = 256;
const DROP_MIN_BLOCKS: u64 = 8;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct AddPairShadow {
    pair: [u64; 2],
    cand_ext: Vec<u64>,
    r_heads: Vec<LinRls>,
    obs_heads: Vec<Vec<LinRls>>,
    pred_r_stat: BlockStat,
    pred_obs_stats: Vec<BlockStat>,
    loo_r_stats: [BlockStat; 2],
    loo_obs_stats: [Vec<BlockStat>; 2],
    act_stat: TwoArmStat,
    n_act: Vec<u64>,
    age: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct DropShadow {
    drop_ids: Vec<u64>,
    cand_ext: Vec<u64>,
    r_heads: Vec<LinRls>,
    obs_heads: Vec<Vec<LinRls>>,
    keep_r_stat: BlockStat,
    keep_obs_stats: Vec<BlockStat>,
    keep_act_stat: TwoArmStat,
    n_act: Vec<u64>,
    exc_steps: u64,
    age: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(super) struct OrgShadowState {
    add_prop: Option<AddPairShadow>,
    drop_prop: Option<DropShadow>,
    recent_add: Vec<(u64, u64, u64)>,
    recent_drop: Vec<(Vec<u64>, u64)>,
    drop_cursor: usize,
    pub(super) org_add_commits: u64,
    pub(super) org_drop_commits: u64,
}

impl OrgShadowState {
    /// Exact linear covariant column rescaling for shadow heads when `obs_scale[d]` expands.
    pub(super) fn rescale_unit_column(&mut self, uid: u64, factor: f64) {
        if let Some(prop) = self.add_prop.as_mut()
            && let Some(cp) = prop.cand_ext.iter().position(|&id| id == uid)
        {
            let col = 1 + cp;
            for h in &mut prop.r_heads {
                h.scale_column(col, factor);
            }
            for row in &mut prop.obs_heads {
                for h in row {
                    h.scale_column(col, factor);
                }
            }
        }
        if let Some(prop) = self.drop_prop.as_mut()
            && let Some(cp) = prop.cand_ext.iter().position(|&id| id == uid)
        {
            let col = 1 + cp;
            for h in &mut prop.r_heads {
                h.scale_column(col, factor);
            }
            for row in &mut prop.obs_heads {
                for h in row {
                    h.scale_column(col, factor);
                }
            }
        }
    }
}

pub(super) enum OrgDecision {
    None,
    CommitAdd {
        pair: [u64; 2],
        cand_ext: Vec<u64>,
        r_heads: Vec<LinRls>,
        obs_heads: Vec<Vec<LinRls>>,
        loo_r_stats: [BlockStat; 2],
        loo_obs_stats: [Vec<BlockStat>; 2],
        n_act: Vec<u64>,
        install_r: bool,
        act_proven: bool,
        obs_passed: Vec<bool>,
    },
    CommitDrop {
        drop_ids: Vec<u64>,
        cand_ext: Vec<u64>,
        r_heads: Vec<LinRls>,
        obs_heads: Vec<Vec<LinRls>>,
        n_act: Vec<u64>,
    },
}

fn hist_ordered_recent<'a>(
    hist: &'a [HistFrame],
    hist_pos: usize,
    max_n: usize,
) -> Vec<&'a HistFrame> {
    let n = hist.len();
    if n == 0 {
        return Vec::new();
    }
    let start = if n < HIST_LEN { 0 } else { hist_pos };
    let take = n.min(max_n);
    ((n - take)..n).map(|k| &hist[(start + k) % n]).collect()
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
    // Exclude degenerate or near-exact duplicate pairs (rank < 2).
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
            let single = (c1 * c1 / (s11 + 1e-4)).max(c2 * c2 / (s22 + 1e-4));
            ss_best1 += single;
        }
        // Require genuine 2-column joint synergy over either column alone (avoids piggybacking).
        let gain_over_single = (ss_joint - ss_best1).max(0.0);
        if gain_over_single > 0.05 * ss_joint {
            best = best.max((ss_joint + gain_over_single) / scale.max(1e-12));
        }
    }
    best
}

impl UnifiedDynAgent {
    /// Phase A (strictly pre-expansion & pre-update): evaluate shadow heads and accumulate
    /// prequential reward/obs/action/excitation statistics in the exact time-`t` coordinate frame
    /// BEFORE `maybe_expand_obs_scale(next_obs)` can touch `rt.states` or `u.x_mean`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_org_shadow_pre_update(
        &mut self,
        states_before: &[(u64, f64)],
        act: usize,
        reward: f64,
        next_obs: &[f64],
        pred_obs_on: bool,
        q_full: &[f64],
        err_r_inc: f64,
        err_obs_inc: &[f64],
        s_r_pre: Option<f64>,
        s_obs_res_pre: &[Option<f64>],
        valid_probs: Option<&[f64]>,
        b_state_bg: f64,
    ) {
        let act_dim = self.model.cfg.act_dim;
        let obs_dim = self.model.cfg.obs_dim;
        let pi_full = greedy_argmax(q_full);

        // 1. Pre-update evaluation of active `AddPairShadow` (`S -> S U {u1, u2}`).
        if let Some(mut prop) = self.model.org_shadow.add_prop.take() {
            let valid_struct = prop.pair.iter().all(|id| {
                self.model.units.iter().any(|u| u.id == *id)
                    && !self.model.ext_active_ids.contains(id)
            }) && prop.cand_ext.len() == self.model.ext_active_ids.len() + 2
                && self
                    .model
                    .ext_active_ids
                    .iter()
                    .all(|id| prop.cand_ext.contains(id))
                && prop.r_heads.len() == act_dim;

            if valid_struct {
                let phi_cand = self.model.features_for(&prop.cand_ext, states_before);
                let ready = prop.n_act[act] >= SHADOW_WARMUP_ADD;
                let r_cand = prop.r_heads[act].predict(&phi_cand);
                let e_cand = reward - r_cand;

                let p0 = prop
                    .cand_ext
                    .iter()
                    .position(|&id| id == prop.pair[0])
                    .unwrap();
                let p1 = prop
                    .cand_ext
                    .iter()
                    .position(|&id| id == prop.pair[1])
                    .unwrap();
                let x_pair = [
                    lookup_state(states_before, prop.pair[0]),
                    lookup_state(states_before, prop.pair[1]),
                ];
                let mu_pair = [
                    self.model
                        .units
                        .iter()
                        .find(|u| u.id == prop.pair[0])
                        .map_or(0.0, |u| u.x_mean),
                    self.model
                        .units
                        .iter()
                        .find(|u| u.id == prop.pair[1])
                        .map_or(0.0, |u| u.x_mean),
                ];

                if let Some(sr) = s_r_pre {
                    let gr = (CANON_VAR * (err_r_inc * err_r_inc - e_cand * e_cand) / sr)
                        .clamp(-1.0, 1.0);
                    prop.pred_r_stat.observe(gr, ready);
                    for (k, &pk) in [p0, p1].iter().enumerate() {
                        let zk = prop.r_heads[act].weight(1 + pk) * (x_pair[k] - mu_pair[k]);
                        let e_wo = e_cand + zk;
                        let gl =
                            (CANON_VAR * (e_wo * e_wo - e_cand * e_cand) / sr).clamp(-1.0, 1.0);
                        prop.loo_r_stats[k].observe(gl, ready);
                    }
                }
                if pred_obs_on && prop.obs_heads.len() == act_dim {
                    for d in 0..obs_dim {
                        if let Some(s_res) = s_obs_res_pre[d] {
                            let o_cand = prop.obs_heads[act][d].predict(&phi_cand);
                            let eo_cand = next_obs[d] - o_cand;
                            let go = (CANON_VAR
                                * (err_obs_inc[d] * err_obs_inc[d] - eo_cand * eo_cand)
                                / s_res)
                                .clamp(-1.0, 1.0);
                            prop.pred_obs_stats[d].observe(go, ready);
                            for (k, &pk) in [p0, p1].iter().enumerate() {
                                let zk = prop.obs_heads[act][d].weight(1 + pk)
                                    * (x_pair[k] - mu_pair[k]);
                                let e_wo = eo_cand + zk;
                                let gl = (CANON_VAR * (e_wo * e_wo - eo_cand * eo_cand) / s_res)
                                    .clamp(-1.0, 1.0);
                                prop.loo_obs_stats[k][d].observe(gl, ready);
                            }
                        }
                    }
                }
                if let Some(ps) = valid_probs {
                    let q_cand: Vec<f64> = (0..act_dim)
                        .map(|a| prop.r_heads[a].predict(&phi_cand))
                        .collect();
                    let pi_cand = greedy_argmax(&q_cand);
                    if pair_positivity(pi_cand, pi_full, ps) {
                        let (dw, which) = disagreement_arms(pi_cand, pi_full, act, act_dim);
                        prop.act_stat
                            .observe(dw, which, 1.0 / ps[act], reward - b_state_bg, ready);
                    }
                }
                self.model.org_shadow.add_prop = Some(prop);
            }
        }

        // 2. Pre-update evaluation of active `DropShadow` (`S -> S \ D`).
        if let Some(mut prop) = self.model.org_shadow.drop_prop.take() {
            let valid_struct = !prop.drop_ids.is_empty()
                && prop
                    .drop_ids
                    .iter()
                    .all(|id| self.model.ext_active_ids.contains(id))
                && prop.cand_ext.len() + prop.drop_ids.len() == self.model.ext_active_ids.len()
                && prop
                    .cand_ext
                    .iter()
                    .all(|id| self.model.ext_active_ids.contains(id))
                && prop.r_heads.len() == act_dim;

            if valid_struct {
                let phi_cand = self.model.features_for(&prop.cand_ext, states_before);
                let mut exc = 0.0;
                for &did in &prop.drop_ids {
                    let x = lookup_state(states_before, did);
                    let mu = self
                        .model
                        .units
                        .iter()
                        .find(|u| u.id == did)
                        .map_or(0.0, |u| u.x_mean);
                    exc += (x - mu) * (x - mu);
                }
                let excited = exc > 1e-4;
                let ready = excited && prop.n_act[act] >= SHADOW_WARMUP_DROP;
                if excited {
                    prop.exc_steps += 1;
                }

                let r_cand = prop.r_heads[act].predict(&phi_cand);
                let e_cand = reward - r_cand;
                if let Some(sr) = s_r_pre {
                    // Positive = S beats S' (keeping D helps).
                    let g_keep = (CANON_VAR * (e_cand * e_cand - err_r_inc * err_r_inc) / sr)
                        .clamp(-1.0, 1.0);
                    prop.keep_r_stat.observe(g_keep, ready);
                }
                if pred_obs_on && prop.obs_heads.len() == act_dim {
                    for d in 0..obs_dim {
                        if let Some(s_res) = s_obs_res_pre[d] {
                            let o_cand = prop.obs_heads[act][d].predict(&phi_cand);
                            let eo_cand = next_obs[d] - o_cand;
                            let g_keep_o = (CANON_VAR
                                * (eo_cand * eo_cand - err_obs_inc[d] * err_obs_inc[d])
                                / s_res)
                                .clamp(-1.0, 1.0);
                            prop.keep_obs_stats[d].observe(g_keep_o, ready);
                        }
                    }
                }
                if let Some(ps) = valid_probs {
                    let q_cand: Vec<f64> = (0..act_dim)
                        .map(|a| prop.r_heads[a].predict(&phi_cand))
                        .collect();
                    let pi_cand = greedy_argmax(&q_cand);
                    if pair_positivity(pi_full, pi_cand, ps) {
                        let (dw, which) = disagreement_arms(pi_full, pi_cand, act, act_dim);
                        prop.keep_act_stat.observe(
                            dw,
                            which,
                            1.0 / ps[act],
                            reward - b_state_bg,
                            ready,
                        );
                    }
                }
                self.model.org_shadow.drop_prop = Some(prop);
            }
        }
    }

    /// Phase B (post-expansion & post-evaluation): update shadow RLS heads in the post-expansion
    /// coordinate frame and check accumulated historical evidence (never erasing prior obs/action
    /// evidence when a single tick happens to be `terminal = true` or lacks `action_probs`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn update_and_decide_org_shadow(
        &mut self,
        cur_step: u64,
        states_before: &[(u64, f64)],
        act: usize,
        reward: f64,
        next_obs: &[f64],
        pred_obs_on: bool,
        s_r_pre: Option<f64>,
        var_prior: f64,
        min_act_gain: f64,
        mastery_silence: bool,
    ) -> OrgDecision {
        let act_dim = self.model.cfg.act_dim;
        let obs_dim = self.model.cfg.obs_dim;
        let has_obs_heads = self.model.cfg.predict_obs && !self.model.obs_core.is_empty();
        let act_val_on = self.model.cfg.enable_action_value;
        let base_lam = self.model.cfg.readout_lambda.clamp(0.5, 0.9999);
        let adapt_rls = self.model.cfg.enable_adaptive_rls;
        let dir_f = self.model.cfg.enable_directional_forgetting;
        let z_obs_multi = if obs_dim > 1 {
            (ACTIVATE_T_STAT * ACTIVATE_T_STAT + 2.0 * (obs_dim as f64).ln()).sqrt()
        } else {
            ACTIVATE_T_STAT
        };

        // 1. Update & decide active `AddPairShadow` (`S -> S U {u1, u2}`).
        let mut decision = OrgDecision::None;
        let mut retire_add: Option<[u64; 2]> = None;
        if let Some(mut prop) = self.model.org_shadow.add_prop.take() {
            let phi_cand = self.model.features_for(&prop.cand_ext, states_before);
            prop.r_heads[act].update_with_mode_ex(&phi_cand, reward, base_lam, adapt_rls, dir_f);
            if pred_obs_on && prop.obs_heads.len() == act_dim {
                for (d, &yo) in next_obs.iter().take(obs_dim).enumerate() {
                    prop.obs_heads[act][d]
                        .update_with_mode_ex(&phi_cand, yo, base_lam, adapt_rls, dir_f);
                }
            }
            prop.n_act[act] += 1;
            prop.age += 1;

            // Check prospective acceptance gate (requiring BOTH units to contribute inside S'!).
            let r_t_crit = cornish_fisher_t(ACTIVATE_T_STAT, prop.pred_r_stat.eff_df());
            let r_pass = prop.pred_r_stat.blocks() >= ACTIVATE_EVAL_BLOCKS
                && prop.pred_r_stat.gain_mean() > ACTIVATE_MIN_GAIN
                && prop.pred_r_stat.t_stat() >= r_t_crit
                && prop.loo_r_stats[0].gain_mean() > 0.5 * ACTIVATE_MIN_GAIN
                && prop.loo_r_stats[1].gain_mean() > 0.5 * ACTIVATE_MIN_GAIN;

            let act_pass = act_val_on
                && prop.pred_r_stat.gain_mean() >= -ACTIVATE_MIN_GAIN
                && prop.act_stat.passes_with_prior(
                    MIN_JOIN_BLOCKS,
                    MIN_JOIN_EFF,
                    min_act_gain,
                    ACTIVATE_T_STAT,
                    var_prior,
                )
                && prop.loo_r_stats[0].gain_mean() > 0.25 * ACTIVATE_MIN_GAIN
                && prop.loo_r_stats[1].gain_mean() > 0.25 * ACTIVATE_MIN_GAIN;

            let mut obs_passed = vec![false; obs_dim];
            if has_obs_heads && prop.obs_heads.len() == act_dim {
                for d in 0..obs_dim {
                    let st = &prop.pred_obs_stats[d];
                    let crit = cornish_fisher_t(z_obs_multi, st.eff_df());
                    if st.blocks() >= ACTIVATE_EVAL_BLOCKS
                        && st.gain_mean() > ACTIVATE_MIN_GAIN
                        && st.t_stat() >= crit
                        && prop.loo_obs_stats[0][d].gain_mean() > 0.5 * ACTIVATE_MIN_GAIN
                        && prop.loo_obs_stats[1][d].gain_mean() > 0.5 * ACTIVATE_MIN_GAIN
                    {
                        obs_passed[d] = true;
                    }
                }
            }
            let any_obs_pass = obs_passed.iter().any(|&b| b);

            if r_pass || act_pass || any_obs_pass {
                decision = OrgDecision::CommitAdd {
                    pair: prop.pair,
                    cand_ext: prop.cand_ext,
                    r_heads: prop.r_heads,
                    obs_heads: prop.obs_heads,
                    loo_r_stats: prop.loo_r_stats,
                    loo_obs_stats: prop.loo_obs_stats,
                    n_act: prop.n_act,
                    install_r: r_pass || act_pass,
                    act_proven: act_pass,
                    obs_passed,
                };
            } else if prop.age >= SHADOW_ADD_MAX_AGE {
                retire_add = Some(prop.pair);
            } else {
                self.model.org_shadow.add_prop = Some(prop);
            }
        }
        if let Some(p) = retire_add {
            self.model
                .org_shadow
                .recent_add
                .push((p[0], p[1], cur_step));
            if self.model.org_shadow.recent_add.len() > 16 {
                self.model.org_shadow.recent_add.remove(0);
            }
        }

        // 2. Update & decide active `DropShadow` (`S -> S \ D`).
        let mut retire_drop: Option<Vec<u64>> = None;
        if let Some(mut prop) = self.model.org_shadow.drop_prop.take() {
            let phi_cand = self.model.features_for(&prop.cand_ext, states_before);
            prop.r_heads[act].update_with_mode_ex(&phi_cand, reward, base_lam, adapt_rls, dir_f);
            if pred_obs_on && prop.obs_heads.len() == act_dim {
                for (d, &yo) in next_obs.iter().take(obs_dim).enumerate() {
                    prop.obs_heads[act][d]
                        .update_with_mode_ex(&phi_cand, yo, base_lam, adapt_rls, dir_f);
                }
            }
            prop.n_act[act] += 1;
            prop.age += 1;

            let max_obs_blocks = prop
                .keep_obs_stats
                .iter()
                .map(|s| s.blocks())
                .max()
                .unwrap_or(0);
            let enough_evidence = prop.exc_steps >= DROP_MIN_EXC_STEPS
                && (prop.keep_r_stat.blocks() >= DROP_MIN_BLOCKS
                    || (s_r_pre.is_none() && max_obs_blocks >= DROP_MIN_BLOCKS));

            if enough_evidence {
                let r_useful = prop.keep_r_stat.blocks() >= 4
                    && prop.keep_r_stat.gain_mean() > 0.5 * ACTIVATE_MIN_GAIN
                    && prop.keep_r_stat.t_stat() >= 1.0;
                let obs_useful = has_obs_heads
                    && prop.keep_obs_stats.iter().any(|st| {
                        st.blocks() >= 4
                            && st.gain_mean() > 0.5 * ACTIVATE_MIN_GAIN
                            && st.t_stat() >= 1.0
                    });
                let act_useful = act_val_on
                    && prop.keep_act_stat.min_arm_blocks() >= 2
                    && prop.keep_act_stat.total_gain() > 0.5 * min_act_gain
                    && prop.keep_act_stat.t_stat_with_prior(var_prior) >= 1.0;
                let any_fixed = prop.drop_ids.iter().any(|id| {
                    self.model
                        .units
                        .iter()
                        .find(|u| u.id == *id)
                        .is_some_and(|u| u.fixed_seed)
                });

                if matches!(decision, OrgDecision::None)
                    && !mastery_silence
                    && !any_fixed
                    && !r_useful
                    && !obs_useful
                    && !act_useful
                {
                    decision = OrgDecision::CommitDrop {
                        drop_ids: prop.drop_ids,
                        cand_ext: prop.cand_ext,
                        r_heads: prop.r_heads,
                        obs_heads: prop.obs_heads,
                        n_act: prop.n_act,
                    };
                } else {
                    retire_drop = Some(prop.drop_ids);
                }
            } else if prop.age >= SHADOW_DROP_MAX_AGE {
                retire_drop = Some(prop.drop_ids);
            } else {
                self.model.org_shadow.drop_prop = Some(prop);
            }
        }
        if let Some(dids) = retire_drop {
            self.model.org_shadow.recent_drop.push((dids, cur_step));
            if self.model.org_shadow.recent_drop.len() > 16 {
                self.model.org_shadow.recent_drop.remove(0);
            }
        }

        decision
    }

    pub(super) fn apply_org_shadow_decision(
        &mut self,
        cur_step: u64,
        step_max_c: &mut f64,
        decision: OrgDecision,
        ext_snap_before: &[u64],
    ) {
        // If regular single-unit membership already changed on this tick, invalidate stale shadows.
        if self.model.ext_active_ids != ext_snap_before {
            self.model.org_shadow.add_prop = None;
            self.model.org_shadow.drop_prop = None;
            return;
        }
        let act_dim = self.model.cfg.act_dim;
        let obs_dim = self.model.cfg.obs_dim;
        let d_mode = self.model.cfg.dormant_mode;
        let dorm_on = d_mode != crate::dynamics::unified_stats::DormantMode::Off;

        match decision {
            OrgDecision::None => {}
            OrgDecision::CommitAdd {
                pair,
                cand_ext,
                r_heads,
                obs_heads,
                loo_r_stats,
                loo_obs_stats,
                n_act,
                install_r,
                act_proven,
                obs_passed,
            } => {
                let cap = self.model.cfg.max_active_units.max(1);
                if self.model.active_ids.len() + 2 <= cap
                    && pair
                        .iter()
                        .all(|id| self.model.units.iter().any(|u| u.id == *id))
                {
                    let old_ext_ids = self.model.ext_active_ids.clone();
                    let old_active_ids = self.model.active_ids.clone();
                    let old_ext_means = self.unit_means_for(&old_ext_ids);
                    let old_active_means = self.unit_means_for(&old_active_ids);
                    let mut pre_meta = Vec::new();
                    for (k, &uid) in pair.iter().enumerate() {
                        if let Some(u) = self.model.units.iter_mut().find(|u| u.id == uid) {
                            pre_meta.push((uid, u.proven, u.w_mem.clone()));
                            u.c = 1.0;
                            u.proven = true;
                            u.act_proven = act_proven;
                            u.last_active_step = cur_step;
                            u.stat = loo_r_stats[k].clone();
                            if u.obs_stat.len() == loo_obs_stats[k].len() {
                                u.obs_stat = loo_obs_stats[k].clone();
                            }
                            if u.c > *step_max_c {
                                *step_max_c = u.c;
                            }
                        }
                    }
                    self.sync_active_core_with_old_means(
                        &old_ext_means,
                        &old_active_means,
                        &cand_ext,
                        &[],
                        &[],
                        &[],
                    );
                    // Install joint fixed-origin shadow weights ONLY on executed actions (`n_act >= 16`)
                    // and ONLY on statistically passed targets (exact zero unexecuted-action drift!).
                    if self.model.ext_active_ids == cand_ext {
                        if install_r {
                            for a in 0..act_dim {
                                if n_act[a] >= SHADOW_WARMUP_ADD && a < r_heads.len() {
                                    self.model.r_core[a] = r_heads[a].clone();
                                }
                            }
                        }
                        if self.model.cfg.predict_obs && obs_heads.len() == act_dim {
                            for (d, &passed) in obs_passed.iter().enumerate().take(obs_dim) {
                                if !passed {
                                    continue;
                                }
                                for a in 0..act_dim {
                                    if n_act[a] >= SHADOW_WARMUP_ADD {
                                        self.model.obs_core[a][d] = obs_heads[a][d].clone();
                                    }
                                }
                            }
                        }
                    }
                    for (uid, _, old_wm) in pre_meta {
                        if dorm_on {
                            self.model
                                .dormant
                                .commit_effective_promotion(d_mode, uid, &old_wm);
                        }
                        if let Some(ep) = self.model.ext_active_ids.iter().position(|&id| id == uid)
                        {
                            let installed_w: Vec<f64> =
                                self.model.r_core.iter().map(|h| h.weight(1 + ep)).collect();
                            if let Some(cu) = self.model.units.iter_mut().find(|u| u.id == uid) {
                                crate::dynamics::unified::dormant::DormantMemoryState::seed_template_on_activation(
                                    cu,
                                    &installed_w,
                                );
                            }
                        }
                    }
                    self.model.org_shadow.org_add_commits += 1;
                    self.model.org_shadow.add_prop = None;
                    self.model.org_shadow.drop_prop = None;
                    return;
                }
            }
            OrgDecision::CommitDrop {
                drop_ids,
                cand_ext,
                r_heads,
                obs_heads,
                n_act,
            } => {
                let old_ext_ids = self.model.ext_active_ids.clone();
                let old_active_ids = self.model.active_ids.clone();
                let old_ext_means = self.unit_means_for(&old_ext_ids);
                let old_active_means = self.unit_means_for(&old_active_ids);
                for &did in &drop_ids {
                    if let Some(u) = self.model.units.iter_mut().find(|u| u.id == did) {
                        u.c = 0.0;
                        u.act_proven = false;
                        u.act_stat = TwoArmStat::new();
                        if dorm_on {
                            u.w_trial.fill(0.0);
                            u.w_sxx.fill(0.0);
                            u.w_swap.fill(0.0);
                            u.w_swap_sxx.fill(0.0);
                            u.stat = BlockStat::new();
                        }
                    }
                }
                self.sync_active_core_with_old_means(
                    &old_ext_means,
                    &old_active_means,
                    &cand_ext,
                    &[],
                    &[],
                    &[],
                );
                if self.model.ext_active_ids == cand_ext {
                    for a in 0..act_dim {
                        if n_act[a] >= SHADOW_WARMUP_DROP && a < r_heads.len() {
                            self.model.r_core[a] = r_heads[a].clone();
                        }
                    }
                    if self.model.cfg.predict_obs && obs_heads.len() == act_dim {
                        for a in 0..act_dim {
                            if n_act[a] >= SHADOW_WARMUP_DROP {
                                for d in 0..obs_dim {
                                    self.model.obs_core[a][d] = obs_heads[a][d].clone();
                                }
                            }
                        }
                    }
                }
                self.model.org_shadow.org_drop_commits += 1;
                self.model.org_shadow.add_prop = None;
                self.model.org_shadow.drop_prop = None;
                return;
            }
        }

        // Spawn next shadows cleanly every 16 steps when slots are idle.
        if cur_step.is_multiple_of(16) {
            if self.model.org_shadow.add_prop.is_none() {
                self.maybe_spawn_add_pair_shadow(cur_step);
            }
            if self.model.org_shadow.drop_prop.is_none() {
                self.maybe_spawn_drop_shadow(cur_step);
            }
        }
    }

    fn maybe_spawn_add_pair_shadow(&mut self, cur_step: u64) {
        let cap = self.model.cfg.max_active_units.max(1);
        if self.model.active_ids.len() + 2 > cap || self.hist.len() < 48 {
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
        let mut err_scales = vec![self.model.r_var_ema.max(1e-4)];
        if self.model.cfg.predict_obs {
            for &v in &self.model.obs_var_ema {
                err_scales.push(v.max(1e-4));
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

        let mut best_pair: Option<([u64; 2], f64)> = None;
        for i in 0..cands.len() {
            for j in (i + 1)..cands.len() {
                let p = if cands[i] < cands[j] {
                    [cands[i], cands[j]]
                } else {
                    [cands[j], cands[i]]
                };
                let on_cooldown = self.model.org_shadow.recent_add.iter().any(|&(a, b, t)| {
                    a == p[0] && b == p[1] && cur_step.saturating_sub(t) < SHADOW_COOLDOWN
                });
                if on_cooldown {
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
        let Some((pair, _)) = best_pair else {
            return;
        };

        let mut cand_ext = self.model.ext_active_ids.clone();
        cand_ext.push(pair[0]);
        cand_ext.push(pair[1]);
        cand_ext.sort_unstable();
        let old_means = self.unit_means_for(&self.model.ext_active_ids);
        let mut r_heads: Vec<LinRls> = self
            .model
            .r_core
            .iter()
            .map(|h| h.rebuild_preserving(&self.model.ext_active_ids, &old_means, &cand_ext, &[]))
            .collect();
        let mut obs_heads: Vec<Vec<LinRls>> = if self.model.cfg.predict_obs {
            self.model
                .obs_core
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|h| {
                            h.rebuild_preserving(
                                &self.model.ext_active_ids,
                                &old_means,
                                &cand_ext,
                                &[],
                            )
                        })
                        .collect()
                })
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
        self.model.org_shadow.add_prop = Some(AddPairShadow {
            pair,
            cand_ext,
            r_heads,
            obs_heads,
            pred_r_stat: BlockStat::new(),
            pred_obs_stats: vec![BlockStat::new(); obs_dim],
            loo_r_stats: [BlockStat::new(), BlockStat::new()],
            loo_obs_stats: [
                vec![BlockStat::new(); obs_dim],
                vec![BlockStat::new(); obs_dim],
            ],
            act_stat: TwoArmStat::new(),
            n_act: vec![0; act_dim],
            age: 0,
        });
    }

    fn maybe_spawn_drop_shadow(&mut self, cur_step: u64) {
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

        // Priority 1: correlated or weight-opposing active pairs (catches exact/cancelling duplicates!).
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
                    let on_cd = self
                        .model
                        .org_shadow
                        .recent_drop
                        .iter()
                        .any(|(d, t)| *d == p && cur_step.saturating_sub(*t) < SHADOW_COOLDOWN);
                    if on_cd {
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

        // Priority 2: round-robin single-column refit drop (catches redundant clones on real tasks!).
        if drop_ids.is_none() {
            for k in 0..non_fixed.len() {
                let idx = (self.model.org_shadow.drop_cursor + k) % non_fixed.len();
                let cand = vec![non_fixed[idx]];
                let on_cd = self
                    .model
                    .org_shadow
                    .recent_drop
                    .iter()
                    .any(|(d, t)| *d == cand && cur_step.saturating_sub(*t) < SHADOW_COOLDOWN);
                if !on_cd {
                    self.model.org_shadow.drop_cursor = (idx + 1) % non_fixed.len();
                    drop_ids = Some(cand);
                    break;
                }
            }
        }
        let Some(drop_ids) = drop_ids else {
            return;
        };

        let cand_ext: Vec<u64> = self
            .model
            .ext_active_ids
            .iter()
            .copied()
            .filter(|id| !drop_ids.contains(id))
            .collect();
        let old_means = self.unit_means_for(&self.model.ext_active_ids);
        let mut r_heads: Vec<LinRls> = self
            .model
            .r_core
            .iter()
            .map(|h| h.rebuild_preserving(&self.model.ext_active_ids, &old_means, &cand_ext, &[]))
            .collect();
        let mut obs_heads: Vec<Vec<LinRls>> = if self.model.cfg.predict_obs {
            self.model
                .obs_core
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|h| {
                            h.rebuild_preserving(
                                &self.model.ext_active_ids,
                                &old_means,
                                &cand_ext,
                                &[],
                            )
                        })
                        .collect()
                })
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
        self.model.org_shadow.drop_prop = Some(DropShadow {
            drop_ids,
            cand_ext,
            r_heads,
            obs_heads,
            keep_r_stat: BlockStat::new(),
            keep_obs_stats: vec![BlockStat::new(); obs_dim],
            keep_act_stat: TwoArmStat::new(),
            n_act: vec![0; act_dim],
            exc_steps: 0,
            age: 0,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::{SignedSrc, Src, UnifiedDynConfig};
    use crate::{load_bytes, save_bytes};

    fn rng_sign(r: &mut u64) -> f64 {
        *r ^= *r << 13;
        *r ^= *r >> 7;
        *r ^= *r << 17;
        if (*r & 1) == 0 { -1.0 } else { 1.0 }
    }

    #[test]
    fn org_shadow_add_pair_respects_unexecuted_origin_readonly_and_ckpt() {
        let mut cfg = UnifiedDynConfig::new(2, 2, 13701);
        cfg.substeps = 2;
        cfg.max_units = 6;
        cfg.max_active_units = 4;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        cfg.disable_incumbent_calibration = true;
        cfg.enable_org_shadow = true;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u_s = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let u_z = ag.add_unit(
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            0.125,
            false,
        );
        let _u_sz = ag.add_unit(
            SignedSrc::new(Src::Unit(u_s), false),
            SignedSrc::new(Src::Unit(u_z), false),
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut rng = 13701_9991u64;
        let mut reg = 1.0;
        let mut z_true = 0.5;
        let mut o = [rng_sign(&mut rng), reg];
        ag.step_observe(&o, None);
        // Train strictly on action 1 ONLY (action 0 is NEVER executed!) to test fixed-origin
        // cross-action isolation across a real `AddPairShadow` commit!
        let r0_origin_before = ag.query_reward(0);
        let mut ckpt_clone: Option<UnifiedDynAgent> = None;
        for t in 0..2_048usize {
            let target = if z_true >= 0.5 { o[0] } else { -o[0] };
            let r = target;
            if t % 64 == 63 {
                reg = 1.0 - reg;
            }
            let zo = if (t % 7) == 0 { 1.0 - reg } else { reg };
            z_true = 0.875 * z_true + 0.125 * zo;
            o = [rng_sign(&mut rng), zo];
            ag.step_transition_with_policy(1, None, r, &o, false, true);
            if let Some(c) = ckpt_clone.as_mut() {
                c.step_transition_with_policy(1, None, r, &o, false, true);
            }
            if t == 256 {
                // Mid-shadow read-only RolloutView & checkpoint roundtrip check.
                let pre = save_bytes(&ag).unwrap();
                let mut rv = ag.start_rollout();
                let _ = rv.step(0);
                let _ = rv.step(1);
                assert_eq!(pre, save_bytes(&ag).unwrap());
                ckpt_clone = Some(load_bytes(&pre).unwrap());
            }
        }
        assert!(
            ag.stats().org_add_commits >= 1,
            "expected AddPairShadow to commit synergistic cancelling pair"
        );
        assert_eq!(
            save_bytes(&ag).unwrap(),
            save_bytes(ckpt_clone.as_ref().unwrap()).unwrap(),
            "mid-shadow checkpoint continuation must be byte-identical"
        );
        // Unexecuted action 0 must NEVER drift from its initial fixed-origin prediction!
        assert_eq!(
            ag.query_reward(0).to_bits(),
            r0_origin_before.to_bits(),
            "unexecuted action 0 drifted across AddPairShadow commit"
        );
    }

    #[test]
    fn org_shadow_drop_preserves_absent_channel_and_prunes_wn_duplicates() {
        // 1. Absent/unexcited channel (`obs[0] == 0.0` during Phase 2) must NEVER be dropped!
        let mut cfg = UnifiedDynConfig::new(2, 2, 13702);
        cfg.substeps = 1;
        cfg.max_units = 4;
        cfg.max_active_units = 2;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        cfg.disable_incumbent_calibration = true;
        cfg.enable_org_shadow = true;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u0 = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut rng = 13702_777u64;
        let mut o = [rng_sign(&mut rng), 0.0];
        ag.step_observe(&o, None);
        for t in 0..600 {
            let a = t & 1;
            let u = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.5 * u * o[0];
            o = [rng_sign(&mut rng), 0.0];
            ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o, false, true);
        }
        assert!(ag.units().iter().any(|u| u.id == u0 && u.ext_grounded));
        // Now silence channel 0 (`obs[0] == 0.0` for 1,200 steps): excitation guard must hold!
        for t in 0..1_200 {
            let a = t & 1;
            let r = if (t & 2) == 0 { 0.0 } else { 1.0 };
            let o2 = [0.0, rng_sign(&mut rng)];
            ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o2, false, true);
        }
        assert_eq!(
            ag.stats().org_drop_commits,
            0,
            "DropShadow must NEVER drop an unexcited/absent channel"
        );
    }

    #[test]
    fn org_shadow_next_obs_scale_expand_does_not_leak_into_reward_credit() {
        // Bug 1 regression: changing ONLY `next_obs` magnitude `0.25 -> 8.0` (triggering
        // `obs_scale` expansion) must leave current-step shadow reward credit bit-identical
        // for BOTH `AddPairShadow` and `DropShadow` AND keep post-expansion heads consistent.
        for seed in 13710u64..13726 {
            // (a) AddPairShadow with pure linear Obs(0) inside candidate pair
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 6;
            cfg.max_active_units = 4;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.disable_incumbent_calibration = true;
            cfg.enable_org_shadow = true;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u_s = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let u_z = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                0.125,
                false,
            );
            let _u_sz = ag.add_unit(
                SignedSrc::new(Src::Unit(u_s), false),
                SignedSrc::new(Src::Unit(u_z), false),
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 1009 + 17;
            let mut reg = 1.0;
            let mut z_true = 0.5;
            let mut o = [rng_sign(&mut rng), reg];
            ag.step_observe(&o, None);
            let mut checked_add = false;
            for t in 0..800usize {
                let target = if z_true >= 0.5 { o[0] } else { -o[0] };
                if t % 64 == 63 {
                    reg = 1.0 - reg;
                }
                let zo = if (t % 7) == 0 { 1.0 - reg } else { reg };
                z_true = 0.875 * z_true + 0.125 * zo;
                if ag
                    .model
                    .org_shadow
                    .add_prop
                    .as_ref()
                    .is_some_and(|p| p.cand_ext.contains(&u_s) && p.n_act[1] >= SHADOW_WARMUP_ADD)
                {
                    let mut b_small = ag.clone();
                    let mut b_big = ag.clone();
                    b_small.step_transition_with_policy(1, None, target, &[0.25, zo], false, true);
                    b_big.step_transition_with_policy(1, None, target, &[8.0, zo], false, true);
                    assert_eq!(b_small.model.obs_scale[0], 1.0);
                    assert_eq!(b_big.model.obs_scale[0], 8.0);
                    let ps = b_small.model.org_shadow.add_prop.as_ref().unwrap();
                    let pb = b_big.model.org_shadow.add_prop.as_ref().unwrap();
                    assert_eq!(
                        ps.pred_r_stat.gain_mean().to_bits(),
                        pb.pred_r_stat.gain_mean().to_bits(),
                        "seed={seed}: next_obs expansion leaked into AddPair pred_r_stat"
                    );
                    assert_eq!(
                        ps.loo_r_stats[0].gain_mean().to_bits(),
                        pb.loo_r_stats[0].gain_mean().to_bits(),
                        "seed={seed}: next_obs expansion leaked into AddPair loo_r_stats[0]"
                    );
                    assert_eq!(
                        ps.loo_r_stats[1].gain_mean().to_bits(),
                        pb.loo_r_stats[1].gain_mean().to_bits(),
                        "seed={seed}: next_obs expansion leaked into AddPair loo_r_stats[1]"
                    );
                    // Pure-linear unit `u_s` must have covariantly rescaled shadow weight (`w * 8`):
                    let cp_s = pb.cand_ext.iter().position(|&id| id == u_s).unwrap();
                    let ws = ps.r_heads[1].weight(1 + cp_s);
                    let wb = pb.r_heads[1].weight(1 + cp_s);
                    assert!(
                        (wb - ws * 8.0).abs() <= 1e-9 * (1.0 + wb.abs()),
                        "seed={seed}: AddPair covariant weight mismatch ws={ws} wb={wb}"
                    );
                    checked_add = true;
                    break;
                }
                o = [rng_sign(&mut rng), zo];
                ag.step_transition_with_policy(1, None, target, &o, false, true);
            }
            assert!(checked_add, "seed={seed}: AddPair obs-scale check vacuous");

            // (b) DropShadow with pure linear Obs(0)
            let mut dcfg = UnifiedDynConfig::new(2, 2, seed + 100);
            dcfg.substeps = 1;
            dcfg.max_units = 4;
            dcfg.max_active_units = 2;
            dcfg.enable_evolution = false;
            dcfg.enable_gating = false;
            dcfg.disable_incumbent_calibration = true;
            dcfg.enable_org_shadow = true;
            let mut dag = UnifiedDynAgent::new(dcfg);
            let du0 = dag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut drng = seed * 2029 + 3;
            let mut dobs = [0.25 * rng_sign(&mut drng), rng_sign(&mut drng)];
            dag.step_observe(&dobs, None);
            let mut checked_drop = false;
            for t in 0..1_200usize {
                let a = t & 1;
                let u = if a == 1 { 1.0 } else { -1.0 };
                let r = 0.5 + 0.5 * u * dobs[0].signum();
                if dag
                    .model
                    .org_shadow
                    .drop_prop
                    .as_ref()
                    .is_some_and(|p| p.drop_ids.contains(&du0) && p.n_act[a] >= SHADOW_WARMUP_DROP)
                {
                    let mut ds = dag.clone();
                    let mut db = dag.clone();
                    ds.step_transition_with_policy(
                        a,
                        Some(&[0.5, 0.5]),
                        r,
                        &[0.25, 0.0],
                        false,
                        true,
                    );
                    db.step_transition_with_policy(
                        a,
                        Some(&[0.5, 0.5]),
                        r,
                        &[32.0, 0.0],
                        false,
                        true,
                    );
                    assert_eq!(ds.model.obs_scale[0], 1.0);
                    assert_eq!(db.model.obs_scale[0], 32.0);
                    let ps = ds.model.org_shadow.drop_prop.as_ref().unwrap();
                    let pb = db.model.org_shadow.drop_prop.as_ref().unwrap();
                    assert_eq!(ps.exc_steps, pb.exc_steps);
                    assert_eq!(
                        ps.keep_r_stat.gain_mean().to_bits(),
                        pb.keep_r_stat.gain_mean().to_bits(),
                        "seed={seed}: next_obs expansion leaked into DropShadow keep_r_stat"
                    );
                    checked_drop = true;
                    break;
                }
                dobs = [0.25 * rng_sign(&mut drng), rng_sign(&mut drng)];
                dag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &dobs, false, true);
            }
            assert!(
                checked_drop,
                "seed={seed}: DropShadow obs-scale check vacuous"
            );
        }
    }

    #[test]
    fn org_shadow_drop_terminal_does_not_wipe_historical_obs_credit() {
        // Bug 2 regression: branching `terminal = true` on the exact `DropShadow` decision tick
        // must NOT erase accumulated `keep_obs_stats` or drop a valid obs predictor (16/16 seeds).
        for seed in 13730u64..13746 {
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.predict_obs = true;
            cfg.max_units = 4;
            cfg.max_active_units = 2;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.disable_incumbent_calibration = true;
            cfg.enable_org_shadow = true;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u0 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 3037 + 19;
            let mut x = 0.0f64;
            ag.step_observe(&[x, rng_sign(&mut rng)], None);
            let mut checked = false;
            for _ in 0..2_500usize {
                let a = if rng_sign(&mut rng) > 0.0 { 1 } else { 0 };
                let u = if a == 1 { 1.0 } else { -1.0 };
                let nx = (0.75 * x + 0.25 * u).clamp(-1.0, 1.0);
                let r = 0.5 * rng_sign(&mut rng);
                let next_o = [nx, rng_sign(&mut rng)];
                let near_decision = ag.model.org_shadow.drop_prop.as_ref().is_some_and(|p| {
                    p.drop_ids.contains(&u0)
                        && p.exc_steps + 1 >= DROP_MIN_EXC_STEPS
                        && p.keep_r_stat.blocks() + 1 >= DROP_MIN_BLOCKS
                });
                if near_decision {
                    let mut b_cont = ag.clone();
                    b_cont.step_transition_with_policy(a, None, r, &next_o, false, true);
                    if b_cont.model.org_shadow.drop_prop.is_none() {
                        let mut b_term = ag.clone();
                        b_term.step_transition_with_policy(a, None, r, &next_o, true, true);
                        assert!(
                            b_term.model.org_shadow.drop_prop.is_none(),
                            "seed={seed}: DropShadow terminal branch did not resolve"
                        );
                        assert_eq!(b_cont.stats().org_drop_commits, 0);
                        assert_eq!(
                            b_term.stats().org_drop_commits,
                            0,
                            "seed={seed}: terminal=true wiped keep_obs_stats and dropped valid obs unit"
                        );
                        assert!(b_term.units().iter().any(|u| u.id == u0 && u.ext_grounded));
                        checked = true;
                        break;
                    }
                }
                x = nx;
                ag.step_transition_with_policy(a, None, r, &next_o, false, true);
            }
            assert!(checked, "seed={seed}: terminal DropShadow check vacuous");
        }
    }
}
