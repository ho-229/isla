//! Stage 13.8 Unified Symmetric Whole-Organization Transition Evaluator (`S -> S'`).
//!
//! Strictly `Propose != Validate`: past experience frames (`hist`) nominate candidate whole-
//! organization transitions `S -> S'` (expansions `|S'| > |S|`, contractions `|S'| < |S|`,
//! or swaps `|S'| == |S|`). ALL transitions share ONE symmetric `OrgProposal` representation
//! and ONE symmetric 3-state prequential evidence contract (`Support S'` / `Oppose S'` / `Unknown`)
//! over parsimony-adjusted net utility:
//!     `Delta_U_k(S -> S') = Delta_ell_k(S -> S') - EPS_DIM * (|S'| - |S|)`.
//!
//! Preserves bit-exact unexecuted-action fixed-origin isolation, pre-expansion causal isolation
//! from `next_obs` scale jumps, terminal-safe retention of historical obs/action evidence,
//! white-noise silence, and zero self-crediting during imagination.

use serde::{Deserialize, Serialize};

use super::{
    ACTIVATE_EVAL_BLOCKS, ACTIVATE_MIN_GAIN, ACTIVATE_T_STAT, CANON_VAR, MIN_JOIN_BLOCKS,
    MIN_JOIN_EFF, MIN_SWAP_BLOCKS, MIN_SWAP_EFF, MIN_X_VAR, UnifiedDynAgent, disagreement_arms,
    greedy_argmax, pair_positivity,
};
use crate::dynamics::unified_nom::{HIST_LEN, HistFrame, lookup_state};
use crate::dynamics::unified_stats::{BlockStat, LinRls, TwoArmStat, cornish_fisher_t};

const SHADOW_MAX_AGE: u64 = 1024;
const SHADOW_COOLDOWN: u64 = 384;
const SWAP_COOLDOWN: u64 = 96;
const SHADOW_WARMUP: u64 = 16;
const SWAP_PERP_VAR_RATIO: f64 = 1e-3;
/// Symmetric parsimony price per active dimension change (`2 * ACTIVATE_MIN_GAIN = 0.003`,
/// i.e. 1.2% dimensionless variance reduction per active column).
const EPS_DIM: f64 = 2.0 * ACTIVATE_MIN_GAIN;
/// Contraction FWER critical z (calibrating `<= cap` active units vs `O(N^2)` pool pairs).
const DROP_T_STAT: f64 = 2.8;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct OrgProposal {
    added: Vec<u64>,
    dropped: Vec<u64>,
    cand_ext: Vec<u64>,
    r_heads: Vec<LinRls>,
    obs_heads: Vec<Vec<LinRls>>,
    util_r_stat: BlockStat,
    util_obs_stats: Vec<BlockStat>,
    loo_r_stats: Vec<BlockStat>,
    loo_obs_stats: Vec<Vec<BlockStat>>,
    act_stat: TwoArmStat,
    n_act: Vec<u64>,
    exc_steps: u64,
    age: u64,
}

impl OrgProposal {
    #[inline]
    fn delta_dim(&self) -> i64 {
        (self.added.len() as i64) - (self.dropped.len() as i64)
    }

    #[inline]
    fn warmup(&self) -> u64 {
        SHADOW_WARMUP
    }

    fn rescale_unit_column(&mut self, uid: u64, factor: f64) {
        if let Some(cp) = self.cand_ext.iter().position(|&id| id == uid) {
            let col = 1 + cp;
            for h in &mut self.r_heads {
                h.scale_column(col, factor);
            }
            for row in &mut self.obs_heads {
                for h in row {
                    h.scale_column(col, factor);
                }
            }
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(super) struct OrgShadowState {
    expand: Option<OrgProposal>,
    contract: Option<OrgProposal>,
    recent: Vec<(Vec<u64>, Vec<u64>, u64)>,
    drop_cursor: usize,
    pub(super) org_add_commits: u64,
    pub(super) org_drop_commits: u64,
}

impl OrgShadowState {
    #[inline]
    pub(super) fn has_active_proposal(&self) -> bool {
        self.expand.is_some() || self.contract.is_some()
    }

    #[inline]
    fn take_slot(&mut self, is_expand: bool) -> Option<OrgProposal> {
        if is_expand {
            self.expand.take()
        } else {
            self.contract.take()
        }
    }

    #[inline]
    fn set_slot(&mut self, is_expand: bool, prop: Option<OrgProposal>) {
        if is_expand {
            self.expand = prop;
        } else {
            self.contract = prop;
        }
    }

    #[inline]
    fn slot_is_none(&self, is_expand: bool) -> bool {
        if is_expand {
            self.expand.is_none()
        } else {
            self.contract.is_none()
        }
    }

    #[inline]
    fn clear_slots(&mut self) {
        self.expand = None;
        self.contract = None;
    }

    #[inline]
    fn record_commit(&mut self, added: bool, dropped: bool) {
        if added {
            self.org_add_commits += 1;
        }
        if dropped {
            self.org_drop_commits += 1;
        }
    }

    fn next_round_robin_drop(&mut self, non_fixed: &[u64], cur_step: u64) -> Option<Vec<u64>> {
        let len = non_fixed.len();
        for k in 0..len {
            let idx = (self.drop_cursor + k) % len;
            let cand = vec![non_fixed[idx]];
            if !self.is_on_cooldown(&[], &cand, cur_step) {
                self.drop_cursor = (idx + 1) % len;
                return Some(cand);
            }
        }
        None
    }

    /// Exact linear covariant column rescaling for shadow heads when `obs_scale[d]` expands.
    pub(super) fn rescale_unit_column(&mut self, uid: u64, factor: f64) {
        if let Some(prop) = self.expand.as_mut() {
            prop.rescale_unit_column(uid, factor);
        }
        if let Some(prop) = self.contract.as_mut() {
            prop.rescale_unit_column(uid, factor);
        }
    }

    fn is_on_cooldown(&self, added: &[u64], dropped: &[u64], cur_step: u64) -> bool {
        let cd = if !added.is_empty() && !dropped.is_empty() {
            SWAP_COOLDOWN
        } else {
            SHADOW_COOLDOWN
        };
        self.recent.iter().any(|(a, d, t)| {
            a.as_slice() == added && d.as_slice() == dropped && cur_step.saturating_sub(*t) < cd
        })
    }

    fn record_retired(&mut self, added: Vec<u64>, dropped: Vec<u64>, cur_step: u64) {
        self.recent.push((added, dropped, cur_step));
        if self.recent.len() > 24 {
            self.recent.remove(0);
        }
    }
}

pub(super) enum OrgDecision {
    None,
    Commit {
        prop: OrgProposal,
        install_r: bool,
        act_proven: bool,
        obs_passed: Vec<bool>,
    },
}

enum PropVerdict {
    Support {
        install_r: bool,
        act_proven: bool,
        obs_passed: Vec<bool>,
    },
    Oppose,
    Unknown,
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
        let gain_over_single = (ss_joint - ss_best1).max(0.0);
        if gain_over_single > 0.05 * ss_joint {
            best = best.max((ss_joint + gain_over_single) / scale.max(1e-12));
        }
    }
    best
}

impl UnifiedDynAgent {
    fn proposal_struct_valid(&self, prop: &OrgProposal) -> bool {
        let ext = &self.model.ext_active_ids;
        let dropped_in_ext = prop.dropped.iter().filter(|id| ext.contains(id)).count();
        prop.r_heads.len() == self.model.cfg.act_dim
            && (!prop.added.is_empty() || !prop.dropped.is_empty())
            && prop
                .added
                .iter()
                .all(|id| self.model.units.iter().any(|u| u.id == *id) && !ext.contains(id))
            && prop
                .dropped
                .iter()
                .all(|id| self.model.active_ids.contains(id))
            && prop.cand_ext.len() + dropped_in_ext == ext.len() + prop.added.len()
            && ext
                .iter()
                .all(|id| prop.dropped.contains(id) || prop.cand_ext.contains(id))
            && prop.added.iter().all(|id| prop.cand_ext.contains(id))
    }

    /// Unified pre-update evaluation for ANY `OrgProposal(S -> S')` in the exact time-`t`
    /// coordinate frame BEFORE `maybe_expand_obs_scale(next_obs)`.
    #[allow(clippy::too_many_arguments)]
    fn eval_proposal_pre_update(
        &self,
        prop: &mut OrgProposal,
        states_before: &[(u64, f64)],
        act: usize,
        reward: f64,
        next_obs: &[f64],
        pred_obs_on: bool,
        pi_full: Option<usize>,
        err_r_inc: f64,
        err_obs_inc: &[f64],
        s_r_pre: Option<f64>,
        s_obs_res_pre: &[Option<f64>],
        valid_probs: Option<&[f64]>,
        b_state_bg: f64,
    ) {
        let act_dim = self.model.cfg.act_dim;
        let obs_dim = self.model.cfg.obs_dim;
        let phi_cand = self.model.features_for(&prop.cand_ext, states_before);

        // Symmetric excitation guard: pure contractions only accumulate evidence when the dropped
        // subspace actually varies away from its running mean (absent channels stay Unknown).
        let excited = if !prop.added.is_empty() || prop.dropped.is_empty() {
            true
        } else {
            let mut exc = 0.0;
            for &did in &prop.dropped {
                let x = lookup_state(states_before, did);
                let mu = self
                    .model
                    .units
                    .iter()
                    .find(|u| u.id == did)
                    .map_or(0.0, |u| u.x_mean);
                exc += (x - mu) * (x - mu);
            }
            exc > 1e-4
        };
        if excited {
            prop.exc_steps += 1;
        }
        let ready = excited && prop.n_act[act] >= prop.warmup();
        let pen = EPS_DIM * (prop.delta_dim() as f64);

        let r_cand = prop.r_heads[act].predict(&phi_cand);
        let e_cand = reward - r_cand;

        // Precompute `(cand_pos, x - mu)` for every added unit (anti-free-rider LOO + post-commit stat).
        let added_info: Vec<(usize, f64)> = if !prop.added.is_empty() {
            prop.added
                .iter()
                .map(|&uid| {
                    let pos = prop.cand_ext.iter().position(|&id| id == uid).unwrap();
                    let x = lookup_state(states_before, uid);
                    let mu = self
                        .model
                        .units
                        .iter()
                        .find(|u| u.id == uid)
                        .map_or(0.0, |u| u.x_mean);
                    (pos, x - mu)
                })
                .collect()
        } else {
            Vec::new()
        };

        if let Some(sr) = s_r_pre {
            let dl_r =
                (CANON_VAR * (err_r_inc * err_r_inc - e_cand * e_cand) / sr).clamp(-1.0, 1.0);
            prop.util_r_stat.observe(dl_r - pen, ready);
            for (k, &(pk, dx)) in added_info.iter().enumerate() {
                let zk = prop.r_heads[act].weight(1 + pk) * dx;
                let e_wo = e_cand + zk;
                let gl = (CANON_VAR * (e_wo * e_wo - e_cand * e_cand) / sr).clamp(-1.0, 1.0);
                prop.loo_r_stats[k].observe(gl, ready);
            }
        }
        if pred_obs_on && prop.obs_heads.len() == act_dim {
            for d in 0..obs_dim {
                if let Some(s_res) = s_obs_res_pre[d] {
                    let o_cand = prop.obs_heads[act][d].predict(&phi_cand);
                    let eo_cand = next_obs[d] - o_cand;
                    let dl_o = (CANON_VAR * (err_obs_inc[d] * err_obs_inc[d] - eo_cand * eo_cand)
                        / s_res)
                        .clamp(-1.0, 1.0);
                    prop.util_obs_stats[d].observe(dl_o - pen, ready);
                    for (k, &(pk, dx)) in added_info.iter().enumerate() {
                        let zk = prop.obs_heads[act][d].weight(1 + pk) * dx;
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
                // ALWAYS oriented `S' - S` so positive = S' beats S, negative = S beats S'!
                let (dw, which) = disagreement_arms(pi_cand, pi_full, act, act_dim);
                prop.act_stat
                    .observe(dw, which, 1.0 / ps[act], reward - b_state_bg, ready);
            }
        }
    }

    /// Unified symmetric 3-state verdict (`Support S'` / `Oppose S'` / `Unknown`) for ANY
    /// `OrgProposal(S -> S')`, using the exact same `ACTIVATE_T_STAT` support discipline for
    /// both expansions (`Delta_d > 0`) and contractions (`Delta_d < 0`).
    #[allow(clippy::too_many_arguments)]
    fn verdict_proposal(
        &self,
        prop: &OrgProposal,
        s_r_pre: Option<f64>,
        var_prior: f64,
        min_act_gain: f64,
        mastery_silence: bool,
    ) -> PropVerdict {
        let act_dim = self.model.cfg.act_dim;
        let obs_dim = self.model.cfg.obs_dim;
        let has_obs_heads = self.model.cfg.predict_obs
            && !self.model.obs_core.is_empty()
            && prop.obs_heads.len() == act_dim;
        let act_val_on = self.model.cfg.enable_action_value;
        let delta_d = prop.delta_dim();
        let pen = EPS_DIM * (delta_d as f64);
        let z_obs_multi = if obs_dim > 1 {
            (ACTIVATE_T_STAT * ACTIVATE_T_STAT + 2.0 * (obs_dim as f64).ln()).sqrt()
        } else {
            ACTIVATE_T_STAT
        };

        let any_fixed_drop = prop.dropped.iter().any(|id| {
            self.model
                .units
                .iter()
                .find(|u| u.id == *id)
                .is_some_and(|u| u.fixed_seed)
        });
        if any_fixed_drop {
            return PropVerdict::Oppose;
        }

        if delta_d >= 0 {
            // Expansion (`Delta_d > 0`) or Full-Basis Swap (`Delta_d == 0`):
            let is_swap = !prop.dropped.is_empty() && !prop.added.is_empty();
            let victim_prot = is_swap
                && prop.dropped.iter().any(|id| {
                    self.model
                        .units
                        .iter()
                        .find(|u| u.id == *id)
                        .is_some_and(|u| u.action_protected())
                });
            let min_u = if delta_d == 0 { ACTIVATE_MIN_GAIN } else { 0.0 };
            let loo_r_ok = prop
                .loo_r_stats
                .iter()
                .all(|s| s.gain_mean() > 0.5 * ACTIVATE_MIN_GAIN);
            let loo_act_ok = prop
                .loo_r_stats
                .iter()
                .all(|s| s.gain_mean() > 0.25 * ACTIVATE_MIN_GAIN);

            let r_crit = cornish_fisher_t(ACTIVATE_T_STAT, prop.util_r_stat.eff_df());
            let r_pass = !victim_prot
                && prop.util_r_stat.blocks() >= ACTIVATE_EVAL_BLOCKS
                && prop.util_r_stat.gain_mean() > min_u
                && prop.util_r_stat.t_stat() >= r_crit
                && loo_r_ok;

            let (min_ab, min_ae) = if is_swap {
                (MIN_SWAP_BLOCKS, MIN_SWAP_EFF)
            } else {
                (MIN_JOIN_BLOCKS, MIN_JOIN_EFF)
            };
            let raw_r_mean = prop.util_r_stat.gain_mean() + pen;
            let act_pass = act_val_on
                && (is_swap || raw_r_mean >= -ACTIVATE_MIN_GAIN)
                && prop.act_stat.passes_with_prior(
                    min_ab,
                    min_ae,
                    min_act_gain,
                    ACTIVATE_T_STAT,
                    var_prior,
                )
                && (prop.added.len() < 2 || loo_act_ok);

            let mut obs_passed = vec![false; obs_dim];
            let mut obs_total_sum = 0.0;
            let mut obs_active_cnt = 0usize;
            if has_obs_heads {
                for st in &prop.util_obs_stats {
                    if st.blocks() > 0 {
                        obs_total_sum += st.gain_mean();
                        obs_active_cnt += 1;
                    }
                }
            }
            let obs_mean_all = if obs_active_cnt > 0 {
                obs_total_sum / (obs_active_cnt as f64)
            } else {
                0.0
            };
            let r_mean_all = if prop.util_r_stat.blocks() > 0 {
                prop.util_r_stat.gain_mean()
            } else {
                0.0
            };
            // Strict Lyapunov total-gain guard for equal-dim Swaps (`S -> (S \ {j}) U {i}`):
            // prevents multi-channel ping-pong (`s0 <-> s1`) when `i` beats `j` on one channel
            // while losing more on another channel!
            let swap_lyapunov_ok = !is_swap || (r_mean_all + obs_mean_all) > min_u;

            let r_pass = r_pass && swap_lyapunov_ok;
            if has_obs_heads && !victim_prot && swap_lyapunov_ok {
                for d in 0..obs_dim {
                    let st = &prop.util_obs_stats[d];
                    let crit = cornish_fisher_t(z_obs_multi, st.eff_df());
                    let loo_o_ok = prop
                        .loo_obs_stats
                        .iter()
                        .all(|v| v[d].gain_mean() > 0.5 * ACTIVATE_MIN_GAIN);
                    if st.blocks() >= ACTIVATE_EVAL_BLOCKS
                        && st.gain_mean() > min_u
                        && st.t_stat() >= crit
                        && loo_o_ok
                    {
                        obs_passed[d] = true;
                    }
                }
            }
            if r_pass || act_pass || obs_passed.iter().any(|&b| b) {
                return PropVerdict::Support {
                    install_r: r_pass || act_pass,
                    act_proven: act_pass,
                    obs_passed,
                };
            }
            // Early Oppose: clearly negative net utility across active targets -> retire early.
            let r_oppose = prop.util_r_stat.blocks() >= 4
                && prop.util_r_stat.gain_mean() < 0.0
                && prop.util_r_stat.t_stat() <= -2.0;
            let obs_swap_oppose = is_swap
                && has_obs_heads
                && obs_active_cnt > 0
                && prop
                    .util_obs_stats
                    .iter()
                    .all(|st| st.blocks() == 0 || st.blocks() >= 4)
                && (r_mean_all + obs_mean_all) < -min_u;
            let obs_any_pos = has_obs_heads
                && !obs_swap_oppose
                && prop
                    .util_obs_stats
                    .iter()
                    .any(|st| st.blocks() >= 2 && st.gain_mean() > 0.0);
            let act_promising = act_val_on
                && prop.act_stat.min_arm_blocks() >= 1
                && prop.act_stat.total_gain() > 0.0;
            if (r_oppose || obs_swap_oppose || (victim_prot && !act_val_on))
                && !obs_any_pos
                && !act_promising
            {
                PropVerdict::Oppose
            } else {
                PropVerdict::Unknown
            }
        } else {
            // Contraction (`|S'| < |S|`): symmetric positive proof of parsimony-adjusted gain
            // (`Delta_U = Delta_ell + |D| * EPS_DIM > 0` with `t >= DROP_T_STAT`), PLUS
            // non-degradation veto on ALL active targets (NEVER drops on "Unknown"!).
            let r_crit = cornish_fisher_t(DROP_T_STAT, prop.util_r_stat.eff_df());
            let r_supports = prop.util_r_stat.blocks() >= ACTIVATE_EVAL_BLOCKS
                && prop.util_r_stat.gain_mean() > 0.0
                && prop.util_r_stat.t_stat() >= r_crit;
            let r_veto = prop.util_r_stat.blocks() >= 4 && prop.util_r_stat.gain_mean() <= 0.0;
            let r_oppose = prop.util_r_stat.blocks() >= 4
                && prop.util_r_stat.gain_mean() < 0.0
                && prop.util_r_stat.t_stat() <= -2.0;

            let mut obs_supports = false;
            let mut obs_veto = false;
            let mut obs_oppose = false;
            if has_obs_heads {
                for st in &prop.util_obs_stats {
                    let crit = cornish_fisher_t(DROP_T_STAT, st.eff_df());
                    if st.blocks() >= ACTIVATE_EVAL_BLOCKS
                        && st.gain_mean() > 0.0
                        && st.t_stat() >= crit
                    {
                        obs_supports = true;
                    }
                    if st.blocks() >= 4 && st.gain_mean() <= 0.0 {
                        obs_veto = true;
                    }
                    if st.blocks() >= 4 && st.gain_mean() < 0.0 && st.t_stat() <= -2.0 {
                        obs_oppose = true;
                    }
                }
            }
            // `act_stat` is oriented `S' - S`, so incumbent advantage is `-act_stat`!
            let act_veto = act_val_on
                && prop.act_stat.min_arm_blocks() >= 2
                && (-prop.act_stat.total_gain()) > 0.5 * min_act_gain
                && (-prop.act_stat.t_stat_with_prior(var_prior)) >= 1.5;

            if !mastery_silence
                && !r_veto
                && !obs_veto
                && !act_veto
                && (r_supports || (s_r_pre.is_none() && obs_supports))
            {
                PropVerdict::Support {
                    install_r: true,
                    act_proven: false,
                    obs_passed: vec![has_obs_heads; obs_dim],
                }
            } else if r_oppose || obs_oppose || act_veto {
                PropVerdict::Oppose
            } else {
                PropVerdict::Unknown
            }
        }
    }

    /// Phase A (strictly pre-expansion & pre-update): evaluate active `OrgProposal` slots in the
    /// exact time-`t` coordinate frame BEFORE `maybe_expand_obs_scale(next_obs)`.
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
        let pi_full = greedy_argmax(q_full);
        for is_expand in [true, false] {
            if let Some(mut prop) = self.model.org_shadow.take_slot(is_expand)
                && self.proposal_struct_valid(&prop)
            {
                self.eval_proposal_pre_update(
                    &mut prop,
                    states_before,
                    act,
                    reward,
                    next_obs,
                    pred_obs_on,
                    pi_full,
                    err_r_inc,
                    err_obs_inc,
                    s_r_pre,
                    s_obs_res_pre,
                    valid_probs,
                    b_state_bg,
                );
                self.model.org_shadow.set_slot(is_expand, Some(prop));
            }
        }
    }

    /// Phase B (post-expansion & post-evaluation): update shadow RLS heads in the post-expansion
    /// coordinate frame and apply the symmetric 3-state verdict.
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
        let base_lam = self.model.cfg.readout_lambda.clamp(0.5, 0.9999);
        let adapt_rls = self.model.cfg.enable_adaptive_rls;
        let dir_f = self.model.cfg.enable_directional_forgetting;

        let mut decision = OrgDecision::None;
        for is_expand in [true, false] {
            let Some(mut prop) = self.model.org_shadow.take_slot(is_expand) else {
                continue;
            };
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

            match self.verdict_proposal(&prop, s_r_pre, var_prior, min_act_gain, mastery_silence) {
                PropVerdict::Support {
                    install_r,
                    act_proven,
                    obs_passed,
                } if matches!(decision, OrgDecision::None) => {
                    decision = OrgDecision::Commit {
                        prop,
                        install_r,
                        act_proven,
                        obs_passed,
                    };
                }
                PropVerdict::Support { .. } => {
                    self.model.org_shadow.set_slot(is_expand, Some(prop));
                }
                PropVerdict::Oppose => {
                    self.model
                        .org_shadow
                        .record_retired(prop.added, prop.dropped, cur_step);
                }
                PropVerdict::Unknown => {
                    if prop.age >= SHADOW_MAX_AGE {
                        self.model
                            .org_shadow
                            .record_retired(prop.added, prop.dropped, cur_step);
                    } else {
                        self.model.org_shadow.set_slot(is_expand, Some(prop));
                    }
                }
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
        if self.model.ext_active_ids != ext_snap_before {
            self.model.org_shadow.clear_slots();
            return;
        }
        let act_dim = self.model.cfg.act_dim;
        let obs_dim = self.model.cfg.obs_dim;
        let d_mode = self.model.cfg.dormant_mode;
        let dorm_on = d_mode != crate::dynamics::unified_stats::DormantMode::Off;

        if let OrgDecision::Commit {
            prop,
            install_r,
            act_proven,
            obs_passed,
        } = decision
        {
            let cap = self.model.cfg.max_active_units.max(1);
            let new_active_len =
                self.model.active_ids.len() + prop.added.len() - prop.dropped.len();
            let added_ok = prop
                .added
                .iter()
                .all(|id| self.model.units.iter().any(|u| u.id == *id));
            if new_active_len <= cap && added_ok {
                let warmup = prop.warmup();
                let is_swap = !prop.added.is_empty() && !prop.dropped.is_empty();
                let old_ext_ids = self.model.ext_active_ids.clone();
                let old_active_ids = self.model.active_ids.clone();
                let old_ext_means = self.unit_means_for(&old_ext_ids);
                let old_active_means = self.unit_means_for(&old_active_ids);
                let had_dormant = self
                    .model
                    .units
                    .iter()
                    .any(|u| !old_ext_ids.contains(&u.id) && u.proven);

                for &did in &prop.dropped {
                    if let Some(u) = self.model.units.iter_mut().find(|u| u.id == did) {
                        u.c = 0.0;
                        u.act_proven = false;
                        u.act_stat = TwoArmStat::new();
                        if dorm_on {
                            u.w_trial.fill(0.0);
                            u.w_sxx.fill(0.0);
                            u.stat = BlockStat::new();
                        }
                    }
                }
                let mut pre_meta = Vec::new();
                for (k, &uid) in prop.added.iter().enumerate() {
                    if let Some(u) = self.model.units.iter_mut().find(|u| u.id == uid) {
                        pre_meta.push((uid, u.proven, u.w_mem.clone()));
                        u.c = 1.0;
                        u.proven = true;
                        u.act_proven = act_proven;
                        if act_proven && prop.added.len() == 1 {
                            u.act_stat = prop.act_stat.clone();
                        }
                        u.last_active_step = cur_step;
                        if k < prop.loo_r_stats.len() {
                            u.stat = prop.loo_r_stats[k].clone();
                        }
                        if k < prop.loo_obs_stats.len()
                            && u.obs_stat.len() == prop.loo_obs_stats[k].len()
                        {
                            u.obs_stat = prop.loo_obs_stats[k].clone();
                        }
                        if u.c > *step_max_c {
                            *step_max_c = u.c;
                        }
                    }
                }
                self.sync_active_core_with_old_means(
                    &old_ext_means,
                    &old_active_means,
                    &prop.cand_ext,
                    &[],
                    &[],
                    &[],
                );
                // Install fixed-origin shadow weights ONLY on executed actions (`n_act >= warmup`)
                // and ONLY on statistically passed targets (exact zero unexecuted-action drift!).
                if self.model.ext_active_ids == prop.cand_ext {
                    if install_r {
                        for a in 0..act_dim {
                            if prop.n_act[a] >= warmup && a < prop.r_heads.len() {
                                self.model.r_core[a] = prop.r_heads[a].clone();
                            }
                        }
                    }
                    if self.model.cfg.predict_obs && prop.obs_heads.len() == act_dim {
                        for (d, &passed) in obs_passed.iter().enumerate().take(obs_dim) {
                            if !passed {
                                continue;
                            }
                            for a in 0..act_dim {
                                if prop.n_act[a] >= warmup {
                                    self.model.obs_core[a][d] = prop.obs_heads[a][d].clone();
                                }
                            }
                        }
                    }
                }
                let mut any_non_dorm_promo = false;
                for (uid, was_proven, old_wm) in pre_meta {
                    let mut cert = false;
                    if dorm_on {
                        cert = self
                            .model
                            .dormant
                            .commit_effective_promotion(d_mode, uid, &old_wm);
                    }
                    if !was_proven && !cert {
                        any_non_dorm_promo = true;
                    }
                    if let Some(ep) = self.model.ext_active_ids.iter().position(|&id| id == uid) {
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
                if dorm_on && any_non_dorm_promo {
                    self.model
                        .dormant
                        .on_non_dormant_promotion(d_mode, had_dormant);
                }
                if is_swap {
                    self.model.swaps_total += 1;
                } else {
                    self.model
                        .org_shadow
                        .record_commit(!prop.added.is_empty(), !prop.dropped.is_empty());
                }
                self.model.org_shadow.clear_slots();
                return;
            }
        }

        if cur_step.is_multiple_of(16) {
            if self.model.org_shadow.slot_is_none(true) {
                self.maybe_spawn_expand_proposal(cur_step);
            }
            if self.model.cfg.enable_org_shadow && self.model.org_shadow.slot_is_none(false) {
                self.maybe_spawn_contract_proposal(cur_step);
            }
        }
    }

    fn build_proposal(&self, added: Vec<u64>, dropped: Vec<u64>) -> OrgProposal {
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

        let old_means = self.unit_means_for(&self.model.ext_active_ids);
        let wo_means = self.unit_means_for(&ext_wo_drop);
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

        let build_r_head = |a: usize, h: &LinRls| -> LinRls {
            if is_pure_drop {
                return h.contract_schur(&self.model.ext_active_ids, &old_means, &cand_ext);
            }
            let base = if has_ext_drop {
                h.contract_schur(&self.model.ext_active_ids, &old_means, &ext_wo_drop)
            } else {
                h.clone()
            };
            let zero_qp = vec![0.0; 1 + ext_wo_drop.len()];
            let warm_slice: Vec<(u64, f64, &[f64])> = warm_r_add
                .iter()
                .filter_map(|(id, w)| w.get(a).map(|&wa| (*id, wa, zero_qp.as_slice())))
                .collect();
            let mut nh = base.rebuild_preserving(&ext_wo_drop, &wo_means, &cand_ext, &warm_slice);
            nh.copy_intercept_cov_from(&base);
            nh
        };
        let build_o_head = |h: &LinRls| -> LinRls {
            if is_pure_drop {
                return h.contract_schur(&self.model.ext_active_ids, &old_means, &cand_ext);
            }
            let base = if has_ext_drop {
                h.contract_schur(&self.model.ext_active_ids, &old_means, &ext_wo_drop)
            } else {
                h.clone()
            };
            let mut nh = base.rebuild_preserving(&ext_wo_drop, &wo_means, &cand_ext, &[]);
            nh.copy_intercept_cov_from(&base);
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
                .map(|row| row.iter().map(&build_o_head).collect())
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
        OrgProposal {
            added,
            dropped,
            cand_ext,
            r_heads,
            obs_heads,
            util_r_stat: BlockStat::new(),
            util_obs_stats: vec![BlockStat::new(); obs_dim],
            loo_r_stats: vec![BlockStat::new(); n_add],
            loo_obs_stats: vec![vec![BlockStat::new(); obs_dim]; n_add],
            act_stat: TwoArmStat::new(),
            n_act: vec![0; act_dim],
            exc_steps: 0,
            age: 0,
        }
    }

    fn maybe_spawn_swap_proposal(&mut self, cur_step: u64) {
        let act_ipw = self.model.cfg.enable_action_value && self.model.has_seen_ipw;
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
                let util = u.stat.gain_mean().max(obs_best) + u.act_stat.total_gain().max(0.0);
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
        let mut err_scales = vec![self.model.r_var_ema.max(1e-4)];
        if self.model.cfg.predict_obs {
            for &v in &self.model.obs_var_ema {
                err_scales.push(v.max(1e-4));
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
                    score = score.max(ss / scale.max(1e-12));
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
                if awake_dorm
                    || !self
                        .model
                        .org_shadow
                        .is_on_cooldown(&[cid], &[vid], cur_step)
                {
                    let prop = self.build_proposal(vec![cid], vec![vid]);
                    self.model.org_shadow.set_slot(true, Some(prop));
                    return;
                }
            }
        }
    }

    fn maybe_spawn_expand_proposal(&mut self, cur_step: u64) {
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

        let mut best_pair: Option<(Vec<u64>, f64)> = None;
        for i in 0..cands.len() {
            for j in (i + 1)..cands.len() {
                let p = if cands[i] < cands[j] {
                    vec![cands[i], cands[j]]
                } else {
                    vec![cands[j], cands[i]]
                };
                if self.model.org_shadow.is_on_cooldown(&p, &[], cur_step) {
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
            self.model.org_shadow.set_slot(true, Some(prop));
        }
    }

    fn maybe_spawn_contract_proposal(&mut self, cur_step: u64) {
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
                    if self.model.org_shadow.is_on_cooldown(&[], &p, cur_step) {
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
            drop_ids = self
                .model
                .org_shadow
                .next_round_robin_drop(&non_fixed, cur_step);
        }
        if let Some(dids) = drop_ids {
            let prop = self.build_proposal(Vec::new(), dids);
            self.model.org_shadow.set_slot(false, Some(prop));
        }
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
        let r0_origin_before = ag.query_reward(0);
        let mut ckpt_clone: Option<UnifiedDynAgent> = None;
        for t in 0..2_048usize {
            let target = if z_true >= 0.5 { o[0] } else { -o[0] };
            if t % 64 == 63 {
                reg = 1.0 - reg;
            }
            let zo = if (t % 7) == 0 { 1.0 - reg } else { reg };
            z_true = 0.875 * z_true + 0.125 * zo;
            o = [rng_sign(&mut rng), zo];
            ag.step_transition_with_policy(1, None, target, &o, false, true);
            if let Some(c) = ckpt_clone.as_mut() {
                c.step_transition_with_policy(1, None, target, &o, false, true);
            }
            if t == 256 {
                let pre = save_bytes(&ag).unwrap();
                let mut rv = ag.start_rollout();
                let _ = rv.step(0);
                let _ = rv.step(1);
                assert_eq!(pre, save_bytes(&ag).unwrap());
                ckpt_clone = Some(load_bytes(&pre).unwrap());
            }
        }
        assert!(ag.stats().org_add_commits >= 1);
        assert_eq!(
            save_bytes(&ag).unwrap(),
            save_bytes(ckpt_clone.as_ref().unwrap()).unwrap()
        );
        assert_eq!(ag.query_reward(0).to_bits(), r0_origin_before.to_bits());
    }

    #[test]
    fn org_shadow_drop_preserves_absent_channel_and_prunes_wn_duplicates() {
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
        for t in 0..1_200 {
            let a = t & 1;
            let r = if (t & 2) == 0 { 0.0 } else { 1.0 };
            let o2 = [0.0, rng_sign(&mut rng)];
            ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o2, false, true);
        }
        assert_eq!(ag.stats().org_drop_commits, 0);
    }

    #[test]
    fn org_shadow_next_obs_scale_expand_does_not_leak_into_reward_credit() {
        for seed in 13710u64..13726 {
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
                    .expand
                    .as_ref()
                    .is_some_and(|p| p.cand_ext.contains(&u_s) && p.n_act[1] >= SHADOW_WARMUP)
                {
                    let mut b_small = ag.clone();
                    let mut b_big = ag.clone();
                    b_small.step_transition_with_policy(1, None, target, &[0.25, zo], false, true);
                    b_big.step_transition_with_policy(1, None, target, &[8.0, zo], false, true);
                    assert_eq!(b_small.model.obs_scale[0], 1.0);
                    assert_eq!(b_big.model.obs_scale[0], 8.0);
                    let ps = b_small.model.org_shadow.expand.as_ref().unwrap();
                    let pb = b_big.model.org_shadow.expand.as_ref().unwrap();
                    assert_eq!(
                        ps.util_r_stat.gain_mean().to_bits(),
                        pb.util_r_stat.gain_mean().to_bits()
                    );
                    assert_eq!(
                        ps.loo_r_stats[0].gain_mean().to_bits(),
                        pb.loo_r_stats[0].gain_mean().to_bits()
                    );
                    let cp_s = pb.cand_ext.iter().position(|&id| id == u_s).unwrap();
                    let ws = ps.r_heads[1].weight(1 + cp_s);
                    let wb = pb.r_heads[1].weight(1 + cp_s);
                    assert!((wb - ws * 8.0).abs() <= 1e-9 * (1.0 + wb.abs()));
                    checked_add = true;
                    break;
                }
                o = [rng_sign(&mut rng), zo];
                ag.step_transition_with_policy(1, None, target, &o, false, true);
            }
            assert!(checked_add, "seed={seed}: expand obs-scale check vacuous");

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
                    .contract
                    .as_ref()
                    .is_some_and(|p| p.dropped.contains(&du0) && p.n_act[a] >= SHADOW_WARMUP)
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
                    let ps = ds.model.org_shadow.contract.as_ref().unwrap();
                    let pb = db.model.org_shadow.contract.as_ref().unwrap();
                    assert_eq!(ps.exc_steps, pb.exc_steps);
                    assert_eq!(
                        ps.util_r_stat.gain_mean().to_bits(),
                        pb.util_r_stat.gain_mean().to_bits()
                    );
                    checked_drop = true;
                    break;
                }
                dobs = [0.25 * rng_sign(&mut drng), rng_sign(&mut drng)];
                dag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &dobs, false, true);
            }
            assert!(
                checked_drop,
                "seed={seed}: contract obs-scale check vacuous"
            );
        }
    }

    #[test]
    fn org_shadow_drop_terminal_does_not_wipe_historical_obs_credit() {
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
                let near_decision = ag.model.org_shadow.contract.as_ref().is_some_and(|p| {
                    p.dropped.contains(&u0)
                        && (p.util_r_stat.blocks() >= 3
                            || p.util_obs_stats.iter().any(|s| s.blocks() >= 3))
                });
                if near_decision {
                    let mut b_cont = ag.clone();
                    b_cont.step_transition_with_policy(a, None, r, &next_o, false, true);
                    if b_cont.model.org_shadow.contract.is_none() {
                        let mut b_term = ag.clone();
                        b_term.step_transition_with_policy(a, None, r, &next_o, true, true);
                        assert_eq!(b_cont.stats().org_drop_commits, 0);
                        assert_eq!(b_term.stats().org_drop_commits, 0);
                        assert!(b_term.units().iter().any(|u| u.id == u0 && u.ext_grounded));
                        checked = true;
                        break;
                    }
                }
                x = nx;
                ag.step_transition_with_policy(a, None, r, &next_o, false, true);
            }
            assert!(checked, "seed={seed}: terminal contract check vacuous");
        }
    }

    #[test]
    fn unified_org_proposal_swap_preserves_unexecuted_action_origin_and_rejects_clones() {
        // 1. Full-cap (`cap=1`) swap via unified `OrgProposal` (even with `enable_org_shadow = false`)
        //    upgrades weak -> strong while keeping unexecuted action 0 fixed-origin bit-exact!
        let mut cfg = UnifiedDynConfig::new(2, 2, 13801);
        cfg.substeps = 1;
        cfg.max_units = 4;
        cfg.max_active_units = 1;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        cfg.enable_org_shadow = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u_weak = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut rng = 13801u64 * 1009 + 7;
        let mut o = [rng_sign(&mut rng), rng_sign(&mut rng)];
        ag.step_observe(&o, None);
        for _ in 0..600 {
            let r = 0.5 + 0.5 * o[0];
            o = [rng_sign(&mut rng), rng_sign(&mut rng)];
            ag.step_transition_with_policy(1, None, r, &o, false, true);
        }
        assert!(ag.units().iter().any(|u| u.id == u_weak && u.ext_grounded));
        let u_strong = ag.add_unit(
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let r0_before = ag.query_reward(0);
        for _ in 0..1_200 {
            let r = 0.5 + 0.15 * o[0] + 0.35 * o[1];
            o = [rng_sign(&mut rng), rng_sign(&mut rng)];
            ag.step_transition_with_policy(1, None, r, &o, false, true);
        }
        assert!(ag.stats().swaps_total >= 1, "expected full-basis swap");
        assert!(
            ag.units()
                .iter()
                .any(|u| u.id == u_strong && u.ext_grounded),
            "strong candidate did not activate"
        );
        assert_eq!(
            ag.query_reward(0).to_bits(),
            r0_before.to_bits(),
            "full-basis swap drifted unexecuted action 0 fixed origin"
        );

        // 2. Collinear clone candidate at full cap must NEVER swap (`swaps_total == 0`).
        let mut ccfg = UnifiedDynConfig::new(2, 2, 13802);
        ccfg.substeps = 1;
        ccfg.max_units = 4;
        ccfg.max_active_units = 1;
        ccfg.enable_evolution = false;
        ccfg.enable_gating = false;
        ccfg.enable_org_shadow = false;
        let mut cag = UnifiedDynAgent::new(ccfg);
        let u0 = cag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut crng = 13802u64 * 1009 + 7;
        let mut co = [rng_sign(&mut crng), rng_sign(&mut crng)];
        cag.step_observe(&co, None);
        for t in 0..600 {
            let a = t & 1;
            let u = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.5 * u * co[0];
            co = [rng_sign(&mut crng), rng_sign(&mut crng)];
            cag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &co, false, true);
        }
        assert!(cag.units().iter().any(|u| u.id == u0 && u.ext_grounded));
        let _u_clone = cag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        for t in 0..1_200 {
            let a = t & 1;
            let u = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.5 * u * co[0];
            co = [rng_sign(&mut crng), rng_sign(&mut crng)];
            cag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &co, false, true);
        }
        assert_eq!(cag.stats().swaps_total, 0, "collinear clone swapped!");
    }
}
