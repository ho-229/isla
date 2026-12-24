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

mod spawn;
#[cfg(test)]
mod tests;

use serde::{Deserialize, Serialize};

use super::evo::{ExtCommitParityOpts, ExtReadoutInstall};
use super::readout::RewardReadout;
use super::{
    ACTIVATE_EVAL_BLOCKS, ACTIVATE_MIN_GAIN, ACTIVATE_T_STAT, CANON_VAR, MIN_JOIN_BLOCKS,
    MIN_JOIN_EFF, MIN_SWAP_BLOCKS, MIN_SWAP_EFF, MIN_X_VAR, UnifiedDynAgent, disagreement_arms,
    greedy_argmax, pair_positivity,
};
use crate::dynamics::unified_nom::{HIST_LEN, HistFrame, lookup_state};
use crate::dynamics::unified_stats::{
    BlockStat, ExtTransitionSource, HeadPerturbationAudit, IPW_MIN_PROB, LinRls, OrgCommitAudit,
    OrgCommitKind, TwoArmStat, cornish_fisher_t,
};

const SHADOW_MAX_AGE: u64 = 1024;
const SHADOW_COOLDOWN: u64 = 384;
const SWAP_COOLDOWN: u64 = 96;
const SHADOW_WARMUP: u64 = 16;
const MAX_SWAP_SLOTS: usize = 2;
const MAX_SINGLE_EXPAND_SLOTS: usize = 3;
/// Minimum fresh post-rebase verification horizon (`2` blocks = `64` steps) on the new `S_1`
/// before an orthogonally carried-over expansion proposal may commit.
const REBASE_MIN_VERIFY_STEPS: u64 = 64;
/// Maximum allowed empirical multiple `R^2(aid | S_1)` for orthogonal proposal carryover.
const MAX_CARRYOVER_R2: f64 = 0.16;
pub(self) const SWAP_PERP_VAR_RATIO: f64 = 1e-3;
/// Per-action excited post-warmup sample scale for directional identification (`2` statistical blocks).
const ID_STEPS_PER_ACT: f64 = 64.0;
/// Contraction FWER critical z (calibrating `<= cap` active units vs `O(N^2)` pool pairs).
const DROP_T_STAT: f64 = 2.8;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct OrgProposal {
    added: Vec<u64>,
    dropped: Vec<u64>,
    #[serde(default)]
    old_ext: Vec<u64>,
    cand_ext: Vec<u64>,
    r_readout: RewardReadout,
    obs_heads: Vec<Vec<LinRls>>,
    util_r_stat: BlockStat,
    util_obs_stats: Vec<BlockStat>,
    loo_r_stats: Vec<BlockStat>,
    loo_obs_stats: Vec<Vec<BlockStat>>,
    act_stat: TwoArmStat,
    n_act: Vec<u64>,
    #[serde(default)]
    n_act_obs: Vec<u64>,
    /// Proposal-local observed Gram matrices `G_loc(a, target)` on the old basis `old_ext`,
    /// accumulated ONLY on transitions where that target is actually visible (exact `GL(d)`-
    /// invariant conditional functional exposure `I_t = w_D^T G_{D|K,t} w_D`).
    #[serde(default)]
    g_loc_r: Vec<Vec<f64>>,
    #[serde(default)]
    g_loc_r_n: Vec<u64>,
    #[serde(default)]
    g_loc_obs: Vec<Vec<f64>>,
    #[serde(default)]
    g_loc_obs_n: Vec<u64>,
    /// Joint empirical second-moment matrix over `[1, old_ext, added]` (matching `LinRls::update_cov`
    /// EMA weighting) for exact full-function perturbation auditing (`D_deploy_full`) on swaps/expansions.
    #[serde(default)]
    cov_union_r: Vec<Vec<f64>>,
    #[serde(default)]
    cov_union_r_n: Vec<u64>,
    #[serde(default)]
    cov_union_obs: Vec<Vec<f64>>,
    #[serde(default)]
    cov_union_obs_n: Vec<u64>,
    /// Per-(action, target) bounded effective identification samples (`<= 1.0` per step).
    #[serde(default)]
    id_r: Vec<f64>,
    #[serde(default)]
    id_obs: Vec<Vec<f64>>,
    #[serde(default)]
    last_id_progress_age: u64,
    #[serde(default)]
    ipw_valid_steps: u64,
    #[serde(default)]
    min_commit_age: u64,
    exc_steps: u64,
    age: u64,
}

fn update_local_gram(g: &mut Vec<f64>, n: &mut u64, phi: &[f64]) {
    let d = phi.len();
    if g.len() != d * d {
        *g = vec![0.0; d * d];
        *n = 0;
    }
    *n += 1;
    let eta = (1.0 / (*n as f64)).max(0.10);
    let keep = 1.0 - eta;
    for i in 0..d {
        let row = i * d;
        let exi = eta * phi[i];
        for j in i..d {
            let v = keep * g[row + j] + exi * phi[j];
            g[row + j] = v;
            g[j * d + i] = v;
        }
    }
}

/// Exact `LinRls::update_cov`-matched running second-moment update for joint union basis `S U A`.
fn update_union_cov(cov: &mut Vec<f64>, n: &mut u64, phi: &[f64]) {
    let d = phi.len();
    if cov.len() != d * d {
        *cov = vec![0.0; d * d];
        *n = 0;
    }
    *n += 1;
    let eta = (1.0 / (*n as f64)).max(0.002);
    let keep = 1.0 - eta;
    for i in 0..d {
        let row = i * d;
        let exi = eta * phi[i];
        for j in i..d {
            let v = keep * cov[row + j] + exi * phi[j];
            cov[row + j] = v;
            cov[j * d + i] = v;
        }
    }
}

fn rescale_gram_col(g: &mut [f64], d: usize, col: usize, inv_f: f64) {
    if g.len() != d * d || col >= d {
        return;
    }
    for j in 0..d {
        g[col * d + j] *= inv_f;
    }
    for i in 0..d {
        g[i * d + col] *= inv_f;
    }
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
            self.r_readout.scale_column(col, factor);
            for row in &mut self.obs_heads {
                for h in row {
                    h.scale_column(col, factor);
                }
            }
        }
        if let Some(op) = self.old_ext.iter().position(|&id| id == uid)
            && factor.is_finite()
            && factor > 0.0
        {
            let d = 1 + self.old_ext.len();
            let col = 1 + op;
            let inv_f = 1.0 / factor;
            for g in &mut self.g_loc_r {
                rescale_gram_col(g, d, col, inv_f);
            }
            for g in &mut self.g_loc_obs {
                rescale_gram_col(g, d, col, inv_f);
            }
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(super) struct OrgShadowState {
    expand: Option<OrgProposal>,
    #[serde(default)]
    expand_alts: Vec<OrgProposal>,
    contract: Option<OrgProposal>,
    recent: Vec<(Vec<u64>, Vec<u64>, u64)>,
    drop_cursor: usize,
    pub(super) org_add_commits: u64,
    pub(super) org_drop_commits: u64,
    #[serde(default)]
    pub(super) capacity_displacements_total: u64,
    #[serde(default)]
    pub(super) epistemic_contractions_total: u64,
    #[serde(default)]
    pub(super) risk_overcome_contractions_total: u64,
    #[serde(default)]
    pub(super) last_commit: Option<OrgCommitAudit>,
}

impl OrgShadowState {
    #[inline]
    pub(super) fn has_active_proposal(&self) -> bool {
        self.expand.is_some() || !self.expand_alts.is_empty() || self.contract.is_some()
    }

    pub(super) fn shadow_origin_audit(&self, live: &RewardReadout) -> Option<(bool, f64)> {
        let mut any = false;
        let mut all_bit_eq = true;
        let mut max_d = 0.0f64;
        for prop in self
            .expand
            .iter()
            .chain(self.expand_alts.iter())
            .chain(self.contract.iter())
        {
            any = true;
            let (beq, md) = prop.r_readout.unexecuted_origin_audit(live, &prop.n_act);
            all_bit_eq &= beq;
            max_d = max_d.max(md);
        }
        any.then_some((all_bit_eq, max_d))
    }

    /// Exact linear covariant column rescaling for shadow heads when `obs_scale[d]` expands.
    pub(super) fn rescale_unit_column(&mut self, uid: u64, factor: f64) {
        if let Some(prop) = self.expand.as_mut() {
            prop.rescale_unit_column(uid, factor);
        }
        for prop in &mut self.expand_alts {
            prop.rescale_unit_column(uid, factor);
        }
        if let Some(prop) = self.contract.as_mut() {
            prop.rescale_unit_column(uid, factor);
        }
    }
}

pub(super) struct OrgDecision(OrgDecisionInner);

enum OrgDecisionInner {
    None,
    Commit {
        prop: OrgProposal,
        install_r: bool,
        act_proven: bool,
        obs_passed: Vec<bool>,
        audit: OrgCommitAudit,
    },
}

enum PropVerdict {
    Support {
        install_r: bool,
        act_proven: bool,
        obs_passed: Vec<bool>,
        audit: OrgCommitAudit,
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

struct DeployedDropEval {
    r_risk: f64,
    r_unid_raw_mse: f64,
    obs_risk: Vec<f64>,
    schur_opt_r: f64,
    deployed_pert_old_r: f64,
    deployed_pert_full_r: f64,
    action_pert_r: Vec<(f64, f64, f64)>,
    schur_opt_obs: f64,
    deployed_pert_old_obs: f64,
    deployed_pert_full_obs: f64,
}

impl UnifiedDynAgent {
    /// Unified parsimony price per active dimension change: Option B baseline (`1 * ACTIVATE_MIN_GAIN`)
    /// eliminates inverted join-drop hysteresis; Option A paired control (`2 * ACTIVATE_MIN_GAIN`)
    /// is selectable via `ProbeOverrides::double_contract_eps`.
    #[inline]
    fn org_eps_dim(&self) -> f64 {
        if self.model.cfg.probes.double_contract_eps {
            2.0 * ACTIVATE_MIN_GAIN
        } else {
            ACTIVATE_MIN_GAIN
        }
    }

    /// Concrete reward readout that WILL be deployed if `prop` commits on step `exec_act`.
    /// Single source of truth shared identically by risk evaluation, exposure evaluation,
    /// audit previews, and commit!
    fn planned_deploy_r_readout(
        &self,
        prop: &OrgProposal,
        install_r: bool,
        exec_act: Option<usize>,
    ) -> RewardReadout {
        self.model.r_core.plan_deploy_proposal(
            &prop.r_readout,
            &prop.n_act,
            prop.warmup(),
            &self.model.ext_active_ids,
            &prop.dropped,
            &prop.cand_ext,
            install_r,
            exec_act,
        )
    }

    /// Concrete observation head that WILL be deployed for `(a, d)` if `prop` commits on `exec_act`.
    fn planned_deploy_obs_head(
        &self,
        prop: &OrgProposal,
        a: usize,
        d: usize,
        passed_d: bool,
        exec_act: Option<usize>,
    ) -> LinRls {
        let obs_n_a = prop.n_act_obs.get(a).copied().unwrap_or(0);
        if passed_d
            && obs_n_a >= prop.warmup()
            && a < prop.obs_heads.len()
            && d < prop.obs_heads[a].len()
        {
            let mut h = prop.obs_heads[a][d].clone();
            if exec_act != Some(a) {
                h.set_weight(0, self.model.obs_core[a][d].weight(0));
            }
            return h;
        }
        let ext_wo_drop: Vec<u64> = self
            .model
            .ext_active_ids
            .iter()
            .copied()
            .filter(|id| !prop.dropped.contains(id))
            .collect();
        let base = if ext_wo_drop.len() < self.model.ext_active_ids.len() {
            self.model.obs_core[a][d]
                .contract_preserving_origin(&self.model.ext_active_ids, &ext_wo_drop)
        } else {
            self.model.obs_core[a][d].clone()
        };
        if prop.added.is_empty() {
            base
        } else {
            let zero_means = vec![0.0; ext_wo_drop.len()];
            let mut nh = base.rebuild_preserving(&ext_wo_drop, &zero_means, &prop.cand_ext, &[]);
            nh.copy_intercept_cov_from(&base);
            nh
        }
    }

    /// Strictly read-only preview of `(schur_opt, deployed_pert_old, extra_deploy_penalty)` for
    /// every reward and observation head if `dropped_ids` were contracted under fixed-origin
    /// deployment (restricted to old basis `S`; equals full perturbation since no columns are added).
    pub fn preview_org_drop_perturbation(&self, dropped_ids: &[u64]) -> Vec<HeadPerturbationAudit> {
        let ext_wo_drop: Vec<u64> = self
            .model
            .ext_active_ids
            .iter()
            .copied()
            .filter(|id| !dropped_ids.contains(id))
            .collect();
        if ext_wo_drop.len() == self.model.ext_active_ids.len() {
            return Vec::new();
        }
        let dep_r = self
            .model
            .r_core
            .contract_preserving_origin(&self.model.ext_active_ids, &ext_wo_drop);
        let mut out = Vec::new();
        for a in 0..self.model.r_core.act_dim() {
            let (d_opt, d_dep, _) = self.model.r_core.action_drop_perturbation_decomp(
                a,
                &self.model.ext_active_ids,
                dropped_ids,
                &ext_wo_drop,
                &dep_r,
                None,
            );
            out.push(HeadPerturbationAudit {
                action: a,
                obs_channel: None,
                schur_opt: d_opt,
                deployed_pert_old: d_dep,
                extra_deploy_penalty: (d_dep - d_opt).max(0.0),
            });
        }
        if self.model.cfg.predict_obs {
            for (a, row) in self.model.obs_core.iter().enumerate() {
                for (d, h) in row.iter().enumerate() {
                    let dep =
                        h.contract_preserving_origin(&self.model.ext_active_ids, &ext_wo_drop);
                    let (d_opt, d_dep, _) = h.drop_perturbation_decomp(
                        &self.model.ext_active_ids,
                        dropped_ids,
                        &ext_wo_drop,
                        &dep,
                        None,
                    );
                    out.push(HeadPerturbationAudit {
                        action: a,
                        obs_channel: Some(d),
                        schur_opt: d_opt,
                        deployed_pert_old: d_dep,
                        extra_deploy_penalty: (d_dep - d_opt).max(0.0),
                    });
                }
            }
        }
        out
    }

    fn proposal_struct_valid(&self, prop: &OrgProposal) -> bool {
        let ext = &self.model.ext_active_ids;
        let dropped_in_ext = prop.dropped.iter().filter(|id| ext.contains(id)).count();
        prop.r_readout.act_dim() == self.model.cfg.act_dim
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
        s_obs_res_hist: &[Option<f64>],
        valid_probs: Option<&[f64]>,
        b_state_bg: f64,
    ) {
        let act_dim = self.model.cfg.act_dim;
        let obs_dim = self.model.cfg.obs_dim;
        let phi_cand = self.model.features_for(&prop.cand_ext, states_before);
        let has_drop = !prop.dropped.is_empty();
        let is_pure_drop = has_drop && prop.added.is_empty();

        if prop.n_act_obs.len() != act_dim {
            prop.n_act_obs.resize(act_dim, 0);
        }
        if prop.id_r.len() != act_dim {
            prop.id_r.resize(act_dim, 0.0);
        }
        if prop.id_obs.len() != act_dim {
            prop.id_obs = vec![vec![0.0; obs_dim]; act_dim];
        }

        // Exact `GL(d)`-invariant & target-visibility-separated conditional exposure `I_t(a, k)`:
        // reward uses `g_loc_r[act]` (always visible on learn steps); observation channels use
        // `g_loc_obs[act]` (updated ONLY when `pred_obs_on`, i.e., non-terminal visible `next_obs`).
        let mut r_drop_exc = true;
        let mut obs_drop_exc = vec![true; obs_dim];
        if has_drop {
            if prop.old_ext != self.model.ext_active_ids {
                prop.old_ext = self.model.ext_active_ids.clone();
            }
            let phi_old = self
                .model
                .features_for(&self.model.ext_active_ids, states_before);
            let old_d = phi_old.len();
            if prop.g_loc_r.len() != act_dim || prop.g_loc_r_n.len() != act_dim {
                prop.g_loc_r = vec![vec![0.0; old_d * old_d]; act_dim];
                prop.g_loc_r_n = vec![0; act_dim];
            }
            update_local_gram(&mut prop.g_loc_r[act], &mut prop.g_loc_r_n[act], &phi_old);
            let dep_r = self.planned_deploy_r_readout(prop, true, Some(act));
            let (r_credit, r_exc) = self.model.r_core.action_drop_functional_exposure(
                act,
                &self.model.ext_active_ids,
                &prop.dropped,
                &prop.cand_ext,
                &dep_r,
                &prop.g_loc_r[act],
                &phi_old,
            );
            r_drop_exc = r_exc;
            if prop.n_act[act] >= prop.warmup() && r_credit > 0.0 {
                prop.id_r[act] += r_credit;
            }
            if r_credit > 1e-3
                && prop.id_r[act] <= ID_STEPS_PER_ACT
                && s_r_pre.is_some_and(|sr| {
                    self.model.r_core.action_drop_deployed_risk(
                        act,
                        &self.model.ext_active_ids,
                        &prop.dropped,
                        &prop.cand_ext,
                        &dep_r,
                        sr,
                    ) > 1e-6
                })
            {
                prop.last_id_progress_age = prop.age + 1;
            }

            if pred_obs_on && act < self.model.obs_core.len() {
                if prop.g_loc_obs.len() != act_dim || prop.g_loc_obs_n.len() != act_dim {
                    prop.g_loc_obs = vec![vec![0.0; old_d * old_d]; act_dim];
                    prop.g_loc_obs_n = vec![0; act_dim];
                }
                update_local_gram(
                    &mut prop.g_loc_obs[act],
                    &mut prop.g_loc_obs_n[act],
                    &phi_old,
                );
                for (d, exc_d) in obs_drop_exc.iter_mut().enumerate().take(obs_dim) {
                    let dep_o = self.planned_deploy_obs_head(prop, act, d, true, Some(act));
                    let (o_credit, o_exc) = self.model.obs_core[act][d].drop_functional_exposure(
                        &self.model.ext_active_ids,
                        &prop.dropped,
                        &prop.cand_ext,
                        &dep_o,
                        &prop.g_loc_obs[act],
                        &phi_old,
                    );
                    *exc_d = o_exc;
                    if prop.n_act_obs[act] >= prop.warmup() && o_credit > 0.0 {
                        prop.id_obs[act][d] += o_credit;
                    }
                    if o_credit > 1e-3
                        && prop.id_obs[act][d] <= ID_STEPS_PER_ACT
                        && s_obs_res_hist
                            .get(d)
                            .copied()
                            .flatten()
                            .is_some_and(|s_res| {
                                self.model.obs_core[act][d].drop_deployed_risk(
                                    &self.model.ext_active_ids,
                                    &prop.dropped,
                                    &prop.cand_ext,
                                    &dep_o,
                                    s_res,
                                ) > 1e-6
                            })
                    {
                        prop.last_id_progress_age = prop.age + 1;
                    }
                }
            }
        }

        if !prop.added.is_empty() {
            let mut phi_union = self
                .model
                .features_for(&self.model.ext_active_ids, states_before);
            for &aid in &prop.added {
                phi_union.push(lookup_state(states_before, aid));
            }
            let du = phi_union.len();
            if prop.cov_union_r.len() != act_dim || prop.cov_union_r_n.len() != act_dim {
                prop.cov_union_r = vec![vec![0.0; du * du]; act_dim];
                prop.cov_union_r_n = vec![0; act_dim];
            }
            update_union_cov(
                &mut prop.cov_union_r[act],
                &mut prop.cov_union_r_n[act],
                &phi_union,
            );
            if pred_obs_on && act < self.model.obs_core.len() {
                if prop.cov_union_obs.len() != act_dim || prop.cov_union_obs_n.len() != act_dim {
                    prop.cov_union_obs = vec![vec![0.0; du * du]; act_dim];
                    prop.cov_union_obs_n = vec![0; act_dim];
                }
                update_union_cov(
                    &mut prop.cov_union_obs[act],
                    &mut prop.cov_union_obs_n[act],
                    &phi_union,
                );
            }
        }

        let excited_r = !is_pure_drop || r_drop_exc;
        if excited_r {
            prop.exc_steps += 1;
        }
        let ready_r = excited_r && prop.n_act[act] >= prop.warmup();
        let pen = self.org_eps_dim() * (prop.delta_dim() as f64);

        let r_cand = prop.r_readout.predict(&phi_cand, act);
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
            prop.util_r_stat.observe(dl_r - pen, ready_r);
            for (k, &(pk, dx)) in added_info.iter().enumerate() {
                let zk = prop.r_readout.action_col_weight(1 + pk, act) * dx;
                let e_wo = e_cand + zk;
                let gl = (CANON_VAR * (e_wo * e_wo - e_cand * e_cand) / sr).clamp(-1.0, 1.0);
                prop.loo_r_stats[k].observe(gl, ready_r);
            }
        }
        if pred_obs_on && prop.obs_heads.len() == act_dim {
            let obs_warm = prop.n_act_obs[act] >= prop.warmup();
            for d in 0..obs_dim {
                if let Some(s_res) = s_obs_res_pre[d] {
                    let ready_o = obs_warm && (!is_pure_drop || obs_drop_exc[d]);
                    let o_cand = prop.obs_heads[act][d].predict(&phi_cand);
                    let eo_cand = next_obs[d] - o_cand;
                    let dl_o = (CANON_VAR * (err_obs_inc[d] * err_obs_inc[d] - eo_cand * eo_cand)
                        / s_res)
                        .clamp(-1.0, 1.0);
                    prop.util_obs_stats[d].observe(dl_o - pen, ready_o);
                    for (k, &(pk, dx)) in added_info.iter().enumerate() {
                        let zk = prop.obs_heads[act][d].weight(1 + pk) * dx;
                        let e_wo = eo_cand + zk;
                        let gl = (CANON_VAR * (e_wo * e_wo - eo_cand * eo_cand) / s_res)
                            .clamp(-1.0, 1.0);
                        prop.loo_obs_stats[k][d].observe(gl, ready_o);
                    }
                }
            }
        }
        if let Some(ps) = valid_probs {
            let q_cand: Vec<f64> = (0..act_dim)
                .map(|a| prop.r_readout.predict(&phi_cand, a))
                .collect();
            let pi_cand = greedy_argmax(&q_cand);
            let pair_pos = pair_positivity(pi_cand, pi_full, ps);
            let has_ipw_pos = if pi_cand != pi_full {
                pair_pos
            } else {
                ps.len() == act_dim && ps.iter().all(|&p| p >= IPW_MIN_PROB)
            };
            if ready_r && has_ipw_pos {
                prop.ipw_valid_steps += 1;
            }
            if pair_pos {
                // ALWAYS oriented `S' - S` so positive = S' beats S, negative = S beats S'!
                let (dw, which) = disagreement_arms(pi_cand, pi_full, act, act_dim);
                prop.act_stat
                    .observe(dw, which, 1.0 / ps[act], reward - b_state_bg, ready_r);
            }
        }
    }

    /// Compute exact per-target unidentified ACTUAL deployed functional destruction risk
    /// (restricted to old basis `S` on untested actions) AND full-function perturbation over `S U S'`
    /// for the concrete heads that WILL be deployed under `(install_r, obs_passed)`.
    /// `r_unid_raw_mse` is the unclamped raw reward-unit weighted old-basis deployed MSE perturbation
    /// `(1/A) sum_a w_unid[a] * shrink[a] * D_deploy_old[a]`, ensuring exact `r -> c*r` scale-invariant
    /// `act_pass` risk pricing (`sqrt(r_unid_raw_mse)`) without `[0, 1]` clamping distortion!
    #[allow(clippy::too_many_arguments)]
    fn deployed_drop_risk_and_audit(
        &self,
        prop: &OrgProposal,
        s_r_pre: Option<f64>,
        s_obs_res_hist: &[Option<f64>],
        has_obs_heads: bool,
        install_r: bool,
        obs_install: &[bool],
        exec_act: Option<usize>,
    ) -> DeployedDropEval {
        let act_dim = self.model.cfg.act_dim;
        let obs_dim = self.model.cfg.obs_dim;
        let mut obs_risk = vec![0.0; obs_dim];
        let mut action_pert_r = Vec::with_capacity(act_dim);
        if act_dim == 0 || (prop.dropped.is_empty() && prop.added.is_empty()) {
            return DeployedDropEval {
                r_risk: 0.0,
                r_unid_raw_mse: 0.0,
                obs_risk,
                schur_opt_r: 0.0,
                deployed_pert_old_r: 0.0,
                deployed_pert_full_r: 0.0,
                action_pert_r,
                schur_opt_obs: 0.0,
                deployed_pert_old_obs: 0.0,
                deployed_pert_full_obs: 0.0,
            };
        }
        let inv_a = 1.0 / (act_dim as f64);
        let has_drop = !prop.dropped.is_empty();
        let mut r_risk = 0.0;
        let mut r_unid_raw_mse = 0.0;
        let mut schur_opt_r = 0.0;
        let mut deployed_pert_old_r = 0.0;
        let mut deployed_pert_full_r = 0.0;
        let mut schur_opt_obs = 0.0;
        let mut deployed_pert_old_obs = 0.0;
        let mut deployed_pert_full_obs = 0.0;
        let dep_r = self.planned_deploy_r_readout(prop, install_r, exec_act);
        for a in 0..act_dim {
            let (opt_r, dep_old_r, shrink_r) = if has_drop {
                self.model.r_core.action_drop_perturbation_decomp(
                    a,
                    &self.model.ext_active_ids,
                    &prop.dropped,
                    &prop.cand_ext,
                    &dep_r,
                    s_r_pre,
                )
            } else {
                (0.0, 0.0, 0.0)
            };
            let cov_ur = prop.cov_union_r.get(a).map_or(&[][..], Vec::as_slice);
            let cov_ur_n = prop.cov_union_r_n.get(a).copied().unwrap_or(0);
            let dep_full_r = self.model.r_core.action_full_function_perturbation(
                a,
                &self.model.ext_active_ids,
                &prop.added,
                &prop.cand_ext,
                &dep_r,
                cov_ur,
                cov_ur_n,
                dep_old_r,
            );
            schur_opt_r += inv_a * opt_r;
            deployed_pert_old_r += inv_a * dep_old_r;
            deployed_pert_full_r += inv_a * dep_full_r;
            action_pert_r.push((opt_r, dep_old_r, dep_full_r));
            if has_drop && let Some(sr) = s_r_pre.filter(|&v| v.is_finite() && v > 1e-16) {
                let id_a = prop.id_r.get(a).copied().unwrap_or(0.0);
                let w_unid = (1.0 - id_a / ID_STEPS_PER_ACT).clamp(0.0, 1.0);
                if w_unid > 0.0 && shrink_r > 0.0 && dep_old_r > 0.0 {
                    r_unid_raw_mse += inv_a * w_unid * shrink_r * dep_old_r;
                    r_risk += inv_a * w_unid * (0.25 * shrink_r * dep_old_r / sr).clamp(0.0, 1.0);
                }
            }
            if has_obs_heads && a < self.model.obs_core.len() {
                let cov_uo = prop.cov_union_obs.get(a).map_or(&[][..], Vec::as_slice);
                let cov_uo_n = prop.cov_union_obs_n.get(a).copied().unwrap_or(0);
                for (d, risk_d) in obs_risk.iter_mut().enumerate().take(obs_dim) {
                    let pass_d = obs_install.get(d).copied().unwrap_or(false);
                    let dep_o = self.planned_deploy_obs_head(prop, a, d, pass_d, exec_act);
                    let s_res_opt = s_obs_res_hist.get(d).copied().flatten();
                    let (opt_o, dep_old_o, shrink_o) = if has_drop {
                        self.model.obs_core[a][d].drop_perturbation_decomp(
                            &self.model.ext_active_ids,
                            &prop.dropped,
                            &prop.cand_ext,
                            &dep_o,
                            s_res_opt,
                        )
                    } else {
                        (0.0, 0.0, 0.0)
                    };
                    let dep_full_o = self.model.obs_core[a][d].full_function_perturbation(
                        &self.model.ext_active_ids,
                        &prop.added,
                        &prop.cand_ext,
                        &dep_o,
                        cov_uo,
                        cov_uo_n,
                        dep_old_o,
                    );
                    schur_opt_obs += inv_a * opt_o;
                    deployed_pert_old_obs += inv_a * dep_old_o;
                    deployed_pert_full_obs += inv_a * dep_full_o;
                    if has_drop
                        && let Some(s_res) = s_res_opt.filter(|&v| v.is_finite() && v > 1e-16)
                    {
                        let id_ad = prop
                            .id_obs
                            .get(a)
                            .and_then(|row| row.get(d))
                            .copied()
                            .unwrap_or(0.0);
                        let w_unid = (1.0 - id_ad / ID_STEPS_PER_ACT).clamp(0.0, 1.0);
                        if w_unid > 0.0 && shrink_o > 0.0 && dep_old_o > 0.0 {
                            *risk_d += inv_a
                                * w_unid
                                * (0.25 * shrink_o * dep_old_o / s_res).clamp(0.0, 1.0);
                        }
                    }
                }
            }
        }
        DeployedDropEval {
            r_risk,
            r_unid_raw_mse,
            obs_risk,
            schur_opt_r,
            deployed_pert_old_r,
            deployed_pert_full_r,
            action_pert_r,
            schur_opt_obs,
            deployed_pert_old_obs,
            deployed_pert_full_obs,
        }
    }

    #[inline]
    fn risk_adjusted(stat: &BlockStat, risk: f64) -> (f64, f64) {
        let m = stat.gain_mean();
        if risk <= 0.0 {
            return (m, stat.t_stat());
        }
        let m_adj = m - risk;
        if m_adj <= 0.0 || m <= 0.0 {
            return (m_adj, 0.0);
        }
        (m_adj, stat.t_stat() * (m_adj / m))
    }

    /// Unified symmetric 3-state verdict (`Support S'` / `Oppose S'` / `Unknown`) for ANY
    /// `OrgProposal(S -> S')`, pricing EVERY transition against the ACTUAL deployed functional
    /// perturbation `D(S, S') = (w_deploy - w_old)^T Sigma_old (w_deploy - w_old)` on untested
    /// actions/directions (including fixed-origin deployment cost!).
    #[allow(clippy::too_many_arguments)]
    fn verdict_proposal(
        &self,
        cur_step: u64,
        prop: &OrgProposal,
        exec_act: usize,
        s_r_pre: Option<f64>,
        s_obs_res_pre: &[Option<f64>],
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
        let pen = self.org_eps_dim() * (delta_d as f64);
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
        let all_obs_on = vec![has_obs_heads; obs_dim];
        let base_eval = self.deployed_drop_risk_and_audit(
            prop,
            s_r_pre,
            s_obs_res_pre,
            has_obs_heads,
            true,
            &all_obs_on,
            Some(exec_act),
        );
        let r_risk = base_eval.r_risk;
        let r_unid_raw_mse = base_eval.r_unid_raw_mse;
        let obs_risk = base_eval.obs_risk;

        let build_commit_audit = |install_r: bool,
                                  obs_passed: &[bool],
                                  by_reward_pred: bool,
                                  by_obs_pred: bool,
                                  by_action_value: bool|
         -> OrgCommitAudit {
            let fin = self.deployed_drop_risk_and_audit(
                prop,
                s_r_pre,
                s_obs_res_pre,
                has_obs_heads,
                install_r,
                obs_passed,
                Some(exec_act),
            );
            let max_o_risk = fin.obs_risk.iter().copied().fold(0.0f64, f64::max);
            let kind = if !prop.added.is_empty() && !prop.dropped.is_empty() {
                OrgCommitKind::CapacityDisplacement
            } else if !prop.added.is_empty() {
                OrgCommitKind::Expansion
            } else if fin.r_risk <= 1e-9 && max_o_risk <= 1e-9 {
                OrgCommitKind::EpistemicContraction
            } else {
                OrgCommitKind::RiskOvercomeContraction
            };
            OrgCommitAudit {
                step: cur_step,
                kind,
                added: prop.added.clone(),
                dropped: prop.dropped.clone(),
                by_reward_pred,
                by_obs_pred,
                by_action_value,
                schur_opt_r: fin.schur_opt_r,
                deployed_pert_old_r: fin.deployed_pert_old_r,
                deployed_pert_full_r: fin.deployed_pert_full_r,
                action_pert_r: fin.action_pert_r,
                schur_opt_obs: fin.schur_opt_obs,
                deployed_pert_old_obs: fin.deployed_pert_old_obs,
                deployed_pert_full_obs: fin.deployed_pert_full_obs,
                residual_r_risk: fin.r_risk,
                residual_obs_risk_max: max_o_risk,
            }
        };

        if delta_d >= 0 {
            // Expansion (`Delta_d > 0`) or Full-Basis Swap (`Delta_d == 0`):
            let is_swap = !prop.dropped.is_empty() && !prop.added.is_empty();
            let rebased_ready = prop.age >= prop.min_commit_age;
            let min_loo_blocks: u64 = if prop.min_commit_age > 0 { 2 } else { 0 };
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
                .all(|s| s.blocks() >= min_loo_blocks && s.gain_mean() > 0.5 * ACTIVATE_MIN_GAIN);
            let loo_act_ok = prop
                .loo_r_stats
                .iter()
                .all(|s| s.blocks() >= min_loo_blocks && s.gain_mean() > 0.25 * ACTIVATE_MIN_GAIN);

            let r_crit = cornish_fisher_t(ACTIVATE_T_STAT, prop.util_r_stat.eff_df());
            let (r_adj, r_t_adj) = Self::risk_adjusted(&prop.util_r_stat, r_risk);
            let r_pass = rebased_ready
                && !victim_prot
                && prop.util_r_stat.blocks() >= ACTIVATE_EVAL_BLOCKS
                && r_adj > min_u
                && r_t_adj >= r_crit
                && loo_r_ok;

            let (min_ab, min_ae) = if is_swap {
                (MIN_SWAP_BLOCKS, MIN_SWAP_EFF)
            } else {
                (MIN_JOIN_BLOCKS, MIN_JOIN_EFF)
            };
            let raw_r_mean = prop.util_r_stat.gain_mean() + pen;
            // Action-value swaps ALSO bear the exact unclamped raw reward-unit RMS cost of any
            // unidentified deployed reward perturbation on untested actions (exact `r -> c*r`
            // scale invariant, immune to `[0, 1]` dimensionless clamping distortion!).
            let act_risk_floor = if is_swap && r_unid_raw_mse > 0.0 {
                r_unid_raw_mse.sqrt()
            } else {
                0.0
            };
            let act_pass = rebased_ready
                && act_val_on
                && (is_swap || raw_r_mean >= -ACTIVATE_MIN_GAIN)
                && prop.act_stat.passes_with_prior(
                    min_ab,
                    min_ae,
                    min_act_gain + act_risk_floor,
                    ACTIVATE_T_STAT,
                    var_prior,
                )
                && (prop.added.len() < 2 || loo_act_ok);

            let mut obs_passed = vec![false; obs_dim];
            let mut obs_total_sum = 0.0;
            let mut obs_risk_sum = 0.0;
            let mut obs_active_cnt = 0usize;
            if has_obs_heads {
                for (d, st) in prop.util_obs_stats.iter().enumerate() {
                    if st.blocks() > 0 {
                        obs_total_sum += st.gain_mean();
                        obs_risk_sum += obs_risk[d];
                        obs_active_cnt += 1;
                    }
                }
            }
            let obs_mean_all = if obs_active_cnt > 0 {
                obs_total_sum / (obs_active_cnt as f64)
            } else {
                0.0
            };
            let obs_risk_all = if obs_active_cnt > 0 {
                obs_risk_sum / (obs_active_cnt as f64)
            } else {
                0.0
            };
            let r_mean_all = if prop.util_r_stat.blocks() > 0 {
                prop.util_r_stat.gain_mean()
            } else {
                0.0
            };
            // Strict Lyapunov total-gain guard for equal-dim Swaps (`S -> (S \ {j}) U {i}`):
            // uses `r_risk_eff` matching whether reward heads will actually install `prop.r_heads`
            // or remain fixed-origin!
            let swap_r_lyap_ok =
                !is_swap || ((r_mean_all - r_risk) + (obs_mean_all - obs_risk_all)) > min_u;
            let r_pass = r_pass && swap_r_lyap_ok;
            let r_risk_for_obs = if is_swap && !(r_pass || act_pass) {
                self.deployed_drop_risk_and_audit(
                    prop,
                    s_r_pre,
                    s_obs_res_pre,
                    false,
                    false,
                    &[],
                    Some(exec_act),
                )
                .r_risk
            } else {
                r_risk
            };
            let swap_obs_lyap_ok =
                !is_swap || ((r_mean_all - r_risk_for_obs) + (obs_mean_all - obs_risk_all)) > min_u;

            if rebased_ready && has_obs_heads && !victim_prot && swap_obs_lyap_ok {
                for d in 0..obs_dim {
                    let st = &prop.util_obs_stats[d];
                    let crit = cornish_fisher_t(z_obs_multi, st.eff_df());
                    let (o_adj, o_t_adj) = Self::risk_adjusted(st, obs_risk[d]);
                    let loo_o_ok = prop.loo_obs_stats.iter().all(|v| {
                        v[d].blocks() >= min_loo_blocks
                            && v[d].gain_mean() > 0.5 * ACTIVATE_MIN_GAIN
                    });
                    if st.blocks() >= ACTIVATE_EVAL_BLOCKS
                        && o_adj > min_u
                        && o_t_adj >= crit
                        && loo_o_ok
                    {
                        obs_passed[d] = true;
                    }
                }
            }
            let any_obs = obs_passed.iter().any(|&b| b);
            if r_pass || act_pass || any_obs {
                let install_r = r_pass || act_pass;
                let audit = build_commit_audit(install_r, &obs_passed, r_pass, any_obs, act_pass);
                return PropVerdict::Support {
                    install_r,
                    act_proven: act_pass,
                    obs_passed,
                    audit,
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
            // Contraction (`|S'| < |S|`): behavioral protection (`action_protected()`) CANNOT be
            // bypassed by pure predictive parsimony when valid IPW positivity is absent (`Unknown`);
            // when valid IPW positivity IS present (`ipw_valid_steps >= 8*32`), joint `act_veto`
            // directly tests whether dropping the set hurts action value.
            let any_prot_drop = prop.dropped.iter().any(|id| {
                self.model
                    .units
                    .iter()
                    .find(|u| u.id == *id)
                    .is_some_and(|u| u.action_protected())
            });
            let prot_untested =
                any_prot_drop && prop.ipw_valid_steps < (ACTIVATE_EVAL_BLOCKS as u64) * 32;
            if any_prot_drop && prop.age >= 128 && prop.ipw_valid_steps == 0 {
                return PropVerdict::Oppose;
            }
            // Symmetric positive proof of parsimony-adjusted gain exceeding ACTUAL deployed
            // unidentified functional perturbation risk, PLUS non-degradation veto on ALL active
            // targets (NEVER drops on "Unknown"!).
            let r_crit = cornish_fisher_t(DROP_T_STAT, prop.util_r_stat.eff_df());
            let (r_adj, r_t_adj) = Self::risk_adjusted(&prop.util_r_stat, r_risk);
            let r_supports = prop.util_r_stat.blocks() >= ACTIVATE_EVAL_BLOCKS
                && r_adj > 0.0
                && r_t_adj >= r_crit;
            let r_mean_v = if prop.util_r_stat.blocks() >= 4 {
                prop.util_r_stat.gain_mean()
            } else {
                0.0
            };
            let r_veto =
                r_mean_v - r_risk < 0.0 || (prop.util_r_stat.blocks() >= 4 && r_adj <= 0.0);
            let r_oppose = prop.util_r_stat.blocks() >= 4
                && prop.util_r_stat.gain_mean() < 0.0
                && prop.util_r_stat.t_stat() <= -2.0;

            let mut obs_supports = false;
            let mut obs_veto = false;
            let mut obs_oppose = false;
            if has_obs_heads {
                for (d, st) in prop.util_obs_stats.iter().enumerate() {
                    let crit = cornish_fisher_t(DROP_T_STAT, st.eff_df());
                    let (o_adj, o_t_adj) = Self::risk_adjusted(st, obs_risk[d]);
                    if st.blocks() >= ACTIVATE_EVAL_BLOCKS && o_adj > 0.0 && o_t_adj >= crit {
                        obs_supports = true;
                    }
                    let o_mean_v = if st.blocks() >= 4 {
                        st.gain_mean()
                    } else {
                        0.0
                    };
                    if o_mean_v - obs_risk[d] < 0.0 || (st.blocks() >= 4 && o_adj <= 0.0) {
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
                && !prot_untested
                && !r_veto
                && !obs_veto
                && !act_veto
                && (r_supports || (s_r_pre.is_none() && obs_supports))
            {
                let obs_passed = vec![has_obs_heads; obs_dim];
                let audit = build_commit_audit(
                    true,
                    &obs_passed,
                    r_supports,
                    s_r_pre.is_none() && obs_supports,
                    false,
                );
                PropVerdict::Support {
                    install_r: true,
                    act_proven: false,
                    obs_passed,
                    audit,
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
        s_obs_res_hist: &[Option<f64>],
        valid_probs: Option<&[f64]>,
        b_state_bg: f64,
    ) {
        let pi_full = greedy_argmax(q_full);
        let mut expands = Vec::new();
        if let Some(p) = self.model.org_shadow.expand.take() {
            expands.push(p);
        }
        expands.append(&mut self.model.org_shadow.expand_alts);
        for mut prop in expands {
            if self.proposal_struct_valid(&prop) {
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
                    s_obs_res_hist,
                    valid_probs,
                    b_state_bg,
                );
                if self.model.org_shadow.expand.is_none() {
                    self.model.org_shadow.expand = Some(prop);
                } else {
                    self.model.org_shadow.expand_alts.push(prop);
                }
            }
        }
        if let Some(mut prop) = self.model.org_shadow.contract.take()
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
                s_obs_res_hist,
                valid_probs,
                b_state_bg,
            );
            self.model.org_shadow.contract = Some(prop);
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
        action_probs: Option<&[f64]>,
        reward: f64,
        next_obs: &[f64],
        pred_obs_on: bool,
        s_r_pre: Option<f64>,
        s_obs_res_hist: &[Option<f64>],
        var_prior: f64,
        min_act_gain: f64,
        mastery_silence: bool,
    ) -> OrgDecision {
        if !self.model.org_shadow.has_active_proposal() {
            return OrgDecision(OrgDecisionInner::None);
        }
        let act_dim = self.model.cfg.act_dim;
        let obs_dim = self.model.cfg.obs_dim;
        let base_lam = self.model.cfg.readout_lambda.clamp(0.5, 0.9999);
        let adapt_rls = self.model.cfg.enable_adaptive_rls;
        let dir_f = self.model.cfg.enable_directional_forgetting;

        let mut decision = OrgDecisionInner::None;
        let mut slots: Vec<(bool, OrgProposal)> = Vec::new();
        if let Some(p) = self.model.org_shadow.expand.take() {
            slots.push((true, p));
        }
        for p in self.model.org_shadow.expand_alts.drain(..) {
            slots.push((true, p));
        }
        if let Some(p) = self.model.org_shadow.contract.take() {
            slots.push((false, p));
        }
        for (is_expand, mut prop) in slots {
            let phi_cand = self.model.features_for(&prop.cand_ext, states_before);
            // Unified trial/deployment shadow update on raw `reward` (strictly matching
            // `eval_proposal_pre_update` and preserving awake dormant candidates' own signal!):
            prop.r_readout.update_shadow(
                &phi_cand,
                act,
                action_probs,
                reward,
                base_lam,
                adapt_rls,
                dir_f,
            );
            if pred_obs_on && prop.obs_heads.len() == act_dim {
                for (d, &yo) in next_obs.iter().take(obs_dim).enumerate() {
                    prop.obs_heads[act][d]
                        .update_with_mode_ex(&phi_cand, yo, base_lam, adapt_rls, dir_f);
                }
                if prop.n_act_obs.len() != act_dim {
                    prop.n_act_obs.resize(act_dim, 0);
                }
                prop.n_act_obs[act] += 1;
            }
            prop.n_act[act] += 1;
            prop.age += 1;

            let put_back = |st: &mut OrgShadowState, p: OrgProposal| {
                if is_expand {
                    if st.expand.is_none() {
                        st.expand = Some(p);
                    } else {
                        st.expand_alts.push(p);
                    }
                } else {
                    st.contract = Some(p);
                }
            };
            match self.verdict_proposal(
                cur_step,
                &prop,
                act,
                s_r_pre,
                s_obs_res_hist,
                var_prior,
                min_act_gain,
                mastery_silence,
            ) {
                PropVerdict::Support {
                    install_r,
                    act_proven,
                    obs_passed,
                    audit,
                } if matches!(decision, OrgDecisionInner::None) => {
                    decision = OrgDecisionInner::Commit {
                        prop,
                        install_r,
                        act_proven,
                        obs_passed,
                        audit,
                    };
                }
                PropVerdict::Support { .. } => put_back(&mut self.model.org_shadow, prop),
                PropVerdict::Oppose => {
                    self.model
                        .org_shadow
                        .recent
                        .push((prop.added, prop.dropped, cur_step));
                    if self.model.org_shadow.recent.len() > 24 {
                        self.model.org_shadow.recent.remove(0);
                    }
                }
                PropVerdict::Unknown => {
                    // Grant a full `SHADOW_MAX_AGE` statistical horizon AFTER the last active
                    // identification step on a rare risk-carrying action (bounded at `4x` so no
                    // ultra-rare action can stall rotation, while `p=0%` retires at `1x`).
                    let id_active = prop.delta_dim() < 0
                        && prop.age < 4 * SHADOW_MAX_AGE
                        && prop.last_id_progress_age > 0
                        && prop.age.saturating_sub(prop.last_id_progress_age) < SHADOW_MAX_AGE;
                    let max_age = SHADOW_MAX_AGE.max(prop.min_commit_age);
                    if prop.age >= max_age && !id_active {
                        self.model
                            .org_shadow
                            .recent
                            .push((prop.added, prop.dropped, cur_step));
                        if self.model.org_shadow.recent.len() > 24 {
                            self.model.org_shadow.recent.remove(0);
                        }
                    } else {
                        put_back(&mut self.model.org_shadow, prop);
                    }
                }
            }
        }
        OrgDecision(decision)
    }

    pub(super) fn apply_org_shadow_decision(
        &mut self,
        cur_step: u64,
        exec_act: usize,
        step_max_c: &mut f64,
        decision: OrgDecision,
        ext_snap_before: &[u64],
    ) {
        if self.model.ext_active_ids != ext_snap_before {
            self.model.org_shadow.expand = None;
            self.model.org_shadow.expand_alts.clear();
            self.model.org_shadow.contract = None;
            return;
        }
        let act_dim = self.model.cfg.act_dim;
        let obs_dim = self.model.cfg.obs_dim;

        if let OrgDecisionInner::Commit {
            prop,
            install_r,
            act_proven,
            obs_passed,
            audit,
        } = decision.0
        {
            let cap = self.model.cfg.max_active_units.max(1);
            let new_active_len =
                self.model.active_ids.len() + prop.added.len() - prop.dropped.len();
            let added_ok = prop
                .added
                .iter()
                .all(|id| self.model.units.iter().any(|u| u.id == *id));
            if new_active_len <= cap && added_ok {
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

                // Compute exact planned deployment heads BEFORE `sync_active_core_with_old_means`
                // using the EXACT SAME `planned_deploy_*_head` helpers used to price `D(S, S')`!
                // Unexecuted actions keep `w[0]` BIT-EXACT (`contract_preserving_origin`, ZERO
                // cross-action `old_means` leakage).
                let next_r_readout =
                    self.planned_deploy_r_readout(&prop, install_r, Some(exec_act));
                let next_obs_heads: Vec<Vec<LinRls>> =
                    if self.model.cfg.predict_obs && self.model.obs_core.len() == act_dim {
                        (0..act_dim)
                            .map(|a| {
                                (0..obs_dim)
                                    .map(|d| {
                                        let passed_d = obs_passed.get(d).copied().unwrap_or(false);
                                        self.planned_deploy_obs_head(
                                            &prop,
                                            a,
                                            d,
                                            passed_d,
                                            Some(exec_act),
                                        )
                                    })
                                    .collect()
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };

                for &did in &prop.dropped {
                    if let Some(u) = self.model.units.iter_mut().find(|u| u.id == did) {
                        u.c = 0.0;
                        u.act_proven = false;
                        u.act_stat = TwoArmStat::new();
                        // Always clear stale pre-drop trial stats (preserving `u.w_mem` and `u.proven`
                        // for dormant memory) so a dropped unit cannot boomerang back on stale stats.
                        u.w_trial.fill(0.0);
                        u.w_sxx.fill(0.0);
                        u.w_n.fill(0);
                        u.stat = BlockStat::new();
                        for row in &mut u.w_obs_trial {
                            row.fill(0.0);
                        }
                        for st in &mut u.obs_stat {
                            *st = BlockStat::new();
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

                self.commit_ext_membership_transition(
                    ExtTransitionSource::OrgShadow(audit.kind),
                    &old_ext_ids,
                    &old_ext_means,
                    &old_active_means,
                    &prop.cand_ext,
                    had_dormant,
                    &pre_meta,
                    ExtReadoutInstall::PlannedHeads {
                        r_readout: next_r_readout,
                        obs_heads: next_obs_heads,
                        expected_ext: prop.cand_ext.clone(),
                    },
                    ExtCommitParityOpts {
                        run_sync: true,
                        run_dormant_accounting: true,
                        allow_w_trial_fallback: false,
                        skip_non_dormant_if_cert: true,
                        prune_dormant_after: false,
                    },
                );
                if is_swap {
                    self.model.swaps_total += 1;
                }
                match audit.kind {
                    OrgCommitKind::Expansion => self.model.org_shadow.org_add_commits += 1,
                    OrgCommitKind::CapacityDisplacement => {
                        self.model.org_shadow.capacity_displacements_total += 1
                    }
                    OrgCommitKind::EpistemicContraction => {
                        self.model.org_shadow.org_drop_commits += 1;
                        self.model.org_shadow.epistemic_contractions_total += 1;
                    }
                    OrgCommitKind::RiskOvercomeContraction => {
                        self.model.org_shadow.org_drop_commits += 1;
                        self.model.org_shadow.risk_overcome_contractions_total += 1;
                    }
                }
                self.model.org_shadow.last_commit = Some(audit);
                if prop.dropped.is_empty() && !prop.added.is_empty() {
                    self.carryover_orthogonal_expand();
                } else {
                    self.model.org_shadow.expand = None;
                    self.model.org_shadow.expand_alts.clear();
                }
                self.model.org_shadow.contract = None;
                return;
            }
        }

        if cur_step.is_multiple_of(16) {
            self.maybe_spawn_expand_proposal(cur_step);
            if self.model.org_shadow.contract.is_none() {
                self.maybe_spawn_contract_proposal(cur_step);
            }
        }
    }

    /// Strictly read-only diagnostic snapshot of an active 1-in-1-out `org_shadow.expand` swap:
    /// returns `(added_id, victim_id, age, delta, term, res_fwl, w_col)` where:
    /// - `delta[a]   = r_prop(phi_cand, a) - r_inc(phi_live, a)`
    /// - `term[a]    = w'_u(a) * x_u`
    /// - `res_fwl[a] = w'_u(a) * (x_u - q_proj_u^T phi_live)` (FWL-orthogonalized increment)
    /// - `w_col[a]   = w'_u(a)` (candidate column weight in shadow readout).
    #[allow(clippy::type_complexity)]
    pub fn read_offer_ext(
        &self,
    ) -> Option<(u64, u64, u64, [f64; 2], [f64; 2], [f64; 2], [f64; 2])> {
        let p = self
            .model
            .org_shadow
            .expand
            .iter()
            .chain(self.model.org_shadow.expand_alts.iter())
            .find(|p| {
                p.added.len() == 1 && p.dropped.len() == 1 && self.proposal_struct_valid(p)
            })?;
        let added_id = p.added[0];
        let cand = self.model.features_for(&p.cand_ext, &self.rt.states);
        let live = self.model.linear_features(&self.rt.states);
        let k = p.cand_ext.iter().position(|id| *id == added_id)? + 1;
        let w_col = std::array::from_fn(|a| p.r_readout.action_col_weight(k, a));
        let delta = std::array::from_fn(|a| {
            p.r_readout.predict(&cand, a) - self.model.r_core.predict(&live, a)
        });
        let term = std::array::from_fn(|a| w_col[a] * cand[k]);
        let (_, x_perp) = self.eval_unit_raw_and_perp(added_id)?;
        let res_fwl = std::array::from_fn(|a| w_col[a] * x_perp);
        Some((added_id, p.dropped[0], p.age, delta, term, res_fwl, w_col))
    }

    /// Strictly read-only `(x_raw, x_perp)` of pool unit `id` against the live incumbent `G_0`
    /// basis (`x_perp = x_raw - q_proj^T phi_live`, or `x_raw - x_mean` if active / empty `G_0`).
    pub fn eval_unit_raw_and_perp(&self, id: u64) -> Option<(f64, f64)> {
        let u = self.model.units.iter().find(|u| u.id == id)?;
        let x_raw = lookup_state(&self.rt.states, id);
        let live = self.model.linear_features(&self.rt.states);
        let in_ext = self.model.ext_active_ids.contains(&id);
        let x_perp = if in_ext || live.len() <= 1 || u.q_proj.len() != live.len() {
            x_raw - u.x_mean
        } else {
            let mut proj = 0.0;
            for (&q, &p) in u.q_proj.iter().zip(live.iter()) {
                proj += q * p;
            }
            x_raw - proj
        };
        Some((x_raw, x_perp))
    }

    /// Strictly read-only zero-at-rest collinearity attenuation ratio `Var(x_perp) / Var(x)` in `[0, 1]`.
    /// Approaches `0` for copies collinear with incumbent `G_0`, and `1` for genuinely orthogonal
    /// (including sparse) candidates while preserving exact `0` when `x_raw == 0`.
    pub fn unit_orth_ratio(&self, id: u64) -> f64 {
        let Some(u) = self.model.units.iter().find(|u| u.id == id) else {
            return 0.0;
        };
        if self.model.ext_active_ids.is_empty() || self.model.ext_active_ids.contains(&id) {
            return 1.0;
        }
        if u.x_var <= 1e-12 || !u.x_var.is_finite() || !u.x_perp_var.is_finite() {
            return 0.0;
        }
        (u.x_perp_var / u.x_var).clamp(0.0, 1.0)
    }
}
