//! Stage 13.3 Probe P2b: Matched-Experience Online Shadow Cohort (`1` matched incumbent `M_match(S)`
//! + `K` candidate subsets `S'_1..S'_K`, strictly bounded compute & storage, zero history replay).
//!
//! Answers Question 3 directly on the live stream:
//! "Given identical online adaptation experience (`t_0..t`, same ridge & forgetting factor),
//! does alternative subset `S'` beat matched incumbent `M_match(S)` (and live `M(S)`) on
//! identical unseen future predictions / actions?"

use serde::{Deserialize, Serialize};

use super::{
    ACTIVATE_EVAL_BLOCKS, ACTIVATE_MIN_GAIN, ACTIVATE_T_STAT, CANON_VAR, MIN_SWAP_BLOCKS,
    MIN_SWAP_EFF, MIN_X_VAR, UnifiedDynAgent,
};
use crate::dynamics::unified_nom::lookup_state;
use crate::dynamics::unified_stats::{
    BlockStat, CAND_BLOCK_RHO, LinRls, TwoArmStat, cornish_fisher_t, disagreement_arms,
    greedy_argmax, pair_positivity,
};

const COHORT_WARMUP_ACT: u64 = 48;
const COHORT_WARMUP_MIN_ALL: u64 = 16;
const COHORT_TTL: u64 = 2_048;
const COHORT_RIDGE: f64 = 1e-3;
const SHADOW_COOLDOWN: u64 = 192;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct ShadowHead {
    pub(super) cand_id: u64,
    pub(super) victim_id: Option<u64>,
    pub(super) target_ids: Vec<u64>,
    pub(super) r_shadow: Vec<LinRls>,
    pub(super) obs_shadow: Vec<Vec<LinRls>>,
    /// Paired prospective gain vs. matched incumbent `M_match(S)` (identical experience window!).
    pub(super) vs_match_pred: BlockStat,
    pub(super) vs_match_obs: Vec<BlockStat>,
    /// Paired prospective gain vs. live incumbent `M(S)` (guarantees non-regression at deploy!).
    pub(super) vs_live_pred: BlockStat,
    pub(super) vs_live_obs: Vec<BlockStat>,
    /// Bilateral IPW action-value gain vs. matched incumbent `M_match(S)`.
    pub(super) act_stat: TwoArmStat,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct ShadowCohort {
    pub(super) active_epoch: u64,
    pub(super) inc_ids: Vec<u64>,
    pub(super) inc_r: Vec<LinRls>,
    pub(super) inc_obs: Vec<Vec<LinRls>>,
    pub(super) inc_vs_live_pred: BlockStat,
    pub(super) inc_vs_live_obs: Vec<BlockStat>,
    pub(super) warmup_n: Vec<u64>,
    pub(super) age: u64,
    pub(super) cands: Vec<ShadowHead>,
}

pub(super) enum ShadowDecision {
    DeployCandidate(ShadowHead, bool),
    RefreshIncumbent(Option<Vec<LinRls>>, Option<Vec<Vec<LinRls>>>),
}

impl UnifiedDynAgent {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_shadow_competitors(
        &mut self,
        states_before: &[(u64, f64)],
        act: usize,
        reward: f64,
        next_obs: &[f64],
        pred_obs_on: bool,
        err_r_bg: f64,
        err_obs: &[f64],
        s_r_pre: Option<f64>,
        s_obs_res_pre: &[Option<f64>],
        active_obs_var_cnt: usize,
        inv_obs_var_cnt: f64,
        bg_delta: f64,
        b_state_bg: f64,
        valid_probs: Option<&[f64]>,
        min_act_gain: f64,
        var_prior: f64,
    ) -> Option<ShadowDecision> {
        let k_slots = self.model.cfg.probes.p2_shadow_slots;
        if k_slots == 0 || self.model.active_ids.is_empty() {
            self.model.shadow_cohort = None;
            return None;
        }
        let cur_epoch = self.model.active_epoch;
        let act_dim = self.model.cfg.act_dim;
        let obs_dim = self.model.cfg.obs_dim;
        let base_lam = self.model.cfg.readout_lambda.clamp(0.5, 0.9999);
        let adapt_rls = self.model.cfg.enable_adaptive_rls;
        let cap = self.model.cfg.max_active_units.max(1);
        let cur_step = self.model.step;

        // 1. Invalidate cohort if active set changed, any incumbent died, or cohort TTL expired.
        let need_new = match self.model.shadow_cohort.as_ref() {
            None => true,
            Some(co) => {
                co.active_epoch != cur_epoch
                    || co.age >= COHORT_TTL
                    || co.inc_ids != self.model.active_ids
                    || co.inc_ids.iter().any(|id| {
                        !self
                            .model
                            .units
                            .iter()
                            .any(|u| u.id == *id && u.c > 0.0 && u.x_var >= MIN_X_VAR)
                    })
            }
        };
        if need_new {
            if let Some(old_co) = self.model.shadow_cohort.take() {
                for sh in old_co.cands {
                    if let Some(u) = self.model.units.iter_mut().find(|u| u.id == sh.cand_id) {
                        u.shadow_cooldown_until = cur_step + SHADOW_COOLDOWN;
                    }
                }
            }
            self.spawn_shadow_cohort(k_slots, cap, pred_obs_on);
        }

        let Some(mut cohort) = self.model.shadow_cohort.take() else {
            return None;
        };

        // Prune any individual candidate whose unit died or activated externally.
        cohort.cands.retain(|sh| {
            self.model
                .units
                .iter()
                .any(|u| u.id == sh.cand_id && u.c == 0.0 && u.x_var >= MIN_X_VAR)
                && sh.victim_id.is_none_or(|vid| {
                    self.model
                        .units
                        .iter()
                        .any(|u| u.id == vid && u.c > 0.0 && !u.fixed_seed)
                })
        });

        cohort.age += 1;
        let act_warmed = cohort.warmup_n[act] >= COHORT_WARMUP_ACT;
        let all_warmed = cohort
            .warmup_n
            .iter()
            .all(|&n| n >= COHORT_WARMUP_MIN_ALL);

        // 2. Evaluate matched incumbent `M_match(S)` strictly BEFORE updating.
        let mut phi_inc = Vec::with_capacity(1 + cohort.inc_ids.len());
        phi_inc.push(1.0);
        for &uid in &cohort.inc_ids {
            phi_inc.push(lookup_state(states_before, uid));
        }
        let inc_q: Vec<f64> = (0..act_dim)
            .map(|a| cohort.inc_r[a].predict(&phi_inc))
            .collect();
        let pi_match = greedy_argmax(&inc_q);
        let err_match_r = reward - (inc_q[act] + bg_delta);
        let mut err_match_obs = Vec::new();
        let mut g_inc_vs_live = 0.0;
        if let Some(sr) = s_r_pre {
            g_inc_vs_live += CANON_VAR * (err_r_bg * err_r_bg - err_match_r * err_match_r) / sr;
        }
        if pred_obs_on && active_obs_var_cnt > 0 && cohort.inc_obs.len() == act_dim {
            err_match_obs.reserve(obs_dim);
            for (d, &eo_live) in err_obs.iter().enumerate().take(obs_dim) {
                let pred_m = cohort.inc_obs[act][d].predict(&phi_inc);
                let em = next_obs[d] - pred_m;
                err_match_obs.push(em);
                if let Some(s_res) = s_obs_res_pre[d] {
                    let gd = (CANON_VAR * (eo_live * eo_live - em * em) / s_res).clamp(-1.0, 1.0);
                    cohort.inc_vs_live_obs[d].observe_with_rho(gd, act_warmed, CAND_BLOCK_RHO);
                    g_inc_vs_live += gd * inv_obs_var_cnt;
                }
            }
        }
        let valid_step = act_warmed && (s_r_pre.is_some() || active_obs_var_cnt > 0);
        cohort.inc_vs_live_pred.observe_with_rho(
            g_inc_vs_live.clamp(-1.0, 1.0),
            valid_step,
            CAND_BLOCK_RHO,
        );

        // Update matched incumbent `M_match(S)` post-evaluation on identical live stream.
        cohort.inc_r[act].update_with_mode(&phi_inc, reward, base_lam, adapt_rls);
        if pred_obs_on && cohort.inc_obs.len() == act_dim {
            for (d, &yo) in next_obs.iter().take(obs_dim).enumerate() {
                cohort.inc_obs[act][d].update_with_mode(&phi_inc, yo, base_lam, adapt_rls);
            }
        }
        self.model.shadow_evals_total += 1;

        // 3. Evaluate all `K` candidates against BOTH matched `M_match(S)` AND live `M(S)`, then update.
        let n_hyp = (cohort.cands.len() + 1).max(1);
        let z_multi = (ACTIVATE_T_STAT * ACTIVATE_T_STAT
            + 2.0 * ((n_hyp * obs_dim.max(1)).max(1) as f64).ln())
        .sqrt();
        let mut best_cand: Option<(usize, f64, bool)> = None;

        for (si, sh) in cohort.cands.iter_mut().enumerate() {
            let mut phi_sh = Vec::with_capacity(1 + sh.target_ids.len());
            phi_sh.push(1.0);
            for &uid in &sh.target_ids {
                phi_sh.push(lookup_state(states_before, uid));
            }
            let victim_prot = sh.victim_id.is_some_and(|vid| {
                self.model
                    .units
                    .iter()
                    .find(|u| u.id == vid)
                    .is_some_and(|u| u.fixed_seed || u.act_proven)
            });

            // Prospective bilateral IPW action comparison against matched incumbent `M_match(S)`.
            let mut pair_ok = false;
            if let Some(ps) = valid_probs
                && self.model.cfg.enable_action_value
                && act_dim > 1
            {
                let q_sh: Vec<f64> = (0..act_dim)
                    .map(|a| sh.r_shadow[a].predict(&phi_sh))
                    .collect();
                let pi_sh = greedy_argmax(&q_sh);
                pair_ok = pair_positivity(pi_sh, pi_match, ps);
                if pair_ok {
                    let (dw, which) = disagreement_arms(pi_sh, pi_match, act, act_dim);
                    sh.act_stat.observe(
                        dw,
                        which,
                        1.0 / ps[act],
                        reward - b_state_bg,
                        act_warmed,
                    );
                }
            }

            // Prospective MSE vs. matched `M_match(S)` AND vs. live `M(S)`.
            let r_sh_pred = sh.r_shadow[act].predict(&phi_sh);
            let e_sh_r = reward - (r_sh_pred + bg_delta);
            let mut g_match = 0.0;
            let mut g_live = 0.0;
            if let Some(sr) = s_r_pre {
                g_match += CANON_VAR * (err_match_r * err_match_r - e_sh_r * e_sh_r) / sr;
                g_live += CANON_VAR * (err_r_bg * err_r_bg - e_sh_r * e_sh_r) / sr;
            }
            if pred_obs_on && active_obs_var_cnt > 0 && sh.obs_shadow.len() == act_dim {
                for (d, &eo_live) in err_obs.iter().enumerate().take(obs_dim) {
                    let Some(s_res) = s_obs_res_pre[d] else {
                        continue;
                    };
                    let pred_o = sh.obs_shadow[act][d].predict(&phi_sh);
                    let e_sh_o = next_obs[d] - pred_o;
                    let em = err_match_obs[d];
                    let gdm = (CANON_VAR * (em * em - e_sh_o * e_sh_o) / s_res).clamp(-1.0, 1.0);
                    let gdl = (CANON_VAR * (eo_live * eo_live - e_sh_o * e_sh_o) / s_res)
                        .clamp(-1.0, 1.0);
                    sh.vs_match_obs[d].observe_with_rho(gdm, act_warmed, CAND_BLOCK_RHO);
                    sh.vs_live_obs[d].observe_with_rho(gdl, act_warmed, CAND_BLOCK_RHO);
                    g_match += gdm * inv_obs_var_cnt;
                    g_live += gdl * inv_obs_var_cnt;
                }
            }
            sh.vs_match_pred.observe_with_rho(
                g_match.clamp(-1.0, 1.0),
                valid_step,
                CAND_BLOCK_RHO,
            );
            sh.vs_live_pred.observe_with_rho(
                g_live.clamp(-1.0, 1.0),
                valid_step,
                CAND_BLOCK_RHO,
            );

            // Post-evaluation online RLS update on identical live stream.
            sh.r_shadow[act].update_with_mode(&phi_sh, reward, base_lam, adapt_rls);
            if pred_obs_on && sh.obs_shadow.len() == act_dim {
                for (d, &yo) in next_obs.iter().take(obs_dim).enumerate() {
                    sh.obs_shadow[act][d].update_with_mode(&phi_sh, yo, base_lam, adapt_rls);
                }
            }
            self.model.shadow_evals_total += 1;

            if !all_warmed {
                continue;
            }
            let act_won = pair_ok
                && sh.act_stat.passes_with_prior(
                    MIN_SWAP_BLOCKS,
                    MIN_SWAP_EFF,
                    min_act_gain,
                    z_multi,
                    var_prior,
                );
            // Must strictly beat matched `M_match(S)` (same experience!) AND not regress live `M(S)`.
            let match_tot_ok = !victim_prot
                && sh.vs_match_pred.blocks() >= ACTIVATE_EVAL_BLOCKS
                && sh.vs_match_pred.gain_mean() > ACTIVATE_MIN_GAIN
                && sh.vs_match_pred.t_stat()
                    >= cornish_fisher_t(z_multi, sh.vs_match_pred.eff_df())
                && sh.vs_live_pred.gain_mean() > 0.0;
            let match_ch_ok = !victim_prot
                && sh.vs_match_pred.gain_mean() >= -0.002
                && sh.vs_live_pred.gain_mean() >= -0.002
                && sh
                    .vs_match_obs
                    .iter()
                    .zip(sh.vs_live_obs.iter())
                    .any(|(sm, sl)| {
                        sm.blocks() >= ACTIVATE_EVAL_BLOCKS
                            && sm.gain_mean() > ACTIVATE_MIN_GAIN
                            && sm.t_stat() >= cornish_fisher_t(z_multi, sm.eff_df())
                            && sl.gain_mean() > 0.0
                    });
            if act_won {
                let sc = sh.act_stat.total_gain();
                if best_cand.is_none_or(|(_, bs, ba)| !ba || sc > bs) {
                    best_cand = Some((si, sc, true));
                }
            } else if match_tot_ok || match_ch_ok {
                let sc = sh
                    .vs_match_obs
                    .iter()
                    .map(BlockStat::gain_mean)
                    .fold(sh.vs_match_pred.gain_mean(), f64::max);
                if best_cand.is_none_or(|(_, bs, ba)| !ba && sc > bs) {
                    best_cand = Some((si, sc, false));
                }
            }
        }
        cohort.warmup_n[act] += 1;

        if let Some((wi, _, act_won)) = best_cand {
            let winner = cohort.cands.swap_remove(wi);
            return Some(ShadowDecision::DeployCandidate(winner, act_won));
        }

        // Check if clean matched refit `M_match(S)` strictly beats stale live `M(S)` (self-refresh!).
        // Never overwrite `r_core` while a behaviorally proven unit is under low exploration.
        let has_act_prot = self
            .model
            .units
            .iter()
            .any(|u| u.c > 0.0 && u.act_proven);
        let obs_refresh_ok = all_warmed
            && cohort.inc_vs_live_pred.gain_mean() >= 0.0
            && cohort.inc_vs_live_obs.iter().any(|st| {
                st.blocks() >= ACTIVATE_EVAL_BLOCKS
                    && st.gain_mean() > ACTIVATE_MIN_GAIN * 2.0
                    && st.t_stat() >= cornish_fisher_t(z_multi, st.eff_df())
            });
        let r_refresh_ok = all_warmed
            && !has_act_prot
            && cohort.inc_vs_live_pred.blocks() >= ACTIVATE_EVAL_BLOCKS
            && cohort.inc_vs_live_pred.gain_mean() > ACTIVATE_MIN_GAIN * 2.0
            && cohort.inc_vs_live_pred.t_stat()
                >= cornish_fisher_t(z_multi, cohort.inc_vs_live_pred.eff_df());
        if obs_refresh_ok || r_refresh_ok {
            return Some(ShadowDecision::RefreshIncumbent(
                if r_refresh_ok { Some(cohort.inc_r) } else { None },
                if obs_refresh_ok {
                    Some(cohort.inc_obs)
                } else {
                    None
                },
            ));
        }

        // Retire clearly losing candidates individually after 8 prospective blocks (saving compute
        // while allowing winning episodic candidates to persist up to `COHORT_TTL`!).
        let mut i = cohort.cands.len();
        while i > 0 {
            i -= 1;
            let sh = &cohort.cands[i];
            let clearly_losing = sh.vs_match_pred.blocks() >= ACTIVATE_EVAL_BLOCKS
                && sh.vs_match_pred.gain_mean() <= 0.0
                && sh.vs_match_obs.iter().all(|st| st.gain_mean() <= 0.0)
                && sh.act_stat.total_gain() <= 0.0;
            if clearly_losing {
                let lost = cohort.cands.swap_remove(i);
                if let Some(u) = self.model.units.iter_mut().find(|u| u.id == lost.cand_id) {
                    u.shadow_cooldown_until = cur_step + SHADOW_COOLDOWN;
                }
            }
        }
        if cohort.cands.is_empty() && cohort.inc_vs_live_pred.gain_mean() <= ACTIVATE_MIN_GAIN {
            return None;
        }

        self.model.shadow_cohort = Some(cohort);
        None
    }

    fn spawn_shadow_cohort(&mut self, k_slots: usize, cap: usize, pred_obs_on: bool) {
        let cur_step = self.model.step;
        let act_dim = self.model.cfg.act_dim;
        let obs_dim = self.model.cfg.obs_dim;
        let inc_ids = self.model.active_ids.clone();
        if inc_ids.is_empty() {
            return;
        }
        let mut eligible: Vec<(u64, f64)> = self
            .model
            .units
            .iter()
            .filter(|u| {
                u.c == 0.0
                    && u.age >= 24
                    && u.x_var >= MIN_X_VAR
                    && u.shadow_cooldown_until <= cur_step
            })
            .map(|u| {
                let obs_best = u
                    .obs_stat
                    .iter()
                    .map(BlockStat::gain_mean)
                    .fold(f64::NEG_INFINITY, f64::max);
                (u.id, u.stat.gain_mean().max(obs_best))
            })
            .collect();
        // If all pool units are on cooldown, allow them immediately rather than idling.
        if eligible.is_empty() {
            eligible = self
                .model
                .units
                .iter()
                .filter(|u| u.c == 0.0 && u.age >= 24 && u.x_var >= MIN_X_VAR)
                .map(|u| {
                    let obs_best = u
                        .obs_stat
                        .iter()
                        .map(BlockStat::gain_mean)
                        .fold(f64::NEG_INFINITY, f64::max);
                    (u.id, u.stat.gain_mean().max(obs_best))
                })
                .collect();
        }
        let mut victims: Vec<(u64, f64)> = inc_ids
            .iter()
            .filter_map(|&aid| {
                let u = self.model.units.iter().find(|x| x.id == aid)?;
                if u.fixed_seed {
                    return None;
                }
                let obs_best = u
                    .obs_stat
                    .iter()
                    .map(BlockStat::gain_mean)
                    .fold(u.stat.gain_mean(), f64::max);
                Some((aid, obs_best))
            })
            .collect();
        victims.sort_by(|a, b| {
            a.1.partial_cmp(&b.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        let is_full = inc_ids.len() >= cap;
        let mut chosen_cands: Vec<u64> = Vec::with_capacity(k_slots);
        // Half exploitation (top cheap residual/stat), half round-robin across living pool.
        let mut by_score = eligible.clone();
        by_score.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        let mut by_id = eligible;
        by_id.sort_by_key(|(id, _)| *id);
        for slot in 0..k_slots {
            if chosen_cands.len() >= by_id.len() {
                break;
            }
            let cid = if (slot & 1) == 0 {
                by_score
                    .iter()
                    .map(|(id, _)| *id)
                    .find(|id| !chosen_cands.contains(id))
            } else {
                let mut found = None;
                for _ in 0..by_id.len() {
                    let idx = self.model.shadow_rr_cursor % by_id.len();
                    self.model.shadow_rr_cursor = self.model.shadow_rr_cursor.wrapping_add(1);
                    let id = by_id[idx].0;
                    if !chosen_cands.contains(&id) {
                        found = Some(id);
                        break;
                    }
                }
                found
            };
            if let Some(id) = cid {
                chosen_cands.push(id);
            }
        }

        let mut cands = Vec::with_capacity(chosen_cands.len());
        for (slot, cand_id) in chosen_cands.into_iter().enumerate() {
            // When full: swap weakest victims (rotating). When not full: Join on even slots,
            // weakest-victim Swap on odd slots (if >= 2 victims) so both joins and swaps compete!
            let victim_id = if is_full {
                if victims.is_empty() {
                    continue;
                }
                let vi = (slot + (self.model.shadow_candidates_tested as usize)) % victims.len();
                Some(victims[vi].0)
            } else if victims.len() >= 2 && (slot & 1) == 1 {
                Some(victims[0].0)
            } else {
                None
            };
            let mut target_ids: Vec<u64> = inc_ids
                .iter()
                .copied()
                .filter(|id| Some(*id) != victim_id)
                .collect();
            target_ids.push(cand_id);
            target_ids.sort_unstable();
            if target_ids == inc_ids {
                continue;
            }
            let sh_dim = 1 + target_ids.len();
            cands.push(ShadowHead {
                cand_id,
                victim_id,
                target_ids,
                r_shadow: (0..act_dim)
                    .map(|_| LinRls::new(sh_dim, COHORT_RIDGE))
                    .collect(),
                obs_shadow: if pred_obs_on {
                    (0..act_dim)
                        .map(|_| (0..obs_dim).map(|_| LinRls::new(sh_dim, COHORT_RIDGE)).collect())
                        .collect()
                } else {
                    Vec::new()
                },
                vs_match_pred: BlockStat::new(),
                vs_match_obs: if pred_obs_on {
                    vec![BlockStat::new(); obs_dim]
                } else {
                    Vec::new()
                },
                vs_live_pred: BlockStat::new(),
                vs_live_obs: if pred_obs_on {
                    vec![BlockStat::new(); obs_dim]
                } else {
                    Vec::new()
                },
                act_stat: TwoArmStat::new(),
            });
            self.model.shadow_candidates_tested += 1;
        }

        let inc_dim = 1 + inc_ids.len();
        self.model.shadow_cohort = Some(ShadowCohort {
            active_epoch: self.model.active_epoch,
            inc_ids,
            inc_r: (0..act_dim)
                .map(|_| LinRls::new(inc_dim, COHORT_RIDGE))
                .collect(),
            inc_obs: if pred_obs_on {
                (0..act_dim)
                    .map(|_| (0..obs_dim).map(|_| LinRls::new(inc_dim, COHORT_RIDGE)).collect())
                    .collect()
            } else {
                Vec::new()
            },
            inc_vs_live_pred: BlockStat::new(),
            inc_vs_live_obs: if pred_obs_on {
                vec![BlockStat::new(); obs_dim]
            } else {
                Vec::new()
            },
            warmup_n: vec![0; act_dim],
            age: 0,
            cands,
        });
    }

    /// Exact `Deploy == Validate`: installs the winning shadow cohort's already-validated heads.
    pub(super) fn apply_shadow_decision(&mut self, dec: ShadowDecision, step_max_c: &mut f64) {
        let cur_step = self.model.step;
        match dec {
            ShadowDecision::RefreshIncumbent(inc_r_opt, inc_obs_opt) => {
                if let Some(inc_r) = inc_r_opt
                    && inc_r.len() == self.model.r_core.len()
                {
                    self.model.r_core = inc_r;
                }
                if let Some(inc_obs) = inc_obs_opt
                    && !inc_obs.is_empty()
                    && inc_obs.len() == self.model.obs_core.len()
                {
                    self.model.obs_core = inc_obs;
                }
                self.model.shadow_wins_total += 1;
                if self.model.cfg.probes.p1_refit_loo {
                    for u in &mut self.model.units {
                        if u.c > 0.0 {
                            u.stat = BlockStat::new();
                            for st in &mut u.obs_stat {
                                *st = BlockStat::new();
                            }
                        }
                    }
                }
            }
            ShadowDecision::DeployCandidate(sh, act_won) => {
                let old_ids = self.model.active_ids.clone();
                let old_means = self.unit_means_for(&old_ids);
                let new_ids = sh.target_ids;
                for u in &mut self.model.units {
                    u.c = if old_ids.contains(&u.id) { 1.0 } else { 0.0 };
                }
                if let Some(vid) = sh.victim_id
                    && let Some(vu) = self.model.units.iter_mut().find(|u| u.id == vid)
                {
                    vu.c = 0.0;
                    vu.act_proven = false;
                    vu.ext_grounded = false;
                    vu.shadow_cooldown_until = cur_step + SHADOW_COOLDOWN;
                }
                if let Some(cu) = self.model.units.iter_mut().find(|u| u.id == sh.cand_id) {
                    cu.c = 1.0;
                    cu.ext_grounded = true;
                    if act_won {
                        cu.act_proven = true;
                        cu.act_stat = sh.act_stat;
                    }
                    cu.last_active_step = cur_step;
                    cu.stat = sh.vs_match_pred;
                    if cu.obs_stat.len() == sh.vs_match_obs.len() {
                        cu.obs_stat = sh.vs_match_obs;
                    }
                    if cu.c > *step_max_c {
                        *step_max_c = cu.c;
                    }
                }
                if sh.victim_id.is_some() {
                    self.model.swaps_total += 1;
                }
                self.model.shadow_wins_total += 1;
                self.sync_active_core_with_old_means(&old_means, &[], &[], &[]);
                if self.model.active_ids == new_ids {
                    self.model.r_core = sh.r_shadow;
                    if !sh.obs_shadow.is_empty() && self.model.obs_core.len() == sh.obs_shadow.len()
                    {
                        self.model.obs_core = sh.obs_shadow;
                    }
                }
                if self.model.cfg.probes.p1_refit_loo {
                    for u in &mut self.model.units {
                        if u.c > 0.0 && u.id != sh.cand_id {
                            u.stat = BlockStat::new();
                            for st in &mut u.obs_stat {
                                *st = BlockStat::new();
                            }
                        }
                    }
                }
            }
        }
        self.model.shadow_cohort = None;
    }
}
