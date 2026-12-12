//! Strictly read-only prospective action planning, depth-2/3 multi-entity obstacle detour
//! imagination, working-memory path commitment, and opportunistic curiosity for [`super::RelGraph`].

use super::indirect::GoalProposal;
use super::{EntityObs, PairRelObs, RelCuriosityKind, RelCuriosityPlan, RelGraph, RelPlan};
use crate::CoreError;
use crate::ops::{sm_unit, val_act_id, val_bin_obs};

/// Shared read-only per-entity scene beliefs modulated in-place before action scoring
/// (unified seam for `M1` endogenous subgoals and the upcoming Symbol Interface).
pub(super) struct PlanBeliefs<'a> {
    pub(super) entities: &'a [EntityObs],
    pub(super) vals: Vec<(f32, f32, f32)>,
    pub(super) solids: Vec<f32>,
    pub(super) eff_vals: Vec<f32>,
}

impl RelGraph {
    /// Strictly read-only content valence conditioned on active working-memory context (if trusted).
    pub fn query_content_val(&self, content: &[u8]) -> Result<(f32, f32), CoreError> {
        let (v, c, _) = self.query_content_val_stale(content)?;
        Ok((v, c))
    }

    pub(super) fn query_content_val_stale(
        &self,
        content: &[u8],
    ) -> Result<(f32, f32, f32), CoreError> {
        val_bin_obs(content, usize::from(self.config.content_dim))?;
        let (pv, pc, p_stale) = self.plain_content_val_stale(content);
        if let Some(ch) = self.ctx_channel.as_ref() {
            return Ok(ch.query_modulated(content, pv, pc, p_stale));
        }
        Ok((pv, pc, p_stale))
    }

    /// Unified read-only belief modulation seam before action scoring (called by `query_plan`).
    fn modulate_plan_beliefs(&self, beliefs: &mut PlanBeliefs<'_>) {
        self.apply_subgoal_plan_modulation(
            beliefs.entities,
            &mut beliefs.vals,
            &mut beliefs.solids,
            &mut beliefs.eff_vals,
        );
        if let Some(sym) = self.symbol.as_ref() {
            let contents: Vec<&[u8]> = beliefs
                .entities
                .iter()
                .map(|e| e.content.as_slice())
                .collect();
            sym.modulate_entity_beliefs(
                &contents,
                self.valence_gate.authority(),
                &mut beliefs.vals,
                &mut beliefs.eff_vals,
            );
        }
    }

    /// Strictly read-only solidity belief `(score in [-1, 1], confidence in [0, 1])` for `content`.
    pub fn query_content_solid(&self, content: &[u8]) -> Result<(f32, f32), CoreError> {
        val_bin_obs(content, usize::from(self.config.content_dim))?;
        Ok(self
            .solid_mem
            .as_ref()
            .map_or((0.0, 0.0), |sm| sm.query_signed(content)))
    }

    /// Strictly read-only predicted next relation probabilities `r_{t+1}` under candidate `action`.
    pub fn query_transition(&self, rel: &[u8], action: u16) -> Result<Vec<f32>, CoreError> {
        val_bin_obs(rel, usize::from(self.config.rel_dim))?;
        val_act_id(action, self.config.num_actions)?;
        let r = usize::from(self.config.rel_dim);
        let slot = &self.slots[self.active_slot];
        let act = slot.encode_sep(
            rel,
            usize::from(action),
            r,
            self.config.mode,
            self.config.use_event_driven,
        );
        Ok(slot.predict_rel_from(&act, rel, usize::from(action), r))
    }

    /// Deterministic hash over non-chaotic entity relations for working-memory 2-step oscillation detection.
    pub(super) fn entities_state_hash(&self, entities: &[EntityObs]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut any = false;
        for e in entities {
            if self.is_entity_chaotic(e.id) {
                continue;
            }
            any = true;
            h ^= u64::from(e.id);
            h = h.wrapping_mul(0x0100_0000_01b3);
            for &b in &e.rel {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
        if any { h } else { 0 }
    }

    /// Strictly read-only deterministic zero-jitter per-action epistemic information gain on
    /// non-chaotic entities (strict priority for under-sampled actions + predictive uncertainty +
    /// tiny non-periodic tie-break `< 0.04` so `H_world` never memorizes a fixed cycle).
    pub(super) fn compute_info_gain(&self, entities: &[EntityObs]) -> Vec<f32> {
        let (r, na) = (
            usize::from(self.config.rel_dim),
            usize::from(self.config.num_actions),
        );
        let mut ig = vec![0.0f32; na];
        let Some(e0) = entities.iter().find(|e| !self.is_entity_chaotic(e.id)) else {
            return ig;
        };
        let slot = &self.slots[self.active_slot];
        for (a, dst) in ig.iter_mut().enumerate() {
            let v_cnt = slot.act_visits.get(a).copied().unwrap_or(0);
            let visit_term = if v_cnt < 6 {
                1.40 / (1.0 + 0.65 * v_cnt as f32)
            } else {
                0.0
            };
            let stall_cd = slot.act_stall_cd.get(a).copied().unwrap_or(0);
            let unc = if v_cnt < 4 && stall_cd == 0 {
                let act_cur = slot.encode_sep(
                    &e0.rel,
                    a,
                    r,
                    self.config.mode,
                    self.config.use_event_driven,
                );
                let p_cur = slot.predict_rel_from(&act_cur, &e0.rel, a, r);
                let mean_conf =
                    p_cur.iter().map(|&p| (2.0 * p - 1.0).abs()).sum::<f32>() / r.max(1) as f32;
                1.0 - mean_conf
            } else {
                0.0
            };
            let last_t = slot.act_last_tick.get(a).copied().unwrap_or(0);
            let gap_mul = if last_t > 0 && self.tick.saturating_sub(last_t) < 2 {
                0.15
            } else {
                1.0
            };
            let stall_mul = if stall_cd > 0 { 0.05 } else { 1.0 };
            let mut h = self.tick.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ ((a as u64).wrapping_add(1)).wrapping_mul(0xbf58_476d_1ce4_e5b9)
                ^ self.config.seed;
            let tie_break = 0.04 * sm_unit(&mut h);
            let inh = 0.60 * self.wm_inhibit.get(a).copied().unwrap_or(0.0);
            *dst = ((visit_term + 0.45 * unc) * gap_mul * stall_mul + tie_break - inh).max(0.0);
        }
        ig
    }

    /// Strictly read-only prospective action selection over anonymous `entities` (zero state mutation).
    /// Unifies utility, continuous epistemic information gain (`epistemic_drive`), working-memory
    /// path commitment (`wm_plan`), and motor inhibition of return (`wm_inhibit`) in one arbitration score.
    pub fn query_plan(&self, entities: &[EntityObs]) -> Result<Option<RelPlan>, CoreError> {
        self.query_plan_relational(entities, None)
    }

    /// Strictly read-only prospective action selection over anonymous `entities` plus optional
    /// directed pairwise entity relations (`pairs: Option<&[PairRelObs]>`).
    pub fn query_plan_relational(
        &self,
        entities: &[EntityObs],
        pairs: Option<&[PairRelObs]>,
    ) -> Result<Option<RelPlan>, CoreError> {
        Ok(self
            .query_plan_with_suffix_pairs(entities, pairs, true)?
            .map(|(p, _)| p))
    }

    pub(super) fn query_plan_with_suffix(
        &self,
        entities: &[EntityObs],
        apply_wm: bool,
    ) -> Result<Option<(RelPlan, Vec<u16>)>, CoreError> {
        self.query_plan_with_suffix_pairs(entities, None, apply_wm)
    }

    pub(super) fn query_plan_with_suffix_pairs(
        &self,
        entities: &[EntityObs],
        pairs: Option<&[PairRelObs]>,
        apply_wm: bool,
    ) -> Result<Option<(RelPlan, Vec<u16>)>, CoreError> {
        let (c, r, na) = (
            usize::from(self.config.content_dim),
            usize::from(self.config.rel_dim),
            usize::from(self.config.num_actions),
        );
        for e in entities {
            val_bin_obs(&e.content, c)?;
            val_bin_obs(&e.rel, r)?;
        }
        if let Some(ps) = pairs {
            for p in ps {
                val_bin_obs(&p.rel, r)?;
            }
        }
        if entities.is_empty() {
            return Ok(None);
        }
        // Pure communicative effector (`comm_vocab == num_actions`): delegate directly to `SymbolCortex`
        // (strictly read-only, with optional ablatable bidirectional grounding transfer).
        if let Some(sym) = self.symbol.as_ref()
            && sym.has_comm_actions()
            && usize::from(sym.config().comm_vocab) == na
            && let Some(se) = self.salient_entity_for_symbol(entities)
            && let Some((best_a, sc, auth)) = sym.query_comm_action_scores(
                &se.content,
                &self.act_effort,
                self.tick,
                self.config.seed,
            )
        {
            return Ok(Some((
                RelPlan {
                    best_action: best_a as u16,
                    scores: sc,
                    authority: auth,
                },
                Vec::new(),
            )));
        }
        let slot = &self.slots[self.active_slot];
        let has_ev = self.vanish_events >= 1;
        let has_sg = self.signed_mode_ready();
        let has_tool_ready = self.config.use_indirect_tool
            && pairs.is_some_and(|ps| !ps.is_empty())
            && self.tool.tool_gate.authority() >= 0.10;
        let has_tool_probe = self.config.use_active_verify
            && self.config.use_indirect_tool
            && pairs.is_some_and(|ps| !ps.is_empty())
            && !has_sg
            && !self.has_signed_mode()
            && self.tool.tool_probe_budget > 0
            && self.tool.tool_gate.authority() < 0.10
            && self.tool.tool_gate.wins >= 1;
        // In vanishing/foraging mode (`!has_sg`), require true entity-relation authority (`rel_only_auth`)
        // so fast 4-bit proprioception never masks unlearned `H_act`/`A_event` right after a slot switch;
        // in relational signed mode (Pong), proprioceptive body authority unlocks alignment immediately.
        let rel_auth = if has_sg || self.has_signed_mode() {
            slot.max_auth()
        } else {
            slot.rel_only_auth()
        };
        let can_util = rel_auth >= 0.25 && (has_ev || has_sg || has_tool_ready || has_tool_probe);
        // Opportunistic zero-jitter curiosity: spaced round-robin when `!can_util`, diagnostic
        // interleaving on high-volatility contradiction, or opportunity-cost-gated probe when under-visited.
        let min_v_slot = slot.min_act_visits();
        let high_vol = slot.mature_max_volatility() >= 0.38;
        let beta_cold = if !self.config.use_active_verify {
            0.0
        } else if !can_util {
            1.00 * self.epistemic_drive
        } else if high_vol && self.epistemic_drive >= 0.20 {
            0.45 * self.epistemic_drive
        } else if min_v_slot < 3 && self.epistemic_drive >= 0.15 {
            0.40 * self.epistemic_drive
        } else {
            0.0
        };
        if !can_util && beta_cold < 0.08 {
            // Cold-start LC-NE motor persistence when no reward has been discovered yet.
            if apply_wm
                && self.config.use_multistep_block
                && !has_sg
                && self.vanish_events == 0
                && self.wm_explore_ttl > 0
                && let Some(ae) = self.wm_explore_act
                && usize::from(ae) < na
                && self.wm_inhibit.get(usize::from(ae)).copied().unwrap_or(0.0) < 0.30
            {
                let mut sc = vec![0.0f32; na];
                sc[usize::from(ae)] = 0.20;
                return Ok(Some((
                    RelPlan {
                        best_action: ae,
                        scores: sc,
                        authority: rel_auth,
                    },
                    Vec::new(),
                )));
            }
            return Ok(None);
        }

        // Precompute read-only content valences, solidity, staleness, current state proximities, and optional passive rollouts.
        let vals: Vec<(f32, f32, f32)> = entities
            .iter()
            .map(|e| {
                self.query_content_val_stale(&e.content)
                    .unwrap_or((0.0, 0.0, 0.0))
            })
            .collect();
        let solids: Vec<f32> = if self.config.use_multistep_block {
            entities
                .iter()
                .map(|e| self.entity_solid_prob(&e.content))
                .collect()
        } else {
            vec![0.0; entities.len()]
        };
        let v_nows: Vec<f32> = entities.iter().map(|e| self.predict_v(&e.rel)).collect();
        let vs_nows: Vec<f32> = entities.iter().map(|e| self.predict_vs(&e.rel)).collect();
        let ctrl_w: Vec<f32> = if has_sg {
            (0..r).map(|k| self.ctrl_weight(k)).collect()
        } else {
            Vec::new()
        };
        let w_auth = self.world_max_auth();
        let rollouts: Vec<Option<(Vec<u8>, f32, f32, f32)>> =
            if self.config.use_world_rollout && has_sg && w_auth >= 0.45 {
                entities
                    .iter()
                    .map(|e| {
                        self.query_world_rollout(e.id, &e.rel, 8)
                            .ok()
                            .flatten()
                            .map(|(rf, rc)| {
                                let vf = self.predict_v(&rf);
                                let vsf = self.predict_vs(&rf);
                                (rf, rc, vf, vsf)
                            })
                    })
                    .collect()
            } else {
                vec![None; entities.len()]
            };
        let any_known_pos = vals.iter().any(|&(v, cf, _)| v >= 0.15 && cf >= 0.15);
        let has_sym_call = self
            .symbol
            .as_ref()
            .is_some_and(|s| s.active_call().is_some());
        // Under-explored value frontier escape: if the proximity critic has NEVER found a positive
        // entity yet and has been starving for >= 60 ticks, abstain so exploratory steps discover
        // positive utility rather than locking onto a sparse negative-only critic.
        if !has_sg
            && !any_known_pos
            && self.vanish_pos_events == 0
            && self.ticks_since_pos >= 60
            && beta_cold < 0.08
            && !self.subgoal.wm_evt.is_active()
            && !has_tool_ready
            && !has_tool_probe
            && !has_sym_call
        {
            return Ok(None);
        }
        let no_pos_ever = self.pos_events == 0 && self.vanish_pos_events == 0;
        let any_other_non_neg = (0..entities.len()).any(|j| {
            vals[j].0 > -0.15 && solids[j] < 0.25 && !self.is_entity_chaotic(entities[j].id)
        });
        let starving = !any_known_pos && self.ticks_since_pos >= 10;
        let max_neg_stale = vals
            .iter()
            .filter(|&&(v, _, _)| v <= -0.15)
            .map(|&(_, _, st)| st)
            .fold(0.0f32, f32::max);
        let eff_vals: Vec<f32> = (0..entities.len())
            .map(|ei| {
                let (v, cf, stale) = vals[ei];
                if v >= 0.10 {
                    v
                } else if v <= -0.15 {
                    if no_pos_ever && !any_other_non_neg {
                        // Never seen a positive outcome yet and no other non-negative entity exists:
                        // remain neutral rather than fleeing forever from the sole entity in the world.
                        0.0
                    } else if starving
                        && !has_sg
                        && max_neg_stale >= 0.75
                        && stale >= max_neg_stale - 0.15
                    {
                        0.38
                    } else {
                        v
                    }
                } else if !any_known_pos
                    && solids[ei] < 0.25
                    && !self.is_entity_chaotic(entities[ei].id)
                {
                    0.40 * (1.0 - cf)
                } else {
                    0.0
                }
            })
            .collect();
        let mut beliefs = PlanBeliefs {
            entities,
            vals,
            solids,
            eff_vals,
        };
        self.modulate_plan_beliefs(&mut beliefs);
        let PlanBeliefs {
            vals,
            solids,
            eff_vals,
            ..
        } = beliefs;
        let ig_scores = if beta_cold >= 0.05 {
            self.compute_info_gain(entities)
        } else {
            vec![0.0; na]
        };
        let w_u = if can_util {
            (rel_auth / 0.35).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let mut util_only = vec![0.0f32; na];
        let mut raw_util = vec![0.0f32; na];
        let mut scores = vec![0.0f32; na];
        let mut sum_neg_per_a = vec![0.0f32; na];
        let mut p_blk1 = vec![0.0f32; na];
        let mut pred_r_cache: Vec<Vec<Vec<u8>>> =
            if can_util && self.config.use_multistep_block && has_ev && !has_sg {
                vec![vec![Vec::new(); entities.len()]; na]
            } else {
                Vec::new()
            };
        let mut r1_buf = vec![0u8; r];
        for (a, sc_dst) in util_only.iter_mut().enumerate() {
            let mut best_pos = f32::NEG_INFINITY;
            let mut sum_neg = 0.0f32;
            let mut best_sign = f32::NEG_INFINITY;
            let mut max_blk = 0.0f32;
            let v_cnt = slot.act_visits.get(a).copied().unwrap_or(0);
            for (ei, e) in entities.iter().enumerate() {
                if self.is_entity_chaotic(e.id) {
                    continue;
                }
                let act_sep =
                    slot.encode_sep(&e.rel, a, r, self.config.mode, self.config.use_event_driven);
                let act_val =
                    slot.encode_val(&e.rel, a, r, self.config.mode, self.config.use_event_driven);
                if self.config.use_multistep_block && solids[ei] >= 0.25 {
                    let prox_g = (self.event_score(&e.rel) / 0.22).clamp(0.0, 1.0);
                    let pb = solids[ei] * prox_g * slot.predict_block_from(&act_sep, a);
                    if pb >= 0.35 && pb > max_blk {
                        max_blk = pb;
                    }
                }
                let pred_r = slot.predict_rel_from(&act_sep, &e.rel, a, r);
                for k in 0..r {
                    r1_buf[k] = u8::from(pred_r[k] >= 0.5);
                }
                if r1_buf == e.rel && !slot.is_passive_action(a) {
                    let pl = slot.predict_rel_lin(&e.rel, a, r);
                    for k in 0..r {
                        r1_buf[k] = u8::from(pl[k] >= 0.5);
                    }
                }
                if !pred_r_cache.is_empty() {
                    pred_r_cache[a][ei] = r1_buf.clone();
                }
                if has_ev && !has_sg {
                    let adv_direct = slot.predict_adv_from(&act_val, &e.rel, a, r);
                    let mod_conf = pred_r.iter().map(|&p| (2.0 * p - 1.0).abs()).sum::<f32>()
                        / r.max(1) as f32;
                    let v_next = self.predict_v(&r1_buf);
                    let adv_model = ((v_next - v_nows[ei]) * 5.0).clamp(-1.0, 1.0);
                    let w_mod_base = if slot.updates < 200 { 0.45 } else { 0.30 };
                    let w_mod = if v_nows[ei] >= 0.78 && adv_direct > 0.25 {
                        0.0
                    } else {
                        w_mod_base * rel_auth * mod_conf
                    };
                    let prog = ((1.0 - w_mod) * adv_direct + w_mod * adv_model).clamp(-1.0, 1.0);
                    let eff_v = eff_vals[ei];
                    if eff_v > 0.0 && can_util {
                        let prox_w = 0.35 + 0.65 * v_nows[ei];
                        let sc = eff_v * prox_w * prog;
                        if sc > best_pos {
                            best_pos = sc;
                        }
                    } else if eff_v < 0.0 && !has_sg && (can_util || v_cnt >= 1) {
                        let vn = v_nows[ei];
                        let risk = (vn * vn * vn) * (prog + 0.35).max(0.0);
                        sum_neg += 1.8 * eff_v * risk;
                    }
                }
                if has_sg && can_util {
                    let is_pass = slot.is_passive_action(a);
                    let sg_direct = if is_pass {
                        0.0
                    } else {
                        slot.predict_sign_from(&act_val, &e.rel, &ctrl_w, a, r)
                    };
                    let pred_changed = pred_r
                        .iter()
                        .zip(&e.rel)
                        .any(|(&p, &b)| (p - f32::from(b)).abs() > 0.12);
                    let mod_conf = if pred_changed {
                        pred_r.iter().map(|&p| (2.0 * p - 1.0).abs()).sum::<f32>() / r.max(1) as f32
                    } else {
                        0.0
                    };
                    let vs_next = self.predict_vs_probs(&pred_r);
                    let sg_model = if is_pass {
                        0.0
                    } else {
                        ((vs_next - vs_nows[ei]) * 8.0).clamp(-1.0, 1.0)
                    };
                    let w_mod = 0.50 * rel_auth * mod_conf;
                    let mut sg = ((1.0 - w_mod) * sg_direct + w_mod * sg_model).clamp(-1.0, 1.0);
                    if let Some((rf, rc, _, vsf)) = &rollouts[ei] {
                        let sg_f = if is_pass {
                            0.0
                        } else {
                            let act_sf = slot.encode_sep(
                                rf,
                                a,
                                r,
                                self.config.mode,
                                self.config.use_event_driven,
                            );
                            let act_vf = slot.encode_val(
                                rf,
                                a,
                                r,
                                self.config.mode,
                                self.config.use_event_driven,
                            );
                            let pr_f = slot.predict_rel_from(&act_sf, rf, a, r);
                            let pf_chg = pr_f
                                .iter()
                                .zip(rf)
                                .any(|(&p, &b)| (p - f32::from(b)).abs() > 0.12);
                            let mc_f = if pf_chg {
                                pr_f.iter().map(|&p| (2.0 * p - 1.0).abs()).sum::<f32>()
                                    / r.max(1) as f32
                            } else {
                                0.0
                            };
                            let sg_df = slot.predict_sign_from(&act_vf, rf, &ctrl_w, a, r);
                            let sg_mf =
                                ((self.predict_vs_probs(&pr_f) - vsf) * 8.0).clamp(-1.0, 1.0);
                            let wm_f = 0.50 * rel_auth * mc_f;
                            ((1.0 - wm_f) * sg_df + wm_f * sg_mf).clamp(-1.0, 1.0)
                        };
                        let ih_now = self.impact_horizon_score(&e.rel);
                        let ih_fut = self.impact_horizon_score(rf);
                        let appro_mul = if ih_fut >= 0.35 || ih_fut >= ih_now - 0.05 {
                            1.0
                        } else {
                            0.25
                        };
                        let alpha = (1.10 * w_auth * rc * appro_mul).clamp(0.0, 0.92);
                        sg = ((1.0 - alpha) * sg + alpha * sg_f).clamp(-1.0, 1.0);
                    }
                    if sg > best_sign {
                        best_sign = sg;
                    }
                }
            }
            p_blk1[a] = max_blk;
            sum_neg_per_a[a] = sum_neg;
            let pos_term = if best_pos.is_finite() { best_pos } else { 0.0 };
            let sg_term = if has_sg && best_sign.is_finite() {
                best_sign
            } else {
                0.0
            };
            let ior_pen = if apply_wm {
                0.75 * self.wm_inhibit.get(a).copied().unwrap_or(0.0)
            } else {
                0.0
            };
            raw_util[a] = w_u * (pos_term + sg_term) + sum_neg - self.act_effort[a];
            *sc_dst = raw_util[a] - ior_pen;
        }
        // Opportunistic arbitration: yield completely (`beta = 0`) whenever utility already offers a
        // clear high-value positive action (unless the slot is undergoing high-volatility contradiction).
        let (u_max, u_min) = util_only
            .iter()
            .fold((f32::NEG_INFINITY, f32::INFINITY), |(mx, mn), &s| {
                (mx.max(s), mn.min(s))
            });
        let beta = if !can_util {
            beta_cold
        } else if high_vol && self.epistemic_drive >= 0.20 {
            0.45 * self.epistemic_drive
        } else if u_max >= 0.25 && (u_max - u_min) >= 0.08 {
            0.0
        } else {
            beta_cold
        };
        for a in 0..na {
            scores[a] = util_only[a] + beta * ig_scores[a];
        }

        if let Some(ps) = pairs
            && can_util
        {
            let proposal = self
                .propose_tool_push_goal(entities, ps, &vals, &solids, &p_blk1, apply_wm)
                .or_else(|| {
                    if has_tool_probe {
                        self.propose_tool_probe_goal(
                            entities, ps, &vals, &solids, &p_blk1, apply_wm,
                        )
                    } else {
                        None
                    }
                });
            if let Some(prop) = proposal
                && let Some(plan) =
                    self.execute_goal_proposal(prop, entities, &solids, &p_blk1, apply_wm)
            {
                return Ok(Some((plan, Vec::new())));
            }
        }

        // Strictly read-only Depth-2/3 multi-entity relational imagination through `H_act` with
        // full multi-entity round-trip backtrack filtering and imagined continuation capture.
        let mut best_suffix: Vec<Vec<u16>> = vec![Vec::new(); na];
        let mut used_d2 = false;
        if !pred_r_cache.is_empty() {
            let need_d2 = p_blk1.iter().any(|&b| b >= 0.35);
            if need_d2 {
                used_d2 = true;
                let mut subset: Vec<usize> = Vec::with_capacity(4);
                if let Some((best_ti, _)) = (0..entities.len())
                    .filter(|&ei| eff_vals[ei] > 0.0)
                    .map(|ei| (ei, eff_vals[ei] * (0.35 + 0.65 * v_nows[ei])))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                {
                    subset.push(best_ti);
                }
                let mut obs_ids: Vec<(usize, f32)> = (0..entities.len())
                    .filter(|&ei| {
                        !subset.contains(&ei) && (solids[ei] >= 0.25 || eff_vals[ei] < -0.15)
                    })
                    .map(|ei| (ei, v_nows[ei]))
                    .collect();
                obs_ids.sort_by(|a, b| b.1.total_cmp(&a.1));
                for (ei, _) in obs_ids.into_iter().take(3) {
                    subset.push(ei);
                }

                if !subset.is_empty() {
                    let imm1 = scores.clone();
                    let best_ti = subset.first().copied().filter(|&ei| eff_vals[ei] > 0.0);
                    let mut r2_buf = vec![0u8; r];
                    let mut r2_cont: Vec<Vec<u8>> = vec![Vec::new(); entities.len()];
                    let mut r3_buf = vec![0u8; r];
                    for a1 in 0..na {
                        if p_blk1[a1] >= 0.45 {
                            scores[a1] = -1.25 * p_blk1[a1] - self.act_effort[a1];
                            continue;
                        }
                        if sum_neg_per_a[a1] <= -0.25 {
                            scores[a1] = imm1[a1] - 1.25 * p_blk1[a1];
                            continue;
                        }
                        let mut best_d2 = f32::NEG_INFINITY;
                        let mut win_suf: Vec<u16> = Vec::new();
                        let mut cont_ok = false;
                        for a2 in 0..na {
                            let mut pos2 = f32::NEG_INFINITY;
                            let mut neg2 = 0.0f32;
                            let mut blk2 = 0.0f32;
                            let mut all_same = true;
                            let mut ti_same = false;
                            let mut obs_same = false;
                            for &ei in &subset {
                                let r1 = &pred_r_cache[a1][ei];
                                if solids[ei] >= 0.25 {
                                    let prox_g2 = (self.event_score(r1) / 0.22).clamp(0.0, 1.0);
                                    if prox_g2 > 0.0 {
                                        let act_s2 = slot.encode_sep(
                                            r1,
                                            a2,
                                            r,
                                            self.config.mode,
                                            self.config.use_event_driven,
                                        );
                                        let pb = solids[ei]
                                            * prox_g2
                                            * slot.predict_block_from(&act_s2, a2);
                                        if pb >= 0.35 && pb > blk2 {
                                            blk2 = pb;
                                        }
                                    }
                                }
                                let act_s2 = slot.encode_sep(
                                    r1,
                                    a2,
                                    r,
                                    self.config.mode,
                                    self.config.use_event_driven,
                                );
                                let pr2 = slot.predict_rel_from(&act_s2, r1, a2, r);
                                for k in 0..r {
                                    r2_buf[k] = u8::from(pr2[k] >= 0.5);
                                }
                                if r2_buf.as_slice() == r1.as_slice() && !slot.is_passive_action(a2)
                                {
                                    let pl2 = slot.predict_rel_lin(r1, a2, r);
                                    for k in 0..r {
                                        r2_buf[k] = u8::from(pl2[k] >= 0.5);
                                    }
                                }
                                if a2 == a1 {
                                    r2_cont[ei] = r2_buf.clone();
                                }
                                let eq0 = r2_buf == entities[ei].rel;
                                if !eq0 {
                                    all_same = false;
                                }
                                if best_ti == Some(ei) && eq0 {
                                    ti_same = true;
                                }
                                if solids[ei] >= 0.25 && eq0 {
                                    obs_same = true;
                                }
                                let eff_v = eff_vals[ei];
                                if eff_v != 0.0 {
                                    let v1 = self.predict_v(r1);
                                    let act_v2 = slot.encode_val(
                                        r1,
                                        a2,
                                        r,
                                        self.config.mode,
                                        self.config.use_event_driven,
                                    );
                                    let prog2 = slot.predict_adv_from(&act_v2, r1, a2, r);
                                    if eff_v > 0.0 {
                                        let sc2 = eff_v * (0.35 + 0.65 * v1) * prog2;
                                        if sc2 > pos2 {
                                            pos2 = sc2;
                                        }
                                    } else {
                                        let risk2 = (v1 * v1 * v1) * (prog2 + 0.35).max(0.0);
                                        neg2 += 1.8 * eff_v * risk2;
                                    }
                                }
                            }
                            let is_backtrack = all_same || (ti_same && obs_same);
                            if a2 == a1 && blk2 < 0.45 && !is_backtrack {
                                cont_ok = true;
                            }
                            if is_backtrack {
                                continue;
                            }
                            let p2 = if pos2.is_finite() { pos2 } else { 0.0 };
                            // Detour-unlock bonus strictly for non-retreating orthogonal sidesteps (`imm1[a1] >= -0.15`).
                            let unlock2 = if imm1[a1] >= -0.15
                                && blk2 < 0.35
                                && p_blk1[a2] >= 0.35
                                && imm1[a2] > 0.0
                                && p2 > 0.0
                            {
                                0.35 + 0.50 * imm1[a2]
                            } else {
                                0.0
                            };
                            let s2 = if blk2 >= 0.45 {
                                -1.10 * blk2
                            } else {
                                p2 + unlock2 + neg2 - 1.10 * blk2
                            };
                            if s2 > best_d2 {
                                best_d2 = s2;
                                win_suf = if unlock2 > 0.0 {
                                    vec![a2 as u16]
                                } else {
                                    Vec::new()
                                };
                            }
                        }
                        if cont_ok && imm1[a1] >= -0.15 {
                            for a3 in 0..na {
                                let mut pos3 = f32::NEG_INFINITY;
                                let mut neg3 = 0.0f32;
                                let mut blk3 = 0.0f32;
                                let mut bt3 = false;
                                for &ei in &subset {
                                    let r2 = &r2_cont[ei];
                                    if r2.is_empty() {
                                        continue;
                                    }
                                    if solids[ei] >= 0.25 {
                                        let prox_g3 = (self.event_score(r2) / 0.22).clamp(0.0, 1.0);
                                        if prox_g3 > 0.0 {
                                            let act_s3 = slot.encode_sep(
                                                r2,
                                                a3,
                                                r,
                                                self.config.mode,
                                                self.config.use_event_driven,
                                            );
                                            let pb = solids[ei]
                                                * prox_g3
                                                * slot.predict_block_from(&act_s3, a3);
                                            if pb >= 0.35 && pb > blk3 {
                                                blk3 = pb;
                                            }
                                        }
                                    }
                                    let eff_v = eff_vals[ei];
                                    if eff_v != 0.0 {
                                        if best_ti == Some(ei) {
                                            let act_s3 = slot.encode_sep(
                                                r2,
                                                a3,
                                                r,
                                                self.config.mode,
                                                self.config.use_event_driven,
                                            );
                                            let pr3 = slot.predict_rel_from(&act_s3, r2, a3, r);
                                            for k in 0..r {
                                                r3_buf[k] = u8::from(pr3[k] >= 0.5);
                                            }
                                            if r3_buf.as_slice() == r2.as_slice()
                                                && !slot.is_passive_action(a3)
                                            {
                                                let pl3 = slot.predict_rel_lin(r2, a3, r);
                                                for k in 0..r {
                                                    r3_buf[k] = u8::from(pl3[k] >= 0.5);
                                                }
                                            }
                                            if r3_buf == pred_r_cache[a1][ei]
                                                || r3_buf == entities[ei].rel
                                            {
                                                bt3 = true;
                                            }
                                        }
                                        let v2 = self.predict_v(r2);
                                        let act_v3 = slot.encode_val(
                                            r2,
                                            a3,
                                            r,
                                            self.config.mode,
                                            self.config.use_event_driven,
                                        );
                                        let prog3 = slot.predict_adv_from(&act_v3, r2, a3, r);
                                        if eff_v > 0.0 {
                                            let sc3 = eff_v * (0.35 + 0.65 * v2) * prog3;
                                            if sc3 > pos3 {
                                                pos3 = sc3;
                                            }
                                        } else {
                                            let risk3 = (v2 * v2 * v2) * (prog3 + 0.35).max(0.0);
                                            neg3 += 1.8 * eff_v * risk3;
                                        }
                                    }
                                }
                                if bt3 || blk3 >= 0.45 {
                                    continue;
                                }
                                let p3 = if pos3.is_finite() { pos3 } else { 0.0 };
                                let unlock3 = if blk3 < 0.35
                                    && p_blk1[a3] >= 0.35
                                    && imm1[a3] > 0.0
                                    && p3 > 0.0
                                {
                                    0.30 + 0.45 * imm1[a3]
                                } else {
                                    0.0
                                };
                                let s3 = 0.85 * (p3 + unlock3 + neg3 - 1.10 * blk3);
                                if s3 > best_d2 {
                                    best_d2 = s3;
                                    win_suf = if unlock3 > 0.0 {
                                        vec![a1 as u16, a3 as u16]
                                    } else {
                                        Vec::new()
                                    };
                                }
                            }
                        }
                        let d2_term = if best_d2.is_finite() { best_d2 } else { 0.0 };
                        let ior_pen = if apply_wm {
                            0.75 * self.wm_inhibit.get(a1).copied().unwrap_or(0.0)
                        } else {
                            0.0
                        };
                        scores[a1] = 0.45 * imm1[a1] + 0.90 * d2_term - 1.25 * p_blk1[a1] - ior_pen;
                        best_suffix[a1] = win_suf;
                    }
                }
            } else {
                for a in 0..na {
                    scores[a] -= 1.25 * p_blk1[a];
                }
            }
        }
        // Top-down working-memory path commitment bias (automatically yields on unexpected block,
        // close hazard, inhibition of return, or immediate adjacent positive target!).
        if apply_wm
            && can_util
            && !has_sg
            && self.wm_plan_ttl > 0
            && let Some(&a_wm) = self.wm_plan.first()
        {
            let ai = usize::from(a_wm);
            if ai < na {
                let wm_safe = p_blk1[ai] < 0.35
                    && sum_neg_per_a[ai] > -0.25
                    && self.wm_inhibit.get(ai).copied().unwrap_or(0.0) < 0.30;
                let immediate_goal =
                    (0..entities.len()).any(|ei| eff_vals[ei] >= 0.50 && v_nows[ei] >= 0.88);
                if wm_safe && !immediate_goal {
                    scores[ai] += 0.55;
                }
            }
        }
        let (mut bi, mut mx, mut mn) = (0usize, f32::NEG_INFINITY, f32::INFINITY);
        for (i, &s) in scores.iter().enumerate() {
            if s > mx {
                mx = s;
                bi = i;
            }
            if s < mn {
                mn = s;
            }
        }
        let raw_mx = raw_util.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let wm_active_plan =
            apply_wm && can_util && !has_sg && self.wm_plan_ttl > 0 && !self.wm_plan.is_empty();
        // Prevent motor IOR (`wm_inhibit`) from trapping the agent in an endless corner loop
        // during starvation (`ticks_since_pos >= 40`) in unvisited quadrants where raw utility
        // offers no positive pull and no nearby hazard requires avoidance.
        let raw_no_gradient = !used_d2
            && !has_sg
            && beta < 0.05
            && !wm_active_plan
            && self.ticks_since_pos >= 40
            && raw_mx <= 0.025
            && sum_neg_per_a.iter().all(|&x| x > -0.10);
        if mx - mn <= 0.015 || raw_no_gradient {
            if apply_wm
                && self.config.use_multistep_block
                && !has_sg
                && self.vanish_events == 0
                && self.wm_explore_ttl > 0
                && let Some(ae) = self.wm_explore_act
                && usize::from(ae) < na
                && self.wm_inhibit.get(usize::from(ae)).copied().unwrap_or(0.0) < 0.30
                && p_blk1[usize::from(ae)] < 0.35
                && sum_neg_per_a[usize::from(ae)] > -0.25
            {
                let mut sc = vec![0.0f32; na];
                sc[usize::from(ae)] = 0.20;
                return Ok(Some((
                    RelPlan {
                        best_action: ae,
                        scores: sc,
                        authority: rel_auth,
                    },
                    Vec::new(),
                )));
            }
            return Ok(None);
        }
        let suf = if used_d2 {
            best_suffix[bi].clone()
        } else {
            Vec::new()
        };
        Ok(Some((
            RelPlan {
                best_action: bi as u16,
                scores,
                authority: rel_auth,
            },
            suf,
        )))
    }

    /// Unified lower-layer ("HOW") executor for upper-layer [`GoalProposal`]s.
    /// For `ReachPose`, jointly propagates `(rel(self, target), rel(self, near_walls<=3))` through
    /// `H_act` with fixed beam width `K = 2` over `step = 2..=6` (ZERO `HashSet`, ZERO `VecDeque`!).
    fn execute_goal_proposal(
        &self,
        proposal: GoalProposal,
        entities: &[EntityObs],
        solids: &[f32],
        p_blk1: &[f32],
        apply_wm: bool,
    ) -> Option<RelPlan> {
        let (r, na) = (
            usize::from(self.config.rel_dim),
            usize::from(self.config.num_actions),
        );
        let (mode, ed) = (self.config.mode, self.config.use_event_driven);
        let slot = &self.slots[self.active_slot];
        match proposal {
            GoalProposal::ExecuteAction {
                action,
                weight,
                authority,
            } => {
                let ior = if apply_wm {
                    0.75 * self.wm_inhibit.get(action).copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                let mut scores = vec![-0.10f32; na];
                scores[action] = weight - self.act_effort[action] - ior;
                Some(RelPlan {
                    best_action: action as u16,
                    scores,
                    authority,
                })
            }
            GoalProposal::BufferAction {
                entity_idx,
                avoid_action,
                weight,
                authority,
            } => {
                let ea_rel: &[u8] = &entities[entity_idx].rel;
                let mut scores = vec![-1.20f32; na];
                let mut best: Option<(usize, f32)> = None;
                for a in 0..na {
                    if a == avoid_action || p_blk1[a] >= 0.45 {
                        continue;
                    }
                    if self.is_push_ready_pose(slot, ea_rel, a).0 {
                        continue;
                    }
                    let ior = if apply_wm {
                        0.75 * self.wm_inhibit.get(a).copied().unwrap_or(0.0)
                    } else {
                        0.0
                    };
                    let sc = weight - self.act_effort[a] - ior;
                    scores[a] = sc;
                    if best.is_none_or(|(_, bs)| sc > bs) {
                        best = Some((a, sc));
                    }
                }
                best.map(|(bi, _)| RelPlan {
                    best_action: bi as u16,
                    scores,
                    authority,
                })
            }
            GoalProposal::ReachPose {
                entity_idx,
                desired_action,
                weight,
                authority,
            } => {
                let ea_rel: &[u8] = &entities[entity_idx].rel;
                let pose_potential = |r_sa: &[u8]| -> f32 {
                    let (rdy, sim) = self.is_push_ready_pose(slot, r_sa, desired_action);
                    let v_prox = self.predict_v(r_sa);
                    if rdy {
                        1.60 + 0.40 * sim
                    } else if slot.push_pose_n[desired_action] >= 1 {
                        0.75 * sim + 0.40 * v_prox
                    } else {
                        let av = slot.encode_val(r_sa, desired_action, r, mode, ed);
                        let adv_p = slot.predict_adv_from(&av, r_sa, desired_action, r);
                        0.55 * adv_p + 0.50 * v_prox
                    }
                };
                let hits_wrong = |r_sa: &[u8], a: usize| -> bool {
                    a != desired_action && self.is_push_ready_pose(slot, r_sa, a).0
                };
                // Reuse the exact same nearest-3 solid obstacle subset as D2/D3 contact detour (`RG6a`).
                let mut wall_cands: Vec<(usize, f32)> = entities
                    .iter()
                    .enumerate()
                    .filter(|&(wi, _)| wi != entity_idx && solids[wi] >= 0.25)
                    .map(|(wi, ew)| (wi, self.predict_v(&ew.rel)))
                    .collect();
                wall_cands.sort_by(|a, b| b.1.total_cmp(&a.1));
                let init_walls: Vec<(Vec<u8>, f32)> = wall_cands
                    .into_iter()
                    .take(3)
                    .map(|(wi, _)| (entities[wi].rel.clone(), solids[wi]))
                    .collect();
                let wall_blocks = |walls: &[(Vec<u8>, f32)], a: usize| -> bool {
                    walls.iter().any(|(rw, sw)| {
                        let prox_g = (self.event_score(rw) / 0.22).clamp(0.0, 1.0);
                        if prox_g <= 0.0 {
                            return false;
                        }
                        let act_s = slot.encode_sep(rw, a, r, mode, ed);
                        *sw * prox_g * slot.predict_block_from(&act_s, a) >= 0.35
                    })
                };
                let step_walls = |walls: &[(Vec<u8>, f32)], a: usize| -> Vec<(Vec<u8>, f32)> {
                    walls
                        .iter()
                        .map(|(rw, sw)| (self.imagine_step_rel(slot, rw, a), *sw))
                        .collect()
                };

                struct BeamNode {
                    r_tgt: Vec<u8>,
                    r_prev: Vec<u8>,
                    walls: Vec<(Vec<u8>, f32)>,
                    last_a: usize,
                }

                let pot0 = pose_potential(ea_rel);
                let mut scores = vec![-1.20f32; na];
                let mut goal_hit: Option<(usize, usize)> = None;
                let mut best_branch_pot = vec![f32::NEG_INFINITY; na];

                for a1 in 0..na {
                    if p_blk1[a1] >= 0.45 || hits_wrong(ea_rel, a1) {
                        scores[a1] = -1.20 - self.act_effort[a1];
                        continue;
                    }
                    let av1 = slot.encode_val(ea_rel, a1, r, mode, ed);
                    let adv1 = slot.predict_adv_from(&av1, ea_rel, a1, r);
                    let r1 = self.imagine_orbit_step_rel(slot, ea_rel, a1);
                    if r1 == ea_rel {
                        best_branch_pot[a1] = 0.65 * adv1;
                        continue;
                    }
                    let (rdy1, _) = self.is_push_ready_pose(slot, &r1, desired_action);
                    let p1 = pose_potential(&r1);
                    best_branch_pot[a1] = (p1 - pot0).max(0.50 * adv1);
                    if rdy1 {
                        goal_hit = Some((a1, 1));
                        break;
                    }
                    if !self.config.use_tool_rollout {
                        continue;
                    }
                    // Fixed beam width `K = 2`, horizon `step = 2..=6` (zero HashSet, zero VecDeque).
                    let mut beam: Vec<BeamNode> = vec![BeamNode {
                        r_tgt: r1,
                        r_prev: ea_rel.to_vec(),
                        walls: step_walls(&init_walls, a1),
                        last_a: a1,
                    }];
                    let mut disc = 0.90f32;
                    for step in 2..=6usize {
                        if beam.is_empty() || goal_hit.is_some_and(|(_, glen)| glen <= step) {
                            break;
                        }
                        let mut hit_ready = false;
                        // Top-2 distinct candidates: (parent_idx, action, r_next, pot_n, sel_score)
                        let mut top2: Vec<(usize, usize, Vec<u8>, f32, f32)> =
                            Vec::with_capacity(3);
                        for (bi_n, node) in beam.iter().enumerate() {
                            for an in 0..na {
                                if hits_wrong(&node.r_tgt, an) || wall_blocks(&node.walls, an) {
                                    continue;
                                }
                                let rn = self.imagine_orbit_step_rel(slot, &node.r_tgt, an);
                                if rn == node.r_tgt || rn == node.r_prev || rn.as_slice() == ea_rel
                                {
                                    continue;
                                }
                                if self.is_push_ready_pose(slot, &rn, desired_action).0 {
                                    hit_ready = true;
                                    break;
                                }
                                let pn = pose_potential(&rn);
                                let sel = pn + if an == node.last_a { 0.10 } else { 0.0 };
                                if let Some(ex) = top2.iter_mut().find(|c| c.2 == rn) {
                                    if sel > ex.4 {
                                        *ex = (bi_n, an, rn, pn, sel);
                                    }
                                } else {
                                    top2.push((bi_n, an, rn, pn, sel));
                                    top2.sort_by(|x, y| y.4.total_cmp(&x.4));
                                    if top2.len() > 2 {
                                        top2.pop();
                                    }
                                }
                            }
                            if hit_ready {
                                break;
                            }
                        }
                        if hit_ready {
                            if goal_hit.is_none_or(|(_, glen)| step < glen) {
                                goal_hit = Some((a1, step));
                            }
                            break;
                        }
                        if top2.is_empty() {
                            break;
                        }
                        let mut next_beam = Vec::with_capacity(top2.len());
                        for (pi_n, an, rn, pn, _) in top2 {
                            let val_n = disc * (pn - pot0);
                            if val_n > best_branch_pot[a1] {
                                best_branch_pot[a1] = val_n;
                            }
                            let par = &beam[pi_n];
                            next_beam.push(BeamNode {
                                r_tgt: rn,
                                r_prev: par.r_tgt.clone(),
                                walls: step_walls(&par.walls, an),
                                last_a: an,
                            });
                        }
                        beam = next_beam;
                        disc *= 0.90;
                    }
                }

                if let Some((a_win, _)) = goal_hit {
                    for a in 0..na {
                        let ior = if apply_wm {
                            0.75 * self.wm_inhibit.get(a).copied().unwrap_or(0.0)
                        } else {
                            0.0
                        };
                        if a == a_win {
                            scores[a] = (1.05 * weight).max(0.35) - self.act_effort[a] - ior;
                        } else if best_branch_pot[a].is_finite() {
                            scores[a] = 0.25 * weight * best_branch_pot[a].clamp(-1.0, 1.0)
                                - self.act_effort[a]
                                - ior;
                        } else {
                            scores[a] = -1.20 - self.act_effort[a];
                        }
                    }
                } else {
                    for a1 in 0..na {
                        if !best_branch_pot[a1].is_finite() {
                            continue;
                        }
                        let ior = if apply_wm {
                            0.75 * self.wm_inhibit.get(a1).copied().unwrap_or(0.0)
                        } else {
                            0.0
                        };
                        scores[a1] = weight * best_branch_pot[a1] - self.act_effort[a1] - ior;
                    }
                }
                let (mut bi, mut mx, mut mn) = (0usize, f32::NEG_INFINITY, f32::INFINITY);
                for (i, &s) in scores.iter().enumerate() {
                    if s > mx {
                        mx = s;
                        bi = i;
                    }
                    if s < mn {
                        mn = s;
                    }
                }
                if mx - mn <= 0.01 {
                    return None;
                }
                Some(RelPlan {
                    best_action: bi as u16,
                    scores,
                    authority,
                })
            }
        }
    }

    /// Strictly read-only epistemic introspection view (active motor information gain or
    /// Noisy-TV-immune frontier entity curiosity; motor verification is natively unified inside
    /// [`RelGraph::query_plan`] with zero hard motor lock).
    pub fn query_curiosity(
        &self,
        entities: &[EntityObs],
    ) -> Result<Option<RelCuriosityPlan>, CoreError> {
        let (c, r) = (
            usize::from(self.config.content_dim),
            usize::from(self.config.rel_dim),
        );
        for e in entities {
            val_bin_obs(&e.content, c)?;
            val_bin_obs(&e.rel, r)?;
        }
        if !self.config.use_active_verify || entities.is_empty() {
            return Ok(None);
        }
        if self.epistemic_active && self.epistemic_drive >= 0.15 {
            let ig = self.compute_info_gain(entities);
            if let Some((best_a, &best_s)) = ig.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))
                && best_s > 0.0
            {
                return Ok(Some(RelCuriosityPlan {
                    kind: RelCuriosityKind::VerifyMotor,
                    action: best_a as u16,
                    target_entity_id: None,
                    score: best_s,
                }));
            }
        }
        let slot = &self.slots[self.active_slot];
        if slot.max_auth() >= 0.50 && self.vanish_events >= 1 && !self.has_signed_mode() {
            let vals: Vec<(f32, f32, f32)> = entities
                .iter()
                .map(|e| {
                    self.query_content_val_stale(&e.content)
                        .unwrap_or((0.0, 0.0, 0.0))
                })
                .collect();
            let any_known_pos = vals.iter().any(|&(v, cf, _)| v >= 0.15 && cf >= 0.15);
            if !any_known_pos {
                let probe_ent = entities
                    .iter()
                    .enumerate()
                    .filter(|&(ei, e)| {
                        let (v, cf, _) = vals[ei];
                        v.abs() < 0.15
                            && cf < 0.20
                            && self.entity_solid_prob(&e.content) < 0.25
                            && !self.is_entity_chaotic(e.id)
                    })
                    .max_by(|&(i, _), &(j, _)| {
                        self.predict_v(&entities[i].rel)
                            .total_cmp(&self.predict_v(&entities[j].rel))
                    });
                if let Some((_, tgt)) = probe_ent
                    && let Some(plan) = self.query_plan(entities)?
                {
                    return Ok(Some(RelCuriosityPlan {
                        kind: RelCuriosityKind::ProbeEntity,
                        action: plan.best_action,
                        target_entity_id: Some(tgt.id),
                        score: plan.scores[usize::from(plan.best_action)],
                    }));
                }
            }
        }
        Ok(None)
    }
}
