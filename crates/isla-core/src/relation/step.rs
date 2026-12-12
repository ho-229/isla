//! Online single-step causal learning loop (`step_with_symbol`), solid-blocking discovery,
//! post-step continuity maintenance, and LRU motor-slot switching for [`super::RelGraph`].

use super::slot::MotorSlot;
use super::tool::ToolStepInfo;
use super::{
    BG_ALPHA, ELIG_LAMBDA, ELIG_LEN, EV_ALPHA, EntityObs, H_ACT, LR_ACT_REL, LR_ADV, LR_LIN, LR_V,
    PairRelObs, RelGraph, RelStepOut, SUCC_GAMMA, TrackedPrev,
};
use crate::CoreError;
use crate::authority::AuthorityGate;
use crate::ops::{brier_scaled, val_bin_obs};
use crate::symbol::SymbolCall;

impl RelGraph {
    /// Advance `RelGraph` by one physical step with strictly legal learner inputs.
    pub fn step(
        &mut self,
        entities: Option<&[EntityObs]>,
        context: Option<&[u8]>,
        prev_action: Option<u16>,
        utility: f32,
        effort: f32,
        learn: bool,
    ) -> Result<RelStepOut, CoreError> {
        self.step_with_proprio(entities, context, None, prev_action, utility, effort, learn)
    }

    /// Advance `RelGraph` by one physical step with optional proprioceptive self-change bits
    /// (competes action-conditioned motor prediction vs passive baseline strictly inside `MotorSlot`,
    /// completely isolated from `V(rel)` and `A(rel, a)` so previous actions never leak into state value!).
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_proprio(
        &mut self,
        entities: Option<&[EntityObs]>,
        context: Option<&[u8]>,
        proprio: Option<&[u8]>,
        prev_action: Option<u16>,
        utility: f32,
        effort: f32,
        learn: bool,
    ) -> Result<RelStepOut, CoreError> {
        self.step_relational(
            entities,
            None,
            context,
            proprio,
            prev_action,
            utility,
            effort,
            learn,
        )
    }

    /// Advance `RelGraph` by one physical step with optional directed pairwise entity relations
    /// (`pairs: Option<&[PairRelObs]>`), optional external context, and optional proprioception.
    #[allow(clippy::too_many_arguments)]
    pub fn step_relational(
        &mut self,
        entities: Option<&[EntityObs]>,
        pairs: Option<&[PairRelObs]>,
        context: Option<&[u8]>,
        proprio: Option<&[u8]>,
        prev_action: Option<u16>,
        utility: f32,
        effort: f32,
        learn: bool,
    ) -> Result<RelStepOut, CoreError> {
        self.step_with_symbol(
            entities,
            pairs,
            context,
            proprio,
            None,
            prev_action,
            utility,
            effort,
            learn,
        )
    }

    /// Advance `RelGraph` by one physical step with full multimodal legal inputs, including an
    /// optional anonymous [`SymbolCall`] (zero oracle labels, zero shared weights).
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_symbol(
        &mut self,
        entities: Option<&[EntityObs]>,
        pairs: Option<&[PairRelObs]>,
        context: Option<&[u8]>,
        proprio: Option<&[u8]>,
        symbol_call: Option<SymbolCall>,
        prev_action: Option<u16>,
        utility: f32,
        effort: f32,
        learn: bool,
    ) -> Result<RelStepOut, CoreError> {
        self.validate_inputs(entities, context, prev_action, utility, effort)?;
        if let Some(call) = symbol_call {
            let Some(sym) = self.symbol.as_ref() else {
                return Err(CoreError::InvalidAction {
                    action: call.primary,
                    num_actions: 0,
                });
            };
            sym.validate_call(call)?;
        }
        if let Some(ps) = pairs {
            let r = usize::from(self.config.rel_dim);
            for p in ps {
                val_bin_obs(&p.rel, r)?;
            }
        }
        if let Some(pr) = proprio {
            let pd = usize::from(self.config.proprio_dim);
            if pd == 0 {
                return Err(CoreError::LengthMismatch {
                    expected: 0,
                    got: pr.len(),
                });
            }
            val_bin_obs(pr, pd)?;
        }
        self.tick = self.tick.saturating_add(1);
        self.slot_switch_cd = self.slot_switch_cd.saturating_sub(1);
        let Some(ents) = entities else {
            self.clear_continuity();
            return Ok(RelStepOut {
                tick: self.tick,
                transition_valid: false,
                action_transition_valid: false,
                motor_slot: self.active_slot,
                motor_slots_total: self.slots.len(),
                rel_max_auth: self.rel_max_auth(),
                valence_auth: self.valence_gate.authority(),
                context_auth: self.context_auth(),
                high_conf_error: false,
                rel_retracted: false,
            });
        };
        if utility > 0.0 {
            self.ticks_since_pos = 0;
        } else {
            self.ticks_since_pos = self.ticks_since_pos.saturating_add(1);
        }
        if !self.has_prev {
            self.attach_opening_frame(ents, context, symbol_call);
            if let Some(ps) = pairs {
                self.tool.prev_pairs = ps.to_vec();
            }
            return Ok(RelStepOut {
                tick: self.tick,
                transition_valid: false,
                action_transition_valid: false,
                motor_slot: self.active_slot,
                motor_slots_total: self.slots.len(),
                rel_max_auth: self.rel_max_auth(),
                valence_auth: self.valence_gate.authority(),
                context_auth: self.context_auth(),
                high_conf_error: false,
                rel_retracted: false,
            });
        }

        let (r, na, mode, ed) = (
            usize::from(self.config.rel_dim),
            usize::from(self.config.num_actions),
            self.config.mode,
            self.config.use_event_driven,
        );
        let atv = prev_action.is_some();
        let mut hce = false;
        let mut rel_retracted = false;

        // 1. Update background relation stats and match `prev_entities -> ents` by transient handle `id`.
        let mut matched: Vec<(usize, usize)> = Vec::new();
        let mut vanished: Vec<usize> = Vec::new();
        for (pi, pe) in self.prev_entities.iter().enumerate() {
            if let Some(ci) = ents.iter().position(|e| e.id == pe.id) {
                matched.push((pi, ci));
            } else {
                vanished.push(pi);
            }
        }
        if learn && utility == 0.0 {
            for e in ents {
                for (bg, &b) in self.bg_rel.iter_mut().zip(&e.rel) {
                    *bg = (1.0 - BG_ALPHA) * *bg + BG_ALPHA * f32::from(b);
                }
            }
        }

        let cur_state_hash_pre = self.entities_state_hash(ents);
        let self_stalled_pre = if let Some(a) = prev_action
            && utility == 0.0
            && vanished.is_empty()
        {
            let ai = usize::from(a);
            let pd = usize::from(self.config.proprio_dim);
            let slot = &self.slots[self.active_slot];
            if pd > 0 {
                let exp_move = slot.w_proprio[ai * pd..(ai + 1) * pd]
                    .iter()
                    .any(|&w| w >= 0.72);
                exp_move && proprio.is_some_and(|pr| pr.iter().all(|&b| b == 0))
            } else {
                let exp_move = slot.act_moved_cnt[ai] >= 2;
                let any_non_chaotic = matched
                    .iter()
                    .any(|&(pi, _)| !self.prev_entities[pi].is_chaotic());
                let all_unchanged = !matched.is_empty()
                    && matched
                        .iter()
                        .filter(|&&(pi, _)| {
                            !any_non_chaotic || !self.prev_entities[pi].is_chaotic()
                        })
                        .all(|&(pi, ci)| self.prev_entities[pi].rel == ents[ci].rel);
                // Repeated identical state hash under the SAME executed action (`3` frames)
                // catches outer-border stalls even when every entity sits in a coarse `d >= 5` bin.
                let same_act_stuck = self.wm_prev_act == Some(a)
                    && cur_state_hash_pre != 0
                    && cur_state_hash_pre == self.wm_prev_state_hash
                    && cur_state_hash_pre == self.wm_prev2_state_hash;
                // Only filter coarse peripheral bins (`d >= 5`) when `wm_evt` is active or every
                // entity sits far from contact (`ev < 0.20 && V < 0.35`); nearby entities (`d <= 3`)
                // always report immediate 1-step wall stalls cleanly (preserving `RG6a` detours).
                let any_expected_change = same_act_stuck
                    || slot.rel_only_auth() < 0.25
                    || matched.iter().any(|&(pi, _)| {
                        let pe = &self.prev_entities[pi];
                        if any_non_chaotic && pe.is_chaotic() {
                            return false;
                        }
                        let close_enough = if self.subgoal.wm_evt.is_active() {
                            (self.has_contact_peak_bits(&pe.rel)
                                && self.event_score(&pe.rel) >= 0.30)
                                || self.predict_v(&pe.rel) >= 0.78
                        } else {
                            self.event_score(&pe.rel) >= 0.20 || self.predict_v(&pe.rel) >= 0.35
                        };
                        if close_enough {
                            return true;
                        }
                        let act_s = slot.encode_sep(&pe.rel, ai, r, mode, ed);
                        let pr = slot.predict_rel_from(&act_s, &pe.rel, ai, r);
                        pr.iter()
                            .zip(&pe.rel)
                            .any(|(&p, &b)| (p >= 0.5) != (b == 1) && (2.0 * p - 1.0).abs() >= 0.35)
                    });
                exp_move && all_unchanged && any_expected_change
            }
        } else {
            false
        };
        let proprio_moved_pre = proprio.is_some_and(|pr| pr.iter().any(|&b| b != 0));
        let tool_info = if let Some(ps) = pairs {
            self.update_indirect_tool_step(
                ents,
                ps,
                &matched,
                prev_action,
                self_stalled_pre,
                proprio_moved_pre,
                utility,
                learn,
            )
        } else {
            ToolStepInfo {
                pushed_tool_id: None,
                pushed_tool_prev_idx: None,
                any_tool_hce: false,
            }
        };
        hce |= tool_info.any_tool_hce;

        // 2. Utility & Content / Event-Relation / Symbol learning.
        if utility != 0.0
            && let Some(sym) = self.symbol.as_mut()
        {
            hce |= sym.observe_comm_action_outcome(self.tick, prev_action, utility, learn);
        }
        if utility == 0.0 && learn && self.symbol.is_some() {
            if let Some(call) = symbol_call
                && ents.len() == 1
                && !self.is_entity_chaotic(ents[0].id)
                && let Some(sym) = self.symbol.as_mut()
            {
                // Fresh incoming call on tick `t` co-occurs with current unambiguous entity `ents[0]`.
                let sym_ref = call.secondary.unwrap_or(call.primary);
                sym.observe_grounding_event(
                    self.tick,
                    call.speaker_id,
                    sym_ref,
                    &ents[0].content,
                    true,
                );
            } else if !vanished.is_empty() {
                // Vanishing contact during `t-1 -> t` pairs strictly with prior `wm_call` (never a new tick-`t` scene call).
                if let Some(pi) = vanished.iter().copied().max_by(|&a, &b| {
                    self.event_score(&self.prev_entities[a].rel)
                        .total_cmp(&self.event_score(&self.prev_entities[b].rel))
                        .then_with(|| self.prev_entities[a].age.cmp(&self.prev_entities[b].age))
                }) && !self.prev_entities[pi].is_chaotic()
                {
                    let pe_ct = self.prev_entities[pi].content.clone();
                    if let Some(sym) = self.symbol.as_mut()
                        && let Some(call) = sym.active_call()
                    {
                        let sym_ref = call.secondary.unwrap_or(call.primary);
                        sym.observe_grounding_event(
                            self.tick,
                            call.speaker_id,
                            sym_ref,
                            &pe_ct,
                            true,
                        );
                    }
                }
            }
        }
        let mut is_vanish_pickup_event = false;
        let mut attributed_prev_idx: Option<usize> = None;
        let indirect_u_hce = self.try_indirect_utility_attribution(
            ents,
            &vanished,
            prev_action,
            utility,
            &tool_info,
            learn,
        );
        if let Some(ihce) = indirect_u_hce {
            hce |= ihce;
        } else if utility != 0.0 {
            let vanished_hit = if !vanished.is_empty() {
                vanished.iter().copied().max_by(|&a, &b| {
                    let (ea, eb) = (
                        self.event_score(&self.prev_entities[a].rel),
                        self.event_score(&self.prev_entities[b].rel),
                    );
                    let (ha, hb) = (ea > 0.15, eb > 0.15);
                    ha.cmp(&hb)
                        .then_with(|| ea.total_cmp(&eb))
                        .then_with(|| self.prev_entities[a].age.cmp(&self.prev_entities[b].age))
                })
            } else {
                None
            };
            // In pixel arenas where a consumed stationary target (e.g. a respawned Door) re-appears
            // close enough to keep the same visual track ID, detect its sudden respawn jump at contact!
            let jumped_contact_hit = if vanished_hit.is_none()
                && self.config.use_subgoal
                && self.subgoal.wm_evt.is_active()
                && !self.has_signed_mode()
            {
                matched
                    .iter()
                    .copied()
                    .filter(|&(pi, ci)| {
                        let pe = &self.prev_entities[pi];
                        if pe.is_chaotic() || pe.passive_clk > 2 {
                            return false;
                        }
                        let ham = pe
                            .rel
                            .iter()
                            .zip(&ents[ci].rel)
                            .filter(|&(&x, &y)| x != y)
                            .count();
                        let ev0 = self.event_score(&pe.rel);
                        let ev1 = self.event_score(&ents[ci].rel);
                        ham >= 3
                            || (ev0 >= 0.35 && ev1 + 0.15 < ev0)
                            || (self.subgoal.wm_evt.is_active()
                                && self.entity_solid_prob(&pe.content) >= 0.25
                                && pe.rel != ents[ci].rel)
                    })
                    .max_by(|&(pi1, _), &(pi2, _)| {
                        let s1 = self.event_score(&self.prev_entities[pi1].rel)
                            + self.predict_v(&self.prev_entities[pi1].rel);
                        let s2 = self.event_score(&self.prev_entities[pi2].rel)
                            + self.predict_v(&self.prev_entities[pi2].rel);
                        s1.total_cmp(&s2)
                    })
                    .map(|(pi, _)| pi)
            } else {
                None
            };
            let target_pi = vanished_hit.or(jumped_contact_hit).or_else(|| {
                // Non-vanishing contact (e.g. Pong ball bounce): pick the active/moving entity.
                self.prev_entities
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| {
                        a.moved_recently
                            .cmp(&b.moved_recently)
                            .then_with(|| {
                                self.signed_event_score(&a.rel)
                                    .abs()
                                    .total_cmp(&self.signed_event_score(&b.rel).abs())
                            })
                            .then_with(|| a.age.cmp(&b.age))
                    })
                    .map(|(i, _)| i)
            });
            attributed_prev_idx = target_pi;

            if let Some(pi) = target_pi {
                let pe_content = self.prev_entities[pi].content.clone();
                let pe_rel = self.prev_entities[pi].rel.clone();
                // Distinguish genuine multi-entity item pickup/respawn (`vanished_hit || jumped_contact_hit`)
                // from non-vanishing bounce OR transient single-entity contact merge (`ents.is_empty()`).
                let is_vanished =
                    (vanished_hit.is_some() || jumped_contact_hit.is_some()) && !ents.is_empty();
                is_vanish_pickup_event = is_vanished;
                let (plain_pre, plain_conf) = self.plain_content_val(&pe_content);

                let (sg_hce, suppress_plain_overwrite) = if is_vanished {
                    self.update_subgoal_on_utility(&pe_content, plain_pre, utility, learn)
                } else {
                    (false, false)
                };
                hce |= sg_hce;

                // External context and symbol channels update independently of M1 `suppress_plain_overwrite`
                // and leave `epi_plain` unsuppressed so unconditional `plain_pre` remains an honest H0 baseline.
                if is_vanished && let Some(ch) = self.ctx_channel.as_mut() {
                    hce |= ch.observe_outcome(self.tick, &pe_content, plain_pre, utility, learn);
                }
                if is_vanished && let Some(sym) = self.symbol.as_mut() {
                    let (sym_hce, _) =
                        sym.observe_call_outcome(self.tick, &pe_content, plain_pre, utility, learn);
                    hce |= sym_hce;
                }

                // Unconditional plain content valence strictly belongs to vanishing-contact events
                // when not suppressed by an endogenous precondition (M1).
                if is_vanished && !suppress_plain_overwrite {
                    if learn {
                        let u_cl = utility.clamp(-1.0, 1.0);
                        let err_m = ((plain_pre - u_cl).powi(2) * 0.5).min(1.0);
                        let err_null = (u_cl * u_cl * 0.5).min(1.0);
                        let wrong_p =
                            plain_conf >= 0.45 && plain_pre.abs() >= 0.25 && plain_pre * u_cl < 0.0;
                        if plain_conf >= 0.20 {
                            self.valence_gate.observe(
                                self.tick,
                                err_m,
                                err_null,
                                plain_conf,
                                wrong_p,
                                Some(f64::from(err_m)),
                            );
                        } else {
                            self.valence_gate.observe_uncomparable(
                                plain_conf,
                                wrong_p,
                                Some(f64::from(err_m)),
                            );
                        }
                        let (_, _, e_hce) = self.epi_plain.write_signed(&pe_content, u_cl);
                        hce |= e_hce;
                        if let Some(cx) = self.cortex.as_mut()
                            && pe_content.len() == cx.in_dim()
                        {
                            let (_, _, c_hce) = cx.update(&pe_content, u_cl);
                            hce |= c_hce;
                        }
                    } else if plain_conf >= 0.45
                        && plain_pre.abs() >= 0.25
                        && plain_pre * utility < 0.0
                    {
                        hce = true;
                    }
                }

                if learn {
                    let u_cl = utility.clamp(-1.0, 1.0);
                    if is_vanished {
                        if !suppress_plain_overwrite && let Some(sm) = self.solid_mem.as_mut() {
                            sm.write_signed(&pe_content, -1.0);
                        }
                        self.vanish_events = self.vanish_events.saturating_add(1);
                        if u_cl > 0.0 {
                            self.vanish_pos_events = self.vanish_pos_events.saturating_add(1);
                        }
                        let a = if self.vanish_events == 1 {
                            1.0
                        } else {
                            EV_ALPHA
                        };
                        for (dst, &b) in self.vanish_rel.iter_mut().zip(&pe_rel) {
                            *dst = (1.0 - a) * *dst + a * f32::from(b);
                        }
                        // Also record negative vanish relation (e.g. Pong miss) so the very first
                        // non-vanishing positive interaction (bounce) unlocks signed relation contrast.
                        if u_cl < 0.0 {
                            self.neg_events = self.neg_events.saturating_add(1);
                            let a_neg = (1.0 / self.neg_events as f32).max(EV_ALPHA);
                            for (dst, &b) in self.neg_rel.iter_mut().zip(&pe_rel) {
                                *dst = (1.0 - a_neg) * *dst + a_neg * f32::from(b);
                            }
                        }
                    } else if u_cl > 0.0 {
                        self.pos_events = self.pos_events.saturating_add(1);
                        let a = (1.0 / self.pos_events as f32).max(EV_ALPHA);
                        for (dst, &b) in self.pos_rel.iter_mut().zip(&pe_rel) {
                            *dst = (1.0 - a) * *dst + a * f32::from(b);
                        }
                    } else if u_cl < 0.0 {
                        self.neg_events = self.neg_events.saturating_add(1);
                        let a = (1.0 / self.neg_events as f32).max(EV_ALPHA);
                        for (dst, &b) in self.neg_rel.iter_mut().zip(&pe_rel) {
                            *dst = (1.0 - a) * *dst + a * f32::from(b);
                        }
                    }
                }
            }
        }

        // 3. Structure pathway learning: action-independent `V(rel)` + `H_world` (always on `learn`),
        //    and action-conditioned `H_act / A_event / A_signed` (strictly when `prev_action = Some(a)`!).
        if learn {
            // 3a. Terminal eligibility-trace update for action-independent state proximity critic `V(rel)` / `V_signed(rel)`.
            if let Some(pi) = attributed_prev_idx {
                let pe_rel = self.prev_entities[pi].rel.clone();
                let pe_v_elig = self.prev_entities[pi].v_elig.clone();
                let v0 = self.encode_v(&pe_rel);
                let mut v_chain: Vec<Vec<(usize, f32)>> = Vec::with_capacity(pe_v_elig.len() + 1);
                if !v0.is_empty() {
                    v_chain.push(v0);
                }
                for sp in pe_v_elig.iter().rev() {
                    if !sp.is_empty() {
                        v_chain.push(sp.clone());
                    }
                }
                let (mut disc, mut lam) = (1.0f32, 1.0f32);
                for spikes in &v_chain {
                    let norm = spikes.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
                    if is_vanish_pickup_event {
                        let pred = self.predict_v_from(spikes);
                        let step = (LR_V * 1.4 * lam / norm) * (disc - pred);
                        for &(j, v) in spikes {
                            self.w_out_v[j] = (self.w_out_v[j] + step * v).clamp(-0.2, 1.5);
                        }
                    }
                    disc *= SUCC_GAMMA;
                    lam *= ELIG_LAMBDA;
                }
                // `w_lin_vs` is maintained strictly by balanced Bellman TD-0 from emergent `pos_rel - neg_rel`
                // contrast below (avoiding uncontrasted hit-only sweeps that flatten shared axis bits like `dy < 0`).
            }

            // 3b. Action-conditioned terminal advantage credit (strictly on actually-executed actions!).
            if let Some(a) = prev_action {
                let ai = usize::from(a);
                self.action_updates = self.action_updates.saturating_add(1);
                self.act_effort[ai] = 0.85 * self.act_effort[ai] + 0.15 * effort.max(0.0);
                if let Some(pi) = attributed_prev_idx
                    && is_vanish_pickup_event
                {
                    let pe_rel = self.prev_entities[pi].rel.clone();
                    let slot = &mut self.slots[self.active_slot];
                    let act_v = slot.encode_val(&pe_rel, ai, r, mode, ed);
                    if !act_v.is_empty() {
                        let norm = act_v.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
                        // Exact action that produced the vanishing contact gets strong positive advantage `+1.0`!
                        let row = ai * H_ACT;
                        let hid = act_v
                            .iter()
                            .map(|&(j, v)| slot.w_out_succ[row + j] * v)
                            .sum::<f32>()
                            .clamp(-1.0, 1.0);
                        let step = (LR_ADV * 1.5 / norm) * (1.0 - hid);
                        for &(j, v) in &act_v {
                            slot.w_out_succ[row + j] =
                                (slot.w_out_succ[row + j] + step * v).clamp(-1.5, 1.5);
                        }
                        MotorSlot::update_lin(
                            &mut slot.w_lin_adv,
                            &pe_rel,
                            ai,
                            na,
                            r,
                            1.0,
                            LR_LIN * 1.4,
                        );
                    }
                }
            }
            // Signed action advantage `A_signed` is learned strictly from balanced potential progress
            // `ΔV_signed = V_signed(cur) - V_signed(prev)` below (avoiding late-arrival miss penalties
            // punishing the correct approach direction on imbalanced hit/miss tasks like Pong).

            // 3c. Evaluate continuous matched entities (`prev_e.id == cur_e.id`):
            //     Update `V(rel)`, `H_world`, `H_act`, and zero-mean `ΔV` action advantage `A(rel, a)`!
            let mut slot_loss_sum = 0.0f32;
            let mut slot_loss_n = 0u32;
            let prev_rets: Vec<u64> = self.slots[self.active_slot]
                .rel_gates
                .iter()
                .map(|g| g.retractions)
                .collect();
            // Pre-step multi-step detour continuation check (strictly when adjacent to a known solid
            // obstacle, no existing WM commitment, and an executed action is advancing cleanly).
            let mut candidate_wm_suffix: Vec<u16> = Vec::new();
            if let Some(a) = prev_action
                && utility == 0.0
                && self.config.use_multistep_block
                && !self.has_signed_mode()
                && self.wm_plan.is_empty()
                && self.prev_entities.iter().any(|p| {
                    self.entity_solid_prob(&p.content) >= 0.25 && self.event_score(&p.rel) >= 0.30
                })
            {
                let pre_ents: Vec<EntityObs> = self
                    .prev_entities
                    .iter()
                    .map(|p| EntityObs {
                        id: p.id,
                        content: p.content.clone(),
                        rel: p.rel.clone(),
                    })
                    .collect();
                if let Ok(Some((pl, suf))) = self.query_plan_with_suffix(&pre_ents, false)
                    && pl.best_action == a
                    && !suf.is_empty()
                {
                    candidate_wm_suffix = suf;
                }
            }
            let mut matched_v_spikes: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
            let mut matched_err_e: Vec<(usize, f32)> = Vec::new();
            let self_stalled = self_stalled_pre;
            let (blocked_by_entity, stall_hce) =
                self.update_solid_blocking_step(ents, &matched, prev_action, self_stalled);
            hce |= stall_hce;
            // Update working-memory path commitment (`wm_plan`) & motor inhibition of return (`wm_inhibit`).
            let cur_state_hash = self.entities_state_hash(ents);
            if utility != 0.0 {
                self.wm_plan.clear();
                self.wm_plan_ttl = 0;
                self.wm_inhibit.fill(0.0);
                self.wm_prev_state_hash = cur_state_hash;
                self.wm_prev2_state_hash = 0;
                self.wm_prev_act = None;
                self.wm_explore_act = None;
                self.wm_explore_ttl = 0;
            } else if let Some(a) = prev_action {
                let ai = usize::from(a);
                for x in &mut self.wm_inhibit {
                    *x *= 0.45;
                }
                if self_stalled {
                    if self.config.use_multistep_block {
                        self.wm_inhibit[ai] = (self.wm_inhibit[ai] + 0.85).min(1.50);
                    }
                    self.wm_plan.clear();
                    self.wm_plan_ttl = 0;
                    self.wm_explore_act = None;
                    self.wm_explore_ttl = 0;
                } else {
                    if !self.has_signed_mode() && self.vanish_events == 0 {
                        if self.wm_explore_act == Some(a) && self.wm_explore_ttl > 0 {
                            self.wm_explore_ttl = self.wm_explore_ttl.saturating_sub(1);
                            if self.wm_explore_ttl == 0 {
                                self.wm_explore_act = None;
                            }
                        } else if self.wm_explore_ttl == 0 {
                            self.wm_explore_act = Some(a);
                            self.wm_explore_ttl = 2;
                        }
                    } else {
                        self.wm_explore_act = None;
                        self.wm_explore_ttl = 0;
                    }
                    if !self.wm_plan.is_empty() {
                        if self.wm_plan[0] == a {
                            self.wm_plan.remove(0);
                            self.wm_plan_ttl = if self.wm_plan.is_empty() { 0 } else { 3 };
                        } else {
                            self.wm_plan.clear();
                            self.wm_plan_ttl = 0;
                        }
                    } else if !candidate_wm_suffix.is_empty() {
                        self.wm_plan = candidate_wm_suffix;
                        self.wm_plan_ttl = 3;
                    } else {
                        self.wm_plan_ttl = self.wm_plan_ttl.saturating_sub(1);
                    }
                    if !self.has_signed_mode()
                        && cur_state_hash != 0
                        && cur_state_hash == self.wm_prev2_state_hash
                        && cur_state_hash != self.wm_prev_state_hash
                        && let Some(pa0) = self.wm_prev_act
                    {
                        let p0 = usize::from(pa0);
                        self.wm_inhibit[p0] = (self.wm_inhibit[p0] + 0.65).min(1.50);
                    }
                }
                self.wm_prev2_state_hash = self.wm_prev_state_hash;
                self.wm_prev_state_hash = cur_state_hash;
                self.wm_prev_act = Some(a);
            }
            let proprio_moved = proprio.is_some_and(|pr| pr.iter().any(|&b| b != 0));
            let passive_step = !proprio_moved
                && (prev_action.is_none()
                    || self_stalled
                    || prev_action.is_some_and(|a| {
                        self.slots[self.active_slot].is_passive_action(usize::from(a))
                    })
                    || proprio.is_some_and(|pr| pr.iter().all(|&b| b == 0)));
            let pass_m_step: Vec<bool> = (0..na)
                .map(|a| self.slots[self.active_slot].is_passive_action(a))
                .collect();
            let ctrl_w_step: Vec<f32> = if self.has_signed_mode() {
                (0..r).map(|k| self.ctrl_weight(k)).collect()
            } else {
                Vec::new()
            };
            let signed_w_step: Vec<f32> = if self.has_signed_mode() {
                self.signed_rel_weights()
            } else {
                Vec::new()
            };
            for &(pi, ci) in &matched {
                let pe_rel = self.prev_entities[pi].rel.clone();
                let pe_prev_rel = self.prev_entities[pi].prev_rel.clone();
                let pe_has_prev = self.prev_entities[pi].has_prev_rel;
                let pe_bwd = self.prev_entities[pi].bwd_mask.clone();
                let is_chaotic = self.prev_entities[pi].is_chaotic();
                let cur_rel = &ents[ci].rel;
                let hamming = pe_rel
                    .iter()
                    .zip(cur_rel)
                    .filter(|&(&x, &y)| x != y)
                    .count();
                let jumped = utility != 0.0 || hamming > 10;
                let (pw_best, pw_hist, w_act) =
                    self.predict_world(&pe_prev_rel, &pe_rel, pe_has_prev);
                // Quarantine confirmed chaotic Noisy-TV distractors from corrupting motor/world models
                // while still tracking residual error so recovery remains possible if chaos ceases.
                if is_chaotic {
                    let mse_w: f32 = cur_rel
                        .iter()
                        .enumerate()
                        .take(r)
                        .map(|(k, &b)| (pw_best[k] - f32::from(b)).powi(2))
                        .sum::<f32>()
                        / r.max(1) as f32;
                    matched_err_e.push((ci, mse_w));
                    continue;
                }
                if tool_info.pushed_tool_id == Some(ents[ci].id) {
                    continue;
                }
                let v_act_prev = self.encode_v(&pe_rel);
                let v_act_cur = self.encode_v(cur_rel);
                let v_prev = self.predict_v_from(&v_act_prev);
                let v_cur = self.predict_v_from(&v_act_cur);
                let vs_prev = self.predict_vs_lin(&pe_rel);
                let vs_cur = self.predict_vs_lin(cur_rel);
                if !v_act_prev.is_empty() {
                    matched_v_spikes.push((ci, v_act_prev.clone()));
                }
                if passive_step && !jumped && cur_rel.as_slice() != pe_rel.as_slice() {
                    let slot_p = &mut self.slots[self.active_slot];
                    if slot_p.pas_bit_flip_ema.len() == r {
                        for k in 0..r {
                            slot_p.pas_bit_flip_ema[k] = 0.96 * slot_p.pas_bit_flip_ema[k]
                                + 0.04 * f32::from(u8::from(cur_rel[k] != pe_rel[k]));
                        }
                    }
                    let (off_m, on_m) = Self::bit_diff_masks(&pe_rel, cur_rel, r);
                    if off_m != 0 && on_m != 0 {
                        self.update_exit(&pe_rel, cur_rel, off_m, &pe_bwd);
                    }
                }
                if let Some(a) = prev_action {
                    let ai = usize::from(a);
                    let slot = &mut self.slots[self.active_slot];
                    slot.last_used_tick = self.tick;
                    slot.updates = slot.updates.saturating_add(1);
                    let diff_frac = cur_rel
                        .iter()
                        .zip(&pe_rel)
                        .filter(|&(&x, &y)| x != y)
                        .count() as f32
                        / r.max(1) as f32;
                    if !self_stalled {
                        slot.act_change_ema[ai] = 0.90 * slot.act_change_ema[ai] + 0.10 * diff_frac;
                        slot.act_change_n[ai] = slot.act_change_n[ai].saturating_add(1);
                        if diff_frac > 0.0 {
                            slot.act_moved_cnt[ai] = slot.act_moved_cnt[ai].saturating_add(1);
                        }
                        if !pass_m_step[ai]
                            && !jumped
                            && cur_rel.as_slice() != pe_rel.as_slice()
                            && slot.act_bit_flip_ema.len() == r
                        {
                            slot.act_bit_samples = slot.act_bit_samples.saturating_add(1);
                            for k in 0..r {
                                slot.act_bit_flip_ema[k] = 0.96 * slot.act_bit_flip_ema[k]
                                    + 0.04 * f32::from(u8::from(cur_rel[k] != pe_rel[k]));
                            }
                        }
                    }
                    let act_sep = slot.encode_sep(&pe_rel, ai, r, mode, ed);
                    let act_val = slot.encode_val(&pe_rel, ai, r, mode, ed);
                    let pa_pred = slot.predict_rel_from(&act_sep, &pe_rel, ai, r);
                    let mut mse_a = 0.0f32;
                    let mut mse_w = 0.0f32;
                    // Repeated identical stalled frames (or solid obstacle stalls) must not accumulate
                    // spurious remap losses or corrupt free-space `H_act` transition dynamics.
                    let repeated_stall = self_stalled
                        || (cur_rel.as_slice() == pe_rel.as_slice()
                            && pe_has_prev
                            && pe_rel == pe_prev_rel);
                    for k in 0..r {
                        let y = f32::from(cur_rel[k]);
                        mse_a += (pa_pred[k] - y).powi(2);
                        mse_w += (pw_best[k] - y).powi(2);
                        let ea = brier_scaled(pa_pred[k], y);
                        let ew = brier_scaled(pw_best[k], y);
                        let conf = (2.0 * pa_pred[k] - 1.0).abs();
                        let wrong = (pa_pred[k] >= 0.5) != (cur_rel[k] == 1);
                        if !repeated_stall {
                            if slot.ever_mature[k] {
                                slot_loss_sum += (pa_pred[k] - y).powi(2);
                                slot_loss_n += 1;
                            }
                            slot.rel_gates[k].observe(
                                self.tick,
                                ea,
                                ew,
                                conf,
                                wrong,
                                Some(f64::from((pa_pred[k] - y).powi(2))),
                            );
                            if slot.rel_gates[k].authority() >= 0.50 {
                                slot.ever_mature[k] = true;
                            }
                        }
                    }
                    matched_err_e.push((ci, mse_a.min(mse_w) / r.max(1) as f32));
                    // Update `H_act` relation transition weights (pattern-separated assembly) on clean non-stalled moves.
                    // Metaplasticity: fast acquisition (`0.75`) on fresh/immature slots, consolidated slow drift (`0.25`)
                    // once mature so silent motor remaps produce crisp falsification instead of in-place smearing!
                    if !act_sep.is_empty() && !self_stalled {
                        let consolidated = slot.peak_max_auth >= 0.65
                            && slot.updates >= 80
                            && (self.config.proprio_dim == 0 || slot.total_act_visits() >= 45);
                        let lr_rel = if consolidated { 0.25 } else { LR_ACT_REL };
                        let norm = act_sep.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
                        let ab = ai * r * H_ACT;
                        for (k, &ck) in cur_rel.iter().enumerate().take(r) {
                            let step = (lr_rel / norm) * (f32::from(ck) - pa_pred[k]);
                            let row = ab + k * H_ACT;
                            for &(j, v) in &act_sep {
                                slot.w_out_rel[row + j] =
                                    (slot.w_out_rel[row + j] + step * v).clamp(-1.5, 1.5);
                            }
                        }
                        slot.update_rel_lin(&pe_rel, cur_rel, ai, r, 0.25);
                    }
                    // Zero-mean potential-based action advantage `A(rel, a)` from `ΔV = V(cur) - V(prev)`!
                    // Solid entity stalls (`blocked_by_entity`) are handled cleanly by `w_out_block` without
                    // corrupting free-space `w_lin_adv`; invisible outer-border stalls gently clear local `w_out_succ`.
                    if !act_val.is_empty() && !blocked_by_entity {
                        let norm = act_val.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
                        if self.vanish_events > 0 {
                            let dv = v_cur - v_prev;
                            let row = ai * H_ACT;
                            let hid = act_val
                                .iter()
                                .map(|&(j, v)| slot.w_out_succ[row + j] * v)
                                .sum::<f32>()
                                .clamp(-1.0, 1.0);
                            if !self_stalled && dv.abs() > 0.012 {
                                let is_fresh = slot.updates < 120
                                    || (self.config.proprio_dim > 0
                                        && slot.total_act_visits() < 45);
                                let fresh_mul = if is_fresh { 1.6 } else { 1.0 };
                                let tgt_adv = (dv * 9.0).clamp(-1.0, 1.0);
                                let step = (LR_ADV * fresh_mul / norm) * (tgt_adv - hid);
                                for &(j, v) in &act_val {
                                    slot.w_out_succ[row + j] =
                                        (slot.w_out_succ[row + j] + step * v).clamp(-1.5, 1.5);
                                }
                                MotorSlot::update_lin(
                                    &mut slot.w_lin_adv,
                                    &pe_rel,
                                    ai,
                                    na,
                                    r,
                                    tgt_adv,
                                    LR_LIN * fresh_mul,
                                );
                            } else if self_stalled {
                                let step = (LR_ADV * 0.25 / norm) * (0.0 - hid);
                                for &(j, v) in &act_val {
                                    slot.w_out_succ[row + j] =
                                        (slot.w_out_succ[row + j] + step * v).clamp(-1.5, 1.5);
                                }
                            }
                        }
                        if !self_stalled
                            && !pass_m_step[ai]
                            && self.pos_events >= 1
                            && self.pos_events > self.vanish_pos_events
                            && self.neg_events >= 1
                        {
                            let dvs = vs_cur - vs_prev;
                            if dvs.abs() > 0.010 {
                                slot.sign_updates = slot.sign_updates.saturating_add(1);
                                let tgt_s = (dvs * 8.0).clamp(-1.0, 1.0);
                                let active_m: Vec<bool> = pass_m_step.iter().map(|&p| !p).collect();
                                MotorSlot::update_lin_ctrl(
                                    &mut slot.w_lin_sign,
                                    &pe_rel,
                                    &ctrl_w_step,
                                    &signed_w_step,
                                    &active_m,
                                    ai,
                                    r,
                                    tgt_s,
                                    0.25,
                                );
                            }
                        }
                    }
                } else {
                    let mse_w: f32 = cur_rel
                        .iter()
                        .enumerate()
                        .take(r)
                        .map(|(k, &b)| (pw_best[k] - f32::from(b)).powi(2))
                        .sum::<f32>()
                        / r.max(1) as f32;
                    matched_err_e.push((ci, mse_w));
                }
                // Gentle TD-0 maintenance on action-independent `V(rel)` (skips stationary/stalled
                // self-loops while preserving contact anchoring at `ev_cur >= 0.55`) and `V_signed(rel)`
                // (strictly gated on controllable-subspace motion `ctrl_moved` or contact anchoring).
                if !v_act_prev.is_empty() {
                    let norm = v_act_prev
                        .iter()
                        .map(|&(_, v)| v * v)
                        .sum::<f32>()
                        .max(1e-6);
                    if self.vanish_events > 0 {
                        let ev_cur = self.event_score(cur_rel);
                        if ev_cur >= 0.55 || (!self_stalled && cur_rel != pe_rel.as_slice()) {
                            let tgt = SUCC_GAMMA
                                * v_cur.max(if ev_cur >= 0.55 { 0.85 * ev_cur } else { 0.0 });
                            let step = (LR_V * 0.16 / norm) * (tgt - v_prev);
                            for &(j, v) in &v_act_prev {
                                self.w_out_v[j] = (self.w_out_v[j] + step * v).clamp(-0.2, 1.5);
                            }
                        }
                    }
                    if self.has_signed_mode() {
                        // Anchor noise-free additive LMS `w_lin_vs` on continuous unimodal `signed_event_score`
                        // + Bellman propagation `SUCC_GAMMA * vs_cur` strictly across genuine transitions
                        // in the controllable subspace (never self-loop `V <- γ V` when only autonomous
                        // uncontrollable channels such as ball height `uy` moved!).
                        let sg_prev = self.signed_event_score(&pe_rel);
                        let sg_cur = self.signed_event_score(cur_rel);
                        let ctrl_moved = (0..r).any(|k| {
                            ctrl_w_step.get(k).copied().unwrap_or(0.0) > 0.10
                                && cur_rel[k] != pe_rel[k]
                        });
                        if sg_prev >= 0.20 || (!self_stalled && ctrl_moved) {
                            let tgt = sg_prev
                                .max(0.0)
                                .max(SUCC_GAMMA * vs_cur.max(sg_cur.max(0.0)))
                                .clamp(0.0, 1.0);
                            let norm_cw: f32 = pe_rel
                                .iter()
                                .enumerate()
                                .take(r)
                                .filter(|&(_, &b)| b != 0)
                                .map(|(k, _)| {
                                    let c = self.ctrl_weight(k);
                                    if c > 0.10 { c * c } else { 0.0 }
                                })
                                .sum();
                            if norm_cw > 1e-4 {
                                let step = (0.30 / norm_cw) * (tgt - vs_prev);
                                for (k, &b) in pe_rel.iter().enumerate().take(r) {
                                    if b != 0 {
                                        let cw = self.ctrl_weight(k);
                                        if cw > 0.10 {
                                            self.w_lin_vs[k] =
                                                (self.w_lin_vs[k] + step * cw).clamp(-1.0, 1.0);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                self.update_world(&pe_rel, cur_rel, &pw_hist, &w_act);
            }

            // Detect genuine systemic actuator remap via cerebellar metaplastic `proprio_gates` &
            // controllable-subspace `rel_gates` collapse -> fast multi-slot switch!
            let prev_p_rets: Vec<u64> = self.slots[self.active_slot]
                .proprio_gates
                .iter()
                .map(|g| g.retractions)
                .collect();
            if let (Some(a), Some(pr)) = (prev_action, proprio)
                && !self_stalled
            {
                let (ai, pd) = (usize::from(a), usize::from(self.config.proprio_dim));
                let slot = &mut self.slots[self.active_slot];
                slot.last_used_tick = self.tick;
                slot.updates = slot.updates.saturating_add(1);
                let mut any_p_hce = false;
                let mut any_p_ok = false;
                for (k, &yk_b) in pr.iter().enumerate().take(pd) {
                    let y = f32::from(yk_b);
                    let idx = ai * pd + k;
                    let pa_p = slot.w_proprio[idx];
                    let pb_p = self.proprio_base_p[k];
                    let ea = brier_scaled(pa_p, y);
                    let ew = brier_scaled(pb_p, y);
                    let conf = (2.0 * pa_p - 1.0).abs();
                    let wrong = (pa_p >= 0.5) != (yk_b == 1);
                    if slot.proprio_ever_mature[k] && conf >= 0.45 {
                        if wrong {
                            any_p_hce = true;
                        } else {
                            any_p_ok = true;
                        }
                    }
                    slot.proprio_gates[k].observe(
                        self.tick,
                        ea,
                        ew,
                        conf,
                        wrong,
                        Some(f64::from((pa_p - y).powi(2))),
                    );
                    if slot.proprio_gates[k].authority() >= 0.50 {
                        slot.proprio_ever_mature[k] = true;
                    }
                    // Cerebellar metaplasticity: slow consolidated drift (`0.08`) once mature so
                    // genuine motor remaps produce crisp falsification instead of in-place smearing!
                    let lr_p = if slot.proprio_ever_mature[k] && slot.updates >= 80 {
                        0.08
                    } else {
                        0.40
                    };
                    slot.w_proprio[idx] = (pa_p + lr_p * (y - pa_p)).clamp(0.0, 1.0);
                    self.proprio_base_p[k] = (pb_p + 0.05 * (y - pb_p)).clamp(0.0, 1.0);
                }
                if any_p_hce {
                    slot.ctrl_hce_streak = slot.ctrl_hce_streak.saturating_add(1).min(32);
                } else if any_p_ok {
                    slot.ctrl_hce_streak = slot.ctrl_hce_streak.saturating_sub(2);
                }
            } else if let Some(pr) = proprio {
                for (k, &yk_b) in pr
                    .iter()
                    .enumerate()
                    .take(usize::from(self.config.proprio_dim))
                {
                    self.proprio_base_p[k] = (self.proprio_base_p[k]
                        + 0.05 * (f32::from(yk_b) - self.proprio_base_p[k]))
                        .clamp(0.0, 1.0);
                }
            }
            if let Some(a) = prev_action {
                let ai = usize::from(a);
                {
                    let slot = &mut self.slots[self.active_slot];
                    slot.act_last_tick[ai] = self.tick;
                    for cd in &mut slot.act_stall_cd {
                        *cd = cd.saturating_sub(1);
                    }
                    if self_stalled {
                        slot.act_stall_cd[ai] = 4;
                    } else {
                        slot.act_visits[ai] = slot.act_visits[ai].saturating_add(1);
                    }
                }
                let ctrl_ok: Vec<bool> = (0..r)
                    .map(|k| {
                        self.slots[self.active_slot].act_bit_samples < 20
                            || self.ctrl_weight(k) >= 0.35
                    })
                    .collect();
                let any_rel_ret = self.slots[self.active_slot]
                    .rel_gates
                    .iter()
                    .zip(&prev_rets)
                    .enumerate()
                    .any(|(k, (g, &pr))| ctrl_ok[k] && g.retractions > pr);
                let any_p_ret = self.slots[self.active_slot]
                    .proprio_gates
                    .iter()
                    .zip(&prev_p_rets)
                    .any(|(g, &pr)| g.retractions > pr);
                let any_ret = any_rel_ret || any_p_ret;
                let cur_max = self.slots[self.active_slot].max_auth();
                if cur_max > self.slots[self.active_slot].peak_max_auth {
                    self.slots[self.active_slot].peak_max_auth = cur_max;
                }
                if slot_loss_n > 0 {
                    let avg = slot_loss_sum / slot_loss_n as f32;
                    let slot = &mut self.slots[self.active_slot];
                    slot.rel_err_ema = 0.85 * slot.rel_err_ema + 0.15 * avg;
                }
                let p_ever = self.slots[self.active_slot]
                    .proprio_ever_mature
                    .iter()
                    .filter(|&&b| b)
                    .count();
                let p_cur_max = self.slots[self.active_slot]
                    .proprio_gates
                    .iter()
                    .map(AuthorityGate::authority)
                    .fold(0.0f32, f32::max);
                let cerebellar_contradiction = p_ever >= 2
                    && self.slots[self.active_slot].updates >= 80
                    && self.slots[self.active_slot].ctrl_hce_streak >= 6
                    && p_cur_max < 0.72;
                if any_ret || cerebellar_contradiction {
                    if any_ret {
                        rel_retracted = true;
                    }
                    let now_t = self.tick;
                    let slot = &mut self.slots[self.active_slot];
                    for (k, (g, &pr)) in slot.rel_gates.iter().zip(&prev_rets).enumerate() {
                        if ctrl_ok[k] && g.retractions > pr {
                            slot.recent_ret_bits.push((now_t, k));
                        }
                    }
                    for (k, (g, &pr)) in slot.proprio_gates.iter().zip(&prev_p_rets).enumerate() {
                        if g.retractions > pr {
                            slot.recent_p_ret_bits.push((now_t, k));
                        }
                    }
                    slot.recent_ret_bits
                        .retain(|&(t, _)| now_t.saturating_sub(t) <= 48);
                    slot.recent_p_ret_bits
                        .retain(|&(t, _)| now_t.saturating_sub(t) <= 48);
                    let mut seen_bits: Vec<usize> = Vec::new();
                    for &(_, k) in &slot.recent_ret_bits {
                        if !seen_bits.contains(&k) {
                            seen_bits.push(k);
                        }
                    }
                    let distinct_rets = seen_bits.len();
                    let mut seen_p_bits: Vec<usize> = Vec::new();
                    for &(_, k) in &slot.recent_p_ret_bits {
                        if !seen_p_bits.contains(&k) {
                            seen_p_bits.push(k);
                        }
                    }
                    let distinct_p_rets = seen_p_bits.len();
                    // Cerebellar reafference protection: when proprioception is mature, calm, and
                    // uncontradicted, autonomous external motion (e.g. Pong ball) has ZERO vote!
                    let proprio_healthy = p_ever >= 1
                        && p_cur_max >= 0.65
                        && distinct_p_rets == 0
                        && slot.ctrl_hce_streak < 3;
                    let proprio_collapse = p_ever >= 2
                        && slot.updates >= 80
                        && (p_cur_max < 0.25 || distinct_p_rets >= 2);
                    let rel_collapse = !proprio_healthy
                        && slot.peak_max_auth >= 0.65
                        && slot.updates >= 80
                        && (cur_max < 0.25
                            || (distinct_rets >= 3 && slot.rel_err_ema >= 0.085)
                            || (distinct_rets >= 2 && slot.rel_err_ema >= 0.10));
                    if (cerebellar_contradiction || proprio_collapse || rel_collapse)
                        && self.slot_switch_cd == 0
                        && self.config.max_motor_slots > 1
                    {
                        self.switch_or_allocate_slot();
                    }
                }
            }

            // Continuous opportunistic epistemic neuromodulator (`epistemic_drive`) + Noisy-TV habituation:
            if self.config.use_active_verify {
                if prev_action.is_some() {
                    let slot = &self.slots[self.active_slot];
                    let auth_now = if self.has_signed_mode() {
                        slot.max_auth()
                    } else {
                        slot.rel_only_auth()
                    };
                    let vol_now = slot.mature_max_volatility();
                    let auth_tgt = if slot.min_act_visits() >= 4 {
                        0.30
                    } else {
                        0.42
                    };
                    let need_auth = ((auth_tgt - auth_now) / auth_tgt).clamp(0.0, 1.0);
                    let need_vol = if vol_now >= 0.38 {
                        ((vol_now - 0.32) / 0.35).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let need = need_auth.max(need_vol);
                    if auth_now > self.epistemic_peak_auth + 0.04 {
                        self.epistemic_peak_auth = auth_now;
                        self.epistemic_habit = (self.epistemic_habit * 0.50).max(0.0);
                    } else if self.epistemic_active && need > 0.15 {
                        let all_chaotic =
                            !ents.is_empty() && ents.iter().all(|e| self.is_entity_chaotic(e.id));
                        let dh = if all_chaotic { 0.08 } else { 0.020 };
                        self.epistemic_habit = (self.epistemic_habit + dh).min(1.0);
                    } else if need <= 0.05 {
                        self.epistemic_habit *= 0.85;
                    }
                    let eff = (need * (1.0 - self.epistemic_habit)).clamp(0.0, 1.0);
                    self.epistemic_drive = eff;
                    if !self.epistemic_active && eff >= 0.20 {
                        self.epistemic_active = true;
                        self.epistemic_peak_auth = auth_now;
                        self.verify_episodes = self.verify_episodes.saturating_add(1);
                    } else if self.epistemic_active {
                        if need <= 0.05 {
                            self.epistemic_active = false;
                            self.epistemic_habit = 0.0;
                            self.verify_handbacks = self.verify_handbacks.saturating_add(1);
                        } else if self.epistemic_habit >= 0.95 {
                            self.epistemic_active = false;
                            self.verify_aborts = self.verify_aborts.saturating_add(1);
                        }
                    }
                }
            } else {
                self.epistemic_drive = 0.0;
                self.epistemic_active = false;
            }

            // Quiet-tick spontaneous hippocampal neural replay into plastic cortex (zero host history!).
            if utility == 0.0
                && let Some(cx) = self.cortex.as_mut()
                && let Some((kh, val, _)) = self.epi_plain.reactivate_one()
                && kh.len() == cx.in_dim()
            {
                cx.update_replay(&kh, val, 0.25);
            }

            self.advance_post_step_continuity(
                ents,
                pairs,
                context,
                symbol_call,
                &matched,
                &vanished,
                prev_action,
                utility,
                self_stalled,
                passive_step,
                &matched_v_spikes,
                &matched_err_e,
                true,
            );
        } else {
            // Frozen (`learn == false`): advance only transient sensory continuity & WM, zero weight/trace drift.
            let proprio_moved_fr = proprio.is_some_and(|pr| pr.iter().any(|&b| b != 0));
            let passive_fr = !proprio_moved_fr
                && (prev_action.is_none()
                    || prev_action.is_some_and(|a| {
                        self.slots[self.active_slot].is_passive_action(usize::from(a))
                    })
                    || proprio.is_some_and(|pr| pr.iter().all(|&b| b == 0)));
            self.advance_post_step_continuity(
                ents,
                pairs,
                context,
                symbol_call,
                &matched,
                &vanished,
                prev_action,
                utility,
                self_stalled_pre,
                passive_fr,
                &[],
                &[],
                false,
            );
        }

        Ok(RelStepOut {
            tick: self.tick,
            transition_valid: true,
            action_transition_valid: atv,
            motor_slot: self.active_slot,
            motor_slots_total: self.slots.len(),
            rel_max_auth: self.rel_max_auth(),
            valence_auth: self.valence_gate.authority(),
            context_auth: self.context_auth(),
            high_conf_error: hce,
            rel_retracted,
        })
    }

    /// Factorized blocking discovery on executed actions: credits proximal non-collectible entity
    /// content (`solid_mem`) & per-slot blocking relation (`w_out_block`) on stall, or contrastively
    /// clears non-blocking relations on clean motion. Returns `(blocked_by_entity, stall_hce)`.
    fn update_solid_blocking_step(
        &mut self,
        ents: &[EntityObs],
        matched: &[(usize, usize)],
        prev_action: Option<u16>,
        self_stalled: bool,
    ) -> (bool, bool) {
        let Some(a) = prev_action else {
            return (false, false);
        };
        if !self.config.use_multistep_block {
            return (false, false);
        }
        let (ai, r, na, mode, ed) = (
            usize::from(a),
            usize::from(self.config.rel_dim),
            usize::from(self.config.num_actions),
            self.config.mode,
            self.config.use_event_driven,
        );
        if !self_stalled {
            for &(pi, _) in matched {
                if self.entity_solid_prob(&self.prev_entities[pi].content) < 0.25 {
                    continue;
                }
                let pe_rel = self.prev_entities[pi].rel.clone();
                let slot = &mut self.slots[self.active_slot];
                let act_s = slot.encode_sep(&pe_rel, ai, r, mode, ed);
                slot.update_block_from(&act_s, ai, 0.0, 0.25);
            }
            return (false, false);
        }
        let mut cands: Vec<(usize, f32, f32, bool)> = Vec::new();
        let slot_ref = &self.slots[self.active_slot];
        for &(pi, _) in matched {
            let pe = &self.prev_entities[pi];
            if pe.is_chaotic() || pe.content_flip_ema >= 0.20 || self.vanish_events == 0 {
                continue;
            }
            let ev = self.event_score(&pe.rel);
            let vp = self.predict_v(&pe.rel);
            let r1_pred = self.imagine_step_rel(slot_ref, &pe.rel, ai);
            let r1_ones = r1_pred.iter().filter(|&&b| b != 0).count();
            let pe_ones = pe.rel.iter().filter(|&&b| b != 0).count();
            let wm_active = self.config.use_subgoal && self.subgoal.wm_evt.is_active();
            let std_contact = ev >= 0.40 || vp >= 0.88;
            let rare_lift = self.rare_contact_lift(&pe.rel);
            let h_stayed = r1_pred == pe.rel;
            let ortho_contact = self.config.use_subgoal
                && self.vanish_events < 6
                && ev >= 0.20
                && self.has_contact_peak_bits(&pe.rel)
                && (vp >= 0.55 || r1_ones + 2 <= pe_ones);
            let ortho_wall_block = !wm_active
                && self.vanish_events >= 1
                && ev >= 0.20
                && rare_lift >= 0.70
                && h_stayed;
            let contact_ok = if wm_active {
                self.has_contact_peak_bits(&pe.rel) && (std_contact || ortho_contact)
            } else {
                std_contact || ortho_contact || ortho_wall_block
            };
            if !contact_ok {
                continue;
            }
            let act_v = slot_ref.encode_val(&pe.rel, ai, r, mode, ed);
            let adv_toward = slot_ref.predict_adv_from(&act_v, &pe.rel, ai, r);
            let (pv, pc) = self.plain_content_val(&pe.content);
            let (sv, sc) = self
                .solid_mem
                .as_ref()
                .map_or((0.0, 0.0), |sm| sm.query_signed(&pe.content));
            let need_strict_dir = wm_active
                || (!std_contact && (ortho_contact || ortho_wall_block))
                || (pc >= 0.25 && pv.abs() >= 0.25)
                || (sc >= 0.30 && sv < -0.25);
            let mut better_dir = false;
            let mut strict_better_dir = false;
            if need_strict_dir {
                for oa in 0..na {
                    if oa == ai || slot_ref.is_passive_action(oa) {
                        continue;
                    }
                    let avo = slot_ref.encode_val(&pe.rel, oa, r, mode, ed);
                    let adv_oa = slot_ref.predict_adv_from(&avo, &pe.rel, oa, r);
                    if self.vanish_events >= 6 && adv_oa > adv_toward + 0.06 {
                        strict_better_dir = true;
                    }
                    if self.vanish_events >= 6 && adv_oa > adv_toward + 0.20 {
                        better_dir = true;
                        break;
                    }
                    if slot_ref.rel_only_auth() >= 0.35 {
                        let ro = self.imagine_step_rel(slot_ref, &pe.rel, oa);
                        let o_ones = ro.iter().filter(|&&b| b != 0).count();
                        if o_ones < pe_ones && o_ones < r1_ones {
                            better_dir = true;
                            break;
                        }
                    }
                }
            }
            let v_r1 = self.predict_v(&r1_pred);
            let v_away = need_strict_dir && adv_toward < 0.15 && r1_ones >= 3 && v_r1 + 0.05 < vp;
            if adv_toward < -0.10 || better_dir || v_away {
                continue;
            }
            let head_on = self.has_contact_peak_bits(&pe.rel)
                && (adv_toward >= 0.25
                    || (slot_ref.rel_only_auth() >= 0.30
                        && adv_toward >= -0.05
                        && !better_dir
                        && !v_away));
            if pc >= 0.25 && pv.abs() >= 0.25 && !(self.config.use_subgoal && head_on) {
                continue;
            }
            if sc >= 0.30 && sv < -0.25 && !(self.config.use_subgoal && head_on) {
                continue;
            }
            let stay_bonus = if !wm_active
                && slot_ref.rel_only_auth() >= 0.35
                && (h_stayed || r1_ones < pe_ones)
            {
                0.60
            } else {
                0.0
            };
            let prox = ev + vp + 0.35 * adv_toward + 0.50 * rare_lift + stay_bonus;
            cands.push((pi, prox, adv_toward, strict_better_dir));
        }
        let Some((best_pi, _, best_adv, best_strict_better)) =
            cands.into_iter().max_by(|a, b| a.1.total_cmp(&b.1))
        else {
            return (false, false);
        };
        let ct = self.prev_entities[best_pi].content.clone();
        let rl = self.prev_entities[best_pi].rel.clone();
        let stall_hce = if !best_strict_better || best_adv >= 0.20 {
            self.update_subgoal_on_stall(&ct, ents, best_adv)
        } else {
            false
        };
        let is_live_tool = self.config.use_indirect_tool && {
            let (tv, tc) = self.tool.tool_mem.query_signed(&ct);
            tc >= 0.20 && tv >= 0.25
        };
        if !is_live_tool && let Some(sm) = self.solid_mem.as_mut() {
            sm.write_signed(&ct, 1.0);
        }
        if !is_live_tool {
            let slot = &mut self.slots[self.active_slot];
            let act_s = slot.encode_sep(&rl, ai, r, mode, ed);
            slot.update_block_from(&act_s, ai, 1.0, 0.70);
        }
        (true, stall_hce)
    }

    /// Unified post-step continuity advancement (runs strictly AFTER tick `t` utility attribution
    /// for BOTH `learn = true` and frozen `learn = false` with zero weight/trace drift when frozen).
    #[allow(clippy::too_many_arguments)]
    fn advance_post_step_continuity(
        &mut self,
        ents: &[EntityObs],
        pairs: Option<&[PairRelObs]>,
        context: Option<&[u8]>,
        symbol_call: Option<SymbolCall>,
        matched: &[(usize, usize)],
        vanished: &[usize],
        prev_action: Option<u16>,
        utility: f32,
        stalled: bool,
        passive_step: bool,
        matched_v_spikes: &[(usize, Vec<(usize, f32)>)],
        matched_err_e: &[(usize, f32)],
        learn: bool,
    ) {
        let r = usize::from(self.config.rel_dim);
        if let (Some(ch), Some(ctx)) = (self.ctx_channel.as_mut(), context) {
            ch.step_context(ctx);
        }
        if self.symbol.is_some() {
            let sal_ct = self
                .salient_entity_for_symbol(ents)
                .map(|e| e.content.clone());
            if let Some(sym) = self.symbol.as_mut() {
                sym.advance_call_wm(symbol_call, utility);
                if let Some(ct) = sal_ct {
                    sym.record_salient_content(&ct);
                } else {
                    sym.record_salient_content(&[]);
                }
            }
        }
        if utility == 0.0 {
            self.update_wm_evt_zero_step(ents, matched, vanished, prev_action, stalled, learn);
        }
        if let Some(ps) = pairs {
            self.advance_pair_traces(ps, learn);
        } else {
            self.tool.prev_pairs.clear();
            self.tool.prev_pair_v_elig.clear();
        }
        let mut next_prev = Vec::with_capacity(ents.len());
        for (ci, e) in ents.iter().enumerate() {
            if let Some(old) = self.prev_entities.iter().find(|p| p.id == e.id) {
                let moved = old.rel != e.rel;
                let jumped = utility != 0.0
                    || old
                        .rel
                        .iter()
                        .zip(&e.rel)
                        .filter(|&(&x, &y)| x != y)
                        .count()
                        > 10;
                let (passive_clk, bwd_mask, fwd_hint, onset_pclk, chain_dwell) =
                    self.advance_entity_async(old, &e.rel, passive_step, jumped);
                let (chaos_ema, rel_flip_ema, content_flip_ema, v_elig) = if learn {
                    let mut ve = old.v_elig.clone();
                    if let Some((_, sp)) = matched_v_spikes.iter().find(|(idx, _)| *idx == ci) {
                        if ve.len() >= ELIG_LEN {
                            ve.remove(0);
                        }
                        ve.push(sp.clone());
                    }
                    let err_e = matched_err_e
                        .iter()
                        .find(|(idx, _)| *idx == ci)
                        .map_or(old.chaos_ema, |&(_, v)| v);
                    let ce = 0.85 * old.chaos_ema + 0.15 * err_e;
                    let rel_flip = e
                        .rel
                        .iter()
                        .zip(&old.rel)
                        .filter(|&(&a, &b)| a != b)
                        .count() as f32
                        / r.max(1) as f32;
                    let rfe = 0.85 * old.rel_flip_ema + 0.15 * rel_flip;
                    let c_flip = if e.content.is_empty() {
                        0.0
                    } else {
                        e.content
                            .iter()
                            .zip(&old.content)
                            .filter(|&(&a, &b)| a != b)
                            .count() as f32
                            / e.content.len() as f32
                    };
                    let cfe = 0.85 * old.content_flip_ema + 0.15 * c_flip;
                    (ce, rfe, cfe, ve)
                } else {
                    (
                        old.chaos_ema,
                        old.rel_flip_ema,
                        old.content_flip_ema,
                        Vec::new(),
                    )
                };
                next_prev.push(TrackedPrev {
                    id: e.id,
                    content: e.content.clone(),
                    rel: e.rel.clone(),
                    prev_rel: old.rel.clone(),
                    has_prev_rel: true,
                    age: old.age.saturating_add(1),
                    moved_recently: moved,
                    passive_clk,
                    bwd_mask,
                    fwd_hint,
                    onset_pclk,
                    chain_dwell,
                    chaos_ema,
                    rel_flip_ema,
                    content_flip_ema,
                    v_elig,
                });
            } else {
                next_prev.push(TrackedPrev::fresh(e, r));
            }
        }
        self.prev_entities = next_prev;
    }

    fn switch_or_allocate_slot(&mut self) {
        let (na, r, p, mode) = (
            usize::from(self.config.num_actions),
            usize::from(self.config.rel_dim),
            usize::from(self.config.proprio_dim),
            self.config.mode,
        );
        if self.slots.len() < usize::from(self.config.max_motor_slots) {
            let idx = self.slots.len();
            let seed = self.config.seed ^ (0x51a7_0000u64 + (idx as u64).wrapping_mul(0x9e37_79b9));
            self.slots.push(MotorSlot::new(na, r, p, seed, mode));
            self.active_slot = idx;
        } else {
            let victim = (0..self.slots.len())
                .filter(|&i| i != self.active_slot)
                .min_by_key(|&i| self.slots[i].last_used_tick)
                .unwrap_or(0);
            let seed = self.config.seed ^ (0x51a7_0000u64 + self.tick.wrapping_mul(0x9e37_79b9));
            self.slots[victim] = MotorSlot::new(na, r, p, seed, mode);
            self.active_slot = victim;
        }
        self.slot_switches = self.slot_switches.saturating_add(1);
        self.slot_switch_cd = 64;
        self.epistemic_habit = 0.0;
        self.epistemic_peak_auth = 0.0;
        self.wm_plan.clear();
        self.wm_plan_ttl = 0;
        self.wm_inhibit.fill(0.0);
        self.wm_explore_act = None;
        self.wm_explore_ttl = 0;
        self.tool.reset_probe_on_slot_switch();
    }
}
