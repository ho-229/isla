//! Strictly read-only prospective action planning, depth-2/3 multi-entity obstacle detour
//! imagination, working-memory path commitment, and opportunistic curiosity for [`super::RelGraph`].

use super::{EntityObs, PairRelObs, RelCuriosityKind, RelCuriosityPlan, RelGraph, RelPlan};
use crate::CoreError;
use crate::memory::PATCH_DIM;
use crate::ops::{sm_unit, val_act_id, val_bin_obs};

impl RelGraph {
    pub(super) fn plain_content_val(&self, content: &[u8]) -> (f32, f32) {
        let (v, c, _) = self.plain_content_val_stale(content);
        (v, c)
    }

    pub(super) fn plain_content_val_stale(&self, content: &[u8]) -> (f32, f32, f32) {
        let (ev, ec) = self.epi_plain.query_signed(content);
        let e_stale = self.epi_plain.query_staleness(content);
        if let Some(cx) = self.cortex.as_ref() && content.len() == PATCH_DIM {
            let mut pat = [0u8; PATCH_DIM];
            pat.copy_from_slice(content);
            let (sv, sc, c_stale) = cx.predict(&pat);
            // Trust pattern-separated DG/CA3 episodic memory first; never let coarse cortical
            // overlap hallucinate strong valence onto never-experienced shapes (e.g. static walls).
            if ec < 0.05 { return (0.10 * sv, 0.10 * sc, c_stale); }
            let w = ec / (ec + 0.20 * sc + 1e-4);
            return (w * ev + (1.0 - w) * sv, ec.max(sc), e_stale);
        }
        (ev, ec, e_stale)
    }

    /// Strictly read-only content valence conditioned on active working-memory context (if trusted).
    pub fn query_content_val(&self, content: &[u8]) -> Result<(f32, f32), CoreError> {
        let (v, c, _) = self.query_content_val_stale(content)?;
        Ok((v, c))
    }

    pub(super) fn query_content_val_stale(&self, content: &[u8]) -> Result<(f32, f32, f32), CoreError> {
        val_bin_obs(content, usize::from(self.config.content_dim))?;
        let (pv, pc, p_stale) = self.plain_content_val_stale(content);
        if let (Some(wm), Some(ec_mem)) = (self.wm_ctx.as_ref(), self.epi_ctx.as_ref()) && wm.is_active() {
            let mut key = vec![0u8; usize::from(self.config.context_dim) + content.len()];
            wm.write_bits_into(&mut key[..usize::from(self.config.context_dim)]);
            key[usize::from(self.config.context_dim)..].copy_from_slice(content);
            let (cv, cc) = ec_mem.query_signed(&key);
            let c_stale = ec_mem.query_staleness(&key);
            let ca = self.context_gate.authority();
            let distrust = self.context_gate.losses >= 3 && ca < 0.15 && self.context_gate.expected_err() > 0.35;
            if !distrust && cc >= 0.20 {
                // Blend context-bound episodic prediction by developmental context_gate authority
                // (plus tentative pull when plain content is genuinely ambiguous/zero).
                let plain_ambig = pc < 0.20 || pv.abs() < 0.15;
                let alpha = if ca >= 0.25 { ca } else if plain_ambig && self.context_gate.retractions == 0 { 0.65 * cc } else { 0.0 };
                if alpha > 0.0 {
                    return Ok((alpha * cv + (1.0 - alpha) * pv, cc.max(pc), c_stale));
                }
            }
        }
        Ok((pv, pc, p_stale))
    }

    /// Strictly read-only solidity belief `(score in [-1, 1], confidence in [0, 1])` for `content`.
    pub fn query_content_solid(&self, content: &[u8]) -> Result<(f32, f32), CoreError> {
        val_bin_obs(content, usize::from(self.config.content_dim))?;
        Ok(self.solid_mem.as_ref().map_or((0.0, 0.0), |sm| sm.query_signed(content)))
    }

    pub(super) fn entity_solid_prob(&self, content: &[u8]) -> f32 {
        let (sv, sc) = self.solid_mem.as_ref().map_or((0.0, 0.0), |sm| sm.query_signed(content));
        if sc >= 0.15 && sv > 0.25 { (sv * sc).clamp(0.0, 1.0) } else { 0.0 }
    }

    /// Strictly read-only predicted next relation probabilities `r_{t+1}` under candidate `action`.
    pub fn query_transition(&self, rel: &[u8], action: u16) -> Result<Vec<f32>, CoreError> {
        val_bin_obs(rel, usize::from(self.config.rel_dim))?;
        val_act_id(action, self.config.num_actions)?;
        let r = usize::from(self.config.rel_dim);
        let slot = &self.slots[self.active_slot];
        let act = slot.encode_sep(rel, usize::from(action), r, self.config.mode, self.config.use_event_driven);
        Ok(slot.predict_rel_from(&act, rel, usize::from(action), r))
    }

    /// Deterministic hash over non-chaotic entity relations for working-memory 2-step oscillation detection.
    pub(super) fn entities_state_hash(&self, entities: &[EntityObs]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut any = false;
        for e in entities {
            if self.is_entity_chaotic(e.id) { continue; }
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
        let (r, na) = (usize::from(self.config.rel_dim), usize::from(self.config.num_actions));
        let mut ig = vec![0.0f32; na];
        let Some(e0) = entities.iter().find(|e| !self.is_entity_chaotic(e.id)) else {
            return ig;
        };
        let slot = &self.slots[self.active_slot];
        for (a, dst) in ig.iter_mut().enumerate() {
            let v_cnt = slot.act_visits.get(a).copied().unwrap_or(0);
            let visit_term = if v_cnt < 6 { 1.40 / (1.0 + 0.65 * v_cnt as f32) } else { 0.0 };
            let stall_cd = slot.act_stall_cd.get(a).copied().unwrap_or(0);
            let unc = if v_cnt < 4 && stall_cd == 0 {
                let act_cur = slot.encode_sep(&e0.rel, a, r, self.config.mode, self.config.use_event_driven);
                let p_cur = slot.predict_rel_from(&act_cur, &e0.rel, a, r);
                let mean_conf = p_cur.iter().map(|&p| (2.0 * p - 1.0).abs()).sum::<f32>() / r.max(1) as f32;
                1.0 - mean_conf
            } else {
                0.0
            };
            let last_t = slot.act_last_tick.get(a).copied().unwrap_or(0);
            let gap_mul = if last_t > 0 && self.tick.saturating_sub(last_t) < 2 { 0.15 } else { 1.0 };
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
    pub fn query_plan_relational(&self, entities: &[EntityObs], pairs: Option<&[PairRelObs]>) -> Result<Option<RelPlan>, CoreError> {
        Ok(self.query_plan_with_suffix_pairs(entities, pairs, true)?.map(|(p, _)| p))
    }

    pub(super) fn query_plan_with_suffix(&self, entities: &[EntityObs], apply_wm: bool) -> Result<Option<(RelPlan, Vec<u16>)>, CoreError> {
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
        let slot = &self.slots[self.active_slot];
        let has_ev = self.vanish_events >= 1;
        let has_sg = self.signed_mode_ready();
        let has_tool_ready = self.config.use_indirect_tool
            && pairs.is_some_and(|ps| !ps.is_empty())
            && self.tool_gate.authority() >= 0.10;
        let has_tool_probe = self.config.use_active_verify
            && self.config.use_indirect_tool
            && pairs.is_some_and(|ps| !ps.is_empty())
            && !has_sg
            && !self.has_signed_mode()
            && self.tool_probe_budget > 0
            && self.tool_gate.authority() < 0.10
            && self.tool_gate.wins >= 1;
        // In vanishing/foraging mode (`!has_sg`), require true entity-relation authority (`rel_only_auth`)
        // so fast 4-bit proprioception never masks unlearned `H_act`/`A_event` right after a slot switch;
        // in relational signed mode (Pong), proprioceptive body authority unlocks alignment immediately.
        let rel_auth = if has_sg || self.has_signed_mode() { slot.max_auth() } else { slot.rel_only_auth() };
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
            if apply_wm && self.config.use_multistep_block && !has_sg && self.vanish_events == 0
                && self.wm_explore_ttl > 0 && let Some(ae) = self.wm_explore_act
                && usize::from(ae) < na && self.wm_inhibit.get(usize::from(ae)).copied().unwrap_or(0.0) < 0.30
            {
                let mut sc = vec![0.0f32; na];
                sc[usize::from(ae)] = 0.20;
                return Ok(Some((RelPlan { best_action: ae, scores: sc, authority: rel_auth }, Vec::new())));
            }
            return Ok(None);
        }

        // Precompute read-only content valences, solidity, staleness, current state proximities, and optional passive rollouts.
        let mut vals: Vec<(f32, f32, f32)> = entities.iter().map(|e| self.query_content_val_stale(&e.content).unwrap_or((0.0, 0.0, 0.0))).collect();
        let mut solids: Vec<f32> = if self.config.use_multistep_block {
            entities.iter().map(|e| self.entity_solid_prob(&e.content)).collect()
        } else {
            vec![0.0; entities.len()]
        };
        let v_nows: Vec<f32> = entities.iter().map(|e| self.predict_v(&e.rel)).collect();
        let vs_nows: Vec<f32> = entities.iter().map(|e| self.predict_vs(&e.rel)).collect();
        let ctrl_w: Vec<f32> = if has_sg { (0..r).map(|k| self.ctrl_weight(k)).collect() } else { Vec::new() };
        let w_auth = self.world_max_auth();
        let rollouts: Vec<Option<(Vec<u8>, f32, f32, f32)>> = if self.config.use_world_rollout && has_sg && w_auth >= 0.45 {
            entities.iter().map(|e| {
                self.query_world_rollout(e.id, &e.rel, 8).ok().flatten().map(|(rf, rc)| {
                    let vf = self.predict_v(&rf);
                    let vsf = self.predict_vs(&rf);
                    (rf, rc, vf, vsf)
                })
            }).collect()
        } else {
            vec![None; entities.len()]
        };
        let any_known_pos = vals.iter().any(|&(v, cf, _)| v >= 0.15 && cf >= 0.15);
        // Under-explored value frontier escape: if the proximity critic has NEVER found a positive
        // entity yet and has been starving for >= 60 ticks, abstain so exploratory steps discover
        // positive utility rather than locking onto a sparse negative-only critic.
        if !has_sg && !any_known_pos && self.vanish_pos_events == 0 && self.ticks_since_pos >= 60
            && beta_cold < 0.08 && !self.wm_evt.is_active() && !has_tool_ready && !has_tool_probe
        {
            return Ok(None);
        }
        let no_pos_ever = self.pos_events == 0 && self.vanish_pos_events == 0;
        let any_other_non_neg = (0..entities.len()).any(|j| vals[j].0 > -0.15 && solids[j] < 0.25 && !self.is_entity_chaotic(entities[j].id));
        let starving = !any_known_pos && self.ticks_since_pos >= 10;
        let max_neg_stale = vals.iter().filter(|&&(v, _, _)| v <= -0.15).map(|&(_, _, st)| st).fold(0.0f32, f32::max);
        let mut eff_vals: Vec<f32> = (0..entities.len()).map(|ei| {
            let (v, cf, stale) = vals[ei];
            if v >= 0.10 {
                v
            } else if v <= -0.15 {
                if no_pos_ever && !any_other_non_neg {
                    // Never seen a positive outcome yet and no other non-negative entity exists:
                    // remain neutral rather than fleeing forever from the sole entity in the world.
                    0.0
                } else if starving && !has_sg && max_neg_stale >= 0.75 && stale >= max_neg_stale - 0.15 {
                    0.38
                } else {
                    v
                }
            } else if !any_known_pos && solids[ei] < 0.25 && !self.is_entity_chaotic(entities[ei].id) {
                0.40 * (1.0 - cf)
            } else {
                0.0
            }
        }).collect();
        self.apply_subgoal_plan_modulation(entities, &mut vals, &mut solids, &mut eff_vals);
        let ig_scores = if beta_cold >= 0.05 { self.compute_info_gain(entities) } else { vec![0.0; na] };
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
        let mut pred_r_cache: Vec<Vec<Vec<u8>>> = if can_util && self.config.use_multistep_block && has_ev && !has_sg {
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
                if self.is_entity_chaotic(e.id) { continue; }
                let act_sep = slot.encode_sep(&e.rel, a, r, self.config.mode, self.config.use_event_driven);
                let act_val = slot.encode_val(&e.rel, a, r, self.config.mode, self.config.use_event_driven);
                if self.config.use_multistep_block && solids[ei] >= 0.25 {
                    let prox_g = (self.event_score(&e.rel) / 0.22).clamp(0.0, 1.0);
                    let pb = solids[ei] * prox_g * slot.predict_block_from(&act_sep, a);
                    if pb >= 0.35 && pb > max_blk { max_blk = pb; }
                }
                let pred_r = slot.predict_rel_from(&act_sep, &e.rel, a, r);
                for k in 0..r { r1_buf[k] = u8::from(pred_r[k] >= 0.5); }
                if r1_buf == e.rel && !slot.is_passive_action(a) {
                    let pl = slot.predict_rel_lin(&e.rel, a, r);
                    for k in 0..r { r1_buf[k] = u8::from(pl[k] >= 0.5); }
                }
                if !pred_r_cache.is_empty() {
                    pred_r_cache[a][ei] = r1_buf.clone();
                }
                if has_ev && !has_sg {
                    let adv_direct = slot.predict_adv_from(&act_val, &e.rel, a, r);
                    let mod_conf = pred_r.iter().map(|&p| (2.0 * p - 1.0).abs()).sum::<f32>() / r.max(1) as f32;
                    let v_next = self.predict_v(&r1_buf);
                    let adv_model = ((v_next - v_nows[ei]) * 5.0).clamp(-1.0, 1.0);
                    let w_mod_base = if slot.updates < 200 { 0.45 } else { 0.30 };
                    let w_mod = if v_nows[ei] >= 0.78 && adv_direct > 0.25 { 0.0 } else { w_mod_base * rel_auth * mod_conf };
                    let prog = ((1.0 - w_mod) * adv_direct + w_mod * adv_model).clamp(-1.0, 1.0);
                    let eff_v = eff_vals[ei];
                    if eff_v > 0.0 && can_util {
                        let prox_w = 0.35 + 0.65 * v_nows[ei];
                        let sc = eff_v * prox_w * prog;
                        if sc > best_pos { best_pos = sc; }
                    } else if eff_v < 0.0 && !has_sg && (can_util || v_cnt >= 1) {
                        let vn = v_nows[ei];
                        let risk = (vn * vn * vn) * (prog + 0.35).max(0.0);
                        sum_neg += 1.8 * eff_v * risk;
                    }
                }
                if has_sg && can_util {
                    let is_pass = slot.is_passive_action(a);
                    let sg_direct = if is_pass { 0.0 } else { slot.predict_sign_from(&act_val, &e.rel, &ctrl_w, a, r) };
                    let pred_changed = pred_r.iter().zip(&e.rel).any(|(&p, &b)| (p - f32::from(b)).abs() > 0.12);
                    let mod_conf = if pred_changed {
                        pred_r.iter().map(|&p| (2.0 * p - 1.0).abs()).sum::<f32>() / r.max(1) as f32
                    } else {
                        0.0
                    };
                    let vs_next = self.predict_vs_probs(&pred_r);
                    let sg_model = if is_pass { 0.0 } else { ((vs_next - vs_nows[ei]) * 8.0).clamp(-1.0, 1.0) };
                    let w_mod = 0.50 * rel_auth * mod_conf;
                    let mut sg = ((1.0 - w_mod) * sg_direct + w_mod * sg_model).clamp(-1.0, 1.0);
                    if let Some((rf, rc, _, vsf)) = &rollouts[ei] {
                        let sg_f = if is_pass {
                            0.0
                        } else {
                            let act_sf = slot.encode_sep(rf, a, r, self.config.mode, self.config.use_event_driven);
                            let act_vf = slot.encode_val(rf, a, r, self.config.mode, self.config.use_event_driven);
                            let pr_f = slot.predict_rel_from(&act_sf, rf, a, r);
                            let pf_chg = pr_f.iter().zip(rf).any(|(&p, &b)| (p - f32::from(b)).abs() > 0.12);
                            let mc_f = if pf_chg {
                                pr_f.iter().map(|&p| (2.0 * p - 1.0).abs()).sum::<f32>() / r.max(1) as f32
                            } else {
                                0.0
                            };
                            let sg_df = slot.predict_sign_from(&act_vf, rf, &ctrl_w, a, r);
                            let sg_mf = ((self.predict_vs_probs(&pr_f) - vsf) * 8.0).clamp(-1.0, 1.0);
                            let wm_f = 0.50 * rel_auth * mc_f;
                            ((1.0 - wm_f) * sg_df + wm_f * sg_mf).clamp(-1.0, 1.0)
                        };
                        let ih_now = self.impact_horizon_score(&e.rel);
                        let ih_fut = self.impact_horizon_score(rf);
                        let appro_mul = if ih_fut >= 0.35 || ih_fut >= ih_now - 0.05 { 1.0 } else { 0.25 };
                        let alpha = (1.10 * w_auth * rc * appro_mul).clamp(0.0, 0.92);
                        sg = ((1.0 - alpha) * sg + alpha * sg_f).clamp(-1.0, 1.0);
                    }
                    if sg > best_sign { best_sign = sg; }
                }
            }
            p_blk1[a] = max_blk;
            sum_neg_per_a[a] = sum_neg;
            let pos_term = if best_pos.is_finite() { best_pos } else { 0.0 };
            let sg_term = if has_sg && best_sign.is_finite() { best_sign } else { 0.0 };
            let ior_pen = if apply_wm { 0.75 * self.wm_inhibit.get(a).copied().unwrap_or(0.0) } else { 0.0 };
            raw_util[a] = w_u * (pos_term + sg_term) + sum_neg - self.act_effort[a];
            *sc_dst = raw_util[a] - ior_pen;
        }
        // Opportunistic arbitration: yield completely (`beta = 0`) whenever utility already offers a
        // clear high-value positive action (unless the slot is undergoing high-volatility contradiction).
        let (u_max, u_min) = util_only.iter().fold((f32::NEG_INFINITY, f32::INFINITY), |(mx, mn), &s| (mx.max(s), mn.min(s)));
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

        if let Some(ps) = pairs && can_util {
            if let Some((t_scores, t_suf)) = self.query_tool_push_scores(entities, ps, &vals, &solids, &p_blk1, apply_wm) {
                let mut bi = 0usize;
                let mut mx = f32::NEG_INFINITY;
                for (i, &s) in t_scores.iter().enumerate() {
                    if s > mx { mx = s; bi = i; }
                }
                return Ok(Some((RelPlan { best_action: bi as u16, scores: t_scores, authority: self.tool_gate.authority() }, t_suf)));
            }
            if has_tool_probe
                && let Some((p_scores, p_suf)) = self.query_tool_probe_scores(entities, ps, &vals, &solids, &p_blk1, apply_wm)
            {
                let mut bi = 0usize;
                let mut mx = f32::NEG_INFINITY;
                for (i, &s) in p_scores.iter().enumerate() {
                    if s > mx { mx = s; bi = i; }
                }
                return Ok(Some((RelPlan { best_action: bi as u16, scores: p_scores, authority: self.tool_gate.authority() }, p_suf)));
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
                    .filter(|&ei| !subset.contains(&ei) && (solids[ei] >= 0.25 || eff_vals[ei] < -0.15))
                    .map(|ei| (ei, v_nows[ei]))
                    .collect();
                obs_ids.sort_by(|a, b| b.1.total_cmp(&a.1));
                for (ei, _) in obs_ids.into_iter().take(3) { subset.push(ei); }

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
                                        let act_s2 = slot.encode_sep(r1, a2, r, self.config.mode, self.config.use_event_driven);
                                        let pb = solids[ei] * prox_g2 * slot.predict_block_from(&act_s2, a2);
                                        if pb >= 0.35 && pb > blk2 { blk2 = pb; }
                                    }
                                }
                                let act_s2 = slot.encode_sep(r1, a2, r, self.config.mode, self.config.use_event_driven);
                                let pr2 = slot.predict_rel_from(&act_s2, r1, a2, r);
                                for k in 0..r { r2_buf[k] = u8::from(pr2[k] >= 0.5); }
                                if r2_buf.as_slice() == r1.as_slice() && !slot.is_passive_action(a2) {
                                    let pl2 = slot.predict_rel_lin(r1, a2, r);
                                    for k in 0..r { r2_buf[k] = u8::from(pl2[k] >= 0.5); }
                                }
                                if a2 == a1 { r2_cont[ei] = r2_buf.clone(); }
                                let eq0 = r2_buf == entities[ei].rel;
                                if !eq0 { all_same = false; }
                                if best_ti == Some(ei) && eq0 { ti_same = true; }
                                if solids[ei] >= 0.25 && eq0 { obs_same = true; }
                                let eff_v = eff_vals[ei];
                                if eff_v != 0.0 {
                                    let v1 = self.predict_v(r1);
                                    let act_v2 = slot.encode_val(r1, a2, r, self.config.mode, self.config.use_event_driven);
                                    let prog2 = slot.predict_adv_from(&act_v2, r1, a2, r);
                                    if eff_v > 0.0 {
                                        let sc2 = eff_v * (0.35 + 0.65 * v1) * prog2;
                                        if sc2 > pos2 { pos2 = sc2; }
                                    } else {
                                        let risk2 = (v1 * v1 * v1) * (prog2 + 0.35).max(0.0);
                                        neg2 += 1.8 * eff_v * risk2;
                                    }
                                }
                            }
                            let is_backtrack = all_same || (ti_same && obs_same);
                            if a2 == a1 && blk2 < 0.45 && !is_backtrack { cont_ok = true; }
                            if is_backtrack { continue; }
                            let p2 = if pos2.is_finite() { pos2 } else { 0.0 };
                            // Detour-unlock bonus strictly for non-retreating orthogonal sidesteps (`imm1[a1] >= -0.15`).
                            let unlock2 = if imm1[a1] >= -0.15 && blk2 < 0.35 && p_blk1[a2] >= 0.35 && imm1[a2] > 0.0 && p2 > 0.0 {
                                0.35 + 0.50 * imm1[a2]
                            } else {
                                0.0
                            };
                            let s2 = if blk2 >= 0.45 { -1.10 * blk2 } else { p2 + unlock2 + neg2 - 1.10 * blk2 };
                            if s2 > best_d2 {
                                best_d2 = s2;
                                win_suf = if unlock2 > 0.0 { vec![a2 as u16] } else { Vec::new() };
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
                                    if r2.is_empty() { continue; }
                                    if solids[ei] >= 0.25 {
                                        let prox_g3 = (self.event_score(r2) / 0.22).clamp(0.0, 1.0);
                                        if prox_g3 > 0.0 {
                                            let act_s3 = slot.encode_sep(r2, a3, r, self.config.mode, self.config.use_event_driven);
                                            let pb = solids[ei] * prox_g3 * slot.predict_block_from(&act_s3, a3);
                                            if pb >= 0.35 && pb > blk3 { blk3 = pb; }
                                        }
                                    }
                                    let eff_v = eff_vals[ei];
                                    if eff_v != 0.0 {
                                        if best_ti == Some(ei) {
                                            let act_s3 = slot.encode_sep(r2, a3, r, self.config.mode, self.config.use_event_driven);
                                            let pr3 = slot.predict_rel_from(&act_s3, r2, a3, r);
                                            for k in 0..r { r3_buf[k] = u8::from(pr3[k] >= 0.5); }
                                            if r3_buf.as_slice() == r2.as_slice() && !slot.is_passive_action(a3) {
                                                let pl3 = slot.predict_rel_lin(r2, a3, r);
                                                for k in 0..r { r3_buf[k] = u8::from(pl3[k] >= 0.5); }
                                            }
                                            if r3_buf == pred_r_cache[a1][ei] || r3_buf == entities[ei].rel { bt3 = true; }
                                        }
                                        let v2 = self.predict_v(r2);
                                        let act_v3 = slot.encode_val(r2, a3, r, self.config.mode, self.config.use_event_driven);
                                        let prog3 = slot.predict_adv_from(&act_v3, r2, a3, r);
                                        if eff_v > 0.0 {
                                            let sc3 = eff_v * (0.35 + 0.65 * v2) * prog3;
                                            if sc3 > pos3 { pos3 = sc3; }
                                        } else {
                                            let risk3 = (v2 * v2 * v2) * (prog3 + 0.35).max(0.0);
                                            neg3 += 1.8 * eff_v * risk3;
                                        }
                                    }
                                }
                                if bt3 || blk3 >= 0.45 { continue; }
                                let p3 = if pos3.is_finite() { pos3 } else { 0.0 };
                                let unlock3 = if blk3 < 0.35 && p_blk1[a3] >= 0.35 && imm1[a3] > 0.0 && p3 > 0.0 {
                                    0.30 + 0.45 * imm1[a3]
                                } else {
                                    0.0
                                };
                                let s3 = 0.85 * (p3 + unlock3 + neg3 - 1.10 * blk3);
                                if s3 > best_d2 {
                                    best_d2 = s3;
                                    win_suf = if unlock3 > 0.0 { vec![a1 as u16, a3 as u16] } else { Vec::new() };
                                }
                            }
                        }
                        let d2_term = if best_d2.is_finite() { best_d2 } else { 0.0 };
                        let ior_pen = if apply_wm { 0.75 * self.wm_inhibit.get(a1).copied().unwrap_or(0.0) } else { 0.0 };
                        scores[a1] = 0.45 * imm1[a1] + 0.90 * d2_term - 1.25 * p_blk1[a1] - ior_pen;
                        best_suffix[a1] = win_suf;
                    }
                }
            } else {
                for a in 0..na { scores[a] -= 1.25 * p_blk1[a]; }
            }
        }
        // Top-down working-memory path commitment bias (automatically yields on unexpected block,
        // close hazard, inhibition of return, or immediate adjacent positive target!).
        if apply_wm && can_util && !has_sg && self.wm_plan_ttl > 0 && let Some(&a_wm) = self.wm_plan.first() {
            let ai = usize::from(a_wm);
            if ai < na {
                let wm_safe = p_blk1[ai] < 0.35
                    && sum_neg_per_a[ai] > -0.25
                    && self.wm_inhibit.get(ai).copied().unwrap_or(0.0) < 0.30;
                let immediate_goal = (0..entities.len()).any(|ei| eff_vals[ei] >= 0.50 && v_nows[ei] >= 0.88);
                if wm_safe && !immediate_goal {
                    scores[ai] += 0.55;
                }
            }
        }
        let (mut bi, mut mx, mut mn) = (0usize, f32::NEG_INFINITY, f32::INFINITY);
        for (i, &s) in scores.iter().enumerate() {
            if s > mx { mx = s; bi = i; }
            if s < mn { mn = s; }
        }
        let raw_mx = raw_util.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let wm_active_plan = apply_wm && can_util && !has_sg && self.wm_plan_ttl > 0 && !self.wm_plan.is_empty();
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
            if apply_wm && self.config.use_multistep_block && !has_sg && self.vanish_events == 0
                && self.wm_explore_ttl > 0 && let Some(ae) = self.wm_explore_act
                && usize::from(ae) < na && self.wm_inhibit.get(usize::from(ae)).copied().unwrap_or(0.0) < 0.30
                && p_blk1[usize::from(ae)] < 0.35 && sum_neg_per_a[usize::from(ae)] > -0.25
            {
                let mut sc = vec![0.0f32; na];
                sc[usize::from(ae)] = 0.20;
                return Ok(Some((RelPlan { best_action: ae, scores: sc, authority: rel_auth }, Vec::new())));
            }
            return Ok(None);
        }
        let suf = if used_d2 { best_suffix[bi].clone() } else { Vec::new() };
        Ok(Some((RelPlan { best_action: bi as u16, scores, authority: rel_auth }, suf)))
    }

    /// Strictly read-only epistemic introspection view (active motor information gain or
    /// Noisy-TV-immune frontier entity curiosity; motor verification is natively unified inside
    /// [`RelGraph::query_plan`] with zero hard motor lock).
    pub fn query_curiosity(&self, entities: &[EntityObs]) -> Result<Option<RelCuriosityPlan>, CoreError> {
        let (c, r) = (usize::from(self.config.content_dim), usize::from(self.config.rel_dim));
        for e in entities {
            val_bin_obs(&e.content, c)?;
            val_bin_obs(&e.rel, r)?;
        }
        if !self.config.use_active_verify || entities.is_empty() {
            return Ok(None);
        }
        if self.epistemic_active && self.epistemic_drive >= 0.15 {
            let ig = self.compute_info_gain(entities);
            if let Some((best_a, &best_s)) = ig.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)) && best_s > 0.0 {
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
            let vals: Vec<(f32, f32, f32)> = entities.iter().map(|e| self.query_content_val_stale(&e.content).unwrap_or((0.0, 0.0, 0.0))).collect();
            let any_known_pos = vals.iter().any(|&(v, cf, _)| v >= 0.15 && cf >= 0.15);
            if !any_known_pos {
                let probe_ent = entities.iter().enumerate()
                    .filter(|&(ei, e)| {
                        let (v, cf, _) = vals[ei];
                        v.abs() < 0.15 && cf < 0.20 && self.entity_solid_prob(&e.content) < 0.25 && !self.is_entity_chaotic(e.id)
                    })
                    .max_by(|&(i, _), &(j, _)| self.predict_v(&entities[i].rel).total_cmp(&self.predict_v(&entities[j].rel)));
                if let Some((_, tgt)) = probe_ent && let Some(plan) = self.query_plan(entities)? {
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
