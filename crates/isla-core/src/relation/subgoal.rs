//! Domain-agnostic M1 endogenous event working memory and instrumental subgoal pathway
//! for [`super::RelGraph`].
//!
//! Binds zero-utility precondition events in `wm_evt`, conditions episodic unlock/valence memory
//! (`epi_evt`, `solid_evt`), and learns Rescorla-Wagner instrumental subgoal credit
//! (`subgoal_mem`) competing against unconditional plain valence on `evt_ctx_gate` / `subgoal_gate`.
//! Contains **ZERO** 2D coordinates, pixels, grids, or object labels.

use super::slot::MotorSlot;
use super::{ELIG_LAMBDA, EV_ALPHA, EntityObs, H_ACT, LR_ADV, LR_LIN, LR_V, RelGraph, SUCC_GAMMA};
use crate::authority::AuthorityGate;
use crate::memory::{ContextMemoryZone, EpisodicMemory};
use crate::ops::val_bin_obs;
use crate::{CoreError, Mode};
use serde::{Deserialize, Serialize};

pub(super) const SUBGOAL_TTL: u16 = 96;

/// M1 optional endogenous-subgoal state (flattened into `RelGraph` serialization for `RG5` parity).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct SubgoalState {
    pub(super) wm_evt: ContextMemoryZone,
    #[serde(default)]
    pub(super) wm_evt_ttl: u16,
    pub(super) epi_evt: EpisodicMemory,
    pub(super) solid_evt: EpisodicMemory,
    pub(super) subgoal_mem: EpisodicMemory,
    pub(super) evt_ctx_gate: AuthorityGate,
    pub(super) subgoal_gate: AuthorityGate,
}

impl SubgoalState {
    pub(super) fn new(content_dim: usize, seed: u64, mode: Mode, use_event_driven: bool) -> Self {
        Self {
            wm_evt: ContextMemoryZone::new(content_dim, 0.975, 0.25, mode).with_event_gate(true),
            wm_evt_ttl: 0,
            epi_evt: EpisodicMemory::new(2 * content_dim, 2, seed ^ 0x4301_0005, mode, true)
                .with_event_driven(use_event_driven),
            solid_evt: EpisodicMemory::new(2 * content_dim, 2, seed ^ 0x4301_0006, mode, true)
                .with_event_driven(use_event_driven),
            subgoal_mem: EpisodicMemory::new(content_dim, 2, seed ^ 0x4301_0007, mode, true)
                .with_event_driven(use_event_driven),
            evt_ctx_gate: AuthorityGate::with_window(1, 0.96, 3.5),
            subgoal_gate: AuthorityGate::with_window(1, 0.96, 3.5),
        }
    }

    pub(super) fn clear_continuity(&mut self) {
        self.wm_evt.clear();
        self.wm_evt_ttl = 0;
    }
}

impl RelGraph {
    /// Strictly read-only instrumental subgoal value `(val in [-1, 1], conf in [0, 1])` for `content`.
    pub fn query_subgoal_val(&self, content: &[u8]) -> Result<(f32, f32), CoreError> {
        val_bin_obs(content, usize::from(self.config.content_dim))?;
        Ok(self.subgoal.subgoal_mem.query_signed(content))
    }

    /// Update M1 endogenous working-memory & Rescorla-Wagner subgoal credit on `utility != 0.0`.
    /// Returns `(hce, suppress_plain_overwrite)` where `suppress_plain_overwrite` is true when
    /// a previously-solid barrier unlocked ONLY under active `wm_evt` (preventing `epi_plain` /
    /// `solid_mem` from erasing the locked state when `wm_evt` is absent).
    pub(super) fn update_subgoal_on_utility(
        &mut self,
        target_content: &[u8],
        plain_pre: f32,
        utility: f32,
        learn: bool,
    ) -> (bool, bool) {
        if !self.config.use_subgoal || self.has_signed_mode() || !self.subgoal.wm_evt.is_active() {
            return (false, false);
        }
        let wm_bits = self.subgoal.wm_evt.active_bits();
        let key = Self::join_pair_content(&wm_bits, target_content);
        let (ev_pre, ev_conf) = self.subgoal.epi_evt.query_signed(&key);
        let (sg_pre, sg_conf) = self.subgoal.subgoal_mem.query_signed(&wm_bits);
        let u_cl = utility.clamp(-1.0, 1.0);
        let wrong_evt = ev_conf >= 0.45 && ev_pre.abs() >= 0.25 && ev_pre * u_cl < 0.0;
        let mut hce = wrong_evt;

        if learn {
            let plain_eff = plain_pre;
            let err_evt = (ev_pre - u_cl).powi(2).min(1.0);
            let err_plain = (plain_eff - u_cl).powi(2).min(1.0);
            if ev_conf >= 0.20
                || (self.subgoal.evt_ctx_gate.authority() >= 0.30 && err_evt > err_plain + 0.05)
            {
                self.subgoal.evt_ctx_gate.observe(
                    self.tick,
                    err_evt,
                    err_plain,
                    ev_conf.max(0.50),
                    wrong_evt,
                    Some(f64::from(err_evt)),
                );
                if wrong_evt
                    && err_evt >= 0.65
                    && (err_plain - err_evt).abs() <= 0.05
                    && self.subgoal.evt_ctx_gate.authority() >= 0.30
                {
                    self.subgoal.evt_ctx_gate.decay_absent(0.75);
                }
            } else {
                self.subgoal.evt_ctx_gate.observe_uncomparable(
                    ev_conf,
                    wrong_evt,
                    Some(f64::from(err_evt)),
                );
            }
            let (_, _, e_hce) = self.subgoal.epi_evt.write_signed(&key, u_cl);
            hce |= e_hce;

            if u_cl > 0.0 {
                self.subgoal.solid_evt.write_signed(&key, -1.0);
                // Rescorla-Wagner blocking: credit the zero-utility precondition `wm_bits` strictly
                // by the positive outcome NOT already predicted unconditionally by `plain_eff`.
                let delta = (u_cl - plain_eff.max(0.0)).max(0.0);
                if delta >= 0.15 {
                    let err_sub = (sg_pre - delta).powi(2).min(1.0);
                    let err_null = (delta * delta).min(1.0);
                    let wrong_sg = sg_conf >= 0.45 && sg_pre <= -0.25;
                    if sg_conf >= 0.20 {
                        self.subgoal.subgoal_gate.observe(
                            self.tick,
                            err_sub,
                            err_null,
                            sg_conf.max(0.50),
                            wrong_sg,
                            Some(f64::from(err_sub)),
                        );
                    } else {
                        self.subgoal.subgoal_gate.observe_uncomparable(
                            sg_conf,
                            wrong_sg,
                            Some(f64::from(err_sub)),
                        );
                    }
                    let (_, _, s_hce) = self
                        .subgoal
                        .subgoal_mem
                        .write_signed(&wm_bits, delta.clamp(0.0, 1.0));
                    hce |= s_hce;
                }
            }
        }
        // Clear endogenous precondition memory after consuming the positive terminal outcome.
        if u_cl > 0.0 {
            self.subgoal.wm_evt.clear();
            self.subgoal.wm_evt_ttl = 0;
        }
        // Never pollute unconditional `epi_plain`/`solid_mem` when the outcome occurred under an
        // active endogenous precondition `wm_evt` (unconditional foods still learn when `wm_evt` is empty).
        (hce, u_cl > 0.0)
    }

    /// Update M1 on entity stall: record locked state when `wm_evt` is empty (clearing stale
    /// `epi_plain`), or falsify/retract `wm_evt` when an expected unlock fails (key swap / decoy!).
    pub(super) fn update_subgoal_on_stall(
        &mut self,
        target_content: &[u8],
        ents: &[EntityObs],
        adv_toward: f32,
    ) -> bool {
        if !self.config.use_subgoal || self.has_signed_mode() {
            return false;
        }
        if !self.subgoal.wm_evt.is_active() {
            // Bumping a solid barrier without any precondition proves unconditional utility is 0.
            let (pv, pc) = self.plain_content_val(target_content);
            if pc >= 0.15 && pv > 0.10 {
                self.epi_plain.write_signed(target_content, 0.0);
            }
            return false;
        }
        let wm_bits = self.subgoal.wm_evt.active_bits();
        let key = Self::join_pair_content(&wm_bits, target_content);
        let (ev_pre, ev_conf) = self.subgoal.epi_evt.query_signed(&key);
        let (sg_pre, sg_conf) = self.subgoal.subgoal_mem.query_signed(&wm_bits);

        // Direct contradiction ONLY when `(wm_evt, target_content)` was specifically expected to
        // unlock! Bumping an unrelated static wall while carrying a key only marks `(key, wall)`
        // solid without revoking the key or clearing `wm_evt`.
        let expected_this_unlock = ev_conf >= 0.20 && ev_pre >= 0.25;
        let is_confirmed_barrier = self.entity_solid_prob(target_content) >= 0.25;
        if self.slots[self.active_slot].rel_only_auth() < 0.35
            || (!expected_this_unlock
                && (!is_confirmed_barrier || (adv_toward < 0.10 && self.vanish_events < 3)))
        {
            return false;
        }
        self.subgoal.solid_evt.write_signed(&key, 1.0);
        let mut hce = false;
        if expected_this_unlock {
            let wrong_evt = ev_conf >= 0.45 && ev_pre >= 0.25;
            let wrong_sg = sg_conf >= 0.45 && sg_pre >= 0.25;
            hce = wrong_evt || wrong_sg;
            self.subgoal.epi_evt.write_signed(&key, -0.50);
            self.subgoal.evt_ctx_gate.observe(
                self.tick,
                1.0,
                0.0,
                ev_conf.max(0.70),
                wrong_evt,
                Some(1.0),
            );
            if self.subgoal.evt_ctx_gate.authority() >= 0.30 {
                self.subgoal.evt_ctx_gate.decay_absent(0.15);
            }
            self.subgoal.subgoal_mem.write_signed(&wm_bits, -0.60);
            self.subgoal.subgoal_gate.observe(
                self.tick,
                1.0,
                0.0,
                sg_conf.max(0.70),
                wrong_sg,
                Some(1.0),
            );
            if self.subgoal.subgoal_gate.authority() >= 0.30 {
                self.subgoal.subgoal_gate.decay_absent(0.15);
            }
            // Release failed precondition so the agent immediately seeks an alternative precondition.
            self.subgoal.wm_evt.clear();
            self.subgoal.wm_evt_ttl = 0;
        } else if is_confirmed_barrier {
            // Check whether ANY other solid barrier in the current scene remains untested under `wm_bits`.
            let any_other_untested_solid = ents.iter().any(|e| {
                if e.content == target_content || self.entity_solid_prob(&e.content) < 0.25 {
                    return false;
                }
                let k2 = Self::join_pair_content(&wm_bits, &e.content);
                let (s2, c2) = self.subgoal.solid_evt.query_signed(&k2);
                c2 < 0.20 || s2 <= 0.0
            });
            if !any_other_untested_solid && !(sg_conf >= 0.25 && sg_pre >= 0.25) {
                // First-time decoy discovery: every known barrier stayed solid under `wm_bits` ->
                // mark decoy negative in `subgoal_mem` without penalizing `subgoal_gate` for an
                // unpredicted cold-start probe!
                self.subgoal.subgoal_mem.write_signed(&wm_bits, -0.35);
                self.subgoal
                    .subgoal_gate
                    .observe_uncomparable(sg_conf, false, None);
                self.subgoal.wm_evt.clear();
                self.subgoal.wm_evt_ttl = 0;
            }
        }
        hce
    }

    /// Advance `wm_evt_ttl` on zero-utility ticks and latch clean zero-utility contact vanishes
    /// (or content state changes at contact) into `wm_evt`.
    pub(super) fn update_wm_evt_zero_step(
        &mut self,
        ents: &[EntityObs],
        matched: &[(usize, usize)],
        vanished: &[usize],
        prev_action: Option<u16>,
        self_stalled: bool,
        learn: bool,
    ) {
        if !self.config.use_subgoal || self.has_signed_mode() {
            return;
        }
        if self.subgoal.wm_evt.is_active() {
            // Only tick down endogenous precondition TTL once the agent has experienced >= 2
            // terminal rewards and matured motor navigation (prevents cold-start directional
            // exploration from dropping a valid key pickup and writing negative subgoal credit!).
            let can_nav =
                self.vanish_pos_events >= 2 && self.slots[self.active_slot].rel_only_auth() >= 0.30;
            if can_nav && self.subgoal.wm_evt_ttl > 0 {
                self.subgoal.wm_evt_ttl = self.subgoal.wm_evt_ttl.saturating_sub(1);
            }
            if can_nav && self.subgoal.wm_evt_ttl == 0 {
                if learn {
                    let wm_bits = self.subgoal.wm_evt.active_bits();
                    let (sg_pre, sg_conf) = self.subgoal.subgoal_mem.query_signed(&wm_bits);
                    if sg_conf >= 0.20 && sg_pre >= 0.25 {
                        self.subgoal.subgoal_mem.write_signed(&wm_bits, -0.20);
                        self.subgoal.subgoal_gate.observe(
                            self.tick,
                            0.85,
                            0.25,
                            sg_conf.max(0.55),
                            sg_conf >= 0.45,
                            Some(0.75),
                        );
                    }
                }
                self.subgoal.wm_evt.clear();
            }
        }
        let Some(a) = prev_action else {
            return;
        };
        if self_stalled || ents.is_empty() {
            return;
        }
        // 1. Clean single-entity zero-utility contact vanish (e.g. picking up a key/token).
        let mut latched: Option<(Vec<u8>, Vec<u8>, Vec<Vec<(usize, f32)>>)> = None;
        if vanished.len() == 1 {
            let pi = vanished[0];
            let pe = &self.prev_entities[pi];
            let (pv_z, pc_z) = self.plain_content_val(&pe.content);
            let known_direct_val = pc_z >= 0.25 && pv_z.abs() >= 0.25;
            if !pe.is_chaotic() && pe.age >= 1 && pe.content_flip_ema < 0.20 && !known_direct_val {
                // During early multi-directional contact bootstrapping (`vanish_events < 6`),
                // accept any clean single-entity vanish on a non-stalled executed action; known
                // direct-utility items (`known_direct_val`) never latch into `wm_evt`.
                let prox_ok = self.vanish_events < 6
                    || self.event_score(&pe.rel) >= 0.20
                    || self.predict_v(&pe.rel) >= 0.65;
                if prox_ok {
                    latched = Some((pe.content.clone(), pe.rel.clone(), pe.v_elig.clone()));
                }
            }
        }
        // 2. Non-vanishing state switch at contact (strictly for discrete symbolic inputs so 2D
        //    pixel 4-connected adjacency jitter never fabricates phantom key pickups).
        if latched.is_none() && self.config.proprio_dim == 0 {
            for &(pi, ci) in matched {
                let pe = &self.prev_entities[pi];
                if pe.is_chaotic() || pe.age < 3 || pe.content_flip_ema >= 0.20 {
                    continue;
                }
                if pe.content != ents[ci].content {
                    let prox_ok = self.vanish_events == 0
                        || self.event_score(&pe.rel) >= 0.30
                        || self.predict_v(&pe.rel) >= 0.72;
                    if prox_ok {
                        latched = Some((pe.content.clone(), pe.rel.clone(), pe.v_elig.clone()));
                        break;
                    }
                }
            }
        }
        if let Some((ct, pe_rel, pe_v_elig)) = latched {
            let keep_existing_key = self.subgoal.wm_evt.is_active() && {
                let old_bits = self.subgoal.wm_evt.active_bits();
                let (sv_old, sc_old) = self.subgoal.subgoal_mem.query_signed(&old_bits);
                let (sv_new, sc_new) = self.subgoal.subgoal_mem.query_signed(&ct);
                sc_old >= 0.20 && sv_old >= 0.20 && sc_new >= 0.20 && sv_new <= -0.15
            };
            if !keep_existing_key {
                self.subgoal.wm_evt.clear();
                self.subgoal.wm_evt.step(&ct);
                self.subgoal.wm_evt_ttl = SUBGOAL_TTL;
            }
            if learn {
                if let Some(sm) = self.solid_mem.as_mut() {
                    sm.write_signed(&ct, -1.0);
                }
                // Bootstrap emergent contact prototype (`vanish_rel`) & `V(rel)` even before the
                // very first terminal `+1.0` reward so the agent learns what contact looks like.
                self.vanish_events = self.vanish_events.saturating_add(1);
                let alpha = if self.vanish_events == 1 {
                    1.0
                } else {
                    EV_ALPHA * 0.5
                };
                for (dst, &b) in self.vanish_rel.iter_mut().zip(&pe_rel) {
                    *dst = (1.0 - alpha) * *dst + alpha * f32::from(b);
                }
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
                    let pred = self.predict_v_from(spikes);
                    let step = (LR_V * 1.1 * lam / norm) * (disc - pred);
                    for &(j, v) in spikes {
                        self.w_out_v[j] = (self.w_out_v[j] + step * v).clamp(-0.2, 1.5);
                    }
                    disc *= SUCC_GAMMA;
                    lam *= ELIG_LAMBDA;
                }
                let (ai, r, na, mode, ed) = (
                    usize::from(a),
                    usize::from(self.config.rel_dim),
                    usize::from(self.config.num_actions),
                    self.config.mode,
                    self.config.use_event_driven,
                );
                let slot = &mut self.slots[self.active_slot];
                let act_v = slot.encode_val(&pe_rel, ai, r, mode, ed);
                if !act_v.is_empty() {
                    let norm = act_v.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
                    let row = ai * H_ACT;
                    let hid = act_v
                        .iter()
                        .map(|&(j, v)| slot.w_out_succ[row + j] * v)
                        .sum::<f32>()
                        .clamp(-1.0, 1.0);
                    let step = (LR_ADV * 1.1 / norm) * (1.0 - hid);
                    for &(j, v) in &act_v {
                        slot.w_out_succ[row + j] =
                            (slot.w_out_succ[row + j] + step * v).clamp(-1.5, 1.5);
                    }
                    MotorSlot::update_lin(&mut slot.w_lin_adv, &pe_rel, ai, na, r, 1.0, LR_LIN);
                }
            }
        }
    }

    /// M1 read-only modulation inside `query_plan`: applies conditional unlock (`epi_evt` / `solid_evt`)
    /// when `wm_evt` is active, or instrumental subgoal pull (`subgoal_mem`) when `wm_evt` is empty.
    pub(super) fn apply_subgoal_plan_modulation(
        &self,
        entities: &[EntityObs],
        vals: &mut [(f32, f32, f32)],
        solids: &mut [f32],
        eff_vals: &mut [f32],
    ) {
        if !self.config.use_subgoal || self.has_signed_mode() {
            return;
        }
        let any_direct_pos =
            (0..entities.len()).any(|i| vals[i].0 >= 0.25 && vals[i].1 >= 0.20 && solids[i] < 0.25);
        if self.subgoal.wm_evt.is_active() {
            let wm_bits = self.subgoal.wm_evt.active_bits();
            let (sg_w, sg_wc) = self.subgoal.subgoal_mem.query_signed(&wm_bits);
            let ca = self.subgoal.evt_ctx_gate.authority();
            let distrust = self.subgoal.evt_ctx_gate.losses >= 3
                && ca < 0.15
                && self.subgoal.evt_ctx_gate.expected_err() > 0.35;
            let mut is_wm_target = vec![false; entities.len()];
            let mut any_wm_target = false;
            for (ei, e) in entities.iter().enumerate() {
                if self.is_entity_chaotic(e.id) {
                    continue;
                }
                let key = Self::join_pair_content(&wm_bits, &e.content);
                let (ev, ec) = self.subgoal.epi_evt.query_signed(&key);
                let (sev, sec) = self.subgoal.solid_evt.query_signed(&key);
                let s_stale = self.subgoal.solid_evt.query_staleness(&key);
                if !distrust && ec >= 0.20 && ev >= 0.25 {
                    let alpha = if ca >= 0.10 {
                        ca.max(0.55)
                    } else {
                        (0.45 * ec).min(0.45)
                    };
                    let blended = (alpha * ev + (1.0 - alpha) * vals[ei].0).clamp(-1.0, 1.0);
                    vals[ei] = (
                        blended,
                        ec.max(vals[ei].1),
                        self.subgoal.epi_evt.query_staleness(&key),
                    );
                    solids[ei] = 0.0;
                    eff_vals[ei] = blended.max(eff_vals[ei]);
                    is_wm_target[ei] = true;
                    any_wm_target = true;
                } else if solids[ei] >= 0.25 && !any_direct_pos {
                    let untested_under_wm = sec < 0.20 || sev <= 0.0;
                    let any_ret = self.subgoal.evt_ctx_gate.retractions > 0
                        || self.subgoal.subgoal_gate.retractions > 0
                        || (sg_wc >= 0.20 && sg_w <= -0.15);
                    let stale_reprobe = self.ticks_since_pos >= 12 && (s_stale > 0.0 || any_ret);
                    if untested_under_wm || stale_reprobe {
                        // Epistemic unlock test: previously-solid barrier has not been confirmed
                        // solid under the new endogenous `wm_evt` state (strictly when no direct
                        // positive food is already available!).
                        solids[ei] = 0.0;
                        eff_vals[ei] = eff_vals[ei].max(0.55);
                        is_wm_target[ei] = true;
                        any_wm_target = true;
                    }
                }
            }
            if any_wm_target {
                // While carrying a precondition toward a known or untested unlock target, suppress
                // cold-start curiosity pull on unrelated zero-utility items (prevents detouring onto
                // decoys/other keys and overwriting `wm_evt` before reaching the door!).
                for (ei, &is_tgt) in is_wm_target.iter().enumerate() {
                    if !is_tgt && vals[ei].0 < 0.15 {
                        eff_vals[ei] = 0.0;
                    }
                }
            }
            return;
        }
        // `wm_evt` is empty: apply instrumental subgoal value to known preconditions (strictly below
        // direct terminal rewards when a direct positive entity is already available).
        let sa = self.subgoal.subgoal_gate.authority();
        let mut sub_infos: Vec<(f32, f32, f32)> = Vec::with_capacity(entities.len());
        let mut any_pos_sub = false;
        let mut max_neg_sub_stale = 0.0f32;
        for (ei, e) in entities.iter().enumerate() {
            let (sv, sc) = self.subgoal.subgoal_mem.query_signed(&e.content);
            let st = self.subgoal.subgoal_mem.query_staleness(&e.content);
            if sc >= 0.20 && sv >= 0.20 && solids[ei] < 0.25 {
                any_pos_sub = true;
            }
            if sc >= 0.20 && sv <= -0.15 && solids[ei] < 0.25 {
                max_neg_sub_stale = max_neg_sub_stale.max(st);
            }
            sub_infos.push((sv, sc, st));
        }
        for (ei, e) in entities.iter().enumerate() {
            if self.is_entity_chaotic(e.id) || solids[ei] >= 0.25 {
                continue;
            }
            let (sv, sc, stale) = sub_infos[ei];
            if sc >= 0.20 && sv >= 0.20 {
                let gate_mul = if sa >= 0.10 {
                    0.45 + 0.55 * sa
                } else if !any_direct_pos {
                    0.45 * sc
                } else {
                    0.0
                };
                if gate_mul > 0.0 {
                    eff_vals[ei] = eff_vals[ei].max(0.88 * sv * gate_mul);
                }
            } else if sc >= 0.20 && sv <= -0.15 {
                // Known useless decoy: suppress cold-start exploration pull unless starving & stalest
                // (enables automatic key-swap recovery when the old key just failed!).
                if !any_direct_pos
                    && !any_pos_sub
                    && self.ticks_since_pos >= 12
                    && stale >= max_neg_sub_stale - 0.05
                {
                    eff_vals[ei] = eff_vals[ei].max(0.48);
                } else if vals[ei].0.abs() < 0.15 {
                    eff_vals[ei] = 0.0;
                }
            } else if !any_direct_pos && any_pos_sub && sc < 0.20 && vals[ei].1 < 0.20 {
                // When a confirmed positive subgoal already exists, do not let untested zero-utility
                // distractors outscore it via proximity-weighted cold-start curiosity!
                eff_vals[ei] = 0.0;
            }
        }
        // Starvation escape when NO non-solid entities remain in the scene (e.g. every key already
        // consumed before a timeout): allow probing solid barriers so the agent cannot loop forever.
        if !any_direct_pos
            && !any_pos_sub
            && self.ticks_since_pos >= 24
            && eff_vals.iter().all(|&v| v <= 0.0)
        {
            for (ei, e) in entities.iter().enumerate() {
                if !self.is_entity_chaotic(e.id) && solids[ei] >= 0.25 {
                    solids[ei] = 0.0;
                    eff_vals[ei] = 0.42;
                }
            }
        }
    }

    // ===================== M2: Pairwise Conditional Tool Causality =====================
}
