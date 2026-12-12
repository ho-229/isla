//! Domain-agnostic indirect entity-to-entity causality for [`super::RelGraph`]:
//! - **M1 (`use_subgoal`)**: Endogenous event working memory (`wm_evt`) + conditional episodic
//!   unlock/valence memory (`epi_evt`, `solid_evt`) + Rescorla-Wagner instrumental subgoal credit
//!   (`subgoal_mem`) competing against unconditional plain valence on `evt_ctx_gate` / `subgoal_gate`.
//! - **M2 (`use_indirect_tool`)**: Anonymous directed pairwise relations (`PairRelObs`) +
//!   conditional detachable tool discovery (`tool_mem`, `tool_gate`) with static-wall, nailed-tool,
//!   rigid-follow, and autonomous-motion falsification + indirect `(tool, target)` utility
//!   attribution (`indirect_val_mem`, `tool_goal_gate`) + pure-relational push-pose navigation.
//!
//! Contains **ZERO** 2D coordinates, pixels, grids, or object labels.

use super::slot::MotorSlot;
use super::{
    ELIG_LAMBDA, ELIG_LEN, EV_ALPHA, EntityObs, H_ACT, LR_ADV, LR_LIN, LR_V, PairRelObs, RelGraph,
    SUCC_GAMMA,
};
use crate::authority::AuthorityGate;
use crate::memory::{ContextMemoryZone, EpisodicMemory};
use crate::ops::{brier_scaled, val_bin_obs};
use crate::{CoreError, Mode};
use serde::{Deserialize, Serialize};

pub(super) const SUBGOAL_TTL: u16 = 96;

/// Upper-layer ("WHAT") goal proposal executed by `plan.rs`'s single unified lower-layer ("HOW")
/// obstacle-aware motor executor (shared by `M2`, `E3`, and future communicative/symbolic actions).
pub(super) enum GoalProposal {
    /// Execute a single verified immediate action (e.g. already at `push_pose[action]`).
    ExecuteAction {
        action: usize,
        weight: f32,
        authority: f32,
    },
    /// Take a clean non-contact buffer action (e.g. respecting `min_gap = 2` before re-probing).
    BufferAction {
        entity_idx: usize,
        avoid_action: usize,
        weight: f32,
        authority: f32,
    },
    /// Navigate `self` around solid walls to `push_pose[desired_action]` on `entity_idx`.
    ReachPose {
        entity_idx: usize,
        desired_action: usize,
        weight: f32,
        authority: f32,
    },
}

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

/// M2 + E3 optional pairwise indirect-tool state (flattened into `RelGraph` serialization for `RG5` parity).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct ToolCausalityState {
    #[serde(default)]
    pub(super) prev_pairs: Vec<PairRelObs>,
    #[serde(default)]
    pub(super) prev_pair_v_elig: Vec<(u32, u32, Vec<Vec<(usize, f32)>>)>,
    pub(super) tool_mem: EpisodicMemory,
    pub(super) tool_gate: AuthorityGate,
    pub(super) indirect_val_mem: EpisodicMemory,
    pub(super) tool_goal_gate: AuthorityGate,
    #[serde(default)]
    pub(super) tool_stall_streak: u8,
    #[serde(default)]
    pub(super) tool_stall_actions: Vec<u16>,
    #[serde(default)]
    pub(super) rigid_suspect: Vec<(u32, u8)>,
    #[serde(default)]
    pub(super) auto_moved_ids: Vec<(u32, u8)>,
    #[serde(default)]
    pub(super) last_comove_pose: Vec<(u32, Vec<u8>, u16)>,
    #[serde(default)]
    pub(super) tool_probe_budget: u16,
    #[serde(default)]
    pub(super) tool_probe_episodes: u8,
    #[serde(default)]
    pub(super) tool_probe_last_act: Option<u16>,
    #[serde(default)]
    pub(super) tool_probe_same_dir_streak: u8,
    #[serde(default)]
    pub(super) tool_probe_last_tick: u64,
    #[serde(default)]
    pub(super) tool_spontaneous_wins: u64,
    #[serde(default)]
    pub(super) tool_probe_wins: u64,
    #[serde(default)]
    pub(super) tool_probe_steps: u64,
    #[serde(default)]
    pub(super) tool_probe_handbacks: u64,
    #[serde(default)]
    pub(super) tool_probe_aborts: u64,
}

impl ToolCausalityState {
    pub(super) fn new(content_dim: usize, seed: u64, mode: Mode, use_event_driven: bool) -> Self {
        Self {
            prev_pairs: Vec::new(),
            prev_pair_v_elig: Vec::new(),
            tool_mem: EpisodicMemory::new(content_dim, 2, seed ^ 0x4301_0008, mode, true)
                .with_event_driven(use_event_driven),
            tool_gate: AuthorityGate::with_window(2, 0.96, 4.0),
            indirect_val_mem: EpisodicMemory::new(
                2 * content_dim,
                2,
                seed ^ 0x4301_0009,
                mode,
                true,
            )
            .with_event_driven(use_event_driven),
            tool_goal_gate: AuthorityGate::with_window(1, 0.96, 3.5),
            tool_stall_streak: 0,
            tool_stall_actions: Vec::new(),
            rigid_suspect: Vec::new(),
            auto_moved_ids: Vec::new(),
            last_comove_pose: Vec::new(),
            tool_probe_budget: 0,
            tool_probe_episodes: 0,
            tool_probe_last_act: None,
            tool_probe_same_dir_streak: 0,
            tool_probe_last_tick: 0,
            tool_spontaneous_wins: 0,
            tool_probe_wins: 0,
            tool_probe_steps: 0,
            tool_probe_handbacks: 0,
            tool_probe_aborts: 0,
        }
    }

    pub(super) fn clear_continuity(&mut self) {
        self.tool_stall_streak = 0;
        self.tool_stall_actions.clear();
        self.prev_pairs.clear();
        self.prev_pair_v_elig.clear();
        self.rigid_suspect.clear();
        self.auto_moved_ids.clear();
        self.last_comove_pose.clear();
        self.reset_probe_on_slot_switch();
    }

    #[inline]
    pub(super) fn mark_tool_stalled(&mut self, act: usize) {
        let a = u16::try_from(act).unwrap_or(u16::MAX);
        if !self.tool_stall_actions.contains(&a) {
            self.tool_stall_actions.push(a);
        }
    }

    #[inline]
    pub(super) fn is_tool_stalled(&self, act: usize) -> bool {
        u16::try_from(act).is_ok_and(|a| self.tool_stall_actions.contains(&a))
    }

    #[inline]
    pub(super) fn tool_stall_dirs(&self) -> usize {
        self.tool_stall_actions.len()
    }

    pub(super) fn reset_probe_on_slot_switch(&mut self) {
        self.tool_probe_budget = 0;
        self.tool_probe_last_act = None;
        self.tool_probe_same_dir_streak = 0;
    }

    pub(super) fn validate_state(&self, rel_dim: usize) -> Result<(), CoreError> {
        for p in &self.prev_pairs {
            val_bin_obs(&p.rel, rel_dim)?;
        }
        Ok(())
    }
}

/// Result of per-step pairwise tool analysis before utility attribution.
pub(super) struct ToolStepInfo {
    pub(super) pushed_tool_id: Option<u32>,
    pub(super) pushed_tool_prev_idx: Option<usize>,
    pub(super) any_tool_hce: bool,
}

impl RelGraph {
    /// Strictly read-only instrumental subgoal value `(val in [-1, 1], conf in [0, 1])` for `content`.
    pub fn query_subgoal_val(&self, content: &[u8]) -> Result<(f32, f32), CoreError> {
        val_bin_obs(content, usize::from(self.config.content_dim))?;
        Ok(self.subgoal.subgoal_mem.query_signed(content))
    }

    /// Strictly read-only conditional tool controllability belief `(val in [-1, 1], conf in [0, 1])`.
    pub fn query_tool_ctrl(&self, content: &[u8]) -> Result<(f32, f32), CoreError> {
        val_bin_obs(content, usize::from(self.config.content_dim))?;
        Ok(self.tool.tool_mem.query_signed(content))
    }

    /// Strictly read-only indirect utility `(val in [-1, 1], conf in [0, 1])` for bringing `tool_content`
    /// into contact with `target_content`.
    pub fn query_indirect_val(
        &self,
        tool_content: &[u8],
        target_content: &[u8],
    ) -> Result<(f32, f32), CoreError> {
        let c = usize::from(self.config.content_dim);
        val_bin_obs(tool_content, c)?;
        val_bin_obs(target_content, c)?;
        let mut key = Vec::with_capacity(2 * c);
        key.extend_from_slice(tool_content);
        key.extend_from_slice(target_content);
        Ok(self.tool.indirect_val_mem.query_signed(&key))
    }

    pub(super) fn join_pair_content(a: &[u8], b: &[u8]) -> Vec<u8> {
        let mut k = Vec::with_capacity(a.len() + b.len());
        k.extend_from_slice(a);
        k.extend_from_slice(b);
        k
    }

    #[inline]
    pub(super) fn is_entity_auto_moved(&self, id: u32) -> bool {
        self.tool
            .auto_moved_ids
            .iter()
            .any(|&(eid, cnt)| eid == id && cnt >= 2)
    }

    #[inline]
    pub(super) fn is_entity_rigid_suspect(&self, id: u32) -> bool {
        self.tool
            .rigid_suspect
            .iter()
            .any(|&(eid, cnt)| eid == id && cnt >= 2)
    }

    #[inline]
    fn bump_counter(list: &mut Vec<(u32, u8)>, id: u32) {
        if let Some((_, cnt)) = list.iter_mut().find(|(eid, _)| *eid == id) {
            *cnt = cnt.saturating_add(1).min(16);
        } else {
            if list.len() >= 64 {
                list.remove(0);
            }
            list.push((id, 1));
        }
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

    fn find_pair<'a>(pairs: &'a [PairRelObs], src: u32, dst: u32) -> Option<&'a [u8]> {
        pairs
            .iter()
            .find(|p| p.src_id == src && p.dst_id == dst)
            .map(|p| p.rel.as_slice())
    }

    /// Detect conditional tool push, autonomous-motion falsification, rigid-follow falsification,
    /// and nailed-tool retraction from `prev_pairs -> cur_pairs`.
    pub(super) fn update_indirect_tool_step(
        &mut self,
        ents: &[EntityObs],
        pairs: &[PairRelObs],
        matched: &[(usize, usize)],
        prev_action: Option<u16>,
        self_stalled: bool,
        proprio_moved: bool,
        utility: f32,
        learn: bool,
    ) -> ToolStepInfo {
        let mut info = ToolStepInfo {
            pushed_tool_id: None,
            pushed_tool_prev_idx: None,
            any_tool_hce: false,
        };
        if !self.config.use_indirect_tool
            || !learn
            || self.tool.prev_pairs.is_empty()
            || pairs.is_empty()
        {
            return info;
        }
        // Strict actionless boundary: `prev_action == None` never mutates tool memory,
        // autonomous-motion counters, rigid counters, push poses, or `tool_gate`.
        let Some(a) = prev_action else {
            return info;
        };
        let ai = usize::from(a);
        let r = usize::from(self.config.rel_dim);
        let na = usize::from(self.config.num_actions);
        let (mode, ed) = (self.config.mode, self.config.use_event_driven);

        // Identify matched entities whose relation to `self` changed (or proprioception confirmed motion).
        let self_moved_world = !self_stalled
            && (proprio_moved
                || matched.iter().any(|&(pi, ci)| {
                    !self.prev_entities[pi].is_chaotic()
                        && self.prev_entities[pi].rel != ents[ci].rel
                }));

        // Skip autonomous/push/rigid detection on `utility != 0.0` respawn ticks (handled by
        // `try_indirect_utility_attribution`) so teleporting respawns never spoof tool motion!
        if utility != 0.0 {
            return info;
        }
        let was_probing = self.tool.tool_probe_budget > 0;
        let mut closed_probe = false;
        if was_probing {
            self.tool.tool_probe_budget = self.tool.tool_probe_budget.saturating_sub(1);
            self.tool.tool_probe_steps = self.tool.tool_probe_steps.saturating_add(1);
        }
        // 1. Autonomous motion check (strictly under executed action + >= 2 independent stationary
        //    reference landmarks so single-reference pairwise ambiguity never misassigns motion).
        let prev_pairs_snap = self.tool.prev_pairs.clone();
        for &(pi, ci) in matched {
            let aid = ents[ci].id;
            let pe_a = &self.prev_entities[pi];
            if pe_a.is_chaotic() {
                continue;
            }
            let mut changed_refs = 0u32;
            let mut total_refs = 0u32;
            for &(lpi, lci) in matched {
                let lid = ents[lci].id;
                if lid == aid
                    || self.prev_entities[lpi].is_chaotic()
                    || self.is_entity_auto_moved(lid)
                {
                    continue;
                }
                if let (Some(pr0), Some(pr1)) = (
                    Self::find_pair(&prev_pairs_snap, aid, lid),
                    Self::find_pair(pairs, aid, lid),
                ) {
                    total_refs += 1;
                    if pr0 != pr1 {
                        changed_refs += 1;
                    }
                }
            }
            if total_refs < 2 || changed_refs == 0 {
                continue;
            }
            let stayed_with_self = !self_stalled && pe_a.rel == ents[ci].rel;
            if !stayed_with_self && (self_stalled || changed_refs * 2 >= total_refs) {
                Self::bump_counter(&mut self.tool.auto_moved_ids, aid);
                if self.is_entity_auto_moved(aid) {
                    let (tv, tc) = self.tool.tool_mem.query_signed(&pe_a.content);
                    let ct_auto = pe_a.content.clone();
                    self.tool.tool_mem.write_signed(&ct_auto, -0.8);
                    if tc >= 0.20 && tv > 0.15 {
                        self.tool.tool_gate.observe(
                            self.tick,
                            1.0,
                            0.0,
                            tc.max(0.65),
                            tc >= 0.45,
                            Some(1.0),
                        );
                        if self.tool.tool_gate.authority() >= 0.25 {
                            self.tool.tool_gate.decay_absent(0.15);
                        }
                        if was_probing && !closed_probe {
                            self.tool.tool_probe_budget = 0;
                            self.tool.tool_probe_aborts =
                                self.tool.tool_probe_aborts.saturating_add(1);
                            closed_probe = true;
                        }
                    }
                }
            }
        }

        // 2. Active push detection vs Rigid-Follow falsification when `self` genuinely moved!
        //    Collect ALL co-moving candidates first and credit ONLY the single most proximal
        //    counterfactual contact candidate (prevents a distant stationary `Goal` sitting in a
        //    coarse `d >= 5` bin from hijacking `Box`'s push when `Goal` appears earlier in `matched`!).
        if self_moved_world {
            struct PushCand {
                pi: usize,
                aid: u32,
                score: f32,
                err_tool_sum: f32,
                err_null_sum: f32,
                conf_sum: f32,
                n_eval: u32,
            }
            let mut best_push: Option<PushCand> = None;
            for &(pi, ci) in matched {
                let aid = ents[ci].id;
                let pe_a = &self.prev_entities[pi];
                if pe_a.is_chaotic()
                    || pe_a.content_flip_ema >= 0.20
                    || self.is_entity_auto_moved(aid)
                {
                    continue;
                }
                let (pv_a, pc_a) = self.plain_content_val(&pe_a.content);
                if pc_a >= 0.25 && pv_a.abs() >= 0.25 {
                    continue;
                }
                if pe_a.rel != ents[ci].rel {
                    // `self` moved cleanly away from / sideways relative to `A` -> proves detachability!
                    self.tool.rigid_suspect.retain(|&(eid, _)| eid != aid);
                    // Direct causal falsification of a false non-contact `push_pose[ai]`: if `self`
                    // executed `ai` cleanly (`!self_stalled`) from `push_pose[ai]` (`pm >= 0.86`)
                    // yet `A` did NOT co-move with `self`, `push_pose[ai]` was a spurious distant pose
                    // (e.g. a coarse-bin stationary landmark on Push #1) -> immediately retract it!
                    let pm_fail = self.slots[self.active_slot].push_pose_match(&pe_a.rel, ai, r);
                    let total_pp: u32 = self.slots[self.active_slot].push_pose_n.iter().sum();
                    if pm_fail >= 0.86 && total_pp <= 3 {
                        let (tv, tc) = self.tool.tool_mem.query_signed(&pe_a.content);
                        if tc >= 0.20 && tv >= 0.25 {
                            let ct = pe_a.content.clone();
                            self.tool.tool_mem.write_signed(&ct, -0.60);
                            if self.slots[self.active_slot].push_pose_n[ai] <= 3
                                || self.tool.tool_gate.authority() < 0.35
                            {
                                self.slots[self.active_slot].push_pose_n[ai] = 0;
                                let row = ai * r;
                                for k in 0..r {
                                    self.slots[self.active_slot].push_pose[row + k] = 0.0;
                                }
                            }
                        }
                    }
                    continue;
                }
                let slot = &self.slots[self.active_slot];
                let pm_a = slot.push_pose_match(&pe_a.rel, ai, r);
                let ev_a = self.event_score(&pe_a.rel);
                let vp_a = self.predict_v(&pe_a.rel);
                // Counterfactual coarse-bin filter: a genuinely pushed object violates `H_act`'s
                // stationary-object transition prediction (`pred_rel != pe_a.rel`), whereas a
                // distant stationary landmark in a coarse `d >= 5` bin simply obeys `pred_rel == pe_a.rel`!
                let act_sa = slot.encode_sep(&pe_a.rel, ai, r, mode, ed);
                let pr_a = slot.predict_rel_from(&act_sa, &pe_a.rel, ai, r);
                let h_expects_change = pr_a
                    .iter()
                    .zip(&pe_a.rel)
                    .any(|(&p, &b)| (p >= 0.5) != (b == 1));
                let r_ap = self.imagine_step_rel(slot, &pe_a.rel, ai);
                let ones_now = pe_a.rel.iter().filter(|&&b| b != 0).count();
                let ones_ap = r_ap.iter().filter(|&&b| b != 0).count();
                let collapses = ones_ap < ones_now;
                if self.vanish_events >= 1
                    && !h_expects_change
                    && !collapses
                    && pm_a < 0.75
                    && ev_a < 0.22
                    && vp_a < 0.35
                {
                    continue;
                }
                if self.vanish_events >= 2
                    && ev_a < 0.22
                    && vp_a < 0.55
                    && pm_a < 0.75
                    && !collapses
                {
                    continue;
                }
                // `rel(self, A)` stayed constant while `self` moved relative to other entities!
                // Verify `A` actually moved relative to stationary landmarks `L`
                // AND compare `MotorSlot::predict_rel(pair(A, L), a)` against stationary null `M_null`.
                let (mut err_tool_sum, mut err_null_sum, mut conf_sum, mut n_eval, mut moved_l) =
                    (0.0f32, 0.0f32, 0.0f32, 0u32, 0u32);
                for &(lpi, lci) in matched {
                    let lid = ents[lci].id;
                    if lid == aid
                        || self.prev_entities[lpi].is_chaotic()
                        || (!proprio_moved && self.prev_entities[lpi].rel == ents[lci].rel)
                    {
                        continue;
                    }
                    if let (Some(pr0), Some(pr1)) = (
                        Self::find_pair(&prev_pairs_snap, aid, lid),
                        Self::find_pair(pairs, aid, lid),
                    ) {
                        if pr0 != pr1 {
                            moved_l += 1;
                        }
                        let act_s = slot.encode_sep(pr0, ai, r, mode, ed);
                        let mut pred = slot.predict_rel_from(&act_s, pr0, ai, r);
                        let all_same_pred = pred
                            .iter()
                            .zip(pr0)
                            .all(|(&p, &b)| (p - f32::from(b)).abs() < 0.08);
                        if all_same_pred {
                            pred = slot.predict_rel_lin(pr0, ai, r);
                        }
                        for k in 0..r {
                            if pr0[k] == pr1[k] && (pred[k] - f32::from(pr0[k])).abs() < 0.25 {
                                continue;
                            }
                            let y = f32::from(pr1[k]);
                            err_tool_sum += brier_scaled(pred[k], y);
                            err_null_sum += brier_scaled(f32::from(pr0[k]), y);
                            conf_sum += (2.0 * pred[k] - 1.0).abs();
                            n_eval += 1;
                        }
                    }
                }
                if moved_l == 0 {
                    continue;
                }
                // Rank candidate by counterfactual contact proximity + pure background rarity
                // (avoiding distant stationary multi-cell landmarks stealing Push #1 at `vanish_events == 0`).
                let (tv, tc) = self.tool.tool_mem.query_signed(&pe_a.content);
                let tool_prior = if tc >= 0.20 && tv >= 0.25 { 0.80 } else { 0.0 };
                let (rarity_a, max_rare_a) = if self.tick >= 10 {
                    let (mut sum_r, mut max_r, mut cnt_r) = (0.0f32, 0.0f32, 0u32);
                    for (k, &b) in pe_a.rel.iter().enumerate().take(r) {
                        if b != 0 {
                            let rk = (1.0 - self.bg_rel[k]).clamp(0.0, 1.0);
                            sum_r += rk;
                            if rk > max_r {
                                max_r = rk;
                            }
                            cnt_r += 1;
                        }
                    }
                    if cnt_r == 0 {
                        (0.0, 0.0)
                    } else {
                        (sum_r / cnt_r as f32, max_r)
                    }
                } else {
                    (0.0, 0.0)
                };
                let cand_sc = 2.0 * pm_a
                    + 1.5 * ev_a
                    + vp_a
                    + tool_prior
                    + 0.80 * rarity_a
                    + 0.80 * max_rare_a
                    + if collapses { 1.2 } else { 0.0 }
                    + if h_expects_change { 0.8 } else { 0.0 }
                    + if pe_a.has_prev_rel && pe_a.rel != pe_a.prev_rel {
                        0.40
                    } else {
                        0.0
                    }
                    + 0.25 * pe_a.rel_flip_ema;
                if best_push.as_ref().is_none_or(|bp| cand_sc > bp.score) {
                    best_push = Some(PushCand {
                        pi,
                        aid,
                        score: cand_sc,
                        err_tool_sum,
                        err_null_sum,
                        conf_sum,
                        n_eval,
                    });
                }
            }
            if let Some(cand) = best_push {
                let (pi, aid) = (cand.pi, cand.aid);
                let pe_a = self.prev_entities[pi].clone();
                let (err_tool_sum, err_null_sum, conf_sum, n_eval) = (
                    cand.err_tool_sum,
                    cand.err_null_sum,
                    cand.conf_sum,
                    cand.n_eval,
                );
                // Rigid-follow falsification: from the SAME `pe_a.rel`, a detachable pushable object
                // can ONLY move under ONE pushing action; moving under >= 2 distinct actions from the
                // exact same `pe_a.rel` proves `A` is rigidly glued to `self`!
                let mut rigid_detected = false;
                if let Some((_, prev_rel_seen, prev_act_seen)) =
                    self.tool.last_comove_pose.iter_mut().find(|x| x.0 == aid)
                {
                    if *prev_rel_seen == pe_a.rel && *prev_act_seen != a {
                        rigid_detected = true;
                    } else {
                        *prev_rel_seen = pe_a.rel.clone();
                        *prev_act_seen = a;
                    }
                } else {
                    if self.tool.last_comove_pose.len() >= 32 {
                        self.tool.last_comove_pose.remove(0);
                    }
                    self.tool.last_comove_pose.push((aid, pe_a.rel.clone(), a));
                }
                if rigid_detected {
                    Self::bump_counter(&mut self.tool.rigid_suspect, aid);
                    Self::bump_counter(&mut self.tool.rigid_suspect, aid);
                    let ct = pe_a.content.clone();
                    let (tv, tc) = self.tool.tool_mem.query_signed(&ct);
                    self.tool.tool_mem.write_signed(&ct, -1.0);
                    if tc >= 0.20 && tv > 0.15 {
                        self.tool.tool_gate.observe(
                            self.tick,
                            1.0,
                            0.0,
                            tc.max(0.75),
                            tc >= 0.45,
                            Some(1.0),
                        );
                        if self.tool.tool_gate.authority() >= 0.25 {
                            self.tool.tool_gate.decay_absent(0.45);
                        }
                        info.any_tool_hce = true;
                        if was_probing && !closed_probe {
                            self.tool.tool_probe_budget = 0;
                            self.tool.tool_probe_aborts =
                                self.tool.tool_probe_aborts.saturating_add(1);
                            closed_probe = true;
                        }
                    }
                } else if !self.is_entity_rigid_suspect(aid) {
                    // Strict competitive write gate: tool transition model must genuinely beat the
                    // stationary null hypothesis (`et + 0.05 < en`) BEFORE writing `push_pose`,
                    // `tool_mem = +1.0`, or `solid_mem = -1.0`. Never fabricate fixed-error wins!
                    let competitive_win = if n_eval > 0 {
                        let et = (err_tool_sum / n_eval as f32).clamp(0.0, 1.0);
                        let en = (err_null_sum / n_eval as f32).clamp(0.0, 1.0);
                        let cf = (conf_sum / n_eval as f32).clamp(0.35, 1.0);
                        self.tool.tool_gate.observe(
                            self.tick,
                            et,
                            en,
                            cf,
                            false,
                            Some(f64::from(et)),
                        );
                        et + 0.05 < en
                    } else {
                        self.tool.tool_gate.observe_uncomparable(0.0, false, None);
                        false
                    };
                    if competitive_win {
                        if was_probing {
                            self.tool.tool_probe_wins = self.tool.tool_probe_wins.saturating_add(1);
                        } else {
                            self.tool.tool_spontaneous_wins =
                                self.tool.tool_spontaneous_wins.saturating_add(1);
                        }
                        self.tool.tool_probe_last_tick = self.tick;
                        if self.tool.tool_probe_last_act == Some(a) {
                            self.tool.tool_probe_same_dir_streak = self
                                .tool
                                .tool_probe_same_dir_streak
                                .saturating_add(1)
                                .min(16);
                        } else {
                            self.tool.tool_probe_last_act = Some(a);
                            self.tool.tool_probe_same_dir_streak = 1;
                        }
                        if self.tool.tool_gate.authority() >= 0.10 {
                            if was_probing && !closed_probe {
                                self.tool.tool_probe_handbacks =
                                    self.tool.tool_probe_handbacks.saturating_add(1);
                                self.tool.tool_probe_budget = 0;
                                closed_probe = true;
                            }
                        } else if self.config.use_active_verify
                            && !was_probing
                            && self.tool.tool_probe_budget == 0
                            && self.tool.tool_probe_episodes < 3
                        {
                            self.tool.tool_probe_budget = 72;
                            self.tool.tool_probe_episodes =
                                self.tool.tool_probe_episodes.saturating_add(1);
                        }
                        // Confirmed detachable conditional push that beat stationary null `M_null`!
                        let ct = pe_a.content.clone();
                        let rl = pe_a.rel.clone();
                        let pe_v_elig = pe_a.v_elig.clone();
                        self.tool.tool_stall_streak = 0;
                        self.tool.tool_stall_actions.clear();
                        info.pushed_tool_id = Some(aid);
                        info.pushed_tool_prev_idx = Some(pi);
                        self.slots[self.active_slot].update_push_pose(ai, &rl, r);
                        self.tool.tool_mem.write_signed(&ct, 1.0);
                        if let Some(sm) = self.solid_mem.as_mut() {
                            sm.write_signed(&ct, -1.0);
                        }
                        // Bootstrap isotropic contact prototype (`vanish_rel`), `V(rel)`, and `A_event`
                        // BALANCED across push directions (`push_pose_n[ai] <= 2`) before the first indirect
                        // rewards: prevents 50 repeated pushes along a single axis from biasing `vanish_rel`
                        // asymmetrically and inverting `V(rel)` / `A_event` on the opposite axis!
                        if self.vanish_pos_events < 4
                            && self.slots[self.active_slot].push_pose_n[ai] <= 2
                        {
                            self.vanish_events = self.vanish_events.saturating_add(1);
                            let alpha = if self.vanish_events == 1 {
                                1.0
                            } else {
                                (1.0 / self.vanish_events as f32).max(EV_ALPHA)
                            };
                            for (dst, &b) in self.vanish_rel.iter_mut().zip(&rl) {
                                *dst = (1.0 - alpha) * *dst + alpha * f32::from(b);
                            }
                            let v0 = self.encode_v(&rl);
                            let mut v_chain: Vec<Vec<(usize, f32)>> =
                                Vec::with_capacity(pe_v_elig.len() + 1);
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
                                let norm =
                                    spikes.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
                                let pred = self.predict_v_from(spikes);
                                let step = (LR_V * 1.1 * lam / norm) * (disc - pred);
                                for &(j, v) in spikes {
                                    self.w_out_v[j] = (self.w_out_v[j] + step * v).clamp(-0.2, 1.5);
                                }
                                disc *= SUCC_GAMMA;
                                lam *= ELIG_LAMBDA;
                            }
                            let slot = &mut self.slots[self.active_slot];
                            let act_v = slot.encode_val(&rl, ai, r, mode, ed);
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
                                MotorSlot::update_lin(
                                    &mut slot.w_lin_adv,
                                    &rl,
                                    ai,
                                    na,
                                    r,
                                    1.0,
                                    LR_LIN,
                                );
                            }
                        }
                        // Also run TD-0 proximity update on moved pairs `(A, L)` so `V(rel)` & `A_event` learn cleanly!
                        if self.vanish_events > 0 {
                            for &(lpi, lci) in matched {
                                let lid = ents[lci].id;
                                if lid == aid || self.prev_entities[lpi].is_chaotic() {
                                    continue;
                                }
                                if let (Some(pr0), Some(pr1)) = (
                                    Self::find_pair(&prev_pairs_snap, aid, lid),
                                    Self::find_pair(pairs, aid, lid),
                                ) && pr0 != pr1
                                {
                                    let vp0 = self.encode_v(pr0);
                                    let v0 = self.predict_v_from(&vp0);
                                    let v1 = self.predict_v(pr1);
                                    if !vp0.is_empty() {
                                        let norm =
                                            vp0.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
                                        let ev1 = self.event_score(pr1);
                                        let tgt = SUCC_GAMMA
                                            * v1.max(if ev1 >= 0.55 { 0.85 * ev1 } else { 0.0 });
                                        let step = (LR_V * 0.20 / norm) * (tgt - v0);
                                        for &(j, v) in &vp0 {
                                            self.w_out_v[j] =
                                                (self.w_out_v[j] + step * v).clamp(-0.2, 1.5);
                                        }
                                    }
                                    let dv = v1 - v0;
                                    if dv.abs() > 0.012 {
                                        let slot = &mut self.slots[self.active_slot];
                                        let act_v = slot.encode_val(pr0, ai, r, mode, ed);
                                        if !act_v.is_empty() {
                                            let norm = act_v
                                                .iter()
                                                .map(|&(_, v)| v * v)
                                                .sum::<f32>()
                                                .max(1e-6);
                                            let row = ai * H_ACT;
                                            let hid = act_v
                                                .iter()
                                                .map(|&(j, v)| slot.w_out_succ[row + j] * v)
                                                .sum::<f32>()
                                                .clamp(-1.0, 1.0);
                                            let tgt_adv = (dv * 9.0).clamp(-1.0, 1.0);
                                            let step = (LR_ADV / norm) * (tgt_adv - hid);
                                            for &(j, v) in &act_v {
                                                slot.w_out_succ[row + j] =
                                                    (slot.w_out_succ[row + j] + step * v)
                                                        .clamp(-1.5, 1.5);
                                            }
                                            MotorSlot::update_lin(
                                                &mut slot.w_lin_adv,
                                                pr0,
                                                ai,
                                                na,
                                                r,
                                                tgt_adv,
                                                LR_LIN,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else if self_stalled && utility == 0.0 {
            // 3. Direct contact-stall falsification:
            //    (a) Static non-tool entities (`tc < 0.20 || tv <= 0.25`) directly ahead of `self`
            //        with no blocker behind them and zero landmark motion receive negative `tool_mem`
            //        evidence (`-0.55`) instead of remaining permanently unknown (`conf = 0.0`).
            //    (b) Previously-believed tools (`tc >= 0.20 && tv > 0.25`) run nailed-tool retraction
            //        (or attribute the stall to a blocking solid entity directly ahead of `A`).
            for &(pi, ci) in matched {
                let aid = ents[ci].id;
                let pe_a = &self.prev_entities[pi];
                if pe_a.is_chaotic() {
                    continue;
                }
                let (tv, tc) = self.tool.tool_mem.query_signed(&pe_a.content);
                let pm = self.slots[self.active_slot].push_pose_match(&pe_a.rel, ai, r);
                let ev_a = self.event_score(&pe_a.rel);
                let adv_a = if ev_a >= 0.45 {
                    let av = self.slots[self.active_slot].encode_val(&pe_a.rel, ai, r, mode, ed);
                    self.slots[self.active_slot].predict_adv_from(&av, &pe_a.rel, ai, r)
                } else {
                    0.0
                };
                let direct_ahead_self = pm >= 0.80 || (ev_a >= 0.45 && adv_a >= 0.25);
                if !direct_ahead_self {
                    continue;
                }
                // Check whether ANY non-goal entity sits directly ahead of `A` along `ai`.
                let mut hit_direct_blocker: Option<Vec<u8>> = None;
                for &(wpi, wci) in matched {
                    let wid = ents[wci].id;
                    if wid == aid {
                        continue;
                    }
                    let key_aw =
                        Self::join_pair_content(&pe_a.content, &self.prev_entities[wpi].content);
                    let (iv_w, ic_w) = self.tool.indirect_val_mem.query_signed(&key_aw);
                    if ic_w >= 0.20 && iv_w >= 0.25 {
                        continue;
                    }
                    if let Some(pr) = Self::find_pair(&prev_pairs_snap, aid, wid) {
                        let pm_w = self.slots[self.active_slot].push_pose_match(pr, ai, r);
                        let direct_ahead = if pm_w >= 0.80 {
                            true
                        } else if self.event_score(pr) >= 0.50 {
                            let as_w = self.slots[self.active_slot].encode_sep(pr, ai, r, mode, ed);
                            let av_w = self.slots[self.active_slot].encode_val(pr, ai, r, mode, ed);
                            self.slots[self.active_slot].predict_block_from(&as_w, ai) >= 0.30
                                || self.slots[self.active_slot].predict_adv_from(&av_w, pr, ai, r)
                                    >= 0.25
                        } else {
                            false
                        };
                        if direct_ahead {
                            hit_direct_blocker = Some(self.prev_entities[wpi].content.clone());
                            break;
                        }
                    }
                }
                if tc < 0.20 || tv <= 0.25 {
                    // E2: Negative non-tool falsification on direct immovable contact stall.
                    let (pv_a, pc_a) = self.plain_content_val(&pe_a.content);
                    let direct_pos = pc_a >= 0.25 && pv_a >= 0.25;
                    let any_moved = matched.iter().any(|&(_, lci)| {
                        let lid = ents[lci].id;
                        lid != aid
                            && match (
                                Self::find_pair(&prev_pairs_snap, aid, lid),
                                Self::find_pair(pairs, aid, lid),
                            ) {
                                (Some(pr0), Some(pr1)) => pr0 != pr1,
                                _ => false,
                            }
                    });
                    if !direct_pos && hit_direct_blocker.is_none() && !any_moved {
                        let ct = pe_a.content.clone();
                        self.tool.tool_mem.write_signed(&ct, -0.55);
                    }
                    continue;
                }
                if pm < 0.80 && self.slots[self.active_slot].push_pose_n[ai] != 0 {
                    continue;
                }
                if let Some(blk_ct) = hit_direct_blocker {
                    let key_ab = Self::join_pair_content(&pe_a.content, &blk_ct);
                    self.tool.indirect_val_mem.write_signed(&key_ab, -0.40);
                    if let Some(sm) = self.solid_mem.as_mut() {
                        let (iv, ic) = self.tool.indirect_val_mem.query_signed(&key_ab);
                        if !(ic >= 0.20 && iv > 0.20) {
                            sm.write_signed(&blk_ct, 1.0);
                        }
                    }
                    continue;
                }
                // Distinguish a 1- or 2-direction arena corner/boundary stall during Phase 1
                // pushing from genuine nailed-tool failure (stalling across >= 3 distinct push
                // directions, or sustained repeated failures >= 4..6 consecutive stalls once mature).
                self.tool.tool_stall_streak = self.tool.tool_stall_streak.saturating_add(1).min(20);
                self.tool.mark_tool_stalled(ai);
                if was_probing
                    && !closed_probe
                    && self.tool.tool_stall_streak >= 3
                    && self.tool.tool_gate.authority() < 0.10
                {
                    self.tool.tool_probe_budget = 0;
                    self.tool.tool_probe_aborts = self.tool.tool_probe_aborts.saturating_add(1);
                    closed_probe = true;
                }
                let distinct_dirs = self.tool.tool_stall_dirs();
                let mature_fail = self.tool.tool_gate.authority() >= 0.40
                    && (self.tool.tool_stall_streak >= 4
                        || (distinct_dirs >= 2 && self.tool.tool_stall_streak >= 3));
                let multi_dir_fail = distinct_dirs >= 3 && self.tool.tool_stall_streak >= 3;
                if mature_fail || multi_dir_fail {
                    let wrong = tc >= 0.45 && tv >= 0.35;
                    self.tool.tool_gate.observe(
                        self.tick,
                        1.0,
                        0.0,
                        tc.max(0.75),
                        wrong,
                        Some(1.0),
                    );
                    if (distinct_dirs >= 3 || self.tool.tool_stall_streak >= 5)
                        && self.tool.tool_gate.authority() >= 0.25
                    {
                        self.tool.tool_gate.decay_absent(0.55);
                    }
                    let revoke = multi_dir_fail
                        || (self.tool.tool_gate.retractions > 0
                            && self.tool.tool_gate.authority() < 0.35)
                        || (mature_fail
                            && (self.tool.tool_stall_streak >= 6
                                || (distinct_dirs >= 2 && self.tool.tool_stall_streak >= 4)));
                    if revoke {
                        let ct = pe_a.content.clone();
                        self.tool.tool_mem.write_signed(&ct, -0.80);
                        // Keep `tool_gate` coherent with confirmed tool revocation (even after
                        // high-volume Phase 1 pushes where `win_m ~ 24` would survive a single 0.55 decay).
                        if self.tool.tool_gate.authority() >= 0.25 {
                            self.tool.tool_gate.decay_absent(0.15);
                        }
                    }
                    info.any_tool_hce = wrong;
                }
            }
        }
        if was_probing && !closed_probe {
            if self.tool.tool_gate.authority() >= 0.10 {
                self.tool.tool_probe_handbacks = self.tool.tool_probe_handbacks.saturating_add(1);
                self.tool.tool_probe_budget = 0;
            } else if self.tool.tool_probe_budget == 0 {
                self.tool.tool_probe_aborts = self.tool.tool_probe_aborts.saturating_add(1);
            }
        }
        info
    }

    /// Check whether `utility != 0.0` was produced by an indirect `tool A -> target B` contact
    /// (rather than direct `self -> B`). If so, writes `indirect_val_mem(A || B)`, updates
    /// `tool_goal_gate`, bootstraps `vanish_rel` / `V(rel)` / `A_event` from `pair_rel(A, B)`,
    /// and returns `Some(hce)` so direct `epi_plain(B)` is not falsely credited.
    pub(super) fn try_indirect_utility_attribution(
        &mut self,
        ents: &[EntityObs],
        vanished: &[usize],
        prev_action: Option<u16>,
        utility: f32,
        tool_info: &ToolStepInfo,
        learn: bool,
    ) -> Option<bool> {
        if !self.config.use_indirect_tool || utility == 0.0 || self.tool.prev_pairs.is_empty() {
            return None;
        }
        let a = prev_action?;
        let ai = usize::from(a);
        let (r, na, mode, ed) = (
            usize::from(self.config.rel_dim),
            usize::from(self.config.num_actions),
            self.config.mode,
            self.config.use_event_driven,
        );
        // Candidate tool `A` in `prev_entities`: either detected as pushed on this tick, at
        // `push_pose[a]`, or forming a collinear 1-step push chain `self -> A -> B` (`pair(A, B) == rel(self, A)`).
        let cand_a_idx = tool_info.pushed_tool_prev_idx.or_else(|| {
            self.prev_entities
                .iter()
                .enumerate()
                .filter(|&(ai_p, pe)| {
                    if pe.is_chaotic()
                        || self.is_entity_auto_moved(pe.id)
                        || self.is_entity_rigid_suspect(pe.id)
                    {
                        return false;
                    }
                    let (tv, tc) = self.tool.tool_mem.query_signed(&pe.content);
                    let known_tool = tc >= 0.20 && tv >= 0.20;
                    let pose_ok = self.slots[self.active_slot].push_pose_match(&pe.rel, ai, r)
                        >= 0.80
                        || (self.vanish_events > 0 && self.event_score(&pe.rel) >= 0.45 && {
                            let av =
                                self.slots[self.active_slot].encode_val(&pe.rel, ai, r, mode, ed);
                            self.slots[self.active_slot].predict_adv_from(&av, &pe.rel, ai, r)
                                >= 0.25
                        });
                    let exact_chain_van =
                        self.prev_entities.iter().enumerate().any(|(bi_p, pb)| {
                            bi_p != ai_p
                                && !pb.is_chaotic()
                                && pb.rel != pe.rel
                                && Self::find_pair(&self.tool.prev_pairs, pe.id, pb.id)
                                    == Some(pe.rel.as_slice())
                                && (known_tool
                                    || vanished.contains(&bi_p)
                                    || !ents.iter().any(|e| e.id == pb.id))
                        });
                    let step_collapse = exact_chain_van && {
                        let slot = &self.slots[self.active_slot];
                        let ones_now = pe.rel.iter().filter(|&&b| b != 0).count();
                        let r_ap = self.imagine_step_rel(slot, &pe.rel, ai);
                        r_ap.iter().filter(|&&b| b != 0).count() < ones_now
                    };
                    (pose_ok && (known_tool || self.slots[self.active_slot].push_pose_n[ai] >= 1))
                        || (exact_chain_van && (known_tool || step_collapse))
                })
                .max_by(|(_, p1), (_, p2)| {
                    let s1 = self.slots[self.active_slot].push_pose_match(&p1.rel, ai, r)
                        + self.event_score(&p1.rel);
                    let s2 = self.slots[self.active_slot].push_pose_match(&p2.rel, ai, r)
                        + self.event_score(&p2.rel);
                    s1.total_cmp(&s2)
                })
                .map(|(i, _)| i)
        })?;

        let pe_a = self.prev_entities[cand_a_idx].clone();
        // Find target entity `B != A` (preferring vanished, or matched stationary non-solid entity)
        // whose `prev_pair_rel(A, B)` was in push-contact along `a` while `self` itself was NOT contacting `B`.
        let mut best_b: Option<(usize, Vec<u8>, f32)> = None;
        for (bi, pe_b) in self.prev_entities.iter().enumerate() {
            if bi == cand_a_idx || pe_b.is_chaotic() {
                continue;
            }
            let Some(pr_ab) = Self::find_pair(&self.tool.prev_pairs, pe_a.id, pe_b.id) else {
                continue;
            };
            let exact_push_chain = pr_ab == pe_a.rel.as_slice() && pe_b.rel != pe_a.rel;
            let pm_ab = self.slots[self.active_slot].push_pose_match(pr_ab, ai, r);
            let ev_ab = self.event_score(pr_ab);
            let ev_sb = self.event_score(&pe_b.rel);
            let ab_contact = exact_push_chain
                || pm_ab >= 0.80
                || (ev_ab >= 0.45 && ev_ab > ev_sb + 0.08 && {
                    let av = self.slots[self.active_slot].encode_val(pr_ab, ai, r, mode, ed);
                    self.slots[self.active_slot].predict_adv_from(&av, pr_ab, ai, r) >= 0.20
                });
            // Never steal direct `self -> B` contact when `self` was equally close to `B`.
            if !ab_contact || (!exact_push_chain && ev_sb >= 0.55 && ev_sb >= ev_ab) {
                continue;
            }
            let is_van = vanished.contains(&bi) || !ents.iter().any(|e| e.id == pe_b.id);
            let sc = if exact_push_chain { 3.0 } else { 1.0 }
                + if is_van { 1.0 } else { 0.0 }
                + pm_ab
                + ev_ab;
            if best_b.as_ref().is_none_or(|x| sc > x.2) {
                best_b = Some((bi, pr_ab.to_vec(), sc));
            }
        }
        let (bi, pr_ab, _) = best_b?;
        let pe_b = self.prev_entities[bi].clone();
        let key_ab = Self::join_pair_content(&pe_a.content, &pe_b.content);
        let (ind_pre, ind_conf) = self.tool.indirect_val_mem.query_signed(&key_ab);
        let (plain_pre, _) = self.plain_content_val(&pe_b.content);
        let u_cl = utility.clamp(-1.0, 1.0);
        let wrong_ind = ind_conf >= 0.45 && ind_pre.abs() >= 0.25 && ind_pre * u_cl < 0.0;
        let mut hce = wrong_ind;

        if learn {
            let err_ind = (ind_pre - u_cl).powi(2).min(1.0);
            let err_plain = (plain_pre - u_cl).powi(2).min(1.0);
            if ind_conf >= 0.20 {
                self.tool.tool_goal_gate.observe(
                    self.tick,
                    err_ind,
                    err_plain,
                    ind_conf.max(0.50),
                    wrong_ind,
                    Some(f64::from(err_ind)),
                );
            } else {
                self.tool.tool_goal_gate.observe_uncomparable(
                    ind_conf,
                    wrong_ind,
                    Some(f64::from(err_ind)),
                );
            }
            let (_, _, ihce) = self.tool.indirect_val_mem.write_signed(&key_ab, u_cl);
            hce |= ihce;
            // Confirm `A` as a pushable tool and record `push_pose[a]` even when `A` & `B` respawned simultaneously!
            self.slots[self.active_slot].update_push_pose(ai, &pe_a.rel, r);
            self.tool.tool_mem.write_signed(&pe_a.content, 1.0);
            if let Some(sm) = self.solid_mem.as_mut() {
                sm.write_signed(&pe_a.content, -1.0);
                sm.write_signed(&pe_b.content, -1.0);
            }
            // Bootstrap `vanish_rel`, `V(rel)`, and `A_event` directly from `pr_ab`!
            self.vanish_events = self.vanish_events.saturating_add(1);
            if u_cl > 0.0 {
                self.vanish_pos_events = self.vanish_pos_events.saturating_add(1);
            }
            let alpha = if self.vanish_events == 1 {
                1.0
            } else {
                EV_ALPHA
            };
            for (dst, &b) in self.vanish_rel.iter_mut().zip(&pr_ab) {
                *dst = (1.0 - alpha) * *dst + alpha * f32::from(b);
            }
            let v0 = self.encode_v(&pr_ab);
            let mut v_chain: Vec<Vec<(usize, f32)>> = Vec::new();
            if !v0.is_empty() {
                v_chain.push(v0);
            }
            if let Some((_, _, trace)) = self
                .tool
                .prev_pair_v_elig
                .iter()
                .find(|(s, d, _)| *s == pe_a.id && *d == pe_b.id)
            {
                for sp in trace.iter().rev() {
                    if !sp.is_empty() {
                        v_chain.push(sp.clone());
                    }
                }
            }
            let (mut disc, mut lam) = (1.0f32, 1.0f32);
            for spikes in &v_chain {
                let norm = spikes.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
                let pred = self.predict_v_from(spikes);
                let step = (LR_V * 1.4 * lam / norm) * (disc - pred);
                for &(j, v) in spikes {
                    self.w_out_v[j] = (self.w_out_v[j] + step * v).clamp(-0.2, 1.5);
                }
                disc *= SUCC_GAMMA;
                lam *= ELIG_LAMBDA;
            }
            let slot = &mut self.slots[self.active_slot];
            let act_v = slot.encode_val(&pr_ab, ai, r, mode, ed);
            if !act_v.is_empty() {
                let norm = act_v.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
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
                MotorSlot::update_lin(&mut slot.w_lin_adv, &pr_ab, ai, na, r, 1.0, LR_LIN * 1.4);
            }
        }
        Some(hce)
    }

    /// Maintain local `V(pair_rel)` eligibility traces for tracked entity pairs on `learn == true`.
    pub(super) fn advance_pair_traces(&mut self, pairs: &[PairRelObs], learn: bool) {
        if !self.config.use_indirect_tool {
            return;
        }
        if learn && !pairs.is_empty() {
            let mut next_elig: Vec<(u32, u32, Vec<Vec<(usize, f32)>>)> = Vec::new();
            for p in pairs {
                let old_pair = Self::find_pair(&self.tool.prev_pairs, p.src_id, p.dst_id);
                let changed = old_pair.is_some_and(|op| op != p.rel.as_slice());
                let old_tr = self
                    .tool
                    .prev_pair_v_elig
                    .iter()
                    .find(|(s, d, _)| *s == p.src_id && *d == p.dst_id)
                    .map(|(_, _, tr)| tr.clone());
                if changed || old_tr.is_some() {
                    let mut tr = old_tr.unwrap_or_default();
                    if changed {
                        let sp = self.encode_v(&p.rel);
                        if !sp.is_empty() {
                            if tr.len() >= ELIG_LEN {
                                tr.remove(0);
                            }
                            tr.push(sp);
                        }
                    }
                    if !tr.is_empty() {
                        next_elig.push((p.src_id, p.dst_id, tr));
                    }
                }
            }
            self.tool.prev_pair_v_elig = next_elig;
        } else {
            self.tool.prev_pair_v_elig.clear();
        }
        self.tool.prev_pairs = pairs.to_vec();
    }

    pub(super) fn imagine_step_rel(&self, slot: &MotorSlot, rel: &[u8], action: usize) -> Vec<u8> {
        let r = usize::from(self.config.rel_dim);
        let act_s = slot.encode_sep(
            rel,
            action,
            r,
            self.config.mode,
            self.config.use_event_driven,
        );
        let pr = slot.predict_rel_from(&act_s, rel, action, r);
        let mut out: Vec<u8> = pr.iter().map(|&p| u8::from(p >= 0.5)).collect();
        if out.as_slice() == rel && !slot.is_passive_action(action) {
            let pl = slot.predict_rel_lin(rel, action, r);
            for k in 0..r {
                out[k] = u8::from(pl[k] >= 0.5);
            }
        }
        out
    }

    /// Read-only plateau-exit relational imagination for multi-cell pose navigation:
    /// when a non-passive action splits probability between staying on a multi-cell entity plateau
    /// and exiting it (`0.50` threshold snaps back to `rel`), extracts the directional exit state
    /// (`max |p - rel| >= 0.22`) so orbits around wide entities are never pruned by `rn == rc`.
    pub(super) fn imagine_orbit_step_rel(
        &self,
        slot: &MotorSlot,
        rel: &[u8],
        action: usize,
    ) -> Vec<u8> {
        let r = usize::from(self.config.rel_dim);
        let act_s = slot.encode_sep(
            rel,
            action,
            r,
            self.config.mode,
            self.config.use_event_driven,
        );
        let pr = slot.predict_rel_from(&act_s, rel, action, r);
        let mut out: Vec<u8> = pr.iter().map(|&p| u8::from(p >= 0.5)).collect();
        if out.as_slice() != rel || slot.is_passive_action(action) {
            return out;
        }
        let pl = slot.predict_rel_lin(rel, action, r);
        for k in 0..r {
            out[k] = u8::from(pl[k] >= 0.5);
        }
        if out.as_slice() != rel {
            return out;
        }
        let pr_max_d = pr
            .iter()
            .zip(rel)
            .map(|(&p, &b)| (p - f32::from(b)).abs())
            .fold(0.0f32, f32::max);
        let src_p: &[f32] = if pr_max_d >= 0.22 { &pr } else { &pl };
        let max_d = src_p
            .iter()
            .zip(rel)
            .map(|(&p, &b)| (p - f32::from(b)).abs())
            .fold(0.0f32, f32::max);
        if max_d >= 0.22 {
            for k in 0..r {
                out[k] = if rel[k] == 0 {
                    u8::from(src_p[k] >= 0.20)
                } else {
                    u8::from(src_p[k] > 0.78)
                };
            }
        }
        out
    }

    /// L3: Pure-relational occupancy check — is any known solid entity `W` currently sitting on
    /// `self`'s required push-pose behind tool `ti` for action `ap`? Evaluated strictly via the
    /// already-observed anonymous `pair_rel(W, A)` passed to `is_push_ready_pose` (zero 2D!).
    fn pose_occupied_by_solid(
        &self,
        entities: &[EntityObs],
        pairs: &[PairRelObs],
        ti: usize,
        exclude_idx: Option<usize>,
        solids: &[f32],
        slot: &MotorSlot,
        ap: usize,
    ) -> bool {
        let ea_id = entities[ti].id;
        entities.iter().enumerate().any(|(wi, ew)| {
            if wi == ti || exclude_idx == Some(wi) || solids[wi] < 0.25 {
                return false;
            }
            Self::find_pair(pairs, ew.id, ea_id)
                .is_some_and(|pr_wa| self.is_push_ready_pose(slot, pr_wa, ap).0)
        })
    }

    /// Upper-layer ("WHAT") read-only indirect tool goal proposer (`propose_tool_push_goal`):
    /// 1. Requires matured `tool_gate.authority() >= 0.10` (zero bypass before competitive confirmation);
    /// 2. Selects the best `(tool A, target B)` indirect goal and unblocked push action `a_push`
    ///    (excluding directions where a wall blocks `A` ahead OR occupies `self`'s push-pose behind `A`);
    /// 3. Proposes `ExecuteAction` if already aligned, else `ReachPose` for `plan.rs`'s unified lower executor.
    pub(super) fn propose_tool_push_goal(
        &self,
        entities: &[EntityObs],
        pairs: &[PairRelObs],
        vals: &[(f32, f32, f32)],
        solids: &[f32],
        p_blk1: &[f32],
        apply_wm: bool,
    ) -> Option<GoalProposal> {
        if !self.config.use_indirect_tool || pairs.is_empty() || self.has_signed_mode() {
            return None;
        }
        let (r, na) = (
            usize::from(self.config.rel_dim),
            usize::from(self.config.num_actions),
        );
        let (mode, ed) = (self.config.mode, self.config.use_event_driven);
        let slot = &self.slots[self.active_slot];
        let rel_auth = slot.rel_only_auth();
        if rel_auth < 0.25 {
            return None;
        }
        let any_direct_pos =
            (0..entities.len()).any(|i| vals[i].0 >= 0.25 && vals[i].1 >= 0.20 && solids[i] < 0.25);
        if any_direct_pos {
            return None;
        }
        let t_auth = self.tool.tool_gate.authority();
        if t_auth < 0.10 {
            return None;
        }
        let tg_auth = self.tool.tool_goal_gate.authority();

        // Collect ranked `(tool_idx, target_idx, goal_weight, r_ab)` indirect pairs.
        // During cold-start exploration (`vanish_pos_events == 0`), periodically rotate exploratory
        // target preference every 24 ticks so a single boundary-adjacent wall cannot monopolize all ticks!
        let mut goal_cands: Vec<(usize, usize, f32, &[u8])> = Vec::new();
        for (ai_e, ea) in entities.iter().enumerate() {
            if self.is_entity_chaotic(ea.id)
                || self.is_entity_auto_moved(ea.id)
                || self.is_entity_rigid_suspect(ea.id)
            {
                continue;
            }
            if vals[ai_e].1 >= 0.25 && vals[ai_e].0.abs() >= 0.25 {
                continue;
            }
            let (tv, tc) = self.tool.tool_mem.query_signed(&ea.content);
            if tc < 0.20 || tv < 0.25 {
                continue;
            }
            for (bi_e, eb) in entities.iter().enumerate() {
                if bi_e == ai_e || self.is_entity_chaotic(eb.id) {
                    continue;
                }
                let Some(r_ab) = Self::find_pair(pairs, ea.id, eb.id) else {
                    continue;
                };
                let key_ab = Self::join_pair_content(&ea.content, &eb.content);
                let (iv, ic) = self.tool.indirect_val_mem.query_signed(&key_ab);
                if ic >= 0.20 && iv <= -0.15 {
                    continue;
                }
                let (g_w, is_expl) = if ic >= 0.20 && iv >= 0.25 {
                    let w = if tg_auth >= 0.10 {
                        iv * t_auth * (0.25 + 0.75 * tg_auth)
                    } else {
                        0.50 * iv * t_auth * ic.sqrt()
                    };
                    (w, false)
                } else if ic < 0.20 && self.vanish_pos_events == 0 {
                    // Prefer passable targets first, but still allow probing a target that is
                    // solid to `self` (e.g. a 2D pixel delivery bin that only accepts the box!).
                    let solid_mul = if solids[bi_e] >= 0.25 { 0.35 } else { 1.0 };
                    (0.50 * t_auth * tc.sqrt() * solid_mul, true)
                } else {
                    (0.0, false)
                };
                if g_w > 0.05 {
                    let prox = 0.35 + 0.65 * self.predict_v(r_ab);
                    let rot = if is_expl {
                        let phase = ((self.tick / 24) as u32).wrapping_add(eb.id);
                        0.80 + 0.40 * (((phase.wrapping_mul(2_654_435_761)) >> 24) as f32 / 255.0)
                    } else {
                        1.0
                    };
                    goal_cands.push((ai_e, bi_e, g_w * prox * rot, r_ab));
                }
            }
        }
        if goal_cands.is_empty() {
            return None;
        }
        goal_cands.sort_by(|a, b| b.2.total_cmp(&a.2));

        // Pick the highest-ranked `(A, B)` pair that has an unblocked, non-IOR-stalled push action.
        let mut chosen: Option<(usize, f32, usize)> = None;
        for &(ti_c, gi_c, g_w_c, r_ab_c) in &goal_cands {
            let ea_c = &entities[ti_c];
            let init_aw: Vec<&[u8]> = entities
                .iter()
                .enumerate()
                .filter(|&(wi, _)| wi != ti_c && wi != gi_c && solids[wi] >= 0.25)
                .filter_map(|(_, ew)| Self::find_pair(pairs, ea_c.id, ew.id))
                .collect();
            let pair_blocked_list = |aw_list: &[&[u8]], ap: usize| -> bool {
                aw_list.iter().any(|&pr| {
                    let pm = slot.push_pose_match(pr, ap, r);
                    if pm >= 0.80 {
                        return true;
                    }
                    if self.event_score(pr) < 0.40 {
                        return false;
                    }
                    let as_w = slot.encode_sep(pr, ap, r, mode, ed);
                    let av_w = slot.encode_val(pr, ap, r, mode, ed);
                    slot.predict_block_from(&as_w, ap) >= 0.30
                        || slot.predict_adv_from(&av_w, pr, ap, r) >= 0.25
                })
            };
            let eval_pair_prog = |r_cur: &[u8], ap: usize| -> f32 {
                let v0 = self.predict_v(r_cur);
                let av = slot.encode_val(r_cur, ap, r, mode, ed);
                let adv_full = slot.predict_adv_from(&av, r_cur, ap, r);
                let adv_lin = MotorSlot::predict_lin(&slot.w_lin_adv, r_cur, ap, r);
                let (w_lin, w_mod) = if v0 < 0.45 {
                    (0.65, 0.20)
                } else {
                    (0.50, 0.35)
                };
                let adv_dir = w_lin * adv_lin + (1.0 - w_lin) * adv_full;
                let (ab_win_push, _) = self.is_push_ready_pose(slot, r_cur, ap);
                if ab_win_push {
                    1.25
                } else if self.vanish_events >= 1 {
                    let r_next = self.imagine_step_rel(slot, r_cur, ap);
                    if r_next == r_cur {
                        adv_dir
                    } else {
                        let v1 = self.predict_v(&r_next);
                        let adv_mod = if v0 >= 0.78 && adv_dir > 0.20 {
                            adv_dir
                        } else {
                            ((v1 - v0) * 5.0).clamp(-1.0, 1.0)
                        };
                        (1.0 - w_mod) * adv_dir + w_mod * adv_mod
                    }
                } else {
                    let r_next = self.imagine_step_rel(slot, r_cur, ap);
                    let max_p0 = (0..na)
                        .map(|a| slot.push_pose_match(r_cur, a, r))
                        .fold(0.0f32, f32::max);
                    let max_p1 = (0..na)
                        .map(|a| slot.push_pose_match(&r_next, a, r))
                        .fold(0.0f32, f32::max);
                    (max_p1 - max_p0) * 3.0 + 0.25 * adv_dir
                }
            };

            let mut push_cands: Vec<(usize, f32)> = Vec::with_capacity(na);
            let mut stall_escape_cands: Vec<(usize, f32)> = Vec::with_capacity(na);
            for ap in 0..na {
                if pair_blocked_list(&init_aw, ap)
                    || self.pose_occupied_by_solid(
                        entities,
                        pairs,
                        ti_c,
                        Some(gi_c),
                        solids,
                        slot,
                        ap,
                    )
                {
                    continue;
                }
                let mut prog = eval_pair_prog(r_ab_c, ap);
                // Only apply a gentle alignment tie-break when `ap` ALREADY has strong positive progress
                // (never boost a noisy wrong-way direction over the true push direction!).
                let (rdy, pm_now) = self.is_push_ready_pose(slot, &ea_c.rel, ap);
                if prog >= 0.25 && rdy {
                    prog += 0.06;
                } else if prog >= 0.20 {
                    prog += 0.02 * pm_now;
                }
                if prog > 0.05 {
                    push_cands.push((ap, prog));
                } else if !self.tool.tool_stall_actions.is_empty()
                    && !self.tool.is_tool_stalled(ap)
                    && prog > -0.15
                {
                    stall_escape_cands.push((ap, prog));
                }
            }
            push_cands.sort_by(|a, b| b.1.total_cmp(&a.1));
            stall_escape_cands.sort_by(|a, b| b.1.total_cmp(&a.1));
            let ok_push = |ap: usize| -> bool {
                let (rdy, _) = self.is_push_ready_pose(slot, &ea_c.rel, ap);
                let ior = if apply_wm {
                    0.75 * self.wm_inhibit.get(ap).copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                !(rdy && (p_blk1[ap] >= 0.45 || ior >= 0.45))
            };
            // Prefer non-stalled push directions so orbiting around
            // a border-blocked box stays committed to an alternate push axis instead of oscillating back!
            let picked = push_cands
                .iter()
                .copied()
                .find(|&(ap, _)| !self.tool.is_tool_stalled(ap) && ok_push(ap))
                .or_else(|| {
                    stall_escape_cands
                        .iter()
                        .copied()
                        .find(|&(ap, _)| ok_push(ap))
                })
                .or_else(|| push_cands.iter().copied().find(|&(ap, _)| ok_push(ap)));
            if let Some((ap_ok, _)) = picked {
                chosen = Some((ti_c, g_w_c, ap_ok));
                break;
            }
        }
        let (ti, g_weight, a_push) = chosen?;
        let ea = &entities[ti];

        // 2. If `self` is ALREADY at `push_pose[a_push]` relative to `A`, propose ExecuteAction;
        //    otherwise delegate pose navigation to `plan.rs`'s unified obstacle-aware ReachPose executor!
        let (ready_now, _) = self.is_push_ready_pose(slot, &ea.rel, a_push);
        let ior_push = if apply_wm {
            0.75 * self.wm_inhibit.get(a_push).copied().unwrap_or(0.0)
        } else {
            0.0
        };
        if ready_now && p_blk1[a_push] < 0.45 && ior_push < 0.45 {
            return Some(GoalProposal::ExecuteAction {
                action: a_push,
                weight: (1.10 * g_weight).max(0.35),
                authority: t_auth,
            });
        }
        Some(GoalProposal::ReachPose {
            entity_idx: ti,
            desired_action: a_push,
            weight: g_weight,
            authority: t_auth,
        })
    }

    /// Shared read-only helper: does `r_sa` match the push-ready contact pose for action `ap`?
    pub(super) fn is_push_ready_pose(
        &self,
        slot: &MotorSlot,
        r_sa: &[u8],
        ap: usize,
    ) -> (bool, f32) {
        let (r, na) = (
            usize::from(self.config.rel_dim),
            usize::from(self.config.num_actions),
        );
        let (mode, ed) = (self.config.mode, self.config.use_event_driven);
        if slot.push_pose_n[ap] >= 1 {
            let pm = slot.push_pose_match(r_sa, ap, r);
            (pm >= 0.86, pm)
        } else {
            let ev = self.event_score(r_sa);
            let vp = self.predict_v(r_sa);
            let av = slot.encode_val(r_sa, ap, r, mode, ed);
            let adv = slot.predict_adv_from(&av, r_sa, ap, r);
            let true_contact = ev >= 0.42 && vp >= 0.65;
            let mut max_other = f32::NEG_INFINITY;
            let mut n_other = 0usize;
            for oa in 0..na {
                if oa == ap || slot.is_passive_action(oa) {
                    continue;
                }
                let avo = slot.encode_val(r_sa, oa, r, mode, ed);
                let ao = slot.predict_adv_from(&avo, r_sa, oa, r);
                if ao > max_other {
                    max_other = ao;
                }
                n_other += 1;
            }
            let unique_contact_act =
                true_contact && adv >= -0.05 && n_other >= 2 && adv >= max_other + 0.14;
            let unique_collapse = if !unique_contact_act && ev >= 0.22 && adv >= max_other - 0.05 {
                let ones_now = r_sa.iter().filter(|&&b| b != 0).count();
                let r_ap = self.imagine_step_rel(slot, r_sa, ap);
                let ones_ap = r_ap.iter().filter(|&&b| b != 0).count();
                if ones_ap < ones_now {
                    let mut min_other_ones = usize::MAX;
                    for oa in 0..na {
                        if oa == ap {
                            continue;
                        }
                        let ro = self.imagine_step_rel(slot, r_sa, oa);
                        let oo = ro.iter().filter(|&&b| b != 0).count();
                        if oo < min_other_ones {
                            min_other_ones = oo;
                        }
                    }
                    ones_ap < min_other_ones
                } else {
                    false
                }
            } else {
                false
            };
            let ok = (true_contact && adv >= 0.25) || unique_contact_act || unique_collapse;
            let sc = (0.50 * ev + 0.50 * adv.max(if ok { 0.80 } else { 0.0 })).clamp(0.0, 1.0);
            (ok, sc)
        }
    }

    /// E3: Upper-layer ("WHAT") bounded, falsifiable epistemic tool hypothesis probe proposer
    /// (`t_auth < 0.10`, `tool_probe_budget > 0`). NEVER reads `indirect_val_mem` or targets any
    /// delivery goal `B`; delegates all action scoring & obstacle-aware orbiting to `plan.rs`.
    pub(super) fn propose_tool_probe_goal(
        &self,
        entities: &[EntityObs],
        pairs: &[PairRelObs],
        vals: &[(f32, f32, f32)],
        solids: &[f32],
        p_blk1: &[f32],
        apply_wm: bool,
    ) -> Option<GoalProposal> {
        if !self.config.use_active_verify
            || !self.config.use_indirect_tool
            || pairs.is_empty()
            || self.has_signed_mode()
            || self.tool.tool_probe_budget == 0
            || self.tool.tool_gate.authority() >= 0.10
            || self.tool.tool_gate.wins == 0
        {
            return None;
        }
        let (r, na) = (
            usize::from(self.config.rel_dim),
            usize::from(self.config.num_actions),
        );
        let (mode, ed) = (self.config.mode, self.config.use_event_driven);
        let slot = &self.slots[self.active_slot];
        if slot.rel_only_auth() < 0.25 {
            return None;
        }
        let any_direct_pos =
            (0..entities.len()).any(|i| vals[i].0 >= 0.25 && vals[i].1 >= 0.20 && solids[i] < 0.25);
        if any_direct_pos {
            return None;
        }

        // Pick the highest-confidence tentative tool candidate `A` (no goal `B` selection!).
        let mut best_cand: Option<(usize, f32)> = None;
        for (ei, e) in entities.iter().enumerate() {
            if self.is_entity_chaotic(e.id)
                || self.is_entity_auto_moved(e.id)
                || self.is_entity_rigid_suspect(e.id)
            {
                continue;
            }
            if vals[ei].1 >= 0.25 && vals[ei].0.abs() >= 0.25 {
                continue;
            }
            let (tv, tc) = self.tool.tool_mem.query_signed(&e.content);
            if tc >= 0.20 && tv >= 0.25 {
                let sc = tv * tc;
                if best_cand.is_none_or(|(_, b)| sc > b) {
                    best_cand = Some((ei, sc));
                }
            }
        }
        let (ti, _) = best_cand?;
        let ea = &entities[ti];

        // Choose an unblocked open-space test direction with anti-same-direction diversity.
        let tool_push_blocked = |ap: usize| -> bool {
            entities.iter().enumerate().any(|(wi, ew)| {
                if wi == ti || solids[wi] < 0.25 {
                    return false;
                }
                Self::find_pair(pairs, ea.id, ew.id).is_some_and(|pr| {
                    let pm = slot.push_pose_match(pr, ap, r);
                    if pm >= 0.80 {
                        return true;
                    }
                    if self.event_score(pr) < 0.40 {
                        return false;
                    }
                    let as_w = slot.encode_sep(pr, ap, r, mode, ed);
                    let av_w = slot.encode_val(pr, ap, r, mode, ed);
                    slot.predict_block_from(&as_w, ap) >= 0.30
                        || slot.predict_adv_from(&av_w, pr, ap, r) >= 0.25
                })
            })
        };
        let mut best_dir: Option<(usize, f32)> = None;
        for ap in 0..na {
            if tool_push_blocked(ap)
                || self.pose_occupied_by_solid(entities, pairs, ti, None, solids, slot, ap)
            {
                continue;
            }
            let (rdy, _) = self.is_push_ready_pose(slot, &ea.rel, ap);
            let ior = if apply_wm {
                0.75 * self.wm_inhibit.get(ap).copied().unwrap_or(0.0)
            } else {
                0.0
            };
            if rdy && (p_blk1[ap] >= 0.45 || ior >= 0.45) {
                continue;
            }
            let mut d_sc = 0.0f32;
            // Open-space preference: avoid pushing `A` closer to known solid barriers.
            for (wi, ew) in entities.iter().enumerate() {
                if wi == ti || solids[wi] < 0.25 {
                    continue;
                }
                if let Some(pr) = Self::find_pair(pairs, ea.id, ew.id) {
                    let v0 = self.predict_v(pr);
                    let pr1 = self.imagine_step_rel(slot, pr, ap);
                    let v1 = self.predict_v(&pr1);
                    d_sc -= 1.20 * (v1 - v0).max(0.0);
                }
            }
            let same_over = self.tool.tool_probe_last_act == Some(ap as u16)
                && self.tool.tool_probe_same_dir_streak >= 2;
            if same_over {
                d_sc -= 0.60;
            }
            if slot.push_pose_n[ap] == 0 {
                d_sc += 0.20;
            }
            if rdy && !same_over {
                d_sc += 0.30;
            }
            if self.tool.is_tool_stalled(ap) {
                d_sc -= 0.80;
            }
            if best_dir.is_none_or(|(_, b)| d_sc > b) {
                best_dir = Some((ap, d_sc));
            }
        }
        let (a_test, _) = best_dir?;

        // Respect `tool_gate`'s `min_gap = 2`: if already aligned right after the last push
        // (`delta_t < 2`), propose a clean non-contact buffer step; otherwise execute or navigate.
        let t_auth = self.tool.tool_gate.authority();
        let (ready_now, _) = self.is_push_ready_pose(slot, &ea.rel, a_test);
        let ior_push = if apply_wm {
            0.75 * self.wm_inhibit.get(a_test).copied().unwrap_or(0.0)
        } else {
            0.0
        };
        if ready_now && p_blk1[a_test] < 0.45 && ior_push < 0.45 {
            if self.tick.saturating_sub(self.tool.tool_probe_last_tick) >= 2 {
                return Some(GoalProposal::ExecuteAction {
                    action: a_test,
                    weight: 0.65,
                    authority: t_auth,
                });
            }
            let any_buf = (0..na).any(|a| {
                a != a_test && p_blk1[a] < 0.45 && !self.is_push_ready_pose(slot, &ea.rel, a).0
            });
            if any_buf {
                return Some(GoalProposal::BufferAction {
                    entity_idx: ti,
                    avoid_action: a_test,
                    weight: 0.30,
                    authority: t_auth,
                });
            }
        }
        Some(GoalProposal::ReachPose {
            entity_idx: ti,
            desired_action: a_test,
            weight: 0.55,
            authority: t_auth,
        })
    }
}
