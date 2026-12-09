//! Opt-in Stage 9 domain-agnostic factorized Self x World alignment zone (`WorldAlignZone`).
//!
//! Learns two strictly local, zero-2D-prior graph structures from anonymous binary spike streams:
//! 1. Event-driven self-state motor transition graph over `z_self` (`move_r` + `trans_p` on
//!    `prev_z != cur_z`, gated by `motor_gate`), supporting both inertial continuous bodies and
//!    1-step discrete latent topologies.
//! 2. Dual-timescale factorized Self x World utility alignment (`v_imm` per-tick immediate and
//!    `v_del` eligibility-traced third-factor) over non-controllable sparse exogenous wires,
//!    competing against a self-independent world baseline (`b_imm`/`b_del`) via `AuthorityGate`
//!    so uncontrollable or self-independent utility traps stay at `0.0000` authority.

use crate::CoreError;
use crate::graph::Mode;
use crate::ops::{val_act_id, val_bin_obs};
use crate::percept::AuthorityGate;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const BASE_EXOG_MAX: f32 = 0.36;
const MIN_SPREAD: f32 = 0.15;
const MIN_GATE_AUTH: f32 = 0.35;

#[inline] fn brier2(p: f32, y: f32) -> f32 { 2.0 * (p - y).powi(2) }
#[inline] fn sq_half(u: f32, y: f32) -> f32 { 0.5 * (u - y).powi(2) }

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AlignConfig {
    pub in_dim: u16,
    pub num_self: u16,
    pub num_actions: u16,
    pub mode: Mode,
    #[serde(default = "default_trace_decay")] pub trace_decay: f32,
}

fn default_trace_decay() -> f32 { 0.88 }

impl AlignConfig {
    pub fn new(in_dim: u16, num_self: u16, num_actions: u16, mode: Mode) -> Self {
        Self { in_dim, num_self, num_actions, mode, trace_decay: default_trace_decay() }
    }
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.in_dim < 2 || self.in_dim > 1024 || self.num_self < 2 || self.num_self > 64 {
            return Err(CoreError::InvalidDimensions { width: self.in_dim, height: self.num_self });
        }
        if self.num_actions < 2 { return Err(CoreError::InvalidActionCount { actions: self.num_actions }); }
        if !self.trace_decay.is_finite() || !(0.10..=0.98).contains(&self.trace_decay) {
            return Err(CoreError::NonFiniteScalar { field: "trace_decay" });
        }
        Ok(())
    }
}

/// Strictly read-only action proposal returned by [`WorldAlignZone::query_plan`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AlignPlan {
    pub target_self: usize,
    pub first_action: u16,
    pub align_auth: f32,
    pub motor_auth: f32,
}

/// Domain-agnostic factorized Self x World utility alignment and self-motor BFS planner.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldAlignZone {
    config: AlignConfig,
    tick: u64,
    action_updates: u64,
    utility_updates: u64,
    has_prev: bool,
    prev_obs: Vec<u8>,
    prev_self_mask: Vec<u8>,
    #[serde(default)] prev_in_self: Vec<u8>,
    prev_z: Option<usize>,
    base_p: Vec<f32>,
    #[serde(default)] exog_p: Vec<f32>,
    seen_mask: Vec<u8>,
    e_w: Vec<f32>,
    // Event-driven self-state motor graph (`M x NA -> M`)
    move_r: Vec<f32>,
    trans_p: Vec<f32>,
    trans_vis: Vec<u16>,
    trans_no_p: Vec<f32>,
    trans_no_vis: Vec<u16>,
    motor_gate: AuthorityGate,
    // Immediate Self x World alignment (`D x M`) + mini-batched paired Brier accumulator
    v_imm: Vec<f32>,
    vis_imm: Vec<u16>,
    b_imm: Vec<f32>,
    b_imm_vis: Vec<u16>,
    #[serde(default)] imm_acc_em: f32,
    #[serde(default)] imm_acc_ea: f32,
    #[serde(default)] imm_acc_n: u16,
    gate_imm: AuthorityGate,
    // Delayed eligibility-traced Self x World alignment (`D x M`) + mini-batched paired Brier accumulator
    v_del: Vec<f32>,
    vis_del: Vec<u16>,
    b_del: Vec<f32>,
    b_del_vis: Vec<u16>,
    #[serde(default)] del_acc_em: f32,
    #[serde(default)] del_acc_ea: f32,
    #[serde(default)] del_acc_n: u16,
    gate_del: AuthorityGate,
}

impl WorldAlignZone {
    pub fn new(config: AlignConfig) -> Result<Self, CoreError> {
        config.validate()?;
        let (d, m, na) = (usize::from(config.in_dim), usize::from(config.num_self), usize::from(config.num_actions));
        Ok(Self {
            config, tick: 0, action_updates: 0, utility_updates: 0,
            has_prev: false, prev_obs: vec![0; d], prev_self_mask: vec![0; d], prev_in_self: vec![0; d], prev_z: None,
            base_p: vec![0.5; d], exog_p: vec![0.5; d], seen_mask: vec![0; d], e_w: vec![0.0; d],
            move_r: vec![0.25; m * na], trans_p: vec![0.0; m * na * m], trans_vis: vec![0; m * na],
            trans_no_p: vec![0.0; m * m], trans_no_vis: vec![0; m],
            motor_gate: AuthorityGate::with_window(1, 0.985, 6.0),
            v_imm: vec![0.0; d * m], vis_imm: vec![0; d * m], b_imm: vec![0.0; d], b_imm_vis: vec![0; d],
            imm_acc_em: 0.0, imm_acc_ea: 0.0, imm_acc_n: 0,
            gate_imm: AuthorityGate::with_window(1, 0.99, 8.0),
            v_del: vec![0.0; d * m], vis_del: vec![0; d * m], b_del: vec![0.0; d], b_del_vis: vec![0; d],
            del_acc_em: 0.0, del_acc_ea: 0.0, del_acc_n: 0,
            gate_del: AuthorityGate::with_window(1, 0.99, 8.0),
        })
    }

    #[inline] pub fn config(&self) -> AlignConfig { self.config }
    #[inline] pub fn has_prev(&self) -> bool { self.has_prev }
    #[inline] pub fn last_obs(&self) -> &[u8] { &self.prev_obs }
    #[inline] pub fn action_updates(&self) -> u64 { self.action_updates }
    #[inline] pub fn utility_updates(&self) -> u64 { self.utility_updates }
    #[inline] pub fn motor_auth(&self) -> f32 { self.motor_gate.authority() }
    #[inline] pub fn imm_auth(&self) -> f32 { self.gate_imm.authority() }
    #[inline] pub fn del_auth(&self) -> f32 { self.gate_del.authority() }
    #[inline] pub fn align_auth(&self) -> f32 { self.gate_imm.authority().max(self.gate_del.authority()) }
    #[inline] pub fn motor_gate(&self) -> &AuthorityGate { &self.motor_gate }
    #[inline] pub fn gate_imm(&self) -> &AuthorityGate { &self.gate_imm }
    #[inline] pub fn gate_del(&self) -> &AuthorityGate { &self.gate_del }

    pub fn clear_continuity(&mut self) {
        self.has_prev = false;
        self.prev_obs.fill(0);
        self.prev_self_mask.fill(0);
        self.prev_in_self.fill(0);
        self.prev_z = None;
        self.e_w.fill(0.0);
        self.imm_acc_em = 0.0; self.imm_acc_ea = 0.0; self.imm_acc_n = 0;
        self.del_acc_em = 0.0; self.del_acc_ea = 0.0; self.del_acc_n = 0;
    }

    /// Clear recycled/denervated self-slot rows when `LatentAssemblyZone` recycles a prototype slot.
    pub fn clear_self_slot(&mut self, slot: usize) {
        let (d, m, na) = (usize::from(self.config.in_dim), usize::from(self.config.num_self), usize::from(self.config.num_actions));
        if slot >= m { return; }
        for a in 0..na {
            let ua = slot * na + a;
            self.move_r[ua] = 0.25;
            self.trans_vis[ua] = 0;
            for v in 0..m { self.trans_p[ua * m + v] = 0.0; }
        }
        self.trans_no_vis[slot] = 0;
        for v in 0..m { self.trans_no_p[slot * m + v] = 0.0; }
        for u in 0..m {
            self.trans_no_p[u * m + slot] = 0.0;
            for a in 0..na { self.trans_p[(u * na + a) * m + slot] = 0.0; }
        }
        for i in 0..d {
            self.v_imm[i * m + slot] = 0.0; self.vis_imm[i * m + slot] = 0;
            self.v_del[i * m + slot] = 0.0; self.vis_del[i * m + slot] = 0;
        }
    }

    pub fn reconnect(&mut self, opening: &[u8], self_mask: &[u8], cur_in_self: &[u8], cur_z: Option<usize>) -> Result<(), CoreError> {
        let d = usize::from(self.config.in_dim);
        val_bin_obs(opening, d)?;
        if self_mask.len() != d { return Err(CoreError::LengthMismatch { expected: d, got: self_mask.len() }); }
        if cur_in_self.len() != d { return Err(CoreError::LengthMismatch { expected: d, got: cur_in_self.len() }); }
        self.clear_continuity();
        self.prev_obs.copy_from_slice(opening);
        self.prev_self_mask.copy_from_slice(self_mask);
        self.prev_in_self.copy_from_slice(cur_in_self);
        self.prev_z = cur_z.filter(|&j| j < usize::from(self.config.num_self));
        self.has_prev = true;
        Ok(())
    }

    fn spread_in(vals: &[f32], vis: &[u16], i: usize, m: usize, min_vis: u16) -> f32 {
        let (mut mn, mut mx, mut cnt) = (1.0f32, -1.0f32, 0u32);
        let base = i * m;
        for k in 0..m {
            if vis[base + k] >= min_vis {
                let v = vals[base + k];
                mn = mn.min(v); mx = mx.max(v); cnt += 1;
            }
        }
        if cnt >= 2 { (mx - mn).max(0.0) } else { 0.0 }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        obs: Option<&[u8]>,
        self_mask: &[u8],
        cur_in_self: &[u8],
        cur_z: Option<usize>,
        cleared_mask: u64,
        prev_action: Option<u16>,
        utility: f32,
        learn: bool,
    ) -> Result<(), CoreError> {
        if let Some(a) = prev_action { val_act_id(a, self.config.num_actions)?; }
        if !utility.is_finite() { return Err(CoreError::NonFiniteScalar { field: "utility" }); }
        let d = usize::from(self.config.in_dim);
        if let Some(o) = obs { val_bin_obs(o, d)?; }
        if self_mask.len() != d { return Err(CoreError::LengthMismatch { expected: d, got: self_mask.len() }); }
        if cur_in_self.len() != d { return Err(CoreError::LengthMismatch { expected: d, got: cur_in_self.len() }); }
        self.tick = self.tick.saturating_add(1);
        let Some(o) = obs else { self.clear_continuity(); return Ok(()); };
        let (m, na) = (usize::from(self.config.num_self), usize::from(self.config.num_actions));
        let cz = cur_z.filter(|&j| j < m);
        if !self.has_prev { return self.reconnect(o, self_mask, cur_in_self, cz); }

        if learn && cleared_mask != 0 {
            for slot in 0..m.min(64) { if (cleared_mask & (1u64 << slot)) != 0 { self.clear_self_slot(slot); } }
        }

        if learn {
            // 1. Update event-driven self-state motor graph (requires executed action!).
            if let (Some(a), Some(pz), Some(cur_s)) = (prev_action, self.prev_z, cz) {
                self.action_updates = self.action_updates.saturating_add(1);
                let ua = pz * na + usize::from(a);
                let moved = if pz != cur_s { 1.0f32 } else { 0.0 };
                self.move_r[ua] = 0.94 * self.move_r[ua] + 0.06 * moved;
                if pz != cur_s {
                    if self.trans_vis[ua] >= 2 && self.trans_no_vis[pz] >= 2 {
                        let pm = self.trans_p[ua * m + cur_s];
                        let pa_alt = self.trans_no_p[pz * m + cur_s];
                        if (pm - pa_alt).abs() >= 0.15 {
                            self.motor_gate.observe(self.tick, brier2(pm, 1.0), brier2(pa_alt, 1.0), pm, pm < 0.5, Some(f64::from((pm - 1.0).powi(2))));
                        }
                    }
                    for v in 0..m {
                        let yv = if v == cur_s { 1.0f32 } else { 0.0 };
                        let idx = ua * m + v;
                        self.trans_p[idx] = if self.trans_vis[ua] == 0 { yv } else { self.trans_p[idx] + 0.25 * (yv - self.trans_p[idx]) };
                        let nidx = pz * m + v;
                        self.trans_no_p[nidx] = if self.trans_no_vis[pz] == 0 { yv } else { self.trans_no_p[nidx] + 0.15 * (yv - self.trans_no_p[nidx]) };
                    }
                    self.trans_vis[ua] = self.trans_vis[ua].saturating_add(1);
                    self.trans_no_vis[pz] = self.trans_no_vis[pz].saturating_add(1);
                }
            }

            // 2. Immediate per-step Self x World alignment: pairs pre-step exogenous residual
            //    (`prev_obs[i] == 1 && prev_in_self[i] == 0`) with post-action `cur_z` -> `utility`
            //    (unified for both disjoint streams and shared-sheet contact with same-tick respawn!).
            let ut_raw = utility.clamp(-1.0, 1.0);
            let exo_reset = if let (Some(a), Some(pz), Some(s)) = (prev_action, self.prev_z, cz) {
                let ua = pz * na + usize::from(a);
                self.motor_gate.authority() >= MIN_GATE_AUTH && pz != s && self.trans_vis[ua] >= 3 && self.trans_p[ua * m + s] < 0.10
            } else { false };
            if !exo_reset && prev_action.is_some() && self.prev_z.is_some() && let Some(s) = cz {
                {
                    let is_exog_imm = |i: usize| -> bool {
                        self.seen_mask[i] == 3 && self.exog_p[i] < BASE_EXOG_MAX && self.prev_obs[i] == 1 && self.prev_in_self[i] == 0
                    };
                    let (mut sum_m, mut sum_b, mut sum_w) = (0.0f32, 0.0f32, 0.0f32);
                    for i in 0..d {
                        if !is_exog_imm(i) { continue; }
                        let idx = i * m + s;
                        if self.vis_imm[idx] >= 2 && self.b_imm_vis[i] >= 4 {
                            let sp = Self::spread_in(&self.v_imm, &self.vis_imm, i, m, 2);
                            if sp >= MIN_SPREAD {
                                sum_m += sp * self.v_imm[idx];
                                sum_b += sp * self.b_imm[i];
                                sum_w += sp;
                            }
                        }
                    }
                    if sum_w > 0.01 {
                        let (u_hat, b_hat) = (sum_m / sum_w, sum_b / sum_w);
                        if (u_hat - b_hat).abs() >= 0.15 && (u_hat > 0.05 || b_hat.abs() > 0.08) {
                            self.imm_acc_em += sq_half(u_hat, ut_raw);
                            self.imm_acc_ea += sq_half(b_hat, ut_raw);
                            self.imm_acc_n = self.imm_acc_n.saturating_add(1);
                            if self.imm_acc_n >= 16 {
                                let inv = 1.0 / f32::from(self.imm_acc_n);
                                let (me, ae) = (self.imm_acc_em * inv, self.imm_acc_ea * inv);
                                let s = (1.8 * (ae - me) / ae.max(me).max(0.05)).clamp(-1.0, 1.0);
                                let (eg, ag) = if s >= 0.0 { (0.0, s) } else { (-s, 0.0) };
                                self.gate_imm.observe(self.tick, eg, ag, s.abs().clamp(0.25, 1.0), s < 0.0, Some(f64::from(me)));
                                self.imm_acc_em = 0.0; self.imm_acc_ea = 0.0; self.imm_acc_n = 0;
                            }
                        }
                    }
                    for i in 0..d {
                        if !is_exog_imm(i) { continue; }
                        let idx = i * m + s;
                        let mv = if self.vis_imm[idx] == 0 { 0.0 } else { self.v_imm[idx] };
                        let bv = self.b_imm[i];
                        self.v_imm[idx] = (mv + 0.25 * (ut_raw - mv)).clamp(-1.0, 1.0);
                        self.vis_imm[idx] = self.vis_imm[idx].saturating_add(1);
                        self.b_imm[i] = (bv + 0.10 * (ut_raw - bv)).clamp(-1.0, 1.0);
                        self.b_imm_vis[i] = self.b_imm_vis[i].saturating_add(1);
                    }
                }
            }

            // 3. Delayed third-factor eligibility-traced Self x World alignment (requires executed action; covers delayed Pong!).
            //    Uses post-action `cur_z` when motor-consistent (zero step drift on hits) and falls back to `prev_z`
            //    on exogenous self-resets (`exo_reset`, strictly from self-motor graph, never peeking at `utility`!).
            let eff_del_z = if exo_reset { self.prev_z } else { cz.or(self.prev_z) };
            if prev_action.is_some() && utility.abs() > 1e-4 && let Some(s) = eff_del_z {
                self.utility_updates = self.utility_updates.saturating_add(1);
                let ut_s = if utility > 0.0 { 1.0f32 } else { -1.0f32 };
                let y_u = if utility > 0.0 { 1.0f32 } else { 0.0f32 };
                let (mut sum_m, mut sum_b, mut sum_w) = (0.0f32, 0.0f32, 0.0f32);
                let max_ew = (0..d)
                    .filter(|&i| self_mask[i] == 0 && self.seen_mask[i] == 3 && self.base_p[i] < BASE_EXOG_MAX)
                    .map(|i| self.e_w[i]).fold(0.0f32, f32::max);
                let ew_thr = (0.85 * max_ew).max(0.50);
                for i in 0..d {
                    if self.e_w[i] < ew_thr || self_mask[i] != 0 || self.seen_mask[i] != 3 || self.base_p[i] >= BASE_EXOG_MAX { continue; }
                    let idx = i * m + s;
                    if self.vis_del[idx] >= 1 && self.b_del_vis[i] >= 3 {
                        let sp = Self::spread_in(&self.v_del, &self.vis_del, i, m, 1).max(0.05);
                        let ew = self.e_w[i] * self.e_w[i] * sp;
                        sum_m += ew * self.v_del[idx];
                        sum_b += ew * self.b_del[i];
                        sum_w += ew;
                    }
                }
                if sum_w > 0.01 {
                    let (u_hat, b_hat) = (sum_m / sum_w, sum_b / sum_w);
                    let (pm, pa_b) = (0.5 * (u_hat + 1.0), 0.5 * (b_hat + 1.0));
                    if (pm - 0.5).abs() >= 0.15 && (pm - pa_b).abs() >= 0.10 {
                        // Mini-batched paired strictly proper Brier skill test (K=5 rallies):
                        // averages rare-event variance before `AuthorityGate` while keeping E[ae - me] < 0 under ANY null skew!
                        self.del_acc_em += (pm - y_u).powi(2);
                        self.del_acc_ea += (pa_b - y_u).powi(2);
                        self.del_acc_n = self.del_acc_n.saturating_add(1);
                        if self.del_acc_n >= 5 {
                            let inv = 1.0 / f32::from(self.del_acc_n);
                            let (me, ae) = (self.del_acc_em * inv, self.del_acc_ea * inv);
                            let s = (1.8 * (ae - me) / ae.max(me).max(0.05)).clamp(-1.0, 1.0);
                            let (eg, ag) = if s >= 0.0 { (0.0, s) } else { (-s, 0.0) };
                            self.gate_del.observe(self.tick, eg, ag, s.abs().clamp(0.25, 1.0), s < 0.0, Some(f64::from(me)));
                            self.del_acc_em = 0.0; self.del_acc_ea = 0.0; self.del_acc_n = 0;
                        }
                    }
                }
                for i in 0..d {
                    if self.e_w[i] < 0.10 || self_mask[i] != 0 || self.seen_mask[i] != 3 || self.base_p[i] >= BASE_EXOG_MAX { continue; }
                    let idx = i * m + s;
                    let mv = if self.vis_del[idx] == 0 { 0.0 } else { self.v_del[idx] };
                    let bv = self.b_del[i];
                    self.v_del[idx] = (mv + 0.35 * self.e_w[i] * (ut_s - mv)).clamp(-1.0, 1.0);
                    self.vis_del[idx] = self.vis_del[idx].saturating_add(1);
                    self.b_del[i] = (bv + 0.10 * self.e_w[i] * (ut_s - bv)).clamp(-1.0, 1.0);
                    self.b_del_vis[i] = self.b_del_vis[i].saturating_add(1);
                }
            }

            // Update sensory baseline stats (purely sensory; slow 0.005 EMA keeps 50/50 noise >5.6 sigma above BASE_EXOG_MAX!).
            for i in 0..d {
                self.base_p[i] = 0.995 * self.base_p[i] + 0.005 * f32::from(o[i]);
                let ex_bit = if o[i] == 1 && cur_in_self[i] == 0 { 1.0f32 } else { 0.0 };
                self.exog_p[i] = 0.995 * self.exog_p[i] + 0.005 * ex_bit;
                self.seen_mask[i] |= (1u8 << self.prev_obs[i]) | (1u8 << o[i]);
            }
        }

        // Pure sensory eligibility decay & refresh (runs in both learn and frozen eval; ZERO utility reset!).
        let dec = self.config.trace_decay;
        for i in 0..d {
            self.e_w[i] *= dec;
            if o[i] == 1 && self_mask[i] == 0 && self.seen_mask[i] == 3 && self.base_p[i] < BASE_EXOG_MAX {
                self.e_w[i] = 1.0;
            }
        }
        self.prev_obs.copy_from_slice(o);
        self.prev_self_mask.copy_from_slice(self_mask);
        self.prev_in_self.copy_from_slice(cur_in_self);
        self.prev_z = cz;
        Ok(())
    }

    fn plan_bfs(&self, cur: usize, tgt: usize) -> Option<u16> {
        let (m, na) = (usize::from(self.config.num_self), usize::from(self.config.num_actions));
        if cur >= m || tgt >= m { return None; }
        if cur == tgt {
            return (0..na as u16).min_by(|&a, &b| self.move_r[cur * na + usize::from(a)].total_cmp(&self.move_r[cur * na + usize::from(b)]));
        }
        let mut q = VecDeque::new();
        let mut vis = vec![false; m];
        vis[cur] = true;
        q.push_back((cur, None::<u16>));
        while let Some((u, first_a)) = q.pop_front() {
            let mut moves: Vec<(f32, u16, usize)> = Vec::new();
            for a in 0..na as u16 {
                let ua = u * na + usize::from(a);
                if self.trans_vis[ua] < 3 || self.move_r[ua] < 0.15 { continue; }
                for v in 0..m {
                    if vis[v] || v == u { continue; }
                    let p = self.trans_p[ua * m + v];
                    if p >= 0.30 { moves.push((p * self.move_r[ua], a, v)); }
                }
            }
            moves.sort_by(|x, y| y.0.total_cmp(&x.0));
            for (_, a, v) in moves {
                if vis[v] { continue; }
                let fa = first_a.unwrap_or(a);
                if v == tgt { return Some(fa); }
                vis[v] = true;
                q.push_back((v, Some(fa)));
            }
        }
        None
    }

    /// Strictly read-only target-self vote & self-motor BFS plan.
    pub fn query_plan(&self, cur_obs: &[u8], self_mask: &[u8], cur_in_self: &[u8], cur_z: Option<usize>, supported_self: &[bool]) -> Option<AlignPlan> {
        let (d, m) = (usize::from(self.config.in_dim), usize::from(self.config.num_self));
        if cur_obs.len() != d || self_mask.len() != d || cur_in_self.len() != d || supported_self.len() != m { return None; }
        let sc = cur_z.filter(|&j| j < m)?;
        let ma = self.motor_gate.authority();
        if ma < MIN_GATE_AUTH { return None; }
        let (ia, da) = (self.gate_imm.authority(), self.gate_del.authority());
        let use_imm = da < MIN_GATE_AUTH;
        let aa = if use_imm { ia } else { da };
        if aa < MIN_GATE_AUTH { return None; }
        let (vals, vis) = if use_imm { (&self.v_imm, &self.vis_imm) } else { (&self.v_del, &self.vis_del) };

        let mut scores = vec![0.0f32; m];
        let mut wsum = vec![0.0f32; m];
        let spiking = self.config.mode == Mode::SpikingBinary;
        for i in 0..d {
            if self.seen_mask[i] != 3 { continue; }
            let act_w = if use_imm {
                if self.exog_p[i] >= BASE_EXOG_MAX || cur_obs[i] == 0 || cur_in_self[i] != 0 { continue; }
                1.0f32
            } else {
                if self.base_p[i] >= BASE_EXOG_MAX || self_mask[i] != 0 || self.e_w[i] < 0.50 { continue; }
                self.e_w[i] * self.e_w[i]
            };
            let min_v = if use_imm { 2 } else { 1 };
            let sp = Self::spread_in(vals, vis, i, m, min_v);
            if sp < MIN_SPREAD { continue; }
            let wt = if spiking { act_w * sp } else { act_w * sp * aa };
            for s in 0..m {
                if supported_self[s] && vis[i * m + s] >= min_v {
                    scores[s] += wt * vals[i * m + s];
                    wsum[s] += wt;
                }
            }
        }
        let mut best: Option<(usize, f32)> = None;
        let mut worst = f32::INFINITY;
        for s in 0..m {
            if !supported_self[s] || wsum[s] <= 0.01 { continue; }
            let v = scores[s] / wsum[s];
            worst = worst.min(v);
            if best.is_none_or(|(_, bv)| v > bv + 1e-6) { best = Some((s, v)); }
        }
        let (st, bv) = best?;
        if bv - worst < 0.10 { return None; }
        let fa = self.plan_bfs(sc, st)?;
        Some(AlignPlan { target_self: st, first_action: fa, align_auth: aa, motor_auth: ma })
    }

    /// Read-only snapshot of learned parameters for frozen `learn=false` zero-drift verification.
    pub fn learned_fingerprint_bytes(&self) -> Result<Vec<u8>, CoreError> {
        serde_json::to_vec(&(
            (&self.action_updates, &self.utility_updates, &self.base_p, &self.exog_p, &self.seen_mask),
            (&self.move_r, &self.trans_p, &self.trans_vis, &self.trans_no_p, &self.trans_no_vis, &self.motor_gate),
            (&self.v_imm, &self.vis_imm, &self.b_imm, &self.b_imm_vis, &self.gate_imm),
            (&self.v_del, &self.vis_del, &self.b_del, &self.b_del_vis, &self.gate_del),
        )).map_err(|e| CoreError::Serialization(e.to_string()))
    }

    pub fn validate_state(&self) -> Result<(), CoreError> {
        self.config.validate()?;
        let (d, m, na) = (usize::from(self.config.in_dim), usize::from(self.config.num_self), usize::from(self.config.num_actions));
        if self.prev_obs.len() != d || self.prev_self_mask.len() != d || self.prev_in_self.len() != d || self.base_p.len() != d || self.exog_p.len() != d || self.seen_mask.len() != d || self.e_w.len() != d
            || self.move_r.len() != m * na || self.trans_p.len() != m * na * m || self.trans_vis.len() != m * na || self.trans_no_p.len() != m * m || self.trans_no_vis.len() != m
            || self.v_imm.len() != d * m || self.vis_imm.len() != d * m || self.b_imm.len() != d || self.b_imm_vis.len() != d
            || self.v_del.len() != d * m || self.vis_del.len() != d * m || self.b_del.len() != d || self.b_del_vis.len() != d
        {
            return Err(CoreError::Serialization("WorldAlignZone dimension mismatch".into()));
        }
        if self.prev_z.is_some_and(|j| j >= m) { return Err(CoreError::Serialization("WorldAlignZone prev_z out of bounds".into())); }
        Ok(())
    }

    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> { serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string())) }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> { let s: Self = serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?; s.validate_state()?; Ok(s) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_align_immediate_uncontrollable_wall_actionless_and_ro_both_modes() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            // 1. Immediate alignment on 4 self states x 4 exogenous topics (+ uncontrollable noise wires).
            let mut wz = WorldAlignZone::new(AlignConfig::new(24, 4, 4, mode)).unwrap();
            let sm = [1u8,1,1,1, 0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0];
            let (mut s, mut top, mut rng, mut pa, mut u) = (0usize, 0usize, 9760u64, None::<u16>, 0.0f32);
            let mk_obs = |sv: usize, tv: usize, r: &mut u64| -> [u8; 24] {
                let mut v = [0u8; 24];
                v[sv] = 1;
                for k in 0..4 { v[4 + tv * 4 + k] = 1; }
                for k in 20..24 { *r = r.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1); v[k] = ((*r >> 32) & 1) as u8; }
                v
            };
            let mk_in_self = |sv: usize| -> [u8; 24] { let mut v = [0u8; 24]; v[sv] = 1; v };
            let o0 = mk_obs(s, top, &mut rng);
            wz.reconnect(&o0, &sm, &mk_in_self(s), Some(s)).unwrap();
            for t in 1..=600usize {
                let obs = mk_obs(s, top, &mut rng);
                wz.step(Some(&obs), &sm, &mk_in_self(s), Some(s), 0, pa, u, true).unwrap();
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let a = ((rng >> 32) % 4) as u16;
                s = usize::from(a);
                if t % 7 == 0 { top = ((rng >> 40) % 4) as usize; }
                u = if s == top { 1.0 } else { -0.5 };
                pa = Some(a);
            }
            assert!(wz.motor_auth() >= 0.70 && wz.imm_auth() >= 0.70, "mode={mode:?} ma={} ia={}", wz.motor_auth(), wz.imm_auth());
            let snap = wz.save_bytes().unwrap();
            let fp = wz.learned_fingerprint_bytes().unwrap();
            let o_t2 = mk_obs(0, 2, &mut rng);
            let pl = wz.query_plan(&o_t2, &sm, &mk_in_self(0), Some(0), &[true; 4]).expect("plan to self=2");
            assert_eq!((pl.target_self, pl.first_action), (2, 2));
            assert_eq!(wz.save_bytes().unwrap(), snap, "query_plan must be read-only");
            let mut wf = WorldAlignZone::load_bytes(&snap).unwrap();
            wf.step(Some(&o_t2), &sm, &mk_in_self(0), Some(0), 0, Some(2), 1.0, false).unwrap();
            assert_eq!(wf.learned_fingerprint_bytes().unwrap(), fp, "learn=false must not drift");

            // 2. Actionless wall: prev_action == None produces zero motor & alignment updates/authority!
            let mut wa = WorldAlignZone::new(AlignConfig::new(24, 4, 4, mode)).unwrap();
            wa.reconnect(&o0, &sm, &mk_in_self(0), Some(0)).unwrap();
            for t in 1..=300usize {
                let sv = t % 4;
                let obs = mk_obs(sv, sv, &mut rng);
                wa.step(Some(&obs), &sm, &mk_in_self(sv), Some(sv), 0, None, 1.0, true).unwrap();
            }
            assert_eq!((wa.action_updates(), wa.utility_updates(), wa.motor_auth(), wa.align_auth()), (0, 0, 0.0, 0.0));

            // 3. Uncontrollable utility walls (constant +1 on topic==2, 50/50 random +/-1, AND 80/20 skewed random) -> align_auth == 0.0!
            let mut wu = WorldAlignZone::new(AlignConfig::new(24, 4, 4, mode)).unwrap();
            let mut wr = WorldAlignZone::new(AlignConfig::new(24, 4, 4, mode)).unwrap();
            let mut ws = WorldAlignZone::new(AlignConfig::new(24, 4, 4, mode)).unwrap();
            let (mut s, mut top, mut r2, mut pa, mut uu, mut ur, mut us) = (0usize, 0usize, 9761u64, None::<u16>, 0.0f32, 0.0f32, 0.0f32);
            let o0 = mk_obs(s, top, &mut r2);
            wu.reconnect(&o0, &sm, &mk_in_self(s), Some(s)).unwrap();
            wr.reconnect(&o0, &sm, &mk_in_self(s), Some(s)).unwrap();
            ws.reconnect(&o0, &sm, &mk_in_self(s), Some(s)).unwrap();
            for t in 1..=900usize {
                let obs = mk_obs(s, top, &mut r2);
                wu.step(Some(&obs), &sm, &mk_in_self(s), Some(s), 0, pa, uu, true).unwrap();
                wr.step(Some(&obs), &sm, &mk_in_self(s), Some(s), 0, pa, ur, true).unwrap();
                ws.step(Some(&obs), &sm, &mk_in_self(s), Some(s), 0, pa, us, true).unwrap();
                r2 = r2.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let a = ((r2 >> 32) % 4) as u16;
                s = usize::from(a);
                if t % 5 == 0 { top = ((r2 >> 40) % 4) as usize; }
                uu = if top == 2 { 1.0 } else { 0.0 };
                ur = if (r2 >> 44) & 1 == 0 { 1.0 } else { -1.0 };
                us = if (r2 >> 44) % 5 == 0 { 1.0 } else { -1.0 };
                pa = Some(a);
            }
            assert_eq!(wu.align_auth(), 0.0, "self-independent exogenous utility must stay at 0.0 align_auth");
            assert_eq!(wr.align_auth(), 0.0, "50/50 random utility must stay at 0.0 align_auth");
            assert_eq!(ws.align_auth(), 0.0, "80/20 skewed random utility must stay at 0.0 align_auth");
        }
    }
}
