//! Stage 13.5 Dormant Memory Geometry `M_u = (mu_0, P_0)`:
//! Past consolidated usage `v = w_mem` shapes both initial directional belief `mu_0 = gamma_0 * v`
//! and the cross-action covariance geometry `P_0(eta) = c_struct * c_0 * [(1 - eta) I_A + eta A v_hat v_hat^T]`
//! of fast prequential re-learning when previously proven dormant structures (`c == 0 && proven`)
//! encounter unannounced world changes or returns.

use serde::{Deserialize, Serialize};

use super::readout::{RewardReadout, validate_binary_policy};
use crate::dynamics::unified_nom::lookup_state;
use crate::dynamics::unified_stats::{DormantMetaSnap, DormantMode, LinRls, UniUnit};

/// Acyclic read-only query view passed into `DormantMemoryState` so `dormant.rs` stays a pure leaf.
#[derive(Clone, Copy)]
pub(super) struct DormantQueryRef<'a> {
    pub(super) mode: DormantMode,
    pub(super) act_dim: usize,
    pub(super) gamma: f64,
    pub(super) units: &'a [UniUnit],
    pub(super) active_ids: &'a [u64],
    pub(super) r_core: &'a RewardReadout,
    pub(super) u_core: &'a [LinRls],
}

const DORMANT_PRIOR_C0: f64 = 1.60;
const DORMANT_OU_DECAY: f64 = 0.90;
const INC_CAL_LAMBDA: f64 = 0.80;
const INC_CAL_PRIOR: f64 = 0.45;
const CUSUM_DECAY: f64 = 0.985;
const GATE_L_ON: f64 = 1.65;
const GATE_L_SPAN: f64 = 1.15;
const CERT_L_THRESH: f64 = 2.60;
const QUIESCENT_ARM_STEPS: u64 = 24;
const CERT_MIN_AWAKE_STEPS: u64 = 16;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct DormantEntry {
    unit_id: u64,
    b_fast: Vec<f64>,
    p_fast: Vec<f64>,
    x2_fast_ema: f64,
    cusum_l: f64,
    quiescent_steps: u64,
    awake_steps: u64,
    armed_for_return: bool,
    sxx_released: bool,
    prior_refuted: bool,
    wake_probe_steps: u64,
}

/// Persistent dormant memory geometry and basis-invariant whole-organization incumbent
/// reliability `gamma_{S, a} in [0, 1]` inside `UnifiedModel`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct DormantMemoryState {
    #[serde(default)]
    inc_s_ed: Vec<f64>,
    #[serde(default)]
    inc_s_dd: Vec<f64>,
    #[serde(default)]
    inc_gamma: Vec<f64>,
    entries: Vec<DormantEntry>,
    #[serde(default)]
    active_returnees: Vec<u64>,
    meta_gamma0: f64,
    meta_eta: f64,
    meta_aperture: f64,
    dir_consist_ema: f64,
    certified_returns: u64,
    pub(super) evals_total: u64,
}

impl Default for DormantMemoryState {
    fn default() -> Self {
        Self {
            inc_s_ed: Vec::new(),
            inc_s_dd: Vec::new(),
            inc_gamma: Vec::new(),
            entries: Vec::new(),
            active_returnees: Vec::new(),
            meta_gamma0: 0.0,
            meta_eta: 0.5,
            meta_aperture: 1.0,
            dir_consist_ema: 0.0,
            certified_returns: 0,
            evals_total: 0,
        }
    }
}

/// Deterministic trace-preserving orthogonal direction `v_perp` (`||v_perp||_2 = 1`, `v_perp . v_hat = 0`)
/// used exclusively by the causal negative control `ProbeOverrides::shuffle_dormant_prior`.
fn orthogonal_unit_dir(v_hat: &[f64]) -> Vec<f64> {
    let a = v_hat.len();
    if a == 0 {
        return Vec::new();
    }
    if a == 1 {
        return vec![1.0];
    }
    if a == 2 {
        return vec![-v_hat[1], v_hat[0]];
    }
    let shift = a / 2;
    let mut cand: Vec<f64> = (0..a).map(|i| v_hat[(i + shift) % a]).collect();
    let dot: f64 = cand.iter().zip(v_hat.iter()).map(|(u, v)| u * v).sum();
    for (u, &v) in cand.iter_mut().zip(v_hat.iter()) {
        *u -= dot * v;
    }
    let mut norm = cand.iter().map(|u| u * u).sum::<f64>().sqrt();
    if norm <= 1e-8 {
        let mut min_idx = 0usize;
        let mut min_abs = f64::INFINITY;
        for (i, &v) in v_hat.iter().enumerate() {
            if v.abs() < min_abs {
                min_abs = v.abs();
                min_idx = i;
            }
        }
        cand.fill(0.0);
        cand[min_idx] = 1.0;
        let d2 = v_hat[min_idx];
        for (u, &v) in cand.iter_mut().zip(v_hat.iter()) {
            *u -= d2 * v;
        }
        norm = cand.iter().map(|u| u * u).sum::<f64>().sqrt();
    }
    if norm > 1e-12 {
        for u in &mut cand {
            *u /= norm;
        }
    }
    cand
}

fn build_prior_geometry(
    w_mem: &[f64],
    gamma0: f64,
    eta: f64,
    aperture: f64,
    shuffle_prior: bool,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let a = w_mem.len();
    if a == 0 {
        return None;
    }
    let v_norm = w_mem.iter().map(|w| w * w).sum::<f64>().sqrt();
    if !v_norm.is_finite() || v_norm <= 1e-12 {
        return None;
    }
    let mut v_hat: Vec<f64> = w_mem.iter().map(|&w| w / v_norm).collect();
    if shuffle_prior {
        v_hat = orthogonal_unit_dir(&v_hat);
    }
    let c_eff = (aperture.clamp(0.10, 1.50)) * DORMANT_PRIOR_C0;
    let eta_c = eta.clamp(0.0, 1.0);
    let iso = c_eff * (1.0 - eta_c);
    let aniso = c_eff * eta_c * (a as f64);
    let mut p0 = vec![0.0; a * a];
    for i in 0..a {
        p0[i * a + i] += iso;
        for j in 0..a {
            p0[i * a + j] += aniso * v_hat[i] * v_hat[j];
        }
    }
    let g_eff = gamma0.clamp(-0.90, 0.90) * aperture.clamp(0.10, 1.50);
    let mu0: Vec<f64> = if shuffle_prior {
        v_hat.iter().map(|&vh| g_eff * v_norm * vh).collect()
    } else {
        w_mem.iter().map(|&w| g_eff * w).collect()
    };
    Some((mu0, p0))
}

impl DormantMemoryState {
    #[inline]
    fn mode_params(&self, mode: DormantMode) -> (f64, f64, f64) {
        match mode {
            DormantMode::Off => (0.0, 0.0, 0.0),
            DormantMode::Rank1G => (0.0, 1.0, 1.0),
            DormantMode::Isotropic => (0.0, 0.0, 1.0),
            DormantMode::Anisotropic => (0.0, 0.5, 1.0),
            DormantMode::MetaLearned => (self.meta_gamma0, self.meta_eta, self.meta_aperture),
        }
    }

    #[inline]
    fn entry_effective_gate(
        &self,
        ent: &DormantEntry,
        mode: DormantMode,
        min_inc_gamma: f64,
        x_perp_abs: f64,
        x_std: f64,
    ) -> f64 {
        let g_cert = ((ent.cusum_l - GATE_L_ON) / GATE_L_SPAN).clamp(0.0, 1.0);
        if mode != DormantMode::MetaLearned || self.meta_gamma0.abs() <= 0.08 || ent.prior_refuted {
            return g_cert;
        }
        let ap = self.meta_aperture.clamp(0.10, 1.50);
        // Silent-channel wakeup (Step-1 directional belief when channel wakes from quiescence)
        let silent_wakeup = ent.x2_fast_ema < 0.06 && x_perp_abs > 0.25 * x_std;
        if silent_wakeup {
            return g_cert.max((0.35 * ap).clamp(0.0, 0.60));
        }
        // Always-excited wakeup: brief prior carry ONLY after incumbent reliability drops
        if min_inc_gamma < 0.55 && ent.wake_probe_steps < 6 {
            let g_prior = (0.22 * (1.0 - min_inc_gamma) * ap).clamp(0.0, 0.35);
            return g_cert.max(g_prior);
        }
        g_cert
    }

    #[inline]
    pub(super) fn incumbent_gamma_for(&self, act: usize) -> f64 {
        self.inc_gamma.get(act).copied().unwrap_or(1.0)
    }

    #[inline]
    fn min_incumbent_gamma(&self, active_ids: &[u64]) -> f64 {
        if active_ids.is_empty() {
            return 0.0;
        }
        if self.inc_gamma.is_empty() {
            return 1.0;
        }
        self.inc_gamma.iter().copied().fold(1.0f64, f64::min)
    }

    /// Strictly zero-origin dormant feature: removes ONLY linear projection onto non-constant
    /// active states `phi[1..]` (ZERO `q_proj[0]` / `u.x_mean` intercept offset), so it vanishes
    /// identically whenever all unit states are `0.0` and preserves bit-exact fixed-origin
    /// invariance across actions even while `b_fast`, `g_eff`, and `q_proj` evolve.
    pub(super) fn unit_x_zero_origin(u: &UniUnit, states: &[(u64, f64)], phi: &[f64]) -> f64 {
        let x_raw = lookup_state(states, u.id);
        if u.q_proj.len() == phi.len() && phi.len() > 1 {
            let mut proj = 0.0;
            for (&q, &p) in u.q_proj.iter().skip(1).zip(phi.iter().skip(1)) {
                proj += q * p;
            }
            x_raw - proj
        } else {
            x_raw
        }
    }

    fn best_dormant_deployment<'a>(
        &'a self,
        qref: &DormantQueryRef<'_>,
        states: &[(u64, f64)],
        phi: &[f64],
    ) -> Option<(&'a DormantEntry, f64, f64)> {
        let mode = qref.mode;
        if mode == DormantMode::Off || self.entries.is_empty() {
            return None;
        }
        let min_inc_g = self.min_incumbent_gamma(qref.active_ids);
        let mut best: Option<(&DormantEntry, f64, f64, f64)> = None;
        for ent in &self.entries {
            let Some(u) = qref
                .units
                .iter()
                .find(|u| u.id == ent.unit_id && !qref.active_ids.contains(&u.id) && u.proven)
            else {
                continue;
            };
            if ent.b_fast.len() != qref.act_dim {
                continue;
            }
            let x_dorm = Self::unit_x_zero_origin(u, states, phi);
            if x_dorm == 0.0 {
                continue;
            }
            let x_std = u.x_perp_var.max(u.x_var).max(1e-4).sqrt();
            let g_eff = self.entry_effective_gate(ent, mode, min_inc_g, x_dorm.abs(), x_std);
            if g_eff <= 0.0 {
                continue;
            }
            let score = ent.cusum_l + 0.25 * g_eff;
            if best.as_ref().is_none_or(|b| score > b.3) {
                best = Some((ent, g_eff, x_dorm, score));
            }
        }
        best.map(|(e, g, xd, _)| (e, g, xd))
    }

    /// Strictly fixed-origin, basis-invariant whole-organization calibrated reward:
    /// `w_0 + gamma_{S, a} * (y_raw - w_0)`. Exact `GL(d)`-equivariant (`<= 4.44e-16`),
    /// duplicate-split invariant (`0.0`), cancelling-pair preserving, and bit-identical
    /// to per-slot calibration when `|S| == 1`.
    fn calibrated_incumbent_reward(
        &self,
        qref: &DormantQueryRef<'_>,
        phi: &[f64],
        act: usize,
    ) -> f64 {
        if act >= qref.act_dim {
            return 0.0;
        }
        if qref.r_core.uses_symmetric_calibration() && qref.act_dim == 2 {
            // Black-box action-symmetric calibration over `delta_a(x) = r_a(x) - kappa_a`:
            // zero knowledge of internal readout coordinates, zero leakage from common delta
            // into action contrast, and bit-exact fixed origin `r_cal(0, a) == kappa_a`.
            let k0 = qref.r_core.origin(0);
            let k1 = qref.r_core.origin(1);
            let d0 = qref.r_core.predict(phi, 0) - k0;
            let d1 = qref.r_core.predict(phi, 1) - k1;
            let ka = if act == 0 { k0 } else { k1 };
            let u = if act == 1 { 1.0 } else { -1.0 };
            if qref.active_ids.is_empty() || self.inc_gamma.len() < 2 {
                return ka + 0.5 * (d1 + d0) + u * 0.5 * (d1 - d0);
            }
            let d_common = 0.5 * (d1 + d0);
            let d_diff = 0.5 * (d1 - d0);
            return ka + self.inc_gamma[0] * d_common + u * self.inc_gamma[1] * d_diff;
        }
        let raw = qref.r_core.predict(phi, act);
        if qref.active_ids.is_empty() || self.inc_gamma.is_empty() {
            return raw;
        }
        let w0 = qref.r_core.origin(act);
        let g = self.inc_gamma.get(act).copied().unwrap_or(1.0);
        w0 + g * (raw - w0)
    }

    /// Strictly read-only incumbent-only calibrated reward for `act` (used by `Latent` rollout
    /// at `k >= 1` where inactive dormant pool units are un-advanced).
    pub(super) fn query_incumbent_only_reward(
        &self,
        qref: &DormantQueryRef<'_>,
        phi: &[f64],
        act: usize,
    ) -> f64 {
        self.calibrated_incumbent_reward(qref, phi, act)
    }

    /// Strictly read-only calibrated `(r_cal_incumbent, d_dormant)` decomposition for `act`.
    pub(super) fn query_calibrated_reward_parts(
        &self,
        qref: &DormantQueryRef<'_>,
        states: &[(u64, f64)],
        phi: &[f64],
        act: usize,
    ) -> (f64, f64) {
        let r_inc = self.calibrated_incumbent_reward(qref, phi, act);
        let d_dorm = self
            .best_dormant_deployment(qref, states, phi)
            .map_or(0.0, |(ent, g_eff, x_perp)| {
                g_eff * ent.b_fast.get(act).copied().unwrap_or(0.0) * x_perp
            });
        (r_inc, d_dorm)
    }

    /// Strictly read-only incumbent-only calibrated Q-vector (counterfactual removing dormant term).
    pub(super) fn query_incumbent_only_q(
        &self,
        qref: &DormantQueryRef<'_>,
        phi: &[f64],
    ) -> Vec<f64> {
        let act_dim = qref.act_dim;
        let gamma = qref.gamma;
        let use_td = gamma > 0.0 && qref.u_core.len() == act_dim;
        (0..act_dim)
            .map(|a| {
                let r = self.calibrated_incumbent_reward(qref, phi, a);
                if use_td {
                    r + gamma * qref.u_core[a].predict(phi)
                } else {
                    r
                }
            })
            .collect()
    }

    /// Strictly read-only calibrated Q-vector across all actions (`&self`, zero mutation).
    pub(super) fn query_calibrated_q(
        &self,
        qref: &DormantQueryRef<'_>,
        states: &[(u64, f64)],
        phi: &[f64],
    ) -> Vec<f64> {
        let act_dim = qref.act_dim;
        let gamma = qref.gamma;
        let use_td = gamma > 0.0 && qref.u_core.len() == act_dim;
        let dorm = self.best_dormant_deployment(qref, states, phi);
        (0..act_dim)
            .map(|a| {
                let mut r = self.calibrated_incumbent_reward(qref, phi, a);
                if let Some((ent, g_eff, x_perp)) = dorm {
                    r += g_eff * ent.b_fast.get(a).copied().unwrap_or(0.0) * x_perp;
                }
                if use_td {
                    r + gamma * qref.u_core[a].predict(phi)
                } else {
                    r
                }
            })
            .collect()
    }

    /// Consolidate `u.w_mem` ONLY while `u` currently holds live statistical validity AND positive
    /// fast external reward gain; locks `u.w_mem` immediately on unannounced task switches so
    /// active weight decay before `c: 1 -> 0` never erases the consolidated usage template.
    pub(super) fn update_active_consolidation(
        u: &mut UniUnit,
        r_core: &RewardReadout,
        ap: usize,
        g_r_act: f64,
        currently_valid: bool,
    ) {
        u.g_r_fast_ema = 0.80 * u.g_r_fast_ema + 0.20 * g_r_act;
        let act_dim = r_core.act_dim();
        if u.w_mem.len() != act_dim {
            u.w_mem = vec![0.0; act_dim];
        }
        if currently_valid && u.g_r_fast_ema > 0.08 && g_r_act > 0.04 {
            for a in 0..act_dim {
                let w_cur = r_core.action_col_weight(1 + ap, a);
                u.w_mem[a] = (u.w_mem[a] + 0.10 * (w_cur - u.w_mem[a])).clamp(-1e6, 1e6);
            }
        }
    }

    /// Seed `u.w_mem` upon validated activation or swap (`c: 0 -> 1`).
    pub(super) fn seed_template_on_activation(u: &mut UniUnit, warm_w: &[f64]) {
        if u.w_mem.len() != warm_w.len() {
            u.w_mem = vec![0.0; warm_w.len()];
        }
        if warm_w.iter().any(|w| w.abs() > 1e-12) {
            u.w_mem.clone_from_slice(warm_w);
        }
        u.g_r_fast_ema = 0.08;
    }

    /// Covariantly rescale `b_fast` when a pure linear `Obs(d)` unit's envelope `obs_scale[d]` expands.
    pub(super) fn rescale_unit_column(&mut self, unit_id: u64, factor: f64) {
        if !factor.is_finite() || factor <= 0.0 {
            return;
        }
        if let Some(ent) = self.entries.iter_mut().find(|e| e.unit_id == unit_id) {
            for b in &mut ent.b_fast {
                *b = (*b * factor).clamp(-1e6, 1e6);
            }
        }
    }

    /// Reset whole-organization incumbent reliability when the external basis `S` changes.
    pub(super) fn reset_incumbent_cal(&mut self) {
        self.inc_s_ed.clear();
        self.inc_s_dd.clear();
        self.inc_gamma.clear();
    }

    /// Remove evicted units from `entries` and `active_returnees`.
    pub(super) fn prune_units(&mut self, evicted_ids: &[u64]) {
        self.entries.retain(|e| !evicted_ids.contains(&e.unit_id));
        self.active_returnees.retain(|id| !evicted_ids.contains(id));
    }

    /// Ensure no active (`c > 0.0`) unit remains in `entries` after `apply_membership_updates` handoff,
    /// and prune `active_returnees` to currently active units.
    pub(super) fn prune_active(&mut self, units: &[UniUnit], active_ids: &[u64]) {
        self.entries.retain(|e| {
            units
                .iter()
                .any(|u| u.id == e.unit_id && !active_ids.contains(&u.id) && u.proven)
        });
        self.active_returnees
            .retain(|id| active_ids.contains(id) && units.iter().any(|u| u.id == *id));
    }

    /// Read-only peek of converged awake `b_fast` weights before `sync_active_core_with_old_means`
    /// commits final membership (never mutates `certified_returns` or `MetaLearned`).
    pub(super) fn peek_promoted_warm_weights(&self, unit_id: u64) -> Option<Vec<f64>> {
        let ent = self.entries.iter().find(|e| e.unit_id == unit_id)?;
        if ent.cusum_l >= GATE_L_ON {
            Some(ent.b_fast.clone())
        } else {
            None
        }
    }

    /// Commit dormant return certification & `MetaLearned` update strictly AFTER `unit_id` has
    /// actually entered `active_ids` (100% independent of call interface or cap truncation).
    pub(super) fn commit_effective_promotion(
        &mut self,
        mode: DormantMode,
        unit_id: u64,
        old_w_mem: &[f64],
    ) -> bool {
        let Some(pos) = self.entries.iter().position(|e| e.unit_id == unit_id) else {
            return false;
        };
        let ent = self.entries.remove(pos);
        if ent.cusum_l >= GATE_L_ON && ent.armed_for_return {
            let b_norm = ent.b_fast.iter().map(|b| b * b).sum::<f64>().sqrt();
            let v_norm = old_w_mem.iter().map(|w| w * w).sum::<f64>().sqrt();
            if b_norm > 1e-9 && v_norm > 1e-9 {
                let dot: f64 = ent
                    .b_fast
                    .iter()
                    .zip(old_w_mem.iter())
                    .map(|(b, v)| b * v)
                    .sum();
                let c_dir = (dot / (b_norm * v_norm)).clamp(-1.0, 1.0);
                let r_par = (c_dir * c_dir).clamp(0.0, 1.0);
                self.apply_meta_episode(mode, c_dir, r_par);
            }
            self.certified_returns += 1;
            if !self.active_returnees.contains(&unit_id) {
                self.active_returnees.push(unit_id);
            }
            true
        } else {
            false
        }
    }

    fn apply_meta_episode(&mut self, mode: DormantMode, c_dir: f64, r_par: f64) {
        if mode == DormantMode::MetaLearned {
            self.dir_consist_ema = 0.55 * self.dir_consist_ema + 0.45 * c_dir;
            self.meta_gamma0 = (0.85 * self.dir_consist_ema).clamp(-0.85, 0.85);
            let eta_target = (0.08 + 0.80 * r_par).clamp(0.05, 0.90);
            self.meta_eta = (0.50 * self.meta_eta + 0.50 * eta_target).clamp(0.05, 0.90);
            self.meta_aperture =
                (self.meta_aperture + 0.32 * (1.30 - self.meta_aperture)).clamp(0.15, 1.50);
        }
    }

    /// Record when a brand-new non-dormant unit had to promote while dormant memories existed
    /// AND no dormant memory woke up to explain the current regime (indicating a non-returning
    /// drift step in `MetaLearned`).
    pub(super) fn on_non_dormant_promotion(&mut self, mode: DormantMode, had_dormant: bool) {
        let any_dormant_awake = self.entries.iter().any(|e| e.cusum_l >= GATE_L_ON);
        if mode == DormantMode::MetaLearned
            && had_dormant
            && !any_dormant_awake
            && self.active_returnees.is_empty()
        {
            self.meta_aperture = (0.72 * self.meta_aperture).clamp(0.15, 1.50);
            self.meta_gamma0 *= 0.68;
        }
    }

    /// Online update of per-active-slot reliability `gamma_act[k]` and per-dormant-unit
    /// Kalman-OU geometry `(b_fast, p_fast)` + Page's prequential CUSUM gate `L_u`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_update(
        &mut self,
        mode: DormantMode,
        shuffle_prior: bool,
        disable_inc_cal: bool,
        act_dim: usize,
        cur_step: u64,
        active_ids: &[u64],
        next_active_ids: &[u64],
        r_core: &RewardReadout,
        units: &mut [UniUnit],
        phi_before: &[f64],
        x_perp_by_unit: &[f64],
        act: usize,
        action_probs: Option<&[f64]>,
        reward: f64,
        d_dorm_applied: f64,
        s_r_pre: Option<f64>,
    ) {
        if mode == DormantMode::Off || act >= act_dim {
            return;
        }
        let Some(sr) = s_r_pre.filter(|&v| v.is_finite() && v > 1e-16) else {
            return;
        };
        let sr_sqrt = sr.sqrt();

        let _ = cur_step;
        let (e_inc, min_inc_g) = if disable_inc_cal || active_ids.is_empty() {
            self.reset_incumbent_cal();
            let r_raw = r_core.predict(phi_before, act);
            (
                reward - r_raw,
                if active_ids.is_empty() { 0.0 } else { 1.0 },
            )
        } else if r_core.uses_symmetric_calibration() && act_dim == 2 {
            if self.inc_gamma.len() != 2 {
                self.inc_s_ed = vec![0.0; 2];
                self.inc_s_dd = vec![0.0; 2];
                self.inc_gamma = vec![1.0; 2];
            }
            let k0 = r_core.origin(0);
            let k1 = r_core.origin(1);
            let d0 = r_core.predict(phi_before, 0) - k0;
            let d1 = r_core.predict(phi_before, 1) - k1;
            let d_common = 0.5 * (d1 + d0);
            let d_diff = 0.5 * (d1 - d0);
            let ka = if act == 0 { k0 } else { k1 };
            let u = if act == 1 { 1.0 } else { -1.0 };
            let gc_old = self.inc_gamma[0];
            let gd_old = self.inc_gamma[1];
            let r_cal_pre = ka + gc_old * d_common + u * gd_old * d_diff;
            let e_inc = reward - r_cal_pre;
            let min_inc_g = gd_old;

            let target_inc = reward - d_dorm_applied;
            let rho_inc = INC_CAL_PRIOR * sr;
            let ec = target_inc - ka - u * gd_old * d_diff;
            self.inc_s_ed[0] = INC_CAL_LAMBDA * self.inc_s_ed[0] + d_common * ec;
            self.inc_s_dd[0] = INC_CAL_LAMBDA * self.inc_s_dd[0] + d_common * d_common;
            let raw_gc = (rho_inc + self.inc_s_ed[0]) / (rho_inc + self.inc_s_dd[0]).max(1e-18);
            self.inc_gamma[0] = ((raw_gc - 0.08) / 0.92).clamp(0.0, 1.0);

            if let Some(vp) = validate_binary_policy(act, action_probs)
                && vp.overlap_w > 1e-12
                && vp.u_tilde.abs() > 1e-12
            {
                let bar_k = 0.5 * (k1 + k0);
                let del_k = 0.5 * (k1 - k0);
                let b_cal_pre = bar_k + gc_old * d_common;
                let xd = vp.u_tilde * d_diff;
                let ed = (target_inc - u * del_k) - b_cal_pre;
                self.inc_s_ed[1] = INC_CAL_LAMBDA * self.inc_s_ed[1] + xd * ed;
                self.inc_s_dd[1] = INC_CAL_LAMBDA * self.inc_s_dd[1] + xd * xd;
                let raw_gd = (rho_inc + self.inc_s_ed[1]) / (rho_inc + self.inc_s_dd[1]).max(1e-18);
                self.inc_gamma[1] = ((raw_gd - 0.08) / 0.92).clamp(0.0, 1.0);
            }
            (e_inc, min_inc_g)
        } else {
            // 1. Basis-invariant whole-organization scalar reliability `gamma_{S, a}` (ONLY on `act`).
            if self.inc_gamma.len() != act_dim {
                self.inc_s_ed = vec![0.0; act_dim];
                self.inc_s_dd = vec![0.0; act_dim];
                self.inc_gamma = vec![1.0; act_dim];
            }
            let w0 = r_core.origin(act);
            let delta_s = r_core.predict(phi_before, act) - w0;
            let g_old = self.inc_gamma[act];
            let r_cal_pre = w0 + g_old * delta_s;
            let e_inc = reward - r_cal_pre;
            let min_inc_g = self.inc_gamma.iter().copied().fold(1.0f64, f64::min);

            let target_inc = reward - d_dorm_applied;
            let e_base = target_inc - w0;
            let rho_inc = INC_CAL_PRIOR * sr;
            self.inc_s_ed[act] = INC_CAL_LAMBDA * self.inc_s_ed[act] + delta_s * e_base;
            self.inc_s_dd[act] = INC_CAL_LAMBDA * self.inc_s_dd[act] + delta_s * delta_s;
            let raw_g = (rho_inc + self.inc_s_ed[act]) / (rho_inc + self.inc_s_dd[act]).max(1e-18);
            self.inc_gamma[act] = ((raw_g - 0.08) / 0.92).clamp(0.0, 1.0);
            (e_inc, min_inc_g)
        };

        // 3. Prune entries whose unit was removed, while keeping just-promoted (`c_before=0 -> u.c=1`)
        //    entries alive until `apply_membership_updates` consumes `take_promoted_warm_weights`!
        self.entries
            .retain(|e| units.iter().any(|u| u.id == e.unit_id && u.proven));
        let (gamma0, eta, aperture) = self.mode_params(mode);
        for u in units.iter() {
            if next_active_ids.contains(&u.id) || !u.proven || u.w_mem.len() != act_dim {
                continue;
            }
            let v_norm = u.w_mem.iter().map(|w| w * w).sum::<f64>().sqrt();
            if !v_norm.is_finite() || v_norm <= 1e-6 * sr_sqrt {
                continue;
            }
            if !self.entries.iter().any(|e| e.unit_id == u.id)
                && let Some((mu0, p0)) =
                    build_prior_geometry(&u.w_mem, gamma0, eta, aperture, shuffle_prior)
            {
                self.entries.push(DormantEntry {
                    unit_id: u.id,
                    b_fast: mu0,
                    p_fast: p0,
                    x2_fast_ema: 1.0,
                    cusum_l: 0.0,
                    quiescent_steps: 0,
                    awake_steps: 0,
                    armed_for_return: false,
                    sxx_released: false,
                    prior_refuted: false,
                    wake_probe_steps: 0,
                });
            }
        }

        // 4. Update each tracked dormant unit's Kalman-OU state & Page's prequential CUSUM gate.
        //    Long-term `u.w_mem` and `MetaLearned` stay STRICTLY READ-ONLY while `u.c == 0.0`.
        for ent in &mut self.entries {
            let Some((uidx, u)) = units
                .iter_mut()
                .enumerate()
                .find(|(_, u)| u.id == ent.unit_id && !next_active_ids.contains(&u.id) && u.proven)
            else {
                continue;
            };
            let Some((mu0, p0)) =
                build_prior_geometry(&u.w_mem, gamma0, eta, aperture, shuffle_prior)
            else {
                continue;
            };
            self.evals_total += 1;
            let x_perp = x_perp_by_unit.get(uidx).copied().unwrap_or(0.0);
            let sigma_x2 = u.x_perp_var.max(u.x_var).max(1e-4);
            // Use consistent unclamped `x_tilde_sq_raw` in Kalman `denom` and `cov_scale` so
            // `0 <= K H < 1` and `P >= 0` hold unconditionally (fixes `b_fast = +-1e6` divergence).
            let x_tilde_sq_raw = (x_perp * x_perp) / sigma_x2;

            if min_inc_g < 0.55 {
                ent.wake_probe_steps = ent.wake_probe_steps.saturating_add(1);
            } else {
                ent.wake_probe_steps = 0;
            }

            // Excitation-gated OU relaxation toward `(mu0, p0)`
            let ou_rate = ((1.0 - DORMANT_OU_DECAY) * x_tilde_sq_raw.min(1.0)).clamp(0.0, 0.25);
            let keep = 1.0 - ou_rate;
            let mut b_pred = vec![0.0; act_dim];
            for a in 0..act_dim {
                b_pred[a] = keep * ent.b_fast[a] + ou_rate * mu0[a];
            }
            let mut p_pred = vec![0.0; act_dim * act_dim];
            for k in 0..(act_dim * act_dim) {
                p_pred[k] = keep * ent.p_fast[k] + ou_rate * p0[k];
            }

            // Strictly pre-update prequential Gaussian/sub-Gaussian log-likelihood ratio against Zero
            let d_u = b_pred[act] * x_perp;
            if x_tilde_sq_raw > 1e-4 {
                let ell = ((2.0 * d_u * e_inc - d_u * d_u) / (2.0 * sr)).clamp(-1.5, 1.5);
                ent.cusum_l = (CUSUM_DECAY * ent.cusum_l + ell).max(0.0);
                if ell < -0.05 && (min_inc_g < 0.55 || ent.x2_fast_ema < 0.06) {
                    ent.prior_refuted = true;
                }
            }

            // Exact rank-1 Kalman measurement update across all `act_dim` actions via `p_pred[:, act]`
            let p_aa = p_pred[act * act_dim + act].max(0.0);
            let denom = 1.0 + p_aa * x_tilde_sq_raw;
            if denom.is_finite() && denom > 1e-12 && x_tilde_sq_raw > 1e-8 {
                let gain_scale = (x_perp / sigma_x2) / denom;
                let innov = e_inc - d_u;
                for i in 0..act_dim {
                    let p_ia = p_pred[i * act_dim + act];
                    ent.b_fast[i] = (b_pred[i] + (p_ia * gain_scale) * innov).clamp(-1e6, 1e6);
                }
                let cov_scale = x_tilde_sq_raw / denom;
                for i in 0..act_dim {
                    let p_ia = p_pred[i * act_dim + act];
                    let row = i * act_dim;
                    for j in 0..act_dim {
                        ent.p_fast[row + j] =
                            p_pred[row + j] - cov_scale * p_ia * p_pred[act * act_dim + j];
                    }
                    if !ent.p_fast[row + i].is_finite() || ent.p_fast[row + i] < 0.0 {
                        ent.p_fast.clone_from(&p0);
                        break;
                    }
                }
            } else {
                ent.b_fast = b_pred;
                ent.p_fast = p_pred;
            }

            ent.x2_fast_ema = 0.92 * ent.x2_fast_ema + 0.08 * x_tilde_sq_raw.min(4.0);

            // Autonomous sleep-wake arming (strictly read-only on `u.w_mem` and `MetaLearned`!).
            if ent.cusum_l < 0.35 {
                ent.quiescent_steps = ent.quiescent_steps.saturating_add(1);
                ent.awake_steps = 0;
                if ent.quiescent_steps >= QUIESCENT_ARM_STEPS {
                    ent.armed_for_return = true;
                    ent.sxx_released = false;
                    ent.prior_refuted = false;
                }
            } else if ent.cusum_l >= GATE_L_ON {
                ent.awake_steps = ent.awake_steps.saturating_add(1);
                ent.quiescent_steps = 0;
                if !ent.sxx_released
                    && ent.cusum_l >= CERT_L_THRESH
                    && ent.awake_steps >= CERT_MIN_AWAKE_STEPS
                {
                    // Release slow trial-RLS `w_sxx` denominator inertia so `u` can compete fairly
                    // on future independent `BlockStat` blocks without overwriting `u.w_mem` or
                    // crediting `MetaLearned` before genuine `c: 0 -> 1` re-promotion.
                    for sxx in &mut u.w_sxx {
                        *sxx = sxx.min(12.0);
                    }
                    if u.w_trial.len() == ent.b_fast.len() {
                        u.w_trial.clone_from(&ent.b_fast);
                    }
                    ent.sxx_released = true;
                }
            }
        }
    }

    /// Strict parameter-only meta-geometry transplant (zero mutation of dormant runtime entries).
    pub(super) fn copy_meta_from(&mut self, other: &Self) {
        self.meta_gamma0 = other.meta_gamma0;
        self.meta_eta = other.meta_eta;
        self.meta_aperture = other.meta_aperture;
        self.dir_consist_ema = other.dir_consist_ema;
    }

    pub(super) fn snapshot(
        &self,
        qref: &DormantQueryRef<'_>,
        states: &[(u64, f64)],
        phi: &[f64],
    ) -> DormantMetaSnap {
        let (gamma0, eta, aperture) = self.mode_params(qref.mode);
        let (active_dormant_id, active_dormant_gate) = self
            .best_dormant_deployment(qref, states, phi)
            .map_or((None, 0.0), |(e, g, _)| (Some(e.unit_id), g));
        DormantMetaSnap {
            gamma0,
            eta,
            aperture,
            min_inc_gamma: self.min_incumbent_gamma(qref.active_ids),
            active_dormant_id,
            active_dormant_gate,
            tracked_dormant_units: self.entries.len(),
            certified_returns: self.certified_returns,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::{SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig};
    use crate::{load_bytes, save_bytes};

    #[test]
    fn trace_conservation_and_orthogonal_shuffle_are_exact() {
        let templates: &[&[f64]] = &[
            &[1.0, -1.0],
            &[0.8, -0.2],
            &[1.0, -0.5, -0.5],
            &[1.0, -1.0, 0.0, 0.0],
            &[1.0, -1.0, -1.0, -1.0],
            &[0.9, 0.3, -0.4, -0.8, 0.2, -0.1],
        ];
        for &w_mem in templates {
            let a = w_mem.len();
            let expected_trace = DORMANT_PRIOR_C0 * (a as f64);
            for &(eta, shuf) in &[
                (0.0, false),
                (0.5, false),
                (1.0, false),
                (0.27, false),
                (0.5, true),
                (1.0, true),
            ] {
                let (_, p0) = build_prior_geometry(w_mem, 0.0, eta, 1.0, shuf).unwrap();
                let tr: f64 = (0..a).map(|i| p0[i * a + i]).sum();
                assert!(
                    (tr - expected_trace).abs() < 1e-12,
                    "trace mismatch for A={a} eta={eta} shuf={shuf}: got {tr}, expected {expected_trace}"
                );
            }
            let norm = w_mem.iter().map(|x| x * x).sum::<f64>().sqrt();
            let v_hat: Vec<f64> = w_mem.iter().map(|&x| x / norm).collect();
            let v_perp = orthogonal_unit_dir(&v_hat);
            let p_norm = v_perp.iter().map(|x| x * x).sum::<f64>().sqrt();
            let dot: f64 = v_hat.iter().zip(v_perp.iter()).map(|(x, y)| x * y).sum();
            assert!((p_norm - 1.0).abs() < 1e-12);
            assert!(dot.abs() < 1e-12, "dot={dot} for w_mem={w_mem:?}");
        }
    }

    #[test]
    fn dormant_geometry_is_scale_invariant_readonly_and_ckpt_exact() {
        for mode in [DormantMode::Anisotropic, DormantMode::MetaLearned] {
            let scales = [1e-3f64, 1.0, 1e3];
            let mut metas = Vec::new();
            let mut norm_qs = Vec::new();
            for &sc in &scales {
                let mut cfg = UnifiedDynConfig::new(4, 4, 13_501);
                cfg.substeps = 1;
                cfg.max_units = 16;
                cfg.max_active_units = 1;
                cfg.predict_obs = true;
                cfg.enable_gating = false;
                cfg.enable_directional_forgetting = true;
                cfg.dormant_mode = mode;
                let mut ag = UnifiedDynAgent::new(cfg);

                let mut rng = 13_501u64 * 4099 + 17;
                let next_sign = |r: &mut u64| -> f64 {
                    let mut x = *r;
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    *r = x;
                    if (x & 1) == 0 { -1.0 } else { 1.0 }
                };
                let mut obs = [
                    next_sign(&mut rng),
                    next_sign(&mut rng),
                    next_sign(&mut rng),
                    next_sign(&mut rng),
                ];
                ag.step_observe(&obs, None);
                for t in 0..2_400usize {
                    let act = t % 4;
                    let ps = [0.25, 0.25, 0.25, 0.25];
                    let r_raw = if !(800..1_800).contains(&t) {
                        let z = obs[0] * obs[1];
                        match act {
                            0 => z,
                            1 => -z,
                            _ => 0.0,
                        }
                    } else {
                        let z = obs[2] * obs[3];
                        match act {
                            2 => z,
                            3 => -z,
                            _ => 0.0,
                        }
                    };
                    let next_obs = [
                        next_sign(&mut rng),
                        next_sign(&mut rng),
                        next_sign(&mut rng),
                        next_sign(&mut rng),
                    ];
                    ag.step_transition_with_policy(
                        act,
                        Some(&ps),
                        sc * r_raw,
                        &next_obs,
                        false,
                        true,
                    );
                    obs = next_obs;

                    if (sc - 1.0).abs() < 1e-12 && t == 1_820 {
                        let snap = save_bytes(&ag).unwrap();
                        let mb = ag.model_bytes().unwrap();
                        let _ = ag.query_q_values();
                        let _ = ag.query_action_policy(0.25);
                        let _ = ag.dormant_meta();
                        let _ = ag.rollout_plan(&[0, 1, 2, 3]);
                        assert_eq!(snap, save_bytes(&ag).unwrap());
                        assert_eq!(mb, ag.model_bytes().unwrap());

                        let mut fz = ag.clone();
                        fz.step_transition(0, 1.0, &obs, false, false);
                        assert_eq!(mb, fz.model_bytes().unwrap());

                        let mut copy: UnifiedDynAgent = load_bytes(&snap).unwrap();
                        let mut c1 = ag.clone();
                        let mut r_c = rng;
                        let mut o_c = obs;
                        for k in 0..32usize {
                            let a_k = k % 4;
                            let no = [
                                next_sign(&mut r_c),
                                next_sign(&mut r_c),
                                next_sign(&mut r_c),
                                next_sign(&mut r_c),
                            ];
                            let z = o_c[0] * o_c[1];
                            let rk = match a_k {
                                0 => z,
                                1 => -z,
                                _ => 0.0,
                            };
                            c1.step_transition_with_policy(a_k, Some(&ps), rk, &no, false, true);
                            copy.step_transition_with_policy(a_k, Some(&ps), rk, &no, false, true);
                            o_c = no;
                        }
                        assert_eq!(save_bytes(&c1).unwrap(), save_bytes(&copy).unwrap());
                    }
                }
                assert!(ag.conservation_error() < 1e-12);
                metas.push(ag.dormant_meta());
                norm_qs.push(
                    ag.query_q_values()
                        .into_iter()
                        .map(|q| q / sc)
                        .collect::<Vec<_>>(),
                );
            }
            for i in 1..scales.len() {
                assert!((metas[0].gamma0 - metas[i].gamma0).abs() < 1e-12);
                assert!((metas[0].eta - metas[i].eta).abs() < 1e-12);
                assert!((metas[0].aperture - metas[i].aperture).abs() < 1e-12);
                assert!((metas[0].min_inc_gamma - metas[i].min_inc_gamma).abs() < 1e-12);
                assert!(
                    (metas[0].active_dormant_gate - metas[i].active_dormant_gate).abs() < 1e-12
                );
                for a in 0..4 {
                    assert!(
                        (norm_qs[0][a] - norm_qs[i][a]).abs() < 1e-10,
                        "scale drift mode={mode:?} a={a}: {} vs {}",
                        norm_qs[0][a],
                        norm_qs[i][a]
                    );
                }
            }
        }
    }

    #[test]
    fn compensated_conservation_holds_beyond_30k_steps() {
        let mut cfg = UnifiedDynConfig::new(2, 2, 13_502);
        cfg.substeps = 2;
        cfg.enable_evolution = true;
        cfg.max_units = 16;
        cfg.max_active_units = 4;
        cfg.dormant_mode = DormantMode::Anisotropic;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u0 = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let _u1 = ag.add_unit(
            SignedSrc::new(Src::Unit(u0), false),
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            1.0,
            true,
        );
        let mut rng = 13_502u64 * 8191 + 5;
        let next_sign = |r: &mut u64| -> f64 {
            let mut x = *r;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *r = x;
            if (x & 1) == 0 { -1.0 } else { 1.0 }
        };
        let mut obs = [next_sign(&mut rng), next_sign(&mut rng)];
        ag.step_observe(&obs, None);
        let mut max_cons = 0.0f64;
        for t in 0..36_000usize {
            let act = t & 1;
            let u = if act == 1 { 1.0 } else { -1.0 };
            let r = u * obs[0] * obs[1];
            let next_obs = [next_sign(&mut rng), next_sign(&mut rng)];
            ag.step_transition_with_policy(act, Some(&[0.5, 0.5]), r, &next_obs, false, true);
            obs = next_obs;
            if (t & 255) == 255 {
                max_cons = max_cons.max(ag.conservation_error());
            }
        }
        max_cons = max_cons.max(ag.conservation_error());
        assert!(
            ag.stats().ext_injected_total > 4_000.0,
            "injected={}",
            ag.stats().ext_injected_total
        );
        assert!(
            max_cons < 9e-13,
            "36k-step compensated conservation_error={max_cons:.3e} >= 9e-13"
        );
    }

    #[test]
    fn unexecuted_action_never_drifts_step_by_step_under_dormant_modes() {
        for mode in [DormantMode::Anisotropic, DormantMode::MetaLearned] {
            let mut cfg = UnifiedDynConfig::new(1, 2, 13_599);
            cfg.substeps = 1;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.dormant_mode = mode;
            let mut ag = UnifiedDynAgent::new(cfg);
            ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                true,
            );
            let xs = [-1.0, -0.5, 0.0, 0.5, 1.0];
            for rep in 0..40usize {
                for &x in &xs {
                    for act in 0..2usize {
                        let y = 0.5 + 0.4 * x;
                        let nx = xs[(rep + act) % xs.len()];
                        ag.step_observe(&[x], None);
                        ag.step_transition(act, y, &[nx], false, true);
                    }
                }
            }
            ag.step_observe(&[0.0], None);
            let q0_before = ag.query_reward(0);
            assert!((q0_before - 0.5).abs() < 1e-3, "q0_before={q0_before}");

            // Train ONLY action 1 at x = 1.0 (even with conflicting/reversed rewards!) for 160 steps;
            // check unexecuted action 0 at fixed origin x = 0.0 ON EVERY SINGLE STEP!
            for step in 0..160usize {
                let target = if step < 80 { 0.9 } else { -0.5 };
                ag.step_observe(&[1.0], None);
                ag.step_transition(1, target, &[1.0], false, true);
                let mut probe = ag.clone();
                probe.step_observe(&[0.0], None);
                let q0_now = probe.query_reward(0);
                assert_eq!(
                    q0_before.to_bits(),
                    q0_now.to_bits(),
                    "mode={mode:?} step={step}: unexecuted action 0 drifted {q0_before} -> {q0_now}"
                );
            }
        }
    }

    #[test]
    fn dormant_return_never_drifts_unexecuted_fixed_origin_p0() {
        // Real dormant-return path with non-zero mean observations (`{0.0, 1.0}` so `u.q_proj[0] != 0`):
        // Phase 1 learns A (`u_a`), Phase 2 switches to B (`u_b` displaces `u_a` to dormant `c=0, proven=true`),
        // Phase 3 returns to A so `u_a` opens its dormant gate with active `b_fast != 0`.
        // On EVERY comparable step (unchanged `active_ids`), unexecuted actions at `states == 0` MUST NOT DRIFT!
        for mode in [DormantMode::Anisotropic, DormantMode::MetaLearned] {
            let mut cfg = UnifiedDynConfig::new(2, 2, 13_610);
            cfg.substeps = 1;
            cfg.max_units = 4;
            cfg.max_active_units = 1;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_directional_forgetting = true;
            cfg.dormant_mode = mode;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u_a = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let u_b = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = 13_610u64 * 65537 + 3;
            let mut next_bit = || -> f64 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                if (rng & 1) == 0 { 0.0 } else { 1.0 }
            };
            let mut obs = [next_bit(), next_bit()];
            ag.step_observe(&obs, None);
            let ps = [0.5, 0.5];
            let mut awake_comparable = 0usize;
            let mut total_comparable = 0usize;
            let mut drift_count = 0usize;

            for t in 0..3_200usize {
                let act = t & 1;
                let sgn = if act == 1 { 1.0 } else { -1.0 };
                let r = if t < 1_000 || t >= 2_400 {
                    0.5 + sgn * (2.0 * obs[0] - 1.0)
                } else {
                    0.5 + sgn * (2.0 * obs[1] - 1.0)
                };
                let active_before: Vec<u64> = ag
                    .units()
                    .into_iter()
                    .filter(|u| u.c > 0.0)
                    .map(|u| u.id)
                    .collect();
                let mut zero_before = ag.clone();
                zero_before.set_unit_state(u_a, 0.0);
                zero_before.set_unit_state(u_b, 0.0);
                let unexec = 1 - act;
                let q_unexec_before = zero_before.query_reward(unexec);

                let next_obs = [next_bit(), next_bit()];
                ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
                obs = next_obs;

                let active_after: Vec<u64> = ag
                    .units()
                    .into_iter()
                    .filter(|u| u.c > 0.0)
                    .map(|u| u.id)
                    .collect();
                if t >= 2_400 && active_before == active_after {
                    total_comparable += 1;
                    if ag.dormant_meta().active_dormant_gate > 0.0 {
                        awake_comparable += 1;
                    }
                    let mut zero_after = ag.clone();
                    zero_after.set_unit_state(u_a, 0.0);
                    zero_after.set_unit_state(u_b, 0.0);
                    let q_unexec_after = zero_after.query_reward(unexec);
                    if q_unexec_before.to_bits() != q_unexec_after.to_bits() {
                        drift_count += 1;
                    }
                }
            }
            assert!(
                total_comparable > 200 && awake_comparable > 20,
                "mode={mode:?}: non-vacuous awake dormant return check failed (comp={total_comparable}, awake={awake_comparable})"
            );
            assert_eq!(
                drift_count, 0,
                "mode={mode:?}: fixed-origin drift occurred {drift_count}/{total_comparable} times during dormant return!"
            );
        }
    }

    #[test]
    fn dormant_return_certification_is_interface_independent_p1() {
        // Identical A -> B -> A -> B -> A experience stream across all 4 call interfaces:
        // (1) plain step_transition, (2) step_transition_with_policy (enable_action_value=true),
        // (3) step_transition_with_policy (enable_action_value=false),
        // (4) plain step_transition (predict_obs=true, enable_action_value=false).
        let run_case =
            |with_probs: bool, enable_act_val: bool, pred_obs: bool| -> DormantMetaSnap {
                let mut cfg = UnifiedDynConfig::new(2, 2, 13_611);
                cfg.substeps = 1;
                cfg.max_units = 4;
                cfg.max_active_units = 2;
                cfg.enable_evolution = false;
                cfg.enable_gating = false;
                cfg.enable_action_value = enable_act_val;
                cfg.predict_obs = pred_obs;
                cfg.enable_directional_forgetting = true;
                cfg.dormant_mode = DormantMode::MetaLearned;
                let mut ag = UnifiedDynAgent::new(cfg);
                ag.add_unit(
                    SignedSrc::new(Src::Obs(0), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                ag.add_unit(
                    SignedSrc::new(Src::Obs(1), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                let mut rng = 13_611u64 * 12345 + 7;
                let mut next_sign = || -> f64 {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    if (rng & 1) == 0 { -1.0 } else { 1.0 }
                };
                let mut obs = [next_sign(), next_sign()];
                ag.step_observe(&obs, None);
                let ps = [0.5, 0.5];
                for t in 0..(5 * 1_600) {
                    let act = t & 1;
                    let ep = t / 1_600;
                    let z = if ep % 2 == 0 { obs[0] } else { obs[1] };
                    let r = if act == 1 { z } else { -z };
                    let next_obs = [next_sign(), next_sign()];
                    if with_probs {
                        ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
                    } else {
                        ag.step_transition(act, r, &next_obs, false, true);
                    }
                    obs = next_obs;
                }
                ag.dormant_meta()
            };

        let m_plain = run_case(false, true, false);
        let m_probs = run_case(true, true, false);
        let m_no_av = run_case(true, false, false);
        let m_pred_obs = run_case(false, false, true);

        for (label, m) in [
            ("plain", m_plain),
            ("probs", m_probs),
            ("no_act_val", m_no_av),
            ("plain+pred_obs", m_pred_obs),
        ] {
            assert!(
                m.certified_returns >= 2,
                "{label}: certified_returns={}",
                m.certified_returns
            );
            assert!(m.gamma0 > 0.40, "{label}: gamma0={}", m.gamma0);
            assert!(m.eta > 0.65, "{label}: eta={}", m.eta);
        }
        assert_eq!(m_plain.certified_returns, m_no_av.certified_returns);
        assert!((m_plain.gamma0 - m_no_av.gamma0).abs() < 1e-12);
        assert!((m_plain.eta - m_no_av.eta).abs() < 1e-12);
    }

    #[test]
    fn dormant_cusum_uses_strictly_pre_update_incumbent_residual_p1() {
        // Direct analytic verification: `e_inc = reward - r_cal_pre` (NOT `r_cal_post`)!
        let mut dm = DormantMemoryState::default();
        let mut r_heads = vec![LinRls::new(2, 0.04), LinRls::new(2, 0.04)];
        // Install active unit 1 with weight +1.0 on action 0, intercept 0.0 -> `r_cal_pre = 1.0` at `phi = [1.0, 1.0]`
        r_heads[0] = r_heads[0].rebuild_preserving(&[], &[], &[1], &[(1, 1.0, &[0.0])]);
        let r_core = RewardReadout::PerAction(r_heads);

        let mut u_inc = UniUnit::new(
            1,
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            2,
            0,
            1,
            false,
            false,
            0.45,
            false,
        );
        u_inc.c = 1.0;
        u_inc.proven = true;

        let mut u_dorm = UniUnit::new(
            2,
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            2,
            0,
            1,
            false,
            false,
            0.45,
            false,
        );
        u_dorm.c = 0.0;
        u_dorm.proven = true;
        u_dorm.x_var = 1.0;
        u_dorm.x_perp_var = 1.0;
        u_dorm.w_mem = vec![1.0, -1.0];

        let mut units = vec![u_inc, u_dorm];
        let active_ids = [1u64];
        let phi = [1.0, 1.0];
        let x_dorm_by_unit = [1.0, 1.0];
        let sr = 1.0;
        let (_, p0) = build_prior_geometry(&[1.0, -1.0], 0.0, 0.5, 1.0, false).unwrap();
        dm.entries.push(DormantEntry {
            unit_id: 2,
            b_fast: vec![0.5, -0.5],
            p_fast: p0,
            x2_fast_ema: 1.0,
            cusum_l: 0.0,
            quiescent_steps: 30,
            awake_steps: 0,
            armed_for_return: true,
            sxx_released: false,
            prior_refuted: false,
            wake_probe_steps: 0,
        });

        // Step with `reward = +2.0`, `r_cal_pre = 1.0` -> `e_inc_pre = +1.0` (while `r_cal_post` shifts!).
        // Closed-form `b_pred[0] = DORMANT_OU_DECAY * 0.5 = 0.45`, `d_u = 0.45 * 1.0 = 0.45`,
        // `ell_pre = (2 * 0.45 * 1.0 - 0.45^2) / (2 * 1.0) = 0.34875`.
        dm.step_update(
            DormantMode::Anisotropic,
            false,
            false,
            2,
            100,
            &active_ids,
            &active_ids,
            &r_core,
            &mut units,
            &phi,
            &x_dorm_by_unit,
            0,
            None,
            2.0,
            0.0,
            Some(sr),
        );
        let expected_ell = (2.0 * 0.45 * 1.0 - 0.45 * 0.45) / (2.0 * sr);
        assert!(
            (dm.entries[0].cusum_l - expected_ell).abs() < 1e-12,
            "cusum_l={} != expected pre-update ell={expected_ell}",
            dm.entries[0].cusum_l
        );
    }

    #[test]
    fn dormant_kalman_unconditionally_stable_under_large_x_perp_impulse() {
        let mut dm = DormantMemoryState::default();
        let mut r0 = LinRls::new(2, 0.04);
        let mut r1 = LinRls::new(2, 0.04);
        for _ in 0..32 {
            r0.update_dir(&[1.0, 1.0], 0.5, 0.99, false);
            r1.update_dir(&[1.0, 1.0], 0.5, 0.99, false);
        }
        let r_core = RewardReadout::PerAction(vec![r0, r1]);
        let mut u_inc = UniUnit::new(
            1,
            SignedSrc::ONE,
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            2,
            0,
            1,
            false,
            false,
            0.45,
            true,
        );
        u_inc.c = 1.0;
        let mut u_dorm = UniUnit::new(
            2,
            SignedSrc::ONE,
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            2,
            0,
            1,
            false,
            false,
            0.45,
            false,
        );
        u_dorm.c = 0.0;
        u_dorm.proven = true;
        // Tiny `sigma_x2 = 1e-4` paired with huge `x_perp = 2.0` -> `x_perp^2 / sigma_x2 = 40,000 >> 16`.
        // Previously clamping `x_tilde_sq` at 16 in `denom` caused oscillatory blow-up to `+-1e6`.
        u_dorm.x_var = 1e-4;
        u_dorm.x_perp_var = 1e-4;
        u_dorm.w_mem = vec![1.0, -1.0];
        let mut units = vec![u_inc, u_dorm];
        let active_ids = [1u64];
        let phi = [1.0, 0.5];
        let (_, p0) = build_prior_geometry(&[1.0, -1.0], 0.0, 0.5, 1.0, false).unwrap();
        dm.entries.push(DormantEntry {
            unit_id: 2,
            b_fast: vec![1.0, -1.0],
            p_fast: p0,
            x2_fast_ema: 0.01,
            cusum_l: 3.0,
            quiescent_steps: 0,
            awake_steps: 20,
            armed_for_return: true,
            sxx_released: false,
            prior_refuted: false,
            wake_probe_steps: 0,
        });
        for t in 0..32u64 {
            let x_imp = if t % 2 == 0 { 2.0 } else { -2.0 };
            dm.step_update(
                DormantMode::MetaLearned,
                false,
                false,
                2,
                100 + t,
                &active_ids,
                &active_ids,
                &r_core,
                &mut units,
                &phi,
                &[0.5, x_imp],
                (t as usize) & 1,
                None,
                1.0,
                0.0,
                Some(0.25),
            );
            for &b in &dm.entries[0].b_fast {
                assert!(
                    b.is_finite() && b.abs() < 20.0,
                    "Dormant Kalman diverged at t={t}: b_fast={b}"
                );
            }
            for i in 0..2 {
                assert!(dm.entries[0].p_fast[i * 2 + i] >= 0.0);
            }
        }
    }

    #[test]
    fn latent_rollout_never_reads_unadvanced_dormant_units_at_k_ge_1() {
        let mut cfg = UnifiedDynConfig::new(2, 2, 13699);
        cfg.substeps = 1;
        cfg.max_units = 6;
        cfg.max_active_units = 1;
        cfg.predict_obs = true;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        cfg.dormant_mode = DormantMode::MetaLearned;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u_a = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let u_b = ag.add_unit(
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut rng = 13699u64 * 1009 + 7;
        let mut next_s = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            if (rng & 1) == 0 { -1.0 } else { 1.0 }
        };
        let mut obs = [next_s(), next_s()];
        ag.step_observe(&obs, None);
        // Phase A (u_a), Phase B (u_b, u_a dormant), Phase A return (u_a awake dormant!)
        let mut checked = 0usize;
        for t in 0..2_600usize {
            let act = t & 1;
            let u_sign = if act == 1 { 1.0 } else { -1.0 };
            let r = if !(800..2_200).contains(&t) {
                0.5 + 0.4 * u_sign * obs[0]
            } else {
                0.5 + 0.4 * u_sign * obs[1]
            };
            let no = [next_s(), next_s()];
            ag.step_transition_with_policy(act, Some(&[0.5, 0.5]), r, &no, false, true);
            obs = no;
            let _ = (u_a, u_b);
            if t >= 2_210 && ag.dormant_meta().active_dormant_gate > 0.0 {
                // Step 0 of Latent rollout must match live query_reward bit-exact.
                let mut rv = ag.start_rollout_mode(crate::dynamics::RolloutMode::Latent);
                let s0 = rv.step(0);
                assert_eq!(s0.pred_reward.to_bits(), ag.query_reward(0).to_bits());
                // At k >= 1, Latent must NOT read un-advanced dormant pool state: perturbing
                // the dormant unit state inside a clone must produce zero effect at k=1,2!
                let s1 = rv.step(1);
                let s2 = rv.step(0);
                let mut alt = ag.clone();
                if let Some(du) = ag.dormant_meta().active_dormant_id {
                    alt.set_unit_state(du, -alt.unit_state(du).unwrap_or(0.0));
                }
                let mut rv_alt = alt.start_rollout_mode(crate::dynamics::RolloutMode::Latent);
                let _ = rv_alt.step(0);
                let s1_alt = rv_alt.step(1);
                let s2_alt = rv_alt.step(0);
                assert_eq!(
                    s1.pred_reward.to_bits(),
                    s1_alt.pred_reward.to_bits(),
                    "Latent k=1 read un-advanced dormant unit at t={t}"
                );
                assert_eq!(
                    s2.pred_reward.to_bits(),
                    s2_alt.pred_reward.to_bits(),
                    "Latent k=2 read un-advanced dormant unit at t={t}"
                );
                checked += 1;
                if checked >= 10 {
                    break;
                }
            }
        }
        assert!(
            checked >= 5,
            "expected awake dormant steps to verify Latent k>=1 boundary"
        );
    }

    #[test]
    fn disable_incumbent_calibration_keeps_inc_gamma_empty_and_raw_readout_exact() {
        let mut cfg = UnifiedDynConfig::new(2, 2, 707);
        cfg.substeps = 1;
        cfg.max_units = 4;
        cfg.max_active_units = 2;
        cfg.enable_evolution = false;
        cfg.dormant_mode = DormantMode::MetaLearned;
        cfg.disable_incumbent_calibration = true;
        let mut ag = UnifiedDynAgent::new(cfg);
        ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        ag.add_unit(
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        let mut rng = 70707u64;
        let next_s = |r: &mut u64| -> f64 {
            *r ^= *r << 13;
            *r ^= *r >> 7;
            *r ^= *r << 17;
            if (*r & 1) == 0 { -1.0 } else { 1.0 }
        };
        let mut o = [next_s(&mut rng), next_s(&mut rng)];
        ag.step_observe(&o, None);
        for t in 0..400 {
            let a = t & 1;
            let u = if a == 1 { 1.0 } else { -1.0 };
            let sign = if t < 200 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.4 * sign * u * (0.7 * o[0] - 0.5 * o[1]);
            o = [next_s(&mut rng), next_s(&mut rng)];
            ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o, false, true);
        }
        assert!(ag.model.dormant.inc_gamma.is_empty());
        let phi = ag.linear_features(&ag.rt.states);
        for a in 0..2 {
            let raw = ag.model.r_core.predict(&phi, a);
            let inc_q = ag.query_q_values_without_dormant()[a];
            assert_eq!(raw.to_bits(), inc_q.to_bits());
        }
    }

    #[test]
    fn whole_org_inc_gamma_is_gl2_equivariant_under_reversal() {
        // With calibration ON (`disable_incumbent_calibration = false`), feeding an orthogonal
        // Rot45-rotated observation stream into an identical 2-unit organization must yield
        // identical `inc_gamma` (< 1.0 during reversal) and identical Q-values (`<= 1e-12`).
        let mk = || {
            let mut cfg = UnifiedDynConfig::new(2, 2, 709);
            cfg.substeps = 1;
            cfg.max_units = 4;
            cfg.max_active_units = 2;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.dormant_mode = DormantMode::MetaLearned;
            cfg.disable_incumbent_calibration = false;
            let mut ag = UnifiedDynAgent::new(cfg);
            ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                true,
            );
            ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                true,
            );
            ag
        };
        let mut ag_a = mk();
        let mut ag_b = mk();
        let c = std::f64::consts::FRAC_1_SQRT_2;
        let rot = |o: [f64; 2]| [c * (o[0] + o[1]), c * (-o[0] + o[1])];
        let mut rng = 70909u64;
        let next_s = |r: &mut u64| -> f64 {
            *r ^= *r << 13;
            *r ^= *r >> 7;
            *r ^= *r << 17;
            if (*r & 1) == 0 { -0.5 } else { 0.5 }
        };
        let mut o = [next_s(&mut rng), next_s(&mut rng)];
        ag_a.step_observe(&o, None);
        ag_b.step_observe(&rot(o), None);
        let mut min_gamma = 1.0f64;
        let mut max_q_diff = 0.0f64;
        let mut max_g_diff = 0.0f64;
        for t in 0..320usize {
            let qa = ag_a.query_q_values();
            let qb = ag_b.query_q_values();
            for a in 0..2 {
                max_q_diff = max_q_diff.max((qa[a] - qb[a]).abs());
                let ga = ag_a.model.dormant.incumbent_gamma_for(a);
                let gb = ag_b.model.dormant.incumbent_gamma_for(a);
                min_gamma = min_gamma.min(ga);
                max_g_diff = max_g_diff.max((ga - gb).abs());
            }
            let a = t & 1;
            let u = if a == 1 { 1.0 } else { -1.0 };
            let sign = if t < 200 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.8 * sign * u * (0.7 * o[0] - 0.5 * o[1]);
            o = [next_s(&mut rng), next_s(&mut rng)];
            ag_a.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o, false, true);
            ag_b.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &rot(o), false, true);
        }
        assert!(
            min_gamma < 0.75,
            "reversal did not actually engage inc_gamma (min_gamma={min_gamma})"
        );
        assert!(max_q_diff <= 1e-12, "max_q_diff={max_q_diff:.3e}");
        assert!(max_g_diff <= 1e-12, "max_g_diff={max_g_diff:.3e}");
    }
}
