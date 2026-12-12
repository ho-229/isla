//! Multi-slot motor structure cortex (`MotorSlot`) for [`super::RelGraph`].

use super::{H_ACT, K_ACT};
use crate::Mode;
use crate::authority::AuthorityGate;
use crate::ops::{sm_unit, sparse_topk_inner};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct MotorSlot {
    pub(super) w_in_act: Vec<f32>,   // [A * H_ACT * R]
    pub(super) w_out_rel: Vec<f32>,  // [A * R * H_ACT]
    pub(super) w_out_succ: Vec<f32>, // [A * H_ACT]
    /// Direct monosynaptic binary-spike skip weights `[A * R]` for fast cross-axis advantage generalization.
    #[serde(default)]
    pub(super) w_lin_adv: Vec<f32>,
    #[serde(default)]
    pub(super) w_lin_sign: Vec<f32>,
    /// Monosynaptic residual transition fallback `[A * R * R]` for zero-shot cross-axis
    /// generalization in read-only multi-step imagination when `encode_sep` has not yet seen `(rel, a)`.
    #[serde(default)]
    pub(super) w_lin_rel: Vec<f32>,
    /// Per-slot pattern-separated conjunctive blocking predictor `[A * H_ACT]` sharing `encode_sep`.
    #[serde(default)]
    pub(super) w_out_block: Vec<f32>,
    /// Optional action -> proprioceptive self-change predictions `[A * P]` (separate from `V(rel)`!).
    #[serde(default)]
    pub(super) w_proprio: Vec<f32>,
    #[serde(default)]
    pub(super) proprio_gates: Vec<AuthorityGate>,
    #[serde(default)]
    pub(super) proprio_ever_mature: Vec<bool>,
    pub(super) rel_gates: Vec<AuthorityGate>,
    pub(super) ever_mature: Vec<bool>,
    #[serde(default)]
    pub(super) act_visits: Vec<u16>,
    /// Last graph tick on which each action was attempted in this slot (respects `AuthorityGate::min_gap`).
    #[serde(default)]
    pub(super) act_last_tick: Vec<u64>,
    /// Short stall cooldown per action (`4` ticks after stall, decaying `-1` per executed action).
    #[serde(default)]
    pub(super) act_stall_cd: Vec<u8>,
    #[serde(default)]
    pub(super) recent_ret_bits: Vec<(u64, usize)>,
    #[serde(default)]
    pub(super) recent_p_ret_bits: Vec<(u64, usize)>,
    #[serde(default)]
    pub(super) act_change_ema: Vec<f32>,
    #[serde(default)]
    pub(super) act_change_n: Vec<u32>,
    #[serde(default)]
    pub(super) act_moved_cnt: Vec<u32>,
    /// Per-channel action-step vs passive-step bit-flip rates `[R]` for jitter-robust
    /// separation of controllable steering channels from autonomous world channels.
    #[serde(default)]
    pub(super) act_bit_flip_ema: Vec<f32>,
    #[serde(default)]
    pub(super) pas_bit_flip_ema: Vec<f32>,
    #[serde(default)]
    pub(super) act_bit_samples: u32,
    #[serde(default)]
    pub(super) peak_max_auth: f32,
    /// Cerebellar consecutive high-confidence controllable/proprioceptive contradiction streak.
    #[serde(default)]
    pub(super) ctrl_hce_streak: u8,
    pub(super) rel_err_ema: f32,
    pub(super) last_used_tick: u64,
    pub(super) updates: u64,
    #[serde(default)]
    pub(super) sign_updates: u64,
    /// Observed pre-push contact relation prototype `[A * R]` from `self` to a pushed tool entity.
    #[serde(default)]
    pub(super) push_pose: Vec<f32>,
    #[serde(default)]
    pub(super) push_pose_n: Vec<u32>,
}

impl MotorSlot {
    pub(super) fn new(na: usize, r: usize, p: usize, seed: u64, _mode: Mode) -> Self {
        let mut s = seed.wrapping_add(0x6a09_e667_f3bc_c908);
        let w_in_act = (0..na * H_ACT * r)
            .map(|_| 2.0 * sm_unit(&mut s) - 1.0)
            .collect();
        let rel_gates = (0..r)
            .map(|_| AuthorityGate::with_window(2, 0.97, 10.0))
            .collect();
        let proprio_gates = (0..p)
            .map(|_| AuthorityGate::with_window(2, 0.97, 12.0))
            .collect();
        Self {
            w_in_act,
            w_out_rel: vec![0.0; na * r * H_ACT],
            w_out_succ: vec![0.0; na * H_ACT],
            w_lin_adv: vec![0.0; na * r],
            w_lin_sign: vec![0.0; na * r],
            w_lin_rel: vec![0.0; na * r * r],
            w_out_block: vec![0.0; na * H_ACT],
            w_proprio: vec![0.25; na * p],
            proprio_gates,
            proprio_ever_mature: vec![false; p],
            rel_gates,
            ever_mature: vec![false; r],
            act_visits: vec![0; na],
            act_last_tick: vec![0; na],
            act_stall_cd: vec![0; na],
            recent_ret_bits: Vec::new(),
            recent_p_ret_bits: Vec::new(),
            act_change_ema: vec![0.0; na],
            act_change_n: vec![0; na],
            act_moved_cnt: vec![0; na],
            act_bit_flip_ema: vec![0.0; r],
            pas_bit_flip_ema: vec![0.0; r],
            act_bit_samples: 0,
            peak_max_auth: 0.0,
            ctrl_hce_streak: 0,
            rel_err_ema: 0.0,
            last_used_tick: 0,
            updates: 0,
            sign_updates: 0,
            push_pose: vec![0.0; na * r],
            push_pose_n: vec![0; na],
        }
    }

    pub(super) fn update_push_pose(&mut self, action: usize, pe_rel: &[u8], r: usize) {
        if action >= self.push_pose_n.len() || self.push_pose.len() != self.push_pose_n.len() * r {
            return;
        }
        self.push_pose_n[action] = self.push_pose_n[action].saturating_add(1);
        let alpha = (1.0 / self.push_pose_n[action] as f32).max(0.20);
        let row = action * r;
        for (k, &b) in pe_rel.iter().enumerate().take(r) {
            self.push_pose[row + k] =
                (1.0 - alpha) * self.push_pose[row + k] + alpha * f32::from(b);
        }
    }

    /// Cosine-like overlap `[0, 1]` between binary relation `rel` and learned `push_pose[action]`.
    pub(super) fn push_pose_match(&self, rel: &[u8], action: usize, r: usize) -> f32 {
        if action >= self.push_pose_n.len()
            || self.push_pose_n[action] == 0
            || self.push_pose.len() != self.push_pose_n.len() * r
        {
            return 0.0;
        }
        let row = action * r;
        let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
        for (k, &b) in rel.iter().enumerate().take(r) {
            let x = f32::from(b);
            let y = self.push_pose[row + k];
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        if na <= 1e-6 || nb <= 1e-6 {
            0.0
        } else {
            (dot / (na * nb).sqrt()).clamp(0.0, 1.0)
        }
    }

    /// Pattern-separated DG-style encoding (`ei_balanced = true`) for crisp 1-step `H_act` transition prediction.
    pub(super) fn encode_sep(
        &self,
        rel: &[u8],
        action: usize,
        r: usize,
        mode: Mode,
        ed: bool,
    ) -> Vec<(usize, f32)> {
        let base = action * H_ACT * r;
        sparse_topk_inner(
            &self.w_in_act[base..base + H_ACT * r],
            None,
            rel,
            H_ACT,
            r,
            K_ACT,
            mode,
            true,
            ed,
        )
    }

    /// Smooth overlapping receptive-field encoding (`ei_balanced = false`) sharing `w_in_act`
    /// for cross-distance generalization in local TD(lambda) event-proximity (`S_event`, `S_signed`).
    pub(super) fn encode_val(
        &self,
        rel: &[u8],
        action: usize,
        r: usize,
        mode: Mode,
        ed: bool,
    ) -> Vec<(usize, f32)> {
        let base = action * H_ACT * r;
        sparse_topk_inner(
            &self.w_in_act[base..base + H_ACT * r],
            None,
            rel,
            H_ACT,
            r,
            K_ACT,
            mode,
            false,
            ed,
        )
    }

    /// Residual pattern-separated next-relation prediction: `clamp(pe_rel[k] + Δ_act(pe_rel, a), 0, 1)`.
    /// Starts at identity persistence (`w_out_rel = 0.0`) so unchanged bits incur zero cold-start penalty
    /// and `H_act` competes strictly on genuine action-caused bit flips against persistence/history `H_world`.
    pub(super) fn predict_rel_from(
        &self,
        act: &[(usize, f32)],
        pe_rel: &[u8],
        action: usize,
        r: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; r];
        for (k, dst) in out.iter_mut().enumerate() {
            let base = f32::from(pe_rel.get(k).copied().unwrap_or(0));
            if act.is_empty() {
                *dst = base;
            } else {
                let row = action * r * H_ACT + k * H_ACT;
                let delta: f32 = act.iter().map(|&(j, v)| self.w_out_rel[row + j] * v).sum();
                *dst = (base + delta).clamp(0.0, 1.0);
            }
        }
        out
    }

    pub(super) fn predict_rel_lin(&self, pe_rel: &[u8], action: usize, r: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; r];
        if self.w_lin_rel.len() != self.act_visits.len() * r * r {
            for k in 0..r {
                out[k] = f32::from(pe_rel.get(k).copied().unwrap_or(0));
            }
            return out;
        }
        let active: Vec<usize> = pe_rel
            .iter()
            .enumerate()
            .take(r)
            .filter_map(|(m, &b)| (b != 0).then_some(m))
            .collect();
        let inv = if active.is_empty() {
            0.0
        } else {
            1.0 / (active.len() as f32).sqrt()
        };
        let ab = action * r * r;
        for (k, dst) in out.iter_mut().enumerate() {
            let base = f32::from(pe_rel.get(k).copied().unwrap_or(0));
            let row = ab + k * r;
            let delta: f32 = active.iter().map(|&m| self.w_lin_rel[row + m]).sum::<f32>() * inv;
            *dst = (base + delta).clamp(0.0, 1.0);
        }
        out
    }

    pub(super) fn update_rel_lin(
        &mut self,
        pe_rel: &[u8],
        cur_rel: &[u8],
        action: usize,
        r: usize,
        lr: f32,
    ) {
        if self.w_lin_rel.len() != self.act_visits.len() * r * r {
            return;
        }
        let active: Vec<usize> = pe_rel
            .iter()
            .enumerate()
            .take(r)
            .filter_map(|(m, &b)| (b != 0).then_some(m))
            .collect();
        if active.is_empty() {
            return;
        }
        let inv = 1.0 / (active.len() as f32).sqrt();
        let ab = action * r * r;
        for (k, &ck) in cur_rel.iter().enumerate().take(r) {
            let base = f32::from(pe_rel[k]);
            let row = ab + k * r;
            let delta: f32 = active.iter().map(|&m| self.w_lin_rel[row + m]).sum::<f32>() * inv;
            let pred = (base + delta).clamp(0.0, 1.0);
            let step = (lr * inv) * (f32::from(ck) - pred);
            for &m in &active {
                self.w_lin_rel[row + m] = (self.w_lin_rel[row + m] + step).clamp(-1.5, 1.5);
            }
        }
    }

    pub(super) fn predict_lin(w: &[f32], rel: &[u8], action: usize, r: usize) -> f32 {
        let row = action * r;
        let (mut s, mut n) = (0.0f32, 0u32);
        for (k, &b) in rel.iter().enumerate().take(r) {
            if b != 0 {
                s += w[row + k];
                n += 1;
            }
        }
        if n == 0 {
            0.0
        } else {
            (s / (n as f32).sqrt()).clamp(-1.0, 1.0)
        }
    }

    pub(super) fn update_lin(
        w: &mut [f32],
        rel: &[u8],
        action: usize,
        na: usize,
        r: usize,
        target: f32,
        lr: f32,
    ) {
        let n: u32 = rel.iter().take(r).map(|&b| u32::from(b != 0)).sum();
        if n == 0 {
            return;
        }
        let pred = Self::predict_lin(w, rel, action, r);
        let step = (lr / (n as f32).sqrt()) * (target - pred);
        let row = action * r;
        for (k, &b) in rel.iter().enumerate().take(r) {
            if b != 0 {
                w[row + k] = (w[row + k] + step).clamp(-1.5, 1.5);
                // Exact zero-mean cross-action lateral inhibition on active feature `k`:
                // cancels out symmetric/constant background features and isolates true
                // action-selective directional cues.
                let mean_a: f32 = (0..na).map(|a| w[a * r + k]).sum::<f32>() / na.max(1) as f32;
                for a in 0..na {
                    w[a * r + k] = (w[a * r + k] - mean_a).clamp(-1.5, 1.5);
                }
            }
        }
    }

    /// Controllable-subspace-gated linear signed-advantage readout: restricts votes strictly to
    /// emergent controllable channels (`ctrl_w[k] > 0.10`), eliminating autonomous-axis noise.
    pub(super) fn predict_lin_ctrl(
        w: &[f32],
        rel: &[u8],
        ctrl_w: &[f32],
        action: usize,
        r: usize,
    ) -> f32 {
        let row = action * r;
        let (mut s, mut n2) = (0.0f32, 0.0f32);
        for (k, &b) in rel.iter().enumerate().take(r) {
            if b != 0 {
                let cw = ctrl_w.get(k).copied().unwrap_or(1.0);
                if cw > 0.10 {
                    s += w[row + k] * cw;
                    n2 += cw * cw;
                }
            }
        }
        if n2 <= 1e-4 {
            0.0
        } else {
            (s / n2.sqrt()).clamp(-1.0, 1.0)
        }
    }

    /// Joint error-driven Rescorla-Wagner LMS update for controllable-subspace signed advantage
    /// with emergent peak-preserving active-action lateral inhibition:
    /// - `(target - pred)` blocks redundant/unsigned features from stealing credit under on-policy bias;
    /// - On non-peak bits (`signed_w[k] <= 0.15`), exact zero-mean across active actions crushes
    ///   unsigned distance cues (`|dx|`) to `0` with zero negative ratchet, guaranteeing the
    ///   approaching action stays strictly `> 0` over passive `Stay (0)`;
    /// - On positive goal-peak bits (`signed_w[k] > 0.15`), positive-only inhibition preserves
    ///   simultaneous negative weights (`< 0`) across all active actions so passive `Stay (0)` wins.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn update_lin_ctrl(
        w: &mut [f32],
        rel: &[u8],
        ctrl_w: &[f32],
        signed_w: &[f32],
        active_mask: &[bool],
        action: usize,
        r: usize,
        target: f32,
        lr: f32,
    ) {
        let n2: f32 = rel
            .iter()
            .enumerate()
            .take(r)
            .filter(|&(_, &b)| b != 0)
            .map(|(k, _)| {
                let c = ctrl_w.get(k).copied().unwrap_or(1.0);
                if c > 0.10 { c * c } else { 0.0 }
            })
            .sum();
        if n2 <= 1e-4 {
            return;
        }
        let pred = Self::predict_lin_ctrl(w, rel, ctrl_w, action, r);
        let step = (lr / n2.sqrt()) * (target - pred);
        let row = action * r;
        let act_cnt = active_mask.iter().filter(|&&m| m).count();
        for (k, &b) in rel.iter().enumerate().take(r) {
            if b != 0 {
                let cw = ctrl_w.get(k).copied().unwrap_or(1.0);
                if cw > 0.10 {
                    w[row + k] = (w[row + k] + step * cw).clamp(-1.5, 1.5);
                    if act_cnt >= 2 {
                        let sum_a: f32 = active_mask
                            .iter()
                            .enumerate()
                            .filter(|&(_, &m)| m)
                            .map(|(a, _)| w[a * r + k])
                            .sum();
                        let mean_a = sum_a / act_cnt as f32;
                        let is_peak = signed_w.get(k).copied().unwrap_or(0.0) > 0.15;
                        let sub = if is_peak { mean_a.max(0.0) } else { mean_a };
                        if sub != 0.0 {
                            for (a, &m) in active_mask.iter().enumerate() {
                                if m {
                                    w[a * r + k] = (w[a * r + k] - sub).clamp(-1.5, 1.5);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    pub(super) fn predict_adv_from(
        &self,
        act: &[(usize, f32)],
        rel: &[u8],
        action: usize,
        r: usize,
    ) -> f32 {
        let hid = if act.is_empty() {
            0.0
        } else {
            let row = action * H_ACT;
            act.iter()
                .map(|&(j, v)| self.w_out_succ[row + j] * v)
                .sum::<f32>()
                .clamp(-1.0, 1.0)
        };
        let lin = Self::predict_lin(&self.w_lin_adv, rel, action, r);
        (0.50 * hid + 0.50 * lin).clamp(-1.0, 1.0)
    }

    pub(super) fn predict_sign_from(
        &self,
        _act: &[(usize, f32)],
        rel: &[u8],
        ctrl_mask: &[f32],
        action: usize,
        r: usize,
    ) -> f32 {
        Self::predict_lin_ctrl(&self.w_lin_sign, rel, ctrl_mask, action, r)
    }

    pub(super) fn predict_block_from(&self, act_sep: &[(usize, f32)], action: usize) -> f32 {
        if act_sep.is_empty() {
            return 0.0;
        }
        let row = action * H_ACT;
        act_sep
            .iter()
            .map(|&(j, v)| self.w_out_block[row + j] * v)
            .sum::<f32>()
            .clamp(0.0, 1.0)
    }

    pub(super) fn update_block_from(
        &mut self,
        act_sep: &[(usize, f32)],
        action: usize,
        target: f32,
        lr: f32,
    ) {
        if act_sep.is_empty() {
            return;
        }
        let norm = act_sep.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
        let pred = self.predict_block_from(act_sep, action);
        let step = (lr / norm) * (target - pred);
        let row = action * H_ACT;
        for &(j, v) in act_sep {
            self.w_out_block[row + j] = (self.w_out_block[row + j] + step * v).clamp(-0.2, 1.5);
        }
    }

    pub(super) fn rel_only_auth(&self) -> f32 {
        self.rel_gates
            .iter()
            .map(AuthorityGate::authority)
            .fold(0.0f32, f32::max)
    }

    pub(super) fn max_auth(&self) -> f32 {
        let rm = self.rel_only_auth();
        self.proprio_gates
            .iter()
            .map(AuthorityGate::authority)
            .fold(rm, f32::max)
    }

    pub(super) fn total_act_visits(&self) -> u32 {
        self.act_visits.iter().map(|&v| u32::from(v)).sum()
    }

    pub(super) fn mature_max_volatility(&self) -> f32 {
        let rv = self
            .rel_gates
            .iter()
            .enumerate()
            .filter(|&(k, g)| self.ever_mature[k] || g.authority() >= 0.30)
            .map(|(_, g)| g.volatility())
            .fold(0.0f32, f32::max);
        let pv = self
            .proprio_gates
            .iter()
            .enumerate()
            .filter(|&(k, g)| self.proprio_ever_mature[k] || g.authority() >= 0.30)
            .map(|(_, g)| g.volatility())
            .fold(0.0f32, f32::max);
        rv.max(pv)
    }

    pub(super) fn min_act_visits(&self) -> u16 {
        self.act_visits.iter().copied().min().unwrap_or(0)
    }

    pub(super) fn is_passive_action(&self, ai: usize) -> bool {
        if ai >= self.act_change_ema.len() || self.updates < 30 {
            return false;
        }
        let pd = self.proprio_gates.len();
        if pd > 0 && self.w_proprio.len() == self.act_change_ema.len() * pd {
            let max_p = |a: usize| {
                self.w_proprio[a * pd..(a + 1) * pd]
                    .iter()
                    .copied()
                    .fold(0.0f32, f32::max)
            };
            let best_other_p = (0..self.act_change_ema.len())
                .filter(|&a| a != ai)
                .map(&max_p)
                .fold(0.0f32, f32::max);
            if best_other_p >= 0.75 {
                let p_ai = max_p(ai);
                let n_ai = self.act_change_n[ai];
                return n_ai >= 3 && p_ai <= 0.35;
            }
        }
        if self.act_change_n.iter().any(|&c| c < 4) {
            return false;
        }
        let max_c = self.act_change_ema.iter().copied().fold(0.0f32, f32::max);
        max_c >= 0.04 && self.act_change_ema[ai] <= 0.68 * max_c
    }
}
