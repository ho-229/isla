//! Passive world baseline, state-proximity critics, and asynchronous `H_exit` trajectory
//! predictor for [`super::RelGraph`].

use super::{
    ERR_ALPHA, H_EXIT_CTX, H_VAL, H_WORLD, K_EXIT_CTX, K_VAL, K_WORLD, LR_EXIT, LR_WORLD, RelGraph,
    TrackedPrev,
};
use crate::CoreError;
use crate::authority::AuthorityGate;
use crate::ops::{brier_scaled, sparse_topk_inner, val_bin_obs};

impl RelGraph {
    #[inline]
    pub(super) fn event_rel_weights(&self) -> Vec<f32> {
        if self.vanish_events == 0 {
            return vec![0.0; usize::from(self.config.rel_dim)];
        }
        self.vanish_rel
            .iter()
            .zip(&self.bg_rel)
            .map(|(&ev, &bg)| (ev - bg).max(0.0))
            .collect()
    }

    /// Controllable-subspace weight for relation channel `k`: combines `rel_gates` authority with
    /// action-vs-passive flip causality (`act_bit_flip_ema` vs `pas_bit_flip_ema`), staying robust
    /// under sub-pixel bounding-box width jitter while cleanly zeroing uncontrollable channels (`dy`).
    #[inline]
    pub(super) fn ctrl_weight(&self, k: usize) -> f32 {
        let slot = &self.slots[self.active_slot];
        if slot.act_bit_samples >= 20
            && slot.act_bit_flip_ema.len() == usize::from(self.config.rel_dim)
        {
            let max_af = slot.act_bit_flip_ema.iter().copied().fold(0.0f32, f32::max);
            if max_af >= 0.04 {
                let af = slot.act_bit_flip_ema[k];
                let pf = slot.pas_bit_flip_ema.get(k).copied().unwrap_or(0.0);
                let g_auth = slot.rel_gates.get(k).map_or(0.0, AuthorityGate::authority);
                let ratio = af / (af + pf + 0.001);
                let rel_act = (af / (0.18 * max_af)).clamp(0.0, 1.0);
                // Smooth causal dominance gate: isolates pure controllable channels (`ratio >= 0.44`)
                // while suppressing both autonomous (`ratio ~ 0`) and passively-coupled mixed channels
                // (e.g. L1 distance rings whose flips are dominated by autonomous falling motion).
                let dom = ((ratio - 0.32) / 0.12).clamp(0.0, 1.0);
                let base = (g_auth / 0.25).clamp(0.0, 1.0).max(rel_act);
                return dom * base;
            }
        }
        if slot.rel_gates.iter().any(|g| g.authority() >= 0.45) {
            if let Some(g) = slot.rel_gates.get(k) {
                let a = (g.authority() / 0.25).clamp(0.0, 1.0);
                let w = if g.wins >= 1 && g.wins > g.losses {
                    0.85
                } else {
                    0.0
                };
                a.max(w)
            } else {
                0.0
            }
        } else {
            1.0
        }
    }

    #[inline]
    pub(super) fn signed_rel_weights(&self) -> Vec<f32> {
        if self.pos_events == 0 || self.neg_events == 0 {
            return vec![0.0; usize::from(self.config.rel_dim)];
        }
        self.pos_rel
            .iter()
            .zip(&self.neg_rel)
            .enumerate()
            .map(|(k, (&p, &n))| self.ctrl_weight(k) * (p - n).clamp(-1.0, 1.0))
            .collect()
    }

    pub(super) fn event_score(&self, rel: &[u8]) -> f32 {
        let w = self.event_rel_weights();
        let (mut num, mut den) = (0.0f32, 0.0f32);
        for (&wk, &b) in w.iter().zip(rel) {
            if wk > 0.10 {
                den += wk;
                if b != 0 {
                    num += wk;
                }
            }
        }
        if den <= 1e-4 {
            0.0
        } else {
            (num / den).clamp(0.0, 1.0)
        }
    }

    /// True if `rel` satisfies every near-universal rare contact bit (`vanish_rel[k] >= 0.85`,
    /// `bg_rel[k] < 0.15`, and `w[k] >= 0.88 * max_w`) once `bg_rel` has warmed up (`tick >= 60`).
    /// Prevents distant partial-sign matches from spoofing true contact without ever rejecting
    /// orthogonal wall collisions on common axis bits during early cold start.
    pub(super) fn has_contact_peak_bits(&self, rel: &[u8]) -> bool {
        if self.vanish_events == 0 {
            return false;
        }
        let w = self.event_rel_weights();
        let max_w = w.iter().copied().fold(0.0f32, f32::max);
        if max_w < 0.30 {
            return true;
        }
        let thr = 0.88 * max_w;
        for (k, (&wk, (&vr, &bg))) in w
            .iter()
            .zip(self.vanish_rel.iter().zip(&self.bg_rel))
            .enumerate()
        {
            if vr >= 0.85 && bg < 0.20 && wk >= thr && rel.get(k).copied().unwrap_or(0) == 0 {
                return false;
            }
        }
        true
    }

    /// Maximum contact lift `(vanish_rel[k] - bg_rel[k])` among rare universal contact bits
    /// (`vanish_rel[k] >= 0.85`, `bg_rel[k] < 0.25`) activated by `rel` (`0.0` if none).
    /// Enables orthogonal 1-step wall blocking even when early pickups occurred along one axis.
    pub(super) fn rare_contact_lift(&self, rel: &[u8]) -> f32 {
        if self.vanish_events == 0 {
            return 0.0;
        }
        let mut best = 0.0f32;
        for (k, (&vr, &bg)) in self.vanish_rel.iter().zip(&self.bg_rel).enumerate() {
            if vr >= 0.85 && bg < 0.25 && rel.get(k).copied().unwrap_or(0) != 0 {
                let lift = (vr - bg).max(0.0);
                if lift > best {
                    best = lift;
                }
            }
        }
        best
    }

    pub(super) fn signed_event_score(&self, rel: &[u8]) -> f32 {
        let w = self.signed_rel_weights();
        let (mut num, mut den) = (0.0f32, 0.0f32);
        for (&wk, &b) in w.iter().zip(rel) {
            if wk.abs() > 0.18 {
                den += wk.abs();
                if b != 0 {
                    num += wk;
                }
            }
        }
        if den <= 1e-4 {
            0.0
        } else {
            (num / den).clamp(-1.0, 1.0)
        }
    }

    /// Emergent impact-horizon score on uncontrollable/autonomous channels shared by BOTH positive
    /// and negative utility events (`(1 - 0.85 * ctrl_w) * (0.5 * (pos_rel + neg_rel) - bg_rel)`):
    /// identifies when an autonomous target reaches the interaction boundary independent of alignment.
    pub(super) fn impact_horizon_score(&self, rel: &[u8]) -> f32 {
        if self.pos_events == 0 || self.neg_events == 0 {
            return 0.0;
        }
        let (mut num, mut den) = (0.0f32, 0.0f32);
        for (k, &b) in rel
            .iter()
            .enumerate()
            .take(usize::from(self.config.rel_dim))
        {
            let raw = (0.5 * (self.pos_rel[k] + self.neg_rel[k]) - self.bg_rel[k]).max(0.0);
            if raw > 0.18 {
                let wk = raw * (1.0 - 0.85 * self.ctrl_weight(k));
                den += wk;
                if b != 0 {
                    num += wk;
                }
            }
        }
        if den <= 1e-4 {
            0.0
        } else {
            (num / den).clamp(0.0, 1.0)
        }
    }

    pub(super) fn encode_v(&self, rel: &[u8]) -> Vec<(usize, f32)> {
        let r = usize::from(self.config.rel_dim);
        sparse_topk_inner(
            &self.w_in_v,
            None,
            rel,
            H_VAL,
            r,
            K_VAL,
            self.config.mode,
            false,
            self.config.use_event_driven,
        )
    }

    pub(super) fn predict_v_from(&self, act: &[(usize, f32)]) -> f32 {
        if act.is_empty() {
            return 0.0;
        }
        act.iter()
            .map(|&(j, v)| self.w_out_v[j] * v)
            .sum::<f32>()
            .clamp(0.0, 1.0)
    }

    pub(super) fn predict_v(&self, rel: &[u8]) -> f32 {
        let act = self.encode_v(rel);
        self.predict_v_from(&act)
    }

    /// Additive controllable-subspace signed alignment critic `V_signed(rel) = clamp(Σ cw_k * w_k, -1, 1)`.
    /// Using an additive LMS dot product (rather than dividing by variable active-bit count) eliminates
    /// Simpson's paradox between `dx == 0` (2 active bits) and `dx == ±1` (3 active bits).
    pub(super) fn predict_vs_lin(&self, rel: &[u8]) -> f32 {
        let r = usize::from(self.config.rel_dim);
        let mut s = 0.0f32;
        for (k, &b) in rel.iter().enumerate().take(r) {
            if b != 0 {
                let cw = self.ctrl_weight(k);
                if cw > 0.05 {
                    s += cw * self.w_lin_vs[k];
                }
            }
        }
        s.clamp(-1.0, 1.0)
    }

    pub(super) fn predict_vs_probs(&self, probs: &[f32]) -> f32 {
        let r = usize::from(self.config.rel_dim);
        let mut s = 0.0f32;
        for (k, &p) in probs.iter().enumerate().take(r) {
            let cw = self.ctrl_weight(k);
            if cw > 0.05 {
                s += cw * p * self.w_lin_vs[k];
            }
        }
        s.clamp(-1.0, 1.0)
    }

    pub(super) fn predict_vs(&self, rel: &[u8]) -> f32 {
        self.predict_vs_lin(rel)
    }

    pub(super) fn world_input(prev_rel: &[u8], rel: &[u8], has_prev_rel: bool) -> Vec<u8> {
        let r = rel.len();
        let mut x = vec![0u8; 2 * r];
        if has_prev_rel {
            x[..r].copy_from_slice(prev_rel);
        }
        x[r..].copy_from_slice(rel);
        x
    }

    pub(super) fn predict_world(
        &self,
        prev_rel: &[u8],
        rel: &[u8],
        has_prev_rel: bool,
    ) -> (Vec<f32>, Vec<f32>, Vec<(usize, f32)>) {
        let r = usize::from(self.config.rel_dim);
        let x = Self::world_input(prev_rel, rel, has_prev_rel);
        let act = sparse_topk_inner(
            &self.w_in_world,
            None,
            &x,
            H_WORLD,
            2 * r,
            K_WORLD,
            self.config.mode,
            true,
            self.config.use_event_driven,
        );
        let mut p_hist = vec![0.0f32; r];
        let mut p_best = vec![0.0f32; r];
        for k in 0..r {
            let row = k * H_WORLD;
            let ph = if act.is_empty() {
                self.world_base_p[k]
            } else {
                act.iter()
                    .map(|&(j, v)| self.w_out_world[row + j] * v)
                    .sum::<f32>()
                    .clamp(0.0, 1.0)
            };
            p_hist[k] = ph;
            let pe = f32::from(rel[k]);
            let (eh, eb, ep) = (
                self.world_ew_hist[k],
                self.world_ew_base[k],
                self.world_ew_pers.get(k).copied().unwrap_or(0.25),
            );
            p_best[k] = if ep <= eh && ep <= eb {
                pe
            } else if eh <= eb {
                ph
            } else {
                self.world_base_p[k]
            };
        }
        (p_best, p_hist, act)
    }

    #[inline]
    pub(super) fn bit_diff_masks(old: &[u8], new: &[u8], r: usize) -> (u64, u64) {
        let (mut off, mut on) = (0u64, 0u64);
        for k in 0..r.min(64) {
            if old[k] == 1 && new[k] == 0 {
                off |= 1u64 << k;
            } else if old[k] == 0 && new[k] == 1 {
                on |= 1u64 << k;
            }
        }
        (off, on)
    }

    /// Bit-exact event-driven / dense NMDA 2-synapse exit encoding `(m_exit ∧ bwd_src)`.
    /// Each exiting bit `m` normalizes its own active `(m, b)` coincidences by `1 / count_m`
    /// so single-axis asynchronous exits (Pong) and multi-axis synchronous exits (`RG6b`)
    /// superpose additively without magnitude dilution.
    pub(super) fn encode_exit(
        &self,
        off_mask: u64,
        bwd_masks: &[u64],
    ) -> (Vec<(usize, f32)>, Vec<usize>) {
        let r = usize::from(self.config.rel_dim);
        let mut act: Vec<(usize, f32)> = Vec::with_capacity(16);
        let mut m_list: Vec<usize> = Vec::with_capacity(8);
        if self.config.use_event_driven {
            let mut mm = off_mask;
            while mm != 0 {
                let m = mm.trailing_zeros() as usize;
                mm &= mm - 1;
                if m >= r {
                    break;
                }
                let bm = bwd_masks.get(m).copied().unwrap_or(0);
                if bm == 0 {
                    continue;
                }
                let (lo, hi) = (self.exit_m_off[m], self.exit_m_off[m + 1]);
                let start = act.len();
                for (h, &[_, b]) in self.exit_synapses[lo..hi].iter().enumerate() {
                    if (bm >> usize::from(b)) & 1 != 0 {
                        act.push((lo + h, 1.0));
                    }
                }
                let cnt = act.len() - start;
                if cnt > 0 {
                    let inv = 1.0 / cnt as f32;
                    for item in &mut act[start..] {
                        item.1 = inv;
                    }
                    m_list.push(m);
                }
            }
        } else {
            let mut cnt_m = [0u32; 64];
            for &[m_u, b_u] in &self.exit_synapses {
                let (m, b) = (usize::from(m_u), usize::from(b_u));
                if ((off_mask >> m) & 1 != 0)
                    && ((bwd_masks.get(m).copied().unwrap_or(0) >> b) & 1 != 0)
                {
                    cnt_m[m] += 1;
                }
            }
            for (h, &[m_u, b_u]) in self.exit_synapses.iter().enumerate() {
                let (m, b) = (usize::from(m_u), usize::from(b_u));
                if ((off_mask >> m) & 1 != 0)
                    && ((bwd_masks.get(m).copied().unwrap_or(0) >> b) & 1 != 0)
                {
                    act.push((h, 1.0 / cnt_m[m] as f32));
                }
            }
            for (m, &c) in cnt_m.iter().enumerate().take(r) {
                if c > 0 {
                    m_list.push(m);
                }
            }
        }
        (act, m_list)
    }

    /// Compact apical-context encoding over `[r_cur || valid_off_bits || bwd_union]` (bit-exact ED parity).
    /// Masks `off_mask` strictly to bits `m` that carry `bwd_masks[m] != 0` so training and read-only
    /// asynchronous rollout receive identical input distributions (zero train/rollout mismatch!).
    pub(super) fn encode_exit_ctx(
        &self,
        r_cur: &[u8],
        off_mask: u64,
        bwd_masks: &[u64],
    ) -> Vec<(usize, f32)> {
        let r = usize::from(self.config.rel_dim);
        if self.w_in_exit_ctx.len() != H_EXIT_CTX * 3 * r {
            return Vec::new();
        }
        let mut valid_off = 0u64;
        let mut bwd_union = 0u64;
        let mut mm = off_mask;
        while mm != 0 {
            let m = mm.trailing_zeros() as usize;
            mm &= mm - 1;
            if m < r {
                let bm = bwd_masks.get(m).copied().unwrap_or(0);
                if bm != 0 {
                    valid_off |= 1u64 << m;
                    bwd_union |= bm;
                }
            }
        }
        if valid_off == 0 || bwd_union == 0 {
            return Vec::new();
        }
        let mut x = vec![0u8; 3 * r];
        x[..r].copy_from_slice(&r_cur[..r]);
        for k in 0..r.min(64) {
            if (valid_off >> k) & 1 != 0 {
                x[r + k] = 1;
            }
            if (bwd_union >> k) & 1 != 0 {
                x[2 * r + k] = 1;
            }
        }
        sparse_topk_inner(
            &self.w_in_exit_ctx,
            None,
            &x,
            H_EXIT_CTX,
            3 * r,
            K_EXIT_CTX,
            self.config.mode,
            true,
            self.config.use_event_driven,
        )
    }

    /// Predict next relation probabilities `p_exit` combining zero-shot pair chains `(m_exit ∧ bwd_src)`
    /// with apical cross-axis context gating `(r_cur || off_bits || bwd_union)`.
    pub(super) fn predict_exit(
        &self,
        r_cur: &[u8],
        off_mask: u64,
        bwd_masks: &[u64],
    ) -> (Vec<f32>, Vec<(usize, f32)>, Vec<(usize, f32)>, Vec<usize>) {
        let r = usize::from(self.config.rel_dim);
        let h_exit = self.exit_synapses.len();
        let (act, m_list) = self.encode_exit(off_mask, bwd_masks);
        let act_ctx = if act.is_empty() {
            Vec::new()
        } else {
            self.encode_exit_ctx(r_cur, off_mask, bwd_masks)
        };
        let has_ctx = !act_ctx.is_empty() && self.w_out_exit_ctx.len() == r * H_EXIT_CTX;
        let mut p_exit = vec![0.0f32; r];
        for (k, dst) in p_exit.iter_mut().enumerate() {
            let base = f32::from(r_cur[k]);
            let de: f32 = if act.is_empty() {
                0.0
            } else {
                let hrow = k * h_exit;
                act.iter()
                    .map(|&(j, v)| self.w_exit_delta[hrow + j] * v)
                    .sum()
            };
            let dc: f32 = if has_ctx {
                let crow = k * H_EXIT_CTX;
                act_ctx
                    .iter()
                    .map(|&(j, v)| self.w_out_exit_ctx[crow + j] * v)
                    .sum()
            } else {
                0.0
            };
            *dst = (base + de + dc).clamp(0.0, 1.0);
        }
        (p_exit, act, act_ctx, m_list)
    }

    /// Predict which bit(s) would turn ON if single bit `m` exited with entry bitmask `bm`
    /// (uses max-over-predecessor Tier-1 pair weights to avoid dilution when `bm` spans multiple axes).
    pub(super) fn predict_exit_single_on_mask(&self, r_cur: &[u8], m: usize, bm: u64) -> u64 {
        let r = usize::from(self.config.rel_dim);
        if m >= r || bm == 0 {
            return 0;
        }
        let h_exit = self.exit_synapses.len();
        let (lo, hi) = (self.exit_m_off[m], self.exit_m_off[m + 1]);
        let mut on_m = 0u64;
        for k in 0..r.min(64) {
            if k == m || r_cur.get(k).copied().unwrap_or(0) != 0 {
                continue;
            }
            let hrow = k * h_exit;
            let mut mx = 0.0f32;
            for (h, &[_, b]) in self.exit_synapses[lo..hi].iter().enumerate() {
                if ((bm >> usize::from(b)) & 1 != 0) && self.w_exit_delta[hrow + lo + h] > mx {
                    mx = self.w_exit_delta[hrow + lo + h];
                }
            }
            if mx >= 0.25 {
                on_m |= 1u64 << k;
            }
        }
        on_m
    }

    pub(super) fn update_exit(
        &mut self,
        pe_rel: &[u8],
        y: &[u8],
        off_mask: u64,
        bwd_masks: &[u64],
    ) {
        let r = usize::from(self.config.rel_dim);
        let h_exit = self.exit_synapses.len();
        let (p_exit, act, act_ctx, m_list) = self.predict_exit(pe_rel, off_mask, bwd_masks);
        if act.is_empty() || m_list.is_empty() {
            return;
        }

        // Evaluate `H_exit(m, bwd, r_cur)` strictly on non-exiting channels that turned ON or were predicted
        // to flip, competing against persistence / marginal base-rate baseline `min(ep, eb)`.
        let (mut ee_sum, mut ea_sum, mut mse_sum, mut conf_sum, mut n_cmp, mut any_delta) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0u32, false);
        for (k, &yk_b) in y.iter().enumerate().take(r) {
            if k < 64 && ((off_mask >> k) & 1 != 0) {
                continue;
            }
            let pk = f32::from(pe_rel[k]);
            let d_mag = (p_exit[k] - pk).abs();
            if d_mag > 0.05 {
                any_delta = true;
            }
            if yk_b == pe_rel[k] && d_mag <= 0.25 {
                continue;
            }
            let yk = f32::from(yk_b);
            let ee = brier_scaled(p_exit[k], yk);
            let ep = brier_scaled(pk, yk);
            let eb = brier_scaled(self.world_base_p[k], yk);
            ee_sum += ee;
            ea_sum += ep.min(eb);
            mse_sum += (p_exit[k] - yk).powi(2);
            conf_sum += d_mag.min(1.0) * (2.0 * p_exit[k] - 1.0).abs();
            n_cmp += 1;
        }
        if n_cmp > 0 && any_delta {
            let inv = 1.0 / n_cmp as f32;
            let (ee, ea, mse, conf) = (ee_sum * inv, ea_sum * inv, mse_sum * inv, conf_sum * inv);
            let wrong_exit = ee > ea + 0.05;
            for &m in &m_list {
                self.world_gates[m].observe(
                    self.tick,
                    ee,
                    ea,
                    conf,
                    wrong_exit,
                    Some(f64::from(mse)),
                );
            }
        }
        let has_ctx = !act_ctx.is_empty() && self.w_out_exit_ctx.len() == r * H_EXIT_CTX;
        let norm_e = act.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
        let norm_c = if has_ctx {
            act_ctx.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6)
        } else {
            1.0
        };
        let lr_e = if has_ctx { 0.44 } else { LR_EXIT };
        let lr_c = 0.44f32;
        for (k, &yk_b) in y.iter().enumerate().take(r) {
            let err = f32::from(yk_b) - p_exit[k];
            let sw_e = (lr_e / norm_e) * err;
            let hrow = k * h_exit;
            for &(j, v) in &act {
                self.w_exit_delta[hrow + j] =
                    (self.w_exit_delta[hrow + j] * 0.998 + sw_e * v).clamp(-2.0, 2.0);
            }
            if has_ctx {
                let sw_c = (lr_c / norm_c) * err;
                let crow = k * H_EXIT_CTX;
                for &(j, v) in &act_ctx {
                    self.w_out_exit_ctx[crow + j] =
                        (self.w_out_exit_ctx[crow + j] * 0.998 + sw_c * v).clamp(-2.0, 2.0);
                }
            }
        }
    }

    /// Advance per-entity asynchronous subchannel momentum & dwell intervals:
    /// - On passive transitions: record `bwd_mask`, measure/inherit `chain_dwell`, advance `passive_clk`;
    /// - On own-body moves (efference copy): preserve unchanged channels intact and transport active
    ///   momentum along learned `H_exit` topology without polluting `H_exit` weights.
    pub(super) fn advance_entity_async(
        &self,
        old: &TrackedPrev,
        cur_rel: &[u8],
        passive_step: bool,
        jumped: bool,
    ) -> (u32, Vec<u64>, Vec<u64>, Vec<u32>, Vec<f32>) {
        let r = usize::from(self.config.rel_dim);
        if jumped {
            return (
                old.passive_clk,
                vec![0; r],
                vec![0; r],
                vec![old.passive_clk; r],
                vec![0.0; r],
            );
        }
        let mut pclk = old.passive_clk;
        let mut bwd = if old.bwd_mask.len() == r {
            old.bwd_mask.clone()
        } else {
            vec![0; r]
        };
        let mut fwd = if old.fwd_hint.len() == r {
            old.fwd_hint.clone()
        } else {
            vec![0; r]
        };
        let mut onset = if old.onset_pclk.len() == r {
            old.onset_pclk.clone()
        } else {
            vec![pclk; r]
        };
        let mut dwell = if old.chain_dwell.len() == r {
            old.chain_dwell.clone()
        } else {
            vec![0.0; r]
        };

        let (off_m, on_m) = Self::bit_diff_masks(&old.rel, cur_rel, r);
        if off_m == 0 && on_m == 0 {
            return (pclk, bwd, fwd, onset, dwell);
        }
        if passive_step {
            pclk = pclk.saturating_add(1);
            // Compute average measured/inherited dwell across exiting bits in this passive event.
            let (mut d_sum, mut d_cnt) = (0.0f32, 0u32);
            let mut mm = off_m;
            while mm != 0 {
                let m = mm.trailing_zeros() as usize;
                mm &= mm - 1;
                if m < r {
                    if old.bwd_mask.get(m).copied().unwrap_or(0) != 0
                        || old.fwd_hint.get(m).copied().unwrap_or(0) != 0
                    {
                        let dt = pclk
                            .saturating_sub(old.onset_pclk.get(m).copied().unwrap_or(pclk))
                            .clamp(1, 16) as f32;
                        let prev_d = old.chain_dwell.get(m).copied().unwrap_or(0.0);
                        let est = if prev_d >= 1.0 {
                            0.55 * prev_d + 0.45 * dt
                        } else {
                            dt
                        };
                        d_sum += est;
                        d_cnt += 1;
                    }
                    bwd[m] = 0;
                    fwd[m] = 0;
                }
            }
            let inh_d = if d_cnt > 0 {
                (d_sum / d_cnt as f32).clamp(1.0, 16.0)
            } else {
                0.0
            };
            let mut nn = on_m;
            while nn != 0 {
                let k = nn.trailing_zeros() as usize;
                nn &= nn - 1;
                if k < r {
                    bwd[k] = off_m;
                    fwd[k] = 0;
                    onset[k] = pclk;
                    if inh_d >= 1.0 {
                        dwell[k] = inh_d;
                    }
                }
            }
        } else {
            // Own-body action (efference copy): unchanged bits keep their momentum & dwell intact;
            // shifted bits transport passive momentum along `H_exit` topology!
            let mut mm = off_m;
            while mm != 0 {
                let m = mm.trailing_zeros() as usize;
                mm &= mm - 1;
                if m >= r {
                    break;
                }
                let old_bm = old.bwd_mask.get(m).copied().unwrap_or(0);
                let old_fh = old.fwd_hint.get(m).copied().unwrap_or(0);
                let old_on = old.onset_pclk.get(m).copied().unwrap_or(pclk);
                let old_dw = old.chain_dwell.get(m).copied().unwrap_or(0.0);
                bwd[m] = 0;
                fwd[m] = 0;
                if old_bm == 0 && old_fh == 0 {
                    continue;
                }
                let pred_fwd = if old_fh != 0 {
                    old_fh
                } else {
                    self.predict_exit_single_on_mask(&old.rel, m, old_bm)
                };
                let fwd_hit = on_m & pred_fwd;
                let bwd_hit = on_m & old_bm;
                if fwd_hit != 0 {
                    let mut hh = fwd_hit;
                    while hh != 0 {
                        let k = hh.trailing_zeros() as usize;
                        hh &= hh - 1;
                        if k < r {
                            bwd[k] |= 1u64 << m;
                            fwd[k] = 0;
                            onset[k] = old_on;
                            if old_dw >= 1.0 {
                                dwell[k] = old_dw;
                            }
                        }
                    }
                } else if bwd_hit != 0 {
                    let mut hh = bwd_hit;
                    while hh != 0 {
                        let k = hh.trailing_zeros() as usize;
                        hh &= hh - 1;
                        if k < r {
                            fwd[k] |= 1u64 << m;
                            bwd[k] = 0;
                            onset[k] = old_on;
                            if old_dw >= 1.0 {
                                dwell[k] = old_dw;
                            }
                        }
                    }
                } else if old_fh != 0 {
                    // Consecutive chase step: check if any `k in on_m` is the learned predecessor of `m -> old_fh`.
                    let mut hh = on_m;
                    while hh != 0 {
                        let k = hh.trailing_zeros() as usize;
                        hh &= hh - 1;
                        if k < r
                            && (self.predict_exit_single_on_mask(&old.rel, m, 1u64 << k) & old_fh)
                                != 0
                        {
                            fwd[k] |= 1u64 << m;
                            bwd[k] = 0;
                            onset[k] = old_on;
                            if old_dw >= 1.0 {
                                dwell[k] = old_dw;
                            }
                        }
                    }
                }
            }
        }
        (pclk, bwd, fwd, onset, dwell)
    }

    /// Strictly read-only asynchronous event-queue passive trajectory rollout `r_t -> r_{t+H}^{world}`
    /// using learned `H_exit` (subsumes synchronous diagonal motion `τ_x == τ_y == 1` AND asynchronous
    /// single-axis continuous-pixel trajectories such as physical Pong!).
    pub fn query_world_rollout(
        &self,
        entity_id: u32,
        rel: &[u8],
        steps: usize,
    ) -> Result<Option<(Vec<u8>, f32)>, CoreError> {
        let r = usize::from(self.config.rel_dim);
        val_bin_obs(rel, r)?;
        if !self.config.use_world_rollout || steps == 0 || self.world_max_auth() < 0.45 {
            return Ok(None);
        }
        let Some(prev) = self.prev_entities.iter().find(|p| p.id == entity_id) else {
            return Ok(None);
        };
        let mut r_cur = rel.to_vec();
        let mut bwd = if prev.bwd_mask.len() == r {
            prev.bwd_mask.clone()
        } else {
            vec![0; r]
        };
        let mut fwd = if prev.fwd_hint.len() == r {
            prev.fwd_hint.clone()
        } else {
            vec![0; r]
        };
        let mut onset: Vec<f32> = if prev.onset_pclk.len() == r {
            prev.onset_pclk.iter().map(|&t| t as f32).collect()
        } else {
            vec![prev.passive_clk as f32; r]
        };
        let mut dwell = if prev.chain_dwell.len() == r {
            prev.chain_dwell.clone()
        } else {
            vec![0.0; r]
        };
        let mut t_sim = prev.passive_clk as f32;
        let default_dwell = {
            let (mut s, mut c) = (0.0f32, 0u32);
            for &d in &dwell {
                if d >= 1.0 {
                    s += d;
                    c += 1;
                }
            }
            if c > 0 {
                (s / c as f32).clamp(1.0, 12.0)
            } else {
                1.5
            }
        };

        let mut min_conf = 1.0f32;
        let mut rolled = 0usize;
        let mut hit_horizon = self.has_signed_mode() && self.impact_horizon_score(&r_cur) >= 0.45;
        for _ in 0..steps.min(8) {
            let mut t_min = f32::INFINITY;
            let mut t_fire = vec![f32::INFINITY; r];
            for m in 0..r.min(64) {
                if r_cur[m] == 0 {
                    continue;
                }
                if bwd[m] == 0 && fwd[m] == 0 {
                    continue;
                }
                if self.world_gates[m].authority() < 0.30 {
                    continue;
                }
                let dm = if dwell[m] >= 1.0 {
                    dwell[m]
                } else {
                    default_dwell
                };
                let tf = (onset[m] + dm).max(t_sim + 1.0);
                t_fire[m] = tf;
                if tf < t_min {
                    t_min = tf;
                }
            }
            if !t_min.is_finite() {
                break;
            }

            let mut fire_bwd_mask = 0u64;
            let mut fire_fwd_list: Vec<usize> = Vec::new();
            let (mut d_sum, mut d_cnt) = (0.0f32, 0u32);
            for m in 0..r.min(64) {
                if t_fire[m] <= t_min + 0.55 {
                    let dm = if dwell[m] >= 1.0 {
                        dwell[m]
                    } else {
                        default_dwell
                    };
                    d_sum += dm;
                    d_cnt += 1;
                    if bwd[m] != 0 {
                        fire_bwd_mask |= 1u64 << m;
                    } else if fwd[m] != 0 {
                        fire_fwd_list.push(m);
                    }
                }
            }
            if fire_bwd_mask == 0 && fire_fwd_list.is_empty() {
                break;
            }

            let mut p_next: Vec<f32> = if fire_bwd_mask != 0 {
                self.predict_exit(&r_cur, fire_bwd_mask, &bwd).0
            } else {
                r_cur.iter().map(|&b| f32::from(b)).collect()
            };
            for &m in &fire_fwd_list {
                p_next[m] = 0.0;
                let mut fh = fwd[m];
                while fh != 0 {
                    let k = fh.trailing_zeros() as usize;
                    fh &= fh - 1;
                    if k < r {
                        p_next[k] = 1.0;
                    }
                }
            }

            let r_next: Vec<u8> = p_next.iter().map(|&p| u8::from(p >= 0.5)).collect();
            let active_next = r_next.iter().filter(|&&b| b != 0).count();
            let hamming = r_next.iter().zip(&r_cur).filter(|&(&a, &b)| a != b).count();
            if r_next == r_cur || active_next < 2 || hamming > 10 {
                break;
            }

            let (mut ch_conf, mut ch_n) = (0.0f32, 0u32);
            for k in 0..r {
                if r_next[k] != r_cur[k] {
                    ch_conf += (2.0 * p_next[k] - 1.0).abs();
                    ch_n += 1;
                }
            }
            let step_conf = if ch_n == 0 {
                0.0
            } else {
                ch_conf / ch_n as f32
            };
            if step_conf < 0.35 {
                break;
            }
            min_conf = min_conf.min(step_conf);

            let (off_sim, on_sim) = Self::bit_diff_masks(&r_cur, &r_next, r);
            let avg_d = if d_cnt > 0 {
                (d_sum / d_cnt as f32).clamp(1.0, 16.0)
            } else {
                default_dwell
            };
            let mut mm = off_sim;
            while mm != 0 {
                let m = mm.trailing_zeros() as usize;
                mm &= mm - 1;
                if m < r {
                    bwd[m] = 0;
                    fwd[m] = 0;
                }
            }
            let mut nn = on_sim;
            while nn != 0 {
                let k = nn.trailing_zeros() as usize;
                nn &= nn - 1;
                if k < r {
                    bwd[k] = off_sim;
                    fwd[k] = 0;
                    onset[k] = t_min;
                    dwell[k] = avg_d;
                }
            }
            t_sim = t_min;
            r_cur = r_next;
            rolled += 1;
            if hit_horizon || self.event_score(&r_cur) >= 0.55 {
                break;
            }
            if self.has_signed_mode() && self.impact_horizon_score(&r_cur) >= 0.45 {
                hit_horizon = true;
            }
        }
        if rolled == 0 || r_cur == rel {
            Ok(None)
        } else {
            Ok(Some((r_cur, min_conf)))
        }
    }

    pub(super) fn update_world(
        &mut self,
        pe_rel: &[u8],
        y: &[u8],
        p_hist: &[f32],
        act: &[(usize, f32)],
    ) {
        let r = usize::from(self.config.rel_dim);
        if self.world_ew_pers.len() != r {
            self.world_ew_pers = vec![0.15; r];
        }
        let norm = act.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
        for (k, &yk_b) in y.iter().enumerate().take(r) {
            let yk = f32::from(yk_b);
            let pk = f32::from(pe_rel.get(k).copied().unwrap_or(0));
            self.world_ew_hist[k] =
                (1.0 - ERR_ALPHA) * self.world_ew_hist[k] + ERR_ALPHA * (p_hist[k] - yk).powi(2);
            self.world_ew_base[k] = (1.0 - ERR_ALPHA) * self.world_ew_base[k]
                + ERR_ALPHA * (self.world_base_p[k] - yk).powi(2);
            self.world_ew_pers[k] =
                (1.0 - ERR_ALPHA) * self.world_ew_pers[k] + ERR_ALPHA * (pk - yk).powi(2);
            self.world_base_p[k] = (1.0 - 0.05) * self.world_base_p[k] + 0.05 * yk;
            if !act.is_empty() {
                let sw = (LR_WORLD / norm) * (yk - p_hist[k]);
                let row = k * H_WORLD;
                for &(j, v) in act {
                    self.w_out_world[row + j] =
                        (self.w_out_world[row + j] + sw * v).clamp(-0.5, 1.5);
                }
            }
        }
    }
}
