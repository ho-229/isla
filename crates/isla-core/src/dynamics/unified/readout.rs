//! Single-owner reward action-function readout (`RewardReadout`).
//!
//! Architectural invariant: ONLY this module knows how reward action functions are parameterized
//! internally (`PerAction` vs. orthogonalized binary `b(x) + u * d(x)`). All external modules
//! (`org_shadow`, `dormant`, `evo`, `RolloutView`, `ArbiterTicket`, `unified/mod.rs`) interact
//! exclusively through physical action functions `r_a(phi)`, fixed origins `kappa_a = r_a(0)`,
//! per-action empirical second-moment perturbation audits, unified proposal deployment plans,
//! and explicit counterfactual identifiability evidence (`CausalEvidence`).

use serde::{Deserialize, Serialize};

use super::super::unified_nom::lookup_state;
use super::super::unified_stats::{ActionEffectMode, LinRls};

/// Validated binary behavior-policy information for a single transition.
#[derive(Clone, Copy, Debug)]
pub(super) struct ValidatedPolicy {
    /// Propensity-centered action score `u_tilde = u - (p1 - p0) = u * omega`.
    pub(super) u_tilde: f64,
    /// Overlap-weighted propensity weight `omega = 2 * (1 - p_act) = u * u_tilde in [0, 2]`.
    /// Satisfies exact orthogonality `E[omega * u | phi] = 0`, exact unbiasedness
    /// `E[omega * u^2 | phi] = 4 * p0 * p1 = overlap_w`, and unconditional 1-step RLS
    /// contraction gain `g_d = (omega * q_d) / (lam^omega + omega * q_d) in [0, 1)`.
    pub(super) omega: f64,
    /// Strictly bounded counterfactual overlap weight `4 * p0 * p1 in [0, 1]`.
    pub(super) overlap_w: f64,
}

/// Strictly validate binary behavior policy probabilities `[p0, p1]`.
/// Rejects `None`, wrong length, non-finite/negative entries, sum != 1, or `p[act] <= 0`
/// (NEVER silently treats missing or invalid `[0, 0]` as uniform `[0.5, 0.5]`).
pub(super) fn validate_binary_policy(act: usize, probs: Option<&[f64]>) -> Option<ValidatedPolicy> {
    if act >= 2 {
        return None;
    }
    let ps = probs?;
    if ps.len() != 2 {
        return None;
    }
    let (p0_raw, p1_raw) = (ps[0], ps[1]);
    if !p0_raw.is_finite() || !p1_raw.is_finite() || p0_raw < 0.0 || p1_raw < 0.0 {
        return None;
    }
    let sum = p0_raw + p1_raw;
    if (sum - 1.0).abs() > 1e-6 || !sum.is_finite() || sum <= 0.0 {
        return None;
    }
    let p0 = (p0_raw / sum).clamp(0.0, 1.0);
    let p1 = (p1_raw / sum).clamp(0.0, 1.0);
    let p_act = if act == 0 { p0 } else { p1 };
    if p_act <= 0.0 {
        return None;
    }
    let u = if act == 1 { 1.0 } else { -1.0 };
    let omega = (2.0 * (1.0 - p_act)).clamp(0.0, 2.0);
    let u_tilde = u * omega;
    let overlap_w = (4.0 * p0 * p1).clamp(0.0, 1.0);
    Some(ValidatedPolicy {
        u_tilde,
        omega,
        overlap_w,
    })
}

/// Explicit causal-contrast identifiability ledger.
/// Increments ONLY on validated positive-overlap steps (`4 * p0 * p1 > 0`).
/// Single-action observations, missing/invalid probabilities, and warm-start priors NEVER count.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(super) struct CausalEvidence {
    pub(super) overlap_steps: u64,
    pub(super) overlap_eff: f64,
}

fn update_action_cov(cov: &mut Vec<f64>, cov_n: &mut u64, phi: &[f64]) {
    let d = phi.len();
    if cov.len() != d * d {
        *cov = vec![0.0; d * d];
        *cov_n = 0;
    }
    *cov_n += 1;
    let eta = (1.0 / (*cov_n as f64)).max(0.002);
    let keep = 1.0 - eta;
    for i in 0..d {
        let row = i * d;
        let exi = eta * phi[i];
        for j in i..d {
            let v = keep * cov[row + j] + exi * phi[j];
            cov[row + j] = v;
            cov[j * d + i] = v;
        }
    }
}

fn project_cov(old_cov: &[f64], old_ids: &[u64], new_ids: &[u64]) -> Vec<f64> {
    let od = 1 + old_ids.len();
    let nd = 1 + new_ids.len();
    let mut out = vec![0.0; nd * nd];
    if old_cov.len() != od * od {
        return out;
    }
    out[0] = old_cov[0];
    let mut preserved: Vec<(usize, usize)> = Vec::new();
    for (ni, &nid) in new_ids.iter().enumerate() {
        if let Some(oi) = old_ids.iter().position(|&oid| oid == nid) {
            preserved.push((1 + ni, 1 + oi));
        }
    }
    for &(nc, oc) in &preserved {
        out[nc] = old_cov[oc];
        out[nc * nd] = old_cov[oc * od];
    }
    for &(nc1, oc1) in &preserved {
        for &(nc2, oc2) in &preserved {
            out[nc1 * nd + nc2] = old_cov[oc1 * od + oc2];
        }
    }
    out
}

fn seed_cov_col(cov: &mut [f64], d: usize, new_col: usize, q_new: &[f64], v_perp: f64) {
    if cov.len() != d * d || new_col == 0 || new_col >= d || q_new.len() != d || !v_perp.is_finite()
    {
        return;
    }
    let mut s = vec![0.0; d];
    for i in 0..d {
        if i == new_col {
            continue;
        }
        let row = i * d;
        let mut acc = 0.0;
        for j in 0..d {
            if j != new_col {
                acc += cov[row + j] * q_new[j];
            }
        }
        s[i] = acc;
    }
    let mut qsq = 0.0;
    for i in 0..d {
        if i != new_col {
            cov[i * d + new_col] = s[i];
            cov[new_col * d + i] = s[i];
            qsq += q_new[i] * s[i];
        }
    }
    cov[new_col * d + new_col] = (qsq + v_perp.max(0.0)).max(0.0);
}

fn scale_cov_col(cov: &mut [f64], d: usize, col: usize, factor: f64) {
    if cov.len() != d * d || col >= d || !factor.is_finite() || factor <= 0.0 {
        return;
    }
    let inv_f = 1.0 / factor;
    for j in 0..d {
        cov[col * d + j] *= inv_f;
    }
    for i in 0..d {
        cov[i * d + col] *= inv_f;
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct BdState {
    /// Strictly physical-action-local fixed origins `kappa[a] = r_a(0)`.
    /// Stored directly per physical action `a`; NEVER round-tripped through `b0 +/- d0`.
    kappa: [f64; 2],
    /// Action-local 1D origin RLS heads (K1 always; K2 when uncovered/missing/invalid).
    kappa_rls: [LinRls; 2],
    /// Full `(1 + m)`-dim action-balanced background head (internal `w[0]` absorbs `E[x] != 0`,
    /// unbiased deployed slopes live in `w[1..]`).
    b_head: LinRls,
    /// Full `(1 + m)`-dim Robinson orthogonalized half-contrast head (internal `w[0]` absorbs
    /// `E[x] != 0`, unbiased deployed contrast slopes live in `w[1..]`).
    d_head: LinRls,
    /// Per-physical-action empirical second-moment matrix `Sigma_a = E[phi phi^T | act == a]`.
    action_cov: [Vec<f64>; 2],
    action_cov_n: [u64; 2],
    /// Separate causal contrast identifiability ledger.
    evidence: CausalEvidence,
    /// Whether `b_head` has completed initial 16-step cold-start warmup (preserved across rebuilds).
    b_warmed: bool,
    /// `false` => K1 strictly action-local origin; `true` => K2 executed-action overlap-synced origin.
    use_overlap_origin: bool,
}

impl BdState {
    fn new(dim: usize, ridge: f64, use_overlap_origin: bool) -> Self {
        Self {
            kappa: [0.0, 0.0],
            kappa_rls: [LinRls::new(1, ridge), LinRls::new(1, ridge)],
            b_head: LinRls::new(dim, ridge),
            d_head: LinRls::new(dim, ridge),
            action_cov: [vec![0.0; dim * dim], vec![0.0; dim * dim]],
            action_cov_n: [0, 0],
            evidence: CausalEvidence::default(),
            b_warmed: false,
            use_overlap_origin,
        }
    }

    #[inline]
    fn dim(&self) -> usize {
        self.b_head.dim()
    }

    #[inline]
    fn predict(&self, phi: &[f64], act: usize) -> f64 {
        if act >= 2 {
            return 0.0;
        }
        let u = if act == 1 { 1.0 } else { -1.0 };
        let mut s = self.kappa[act];
        for (k, &xk) in phi.iter().enumerate().skip(1) {
            let wb = self.b_head.weight(k);
            let wd = self.d_head.weight(k);
            s += (wb + u * wd) * xk;
        }
        s
    }

    #[inline]
    fn predict_basis(&self, basis: &[u64], states: &[(u64, f64)], act: usize) -> f64 {
        if act >= 2 {
            return 0.0;
        }
        let u = if act == 1 { 1.0 } else { -1.0 };
        let mut s = self.kappa[act];
        for (idx, &aid) in basis.iter().enumerate() {
            let k = 1 + idx;
            let xk = lookup_state(states, aid);
            s += (self.b_head.weight(k) + u * self.d_head.weight(k)) * xk;
        }
        s
    }

    #[inline]
    fn origin(&self, act: usize) -> f64 {
        self.kappa.get(act).copied().unwrap_or(0.0)
    }

    #[inline]
    fn action_col_weight(&self, col: usize, act: usize) -> f64 {
        if act >= 2 {
            return 0.0;
        }
        if col == 0 {
            return self.kappa[act];
        }
        let u = if act == 1 { 1.0 } else { -1.0 };
        self.b_head.weight(col) + u * self.d_head.weight(col)
    }

    fn action_weights(&self, act: usize) -> Vec<f64> {
        let d = self.dim();
        let mut w = vec![0.0; d];
        if act >= 2 || d == 0 {
            return w;
        }
        w[0] = self.kappa[act];
        let u = if act == 1 { 1.0 } else { -1.0 };
        for (k, wk) in w.iter_mut().enumerate().skip(1) {
            *wk = self.b_head.weight(k) + u * self.d_head.weight(k);
        }
        w
    }

    /// Read-only physical-action view carrying exact deployed weights `w_a`, action-local
    /// second-moment matrix `Sigma_a`, and effective slope inverse-information `P_a`.
    fn effective_action_view(&self, act: usize) -> LinRls {
        let d = self.dim();
        let w = self.action_weights(act);
        let pb = self.b_head.p_matrix();
        let pd = self.d_head.p_matrix();
        let include_d_p = self.evidence.overlap_steps > 0 && self.d_head.sample_count() > 0;
        let mut p = vec![0.0; d * d];
        if pb.len() == d * d && pd.len() == d * d {
            for i in 0..d {
                for j in 0..d {
                    p[i * d + j] = if include_d_p {
                        pb[i * d + j] + pd[i * d + j]
                    } else {
                        pb[i * d + j]
                    };
                }
            }
            if !self.kappa_rls[act].p_matrix().is_empty() {
                p[0] = self.kappa_rls[act].p_matrix()[0];
            }
        }
        LinRls::from_effective_action_view(
            w,
            p,
            self.action_cov_n[act],
            self.action_cov[act].clone(),
            self.action_cov_n[act],
            self.b_head.ridge(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn update_live(
        &mut self,
        phi: &[f64],
        act: usize,
        probs: Option<&[f64]>,
        target: f64,
        base_lam: f64,
        adaptive: bool,
        directional: bool,
    ) {
        if act >= 2 || phi.len() != self.dim() {
            return;
        }
        update_action_cov(&mut self.action_cov[act], &mut self.action_cov_n[act], phi);
        let u = if act == 1 { 1.0 } else { -1.0 };
        let vpol = validate_binary_policy(act, probs);
        let has_overlap = vpol.is_some_and(|vp| vp.overlap_w > 1e-12 && vp.omega > 1e-12);

        let b_full_pre = self.b_head.predict(phi);
        let d_full_pre = self.d_head.predict(phi);
        let slope_b_pre = b_full_pre - self.b_head.weight(0);
        let slope_d_pre = d_full_pre - self.d_head.weight(0);

        if let Some(vp) = vpol
            && has_overlap
        {
            self.evidence.overlap_steps += 1;
            self.evidence.overlap_eff += vp.overlap_w;
            // Overlap-weighted orthogonalized WLS update (exact contraction `(1 - g_b)(1 - g_d) in (0, 1]`):
            // 1. Update `d_head` with `z = sqrt(omega) * u * phi`, `omega = 2*(1 - p_act)`,
            //    ensuring `E[omega * u | phi] = 0` (zero background leakage) AND `g_d in [0, 1)`
            //    unconditionally even under 99.9% greedy policies.
            // 2. Update `b_head` sequentially on post-`d` residual `target - u * d_full_post`.
            if self.b_warmed || self.b_head.sample_count() >= 16 {
                self.b_warmed = true;
                let sw = vp.omega.sqrt();
                let z: Vec<f64> = phi.iter().map(|&x| sw * u * x).collect();
                self.d_head.update_weighted_ex(
                    &z,
                    sw * (target - b_full_pre),
                    base_lam,
                    adaptive,
                    directional,
                    vp.omega,
                );
            }
            let d_full_post = self.d_head.predict(phi);
            self.b_head.update_with_mode_ex(
                phi,
                target - u * d_full_post,
                base_lam,
                adaptive,
                directional,
            );
            if self.b_head.sample_count() >= 16 {
                self.b_warmed = true;
            }
            let y_k = target - (slope_b_pre + u * slope_d_pre);
            self.kappa_rls[act].update_with_mode_ex(&[1.0], y_k, base_lam, adaptive, directional);
            if self.use_overlap_origin {
                // K2: sync ONLY the executed action's fixed origin (unexecuted `kappa[1-act]` untouched!).
                let k_sync = (self.b_head.weight(0) + u * self.d_head.weight(0)).clamp(-1e6, 1e6);
                self.kappa[act] = k_sync;
                self.kappa_rls[act].set_weight(0, k_sync);
            } else {
                // K1: strictly action-local 1D origin RLS.
                self.kappa[act] = self.kappa_rls[act].weight(0);
            }
        } else {
            // Uncovered / missing / invalid policy:
            // - ZERO new causal contrast evidence
            // - ZERO update to `d_head` (bit-exact)
            // - ZERO touch to unexecuted `kappa[1 - act]` (bit-exact)
            self.b_head.update_with_mode_ex(
                phi,
                target - u * d_full_pre,
                base_lam,
                adaptive,
                directional,
            );
            if self.b_head.sample_count() >= 16 {
                self.b_warmed = true;
            }
            let y_k = target - (slope_b_pre + u * slope_d_pre);
            self.kappa_rls[act].update_with_mode_ex(&[1.0], y_k, base_lam, adaptive, directional);
            self.kappa[act] = self.kappa_rls[act].weight(0);
        }
    }

    /// Exact action-local fixed-origin contraction `old_ids -> keep_ids`:
    /// contracts each physical action's deployed function on its OWN `action_cov[a]` while keeping
    /// `kappa[0]` and `kappa[1]` bit-exact, then maps contracted slopes back into `(w_b, w_d)`.
    fn contract_preserving_origin(&self, old_ids: &[u64], keep_ids: &[u64]) -> Self {
        let mut next = self.clone();
        let eff0 = self
            .effective_action_view(0)
            .contract_preserving_origin(old_ids, keep_ids);
        let eff1 = self
            .effective_action_view(1)
            .contract_preserving_origin(old_ids, keep_ids);
        next.b_head = self.b_head.contract_preserving_origin(old_ids, keep_ids);
        next.d_head = self.d_head.contract_preserving_origin(old_ids, keep_ids);
        let nd = 1 + keep_ids.len();
        for k in 1..nd {
            let s0 = eff0.weight(k);
            let s1 = eff1.weight(k);
            next.b_head.set_weight(k, 0.5 * (s1 + s0));
            next.d_head.set_weight(k, 0.5 * (s1 - s0));
        }
        next.b_head.set_weight(0, self.b_head.weight(0));
        next.d_head.set_weight(0, self.d_head.weight(0));
        next.kappa = self.kappa;
        for a in 0..2 {
            next.action_cov[a] = project_cov(&self.action_cov[a], old_ids, keep_ids);
        }
        next
    }

    fn rebuild_preserving(
        &self,
        old_ids: &[u64],
        old_means: &[f64],
        new_ids: &[u64],
        warm_r: &[(u64, Vec<Option<f64>>, Vec<f64>)],
    ) -> Self {
        let mut next = self.clone();
        // Hold pinned-intercept copies of `qp` for single-action / no-overlap warm starts so
        // unexecuted origins NEVER shift and `(b0 +/- d0)` stays strictly synced with `kappa`.
        let mut pinned_qps: Vec<Vec<f64>> = Vec::with_capacity(warm_r.len());
        let mut both_covered = false;
        for (_, ws, qp) in warm_r {
            let mut p = qp.clone();
            if ws.len() == 2
                && ws[0].is_some()
                && ws[1].is_some()
                && self.evidence.overlap_steps > 0
            {
                both_covered = true;
            } else if !p.is_empty() {
                p[0] = 0.0;
            }
            pinned_qps.push(p);
        }
        let mut warm_b: Vec<(u64, f64, &[f64])> = Vec::new();
        let mut warm_d: Vec<(u64, f64, &[f64])> = Vec::new();
        for ((id, ws, _), qp) in warm_r.iter().zip(pinned_qps.iter()) {
            if ws.len() == 2 {
                match (ws[0], ws[1]) {
                    (Some(w0), Some(w1)) if self.evidence.overlap_steps > 0 => {
                        warm_b.push((*id, 0.5 * (w1 + w0), qp.as_slice()));
                        warm_d.push((*id, 0.5 * (w1 - w0), qp.as_slice()));
                    }
                    (Some(w0), Some(w1)) => {
                        warm_b.push((*id, 0.5 * (w1 + w0), qp.as_slice()));
                    }
                    // Single-action warm-start NEVER fabricates contrast slopes in `d_head`!
                    (Some(w0), None) => {
                        warm_b.push((*id, w0, qp.as_slice()));
                    }
                    (None, Some(w1)) => {
                        warm_b.push((*id, w1, qp.as_slice()));
                    }
                    (None, None) => {}
                }
            }
        }
        next.b_head = self
            .b_head
            .rebuild_preserving(old_ids, old_means, new_ids, &warm_b);
        next.d_head = self
            .d_head
            .rebuild_preserving(old_ids, old_means, new_ids, &warm_d);
        next.kappa = self.kappa;
        if both_covered {
            // Keep `kappa` strictly synchronized with FWL intercept compensation `-w_a * qp[0]`
            // (exact parity with `PerAction` promotion, eliminating `b0 +/- d0` vs `kappa` jumps).
            let db0 = next.b_head.weight(0) - self.b_head.weight(0);
            let dd0 = next.d_head.weight(0) - self.d_head.weight(0);
            next.kappa[0] = (self.kappa[0] + db0 - dd0).clamp(-1e6, 1e6);
            next.kappa[1] = (self.kappa[1] + db0 + dd0).clamp(-1e6, 1e6);
            next.kappa_rls[0].set_weight(0, next.kappa[0]);
            next.kappa_rls[1].set_weight(0, next.kappa[1]);
        }
        for a in 0..2 {
            next.action_cov[a] = project_cov(&self.action_cov[a], old_ids, new_ids);
        }
        next
    }

    fn spawn_shadow(
        &self,
        old_ext: &[u64],
        dropped: &[u64],
        cand_ext: &[u64],
        warm_r_add: &[(u64, Vec<Option<f64>>)],
    ) -> Self {
        let ext_wo_drop: Vec<u64> = old_ext
            .iter()
            .copied()
            .filter(|id| !dropped.contains(id))
            .collect();
        let has_drop = ext_wo_drop.len() < old_ext.len();
        let base = if has_drop {
            self.contract_preserving_origin(old_ext, &ext_wo_drop)
        } else {
            self.clone()
        };
        let mut prop = if cand_ext == ext_wo_drop.as_slice() {
            base
        } else {
            let zero_means = vec![0.0; ext_wo_drop.len()];
            let zero_qp = vec![0.0; 1 + ext_wo_drop.len()];
            let warm_r: Vec<(u64, Vec<Option<f64>>, Vec<f64>)> = warm_r_add
                .iter()
                .map(|(id, ws)| {
                    let mapped = if self.evidence.overlap_steps > 0
                        && ws.len() == 2
                        && (ws[0].is_some() || ws[1].is_some())
                    {
                        vec![Some(ws[0].unwrap_or(0.0)), Some(ws[1].unwrap_or(0.0))]
                    } else {
                        ws.clone()
                    };
                    (*id, mapped, zero_qp.clone())
                })
                .collect();
            let mut nh = base.rebuild_preserving(&ext_wo_drop, &zero_means, cand_ext, &warm_r);
            nh.b_head.preserve_intercept_cov_from(&base.b_head);
            nh.d_head.preserve_intercept_cov_from(&base.d_head);
            nh
        };
        prop.kappa = self.kappa;
        prop.kappa_rls = self.kappa_rls.clone();
        prop
    }

    /// Unified action-symmetric deployment planner shared identically by preview, risk evaluation,
    /// exposure evaluation, and commit!
    /// - Uses exact executed-action-only fixed-origin sync (`exec_act`): ONLY `exec_act` (if
    ///   covered) adopts `prop.kappa[exec_act]`; unexecuted `a != exec_act` keeps `self.kappa[a]`
    ///   BIT-EXACT even across partial-coverage commits!
    /// - Both physical actions covered (`n_act[0] >= warmup && n_act[1] >= warmup`): deploys full
    ///   jointly adapted `(b_head, d_head)` slopes & internal intercepts.
    /// - Single physical action `a_cov` covered: deploys `prop`'s slopes for `a_cov` and strictly
    ///   preserves contracted `live` slopes for uncovered `1 - a_cov` (0/24 relabeling symmetry +
    ///   strict zero-coverage protection!).
    #[allow(clippy::too_many_arguments)]
    fn plan_deploy_proposal(
        &self,
        prop: &Self,
        n_act: &[u64],
        warmup: u64,
        old_ext: &[u64],
        dropped: &[u64],
        cand_ext: &[u64],
        install_r: bool,
        exec_act: Option<usize>,
    ) -> Self {
        let ext_wo_drop: Vec<u64> = old_ext
            .iter()
            .copied()
            .filter(|id| !dropped.contains(id))
            .collect();
        let has_drop = ext_wo_drop.len() < old_ext.len();
        let contracted = if has_drop {
            self.contract_preserving_origin(old_ext, &ext_wo_drop)
        } else {
            self.clone()
        };
        let base_bd = if cand_ext == ext_wo_drop.as_slice() {
            contracted
        } else {
            let zero_means = vec![0.0; ext_wo_drop.len()];
            let mut nh = contracted.rebuild_preserving(&ext_wo_drop, &zero_means, cand_ext, &[]);
            nh.b_head.copy_intercept_cov_from(&contracted.b_head);
            nh.d_head.copy_intercept_cov_from(&contracted.d_head);
            nh
        };

        if !install_r {
            return base_bd;
        }
        let cov0 = n_act.first().copied().unwrap_or(0) >= warmup;
        let cov1 = n_act.get(1).copied().unwrap_or(0) >= warmup;
        match (cov0, cov1) {
            (false, false) => base_bd,
            (true, true) => {
                let mut dep = prop.clone();
                dep.evidence = self.evidence;
                dep.b_warmed = self.b_warmed;
                dep.use_overlap_origin = self.use_overlap_origin;
                dep.action_cov = base_bd.action_cov;
                dep.action_cov_n = self.action_cov_n;
                for a in 0..2 {
                    if exec_act != Some(a) {
                        dep.kappa[a] = self.kappa[a];
                        dep.kappa_rls[a] = self.kappa_rls[a].clone();
                    }
                }
                dep
            }
            (true, false) | (false, true) => {
                let a_cov = usize::from(cov1);
                let mut dep = base_bd.clone();
                let nd = dep.dim();
                if self.evidence.overlap_steps > 0 {
                    for k in 1..nd {
                        let s_cov = prop.action_col_weight(k, a_cov);
                        let s_uncov = base_bd.action_col_weight(k, 1 - a_cov);
                        let (s0, s1) = if a_cov == 0 {
                            (s_cov, s_uncov)
                        } else {
                            (s_uncov, s_cov)
                        };
                        dep.b_head.set_weight(k, 0.5 * (s1 + s0));
                        dep.d_head.set_weight(k, 0.5 * (s1 - s0));
                    }
                } else {
                    // Never seen counterfactual overlap: install strictly into shared background
                    // `b_head` and keep `d_head == 0` (ZERO fabricated causal contrast!).
                    for k in 1..nd {
                        dep.b_head.set_weight(k, prop.action_col_weight(k, a_cov));
                        dep.d_head.set_weight(k, 0.0);
                    }
                }
                dep.kappa = self.kappa;
                dep.kappa_rls = self.kappa_rls.clone();
                if exec_act == Some(a_cov) {
                    dep.kappa[a_cov] = prop.kappa[a_cov];
                    dep.kappa_rls[a_cov] = prop.kappa_rls[a_cov].clone();
                }
                if self.evidence.overlap_steps > 0 {
                    dep.b_head
                        .set_weight(0, 0.5 * (dep.kappa[1] + dep.kappa[0]));
                    dep.d_head
                        .set_weight(0, 0.5 * (dep.kappa[1] - dep.kappa[0]));
                } else {
                    dep.b_head.set_weight(0, dep.kappa[a_cov]);
                    dep.d_head.set_weight(0, 0.0);
                }
                dep
            }
        }
    }
    #[inline]
    fn causal_evidence(&self) -> CausalEvidence {
        self.evidence
    }

    fn effective_lambdas(&self, adaptive: bool, base_lam: f64) -> Vec<f64> {
        if adaptive {
            vec![self.b_head.eff_lambda(), self.d_head.eff_lambda()]
        } else {
            vec![base_lam, base_lam]
        }
    }

    fn dims_match(&self, ext_dim: usize) -> bool {
        self.b_head.dim() == ext_dim && self.d_head.dim() == ext_dim
    }

    fn seed_col_cov_from_proj(&mut self, col: usize, q_new: &[f64], v_perp: f64) {
        let nd = self.dim();
        self.b_head.seed_col_cov_from_proj(col, q_new, v_perp);
        self.d_head.seed_col_cov_from_proj(col, q_new, v_perp);
        for a in 0..2 {
            if self.action_cov_n[a] > 0 {
                seed_cov_col(&mut self.action_cov[a], nd, col, q_new, v_perp);
            }
        }
    }

    fn init_new_col_scale(&mut self, col: usize, sc: f64) {
        self.b_head.init_new_col_scale(col, sc);
        self.d_head.init_new_col_scale(col, sc);
    }

    fn scale_column(&mut self, col: usize, factor: f64) {
        let d = self.dim();
        self.b_head.scale_column(col, factor);
        self.d_head.scale_column(col, factor);
        for a in 0..2 {
            scale_cov_col(&mut self.action_cov[a], d, col, factor);
        }
    }

    fn copy_plasticity_from(&mut self, src: &Self) {
        self.b_head.copy_plasticity_from(&src.b_head);
        self.d_head.copy_plasticity_from(&src.d_head);
        for a in 0..2 {
            self.kappa_rls[a].copy_plasticity_from(&src.kappa_rls[a]);
        }
    }
}

/// Single-owner reward readout abstraction.
/// Outside `readout.rs`, every module operates strictly on physical actions `0..act_dim`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub(super) enum RewardReadout {
    PerAction(Vec<LinRls>),
    BinaryBd(Box<BdState>),
}

impl RewardReadout {
    pub(super) fn new(act_dim: usize, ridge: f64, mode: ActionEffectMode) -> Self {
        if act_dim == 2 && mode != ActionEffectMode::Off {
            let use_overlap_origin = matches!(mode, ActionEffectMode::BdK2OverlapOrigin);
            Self::BinaryBd(Box::new(BdState::new(1, ridge, use_overlap_origin)))
        } else {
            Self::PerAction((0..act_dim).map(|_| LinRls::new(1, ridge)).collect())
        }
    }

    #[inline]
    pub(super) fn act_dim(&self) -> usize {
        match self {
            Self::PerAction(v) => v.len(),
            Self::BinaryBd(_) => 2,
        }
    }

    /// Behavioral policy flag (NO coordinate leak): whether `WholeGamma` should calibrate
    /// black-box action deltas `(r_1 - k_1 +/- (r_0 - k_0)) / 2` symmetrically across actions.
    #[inline]
    pub(super) fn uses_symmetric_calibration(&self) -> bool {
        matches!(self, Self::BinaryBd(_))
    }

    #[inline]
    pub(super) fn causal_evidence(&self) -> CausalEvidence {
        match self {
            Self::PerAction(_) => CausalEvidence::default(),
            Self::BinaryBd(bd) => bd.causal_evidence(),
        }
    }

    #[inline]
    pub(super) fn predict(&self, phi: &[f64], act: usize) -> f64 {
        match self {
            Self::PerAction(v) => v.get(act).map_or(0.0, |h| h.predict(phi)),
            Self::BinaryBd(bd) => bd.predict(phi, act),
        }
    }

    #[inline]
    pub(super) fn predict_basis(&self, basis: &[u64], states: &[(u64, f64)], act: usize) -> f64 {
        match self {
            Self::PerAction(v) => v.get(act).map_or(0.0, |h| h.predict_basis(basis, states)),
            Self::BinaryBd(bd) => bd.predict_basis(basis, states, act),
        }
    }

    #[inline]
    pub(super) fn origin(&self, act: usize) -> f64 {
        match self {
            Self::PerAction(v) => v.get(act).map_or(0.0, |h| h.weight(0)),
            Self::BinaryBd(bd) => bd.origin(act),
        }
    }

    #[inline]
    pub(super) fn action_col_weight(&self, col: usize, act: usize) -> f64 {
        match self {
            Self::PerAction(v) => v.get(act).map_or(0.0, |h| h.weight(col)),
            Self::BinaryBd(bd) => bd.action_col_weight(col, act),
        }
    }

    pub(super) fn effective_lambdas(&self, adaptive: bool, base_lam: f64) -> Vec<f64> {
        match self {
            Self::PerAction(v) => v
                .iter()
                .map(|r| if adaptive { r.eff_lambda() } else { base_lam })
                .collect(),
            Self::BinaryBd(bd) => bd.effective_lambdas(adaptive, base_lam),
        }
    }

    pub(super) fn dims_match(&self, ext_dim: usize) -> bool {
        match self {
            Self::PerAction(v) => v.iter().all(|h| h.dim() == ext_dim),
            Self::BinaryBd(bd) => bd.dims_match(ext_dim),
        }
    }

    /// Audit strictly unexecuted actions (`n_act[a] == 0`): unexecuted actions MUST keep
    /// `self.origin(a)` BIT-EXACT equal to `live.origin(a)` on every shadow step.
    pub(super) fn unexecuted_origin_audit(&self, live: &Self, n_act: &[u64]) -> (bool, f64) {
        let a_dim = self.act_dim().min(live.act_dim());
        let mut bit_eq = true;
        let mut max_d = 0.0f64;
        for a in 0..a_dim {
            if n_act.get(a).copied().unwrap_or(0) == 0 {
                let p_o = self.origin(a);
                let l_o = live.origin(a);
                bit_eq &= p_o.to_bits() == l_o.to_bits();
                max_d = max_d.max((p_o - l_o).abs());
            }
        }
        (bit_eq, max_d)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn update_live(
        &mut self,
        phi: &[f64],
        act: usize,
        probs: Option<&[f64]>,
        target: f64,
        base_lam: f64,
        adaptive: bool,
        directional: bool,
    ) {
        match self {
            Self::PerAction(v) => {
                if let Some(h) = v.get_mut(act) {
                    h.update_with_mode_ex(phi, target, base_lam, adaptive, directional);
                }
            }
            Self::BinaryBd(bd) => {
                bd.update_live(phi, act, probs, target, base_lam, adaptive, directional);
            }
        }
    }

    pub(super) fn contract_preserving_origin(&self, old_ids: &[u64], keep_ids: &[u64]) -> Self {
        match self {
            Self::PerAction(v) => Self::PerAction(
                v.iter()
                    .map(|h| h.contract_preserving_origin(old_ids, keep_ids))
                    .collect(),
            ),
            Self::BinaryBd(bd) => {
                Self::BinaryBd(Box::new(bd.contract_preserving_origin(old_ids, keep_ids)))
            }
        }
    }

    pub(super) fn rebuild_preserving_with_drop(
        &self,
        old_ext: &[u64],
        new_ext: &[u64],
        warm_r: &[(u64, Vec<Option<f64>>, Vec<f64>)],
        new_col_cov_seeds: &[(usize, Vec<f64>, f64)],
    ) -> Self {
        let ext_wo_drop: Vec<u64> = old_ext
            .iter()
            .copied()
            .filter(|id| new_ext.contains(id))
            .collect();
        let has_drop = ext_wo_drop.len() < old_ext.len();
        let zero_wo_means = vec![0.0; ext_wo_drop.len()];
        match self {
            Self::PerAction(v) => {
                let heads = v
                    .iter()
                    .enumerate()
                    .map(|(a, r)| {
                        let wa: Vec<(u64, f64, &[f64])> = warm_r
                            .iter()
                            .filter_map(|(id, ws, qp)| {
                                ws.get(a)
                                    .copied()
                                    .flatten()
                                    .map(|w| (*id, w, qp.as_slice()))
                            })
                            .collect();
                        let base = if has_drop {
                            r.contract_preserving_origin(old_ext, &ext_wo_drop)
                        } else {
                            r.clone()
                        };
                        let mut nh =
                            base.rebuild_preserving(&ext_wo_drop, &zero_wo_means, new_ext, &wa);
                        for (col, q_new, v_perp) in new_col_cov_seeds {
                            nh.seed_col_cov_from_proj(*col, q_new, *v_perp);
                        }
                        nh
                    })
                    .collect();
                Self::PerAction(heads)
            }
            Self::BinaryBd(bd) => {
                let base = if has_drop {
                    bd.contract_preserving_origin(old_ext, &ext_wo_drop)
                } else {
                    (**bd).clone()
                };
                let mut next =
                    base.rebuild_preserving(&ext_wo_drop, &zero_wo_means, new_ext, warm_r);
                for (col, q_new, v_perp) in new_col_cov_seeds {
                    next.seed_col_cov_from_proj(*col, q_new, *v_perp);
                }
                Self::BinaryBd(Box::new(next))
            }
        }
    }

    pub(super) fn init_new_col_scale(&mut self, col: usize, sc: f64) {
        match self {
            Self::PerAction(v) => {
                for h in v {
                    h.init_new_col_scale(col, sc);
                }
            }
            Self::BinaryBd(bd) => bd.init_new_col_scale(col, sc),
        }
    }

    pub(super) fn scale_column(&mut self, col: usize, factor: f64) {
        match self {
            Self::PerAction(v) => {
                for h in v {
                    h.scale_column(col, factor);
                }
            }
            Self::BinaryBd(bd) => bd.scale_column(col, factor),
        }
    }

    pub(super) fn copy_plasticity_from(&mut self, other: &Self) {
        match (self, other) {
            (Self::PerAction(dst), Self::PerAction(src)) => {
                for (d, s) in dst.iter_mut().zip(src.iter()) {
                    d.copy_plasticity_from(s);
                }
            }
            (Self::BinaryBd(dst), Self::BinaryBd(src)) => dst.copy_plasticity_from(src),
            _ => {}
        }
    }

    pub(super) fn spawn_shadow(
        &self,
        old_ext: &[u64],
        dropped: &[u64],
        cand_ext: &[u64],
        warm_r_add: &[(u64, Vec<Option<f64>>)],
    ) -> Self {
        match self {
            Self::PerAction(v) => {
                let ext_wo_drop: Vec<u64> = old_ext
                    .iter()
                    .copied()
                    .filter(|id| !dropped.contains(id))
                    .collect();
                let has_ext_drop = ext_wo_drop.len() < old_ext.len();
                let is_pure_drop = cand_ext == ext_wo_drop.as_slice();
                let zero_wo_means = vec![0.0; ext_wo_drop.len()];
                let heads = v
                    .iter()
                    .enumerate()
                    .map(|(a, h)| {
                        if is_pure_drop {
                            h.contract_preserving_origin(old_ext, &ext_wo_drop)
                        } else {
                            let base = if has_ext_drop {
                                h.contract_preserving_origin(old_ext, &ext_wo_drop)
                            } else {
                                h.clone()
                            };
                            let zero_qp = vec![0.0; 1 + ext_wo_drop.len()];
                            let warm_slice: Vec<(u64, f64, &[f64])> = warm_r_add
                                .iter()
                                .filter_map(|(id, w)| {
                                    w.get(a)
                                        .copied()
                                        .flatten()
                                        .map(|wa| (*id, wa, zero_qp.as_slice()))
                                })
                                .collect();
                            let mut nh = base.rebuild_preserving(
                                &ext_wo_drop,
                                &zero_wo_means,
                                cand_ext,
                                &warm_slice,
                            );
                            nh.preserve_intercept_cov_from(&base);
                            nh
                        }
                    })
                    .collect();
                Self::PerAction(heads)
            }
            Self::BinaryBd(bd) => Self::BinaryBd(Box::new(
                bd.spawn_shadow(old_ext, dropped, cand_ext, warm_r_add),
            )),
        }
    }

    /// Unified trial/deployment shadow update: calls the EXACT same physical-action-local
    /// `update_live` geometry as deployed `r_core`, allowing `w[0]` & executed `kappa[act]`
    /// to adapt jointly to non-zero-mean additions while keeping unexecuted `kappa[a]` untouched.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn update_shadow(
        &mut self,
        phi_cand: &[f64],
        act: usize,
        probs: Option<&[f64]>,
        reward: f64,
        base_lam: f64,
        adaptive: bool,
        directional: bool,
    ) {
        self.update_live(
            phi_cand,
            act,
            probs,
            reward,
            base_lam,
            adaptive,
            directional,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn plan_deploy_proposal(
        &self,
        prop: &Self,
        n_act: &[u64],
        warmup: u64,
        old_ext: &[u64],
        dropped: &[u64],
        cand_ext: &[u64],
        install_r: bool,
        exec_act: Option<usize>,
    ) -> Self {
        match (self, prop) {
            (Self::PerAction(inc), Self::PerAction(p)) => {
                let ext_wo_drop: Vec<u64> = old_ext
                    .iter()
                    .copied()
                    .filter(|id| !dropped.contains(id))
                    .collect();
                let has_drop = ext_wo_drop.len() < old_ext.len();
                let added_empty = cand_ext.len() == ext_wo_drop.len();
                let zero_means = vec![0.0; ext_wo_drop.len()];
                let heads = (0..inc.len())
                    .map(|a| {
                        if install_r && n_act.get(a).copied().unwrap_or(0) >= warmup && a < p.len()
                        {
                            let mut h = p[a].clone();
                            if exec_act != Some(a) {
                                h.set_weight(0, inc[a].weight(0));
                            }
                            return h;
                        }
                        let base = if has_drop {
                            inc[a].contract_preserving_origin(old_ext, &ext_wo_drop)
                        } else {
                            inc[a].clone()
                        };
                        if added_empty {
                            base
                        } else {
                            let mut nh =
                                base.rebuild_preserving(&ext_wo_drop, &zero_means, cand_ext, &[]);
                            nh.copy_intercept_cov_from(&base);
                            nh
                        }
                    })
                    .collect();
                Self::PerAction(heads)
            }
            (Self::BinaryBd(inc), Self::BinaryBd(p)) => {
                Self::BinaryBd(Box::new(inc.plan_deploy_proposal(
                    p, n_act, warmup, old_ext, dropped, cand_ext, install_r, exec_act,
                )))
            }
            _ => self.clone(),
        }
    }

    fn effective_action_head(&self, act: usize) -> Option<LinRls> {
        match self {
            Self::PerAction(v) => v.get(act).cloned(),
            Self::BinaryBd(bd) => (act < 2).then(|| bd.effective_action_view(act)),
        }
    }

    pub(super) fn action_drop_perturbation_decomp(
        &self,
        act: usize,
        old_ids: &[u64],
        dropped_ids: &[u64],
        cand_ids: &[u64],
        deployed: &Self,
        s_pre: Option<f64>,
    ) -> (f64, f64, f64) {
        match (self, deployed) {
            (Self::PerAction(inc), Self::PerAction(dep)) => {
                if let (Some(ih), Some(dh)) = (inc.get(act), dep.get(act)) {
                    ih.drop_perturbation_decomp(old_ids, dropped_ids, cand_ids, dh, s_pre)
                } else {
                    (0.0, 0.0, 0.0)
                }
            }
            _ => {
                if let (Some(ih), Some(dh)) = (
                    self.effective_action_head(act),
                    deployed.effective_action_head(act),
                ) {
                    ih.drop_perturbation_decomp(old_ids, dropped_ids, cand_ids, &dh, s_pre)
                } else {
                    (0.0, 0.0, 0.0)
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn action_full_function_perturbation(
        &self,
        act: usize,
        old_ids: &[u64],
        added_ids: &[u64],
        cand_ids: &[u64],
        deployed: &Self,
        cov_union: &[f64],
        cov_union_n: u64,
        dep_old: f64,
    ) -> f64 {
        match (self, deployed) {
            (Self::PerAction(inc), Self::PerAction(dep)) => {
                if let (Some(ih), Some(dh)) = (inc.get(act), dep.get(act)) {
                    ih.full_function_perturbation(
                        old_ids,
                        added_ids,
                        cand_ids,
                        dh,
                        cov_union,
                        cov_union_n,
                        dep_old,
                    )
                } else {
                    dep_old
                }
            }
            _ => {
                if let (Some(ih), Some(dh)) = (
                    self.effective_action_head(act),
                    deployed.effective_action_head(act),
                ) {
                    ih.full_function_perturbation(
                        old_ids,
                        added_ids,
                        cand_ids,
                        &dh,
                        cov_union,
                        cov_union_n,
                        dep_old,
                    )
                } else {
                    dep_old
                }
            }
        }
    }

    pub(super) fn action_drop_deployed_risk(
        &self,
        act: usize,
        old_ids: &[u64],
        dropped_ids: &[u64],
        cand_ids: &[u64],
        deployed: &Self,
        s_pre: f64,
    ) -> f64 {
        match (self, deployed) {
            (Self::PerAction(inc), Self::PerAction(dep)) => {
                if let (Some(ih), Some(dh)) = (inc.get(act), dep.get(act)) {
                    ih.drop_deployed_risk(old_ids, dropped_ids, cand_ids, dh, s_pre)
                } else {
                    0.0
                }
            }
            _ => {
                if let (Some(ih), Some(dh)) = (
                    self.effective_action_head(act),
                    deployed.effective_action_head(act),
                ) {
                    ih.drop_deployed_risk(old_ids, dropped_ids, cand_ids, &dh, s_pre)
                } else {
                    0.0
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn action_drop_functional_exposure(
        &self,
        act: usize,
        old_ids: &[u64],
        dropped_ids: &[u64],
        cand_ids: &[u64],
        deployed: &Self,
        g_loc: &[f64],
        phi_old: &[f64],
    ) -> (f64, bool) {
        match (self, deployed) {
            (Self::PerAction(inc), Self::PerAction(dep)) => {
                if let (Some(ih), Some(dh)) = (inc.get(act), dep.get(act)) {
                    ih.drop_functional_exposure(old_ids, dropped_ids, cand_ids, dh, g_loc, phi_old)
                } else {
                    (0.0, false)
                }
            }
            _ => {
                if let (Some(ih), Some(dh)) = (
                    self.effective_action_head(act),
                    deployed.effective_action_head(act),
                ) {
                    ih.drop_functional_exposure(old_ids, dropped_ids, cand_ids, &dh, g_loc, phi_old)
                } else {
                    (0.0, false)
                }
            }
        }
    }
}
