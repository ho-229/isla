//! Fixed-origin strictly linear online RLS head (`LinRls`) with covariant column rescaling,
//! action-local fixed-origin contraction (`contract_preserving_origin`), pinned-origin slope-only
//! updates (`update_pinned_origin_with_mode_ex`), quadratic deployed perturbation decomposition,
//! and opt-in prior-capped Kulhavy directional forgetting.

use serde::{Deserialize, Serialize};

use super::unified_stats::RLS_MAX_DIAG;

/// Strictly linear online RLS head over fixed-origin features `[1.0, c_1 * x_1, ..., c_m * x_m]`
/// (ZERO quadratic `Prod`, ZERO cross-action coordinate drift) with optional steady-state-gain
/// local meta-plasticity (`beta = ln(1 - lambda)`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct LinRls {
    dim: usize,
    ridge: f64,
    w: Vec<f64>,
    p: Vec<f64>,
    h: Vec<f64>,
    #[serde(default)]
    col_scale: Vec<f64>,
    beta: f64,
    e2_ema: f64,
    n: u64,
    /// Unit-weight empirical second-moment matrix `E[x x^T]` (strictly PSD, decoupled from
    /// directional forgetting & adaptive `lambda` sample-count distortions).
    #[serde(default)]
    cov: Vec<f64>,
    #[serde(default)]
    cov_n: u64,
}

impl LinRls {
    pub(super) fn new(dim: usize, ridge: f64) -> Self {
        let mut p = vec![0.0; dim * dim];
        let diag = 1.0 / ridge;
        for i in 0..dim {
            p[i * dim + i] = diag;
        }
        Self {
            dim,
            ridge,
            w: vec![0.0; dim],
            p,
            h: vec![0.0; dim],
            col_scale: vec![1.0; dim],
            beta: -4.5,
            e2_ema: 0.0,
            n: 0,
            cov: vec![0.0; dim * dim],
            cov_n: 0,
        }
    }

    /// Rebuild head for a new active unit set while preserving existing weights and applying the
    /// exact one-time intercept/projection compensation for dropped units (`+w_old * mu_old`) and
    /// warm-started units (`-w_warm * q_proj`, where `q_proj = [mu]` or FWL projection `[q_0, q_1, ...]`)
    /// so the fixed-origin function is continuous at membership changes and never drifts thereafter.
    pub(super) fn rebuild_preserving(
        &self,
        old_ids: &[u64],
        old_means: &[f64],
        new_ids: &[u64],
        warm_weights: &[(u64, f64, &[f64])],
    ) -> Self {
        let mut next = Self::new(1 + new_ids.len(), self.ridge);
        if !self.w.is_empty() && !next.w.is_empty() {
            next.w[0] = self.w[0];
            next.h[0] = self.h[0];
        }
        for (oi, &oid) in old_ids.iter().enumerate() {
            if !new_ids.contains(&oid) && !next.w.is_empty() {
                let mu = old_means.get(oi).copied().unwrap_or(0.0);
                next.w[0] += self.w[1 + oi] * mu;
            }
        }
        for (ni, &nid) in new_ids.iter().enumerate() {
            if let Some(oi) = old_ids.iter().position(|&oid| oid == nid) {
                next.w[1 + ni] = self.w[1 + oi];
                next.h[1 + ni] = self.h[1 + oi];
                let cs = self.col_scale.get(1 + oi).copied().unwrap_or(1.0);
                next.col_scale[1 + ni] = cs;
                let cap = (cs * cs) / self.ridge;
                next.p[(1 + ni) * next.dim + (1 + ni)] =
                    cap.min(self.p[(1 + oi) * self.dim + (1 + oi)] * 4.0);
            }
        }
        for (ni, &nid) in new_ids.iter().enumerate() {
            if old_ids.contains(&nid) {
                continue;
            }
            if let Some(&(_, w0, q_proj)) = warm_weights.iter().find(|(id, _, _)| *id == nid) {
                let wc = w0.clamp(-1e6, 1e6);
                next.w[1 + ni] = wc;
                if let Some(&q0) = q_proj.first() {
                    next.w[0] -= wc * q0;
                }
                for (oi, &oid) in old_ids.iter().enumerate() {
                    if let Some(&qk) = q_proj.get(1 + oi) {
                        if let Some(nk) = new_ids.iter().position(|&x| x == oid) {
                            next.w[1 + nk] -= wc * qk;
                        } else {
                            let mu = old_means.get(oi).copied().unwrap_or(0.0);
                            next.w[0] -= wc * qk * mu;
                        }
                    }
                }
            }
        }
        for wv in &mut next.w {
            *wv = wv.clamp(-1e6, 1e6);
        }
        let any_new = new_ids.iter().any(|nid| !old_ids.contains(nid));
        if self.cov.len() == self.dim * self.dim && self.cov_n > 0 {
            let od = self.dim;
            let nd = next.dim;
            next.cov[0] = self.cov[0];
            let mut preserved: Vec<(usize, usize)> = Vec::new();
            for (ni, &nid) in new_ids.iter().enumerate() {
                if let Some(oi) = old_ids.iter().position(|&oid| oid == nid) {
                    preserved.push((1 + ni, 1 + oi));
                }
            }
            for &(nc, oc) in &preserved {
                next.cov[nc] = self.cov[oc];
                next.cov[nc * nd] = self.cov[oc * od];
            }
            for &(nc1, oc1) in &preserved {
                for &(nc2, oc2) in &preserved {
                    next.cov[nc1 * nd + nc2] = self.cov[oc1 * od + oc2];
                }
            }
            next.cov_n = if any_new {
                self.cov_n.min(32)
            } else {
                self.cov_n
            };
        }
        next.beta = self.beta;
        next.e2_ema = self.e2_ema;
        next.n = self.n;
        next
    }

    /// Exact PSD covariance extension for a newly added column `new_col` whose FWL projection
    /// onto existing columns (in `self`'s column order, with `q_new[new_col] == 0.0`) is `q_new`
    /// and orthogonal variance is `v_perp >= 0`.
    pub(super) fn seed_col_cov_from_proj(&mut self, new_col: usize, q_new: &[f64], v_perp: f64) {
        let d = self.dim;
        if self.cov_n == 0
            || self.cov.len() != d * d
            || new_col == 0
            || new_col >= d
            || q_new.len() != d
            || !v_perp.is_finite()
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
                    acc += self.cov[row + j] * q_new[j];
                }
            }
            s[i] = acc;
        }
        let mut qsq = 0.0;
        for i in 0..d {
            if i != new_col {
                self.cov[i * d + new_col] = s[i];
                self.cov[new_col * d + i] = s[i];
                qsq += q_new[i] * s[i];
            }
        }
        self.cov[new_col * d + new_col] = (qsq + v_perp.max(0.0)).max(0.0);
    }

    #[inline]
    pub(super) fn eff_lambda(&self) -> f64 {
        (1.0 - self.beta.exp()).clamp(0.92, 0.9995)
    }

    pub(super) fn copy_plasticity_from(&mut self, other: &Self) {
        if self.dim == other.dim {
            self.p.clone_from(&other.p);
            self.h.clone_from(&other.h);
            self.beta = other.beta;
            self.e2_ema = other.e2_ema;
            self.cov.clone_from(&other.cov);
            self.cov_n = other.cov_n;
        }
    }

    /// Preserve converged intercept inverse-covariance `P[0, 0]` on shadow expansion proposals
    /// so `S'` does not suffer artificial `1/ridge = 25.0` intercept jitter against `S`.
    pub(super) fn copy_intercept_cov_from(&mut self, other: &Self) {
        if !self.p.is_empty() && !other.p.is_empty() && other.p[0].is_finite() && other.p[0] > 0.0 {
            self.p[0] = other.p[0];
        }
    }

    /// Pin the origin coordinate (`w[0], h[0], p[0, 0]`) strictly to an incumbent head `inc`,
    /// decoupling origin-slope cross-covariance (`p[0, k] = p[k, 0] = 0` for `k >= 1`) while
    /// keeping `P[1..d, 1..d]` strictly symmetric positive definite.
    pub(super) fn sync_origin_from(&mut self, inc: &Self) {
        let d = self.dim;
        if d == 0 || inc.w.is_empty() || inc.p.is_empty() {
            return;
        }
        self.w[0] = inc.w[0];
        self.h[0] = inc.h[0];
        self.p[0] = inc.p[0];
        for k in 1..d {
            self.p[k] = 0.0;
            self.p[k * d] = 0.0;
        }
    }

    /// Action-local fixed-origin contraction `S -> K = S \ D` using strictly Action `a`'s OWN
    /// PSD second-moment matrix `self.cov` (ZERO global `old_means`, ZERO cross-action leakage!):
    /// keeps intercept `w[0]` and `h[0]` BIT-EXACT and projects `D` strictly onto kept
    /// non-intercept columns `K` minimizing `E_a[(f'(x)-f(x))^2]` subject to `w'[0] == w[0]`.
    pub(super) fn contract_preserving_origin(&self, old_ids: &[u64], new_ids: &[u64]) -> Self {
        let d = self.dim;
        if d == 0 || self.dim != 1 + old_ids.len() {
            return Self::new(1 + new_ids.len(), self.ridge);
        }
        let mut keep_with_0 = Vec::with_capacity(1 + new_ids.len());
        keep_with_0.push(0usize);
        let mut keep_feat: Vec<(usize, usize)> = Vec::with_capacity(new_ids.len());
        for (ni, &nid) in new_ids.iter().enumerate() {
            if let Some(oi) = old_ids.iter().position(|&oid| oid == nid) {
                keep_with_0.push(1 + oi);
                keep_feat.push((1 + ni, 1 + oi));
            }
        }
        let mut drop_cols: Vec<usize> = Vec::new();
        for (oi, &oid) in old_ids.iter().enumerate() {
            if !new_ids.contains(&oid) {
                drop_cols.push(1 + oi);
            }
        }
        let nk = keep_with_0.len();
        let mut next = Self::new(nk, self.ridge);
        next.w[0] = self.w[0];
        next.h[0] = self.h[0];
        next.col_scale[0] = self.col_scale.first().copied().unwrap_or(1.0);
        for &(nc, oc) in &keep_feat {
            next.w[nc] = self.w[oc];
            next.h[nc] = self.h[oc];
            next.col_scale[nc] = self.col_scale.get(oc).copied().unwrap_or(1.0);
        }

        let proj_cols: &[(usize, usize)] = &keep_feat;
        if !proj_cols.is_empty() && !drop_cols.is_empty() {
            if self.cov.len() == d * d && self.cov_n > 0 {
                // Rank-revealing Cholesky on `self.cov[proj_cols, proj_cols]`
                let mut basis: Vec<(usize, usize)> = Vec::with_capacity(proj_cols.len());
                let mut l_rows: Vec<Vec<f64>> = Vec::with_capacity(proj_cols.len());
                for &(nc, oc) in proj_cols {
                    let a_ii = self.cov[oc * d + oc];
                    if !a_ii.is_finite() || a_ii <= 1e-18 {
                        continue;
                    }
                    let r = basis.len();
                    let mut z = vec![0.0; r];
                    let mut z2 = 0.0;
                    for p in 0..r {
                        let mut sum = self.cov[basis[p].1 * d + oc];
                        for q_idx in 0..p {
                            sum -= l_rows[p][q_idx] * z[q_idx];
                        }
                        let zp = sum / l_rows[p][p];
                        z[p] = zp;
                        z2 += zp * zp;
                    }
                    let rem = a_ii - z2;
                    if rem <= 1e-12 * a_ii || !rem.is_finite() {
                        continue;
                    }
                    z.push(rem.sqrt());
                    basis.push((nc, oc));
                    l_rows.push(z);
                }
                let r = basis.len();
                if r > 0 {
                    let mut zw = vec![0.0; r];
                    let mut zh = vec![0.0; r];
                    for p in 0..r {
                        let oc = basis[p].1;
                        let mut rw = 0.0;
                        let mut rh = 0.0;
                        for &dc in &drop_cols {
                            let c = self.cov[oc * d + dc];
                            rw += c * self.w[dc];
                            rh += c * self.h[dc];
                        }
                        for q_idx in 0..p {
                            rw -= l_rows[p][q_idx] * zw[q_idx];
                            rh -= l_rows[p][q_idx] * zh[q_idx];
                        }
                        zw[p] = rw / l_rows[p][p];
                        zh[p] = rh / l_rows[p][p];
                    }
                    let mut sol_w = vec![0.0; r];
                    let mut sol_h = vec![0.0; r];
                    for p in (0..r).rev() {
                        let mut sw = zw[p];
                        let mut sh = zh[p];
                        for q_idx in (p + 1)..r {
                            sw -= l_rows[q_idx][p] * sol_w[q_idx];
                            sh -= l_rows[q_idx][p] * sol_h[q_idx];
                        }
                        sol_w[p] = sw / l_rows[p][p];
                        sol_h[p] = sh / l_rows[p][p];
                    }
                    for p in 0..r {
                        let nc = basis[p].0;
                        if sol_w[p].is_finite() {
                            next.w[nc] = (next.w[nc] + sol_w[p]).clamp(-1e6, 1e6);
                        }
                        if sol_h[p].is_finite() {
                            next.h[nc] = (next.h[nc] + sol_h[p]).clamp(-1e6, 1e6);
                        }
                    }
                }
            } else if drop_cols.len() <= 2 {
                // Fallback when `cov` has not yet accumulated (e.g. legacy JSON surgery):
                let m = drop_cols.len();
                let inv_pdd: Option<[[f64; 2]; 2]> = if m == 1 {
                    let p00 = self.p[drop_cols[0] * d + drop_cols[0]];
                    (p00.is_finite() && p00 > 1e-12).then_some([[1.0 / p00, 0.0], [0.0, 0.0]])
                } else {
                    let (c0, c1) = (drop_cols[0], drop_cols[1]);
                    let (a, b, c, dd) = (
                        self.p[c0 * d + c0],
                        self.p[c0 * d + c1],
                        self.p[c1 * d + c0],
                        self.p[c1 * d + c1],
                    );
                    let det = a * dd - b * c;
                    (det.is_finite() && a > 1e-12 && dd > 1e-12 && det > 1e-12 * a * dd)
                        .then_some([[dd / det, -b / det], [-c / det, a / det]])
                };
                if let Some(inv) = inv_pdd {
                    for &(nc, oc) in proj_cols {
                        let mut dw = 0.0;
                        let mut dh = 0.0;
                        for col_m in 0..m {
                            let mut g = 0.0;
                            for row_m in 0..m {
                                g += self.p[oc * d + drop_cols[row_m]] * inv[row_m][col_m];
                            }
                            dw -= g * self.w[drop_cols[col_m]];
                            dh -= g * self.h[drop_cols[col_m]];
                        }
                        if dw.is_finite() {
                            next.w[nc] = (next.w[nc] + dw).clamp(-1e6, 1e6);
                        }
                        if dh.is_finite() {
                            next.h[nc] = (next.h[nc] + dh).clamp(-1e6, 1e6);
                        }
                    }
                }
            }
        }

        // Preserve converged principal submatrix of `P` (strictly PD, zero `1/ridge` jitter) & `cov`.
        for (i, &ki) in keep_with_0.iter().enumerate() {
            for (j, &kj) in keep_with_0.iter().enumerate() {
                let pij = self.p[ki * d + kj];
                if pij.is_finite() {
                    next.p[i * nk + j] = pij;
                }
            }
            if !next.p[i * nk + i].is_finite() || next.p[i * nk + i] <= 1e-12 {
                let cs = next.col_scale[i];
                next.p[i * nk + i] = (cs * cs) / self.ridge;
            }
        }
        if self.cov.len() == d * d && self.cov_n > 0 {
            for (i, &ki) in keep_with_0.iter().enumerate() {
                for (j, &kj) in keep_with_0.iter().enumerate() {
                    next.cov[i * nk + j] = self.cov[ki * d + kj];
                }
            }
            next.cov_n = self.cov_n;
        }
        next.beta = self.beta;
        next.e2_ema = self.e2_ema;
        next.n = self.n;
        next
    }

    /// Rank-revealing Gram-Schmidt / Cholesky conditional Schur-complement geometry of `D | K`
    /// under any PSD second-moment matrix `mat` (`d x d`): returns `(e_quad, tr_cond, e_inst)`
    /// where:
    /// - `e_quad = w_D^T (M_DD - M_DK M_KK^+ M_KD) w_D` (`GL(d)` & scale invariant);
    /// - `tr_cond = tr(M_DD - M_DK M_KK^+ M_KD)` (for `w == 0` subspace excitation);
    /// - `e_inst = (w_D^T (phi_D - M_DK M_KK^+ phi_K))^2` when `phi` is supplied (`GL(d)` & scale invariant).
    fn schur_cond_geom(
        mat: &[f64],
        d: usize,
        keep_cols: &[usize],
        drop_cols: &[usize],
        w: &[f64],
        phi: Option<&[f64]>,
    ) -> (f64, f64, f64) {
        if mat.len() != d * d || drop_cols.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let m = drop_cols.len();
        let mut basis: Vec<usize> = Vec::with_capacity(keep_cols.len());
        let mut l_rows: Vec<Vec<f64>> = Vec::with_capacity(keep_cols.len());
        for &kc in keep_cols {
            let a_ii = mat[kc * d + kc];
            if !a_ii.is_finite() || a_ii <= 1e-18 {
                continue;
            }
            let r = basis.len();
            let mut z = vec![0.0; r];
            let mut z2 = 0.0;
            for p in 0..r {
                let mut sum = mat[basis[p] * d + kc];
                for q_idx in 0..p {
                    sum -= l_rows[p][q_idx] * z[q_idx];
                }
                let zp = sum / l_rows[p][p];
                z[p] = zp;
                z2 += zp * zp;
            }
            let rem = a_ii - z2;
            if rem <= 1e-12 * a_ii || !rem.is_finite() {
                continue;
            }
            z.push(rem.sqrt());
            basis.push(kc);
            l_rows.push(z);
        }
        let r = basis.len();
        let mut y = vec![vec![0.0; r]; m];
        for (a, &dc) in drop_cols.iter().enumerate() {
            for p in 0..r {
                let mut sum = mat[basis[p] * d + dc];
                for q_idx in 0..p {
                    sum -= l_rows[p][q_idx] * y[a][q_idx];
                }
                y[a][p] = sum / l_rows[p][p];
            }
        }
        let mut e_quad = 0.0;
        let mut tr_cond = 0.0;
        for (a, &da) in drop_cols.iter().enumerate() {
            let wa = w[da];
            for (b, &db) in drop_cols.iter().enumerate() {
                let dot: f64 = y[a].iter().zip(y[b].iter()).map(|(u, v)| u * v).sum();
                let cond_ab = mat[da * d + db] - dot;
                if a == b {
                    tr_cond += cond_ab.max(0.0);
                }
                e_quad += wa * cond_ab * w[db];
            }
        }
        let e_inst = if let Some(x) = phi.filter(|x| x.len() == d) {
            let mut u = vec![0.0; r];
            for p in 0..r {
                let mut sum = x[basis[p]];
                for q_idx in 0..p {
                    sum -= l_rows[p][q_idx] * u[q_idx];
                }
                u[p] = sum / l_rows[p][p];
            }
            let mut lin = 0.0;
            for (a, &da) in drop_cols.iter().enumerate() {
                let proj: f64 = y[a].iter().zip(u.iter()).map(|(ya, up)| ya * up).sum();
                lin += w[da] * (x[da] - proj);
            }
            if lin.is_finite() { lin * lin } else { 0.0 }
        } else {
            0.0
        };
        (
            if e_quad.is_finite() {
                e_quad.max(0.0)
            } else {
                0.0
            },
            if tr_cond.is_finite() {
                tr_cond.max(0.0)
            } else {
                0.0
            },
            e_inst,
        )
    }

    fn split_keep_drop_cols(
        &self,
        old_ids: &[u64],
        dropped_ids: &[u64],
    ) -> (Vec<usize>, Vec<usize>) {
        let d = self.dim;
        let mut keep_cols = Vec::with_capacity(d);
        keep_cols.push(0usize);
        let mut drop_cols = Vec::new();
        for (oi, &oid) in old_ids.iter().enumerate() {
            let col = 1 + oi;
            if col >= d {
                continue;
            }
            if dropped_ids.contains(&oid) {
                drop_cols.push(col);
            } else {
                keep_cols.push(col);
            }
        }
        (keep_cols, drop_cols)
    }

    fn deployed_delta_w(&self, old_ids: &[u64], cand_ids: &[u64], deployed: &Self) -> Vec<f64> {
        let d = self.dim;
        let mut dw = vec![0.0; d];
        if d == 0 || deployed.w.is_empty() {
            return dw;
        }
        dw[0] = deployed.w[0] - self.w[0];
        for (oi, &oid) in old_ids.iter().enumerate() {
            let col = 1 + oi;
            if col >= d {
                continue;
            }
            let new_w = cand_ids
                .iter()
                .position(|&cid| cid == oid)
                .and_then(|ni| deployed.w.get(1 + ni).copied())
                .unwrap_or(0.0);
            dw[col] = new_w - self.w[col];
        }
        dw
    }

    fn quad_form(mat: &[f64], d: usize, v: &[f64]) -> f64 {
        if mat.len() != d * d || v.len() != d {
            return 0.0;
        }
        let mut acc = 0.0;
        for i in 0..d {
            let vi = v[i];
            if vi == 0.0 {
                continue;
            }
            let row = i * d;
            let mut s = 0.0;
            for j in 0..d {
                s += mat[row + j] * v[j];
            }
            acc += vi * s;
        }
        if acc.is_finite() { acc.max(0.0) } else { 0.0 }
    }

    /// Exact quadratic functional perturbation decomposition `(d_opt, d_deploy, shrink)` on
    /// Action `a`'s own historical second-moment matrix `self.cov` (intercept included, dropped
    /// columns zero-padded):
    /// - `d_opt    = w_D^T (Sigma_{DD} - Sigma_{D, K0} Sigma_{K0, K0}^+ Sigma_{K0, D}) w_D`
    ///   (Schur-optimal irreducible loss if intercept + kept columns `K` were freely refitted);
    /// - `d_deploy = (w_deploy - w_old)^T Sigma_old (w_deploy - w_old)`
    ///   (actual functional perturbation of concrete deployed head `deployed`, `>= d_opt` on `K0`);
    /// - `shrink   = max(0, 1 - 2 * |D| * s_pre / (w_D^T P_DD^{-1} w_D))` when `s_pre` is `Some`.
    pub(super) fn drop_perturbation_decomp(
        &self,
        old_ids: &[u64],
        dropped_ids: &[u64],
        cand_ids: &[u64],
        deployed: &Self,
        s_pre: Option<f64>,
    ) -> (f64, f64, f64) {
        let d = self.dim;
        if self.cov.len() != d * d || self.cov_n == 0 || dropped_ids.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let (keep_cols, drop_cols) = self.split_keep_drop_cols(old_ids, dropped_ids);
        let m = drop_cols.len();
        if m == 0 || m > 2 {
            return (0.0, 0.0, 0.0);
        }
        let (d_opt, _, _) =
            Self::schur_cond_geom(&self.cov, d, &keep_cols, &drop_cols, &self.w, None);
        let dw = self.deployed_delta_w(old_ids, cand_ids, deployed);
        let d_deploy = Self::quad_form(&self.cov, d, &dw);
        let shrink = if let Some(sp) = s_pre {
            if self.n < 16 || self.cov_n < 16 || !sp.is_finite() || sp <= 1e-16 {
                0.0
            } else {
                let q = if m == 1 {
                    let c0 = drop_cols[0];
                    let p00 = self.p[c0 * d + c0];
                    if !p00.is_finite() || p00 <= 1e-12 {
                        0.0
                    } else {
                        (self.w[c0] * self.w[c0]) / p00
                    }
                } else {
                    let (c0, c1) = (drop_cols[0], drop_cols[1]);
                    let (a, b, c, dd) = (
                        self.p[c0 * d + c0],
                        self.p[c0 * d + c1],
                        self.p[c1 * d + c0],
                        self.p[c1 * d + c1],
                    );
                    let det = a * dd - b * c;
                    if !det.is_finite() || a <= 1e-12 || dd <= 1e-12 || det <= 1e-12 * a * dd {
                        0.0
                    } else {
                        let (w0, w1) = (self.w[c0], self.w[c1]);
                        (dd * w0 * w0 - (b + c) * w0 * w1 + a * w1 * w1) / det
                    }
                };
                if !q.is_finite() || q <= 2.0 * (m as f64) * sp {
                    0.0
                } else {
                    (1.0 - 2.0 * (m as f64) * sp / q).clamp(0.0, 1.0)
                }
            }
        } else {
            1.0
        };
        (d_opt, d_deploy, shrink)
    }

    /// Exact full-function perturbation over the joint union basis `S U A` (`old_ids` followed by
    /// newly `added_ids`), separating old-basis restriction `dep_old` from the full deployed
    /// function change including newly learned columns `A`. When `added_ids` is empty or all new
    /// columns carry zero weight (e.g. unexecuted actions / pure contractions), returns `dep_old`
    /// identically!
    #[allow(clippy::too_many_arguments)]
    pub(super) fn full_function_perturbation(
        &self,
        old_ids: &[u64],
        added_ids: &[u64],
        cand_ids: &[u64],
        deployed: &Self,
        cov_union: &[f64],
        cov_union_n: u64,
        dep_old: f64,
    ) -> f64 {
        if added_ids.is_empty() {
            return dep_old;
        }
        let mut any_new_w = false;
        for &aid in added_ids {
            if let Some(ci) = cand_ids.iter().position(|&cid| cid == aid)
                && deployed.w.get(1 + ci).copied().unwrap_or(0.0).abs() > 0.0
            {
                any_new_w = true;
                break;
            }
        }
        if !any_new_w {
            return dep_old;
        }
        let du = 1 + old_ids.len() + added_ids.len();
        if cov_union_n == 0 || cov_union.len() != du * du || self.w.len() != 1 + old_ids.len() {
            return dep_old;
        }
        let mut dw = vec![0.0; du];
        dw[0] = deployed.w.first().copied().unwrap_or(0.0) - self.w[0];
        for (oi, &oid) in old_ids.iter().enumerate() {
            let new_w = cand_ids
                .iter()
                .position(|&cid| cid == oid)
                .and_then(|ci| deployed.w.get(1 + ci).copied())
                .unwrap_or(0.0);
            dw[1 + oi] = new_w - self.w[1 + oi];
        }
        for (ai, &aid) in added_ids.iter().enumerate() {
            let new_w = cand_ids
                .iter()
                .position(|&cid| cid == aid)
                .and_then(|ci| deployed.w.get(1 + ci).copied())
                .unwrap_or(0.0);
            dw[1 + old_ids.len() + ai] = new_w;
        }
        Self::quad_form(cov_union, du, &dw)
    }

    /// Dimensionless noise-attenuated functional risk charged for the ACTUAL deployed perturbation
    /// restricted to the old basis `S`: `D_old(S, S') = (w_deploy|_S - w_old)^T Sigma_old (w_deploy|_S - w_old)`.
    pub(super) fn drop_deployed_risk(
        &self,
        old_ids: &[u64],
        dropped_ids: &[u64],
        cand_ids: &[u64],
        deployed: &Self,
        s_pre: f64,
    ) -> f64 {
        let (_, d_deploy, shrink) =
            self.drop_perturbation_decomp(old_ids, dropped_ids, cand_ids, deployed, Some(s_pre));
        if shrink <= 0.0 || d_deploy <= 0.0 || !s_pre.is_finite() || s_pre <= 1e-16 {
            return 0.0;
        }
        (0.25 * shrink * d_deploy / s_pre).clamp(0.0, 1.0)
    }

    /// Exact `GL(d)`-invariant & scale-invariant functional exposure comparing BOTH the Schur-optimal
    /// conditional subspace `D | K_0` AND the actual deployed perturbation `Delta w = w_deploy - w_old`
    /// on proposal-local Gram `g_loc` against historical `self.cov`.
    pub(super) fn drop_functional_exposure(
        &self,
        old_ids: &[u64],
        dropped_ids: &[u64],
        cand_ids: &[u64],
        deployed: &Self,
        g_loc: &[f64],
        phi_old: &[f64],
    ) -> (f64, bool) {
        let d = self.dim;
        if self.cov.len() != d * d || g_loc.len() != d * d || dropped_ids.is_empty() {
            return (0.0, false);
        }
        let (keep_cols, drop_cols) = self.split_keep_drop_cols(old_ids, dropped_ids);
        if drop_cols.is_empty() || drop_cols.len() > 2 {
            return (0.0, false);
        }
        let (e_new_opt, tr_new, e_inst_opt) =
            Self::schur_cond_geom(g_loc, d, &keep_cols, &drop_cols, &self.w, Some(phi_old));
        if self.cov_n < 16 {
            return (if tr_new > 1e-12 { 1.0 } else { 0.0 }, tr_new > 1e-12);
        }
        let (e_old_opt, tr_old, _) =
            Self::schur_cond_geom(&self.cov, d, &keep_cols, &drop_cols, &self.w, None);
        let dw = self.deployed_delta_w(old_ids, cand_ids, deployed);
        let e_old_dep = Self::quad_form(&self.cov, d, &dw);
        let e_new_dep = Self::quad_form(g_loc, d, &dw);
        let dep_lin: f64 = dw.iter().zip(phi_old.iter()).map(|(a, b)| a * b).sum();
        let e_inst_dep = if dep_lin.is_finite() {
            dep_lin * dep_lin
        } else {
            0.0
        };

        let w_scale = self
            .w
            .iter()
            .map(|v| v * v)
            .sum::<f64>()
            .max(dw.iter().map(|v| v * v).sum::<f64>());
        let eps_e = 1e-18 * w_scale;

        if w_scale > 0.0 && e_old_opt > eps_e && e_old_dep > eps_e {
            let loc_ratio = (e_new_opt / e_old_opt)
                .min(e_new_dep / e_old_dep)
                .clamp(0.0, 1.0);
            let step_credit = if loc_ratio > 1e-3 {
                (e_inst_opt / e_old_opt)
                    .min(e_inst_dep / e_old_dep)
                    .clamp(0.0, 1.0)
            } else {
                0.0
            };
            (step_credit, loc_ratio > 1e-3)
        } else if w_scale > 0.0 && e_old_dep > eps_e {
            let loc_ratio = (e_new_dep / e_old_dep).clamp(0.0, 1.0);
            let step_credit = if loc_ratio > 1e-3 {
                (e_inst_dep / e_old_dep).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (step_credit, loc_ratio > 1e-3)
        } else if w_scale > 0.0 && e_old_opt > eps_e {
            let loc_ratio = (e_new_opt / e_old_opt).clamp(0.0, 1.0);
            let step_credit = if loc_ratio > 1e-3 {
                (e_inst_opt / e_old_opt).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (step_credit, loc_ratio > 1e-3)
        } else if tr_old <= 1e-12 {
            (1.0, true)
        } else {
            let loc_ratio = (tr_new / tr_old).clamp(0.0, 1.0);
            (loc_ratio, loc_ratio > 1e-3)
        }
    }

    /// Exact covariant linear scaling for column `col` when feature `x[col]` is divided by `factor`:
    /// `w[col] *= f`, `h[col] *= f`, and `P' = T^{-T} P T^{-1}` (both row `col` and col `col` scaled).
    pub(super) fn init_new_col_scale(&mut self, col: usize, sc: f64) {
        let d = self.dim;
        if col < d && sc > 1.0 {
            if self.col_scale.len() != d {
                self.col_scale.resize(d, 1.0);
            }
            self.col_scale[col] = sc.clamp(1.0, 1e6);
            self.p[col * d + col] = (self.col_scale[col] * self.col_scale[col]) / self.ridge;
        }
    }

    pub(super) fn scale_column(&mut self, col: usize, factor: f64) {
        let d = self.dim;
        if col >= d || !factor.is_finite() || factor <= 0.0 {
            return;
        }
        self.w[col] = (self.w[col] * factor).clamp(-1e6, 1e6);
        self.h[col] = (self.h[col] * factor).clamp(-1e6, 1e6);
        if self.col_scale.len() != d {
            self.col_scale.resize(d, 1.0);
        }
        self.col_scale[col] = (self.col_scale[col] * factor).clamp(1.0, 1e6);
        for j in 0..d {
            self.p[col * d + j] *= factor;
        }
        for i in 0..d {
            self.p[i * d + col] *= factor;
        }
        if self.cov.len() == d * d {
            let inv_f = 1.0 / factor;
            for j in 0..d {
                self.cov[col * d + j] *= inv_f;
            }
            for i in 0..d {
                self.cov[i * d + col] *= inv_f;
            }
        }
    }

    /// Exact target-rescaling when a predicted target variable `y` is multiplied by `factor`
    /// (`w *= factor`, `h *= factor`, covariance inverse `P` unchanged).
    pub(super) fn scale_target(&mut self, factor: f64) {
        if !factor.is_finite() || factor <= 0.0 {
            return;
        }
        for w in &mut self.w {
            *w = (*w * factor).clamp(-1e6, 1e6);
        }
        for h in &mut self.h {
            *h = (*h * factor).clamp(-1e6, 1e6);
        }
    }

    #[inline]
    pub(super) fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub(super) fn predict(&self, x: &[f64]) -> f64 {
        let mut s = 0.0;
        for (wi, &xi) in self.w.iter().zip(x.iter()) {
            s += wi * xi;
        }
        s
    }

    #[inline]
    pub(super) fn predict_basis(&self, basis: &[u64], states: &[(u64, f64)]) -> f64 {
        let mut s = self.w.first().copied().unwrap_or(0.0);
        for (k, &aid) in basis.iter().enumerate() {
            if let Some(&wk) = self.w.get(1 + k) {
                s += wk * super::unified_nom::lookup_state(states, aid);
            }
        }
        s
    }

    #[inline]
    pub(super) fn weight(&self, idx: usize) -> f64 {
        self.w[idx]
    }

    pub(super) fn update_dir(&mut self, x: &[f64], target: f64, lambda: f64, directional: bool) {
        self.update_with_mode_ex(x, target, lambda, false, directional);
    }

    fn update_cov(&mut self, x: &[f64]) {
        let d = self.dim;
        if self.cov.len() != d * d {
            self.cov = vec![0.0; d * d];
            self.cov_n = 0;
        }
        self.cov_n += 1;
        let eta = (1.0 / (self.cov_n as f64)).max(0.002);
        let keep = 1.0 - eta;
        for i in 0..d {
            let row = i * d;
            let exi = eta * x[i];
            for j in i..d {
                let v = keep * self.cov[row + j] + exi * x[j];
                self.cov[row + j] = v;
                self.cov[j * d + i] = v;
            }
        }
    }

    pub(super) fn update_with_mode_ex(
        &mut self,
        x: &[f64],
        target: f64,
        base_lambda: f64,
        adaptive: bool,
        directional: bool,
    ) {
        let d = self.dim;
        if d == 0 || x.len() != d {
            return;
        }
        let err = target - self.predict(x);
        if adaptive {
            let mut x_dot_h = 0.0;
            for i in 0..d {
                x_dot_h += x[i] * self.h[i];
            }
            if self.n >= 8 && self.e2_ema > 1e-18 {
                let align = (err * x_dot_h / self.e2_ema).clamp(-3.0, 3.0);
                self.beta = (self.beta + 0.25 * align).clamp(-6.2, -2.5);
            }
            self.e2_ema = if self.n == 0 {
                err * err
            } else {
                0.95 * self.e2_ema + 0.05 * err * err
            };
        }
        let eff_lambda = if adaptive {
            self.eff_lambda()
        } else {
            base_lambda
        };

        let mut x2 = 0.0;
        let mut px = vec![0.0; d];
        for i in 0..d {
            x2 += x[i] * x[i];
            let row = i * d;
            let mut sum = 0.0;
            for j in 0..d {
                sum += self.p[row + j] * x[j];
            }
            px[i] = sum;
        }
        let mut xpx = 0.0;
        for i in 0..d {
            xpx += x[i] * px[i];
        }

        if !directional {
            let denom = eff_lambda + xpx;
            if denom <= 1e-12 || !denom.is_finite() {
                return;
            }
            let inv_denom = 1.0 / denom;
            if adaptive {
                let mut x_dot_h = 0.0;
                for i in 0..d {
                    x_dot_h += x[i] * self.h[i];
                }
                let dh_err = err - x_dot_h;
                for i in 0..d {
                    self.h[i] = (self.h[i] + px[i] * inv_denom * dh_err).clamp(-1e6, 1e6);
                }
            }
            for i in 0..d {
                self.w[i] = (self.w[i] + px[i] * inv_denom * err).clamp(-1e6, 1e6);
            }
            let inv_lam = 1.0 / eff_lambda;
            for i in 0..d {
                let row = i * d;
                let pxi = px[i] * inv_denom;
                for j in i..d {
                    let v = (self.p[row + j] - pxi * px[j]) * inv_lam;
                    self.p[row + j] = v;
                    self.p[j * d + i] = v;
                }
            }
            let mut max_diag = 0.0f64;
            for i in 0..d {
                max_diag = max_diag.max(self.p[i * d + i]);
            }
            if max_diag > RLS_MAX_DIAG {
                let s = RLS_MAX_DIAG / max_diag;
                for v in &mut self.p {
                    *v *= s;
                }
            }
            self.n += 1;
            self.update_cov(x);
            return;
        }

        // Prior-capped Kulhavy directional forgetting:
        //   R_t = R_perp + tilde_lam * R_par + x x^T
        //   P_t = P - c * px * px^T,  c = (r - (1 - tilde_lam)) / (r * (tilde_lam + r))
        //   P_t x = px / (tilde_lam + r)
        // Exact boundaries:
        //   - Guarantees SPD and zero forgetting/drift on the `P`-orthogonal subspace (`P x_t`
        //     orthogonal); when `P` has nonzero off-diagonals, a zero input coordinate can still
        //     move via `(P x_t)_i`.
        //   - Enforces `diag(P_t) <= 1 / ridge` in fixed coordinates; after a covariant `obs_scale`
        //     expansion raises `diag_i > p_cap`, setting `tilde_lam = 1.0` smoothly contracts it back.
        if xpx <= 1e-12 || x2 <= 1e-12 || !xpx.is_finite() {
            return;
        }
        let p_cap_base = 1.0 / self.ridge.max(1e-6);
        let lam_floor = eff_lambda.clamp(0.5, 1.0);
        let mut tilde_lam = lam_floor;
        if xpx < 1.0 - lam_floor {
            let mut x2_orig = 0.0;
            for (i, &xi) in x.iter().enumerate() {
                let cs = self.col_scale.get(i).copied().unwrap_or(1.0);
                let xo = cs * xi;
                x2_orig += xo * xo;
            }
            if x2_orig > 1e-18 {
                let lam_dir = xpx / (p_cap_base * x2_orig) - xpx;
                if lam_dir > tilde_lam {
                    tilde_lam = lam_dir;
                }
            }
            for i in 0..d {
                let px2 = px[i] * px[i];
                if px2 <= 1e-24 {
                    continue;
                }
                let cs = self.col_scale.get(i).copied().unwrap_or(1.0);
                let p_cap_i = (cs * cs) * p_cap_base;
                let diag_i = self.p[i * d + i];
                if diag_i > p_cap_i {
                    tilde_lam = 1.0;
                    break;
                }
                let m_i = (p_cap_i - diag_i) / px2;
                let lam_i = (1.0 - xpx - m_i * xpx * xpx) / (1.0 + m_i * xpx);
                if lam_i > tilde_lam {
                    tilde_lam = lam_i;
                }
            }
            tilde_lam = tilde_lam.clamp(lam_floor, 1.0);
        }
        let denom = tilde_lam + xpx;
        if denom <= 1e-12 || !denom.is_finite() {
            return;
        }
        let inv_denom = 1.0 / denom;
        if adaptive {
            let mut x_dot_h = 0.0;
            for i in 0..d {
                x_dot_h += x[i] * self.h[i];
            }
            let dh_err = err - x_dot_h;
            for i in 0..d {
                self.h[i] = (self.h[i] + px[i] * inv_denom * dh_err).clamp(-1e6, 1e6);
            }
        }
        for i in 0..d {
            self.w[i] = (self.w[i] + px[i] * inv_denom * err).clamp(-1e6, 1e6);
        }
        let c_rank1 = (xpx - (1.0 - tilde_lam)) / (xpx * denom);
        let mut bad = false;
        for i in 0..d {
            let row = i * d;
            let c_pxi = c_rank1 * px[i];
            for j in i..d {
                let v = self.p[row + j] - c_pxi * px[j];
                self.p[row + j] = v;
                self.p[j * d + i] = v;
            }
            let dv = self.p[row + i];
            if !dv.is_finite() || dv < 0.0 {
                bad = true;
            }
        }
        if bad {
            for v in &mut self.p {
                *v = 0.0;
            }
            for i in 0..d {
                let cs = self.col_scale.get(i).copied().unwrap_or(1.0);
                self.p[i * d + i] = (cs * cs) * p_cap_base;
            }
        }
        self.n += 1;
        self.update_cov(x);
    }

    /// Pinned-origin slope-only RLS update: holds intercept `(w[0], h[0], p[0, *], p[*, 0])`
    /// strictly frozen while updating ONLY the non-intercept slope coordinates `1..d` under the
    /// exact same scalar / prior-capped Kulhavy directional forgetting & local meta-plasticity
    /// dynamics as `update_with_mode_ex`. Ensures shadow organizations obey the exact same
    /// fixed-origin constraint from birth -> learning -> validation -> commit!
    pub(super) fn update_pinned_origin_with_mode_ex(
        &mut self,
        x: &[f64],
        target: f64,
        base_lambda: f64,
        adaptive: bool,
        directional: bool,
    ) {
        let d = self.dim;
        if d == 0 || x.len() != d {
            return;
        }
        let err = target - self.predict(x);
        if adaptive {
            let mut x_dot_h = 0.0;
            for i in 1..d {
                x_dot_h += x[i] * self.h[i];
            }
            if self.n >= 8 && self.e2_ema > 0.0 {
                let align = (err * x_dot_h / self.e2_ema).clamp(-3.0, 3.0);
                self.beta = (self.beta + 0.25 * align).clamp(-6.2, -2.5);
            }
            self.e2_ema = if self.n == 0 {
                err * err
            } else {
                0.95 * self.e2_ema + 0.05 * err * err
            };
        }
        if d <= 1 {
            self.n += 1;
            self.update_cov(x);
            return;
        }
        let eff_lambda = if adaptive {
            self.eff_lambda()
        } else {
            base_lambda
        };

        let mut x2 = 0.0;
        let mut px = vec![0.0; d];
        for i in 1..d {
            x2 += x[i] * x[i];
            let row = i * d;
            let mut sum = 0.0;
            for j in 1..d {
                sum += self.p[row + j] * x[j];
            }
            px[i] = sum;
        }
        let mut xpx = 0.0;
        for i in 1..d {
            xpx += x[i] * px[i];
        }

        if !directional {
            let denom = eff_lambda + xpx;
            if denom <= 1e-12 || !denom.is_finite() {
                self.n += 1;
                self.update_cov(x);
                return;
            }
            let inv_denom = 1.0 / denom;
            if adaptive {
                let mut x_dot_h = 0.0;
                for i in 1..d {
                    x_dot_h += x[i] * self.h[i];
                }
                let dh_err = err - x_dot_h;
                for i in 1..d {
                    self.h[i] = (self.h[i] + px[i] * inv_denom * dh_err).clamp(-1e6, 1e6);
                }
            }
            for i in 1..d {
                self.w[i] = (self.w[i] + px[i] * inv_denom * err).clamp(-1e6, 1e6);
            }
            let inv_lam = 1.0 / eff_lambda;
            for i in 1..d {
                let row = i * d;
                let pxi = px[i] * inv_denom;
                for j in i..d {
                    let v = (self.p[row + j] - pxi * px[j]) * inv_lam;
                    self.p[row + j] = v;
                    self.p[j * d + i] = v;
                }
            }
            let mut max_diag = 0.0f64;
            for i in 1..d {
                max_diag = max_diag.max(self.p[i * d + i]);
            }
            if max_diag > RLS_MAX_DIAG {
                let s = RLS_MAX_DIAG / max_diag;
                for i in 1..d {
                    for j in 1..d {
                        self.p[i * d + j] *= s;
                    }
                }
            }
            self.n += 1;
            self.update_cov(x);
            return;
        }

        // Prior-capped Kulhavy directional forgetting strictly on the slope subspace `1..d`:
        if xpx <= 1e-12 || x2 <= 1e-12 || !xpx.is_finite() {
            self.n += 1;
            self.update_cov(x);
            return;
        }
        let p_cap_base = 1.0 / self.ridge.max(1e-6);
        let lam_floor = eff_lambda.clamp(0.5, 1.0);
        let mut tilde_lam = lam_floor;
        if xpx < 1.0 - lam_floor {
            let mut x2_orig = 0.0;
            for i in 1..d {
                let cs = self.col_scale.get(i).copied().unwrap_or(1.0);
                let xo = cs * x[i];
                x2_orig += xo * xo;
            }
            if x2_orig > 1e-18 {
                let lam_dir = xpx / (p_cap_base * x2_orig) - xpx;
                if lam_dir > tilde_lam {
                    tilde_lam = lam_dir;
                }
            }
            for i in 1..d {
                let px2 = px[i] * px[i];
                if px2 <= 1e-24 {
                    continue;
                }
                let cs = self.col_scale.get(i).copied().unwrap_or(1.0);
                let p_cap_i = (cs * cs) * p_cap_base;
                let diag_i = self.p[i * d + i];
                if diag_i > p_cap_i {
                    tilde_lam = 1.0;
                    break;
                }
                let m_i = (p_cap_i - diag_i) / px2;
                let lam_i = (1.0 - xpx - m_i * xpx * xpx) / (1.0 + m_i * xpx);
                if lam_i > tilde_lam {
                    tilde_lam = lam_i;
                }
            }
            tilde_lam = tilde_lam.clamp(lam_floor, 1.0);
        }
        let denom = tilde_lam + xpx;
        if denom <= 1e-12 || !denom.is_finite() {
            self.n += 1;
            self.update_cov(x);
            return;
        }
        let inv_denom = 1.0 / denom;
        if adaptive {
            let mut x_dot_h = 0.0;
            for i in 1..d {
                x_dot_h += x[i] * self.h[i];
            }
            let dh_err = err - x_dot_h;
            for i in 1..d {
                self.h[i] = (self.h[i] + px[i] * inv_denom * dh_err).clamp(-1e6, 1e6);
            }
        }
        for i in 1..d {
            self.w[i] = (self.w[i] + px[i] * inv_denom * err).clamp(-1e6, 1e6);
        }
        let c_rank1 = (xpx - (1.0 - tilde_lam)) / (xpx * denom);
        let mut bad = false;
        for i in 1..d {
            let row = i * d;
            let c_pxi = c_rank1 * px[i];
            for j in i..d {
                let v = self.p[row + j] - c_pxi * px[j];
                self.p[row + j] = v;
                self.p[j * d + i] = v;
            }
            let dv = self.p[row + i];
            if !dv.is_finite() || dv < 0.0 {
                bad = true;
            }
        }
        if bad {
            for i in 1..d {
                for j in 1..d {
                    self.p[i * d + j] = 0.0;
                }
                let cs = self.col_scale.get(i).copied().unwrap_or(1.0);
                self.p[i * d + i] = (cs * cs) * p_cap_base;
            }
        }
        self.n += 1;
        self.update_cov(x);
    }
}

/// First-order Cornish-Fisher finite-`df` critical value for Student-t.

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directional_forgetting_eliminates_windup_preserves_orthogonal_and_scales_exactly() {
        // 1. Exact equivalence to standard RLS at lambda = 1.0
        let mut rls_std = LinRls::new(3, 0.02);
        let mut rls_dir1 = LinRls::new(3, 0.02);
        for t in 0..100usize {
            let a = if t % 2 == 0 { 1.0 } else { -1.0 };
            let b = if (t / 2) % 2 == 0 { 0.7 } else { -0.7 };
            let x = [1.0, a, b];
            let y = 0.2 + 0.8 * a - 0.6 * b;
            rls_std.update_with_mode_ex(&x, y, 1.0, false, false);
            rls_dir1.update_with_mode_ex(&x, y, 1.0, false, true);
        }
        for i in 0..3 {
            assert!((rls_std.w[i] - rls_dir1.w[i]).abs() < 1e-12);
        }

        // 2a. Strictly orthogonal unexcited subspace: Phase 1 balanced (lambda=1.0 -> diagonal P),
        //     then Phase 2 flips w_1 with x_2 == 0 at lambda = 0.94 -> exact zero drift on w_2 & P[2,2]
        let mut sc = LinRls::new(3, 0.02);
        let mut df = LinRls::new(3, 0.02);
        for t in 0..200usize {
            let a = if t % 2 == 0 { 1.0 } else { -1.0 };
            let b = if (t / 2) % 2 == 0 { 1.0 } else { -1.0 };
            let x = [1.0, a, b];
            let y = 0.2 + 0.8 * a - 0.6 * b;
            sc.update_with_mode_ex(&x, y, 1.0, false, false);
            df.update_with_mode_ex(&x, y, 1.0, false, true);
        }
        let p22_before = df.p[2 * 3 + 2];
        let w2_before = df.w[2];
        // Now excite ONLY x_1 (with x_2 == 0) while flipping w_1: +0.8 -> -0.8 for 600 steps
        for t in 0..600usize {
            let a = if t % 2 == 0 { 1.0 } else { -1.0 };
            let x = [1.0, a, 0.0];
            let y = 0.2 - 0.8 * a;
            sc.update_with_mode_ex(&x, y, 0.94, false, false);
            df.update_with_mode_ex(&x, y, 0.94, false, true);
        }
        // Scalar RLS explodes P[2,2] all the way to RLS_MAX_DIAG = 10_000
        assert!(sc.p[2 * 3 + 2] > 5_000.0);
        // Directional forgetting flips w_1 cleanly, leaves w_2 & P[2,2] untouched!
        assert!((df.w[1] - (-0.8)).abs() < 1e-3);
        assert!((df.w[2] - w2_before).abs() < 1e-12);
        assert!((df.p[2 * 3 + 2] - p22_before).abs() < 1e-12);

        // 2b. Non-orthogonal Phase 1 (lambda=0.94) + tiny 1e-5 residual noise on x_2:
        //     diag(P) stays strictly <= 1/ridge = 50.0 and never winds up!
        let mut df_no = LinRls::new(3, 0.02);
        for t in 0..200usize {
            let a = if t % 2 == 0 { 1.0 } else { -1.0 };
            let b = if (t / 2) % 2 == 0 { 1.0 } else { -1.0 };
            df_no.update_with_mode_ex(&[1.0, a, b], 0.2 + 0.8 * a - 0.6 * b, 0.94, false, true);
        }
        for t in 0..600usize {
            let a = if t % 2 == 0 { 1.0 } else { -1.0 };
            let eps = if t % 3 == 0 { 1e-5 } else { -1e-5 };
            let x = [1.0, a, eps];
            let y = 0.2 - 0.8 * a;
            df_no.update_with_mode_ex(&x, y, 0.94, false, true);
            for i in 0..3 {
                assert!(df_no.p[i * 3 + i] <= 50.0 + 1e-9);
                assert!(df_no.p[i * 3 + i] >= 0.0);
            }
        }
        assert!(df_no.p[2 * 3 + 2] < 1.0);
        assert!((df_no.w[1] - (-0.8)).abs() < 1e-3);

        // 3. Target scale invariance (1e-3 .. 1e+3) with adaptive + directional
        let mut d_lo = LinRls::new(3, 0.02);
        let mut d_hi = LinRls::new(3, 0.02);
        for t in 0..256usize {
            let a = if t % 2 == 0 { 1.0 } else { -1.0 };
            let b = if (t / 3) % 2 == 0 { 0.5 } else { -0.5 };
            let sgn = if t < 128 { 1.0 } else { -1.0 };
            let x = [1.0, a, b];
            let y = sgn * (0.4 * a - 0.3 * b);
            d_lo.update_with_mode_ex(&x, y * 1e-3, 0.99, true, true);
            d_hi.update_with_mode_ex(&x, y * 1e3, 0.99, true, true);
        }
        assert!((d_lo.beta - d_hi.beta).abs() < 1e-12);
        let qx = [1.0, 0.7, -0.4];
        assert!((d_lo.predict(&qx) * 1e6 - d_hi.predict(&qx)).abs() < 1e-9);
    }

    #[test]
    fn drop_functional_energy_is_gl2_scale_and_rank_deficient_invariant() {
        // 1. Correlated non-zero-mean (x1, x2) -> exact GL(2) shear invariance + scale invariance
        let mut rls = LinRls::new(3, 0.04);
        let mut rls_sc = LinRls::new(3, 0.04);
        let mut rng = 0x1390_dead_beef_u64;
        let mut next = || -> f64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            if (rng & 1) == 0 { -1.0 } else { 1.0 }
        };
        let fx = 1e-3f64;
        let fy = 1e3f64;
        for _ in 0..400 {
            let z1 = next();
            let z2 = next();
            let x1 = 0.5 + 0.6 * z1 + 0.3 * z2;
            let x2 = -0.2 - 0.2 * z1 + 0.8 * z2;
            let y = 0.3 + 0.45 * x1 - 0.30 * x2 + 0.1 * next();
            rls.update_with_mode_ex(&[1.0, x1, x2], y, 0.995, true, true);
            rls_sc.update_with_mode_ex(&[1.0, x1 * fx, x2 * fx], y * fy, 0.995, true, true);
        }
        let s_pre = 0.25;
        let dep_pair = rls.contract_preserving_origin(&[1, 2], &[]);
        let dep_one = rls.contract_preserving_origin(&[1, 2], &[2]);
        assert_eq!(dep_pair.w[0].to_bits(), rls.w[0].to_bits());
        assert_eq!(dep_one.w[0].to_bits(), rls.w[0].to_bits());
        let (opt_pair, ddep_pair, _) =
            rls.drop_perturbation_decomp(&[1, 2], &[1, 2], &[], &dep_pair, None);
        let (opt_one, ddep_one, _) =
            rls.drop_perturbation_decomp(&[1, 2], &[1], &[2], &dep_one, None);
        assert!(ddep_pair + 1e-12 >= opt_pair && ddep_one + 1e-12 >= opt_one);
        let e_pair = rls.drop_deployed_risk(&[1, 2], &[1, 2], &[], &dep_pair, s_pre);
        let e_one = rls.drop_deployed_risk(&[1, 2], &[1], &[2], &dep_one, s_pre);
        assert!(e_pair > 0.05 && e_one > 0.01);

        // Exact covariant scale invariance for BOTH `d_opt` and `d_deploy`
        let mut rls_cov_sc = rls.clone();
        rls_cov_sc.scale_column(1, 1.0 / fx);
        rls_cov_sc.scale_column(2, 1.0 / fx);
        rls_cov_sc.scale_target(fy);
        let dep_pair_sc = rls_cov_sc.contract_preserving_origin(&[1, 2], &[]);
        let dep_one_sc = rls_cov_sc.contract_preserving_origin(&[1, 2], &[2]);
        let e_pair_sc =
            rls_cov_sc.drop_deployed_risk(&[1, 2], &[1, 2], &[], &dep_pair_sc, s_pre * fy * fy);
        let e_one_sc =
            rls_cov_sc.drop_deployed_risk(&[1, 2], &[1], &[2], &dep_one_sc, s_pre * fy * fy);
        assert!((e_pair - e_pair_sc).abs() < 1e-12);
        assert!((e_one - e_one_sc).abs() < 1e-12);

        // Non-orthogonal GL(2) shear T = [[1.3, 0.7], [-0.4, 0.9]] on active subspace [1, 2]:
        let t = [[1.0, 0.0, 0.0], [0.0, 1.3, 0.7], [0.0, -0.4, 0.9]];
        let det = 1.3 * 0.9 - 0.7 * (-0.4);
        let ti = [
            [1.0, 0.0, 0.0],
            [0.0, 0.9 / det, -0.7 / det],
            [0.0, 0.4 / det, 1.3 / det],
        ];
        let mut rls_gl = rls.clone();
        for i in 0..3 {
            rls_gl.w[i] = (0..3).map(|k| ti[k][i] * rls.w[k]).sum();
            for j in 0..3 {
                let mut c_ij = 0.0;
                let mut p_ij = 0.0;
                for a in 0..3 {
                    for b in 0..3 {
                        c_ij += t[i][a] * rls.cov[a * 3 + b] * t[j][b];
                        p_ij += ti[a][i] * rls.p[a * 3 + b] * ti[b][j];
                    }
                }
                rls_gl.cov[i * 3 + j] = c_ij;
                rls_gl.p[i * 3 + j] = p_ij;
            }
        }
        let dep_pair_gl = rls_gl.contract_preserving_origin(&[1, 2], &[]);
        let e_pair_gl = rls_gl.drop_deployed_risk(&[1, 2], &[1, 2], &[], &dep_pair_gl, s_pre);
        assert!(
            (e_pair - e_pair_gl).abs() < 1e-12,
            "GL(2) pair drift: {e_pair} vs {e_pair_gl}"
        );

        // 2. Exact {0, 1} fixed-origin vs Schur-optimal 2x ratio (`0.4050` vs `0.2025`)
        //    and exact machine-precision identity against pointwise recomputation!
        let mut r01 = LinRls::new(2, 1e-6);
        let mut samples = Vec::new();
        for i in 0..256usize {
            let x = if i % 2 == 0 { 0.0 } else { 1.0 };
            let y = 0.9 * x;
            samples.push([1.0, x]);
            r01.update_with_mode_ex(&[1.0, x], y, 1.0, false, false);
        }
        let dep01 = r01.contract_preserving_origin(&[1], &[]);
        assert_eq!(dep01.w[0].to_bits(), r01.w[0].to_bits());
        let (d_opt_01, d_dep_01, _) = r01.drop_perturbation_decomp(&[1], &[1], &[], &dep01, None);
        let pw_mse: f64 = samples
            .iter()
            .map(|p| (dep01.predict(&[1.0]) - r01.predict(p)).powi(2))
            .sum::<f64>()
            / (samples.len() as f64);
        assert!((d_opt_01 - 0.2025).abs() < 1e-4, "d_opt={d_opt_01}");
        assert!((d_dep_01 - 0.4050).abs() < 1e-4, "d_dep={d_dep_01}");
        assert!(
            (d_dep_01 - pw_mse).abs() < 1e-12,
            "pointwise mismatch: {d_dep_01} vs {pw_mse}"
        );

        // 3. Exact rank-deficient duplicate twins (`x1 == x2`)
        let mut rls_dup = LinRls::new(3, 0.04);
        for _ in 0..400 {
            let z = next();
            rls_dup.update_with_mode_ex(&[1.0, z, z], 0.5 + 0.5 * z, 0.995, false, false);
        }
        let dep_keep1 = rls_dup.contract_preserving_origin(&[1, 2], &[2]);
        assert!(rls_dup.drop_deployed_risk(&[1, 2], &[1], &[2], &dep_keep1, 0.25) < 1e-12);
        let mut rls_can = rls_dup.clone();
        rls_can.w[1] = 5.0;
        rls_can.w[2] = -5.0;
        let dep_can0 = rls_can.contract_preserving_origin(&[1, 2], &[]);
        assert!(rls_can.drop_deployed_risk(&[1, 2], &[1, 2], &[], &dep_can0, 0.25) < 1e-12);
        let dep_add0 = rls_dup.contract_preserving_origin(&[1, 2], &[]);
        let e_add = rls_dup.drop_deployed_risk(&[1, 2], &[1, 2], &[], &dep_add0, 0.25);
        assert!((e_add - 0.25).abs() < 0.02, "additive twin energy={e_add}");

        // 4. Mixed-basis absent direction `S_1 = [x, (x + z)/2]` vs `S_2 = [x, z/2]` when `z == 0`
        let mut r_mix = LinRls::new(3, 0.04);
        let mut r_shr = LinRls::new(3, 0.04);
        for _ in 0..400 {
            let x = next();
            let z = next();
            let y = 0.5 + 0.45 * z;
            r_mix.update_with_mode_ex(&[1.0, x, 0.5 * (x + z)], y, 0.995, true, true);
            r_shr.update_with_mode_ex(&[1.0, x, 0.5 * z], y, 0.995, true, true);
        }
        let dep_mix = r_mix.contract_preserving_origin(&[1, 2], &[1]);
        let dep_shr = r_shr.contract_preserving_origin(&[1, 2], &[1]);
        let e_mix = r_mix.drop_deployed_risk(&[1, 2], &[2], &[1], &dep_mix, 0.25);
        let e_shr = r_shr.drop_deployed_risk(&[1, 2], &[2], &[1], &dep_shr, 0.25);
        assert!(e_mix > 0.15 && (e_mix - e_shr).abs() < 1e-3);
        let mut g_mix = vec![0.0; 9];
        let mut g_shr = vec![0.0; 9];
        for step in 1..=64u64 {
            let x = next();
            let eta = (1.0 / (step as f64)).max(0.15);
            let pm = [1.0, x, 0.5 * x];
            let ps = [1.0, x, 0.0];
            for i in 0..3 {
                for j in 0..3 {
                    g_mix[i * 3 + j] = (1.0 - eta) * g_mix[i * 3 + j] + eta * pm[i] * pm[j];
                    g_shr[i * 3 + j] = (1.0 - eta) * g_shr[i * 3 + j] + eta * ps[i] * ps[j];
                }
            }
            let (cm, em) =
                r_mix.drop_functional_exposure(&[1, 2], &[2], &[1], &dep_mix, &g_mix, &pm);
            let (cs, es) =
                r_shr.drop_functional_exposure(&[1, 2], &[2], &[1], &dep_shr, &g_shr, &ps);
            assert!(cm < 1e-12 && !em, "mixed basis leaked exposure: {cm}");
            assert!(cs < 1e-12 && !es, "sheared basis leaked exposure: {cs}");
        }
    }
}
