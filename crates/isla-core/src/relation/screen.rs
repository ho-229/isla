//! Scale-invariant online feature standardization (`OnlineZNorm`) and lightweight
//! $O(d)$ cross-mode residual-feature covariance screening (`ModeScreener`).
//!
//! `ModeScreener` ONLY ranks candidate `ModeGraph` refinements for nomination into
//! `mode_shadows`; every nominated shadow still starts at `n = 0` and must pass
//! strictly prospective `PrequentialTest` validation (`Propose != Validate`).

use super::affine::{MeanVecBaseline, RlsAffine, vec_mse};
use super::evidence::{DimKey, HypId, Perm, PrequentialTest, SurpriseMonitor, Z_CRIT};
use super::metric::{
    GeoPredicate, SampleRing, build_diag_ball, build_halfspace, build_subspace_quad,
};
use super::mode_graph::{ModeGraph, TransInput, TransKey};
use super::use_site::RLS_RIDGE;
use serde::{Deserialize, Serialize};

const MAX_SCREEN_CANDS: usize = 96;
const MIN_SCREEN_OBS: u32 = 40;
const MAX_SPATIAL_REGIMES: usize = 8;
const MAX_REGIME_SHADOWS: usize = 10;
const MAX_RES_BUF: usize = 240;
const MAX_ANOM_BUF: usize = 128;
const MIN_RES_PROPOSE: usize = 96;
const MIN_ANOM_SAMPLES: usize = 8;
const MIN_REGIME_VAL_N: u32 = 10;
const REGIME_REL_GAIN: f64 = 0.25;
const REGIME_MAX_AGE: u32 = 2400;
const REGIME_RIDGE: f64 = 0.02;
const MIN_PROPOSE_F1: f64 = 0.28;

/// Per-dimension Welford online standardizer (`z_std = clamp((z - mu) / (sd + 1e-3), -4, 4)`).
/// Maintains independent per-dimension sample counts so newly promoted or rotated latch
/// coordinates normalize accurately from their own observations without dilution by global ticks.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct OnlineZNorm {
    counts: Vec<u64>,
    mean: Vec<f64>,
    m2: Vec<f64>,
}

impl OnlineZNorm {
    pub(crate) fn new(dim: usize) -> Self {
        Self {
            counts: vec![0; dim],
            mean: vec![0.0; dim],
            m2: vec![0.0; dim],
        }
    }

    pub(crate) fn resize(&mut self, dim: usize) {
        if self.mean.len() < dim {
            self.counts.resize(dim, 0);
            self.mean.resize(dim, 0.0);
            self.m2.resize(dim, 0.0);
        }
    }

    pub(crate) fn sd(&self, j: usize) -> f64 {
        let nj = self.counts.get(j).copied().unwrap_or(0);
        if j >= self.m2.len() || nj < 4 {
            return 1.0;
        }
        let denom_n = (nj.saturating_sub(1)).max(1) as f64;
        (self.m2[j] / denom_n).max(0.0).sqrt().max(1e-3)
    }

    /// Remove any number of hibernated latch columns (in arbitrary order, handled descending)
    /// and append `append_n` fresh zero-initialized normalizer slots.
    pub(crate) fn drop_cols_and_append(&mut self, drop_cols: &[usize], append_n: usize) {
        let mut cols: Vec<usize> = drop_cols.to_vec();
        cols.sort_unstable();
        cols.dedup();
        for &col in cols.iter().rev() {
            if col < self.mean.len() {
                self.counts.remove(col);
                self.mean.remove(col);
                self.m2.remove(col);
            }
        }
        for _ in 0..append_n {
            self.counts.push(0);
            self.mean.push(0.0);
            self.m2.push(0.0);
        }
    }

    /// Standardize without mutating statistics (safe for read-only queries & prequential steps).
    pub(crate) fn normalize(&self, z: &[f64]) -> Vec<f64> {
        let d = self.mean.len().min(z.len());
        let mut out = Vec::with_capacity(d);
        for j in 0..d {
            let nj = self.counts.get(j).copied().unwrap_or(0);
            let sd = if nj >= 4 {
                let denom_n = (nj.saturating_sub(1)).max(1) as f64;
                (self.m2[j] / denom_n).max(0.0).sqrt()
            } else {
                1.0
            };
            let s = ((z[j] - self.mean[j]) / (sd + 1e-3)).clamp(-4.0, 4.0);
            out.push(s);
        }
        out
    }

    pub(crate) fn update(&mut self, z: &[f64]) {
        self.resize(z.len());
        for (j, &xj) in z.iter().enumerate() {
            self.counts[j] = self.counts[j].saturating_add(1);
            let nf = self.counts[j] as f64;
            let d = xj - self.mean[j];
            self.mean[j] += d / nf;
            self.m2[j] += d * (xj - self.mean[j]);
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ScreenEntry {
    graph: ModeGraph,
    cur_q: u8,
    ns: usize,
    na: usize,
    d: usize,
    /// Counts per `(q, a)` cell (length `ns * na`).
    counts: Vec<f64>,
    /// Residual sum per `(q, a)` cell (length `ns * na`).
    err_sum: Vec<f64>,
    /// Residual-input cross-covariance vector `sum (y - p_main) * z_std` per `(q, a)` (`ns * na * d`).
    cov_sum: Vec<f64>,
}

impl ScreenEntry {
    fn new(graph: ModeGraph, init_q: u8, na: usize, d: usize) -> Self {
        let ns = graph.len();
        let cells = ns * na;
        Self {
            graph,
            cur_q: init_q.min((ns - 1) as u8),
            ns,
            na,
            d,
            counts: vec![0.0; cells],
            err_sum: vec![0.0; cells],
            cov_sum: vec![0.0; cells * d],
        }
    }

    fn step(&mut self, tin: &TransInput<'_>) {
        self.cur_q = self.graph.step(self.cur_q, tin);
    }

    fn reset_cursor(&mut self, init_q: u8) {
        self.cur_q = init_q.min((self.ns - 1) as u8);
    }

    fn observe(&mut self, z_std: &[f64], act_idx: usize, err: f64) {
        let q = (self.cur_q as usize).min(self.ns - 1);
        let a = act_idx.min(self.na - 1);
        let cell = q * self.na + a;
        self.counts[cell] += 1.0;
        self.err_sum[cell] += err;
        let base = cell * self.d;
        for (j, &zj) in z_std.iter().take(self.d).enumerate() {
            self.cov_sum[base + j] += err * zj;
        }
    }

    /// Cross-mode standardized divergence score combining continuous residual-input slope
    /// contrast (`s_{q,a} = E[(y - p_main) z_std | q, a]`) and discrete residual mean contrast.
    fn score(&self) -> f64 {
        let mut best = 0.0f64;
        for a in 0..self.na {
            for q1 in 0..self.ns {
                let c1 = q1 * self.na + a;
                let n1 = self.counts[c1];
                if n1 < 6.0 {
                    continue;
                }
                for q2 in (q1 + 1)..self.ns {
                    let c2 = q2 * self.na + a;
                    let n2 = self.counts[c2];
                    if n2 < 6.0 {
                        continue;
                    }
                    let weight = ((n1 * n2) / (n1 + n2)).sqrt();
                    let dm = (self.err_sum[c1] / n1 - self.err_sum[c2] / n2).abs();
                    let mut sq_cov = 0.0;
                    if self.d > 0 {
                        let b1 = c1 * self.d;
                        let b2 = c2 * self.d;
                        for j in 0..self.d {
                            let d_s = self.cov_sum[b1 + j] / n1 - self.cov_sum[b2 + j] / n2;
                            sq_cov += d_s * d_s;
                        }
                    }
                    let sc = weight * (dm + sq_cov.sqrt());
                    if sc > best {
                        best = sc;
                    }
                }
            }
        }
        best
    }
}

/// Lightweight online screener over 1-move candidate `ModeGraph` refinements.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct ModeScreener {
    entries: Vec<ScreenEntry>,
    obs_count: u32,
    base_ns: usize,
    base_dim: usize,
    keys_hash_len: usize,
}

impl ModeScreener {
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.obs_count = 0;
        self.base_ns = 0;
        self.base_dim = 0;
        self.keys_hash_len = 0;
    }

    pub(crate) fn needs_rebuild(&self, ns: usize, dim: usize, n_keys: usize) -> bool {
        self.entries.is_empty()
            || self.base_ns != ns
            || self.base_dim != dim
            || self.keys_hash_len != n_keys
    }

    pub(crate) fn rebuild(
        &mut self,
        graph: &ModeGraph,
        keys: &[TransKey],
        max_states: usize,
        cont_dim: usize,
        num_actions: usize,
        init_q: u8,
    ) {
        self.entries.clear();
        self.obs_count = 0;
        self.base_ns = graph.len();
        self.base_dim = cont_dim;
        self.keys_hash_len = keys.len();
        if keys.is_empty() || graph.len() >= max_states {
            return;
        }
        let na = num_actions.max(1);
        let cands = graph.candidates(keys, max_states);
        // Prioritize 2-state local splits (graph.len() == base_ns + 1) up to MAX_SCREEN_CANDS.
        let mut splits = Vec::new();
        let mut others = Vec::new();
        for (g, _) in cands {
            if g.len() > graph.len() {
                splits.push(g);
            } else {
                others.push(g);
            }
        }
        for g in splits.into_iter().chain(others).take(MAX_SCREEN_CANDS) {
            self.entries.push(ScreenEntry::new(g, init_q, na, cont_dim));
        }
    }

    pub(crate) fn step_all(&mut self, tin: &TransInput<'_>) {
        for e in &mut self.entries {
            e.step(tin);
        }
    }

    pub(crate) fn reset_cursors(&mut self, init_q: u8) {
        for e in &mut self.entries {
            e.reset_cursor(init_q);
        }
    }

    pub(crate) fn observe(&mut self, z_std: &[f64], act: Option<u16>, err: f64) {
        if self.entries.is_empty() {
            return;
        }
        self.obs_count = self.obs_count.saturating_add(1);
        let a_idx = act.map_or(0, usize::from);
        for e in &mut self.entries {
            e.observe(z_std, a_idx, err);
        }
    }

    pub(crate) fn is_ready(&self) -> bool {
        self.obs_count >= MIN_SCREEN_OBS && !self.entries.is_empty()
    }

    /// Return up to `limit` highest-scoring candidate graphs not already active or recently rejected.
    pub(crate) fn top_candidates(
        &self,
        active: &[ModeGraph],
        rejected: &[ModeGraph],
        limit: usize,
    ) -> Vec<ModeGraph> {
        if !self.is_ready() || limit == 0 {
            return Vec::new();
        }
        let mut scored: Vec<(f64, usize)> = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| !active.contains(&e.graph) && !rejected.contains(&e.graph))
            .map(|(i, e)| (e.score(), i))
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored
            .into_iter()
            .take(limit)
            .filter(|(s, _)| *s > 0.5)
            .map(|(_, i)| self.entries[i].graph.clone())
            .collect()
    }
}

/// Resolve semantic `z_keys` from `live_keys` (returns `None` only if a required latch went dormant).
fn resolve_z_sub(z: &[f64], z_keys: &[DimKey], live_keys: &[DimKey]) -> Option<Vec<f64>> {
    if z_keys.is_empty() {
        return Some(z.to_vec());
    }
    let mut out = Vec::with_capacity(z_keys.len());
    for &k in z_keys {
        let pos = live_keys.iter().position(|&lk| lk == k)?;
        out.push(*z.get(pos)?);
    }
    Some(out)
}

/// Build full-rank action-augmented feature vector `[z_sub, one_hot(act)[1..]]` (action 0 is carried
/// by `RlsAffine`'s intercept column `1.0`, avoiding strict collinearity with the bias term).
fn build_aug_z(z_sub: &[f64], act: Option<u16>, num_actions: usize) -> Vec<f64> {
    let extra = num_actions.saturating_sub(1);
    let mut out = Vec::with_capacity(z_sub.len() + extra);
    out.extend_from_slice(z_sub);
    if extra > 0 {
        let off = out.len();
        out.resize(off + extra, 0.0);
        if let Some(a) = act {
            let ai = usize::from(a);
            if ai >= 1 && ai <= extra {
                out[off + ai - 1] = 1.0;
            }
        }
    }
    out
}

fn keys_for_dims(dims: &[usize], dim_keys: &[DimKey]) -> Vec<DimKey> {
    dims.iter()
        .map(|&j| dim_keys.get(j).copied().unwrap_or(DimKey::Raw(j)))
        .collect()
}

fn vec_cos(a: &[f64], b: &[f64]) -> f64 {
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 { 0.0 } else { dot / denom }
}

/// Coordinate space in which a continuous spatial regime predicate & local residual operate:
/// - `CurrentState`: state-localized physical fields (e.g. spatially varying drag / mud zones) over `z_t`.
/// - `PredNext`: contact / boundary constraints detected where the agent's own free-space
///   extrapolation `base_pred(z_t, a_t)` crosses an obstacle, wall, clamp, or collision manifold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum RegimeSpace {
    #[default]
    CurrentState,
    PredNext,
}

/// Public read-only summary of a promoted continuous spatial regime.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpatialRegimeInfo {
    pub id: HypId,
    pub mode: usize,
    pub space: RegimeSpace,
    pub kind: super::metric::GeoPredKind,
    pub active_dims: Vec<usize>,
    pub updates: u64,
}

/// Promoted `Perm::Predict` continuous-space regime symbol + isolated local affine residual.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct SpatialRegime {
    pub(crate) id: HypId,
    #[serde(default)]
    space: RegimeSpace,
    pub(crate) pred: GeoPredicate,
    pub(crate) dim_keys: Vec<DimKey>,
    #[serde(default)]
    z_keys: Vec<DimKey>,
    in_cell: RlsAffine,
    surp: SurpriseMonitor,
    num_actions: usize,
    out_dim: usize,
}

impl SpatialRegime {
    fn matches(&self, z: &[f64], live_keys: &[DimKey], base_pred: &[f64]) -> bool {
        match self.space {
            RegimeSpace::CurrentState => {
                self.pred.predict_bit_keyed(z, &self.dim_keys, live_keys) == Some(1)
            }
            RegimeSpace::PredNext => {
                base_pred.len() == self.out_dim && self.pred.predict_bit(base_pred) == 1
            }
        }
    }

    fn build_feat(
        &self,
        z: &[f64],
        live_keys: &[DimKey],
        act: Option<u16>,
        base_pred: &[f64],
    ) -> Option<Vec<f64>> {
        if base_pred.len() != self.out_dim {
            return None;
        }
        match self.space {
            RegimeSpace::CurrentState => {
                let z_sub = resolve_z_sub(z, &self.z_keys, live_keys)?;
                Some(build_aug_z(&z_sub, act, self.num_actions))
            }
            RegimeSpace::PredNext => Some(base_pred.to_vec()),
        }
    }

    fn predict(
        &self,
        z: &[f64],
        live_keys: &[DimKey],
        act: Option<u16>,
        base_pred: &[f64],
    ) -> Option<Vec<f64>> {
        let feat = self.build_feat(z, live_keys, act, base_pred)?;
        if self.in_cell.in_dim != feat.len() || self.in_cell.n < (feat.len() as u64 + 2) {
            return None;
        }
        let delta = self.in_cell.predict(&feat);
        Some(
            base_pred
                .iter()
                .zip(delta.iter())
                .map(|(b, d)| b + d)
                .collect(),
        )
    }

    fn observe_live(
        &mut self,
        z: &[f64],
        live_keys: &[DimKey],
        act: Option<u16>,
        base_pred: &[f64],
        tgt: &[f64],
        scale_var: f64,
    ) -> bool {
        let Some(feat) = self.build_feat(z, live_keys, act, base_pred) else {
            return false;
        };
        let fdim = feat.len();
        if self.in_cell.in_dim != fdim {
            self.in_cell = RlsAffine::new(fdim, self.out_dim, REGIME_RIDGE);
            self.surp = SurpriseMonitor::new();
        }
        let delta_tgt: Vec<f64> = tgt
            .iter()
            .zip(base_pred.iter())
            .map(|(t, b)| t - b)
            .collect();
        let mut revoked = false;
        if self.in_cell.n >= (fdim as u64 + 4) {
            let delta_pred = self.in_cell.predict(&feat);
            let pred: Vec<f64> = base_pred
                .iter()
                .zip(delta_pred.iter())
                .map(|(b, d)| b + d)
                .collect();
            let mse = vec_mse(&pred, tgt);
            let base_mse = vec_mse(base_pred, tgt);
            let harm = f64::from(mse > base_mse + 2e-3 * scale_var.max(1e-24));
            if self.surp.observe_binary_capped(harm, 2.0) {
                self.in_cell = RlsAffine::new(fdim, self.out_dim, REGIME_RIDGE);
                self.surp.reset_after_revoke();
                revoked = true;
            }
        }
        self.in_cell.update(&feat, &delta_tgt);
        revoked
    }
}

/// Strictly prospective `Perm::Think` continuous spatial-regime split shadow (`Propose != Validate`).
#[derive(Clone, Debug, Serialize, Deserialize)]
struct RegimeShadow {
    target_mode: usize,
    #[serde(default)]
    space: RegimeSpace,
    pred: GeoPredicate,
    dim_keys: Vec<DimKey>,
    #[serde(default)]
    z_keys: Vec<DimKey>,
    in_cell: RlsAffine,
    in_live_cell: RlsAffine,
    #[serde(default)]
    in_mean: MeanVecBaseline,
    out_cells: Vec<RlsAffine>,
    in_vs_active: PrequentialTest,
    #[serde(default)]
    in_vs_mean: PrequentialTest,
    #[serde(default)]
    in_live_vs_active: PrequentialTest,
    #[serde(default)]
    in_live_vs_mean: PrequentialTest,
    out_vs_active: PrequentialTest,
    age: u32,
    in_hits: u32,
    out_hits: u32,
}

impl RegimeShadow {
    fn new(
        target_mode: usize,
        space: RegimeSpace,
        mut pred: GeoPredicate,
        dim_keys: Vec<DimKey>,
        z_keys: Vec<DimKey>,
        num_actions: usize,
        out_dim: usize,
    ) -> Self {
        pred.locked = true;
        pred.perm = Perm::Think;
        let in_dim = z_keys.len();
        let act_slots = num_actions.max(1);
        let fdim = match space {
            RegimeSpace::CurrentState => in_dim + num_actions.saturating_sub(1),
            RegimeSpace::PredNext => out_dim,
        };
        Self {
            target_mode,
            space,
            pred,
            dim_keys,
            z_keys,
            in_cell: RlsAffine::new(fdim, out_dim, REGIME_RIDGE),
            in_live_cell: RlsAffine::new(fdim, out_dim, REGIME_RIDGE),
            in_mean: MeanVecBaseline::new(out_dim),
            out_cells: (0..act_slots)
                .map(|_| RlsAffine::new(in_dim, out_dim, RLS_RIDGE))
                .collect(),
            in_vs_active: PrequentialTest::default(),
            in_vs_mean: PrequentialTest::default(),
            in_live_vs_active: PrequentialTest::default(),
            in_live_vs_mean: PrequentialTest::default(),
            out_vs_active: PrequentialTest::default(),
            age: 0,
            in_hits: 0,
            out_hits: 0,
        }
    }

    fn matches(&self, z: &[f64], live_keys: &[DimKey], base_pred: &[f64]) -> Option<u8> {
        match self.space {
            RegimeSpace::CurrentState => self.pred.predict_bit_keyed(z, &self.dim_keys, live_keys),
            RegimeSpace::PredNext => {
                (base_pred.len() == self.in_cell.out_dim).then(|| self.pred.predict_bit(base_pred))
            }
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct ResidualSample {
    z: Vec<f64>,
    #[serde(default)]
    pred: Vec<f64>,
    err_sq: f64,
    err_vec: Vec<f64>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct ResidualRing {
    buf: Vec<ResidualSample>,
    idx: usize,
    #[serde(default)]
    anom: Vec<ResidualSample>,
    #[serde(default)]
    anom_idx: usize,
    #[serde(default)]
    typical_err: f64,
    #[serde(default)]
    typical_init: bool,
}

impl ResidualRing {
    fn push(
        &mut self,
        z: &[f64],
        pred: &[f64],
        err_sq: f64,
        err_vec: Vec<f64>,
        min_base: f64,
        allow_anom: bool,
    ) {
        if allow_anom {
            if !self.typical_init {
                self.typical_err = err_sq;
                self.typical_init = true;
            } else if err_sq < self.typical_err {
                self.typical_err = 0.90 * self.typical_err + 0.10 * err_sq;
            } else {
                self.typical_err = 0.98 * self.typical_err
                    + 0.02 * err_sq.min(6.0 * self.typical_err.max(min_base));
            }
        }
        let s = ResidualSample {
            z: z.to_vec(),
            pred: pred.to_vec(),
            err_sq,
            err_vec,
        };
        if allow_anom
            && self.buf.len() >= 48
            && err_sq > (3.5 * self.typical_err).max(1.5 * min_base)
        {
            if self.anom.len() < MAX_ANOM_BUF {
                self.anom.push(s.clone());
            } else {
                self.anom[self.anom_idx] = s.clone();
                self.anom_idx = (self.anom_idx + 1) % MAX_ANOM_BUF;
            }
        }
        if self.buf.len() < MAX_RES_BUF {
            self.buf.push(s);
        } else {
            self.buf[self.idx] = s;
            self.idx = (self.idx + 1) % MAX_RES_BUF;
        }
    }

    fn len(&self) -> usize {
        self.buf.len()
    }

    fn propose_candidates(
        &self,
        d: usize,
        out_dim: usize,
        dim_keys: &[DimKey],
        min_base: f64,
        next_id: &mut u32,
    ) -> Vec<(RegimeSpace, GeoPredicate, Vec<DimKey>)> {
        let buf = &self.buf;
        let anom = &self.anom;
        if buf.len() < MIN_RES_PROPOSE || d == 0 {
            return Vec::new();
        }
        let mut errs: Vec<f64> = buf.iter().map(|s| s.err_sq).collect();
        errs.sort_by(f64::total_cmp);
        let median_err = errs[errs.len() / 2];
        let mean_err = errs.iter().sum::<f64>() / (errs.len() as f64);
        if mean_err <= 2.0 * min_base && anom.len() < MIN_ANOM_SAMPLES {
            return Vec::new();
        }
        let q80 = errs[(errs.len() * 4) / 5];
        let q85 = errs[(errs.len() * 17) / 20];
        let hi_thr = (3.5 * median_err).max(1.5 * min_base);

        let mut hi_pool: Vec<&ResidualSample> = anom
            .iter()
            .filter(|s| s.z.len() >= d && s.pred.len() == out_dim && s.err_sq > hi_thr)
            .collect();
        if hi_pool.len() < MIN_ANOM_SAMPLES {
            for s in buf {
                if s.z.len() >= d && s.pred.len() == out_dim && s.err_sq > hi_thr {
                    hi_pool.push(s);
                }
            }
        }
        let mut scored: Vec<(f64, RegimeSpace, GeoPredicate, Vec<DimKey>)> = Vec::new();

        // Build directional candidates in either `CurrentState` (`z_t`) or `PredNext` (`base_pred`)
        // and let empirical F1 competition select the cleaner space automatically.
        let fit_dir_space = |pos: &[Vec<f64>],
                             neg: &[Vec<f64>],
                             sdim: usize,
                             next_id: &mut u32|
         -> (f64, Vec<(f64, GeoPredicate)>) {
            let mut out = Vec::new();
            let mut top_f1 = 0.0f64;
            if pos.len() < MIN_ANOM_SAMPLES || neg.len() < 24 {
                return (top_f1, out);
            }
            let ring = SampleRing::from_labeled(pos.to_vec(), neg.to_vec());
            let Some((m1, m0, v1, v0, n1, n0)) =
                ring.class_stats_min(sdim, MIN_ANOM_SAMPLES as f64)
            else {
                return (top_f1, out);
            };
            let mut hs = build_halfspace(&ring, sdim, None, &m1, &m0, &v1, &v0, n1, n0, next_id);
            let hs_f1 = hs.refine_threshold_f1(pos, neg, sdim);
            if hs_f1 >= MIN_PROPOSE_F1 {
                top_f1 = top_f1.max(hs_f1);
                out.push((hs_f1, hs));
            }
            if let Some(mut sq) =
                build_subspace_quad(&ring, sdim, None, &m1, &m0, &v1, &v0, false, 3, next_id)
                && sq.sign > 0.0
            {
                let sq_f1 = sq.refine_threshold_f1(pos, neg, sdim);
                if sq_f1 >= MIN_PROPOSE_F1 && sq_f1 >= hs_f1 + 0.08 {
                    top_f1 = top_f1.max(sq_f1);
                    out.push((sq_f1, sq));
                }
            }
            (top_f1, out)
        };

        // Strategy 1: Multi-cluster cosine-coherent residual peeling (up to 6 distinct contact
        // directions so walls, paddle hits, and clamps can be discovered concurrently).
        if hi_pool.len() >= MIN_ANOM_SAMPLES {
            let mut used = vec![false; hi_pool.len()];
            for _ in 0..6 {
                let mut avail: Vec<usize> = (0..hi_pool.len()).filter(|&i| !used[i]).collect();
                if avail.len() < MIN_ANOM_SAMPLES {
                    break;
                }
                avail.sort_by(|&a, &b| hi_pool[b].err_sq.total_cmp(&hi_pool[a].err_sq));
                let top_n = avail.len().min(24);
                let medoid = avail[..top_n]
                    .iter()
                    .copied()
                    .max_by_key(|&a| {
                        avail
                            .iter()
                            .filter(|&&b| vec_cos(&hi_pool[a].err_vec, &hi_pool[b].err_vec) > 0.35)
                            .count()
                    })
                    .unwrap_or(avail[0]);
                let med_vec = &hi_pool[medoid].err_vec;
                let mut pos_z: Vec<Vec<f64>> = Vec::new();
                let mut pos_p: Vec<Vec<f64>> = Vec::new();
                for &idx in &avail {
                    if vec_cos(med_vec, &hi_pool[idx].err_vec) > 0.35 {
                        used[idx] = true;
                        pos_z.push(hi_pool[idx].z[..d].to_vec());
                        pos_p.push(hi_pool[idx].pred.clone());
                    }
                }
                let mut neg_z: Vec<Vec<f64>> = Vec::new();
                let mut neg_p: Vec<Vec<f64>> = Vec::new();
                for s in buf {
                    if s.z.len() >= d
                        && s.pred.len() == out_dim
                        && (s.err_sq <= 2.0 * median_err.max(min_base)
                            || vec_cos(med_vec, &s.err_vec) <= 0.35)
                    {
                        neg_z.push(s.z[..d].to_vec());
                        neg_p.push(s.pred.clone());
                    }
                }
                let (f1_z, cands_z) = fit_dir_space(&pos_z, &neg_z, d, next_id);
                let (f1_p, cands_p) = fit_dir_space(&pos_p, &neg_p, out_dim, next_id);
                if f1_p >= f1_z + 0.05 && !cands_p.is_empty() {
                    for (f1, p) in cands_p {
                        scored.push((f1, RegimeSpace::PredNext, p, Vec::new()));
                    }
                } else {
                    for (f1, p) in cands_z {
                        let pk = keys_for_dims(&p.active_dims, dim_keys);
                        scored.push((f1, RegimeSpace::CurrentState, p, pk));
                    }
                }
            }
        }

        // Strategy 2: Bounded interior (`sign > 0`) spatial anomaly zones in `CurrentState` (`z_t`).
        let mut push_zone = |pos_z: Vec<Vec<f64>>, neg_z: Vec<Vec<f64>>| {
            if pos_z.len() < MIN_ANOM_SAMPLES || neg_z.len() < 24 {
                return;
            }
            let ring = SampleRing::from_labeled(pos_z.clone(), neg_z.clone());
            let Some((m1, m0, v1, v0, _, _)) = ring.class_stats_min(d, MIN_ANOM_SAMPLES as f64)
            else {
                return;
            };
            let mut db = build_diag_ball(&ring, d, None, &m1, &m0, &v1, &v0, next_id);
            let mut db_f1 = 0.0;
            if db.sign > 0.0 {
                db_f1 = db.refine_threshold_f1(&pos_z, &neg_z, d);
                if db_f1 >= MIN_PROPOSE_F1 {
                    let dk = keys_for_dims(&db.active_dims, dim_keys);
                    scored.push((db_f1, RegimeSpace::CurrentState, db, dk));
                }
            }
            if let Some(mut sq) =
                build_subspace_quad(&ring, d, None, &m1, &m0, &v1, &v0, false, 2, next_id)
                && sq.sign > 0.0
            {
                let sq_f1 = sq.refine_threshold_f1(&pos_z, &neg_z, d);
                if sq_f1 >= MIN_PROPOSE_F1 && sq_f1 >= db_f1 + 0.08 {
                    let sk = keys_for_dims(&sq.active_dims, dim_keys);
                    scored.push((sq_f1, RegimeSpace::CurrentState, sq, sk));
                }
            }
        };
        if hi_pool.len() >= MIN_ANOM_SAMPLES {
            let pos_tail: Vec<Vec<f64>> = hi_pool.iter().map(|s| s.z[..d].to_vec()).collect();
            let neg_tail: Vec<Vec<f64>> = buf
                .iter()
                .filter(|s| s.z.len() >= d && s.err_sq <= 2.0 * median_err.max(min_base))
                .map(|s| s.z[..d].to_vec())
                .collect();
            push_zone(pos_tail, neg_tail);
        }
        if median_err > 1.5 * min_base && q85 > 2.2 * median_err {
            let pos_q: Vec<Vec<f64>> = buf
                .iter()
                .filter(|s| s.z.len() >= d && s.err_sq >= q80)
                .map(|s| s.z[..d].to_vec())
                .collect();
            let neg_q: Vec<Vec<f64>> = buf
                .iter()
                .filter(|s| s.z.len() >= d && s.err_sq <= median_err)
                .map(|s| s.z[..d].to_vec())
                .collect();
            push_zone(pos_q, neg_q);
        }
        // Rank proposals by empirical F1 descending so clean boundaries enter shadow slots first.
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored
            .into_iter()
            .map(|(_, sp, p, pk)| (sp, p, pk))
            .collect()
    }

    fn clear(&mut self) {
        self.buf.clear();
        self.idx = 0;
        self.anom.clear();
        self.anom_idx = 0;
        self.typical_err = 0.0;
        self.typical_init = false;
    }

    fn sample_bit(
        s: &ResidualSample,
        space: RegimeSpace,
        pred: &GeoPredicate,
        pkeys: &[DimKey],
        live_keys: &[DimKey],
    ) -> Option<u8> {
        match space {
            RegimeSpace::CurrentState => pred.predict_bit_keyed(&s.z, pkeys, live_keys),
            RegimeSpace::PredNext => (!s.pred.is_empty()).then(|| pred.predict_bit(&s.pred)),
        }
    }

    /// Filter out samples already explained by a newly promoted regime, preserving collected
    /// anomalies for other distinct regimes (e.g. remaining walls / paddle).
    fn retain_unmatched(
        &mut self,
        space: RegimeSpace,
        pred: &GeoPredicate,
        pkeys: &[DimKey],
        live_keys: &[DimKey],
    ) {
        self.anom
            .retain(|s| Self::sample_bit(s, space, pred, pkeys, live_keys) != Some(1));
        self.anom_idx = if self.anom.is_empty() {
            0
        } else {
            self.anom_idx % self.anom.len()
        };
        self.buf
            .retain(|s| Self::sample_bit(s, space, pred, pkeys, live_keys) != Some(1));
        self.idx = if self.buf.is_empty() {
            0
        } else {
            self.idx % self.buf.len()
        };
    }

    fn anom_hits(
        &self,
        space: RegimeSpace,
        pred: &GeoPredicate,
        pkeys: &[DimKey],
        live_keys: &[DimKey],
    ) -> usize {
        self.anom
            .iter()
            .filter(|s| Self::sample_bit(s, space, pred, pkeys, live_keys) == Some(1))
            .count()
    }

    fn fire_rate(
        &self,
        space: RegimeSpace,
        pred: &GeoPredicate,
        pkeys: &[DimKey],
        live_keys: &[DimKey],
    ) -> f64 {
        if self.buf.is_empty() {
            return 0.0;
        }
        let mut hits = 0usize;
        let mut valid = 0usize;
        for s in &self.buf {
            if let Some(b) = Self::sample_bit(s, space, pred, pkeys, live_keys) {
                valid += 1;
                hits += usize::from(b == 1);
            }
        }
        if valid == 0 {
            0.0
        } else {
            hits as f64 / valid as f64
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn co_fire_jaccard(
        &self,
        sa: RegimeSpace,
        a: &GeoPredicate,
        ak: &[DimKey],
        sb: RegimeSpace,
        b: &GeoPredicate,
        bk: &[DimKey],
        live_keys: &[DimKey],
    ) -> f64 {
        let (mut inter, mut union) = (0usize, 0usize);
        for s in self.buf.iter().chain(self.anom.iter()) {
            if let (Some(ba), Some(bb)) = (
                Self::sample_bit(s, sa, a, ak, live_keys),
                Self::sample_bit(s, sb, b, bk, live_keys),
            ) {
                if ba == 1 && bb == 1 {
                    inter += 1;
                }
                if ba == 1 || bb == 1 {
                    union += 1;
                }
            }
        }
        if union == 0 {
            0.0
        } else {
            inter as f64 / union as f64
        }
    }
}

/// Outcome returned when a prospective spatial-regime shadow wins validation.
pub(crate) struct SpatialRegimePromo {
    pub(crate) mode: usize,
    pub(crate) out_cells: Vec<RlsAffine>,
}

/// Residual-driven continuous-space piecewise regime discovery & lifecycle manager.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct SpatialRegimePool {
    per_mode: Vec<Vec<SpatialRegime>>,
    rings: Vec<ResidualRing>,
    shadows: Vec<RegimeShadow>,
    num_actions: usize,
    out_dim: usize,
    tick: u64,
}

impl SpatialRegimePool {
    pub(crate) fn new(n_modes: usize, num_actions: usize, out_dim: usize) -> Self {
        let nm = n_modes.max(1);
        Self {
            per_mode: vec![Vec::new(); nm],
            rings: vec![ResidualRing::default(); nm],
            shadows: Vec::new(),
            num_actions,
            out_dim: out_dim.max(1),
            tick: 0,
        }
    }

    pub(crate) fn resize_modes(&mut self, n_modes: usize) {
        let nm = n_modes.max(1);
        self.per_mode = vec![Vec::new(); nm];
        self.rings = vec![ResidualRing::default(); nm];
        self.shadows.clear();
    }

    pub(crate) fn on_latch_promoted(&mut self, live_keys: &[DimKey]) {
        self.shadows.retain(|s| {
            s.z_keys.iter().all(|k| live_keys.contains(k))
                && s.dim_keys.iter().all(|k| live_keys.contains(k))
        });
        for r in &mut self.rings {
            r.clear();
        }
    }

    pub(crate) fn total_regimes(&self) -> usize {
        self.per_mode.iter().map(Vec::len).sum()
    }

    pub(crate) fn infos(&self) -> Vec<SpatialRegimeInfo> {
        let mut out = Vec::new();
        for (mode, regs) in self.per_mode.iter().enumerate() {
            for r in regs {
                out.push(SpatialRegimeInfo {
                    id: r.id,
                    mode,
                    space: r.space,
                    kind: r.pred.kind,
                    active_dims: r.pred.active_dims.clone(),
                    updates: r.in_cell.n,
                });
            }
        }
        out
    }

    pub(crate) fn match_regime_idx(
        &self,
        q: usize,
        z: &[f64],
        live_keys: &[DimKey],
        base_pred: &[f64],
    ) -> Option<usize> {
        let regs = self.per_mode.get(q)?;
        regs.iter().position(|r| r.matches(z, live_keys, base_pred))
    }

    pub(crate) fn match_regime_id(
        &self,
        q: usize,
        z: &[f64],
        live_keys: &[DimKey],
        base_pred: &[f64],
    ) -> Option<HypId> {
        let idx = self.match_regime_idx(q, z, live_keys, base_pred)?;
        Some(self.per_mode[q][idx].id)
    }

    pub(crate) fn predict_if_matched(
        &self,
        q: usize,
        z: &[f64],
        live_keys: &[DimKey],
        act: Option<u16>,
        base_pred: &[f64],
    ) -> Option<(HypId, Vec<f64>)> {
        let idx = self.match_regime_idx(q, z, live_keys, base_pred)?;
        let reg = &self.per_mode[q][idx];
        let vals = reg.predict(z, live_keys, act, base_pred)?;
        Some((reg.id, vals))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_matched_live(
        &mut self,
        q: usize,
        idx: usize,
        z: &[f64],
        live_keys: &[DimKey],
        act: Option<u16>,
        base_pred: &[f64],
        tgt: &[f64],
        scale_var: f64,
    ) -> bool {
        let rev = if let Some(reg) = self.per_mode.get_mut(q).and_then(|v| v.get_mut(idx)) {
            reg.observe_live(z, live_keys, act, base_pred, tgt, scale_var)
        } else {
            false
        };
        if rev
            && let Some(v) = self.per_mode.get_mut(q)
            && idx < v.len()
        {
            v.remove(idx);
        }
        rev
    }

    /// Record an outside-regime step into prospective shadows and the residual proposal ring.
    /// Returns `(shadow_evals, optional_promotion)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_outside(
        &mut self,
        q: usize,
        z: &[f64],
        dim_keys: &[DimKey],
        act: Option<u16>,
        tgt: &[f64],
        active_pred: &[f64],
        active_loss: f64,
        scale_var: f64,
        min_base: f64,
        allow_propose: bool,
        next_id: &mut u32,
    ) -> (u64, Option<SpatialRegimePromo>) {
        self.tick = self.tick.saturating_add(1);
        if q >= self.per_mode.len() {
            self.resize_modes(q + 1);
        }
        let d = z.len();
        let a_idx = act.map_or(0, usize::from).min(self.num_actions.max(1) - 1);
        let err_vec: Vec<f64> = tgt
            .iter()
            .zip(active_pred.iter())
            .map(|(t, p)| t - p)
            .collect();
        let mut evals = 0u64;
        let mut winner: Option<(usize, f64, bool)> = None;
        for (i, sh) in self.shadows.iter_mut().enumerate() {
            if sh.target_mode != q {
                continue;
            }
            let Some(z_sub) = resolve_z_sub(z, &sh.z_keys, dim_keys) else {
                continue;
            };
            let Some(bit) = sh.matches(z, dim_keys, active_pred) else {
                continue;
            };
            sh.age = sh.age.saturating_add(1);
            evals += 1;
            let sh_d = z_sub.len();
            if bit == 1 {
                sh.in_hits = sh.in_hits.saturating_add(1);
                let mean_loss = vec_mse(&sh.in_mean.predict(), tgt);
                // Path A (live-base residual): validates against the exact live `active_pred`
                // so promoting without replacing base cells satisfies strict `deploy == validate`.
                let live_feat = match sh.space {
                    RegimeSpace::CurrentState => build_aug_z(&z_sub, act, self.num_actions),
                    RegimeSpace::PredNext => active_pred.to_vec(),
                };
                let lfdim = live_feat.len() as u64;
                if sh.in_live_cell.n >= lfdim + 2 && sh.in_mean.n >= 4 {
                    let dp = sh.in_live_cell.predict(&live_feat);
                    let sp: Vec<f64> = active_pred
                        .iter()
                        .zip(dp.iter())
                        .map(|(b, dv)| b + dv)
                        .collect();
                    let sl = vec_mse(&sp, tgt);
                    sh.in_live_vs_active.record(sl, active_loss);
                    sh.in_live_vs_mean.record(sl, mean_loss);
                }
                let delta_live: Vec<f64> = tgt
                    .iter()
                    .zip(active_pred.iter())
                    .map(|(t, b)| t - b)
                    .collect();
                sh.in_live_cell.update(&live_feat, &delta_live);

                // Path B (clean-base joint replacement): validates against `sh.out_cells[a_idx]`
                // and deploys ONLY together with atomic replacement of all `sh.out_cells`.
                if sh.out_cells[a_idx].n >= (sh_d as u64 + 6) {
                    let ref_pred = sh.out_cells[a_idx].predict(&z_sub);
                    let feat = match sh.space {
                        RegimeSpace::CurrentState => build_aug_z(&z_sub, act, self.num_actions),
                        RegimeSpace::PredNext => ref_pred.clone(),
                    };
                    let fdim = feat.len() as u64;
                    if sh.in_cell.n >= fdim + 2 && sh.in_mean.n >= 4 {
                        let dp = sh.in_cell.predict(&feat);
                        let sp: Vec<f64> = ref_pred
                            .iter()
                            .zip(dp.iter())
                            .map(|(b, dv)| b + dv)
                            .collect();
                        let sl = vec_mse(&sp, tgt);
                        sh.in_vs_active.record(sl, active_loss);
                        sh.in_vs_mean.record(sl, mean_loss);
                    }
                    let delta_ref: Vec<f64> = tgt
                        .iter()
                        .zip(ref_pred.iter())
                        .map(|(t, b)| t - b)
                        .collect();
                    sh.in_cell.update(&feat, &delta_ref);
                }
                sh.in_mean.update(tgt);
            } else {
                sh.out_hits = sh.out_hits.saturating_add(1);
                if sh.out_cells[a_idx].n >= (sh_d as u64 + 8) {
                    let sl = vec_mse(&sh.out_cells[a_idx].predict(&z_sub), tgt);
                    sh.out_vs_active.record(sl, active_loss);
                }
                sh.out_cells[a_idx].update(&z_sub, tgt);
            }
            let out_base_mean = if sh.out_vs_active.n > 0 {
                sh.out_vs_active.sum_base / f64::from(sh.out_vs_active.n)
            } else {
                0.0
            };
            let non_degenerate = sh.in_hits < sh.age && sh.out_hits >= 20;
            let clean_base_ready = sh.out_vs_active.n >= 12
                && sh.out_vs_active.mean_d >= -min_base
                && sh.out_cells.iter().all(|c| c.n >= (sh_d as u64 + 3));
            let in_clean_base = if sh.in_vs_active.n > 0 {
                sh.in_vs_active.sum_base / f64::from(sh.in_vs_active.n)
            } else {
                0.0
            };
            let clean_enriched = in_clean_base >= 1.8 * out_base_mean.max(min_base)
                || sh.out_vs_active.rel_reduction() >= 0.15;
            let clean_wins = non_degenerate
                && clean_base_ready
                && clean_enriched
                && sh
                    .in_vs_active
                    .wins_z(MIN_REGIME_VAL_N, REGIME_REL_GAIN, Z_CRIT, min_base)
                && sh
                    .in_vs_mean
                    .wins_z(MIN_REGIME_VAL_N, REGIME_REL_GAIN, Z_CRIT, min_base);

            let in_live_base = if sh.in_live_vs_active.n > 0 {
                sh.in_live_vs_active.sum_base / f64::from(sh.in_live_vs_active.n)
            } else {
                0.0
            };
            let live_enriched = sh.out_vs_active.n < 12
                || in_live_base >= 1.8 * out_base_mean.max(min_base)
                || sh.out_vs_active.rel_reduction() >= 0.15;
            let live_wins = non_degenerate
                && live_enriched
                && sh
                    .in_live_vs_active
                    .wins_z(MIN_REGIME_VAL_N, REGIME_REL_GAIN, Z_CRIT, min_base)
                && sh
                    .in_live_vs_mean
                    .wins_z(MIN_REGIME_VAL_N, REGIME_REL_GAIN, Z_CRIT, min_base);

            if clean_wins {
                let rel = sh.in_vs_active.rel_reduction();
                if winner.is_none_or(|(_, br, _)| rel > br) {
                    winner = Some((i, rel, true));
                }
            } else if live_wins {
                let rel = sh.in_live_vs_active.rel_reduction();
                if winner.is_none_or(|(_, br, _)| rel > br) {
                    winner = Some((i, rel, false));
                }
            }
        }

        if let Some((idx, _, use_clean_out)) = winner {
            let mut chosen = self.shadows.remove(idx);
            chosen.pred.perm = Perm::Predict;
            chosen.pred.locked = true;
            // Strict `deploy == validate`: `in_cell` matches whichever base model is deployed.
            let (in_cell, out_cells) = if use_clean_out {
                (chosen.in_cell, chosen.out_cells)
            } else {
                (chosen.in_live_cell, Vec::new())
            };
            let chosen_space = chosen.space;
            let chosen_pred = chosen.pred.clone();
            let chosen_keys = chosen.dim_keys.clone();
            let reg = SpatialRegime {
                id: chosen.pred.id,
                space: chosen.space,
                pred: chosen.pred,
                dim_keys: chosen.dim_keys,
                z_keys: chosen.z_keys,
                in_cell,
                surp: SurpriseMonitor::new(),
                num_actions: self.num_actions,
                out_dim: self.out_dim,
            };
            if self.per_mode[q].len() < MAX_SPATIAL_REGIMES {
                self.per_mode[q].push(reg);
            }
            // Keep disjoint sibling shadows alive (e.g. other walls / paddle); drop only overlapping ones.
            let ring_ref = &self.rings[q];
            self.shadows.retain(|s| {
                s.target_mode != q
                    || ring_ref.co_fire_jaccard(
                        chosen_space,
                        &chosen_pred,
                        &chosen_keys,
                        s.space,
                        &s.pred,
                        &s.dim_keys,
                        dim_keys,
                    ) < 0.25
            });
            self.rings[q].retain_unmatched(chosen_space, &chosen_pred, &chosen_keys, dim_keys);
            return (evals, Some(SpatialRegimePromo { mode: q, out_cells }));
        }

        self.shadows.retain(|sh| {
            sh.age < REGIME_MAX_AGE
                && !(sh.age >= 600 && sh.in_hits < 3)
                && !sh.in_vs_active.clearly_loses(24)
        });

        let _ = scale_var;
        self.rings[q].push(
            z,
            active_pred,
            active_loss,
            err_vec,
            min_base,
            allow_propose,
        );

        if allow_propose
            && self.per_mode[q].len() < MAX_SPATIAL_REGIMES
            && self.shadows.len() < MAX_REGIME_SHADOWS
            && self.tick.is_multiple_of(32)
            && self.rings[q].len() >= MIN_RES_PROPOSE
        {
            self.propose_for_mode(q, d, dim_keys, min_base, next_id);
        }
        (evals, None)
    }

    fn propose_for_mode(
        &mut self,
        q: usize,
        d: usize,
        dim_keys: &[DimKey],
        min_base: f64,
        next_id: &mut u32,
    ) {
        let candidates =
            self.rings[q].propose_candidates(d, self.out_dim, dim_keys, min_base, next_id);
        let z_keys: Vec<DimKey> = (0..d)
            .map(|j| dim_keys.get(j).copied().unwrap_or(DimKey::Raw(j)))
            .collect();
        for (space, pred, pkeys) in candidates {
            if self.shadows.len() >= MAX_REGIME_SHADOWS {
                break;
            }
            let rate = self.rings[q].fire_rate(space, &pred, &pkeys, dim_keys);
            let anom_ok = self.rings[q].anom_hits(space, &pred, &pkeys, dim_keys) >= 4;
            if rate > 0.35 || (rate < 0.004 && !anom_ok) {
                continue;
            }
            let dup_existing = self.per_mode[q].iter().any(|r| {
                self.rings[q].co_fire_jaccard(
                    r.space,
                    &r.pred,
                    &r.dim_keys,
                    space,
                    &pred,
                    &pkeys,
                    dim_keys,
                ) >= 0.35
            });
            let dup_shadow = self.shadows.iter().any(|s| {
                s.target_mode == q
                    && self.rings[q].co_fire_jaccard(
                        s.space,
                        &s.pred,
                        &s.dim_keys,
                        space,
                        &pred,
                        &pkeys,
                        dim_keys,
                    ) >= 0.35
            });
            if dup_existing || dup_shadow {
                continue;
            }
            self.shadows.push(RegimeShadow::new(
                q,
                space,
                pred,
                pkeys,
                z_keys.clone(),
                self.num_actions,
                self.out_dim,
            ));
        }
    }
}
