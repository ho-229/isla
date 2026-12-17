//! Scale-invariant online feature standardization (`OnlineZNorm`) and lightweight
//! $O(d)$ cross-mode residual-feature covariance screening (`ModeScreener`).
//!
//! `ModeScreener` ONLY ranks candidate `ModeGraph` refinements for nomination into
//! `mode_shadows`; every nominated shadow still starts at `n = 0` and must pass
//! strictly prospective `PrequentialTest` validation (`Propose != Validate`).

use super::mode_graph::{ModeGraph, TransInput, TransKey};
use serde::{Deserialize, Serialize};

const MAX_SCREEN_CANDS: usize = 96;
const MIN_SCREEN_OBS: u32 = 40;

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
