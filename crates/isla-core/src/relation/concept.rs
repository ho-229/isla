//! Version-immutable multi-concept library (`ConceptLibrary`) over unified workspace
//! `z_t = [cont_t, latches_t]`.
//!
//! Separates three distinct questions cleanly:
//! 1. *Is a concept definition preserved?* -> Mature concepts freeze (`locked = true`) and
//!    are never mutated in-place.
//! 2. *Can a concept evolve?* -> Derived children (`v2`, `parent = Some(v1.id)`) refine
//!    independently as shadows and coexist alongside `v1` without disturbing other use-sites.
//! 3. *Is a concept authorized at use-site `q`?* -> Controlled externally by per-(mode, concept)
//!    `ConceptBinding` gates in `RelationAgent`.

use super::evidence::{ActionOutcomeStats, HypId, Perm, PrequentialTest, REL_GAIN};
use super::metric::{
    GeoPredKind, GeoPredicate, MIN_PROPOSE_BUF, SampleRing, brier, build_diag_ball,
    build_halfspace, build_iso_ball,
};
use serde::{Deserialize, Serialize};

pub const MAX_CONCEPTS: usize = 16;
const MAX_GEO_SHADOWS: usize = 8;
const GEO_MIN_N: u32 = 40;
const GEO_MAX_AGE: u32 = 320;
const DEDUP_AGREE_HI: f64 = 0.92;
const DEDUP_AGREE_LO: f64 = 0.08;

/// Public read-only summary of a stored concept version in `ConceptLibrary`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConceptInfo {
    pub id: HypId,
    pub family_id: HypId,
    pub version: u32,
    pub parent: Option<HypId>,
    pub kind: GeoPredKind,
    pub frozen: bool,
    pub active_dims: Vec<usize>,
}

/// Stored concept entry inside `ConceptLibrary`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ConceptEntry {
    pub(crate) pred: GeoPredicate,
    pub(crate) origin_mode: Option<usize>,
    pub(crate) created_tick: u64,
    pub(crate) last_used_tick: u64,
}

impl ConceptEntry {
    pub(crate) fn id(&self) -> HypId {
        self.pred.id
    }

    pub(crate) fn info(&self) -> ConceptInfo {
        ConceptInfo {
            id: self.pred.id,
            family_id: self.pred.family_id,
            version: self.pred.version,
            parent: self.pred.parent,
            kind: self.pred.kind,
            frozen: self.pred.locked,
            active_dims: self.pred.active_dims.clone(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ConceptShadow {
    target_mode: usize,
    pred: GeoPredicate,
    bit_outcomes: [ActionOutcomeStats; 2],
    base_n: u64,
    base_sum: f64,
    vs_base: PrequentialTest,
    vs_active: PrequentialTest,
}

impl ConceptShadow {
    fn new(target_mode: usize, pred: GeoPredicate) -> Self {
        Self {
            target_mode,
            pred,
            bit_outcomes: [ActionOutcomeStats::default(), ActionOutcomeStats::default()],
            base_n: 0,
            base_sum: 0.0,
            vs_base: PrequentialTest::default(),
            vs_active: PrequentialTest::default(),
        }
    }

    fn base_prob(&self) -> f64 {
        (self.base_sum + 1.0) / (self.base_n as f64 + 2.0)
    }

    /// Contract-matched prediction: in action-control mode (`source_action.is_some()`),
    /// evaluate using the 1-bit partition outcome estimate (identical to deployed `ConceptBinding`);
    /// in pure classification (`source_action.is_none()`), evaluate continuous `predict_prob`.
    fn eval_prob(&self, z: &[f64]) -> (f64, usize) {
        let bit = usize::from(self.pred.predict_bit(z) != 0);
        if self.pred.source_action.is_some() {
            let st = &self.bit_outcomes[bit];
            let p = if st.n_eff < 1.0 {
                0.5
            } else {
                st.mean.clamp(0.0, 1.0)
            };
            (p, bit)
        } else {
            (self.pred.predict_prob(z), bit)
        }
    }
}

/// Outcome of one prequential observation step on `ConceptLibrary`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConceptStepOutcome {
    None,
    Promoted {
        id: HypId,
        parent: Option<HypId>,
        evicted: Option<HypId>,
    },
    BindExisting(HypId),
}

/// Bounded version-immutable library of coexisting continuous geometric concepts.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ConceptLibrary {
    dim: usize,
    act_slots: usize,
    isotropic_only: bool,
    concepts: Vec<ConceptEntry>,
    shadows: Vec<ConceptShadow>,
    rings: Vec<Vec<SampleRing>>,
    tick: u64,
    base_n: u64,
    base_sum: f64,
    pub(crate) promoted_count: u64,
}

impl ConceptLibrary {
    pub(crate) fn new(dim: usize, num_actions: usize, isotropic_only: bool) -> Self {
        let act_slots = num_actions.max(1);
        Self {
            dim,
            act_slots,
            isotropic_only,
            concepts: Vec::new(),
            shadows: Vec::new(),
            rings: vec![(0..act_slots).map(|_| SampleRing::new()).collect()],
            tick: 0,
            base_n: 0,
            base_sum: 0.0,
            promoted_count: 0,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.concepts.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.concepts.is_empty()
    }

    pub(crate) fn ids(&self) -> Vec<HypId> {
        self.concepts.iter().map(ConceptEntry::id).collect()
    }

    pub(crate) fn infos(&self) -> Vec<ConceptInfo> {
        self.concepts.iter().map(ConceptEntry::info).collect()
    }

    pub(crate) fn get(&self, id: HypId) -> Option<&GeoPredicate> {
        self.concepts
            .iter()
            .find(|c| c.pred.id == id)
            .map(|c| &c.pred)
    }

    pub(crate) fn touch(&mut self, id: HypId, tick: u64) {
        if let Some(c) = self.concepts.iter_mut().find(|c| c.pred.id == id) {
            c.last_used_tick = tick;
        }
    }

    pub(crate) fn eval_bits(&self, z: &[f64]) -> Vec<(HypId, u8)> {
        self.concepts
            .iter()
            .map(|c| (c.pred.id, c.pred.predict_bit(z)))
            .collect()
    }

    pub(crate) fn predict_prob_of(&self, id: Option<HypId>, z: &[f64]) -> f64 {
        if let Some(cid) = id
            && let Some(p) = self.get(cid)
        {
            return p.predict_prob(z);
        }
        (self.base_sum + 1.0) / (self.base_n as f64 + 2.0)
    }

    pub(crate) fn expand_dim(&mut self, new_dim: usize) {
        if new_dim == self.dim {
            return;
        }
        self.dim = new_dim;
        self.shadows.clear();
        for mode_rings in &mut self.rings {
            for r in mode_rings {
                r.clear();
            }
        }
    }

    pub(crate) fn resize_modes(&mut self, n_modes: usize) {
        let nm = n_modes.max(1);
        if self.rings.len() != nm {
            for c in &mut self.concepts {
                c.origin_mode = None;
            }
        }
        self.rings = (0..nm)
            .map(|_| (0..self.act_slots).map(|_| SampleRing::new()).collect())
            .collect();
        self.shadows.clear();
    }

    pub(crate) fn clear_mode_rings(&mut self, q: usize) {
        if let Some(mr) = self.rings.get_mut(q) {
            for r in mr {
                r.clear();
            }
        }
        self.shadows.retain(|s| s.target_mode != q);
    }

    pub(crate) fn export_predicates(&self) -> Vec<GeoPredicate> {
        self.concepts.iter().map(|c| c.pred.clone()).collect()
    }

    /// Import external concepts strictly as frozen `Perm::Think` library entries (zero pre-bound
    /// action authority; fresh monotonic `HypId`s assigned to guarantee local identity isolation).
    pub(crate) fn import_predicates(
        &mut self,
        preds: &[GeoPredicate],
        tick: u64,
        next_id: &mut u32,
    ) -> Vec<HypId> {
        let mut added = Vec::new();
        for src in preds {
            if self.concepts.len() >= MAX_CONCEPTS {
                break;
            }
            *next_id += 1;
            let nid = HypId(*next_id);
            let mut p = src.clone();
            p.id = nid;
            p.family_id = nid;
            p.version = 1;
            p.parent = None;
            p.perm = Perm::Think;
            p.locked = true;
            self.concepts.push(ConceptEntry {
                pred: p,
                origin_mode: None,
                created_tick: tick,
                last_used_tick: tick,
            });
            added.push(nid);
        }
        added
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_for_mode(
        &mut self,
        q: usize,
        active_cid: Option<HypId>,
        active_loss: f64,
        active_brier: f64,
        z: &[f64],
        act: Option<u16>,
        y: f64,
        allow_freeze: bool,
        protected: &[HypId],
        next_id: &mut u32,
    ) -> (ConceptStepOutcome, u64, u64) {
        self.tick = self.tick.saturating_add(1);
        if q >= self.rings.len() {
            self.resize_modes(q + 1);
        }
        let ring_idx = act.map_or(0, usize::from).min(self.act_slots - 1);
        let mut evals_spent = 0u64;
        let mut proposals_made = 0u64;

        let mut winner: Option<usize> = None;
        let mut best_gain = 0.0f64;
        let mut best_is_child = false;
        for (i, sh) in self.shadows.iter_mut().enumerate() {
            if sh.target_mode != q || sh.pred.source_action != act {
                continue;
            }
            evals_spent += 1;
            let (cp, bit) = sh.eval_prob(z);
            let bp = sh.base_prob();
            let warmed = sh.pred.source_action.is_none() || sh.bit_outcomes[bit].n_eff >= 1.0;
            if warmed {
                let cl = brier(cp, y);
                let bl = brier(bp, y);
                sh.vs_base.record(cl, bl);
                sh.vs_active.record(cl, active_loss);
            }
            sh.bit_outcomes[bit].update(y);
            sh.pred.update(z, y, false);
            sh.base_n += 1;
            sh.base_sum += y;
            if sh.vs_base.wins(GEO_MIN_N, REL_GAIN) && sh.vs_active.wins(GEO_MIN_N, REL_GAIN) {
                let g = sh.vs_active.rel_reduction();
                let is_child = sh.pred.parent.is_some();
                let beats = if winner.is_none() {
                    true
                } else if is_child && !best_is_child {
                    g + 0.015 >= best_gain
                } else if !is_child && best_is_child {
                    g > best_gain + 0.015
                } else {
                    g > best_gain
                };
                if beats {
                    best_gain = g;
                    best_is_child = is_child;
                    winner = Some(i);
                }
            }
        }

        if let Some(idx) = winner {
            let mut chosen = self.shadows.remove(idx).pred;
            let ring = &self.rings[q][ring_idx];
            let dup = self.concepts.iter().find(|c| {
                Some(c.pred.id) != chosen.parent
                    && ring
                        .agreement_rate(&c.pred, &chosen)
                        .is_some_and(|r| !(DEDUP_AGREE_LO..DEDUP_AGREE_HI).contains(&r))
            });
            if let Some(existing) = dup {
                let eid = existing.pred.id;
                self.shadows.retain(|s| s.target_mode != q);
                self.touch(eid, self.tick);
                return (ConceptStepOutcome::BindExisting(eid), evals_spent, 0);
            }

            let evicted = self.ensure_capacity(protected);
            chosen.perm = Perm::Predict;
            let cid = chosen.id;
            let parent = chosen.parent;
            // Single-update invariant: `chosen` already updated on `(z, y)` inside the shadow loop.
            self.concepts.push(ConceptEntry {
                pred: chosen,
                origin_mode: Some(q),
                created_tick: self.tick,
                last_used_tick: self.tick,
            });
            self.shadows.retain(|s| s.target_mode != q);
            self.promoted_count = self.promoted_count.saturating_add(1);
            return (
                ConceptStepOutcome::Promoted {
                    id: cid,
                    parent,
                    evicted,
                },
                evals_spent,
                0,
            );
        }

        self.shadows.retain(|sh| {
            sh.vs_base.n < GEO_MAX_AGE
                && !(sh.vs_base.clearly_loses(80) || sh.vs_active.clearly_loses(80))
        });

        if let Some(cid) = active_cid
            && let Some(entry) = self.concepts.iter_mut().find(|c| c.pred.id == cid)
        {
            entry.last_used_tick = self.tick;
            let owner_ok = !allow_freeze || entry.origin_mode == Some(q);
            if owner_ok && entry.pred.source_action == act && !entry.pred.locked {
                entry.pred.update(z, y, allow_freeze);
            }
        }

        self.base_n += 1;
        self.base_sum += y;
        let active_frozen = active_cid
            .and_then(|id| self.get(id))
            .is_some_and(|p| p.locked);
        let need_new = active_cid.is_none()
            || active_brier > 0.08
            || (!active_frozen && self.rings[q][ring_idx].brier_ema > 0.08);
        if need_new {
            self.rings[q][ring_idx].push(z, self.dim, y, active_loss);
        }
        if self.tick.is_multiple_of(32)
            && self.rings[q][ring_idx].len() >= MIN_PROPOSE_BUF
            && self.shadows.len() < MAX_GEO_SHADOWS
            && need_new
        {
            proposals_made = self.propose_for_mode(q, ring_idx, active_cid, act, next_id);
        }
        (ConceptStepOutcome::None, evals_spent, proposals_made)
    }

    fn ensure_capacity(&mut self, protected: &[HypId]) -> Option<HypId> {
        if self.concepts.len() < MAX_CONCEPTS {
            return None;
        }
        let victim = self
            .concepts
            .iter()
            .enumerate()
            .filter(|(_, c)| !protected.contains(&c.pred.id))
            .min_by_key(|(_, c)| c.last_used_tick)
            .map(|(i, _)| i)?;
        let removed = self.concepts.remove(victim);
        Some(removed.pred.id)
    }

    fn propose_for_mode(
        &mut self,
        q: usize,
        ring_idx: usize,
        active_cid: Option<HypId>,
        source_action: Option<u16>,
        next_id: &mut u32,
    ) -> u64 {
        let d = self.dim;
        if d == 0 {
            return 0;
        }
        let mut added = 0u64;

        // 1. Derived child evolution (`v1 -> v2`) if a frozen parent is active but has residual error.
        let mut parent_hs_dims: Option<Vec<usize>> = None;
        if let Some(pid) = active_cid
            && let Some(parent_pred) = self.get(pid).cloned()
            && parent_pred.locked
        {
            if parent_pred.kind == GeoPredKind::Halfspace {
                parent_hs_dims = Some(parent_pred.active_dims.clone());
            }
            let already = self.shadows.iter().any(|s| {
                s.target_mode == q
                    && s.pred.source_action == source_action
                    && s.pred.parent == Some(pid)
            });
            if !already && self.shadows.len() < MAX_GEO_SHADOWS {
                *next_id += 1;
                let flip = self.rings[q][ring_idx].needs_polarity_flip(&parent_pred);
                let mut child = parent_pred.derive_child(HypId(*next_id), source_action, flip);
                self.rings[q][ring_idx].prefit_child(&mut child, 3);
                self.shadows.push(ConceptShadow::new(q, child));
                added += 1;
            }
        }

        // 2. Fresh proposals from `(q, act)` ring buffer (`Propose != Validate`).
        let Some((m1, m0, v1, v0, n1, n0)) = self.rings[q][ring_idx].class_stats(d) else {
            return added;
        };

        if self.isotropic_only {
            if self.shadows.len() < MAX_GEO_SHADOWS
                && !self.shadows.iter().any(|s| {
                    s.target_mode == q
                        && s.pred.kind == GeoPredKind::IsoBall
                        && s.pred.source_action == source_action
                        && s.pred.parent.is_none()
                })
            {
                let iso = build_iso_ball(
                    &self.rings[q][ring_idx],
                    d,
                    source_action,
                    &m1,
                    &m0,
                    &v1,
                    &v0,
                    next_id,
                );
                self.shadows.push(ConceptShadow::new(q, iso));
                added += 1;
            }
            return added;
        }

        if self.shadows.len() < MAX_GEO_SHADOWS
            && !self.shadows.iter().any(|s| {
                s.target_mode == q
                    && s.pred.kind == GeoPredKind::Halfspace
                    && s.pred.source_action == source_action
                    && s.pred.parent.is_none()
            })
        {
            let mut hs = build_halfspace(d, source_action, &m1, &m0, &v1, &v0, n1, n0, next_id);
            self.rings[q][ring_idx].prefit_child(&mut hs, 2);
            let mut same_as_active = parent_hs_dims
                .as_ref()
                .is_some_and(|pdims| *pdims == hs.active_dims);
            // If an existing frozen library Halfspace's subspace is contained in `hs.active_dims`,
            // also propose a clean subspace-preserving derived child (`v + 1`) to compete fairly.
            if let Some(lib_parent) = self
                .concepts
                .iter()
                .find(|c| {
                    c.pred.locked
                        && c.pred.kind == GeoPredKind::Halfspace
                        && !c.pred.active_dims.is_empty()
                        && c.pred
                            .active_dims
                            .iter()
                            .all(|dim| hs.active_dims.contains(dim))
                })
                .map(|c| c.pred.clone())
            {
                if lib_parent.active_dims == hs.active_dims {
                    same_as_active = true;
                }
                let pid = lib_parent.id;
                let has_child = self.shadows.iter().any(|s| {
                    s.target_mode == q
                        && s.pred.source_action == source_action
                        && s.pred.parent == Some(pid)
                });
                if !has_child && self.shadows.len() < MAX_GEO_SHADOWS {
                    *next_id += 1;
                    let flip = self.rings[q][ring_idx].needs_polarity_flip(&lib_parent);
                    let mut child = lib_parent.derive_child(HypId(*next_id), source_action, flip);
                    self.rings[q][ring_idx].prefit_child(&mut child, 3);
                    self.shadows.push(ConceptShadow::new(q, child));
                    added += 1;
                }
            }
            if !same_as_active && self.shadows.len() < MAX_GEO_SHADOWS {
                self.shadows.push(ConceptShadow::new(q, hs));
                added += 1;
            }
        }

        if self.shadows.len() < MAX_GEO_SHADOWS
            && !self.shadows.iter().any(|s| {
                s.target_mode == q
                    && s.pred.kind == GeoPredKind::DiagBall
                    && s.pred.source_action == source_action
                    && s.pred.parent.is_none()
            })
        {
            let db = build_diag_ball(
                &self.rings[q][ring_idx],
                d,
                source_action,
                &m1,
                &m0,
                &v1,
                &v0,
                next_id,
            );
            self.shadows.push(ConceptShadow::new(q, db));
            added += 1;
        }
        added
    }
}
