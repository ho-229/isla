//! Finite-capacity reversible working-memory latch bank (`LatchBank`) with active working slots
//! (`<= MAX_LATCHES`), dormant archival (`<= MAX_DORMANT_LATCHES`), dormant-first reactivation
//! preserving original `HypId`, and semantically stable `DimKey` generation.

use super::affine::{LatchSpec, RlsAffine, vec_mse};
use super::evidence::{Dep, DimKey, HypId, MIN_PROSP_N, Perm, PrequentialTest, REL_GAIN};
use super::use_site::RLS_RIDGE;
use crate::expr::next_u32;
use serde::{Deserialize, Serialize};

pub(crate) const MAX_LATCHES: usize = 4;
const MAX_DORMANT_LATCHES: usize = 12;
pub(crate) const MAX_LATCH_SHADOWS: usize = 18;
const SHADOW_MAX_AGE: u32 = 360;
const SHADOW_FAIL_AGE: u32 = 48;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct LatchHyp {
    id: HypId,
    version: u32,
    spec: LatchSpec,
    perm: Perm,
    #[serde(default)]
    last_useful_tick: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct LatchShadow {
    spec: LatchSpec,
    deps: Vec<Dep>,
    cand: Vec<RlsAffine>,
    base: Vec<RlsAffine>,
    act_slots: usize,
    vs_base: PrequentialTest,
    vs_main: PrequentialTest,
    val: f64,
    has_val: bool,
}

/// Outcome of a promoted latch shadow (append or capacity-replacing swap with hibernated victim).
pub(crate) struct LatchPromotion {
    pub(crate) is_reactivated: bool,
    pub(crate) evicted: Option<(usize, HypId)>,
    pub(crate) initial_val: f64,
    pub(crate) cand: Vec<RlsAffine>,
    pub(crate) act_slots: usize,
}

/// Reversible finite-capacity continuous latch bank (`Active <-> Dormant -> Evict`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct LatchBank {
    active: Vec<LatchHyp>,
    #[serde(default)]
    dormant: Vec<LatchHyp>,
    shadows: Vec<LatchShadow>,
}

impl LatchBank {
    pub(crate) fn active_len(&self) -> usize {
        self.active.len()
    }

    pub(crate) fn dormant_len(&self) -> usize {
        self.dormant.len()
    }

    pub(crate) fn shadow_len(&self) -> usize {
        self.shadows.len()
    }

    pub(crate) fn shadows_empty(&self) -> bool {
        self.shadows.is_empty()
    }

    pub(crate) fn clear_shadows(&mut self) {
        self.shadows.clear();
    }

    pub(crate) fn active_ids(&self) -> Vec<HypId> {
        self.active.iter().map(|l| l.id).collect()
    }

    pub(crate) fn deps(&self) -> Vec<Dep> {
        self.active
            .iter()
            .map(|l| Dep {
                id: l.id,
                version: l.version,
            })
            .collect()
    }

    pub(crate) fn workspace_dim_keys(&self, cont_dim: usize) -> Vec<DimKey> {
        let mut keys = Vec::with_capacity(cont_dim + self.active.len());
        for j in 0..cont_dim {
            keys.push(DimKey::Raw(j));
        }
        for l in &self.active {
            keys.push(DimKey::Latch(l.id));
        }
        keys
    }

    pub(crate) fn next_vals_ro(&self, cur: &[f64], cont: &[f64], disc: &[u8]) -> Vec<f64> {
        let mut lvals = cur.to_vec();
        for (i, lh) in self.active.iter().enumerate() {
            if i < lvals.len() && lh.spec.matches(disc) {
                lvals[i] = lh.spec.extract(cont);
            }
        }
        lvals
    }

    pub(crate) fn advance_vals(&self, cur: &mut [f64], cont: &[f64], disc: &[u8]) {
        for (i, lh) in self.active.iter().enumerate() {
            if i < cur.len() && lh.spec.matches(disc) {
                cur[i] = lh.spec.extract(cont);
            }
        }
    }

    pub(crate) fn advance_shadows(&mut self, cont: &[f64], disc: &[u8]) {
        for ls in &mut self.shadows {
            if ls.spec.matches(disc) {
                ls.val = ls.spec.extract(cont);
                ls.has_val = true;
            }
        }
    }

    pub(crate) fn reset_shadow_vals(&mut self) {
        for ls in &mut self.shadows {
            ls.val = 0.0;
            ls.has_val = false;
        }
    }

    pub(crate) fn snapshot_shadow_vals(&self) -> Vec<(LatchSpec, f64)> {
        self.shadows.iter().map(|ls| (ls.spec, ls.val)).collect()
    }

    pub(crate) fn purge_stale(&mut self, ns: usize, live_deps: &[Dep]) {
        self.shadows.retain(|ls| {
            ls.cand.len() == ns * ls.act_slots && ls.deps.iter().all(|dep| live_deps.contains(dep))
        });
    }

    pub(crate) fn refresh_usefulness<F>(&mut self, tick: u64, mut is_useful: F)
    where
        F: FnMut(usize, HypId) -> bool,
    {
        for (i, lh) in self.active.iter_mut().enumerate() {
            if is_useful(i, lh.id) {
                lh.last_useful_tick = tick;
            }
        }
    }

    /// Evaluate and advance latch shadows; when a shadow wins at capacity, hibernates the
    /// least-recently-useful unprotected active latch into `dormant` and promotes/reactivates.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_shadows<V>(
        &mut self,
        z: &[f64],
        q: usize,
        ns: usize,
        cont_dim: usize,
        binary: bool,
        shadow_vals: &[(LatchSpec, f64)],
        act: Option<u16>,
        tgt: &[f64],
        main_loss: f64,
        min_base: f64,
        tick: u64,
        next_id: &mut u32,
        victim_score: V,
    ) -> (u64, Option<LatchPromotion>)
    where
        V: Fn(usize, HypId) -> (bool, f64),
    {
        let expected_in = cont_dim + self.active.len();
        if z.len() != expected_in {
            return (0, None);
        }
        let mut winner: Option<usize> = None;
        let mut best_rel = 0.0;
        let mut evals = 0u64;
        for (i, ls) in self.shadows.iter_mut().enumerate() {
            let a_idx = act.map_or(0, usize::from).min(ls.act_slots - 1);
            let slot_idx = q * ls.act_slots + a_idx;
            if ls.cand.len() != ns * ls.act_slots || slot_idx >= ls.cand.len() {
                continue;
            }
            evals += 1;
            let sval = shadow_vals
                .iter()
                .find(|(sp, _)| *sp == ls.spec)
                .map_or(ls.val, |(_, v)| *v);
            let mut z_ext = z.to_vec();
            z_ext.push(sval);
            let cp = ls.cand[slot_idx].predict(&z_ext);
            let bp = ls.base[slot_idx].predict(z);
            let (cl, bl) = if binary {
                let y = tgt[0];
                let pc = cp[0].clamp(0.0, 1.0);
                let pb = bp[0].clamp(0.0, 1.0);
                ((y - pc) * (y - pc), (y - pb) * (y - pb))
            } else {
                (vec_mse(&cp, tgt), vec_mse(&bp, tgt))
            };
            ls.vs_base.record(cl, bl);
            ls.vs_main.record(cl, main_loss);
            ls.cand[slot_idx].update(&z_ext, tgt);
            ls.base[slot_idx].update(z, tgt);
            if ls.vs_base.wins_scaled(MIN_PROSP_N, REL_GAIN, min_base)
                && ls.vs_main.wins_scaled(MIN_PROSP_N, REL_GAIN, min_base)
            {
                let r = ls.vs_base.rel_reduction();
                if r > best_rel {
                    best_rel = r;
                    winner = Some(i);
                }
            }
        }
        if let Some(idx) = winner {
            let chosen = self.shadows.remove(idx);
            let reactivated_opt = self
                .dormant
                .iter()
                .position(|d| d.spec == chosen.spec)
                .map(|pos| self.dormant.remove(pos));
            let (new_latch, is_reactivated) = if let Some(mut old) = reactivated_opt {
                old.version = old.version.saturating_add(1);
                old.perm = Perm::Predict;
                old.last_useful_tick = tick;
                (old, true)
            } else {
                *next_id += 1;
                (
                    LatchHyp {
                        id: HypId(*next_id),
                        version: 1,
                        spec: chosen.spec,
                        perm: Perm::Predict,
                        last_useful_tick: tick,
                    },
                    false,
                )
            };
            let evicted = if self.active.len() >= MAX_LATCHES {
                let victim_idx = self.pick_victim(victim_score);
                let victim = self.active.remove(victim_idx);
                let vid = victim.id;
                if self.dormant.len() >= MAX_DORMANT_LATCHES
                    && let Some((ev_pos, _)) = self
                        .dormant
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, d)| d.last_useful_tick)
                {
                    self.dormant.remove(ev_pos);
                }
                self.dormant.push(victim);
                Some((victim_idx, vid))
            } else {
                None
            };
            self.active.push(new_latch);
            self.shadows.clear();
            return (
                evals,
                Some(LatchPromotion {
                    is_reactivated,
                    evicted,
                    initial_val: chosen.val,
                    cand: chosen.cand,
                    act_slots: chosen.act_slots,
                }),
            );
        }
        self.shadows.retain(|ls| {
            let cells = ns * ls.act_slots;
            let fail_n = ((SHADOW_FAIL_AGE as usize * cells) / 2)
                .clamp(SHADOW_FAIL_AGE as usize, 160) as u32;
            ls.cand.len() == cells
                && ls.vs_base.n < SHADOW_MAX_AGE
                && !ls.vs_base.clearly_loses(fail_n)
        });
        (evals, None)
    }

    fn pick_victim<V>(&self, victim_score: V) -> usize
    where
        V: Fn(usize, HypId) -> (bool, f64),
    {
        let mut best_idx = 0usize;
        let mut best_key = (true, f64::INFINITY, u64::MAX);
        for (i, lh) in self.active.iter().enumerate() {
            let (used_by_concept, imp) = victim_score(i, lh.id);
            let key = (used_by_concept, imp, lh.last_useful_tick);
            if key.0 < best_key.0
                || (key.0 == best_key.0
                    && (key.1 + 1e-6 < best_key.1
                        || ((key.1 - best_key.1).abs() <= 1e-6 && key.2 < best_key.2)))
            {
                best_key = key;
                best_idx = i;
            }
        }
        best_idx
    }

    /// Nominate dormant specs first (fast cue-guided reactivation), followed by remaining random
    /// `(disc_idx, polarity, cont_idx)` candidates up to `MAX_LATCH_SHADOWS`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn nominate(
        &mut self,
        cont_dim: usize,
        disc_dim: usize,
        out_dim: usize,
        ns: usize,
        act_slots: usize,
        deps: &[Dep],
        rng: &mut u64,
    ) {
        let mut priority_specs = Vec::new();
        for dl in &self.dormant {
            let sp = dl.spec;
            let exists = self.active.iter().any(|l| l.spec == sp)
                || self.shadows.iter().any(|l| l.spec == sp);
            if !exists && !priority_specs.contains(&sp) {
                priority_specs.push(sp);
            }
        }
        let mut all_specs = Vec::new();
        for d in 0..disc_dim {
            for pol in 0..=1u8 {
                for c in 0..cont_dim {
                    let sp = LatchSpec {
                        disc_idx: d,
                        polarity: pol,
                        cont_idx: c,
                    };
                    let exists = self.active.iter().any(|l| l.spec == sp)
                        || self.shadows.iter().any(|l| l.spec == sp)
                        || priority_specs.contains(&sp);
                    if !exists {
                        all_specs.push(sp);
                    }
                }
            }
        }
        let in_dim = cont_dim + self.active.len();
        let mut chosen_specs = Vec::new();
        for sp in priority_specs {
            if self.shadows.len() + chosen_specs.len() >= MAX_LATCH_SHADOWS {
                break;
            }
            chosen_specs.push(sp);
        }
        while !all_specs.is_empty() && self.shadows.len() + chosen_specs.len() < MAX_LATCH_SHADOWS {
            let pick = (next_u32(rng) as usize) % all_specs.len();
            chosen_specs.push(all_specs.swap_remove(pick));
        }
        for spec in chosen_specs {
            self.shadows.push(LatchShadow {
                spec,
                deps: deps.to_vec(),
                cand: (0..ns * act_slots)
                    .map(|_| RlsAffine::new(in_dim + 1, out_dim, RLS_RIDGE))
                    .collect(),
                base: (0..ns * act_slots)
                    .map(|_| RlsAffine::new(in_dim, out_dim, RLS_RIDGE))
                    .collect(),
                act_slots,
                vs_base: PrequentialTest::default(),
                vs_main: PrequentialTest::default(),
                val: 0.0,
                has_val: false,
            });
        }
    }
}
