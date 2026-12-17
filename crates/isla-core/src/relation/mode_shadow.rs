//! Candidate mode-graph shadow pool (`ModeShadowPool`) for strictly prospective mode discovery
//! (`Propose != Validate`) across continuous vector and binary continuous+concept domains.

use super::affine::vec_mse;
use super::evidence::{Dep, HypId, MIN_PROSP_N, PrequentialTest, REL_GAIN};
use super::mode_graph::{ModeGraph, TransInput, TransKey};
use super::screen::ModeScreener;
use super::use_site::{BinShadowSlot, ModeSlot};
use crate::expr::next_u32;
use serde::{Deserialize, Serialize};

pub(crate) const MAX_MODE_SHADOWS: usize = 16;
const SHADOW_MAX_AGE: u32 = 360;
const SHADOW_FAIL_AGE: u32 = 48;
const BIN_MODE_WARMUP: u32 = 24;
const BIN_MODE_FAIL_AGE: u32 = 96;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ModeShadow {
    graph: ModeGraph,
    deps: Vec<Dep>,
    slots: Vec<ModeSlot>,
    base_slots: Vec<ModeSlot>,
    bin_slots: Vec<BinShadowSlot>,
    bin_base_slots: Vec<BinShadowSlot>,
    vs_main: PrequentialTest,
    vs_base: PrequentialTest,
    cur_q: u8,
    base_q: u8,
    age: u32,
}

/// Winning candidate mode graph promoted from `ModeShadowPool`.
pub(crate) struct WonModeShadow {
    pub(crate) graph: ModeGraph,
    pub(crate) slots: Vec<ModeSlot>,
    pub(crate) bin_slots: Vec<BinShadowSlot>,
    pub(crate) cur_q: u8,
}

/// Bounded pool of prospective candidate `ModeGraph` refinements and rejected-graph history.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct ModeShadowPool {
    shadows: Vec<ModeShadow>,
    recent_rejected: Vec<ModeGraph>,
}

impl ModeShadowPool {
    pub(crate) fn len(&self) -> usize {
        self.shadows.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.shadows.is_empty()
    }

    pub(crate) fn clear_all(&mut self) {
        self.shadows.clear();
        self.recent_rejected.clear();
    }

    pub(crate) fn clear_shadows(&mut self) {
        self.shadows.clear();
    }

    pub(crate) fn reset_cursors(&mut self, init_q: u8, cur_q: u8) {
        for sh in &mut self.shadows {
            sh.cur_q = init_q.min((sh.graph.len() - 1) as u8);
            sh.base_q = cur_q;
        }
    }

    pub(crate) fn step_all(&mut self, base_graph: &ModeGraph, tin: &TransInput<'_>) {
        for sh in &mut self.shadows {
            sh.cur_q = sh.graph.step(sh.cur_q, tin);
            sh.base_q = base_graph.step(sh.base_q, tin);
        }
    }

    /// Evaluate and advance continuous-target mode shadows; returns `(evals_spent, winner)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_cont(
        &mut self,
        z: &[f64],
        act: Option<u16>,
        na: usize,
        tgt: &[f64],
        main_loss: f64,
        scalar_surp: f64,
        scalar_only: bool,
        min_base: f64,
    ) -> (u64, Option<WonModeShadow>) {
        let scalar_tgt = [scalar_surp];
        let mut winner: Option<usize> = None;
        let mut best_rel = 0.0;
        let mut evals = 0u64;
        let min_warm = (z.len() as u64) + 3;

        for (i, sh) in self.shadows.iter_mut().enumerate() {
            evals += 1;
            let cq = sh.cur_q as usize;
            let bq = sh.base_q as usize;
            if scalar_only {
                let cp = sh.slots[cq].predict_cont(&[], act, false);
                let bp = sh.base_slots[bq].predict_cont(&[], act, false);
                let cl = vec_mse(&cp, &scalar_tgt);
                let bl = vec_mse(&bp, &scalar_tgt);
                sh.vs_base.record(cl, bl);
                sh.vs_main.record(cl, bl);
                sh.slots[cq].update_shadow_mean(act, &scalar_tgt);
                sh.base_slots[bq].update_shadow_mean(act, &scalar_tgt);
            } else {
                let cp = sh.slots[cq].predict_shadow_cont(z, act);
                let bp = sh.base_slots[bq].predict_shadow_cont(z, act);
                let cl = vec_mse(&cp, tgt);
                let bl = vec_mse(&bp, tgt);
                if sh.slots[cq].shadow_cont_updates(act) >= min_warm {
                    sh.vs_base.record(cl, bl);
                    sh.vs_main.record(cl, main_loss);
                }
                sh.slots[cq].update_shadow_cont(z, act, tgt);
                sh.base_slots[bq].update_shadow_cont(z, act, tgt);
            }
            sh.age += 1;
            if sh.vs_base.wins_scaled(MIN_PROSP_N, REL_GAIN, min_base)
                && sh.vs_main.wins_scaled(MIN_PROSP_N, REL_GAIN, min_base)
            {
                let r = sh.vs_base.rel_reduction();
                if r > best_rel {
                    best_rel = r;
                    winner = Some(i);
                }
            }
        }
        (evals, self.extract_or_prune(winner, false, na))
    }

    /// Evaluate and advance binary-target mode shadows; returns `(evals_spent, winner)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_bin(
        &mut self,
        z: &[f64],
        z_std: &[f64],
        cbits: &[(HypId, u8)],
        act: Option<u16>,
        y: f64,
        main_loss: f64,
    ) -> (u64, Option<WonModeShadow>) {
        let mut winner: Option<usize> = None;
        let mut best_rel = 0.0;
        let mut evals = 0u64;
        for (i, sh) in self.shadows.iter_mut().enumerate() {
            evals += 1;
            let cq = sh.cur_q as usize;
            let bq = sh.base_q as usize;
            let cp = sh.bin_slots[cq].predict(z, cbits, act);
            let bp = sh.bin_base_slots[bq].predict(z, cbits, act);
            let cl = (y - cp) * (y - cp);
            let bl = (y - bp) * (y - bp);
            if sh.age >= BIN_MODE_WARMUP {
                sh.vs_base.record(cl, bl);
                sh.vs_main.record(cl, main_loss);
            }
            sh.bin_slots[cq].update(z, z_std, cbits, act, y);
            sh.bin_base_slots[bq].update(z, z_std, cbits, act, y);
            sh.age += 1;
            if sh.vs_base.wins(MIN_PROSP_N, REL_GAIN) && sh.vs_main.wins(MIN_PROSP_N, REL_GAIN) {
                let r = sh.vs_base.rel_reduction();
                if r > best_rel {
                    best_rel = r;
                    winner = Some(i);
                }
            }
        }
        (evals, self.extract_or_prune(winner, true, 1))
    }

    fn extract_or_prune(
        &mut self,
        winner: Option<usize>,
        binary: bool,
        na: usize,
    ) -> Option<WonModeShadow> {
        if let Some(idx) = winner {
            let chosen = self.shadows.remove(idx);
            self.clear_all();
            return Some(WonModeShadow {
                graph: chosen.graph,
                slots: chosen.slots,
                bin_slots: chosen.bin_slots,
                cur_q: chosen.cur_q,
            });
        }
        let na_scale = na.max(1) as u32;
        let max_age = if binary {
            SHADOW_MAX_AGE
        } else {
            (SHADOW_MAX_AGE.saturating_mul(na_scale) / 2).clamp(SHADOW_MAX_AGE, 1200)
        };
        let mut rejected = Vec::new();
        self.shadows.retain(|sh| {
            let fail_age = if binary {
                BIN_MODE_FAIL_AGE
            } else {
                let cells = (sh.graph.len() as u32).saturating_mul(na_scale);
                (SHADOW_FAIL_AGE.saturating_mul(cells) / 2).clamp(SHADOW_FAIL_AGE, 192)
            };
            let drop = sh.age >= max_age
                || sh.vs_base.clearly_loses(fail_age)
                || sh.vs_main.clearly_loses(fail_age);
            if drop {
                rejected.push(sh.graph.clone());
            }
            !drop
        });
        for g in rejected {
            if self.recent_rejected.len() >= 96 {
                self.recent_rejected.remove(0);
            }
            self.recent_rejected.push(g);
        }
        None
    }

    /// Nominate up to `MAX_MODE_SHADOWS` fresh 1-move candidate refinements (up to 75% from
    /// residual-covariance `ModeScreener`, reserving at least 25% for uniform random exploration).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn nominate(
        &mut self,
        graph: &ModeGraph,
        keys: &[TransKey],
        max_states: usize,
        in_dim: usize,
        out_dim: usize,
        na: usize,
        cids: &[HypId],
        deps: &[Dep],
        binary: bool,
        cur_q: u8,
        screener: &ModeScreener,
        rng: &mut u64,
        next_id: &mut u32,
    ) {
        if keys.is_empty() {
            return;
        }
        let mut cands = graph.candidates(keys, max_states);
        cands.retain(|(g, _)| {
            !self.shadows.iter().any(|s| &s.graph == g) && !self.recent_rejected.contains(g)
        });
        if cands.is_empty() {
            self.recent_rejected.clear();
            return;
        }
        let ns_base = graph.len();
        let mut chosen_graphs = Vec::new();
        let avail = MAX_MODE_SHADOWS.saturating_sub(self.shadows.len());
        if binary && screener.is_ready() && avail > 0 {
            let active_gs: Vec<ModeGraph> = self.shadows.iter().map(|s| s.graph.clone()).collect();
            let top_cap = (avail * 3).div_ceil(4);
            let screened = screener.top_candidates(&active_gs, &self.recent_rejected, top_cap);
            for g in screened {
                if let Some(pos) = cands.iter().position(|(cg, _)| cg == &g) {
                    cands.swap_remove(pos);
                    chosen_graphs.push(g);
                }
            }
        }
        while !cands.is_empty() && chosen_graphs.len() < avail {
            let pick = (next_u32(rng) as usize) % cands.len();
            let (g, _) = cands.swap_remove(pick);
            chosen_graphs.push(g);
        }
        for g in chosen_graphs {
            let n_new = g.len();
            let (slots, base_slots, bin_slots, bin_base_slots) = if binary {
                let bs = (0..n_new)
                    .map(|_| BinShadowSlot::new(na, in_dim, cids))
                    .collect();
                let bbs = (0..ns_base)
                    .map(|_| BinShadowSlot::new(na, in_dim, cids))
                    .collect();
                (Vec::new(), Vec::new(), bs, bbs)
            } else {
                let s = (0..n_new)
                    .map(|_| {
                        *next_id += 1;
                        ModeSlot::new(HypId(*next_id), in_dim, out_dim, na, &[], deps.to_vec())
                    })
                    .collect();
                let bs = (0..ns_base)
                    .map(|_| {
                        *next_id += 1;
                        ModeSlot::new(HypId(*next_id), in_dim, out_dim, na, &[], deps.to_vec())
                    })
                    .collect();
                (s, bs, Vec::new(), Vec::new())
            };
            self.shadows.push(ModeShadow {
                graph: g,
                deps: deps.to_vec(),
                slots,
                base_slots,
                bin_slots,
                bin_base_slots,
                vs_main: PrequentialTest::default(),
                vs_base: PrequentialTest::default(),
                cur_q: cur_q.min((n_new - 1) as u8),
                base_q: cur_q,
                age: 0,
            });
        }
    }
}
