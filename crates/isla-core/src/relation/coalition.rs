//! Reversible predictive coalitions (`CoalitionTable`) decoupling shared prediction from
//! destructive quotient deletion ("experiences voting with their feet").
//!
//! Two routing states `(q_a, q_b)` certified `VerifiedEquivalent` first enter a reversible
//! coalition: both retain their own `ModeGraph` routing, `ModeSlot`, and `SampleRing` while
//! pooling read-only predictions. Each member runs an independent per-origin prequential exit
//! test (`L_coalition - L_local[q]`) so even a minority origin can unilaterally exit. Hard
//! quotient collapse requires both members to survive probation with zero exit pressure.

use super::evidence::PrequentialTest;
use serde::{Deserialize, Serialize};

pub(crate) const COALITION_PROBATION_DISCRETE: u32 = 24;
pub(crate) const COALITION_PROBATION_CONT: u32 = 120;
pub(crate) const COALITION_EXIT_COOLDOWN: u32 = 600;
const EXIT_MIN_N: u32 = 24;
const EXIT_REL_GAIN: f64 = 0.08;
const EXIT_Z_CRIT: f64 = 2.5;

fn ordered_pair(a: usize, b: usize) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
}

/// Active reversible sharing bond between two distinct routing states (`q_a < q_b`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ModeCoalition {
    pub(crate) q_a: usize,
    pub(crate) q_b: usize,
    pub(crate) visits_a: u32,
    pub(crate) visits_b: u32,
    pub(crate) exit_a: PrequentialTest,
    pub(crate) exit_b: PrequentialTest,
}

impl ModeCoalition {
    fn new(q_a: usize, q_b: usize) -> Self {
        let (a, b) = ordered_pair(q_a, q_b);
        Self {
            q_a: a,
            q_b: b,
            visits_a: 0,
            visits_b: 0,
            exit_a: PrequentialTest::default(),
            exit_b: PrequentialTest::default(),
        }
    }

    fn contains(&self, q: usize) -> bool {
        self.q_a == q || self.q_b == q
    }
}

/// Table of active reversible mode coalitions and post-exit anti-loop cooldowns.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct CoalitionTable {
    active: Vec<ModeCoalition>,
    cooldowns: Vec<(usize, usize, u32)>,
}

impl CoalitionTable {
    pub(crate) fn clear(&mut self) {
        self.active.clear();
        self.cooldowns.clear();
    }

    pub(crate) fn len(&self) -> usize {
        self.active.len()
    }

    pub(crate) fn active_pairs(&self) -> Vec<(usize, usize)> {
        self.active.iter().map(|c| (c.q_a, c.q_b)).collect()
    }

    pub(crate) fn tick_cooldowns(&mut self) {
        for (_, _, rem) in &mut self.cooldowns {
            *rem = rem.saturating_sub(1);
        }
        self.cooldowns.retain(|(_, _, rem)| *rem > 0);
    }

    pub(crate) fn in_cooldown(&self, a: usize, b: usize) -> bool {
        let p = ordered_pair(a, b);
        self.cooldowns.iter().any(|&(x, y, _)| (x, y) == p)
    }

    pub(crate) fn are_linked(&self, a: usize, b: usize) -> bool {
        let p = ordered_pair(a, b);
        self.active.iter().any(|c| (c.q_a, c.q_b) == p)
    }

    /// Number of distinct predictive equivalence classes across `ns` routing states.
    pub(crate) fn effective_modes(&self, ns: usize) -> usize {
        if ns <= 1 || self.active.is_empty() {
            return ns;
        }
        let mut parent: Vec<usize> = (0..ns).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        for c in &self.active {
            if c.q_a < ns && c.q_b < ns {
                let ra = find(&mut parent, c.q_a);
                let rb = find(&mut parent, c.q_b);
                if ra != rb {
                    parent[rb] = ra;
                }
            }
        }
        (0..ns).filter(|&i| find(&mut parent, i) == i).count()
    }

    /// Form a reversible coalition between `(a, b)` if not already active or in cooldown.
    pub(crate) fn join(&mut self, a: usize, b: usize) -> bool {
        if a == b || self.are_linked(a, b) || self.in_cooldown(a, b) {
            return false;
        }
        self.active.push(ModeCoalition::new(a, b));
        true
    }

    /// Unilaterally dissolve `(a, b)` and install a cooldown protecting against re-merge loops.
    pub(crate) fn force_exit(&mut self, a: usize, b: usize) -> bool {
        let p = ordered_pair(a, b);
        let before = self.active.len();
        self.active.retain(|c| (c.q_a, c.q_b) != p);
        if self.active.len() < before {
            self.set_cooldown(p.0, p.1);
            true
        } else {
            false
        }
    }

    /// Dissolve `(a, b)` silently (e.g., when coverage becomes `Unknown`) without exit penalty.
    pub(crate) fn dissolve_silent(&mut self, a: usize, b: usize) {
        let p = ordered_pair(a, b);
        self.active.retain(|c| (c.q_a, c.q_b) != p);
    }

    fn set_cooldown(&mut self, a: usize, b: usize) {
        let p = ordered_pair(a, b);
        if let Some((_, _, rem)) = self.cooldowns.iter_mut().find(|(x, y, _)| (*x, *y) == p) {
            *rem = (*rem).max(COALITION_EXIT_COOLDOWN);
        } else {
            self.cooldowns.push((p.0, p.1, COALITION_EXIT_COOLDOWN));
        }
    }

    /// Strictly pre-update per-origin voting on visits to `q`.
    /// Returns `(evals_spent, exited_pairs)` whenever `q`'s own local predictor proves superior
    /// to the pooled coalition predictor.
    pub(crate) fn observe_origin_votes<F>(
        &mut self,
        q: usize,
        l_local: f64,
        mut coal_loss: F,
    ) -> (u64, Vec<(usize, usize)>)
    where
        F: FnMut(usize, usize) -> f64,
    {
        let mut evals = 0u64;
        let mut exited = Vec::new();
        for c in &mut self.active {
            if !c.contains(q) {
                continue;
            }
            evals += 1;
            let l_coal = coal_loss(c.q_a, c.q_b);
            let test = if q == c.q_a {
                c.visits_a = c.visits_a.saturating_add(1);
                &mut c.exit_a
            } else {
                c.visits_b = c.visits_b.saturating_add(1);
                &mut c.exit_b
            };
            test.record(l_local, l_coal);
            if test.wins_z(EXIT_MIN_N, EXIT_REL_GAIN, EXIT_Z_CRIT, 1e-4) {
                exited.push((c.q_a, c.q_b));
            }
        }
        for &(a, b) in &exited {
            let _ = self.force_exit(a, b);
        }
        (evals, exited)
    }

    /// True iff `(a, b)` is in an active coalition where BOTH origins have independently survived
    /// `probation_min` visits with no meaningful upward local-exit trend.
    pub(crate) fn ready_for_collapse(&self, a: usize, b: usize, probation_min: u32) -> bool {
        let p = ordered_pair(a, b);
        self.active.iter().any(|c| {
            (c.q_a, c.q_b) == p
                && c.visits_a >= probation_min
                && c.visits_b >= probation_min
                && !has_exit_pressure(&c.exit_a)
                && !has_exit_pressure(&c.exit_b)
        })
    }
}

fn has_exit_pressure(test: &PrequentialTest) -> bool {
    test.n >= 12
        && test.sum_base > 1e-4 * f64::from(test.n)
        && test.mean_d > 0.005
        && test.rel_reduction() >= 0.04
        && test.t_stat() >= 1.5
}
