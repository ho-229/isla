//! Complete bit-symmetric deterministic mode transition graph and Moore quotient
//! refinement decoupled from caller-specific predictors and equivalence classifiers.

use serde::{Deserialize, Serialize};

/// Deterministic 1-bit transition rule out of a discrete mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModeRule {
    pub feat: u8,
    pub next0: u8,
    pub next1: u8,
}

impl ModeRule {
    pub fn step(self, u: &[u8]) -> u8 {
        if u.get(self.feat as usize).copied().unwrap_or(0) == 0 {
            self.next0
        } else {
            self.next1
        }
    }

    pub fn remap(self, map: &[u8]) -> Self {
        let n0 = map[self.next0 as usize];
        let n1 = map[self.next1 as usize];
        Self {
            feat: if n0 == n1 { 0 } else { self.feat },
            next0: n0,
            next1: n1,
        }
    }
}

/// Deterministic discrete mode graph `G(q, u) -> q'`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModeGraph(pub Vec<ModeRule>);

impl ModeGraph {
    pub fn single() -> Self {
        Self(vec![ModeRule {
            feat: 0,
            next0: 0,
            next1: 0,
        }])
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn step(&self, q: u8, u: &[u8]) -> u8 {
        self.0[q as usize].step(u)
    }

    pub fn reachable_from(&self, start: u8) -> Vec<bool> {
        let n = self.0.len();
        let mut vis = vec![false; n];
        if (start as usize) >= n {
            return vis;
        }
        let mut stk = vec![start as usize];
        while let Some(q) = stk.pop() {
            if !vis[q] {
                vis[q] = true;
                let r = self.0[q];
                stk.push(r.next0 as usize);
                stk.push(r.next1 as usize);
            }
        }
        vis
    }

    /// Generate candidate 1-move refinements: complete bit-symmetric 2-state local splits
    /// (all 14 non-trivial pairs of transition rules on `(target, new_state)`), plus
    /// outgoing rewires and incoming-edge predecessor splits.
    pub fn candidates(&self, trans_dim: usize, max_states: usize) -> Vec<(ModeGraph, usize)> {
        let ns = self.0.len();
        let mut out = Vec::new();
        if ns < max_states {
            let new_q = ns as u8;
            for target in 0..ns {
                let tq = target as u8;
                for f in 0..trans_dim {
                    let fu = f as u8;
                    for &r0 in &[(tq, new_q), (new_q, tq), (new_q, new_q), (tq, tq)] {
                        for &r1 in &[(tq, new_q), (new_q, tq), (new_q, new_q), (tq, tq)] {
                            if r0 == (tq, tq) || (r0 == (new_q, new_q) && r1 == (new_q, new_q)) {
                                continue;
                            }
                            let mut g = self.clone();
                            g.0[target] = ModeRule {
                                feat: if r0.0 == r0.1 { 0 } else { fu },
                                next0: r0.0,
                                next1: r0.1,
                            };
                            g.0.push(ModeRule {
                                feat: if r1.0 == r1.1 { 0 } else { fu },
                                next0: r1.0,
                                next1: r1.1,
                            });
                            if (g.reachable_from(0)[new_q as usize]
                                || g.reachable_from(tq)[new_q as usize])
                                && !out.iter().any(|(prev, _)| prev == &g)
                            {
                                out.push((g, target));
                            }
                        }
                    }
                }
                // Incoming-edge predecessor split (useful for period-3 / multi-step cycles).
                for src in 0..ns {
                    if src == target {
                        continue;
                    }
                    let sr = self.0[src];
                    for branch in 0..2u8 {
                        let dst = if branch == 0 { sr.next0 } else { sr.next1 };
                        if dst == tq {
                            let mut g = self.clone();
                            let mut nr = sr;
                            if branch == 0 {
                                nr.next0 = new_q;
                            } else {
                                nr.next1 = new_q;
                            }
                            g.0[src] = nr;
                            g.0.push(self.0[target]);
                            out.push((g, target));
                        }
                    }
                }
            }
        }
        // Outgoing edge rewires across existing states (only when ns >= 2).
        if ns >= 2 {
            for q in 0..ns {
                for f in 0..trans_dim {
                    for n0 in 0..ns {
                        for n1 in 0..ns {
                            let cand = ModeRule {
                                feat: if n0 == n1 { 0 } else { f as u8 },
                                next0: n0 as u8,
                                next1: n1 as u8,
                            };
                            if cand != self.0[q] {
                                let mut g = self.clone();
                                g.0[q] = cand;
                                out.push((g, q));
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Minimize reachable quotient using caller-supplied pairwise equivalence predicate.
    ///
    /// Returns `Some((kept_reps, old_to_new, pruned_unreachable, bisim_merged))` iff
    /// at least one state was pruned or bisimulation-merged.
    pub fn minimize_with<F>(
        &self,
        start: u8,
        enable_bisim: bool,
        mut equiv_pair: F,
    ) -> Option<(Vec<usize>, Vec<u8>, usize, usize)>
    where
        F: FnMut(usize, usize) -> bool,
    {
        let ns = self.0.len();
        if ns < 2 {
            return None;
        }
        let reach = self.reachable_from(start);
        let active: Vec<usize> = (0..ns).filter(|&q| reach[q]).collect();
        let pruned = ns - active.len();
        let mut cls = vec![0u8; ns];

        let k = if enable_bisim && active.len() >= 2 {
            // Seed initial partition strictly from pairwise `TentativelyEquivalent` cliques:
            // a state joins a class ONLY if it is equivalent to ALL members already in that class!
            let mut classes: Vec<Vec<usize>> = Vec::new();
            for &q in &active {
                let mut placed = None;
                for (ci, members) in classes.iter().enumerate() {
                    if members.iter().all(|&m| equiv_pair(q, m)) {
                        placed = Some(ci);
                        break;
                    }
                }
                if let Some(ci) = placed {
                    classes[ci].push(q);
                    cls[q] = ci as u8;
                } else {
                    let ci = classes.len();
                    classes.push(vec![q]);
                    cls[q] = ci as u8;
                }
            }
            let mut k = classes.len();
            for _ in 0..ns {
                let (mut sigs, mut nxt) = (Vec::new(), vec![0u8; ns]);
                for &q in &active {
                    let s = (cls[q], self.0[q].remap(&cls));
                    nxt[q] = sigs.iter().position(|x| *x == s).unwrap_or_else(|| {
                        sigs.push(s);
                        sigs.len() - 1
                    }) as u8;
                }
                k = sigs.len();
                if nxt == cls {
                    break;
                }
                cls = nxt;
            }
            k
        } else {
            for (i, &q) in active.iter().enumerate() {
                cls[q] = i as u8;
            }
            active.len()
        };

        let merged = active.len() - k;
        if pruned == 0 && merged == 0 {
            return None;
        }
        let kept: Vec<usize> = (0..k)
            .map(|c| *active.iter().find(|&&q| cls[q] == c as u8).unwrap())
            .collect();
        Some((kept, cls, pruned, merged))
    }
}
