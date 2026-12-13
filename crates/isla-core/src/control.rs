//! Tier-2/3 control primitives: frontier disagreement querying (`FrontierTracker`) and
//! interventional causal subgoal verification (`CausalAgent`).

use crate::abstractor::OpLibrary;
use crate::expr::{FeatureConfig, FeaturePool, bit, next_u32};
use crate::gate::{EvidenceGate, brier_loss};
use crate::learner::{HypothesisLearner, LearnerConfig, MetacognitiveLearner};
use serde::{Deserialize, Serialize};

/// Plausibility-weighted predictive disagreement across a surviving hypothesis frontier.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrontierTracker {
    weights: Vec<f32>,
}

impl FrontierTracker {
    pub fn new(n: usize) -> Self {
        Self {
            weights: vec![if n == 0 { 0.0 } else { 1.0 / n as f32 }; n],
        }
    }
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }
    pub fn disagreement(&self, preds: &[f32]) -> f32 {
        if preds.len() != self.weights.len() || preds.is_empty() {
            return 0.0;
        }
        let mu: f32 = preds.iter().zip(&self.weights).map(|(&p, &w)| p * w).sum();
        preds
            .iter()
            .zip(&self.weights)
            .map(|(&p, &w)| w * (p - mu).powi(2))
            .sum()
    }
    pub fn select_best_query(&self, qs: &[Vec<f32>]) -> Option<(usize, f32)> {
        let best =
            |a: &(usize, f32), b: &(usize, f32)| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0));
        qs.iter()
            .enumerate()
            .map(|(i, ps)| (i, self.disagreement(ps)))
            .max_by(best)
    }
    pub fn observe(&mut self, preds: &[f32], y: f32, learn: bool) {
        if !learn || preds.len() != self.weights.len() || preds.is_empty() {
            return;
        }
        let yc = y.clamp(0.0, 1.0);
        for (w, &p) in self.weights.iter_mut().zip(preds) {
            *w *= (-4.0 * brier_loss(p, yc)).exp();
        }
        let z: f32 = self.weights.iter().sum();
        if z > 1e-9 {
            self.weights.iter_mut().for_each(|w| *w /= z);
        }
    }
}

type ActPlan = (u16, Option<(u16, u16)>);

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct PlanGate {
    prep: u16,
    goal: u16,
    gate: EvidenceGate,
    attempts: u64,
    reward_ema: f32,
}

/// Domain-agnostic closed-loop causal agent uniting anonymous action-effect learners, a
/// metacognitive reward learner, Tier-3 interventional subgoal verification, and frontier querying.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CausalAgent {
    state_dim: usize,
    num_dim: usize,
    num_actions: usize,
    pool: FeaturePool,
    effect_learners: Vec<HypothesisLearner>,
    reward_learner: MetacognitiveLearner,
    plan_gates: Vec<PlanGate>,
    active_plan: Option<(u16, u16, bool)>,
    prev_state: Option<Vec<u8>>,
    prev_nums: Option<Vec<u32>>,
    prev_prev_action: Option<u16>,
    tick: u64,
    rng: u64,
}

impl CausalAgent {
    pub fn new(state_dim: usize, num_actions: usize, seed: u64) -> Self {
        Self::with_concepts(state_dim, 0, num_actions, 0, seed)
    }
    pub fn with_concepts(s: usize, n: usize, a: usize, c: usize, seed: u64) -> Self {
        let lcfg = LearnerConfig::new(seed ^ 0xca05_0001);
        let fcfg = FeatureConfig {
            raw_dim: s,
            num_actions: a,
            lag_steps: 1,
            max_concepts: c,
            seed,
        };
        let eff = |b: usize| {
            let sd = lcfg.seed ^ (b as u64 + 1).wrapping_mul(0x9e37_79b9);
            HypothesisLearner::new(LearnerConfig {
                max_depth: 3,
                seed: sd,
            })
        };
        Self {
            state_dim: s,
            num_dim: n,
            num_actions: a,
            pool: FeaturePool::new(fcfg),
            effect_learners: (0..s).map(eff).collect(),
            reward_learner: MetacognitiveLearner::new(lcfg),
            plan_gates: Vec::new(),
            active_plan: None,
            prev_state: None,
            prev_nums: None,
            prev_prev_action: None,
            tick: 0,
            rng: seed ^ 0xca05_9999,
        }
    }
    pub fn disable_recursion(&mut self) {
        self.pool.disable_recursion();
    }
    pub fn pinned_concepts(&self) -> usize {
        self.pool.pinned_concepts()
    }
    pub fn reward_diagnostics(&self) -> (usize, usize, bool, u64) {
        let r = &self.reward_learner;
        (
            r.active_splits(),
            r.self_splits(),
            r.has_prior(),
            r.stats().0,
        )
    }
    pub fn reset_episode(&mut self) {
        self.pool.clear_continuity();
        self.active_plan = None;
        (self.prev_state, self.prev_nums, self.prev_prev_action) = (None, None, None);
    }
    fn encode(&self, s: &[u8], ns: &[u32], lib: &OpLibrary, act: Option<u16>) -> Vec<u8> {
        let op = |id: usize, xs: &[u32]| {
            lib.get(id)
                .is_some_and(|(_, e)| e.eval(xs, lib).0 == Some(true))
        };
        self.pool.encode_ops(s, ns, &op, act)
    }
    pub fn predict_next_state(&self, s: &[u8], ns: &[u32], lib: &OpLibrary, a: u16) -> Vec<f32> {
        let f = self.encode(s, ns, lib, Some(a));
        self.effect_learners
            .iter()
            .map(|l| l.predict(&f).0)
            .collect()
    }
    pub fn predict_reward(
        &self,
        s: &[u8],
        ns: &[u32],
        lib: &OpLibrary,
        a: u16,
    ) -> (f32, f32, bool) {
        let mp = self
            .reward_learner
            .predict(&self.encode(s, ns, lib, Some(a)));
        (mp.pred, mp.conf, mp.suspended)
    }
    fn find_gate(&self, p: u16, g: u16) -> Option<&PlanGate> {
        self.plan_gates.iter().find(|x| x.prep == p && x.goal == g)
    }
    fn rand_act(&mut self) -> u16 {
        (next_u32(&mut self.rng) as usize % self.num_actions) as u16
    }
    pub fn query_action(&self, s: &[u8]) -> Option<ActPlan> {
        self.query_action_num(s, &[], &OpLibrary::new())
    }
    pub fn query_action_num(&self, s: &[u8], ns: &[u32], lib: &OpLibrary) -> Option<ActPlan> {
        if let Some((prep, goal, false)) = self.active_plan {
            return Some((goal, Some((prep, goal))));
        }
        let na = self.num_actions as u16;
        if let Some((a, _)) = (0..na)
            .filter_map(|a| {
                let (p, c, su) = self.predict_reward(s, ns, lib, a);
                (!su && p >= 0.60 && c >= 0.25).then_some((a, p))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
        {
            return Some((a, None));
        }
        let cur_f = self.encode(s, ns, lib, None);
        let act_end = self.state_dim + self.num_actions;
        let mut best: Option<(u16, u16, f32)> = None;
        for (conds, pred, conf) in self.reward_learner.rules() {
            if pred < 0.65 || conf < 0.25 {
                continue;
            }
            let (mut miss, mut req_a) = (Vec::new(), None);
            for (f, v) in conds {
                if (self.state_dim..act_end).contains(&f) && v == 1 {
                    req_a = Some((f - self.state_dim) as u16);
                } else if !(self.state_dim..act_end).contains(&f) && bit(&cur_f, f) != v {
                    miss.push((f, v));
                }
            }
            for prep in (0..na).filter(|_| !miss.is_empty()) {
                let np = self.predict_next_state(s, ns, lib, prep);
                let nbin: Vec<u8> = np.iter().map(|&p| u8::from(p >= 0.5)).collect();
                let nf = self.encode(&nbin, ns, lib, None);
                let sat = |&(f, w): &(usize, u8)| {
                    if f < self.state_dim {
                        (w == 1 && np[f] >= 0.65) || (w == 0 && np[f] <= 0.35)
                    } else {
                        bit(&nf, f) == w
                    }
                };
                if !miss.iter().all(sat) {
                    continue;
                }
                for goal in (0..na).filter(|g| req_a.is_none_or(|r| r == *g)) {
                    let (rp, _, su) = self.predict_reward(&nbin, ns, lib, goal);
                    let eg = self.find_gate(prep, goal);
                    let blk = eg.is_some_and(|g| {
                        g.attempts >= 2 && g.reward_ema < 0.25 && g.gate.authority() < 0.25
                    });
                    if !su && rp >= 0.60 && !blk {
                        let sc = eg.map_or(0.55 * rp, |g| {
                            0.45 * rp + 0.55 * g.gate.authority().max(g.reward_ema)
                        });
                        if best.is_none_or(|(_, _, bs)| sc > bs) {
                            best = Some((prep, goal, sc));
                        }
                    }
                }
            }
        }
        best.map(|(p, g, _)| (p, Some((p, g))))
    }

    /// Queries the agent's surviving reward frontier for the action maximizing next-state disagreement.
    pub fn query_epistemic_action(&self, state: &[u8]) -> Option<(u16, u16, f32)> {
        let empty = OpLibrary::new();
        let mut best: Option<(u16, u16, f32)> = None;
        for a in 0..self.num_actions as u16 {
            let np = self.predict_next_state(state, &[], &empty, a);
            let nbin: Vec<u8> = np.into_iter().map(|p| u8::from(p >= 0.5)).collect();
            for pa in 0..self.num_actions as u16 {
                let x = self.pool.encode(&nbin, Some(pa));
                let ps = self.reward_learner.frontier_predictions(&x, self.state_dim);
                if ps.len() < 2 {
                    continue;
                }
                let mu = ps.iter().sum::<f32>() / ps.len() as f32;
                let var = ps.iter().map(|&p| (p - mu).powi(2)).sum::<f32>() / ps.len() as f32;
                if var > 0.05 && best.is_none_or(|(_, _, bv)| var > bv) {
                    best = Some((a, pa, var));
                }
            }
        }
        best
    }

    pub fn step(&mut self, s: &[u8], pa: Option<u16>, rew: f32, exp: u32, learn: bool) -> u16 {
        self.step_num(s, &[], &OpLibrary::new(), pa, rew, exp, learn)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_num(
        &mut self,
        s: &[u8],
        ns: &[u32],
        lib: &OpLibrary,
        pa: Option<u16>,
        rew: f32,
        exp: u32,
        learn: bool,
    ) -> u16 {
        if let (Some(ps), Some(a)) = (self.prev_state.clone(), pa) {
            let pns = self.prev_nums.as_deref().unwrap_or(&[]);
            let feats = self.encode(&ps, pns, lib, Some(a));
            let _ = self.reward_learner.observe(&feats, rew, learn);
            if let Some((prep, goal, true)) = self.active_plan
                && a == goal
            {
                if learn {
                    self.update_plan_gate(prep, goal, rew);
                }
                self.active_plan = None;
            } else if learn
                && let Some(ppa) = self.prev_prev_action
                && self.find_gate(ppa, a).is_some()
            {
                self.update_plan_gate(ppa, a, rew);
            }
            if learn {
                for (b, l) in self.effect_learners.iter_mut().enumerate() {
                    let _ = l.observe(&feats, f32::from(bit(s, b)), true);
                }
                self.sync_pool(lib);
            }
            self.prev_prev_action = Some(a);
        } else {
            self.prev_prev_action = None;
        }
        (self.prev_state, self.prev_nums) = (Some(s.to_vec()), Some(ns.to_vec()));
        let picked = ((next_u32(&mut self.rng) % 100) >= exp)
            .then(|| self.query_action_num(s, ns, lib))
            .flatten();
        let Some((act, po)) = picked else {
            self.active_plan = None;
            return self.rand_act();
        };
        self.active_plan = match (self.active_plan, po) {
            (Some((p, g, false)), Some(_)) => Some((p, g, true)),
            (_, Some((p, g))) => Some((p, g, false)),
            _ => None,
        };
        act
    }

    fn sync_pool(&mut self, lib: &OpLibrary) {
        if self.pool.max_concepts() == 0 {
            return;
        }
        self.tick = self.tick.saturating_add(1);
        let mut used = self.reward_learner.used_features();
        self.effect_learners
            .iter()
            .for_each(|l| used.extend(l.used_features()));
        let ars: Vec<_> = (0..lib.len())
            .filter_map(|i| lib.get(i).map(|x| x.0))
            .collect();
        let rl = &self.reward_learner;
        let rot = self.pool.has_empty_concept()
            || rl.needs_concept_rotation()
            || (rl.active_splits() == 0 && self.tick.is_multiple_of(20));
        let inv = self
            .pool
            .sync_concepts_ops(self.tick, &used, self.num_dim, &ars, rot);
        if !inv.is_empty() {
            self.reward_learner.invalidate_features(&inv);
            for l in &mut self.effect_learners {
                l.invalidate_features(&inv);
            }
        }
    }

    fn update_plan_gate(&mut self, prep: u16, goal: u16, reward: f32) {
        let rc = reward.clamp(0.0, 1.0);
        let pos = self
            .plan_gates
            .iter()
            .position(|g| g.prep == prep && g.goal == goal);
        let idx = pos.unwrap_or_else(|| {
            self.plan_gates.push(PlanGate {
                prep,
                goal,
                gate: EvidenceGate::new(),
                attempts: 0,
                reward_ema: 0.5,
            });
            self.plan_gates.len() - 1
        });
        let pg = &mut self.plan_gates[idx];
        pg.gate
            .observe(brier_loss(1.0, rc), brier_loss(0.0, rc), 0.85, rc < 0.5);
        pg.attempts += 1;
        pg.reward_ema += (1.0 / pg.attempts as f32).max(0.30) * (rc - pg.reward_ema);
    }
}
