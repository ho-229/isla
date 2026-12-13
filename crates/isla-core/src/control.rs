//! Tier-2/3 control primitives: frontier disagreement querying (`FrontierTracker`) and
//! interventional causal subgoal verification (`CausalAgent`).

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
    pub fn select_best_query(&self, queries: &[Vec<f32>]) -> Option<(usize, f32)> {
        queries
            .iter()
            .enumerate()
            .map(|(i, ps)| (i, self.disagreement(ps)))
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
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
            for w in &mut self.weights {
                *w /= z;
            }
        }
    }
}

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
    num_actions: usize,
    pool: FeaturePool,
    effect_learners: Vec<HypothesisLearner>,
    pub reward_learner: MetacognitiveLearner,
    plan_gates: Vec<PlanGate>,
    active_plan: Option<(u16, u16, bool)>,
    prev_state: Option<Vec<u8>>,
    prev_prev_action: Option<u16>,
    rng: u64,
}

impl CausalAgent {
    pub fn new(state_dim: usize, num_actions: usize, seed: u64) -> Self {
        let lcfg = LearnerConfig::new(seed ^ 0xca05_0001);
        let fcfg = FeatureConfig {
            raw_dim: state_dim,
            num_actions,
            lag_steps: 1,
            max_concepts: 0,
            seed,
        };
        let mut effect_learners = Vec::with_capacity(state_dim);
        for b in 0..state_dim {
            let s = lcfg.seed ^ (b as u64 + 1).wrapping_mul(0x9e37_79b9);
            effect_learners.push(HypothesisLearner::new(LearnerConfig {
                max_depth: 3,
                seed: s,
            }));
        }
        Self {
            state_dim,
            num_actions,
            pool: FeaturePool::new(fcfg),
            effect_learners,
            reward_learner: MetacognitiveLearner::new(lcfg),
            plan_gates: Vec::new(),
            active_plan: None,
            prev_state: None,
            prev_prev_action: None,
            rng: seed ^ 0xca05_9999,
        }
    }
    pub fn reset_episode(&mut self) {
        self.pool.clear_continuity();
        (self.active_plan, self.prev_state, self.prev_prev_action) = (None, None, None);
    }
    pub fn predict_next_state(&self, state: &[u8], action: u16) -> Vec<f32> {
        let feats = self.pool.encode(state, Some(action));
        self.effect_learners
            .iter()
            .map(|l| l.predict(&feats).0)
            .collect()
    }
    pub fn predict_reward(&self, state: &[u8], action: u16) -> (f32, f32, bool) {
        let mp = self
            .reward_learner
            .predict(&self.pool.encode(state, Some(action)));
        (mp.pred, mp.conf, mp.suspended)
    }
    fn find_gate(&self, prep: u16, goal: u16) -> Option<&PlanGate> {
        self.plan_gates
            .iter()
            .find(|g| g.prep == prep && g.goal == goal)
    }
    fn rand_act(&mut self) -> u16 {
        (next_u32(&mut self.rng) as usize % self.num_actions) as u16
    }

    pub fn query_action(&self, state: &[u8]) -> Option<(u16, Option<(u16, u16)>)> {
        if let Some((prep, goal, false)) = self.active_plan {
            return Some((goal, Some((prep, goal))));
        }
        let na = self.num_actions as u16;
        if let Some((a, _)) = (0..na)
            .filter_map(|a| {
                let (p, c, s) = self.predict_reward(state, a);
                (!s && p >= 0.60 && c >= 0.25).then_some((a, p))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
        {
            return Some((a, None));
        }
        let mut best_sub: Option<(u16, u16, f32)> = None;
        for (conds, pred, conf) in self.reward_learner.world.rules() {
            if pred < 0.65 || conf < 0.25 {
                continue;
            }
            let (mut missing, mut req_act) = (Vec::new(), None);
            for (f, v) in conds {
                if f < self.state_dim && bit(state, f) != v {
                    missing.push((f, v));
                } else if f >= self.state_dim && f < self.state_dim + self.num_actions && v == 1 {
                    req_act = Some((f - self.state_dim) as u16);
                }
            }
            if missing.is_empty() {
                continue;
            }
            for prep in 0..na {
                let np = self.predict_next_state(state, prep);
                if !missing
                    .iter()
                    .all(|&(b, w)| (w == 1 && np[b] >= 0.65) || (w == 0 && np[b] <= 0.35))
                {
                    continue;
                }
                let nbin: Vec<u8> = np.iter().map(|&p| u8::from(p >= 0.5)).collect();
                for goal in (0..na).filter(|g| req_act.is_none_or(|r| r == *g)) {
                    let (rp, _, rsusp) = self.predict_reward(&nbin, goal);
                    let eg = self.find_gate(prep, goal);
                    let blk = eg.is_some_and(|g| {
                        g.attempts >= 2 && g.reward_ema < 0.25 && g.gate.authority() < 0.25
                    });
                    if rsusp || rp < 0.60 || blk {
                        continue;
                    }
                    let sc = eg.map_or(0.55 * rp, |g| {
                        0.45 * rp + 0.55 * g.gate.authority().max(g.reward_ema)
                    });
                    if best_sub.is_none_or(|(_, _, bs)| sc > bs) {
                        best_sub = Some((prep, goal, sc));
                    }
                }
            }
        }
        best_sub.map(|(p, g, _)| (p, Some((p, g))))
    }

    /// Queries the agent's surviving reward frontier for the action maximizing next-state disagreement.
    pub fn query_epistemic_action(&self, state: &[u8]) -> Option<(u16, u16, f32)> {
        let mut best: Option<(u16, u16, f32)> = None;
        for a in 0..self.num_actions as u16 {
            let nbin: Vec<u8> = self
                .predict_next_state(state, a)
                .into_iter()
                .map(|p| u8::from(p >= 0.5))
                .collect();
            for probe_a in 0..self.num_actions as u16 {
                let ps = self
                    .reward_learner
                    .world
                    .frontier_predictions(&self.pool.encode(&nbin, Some(probe_a)), self.state_dim);
                if ps.len() < 2 {
                    continue;
                }
                let mu = ps.iter().sum::<f32>() / ps.len() as f32;
                let var = ps.iter().map(|&p| (p - mu).powi(2)).sum::<f32>() / ps.len() as f32;
                if var > 0.05 && best.is_none_or(|(_, _, bv)| var > bv) {
                    best = Some((a, probe_a, var));
                }
            }
        }
        best
    }

    pub fn step(
        &mut self,
        state: &[u8],
        prev_action: Option<u16>,
        reward: f32,
        explore_pct: u32,
        learn: bool,
    ) -> u16 {
        if let (Some(ps), Some(pa)) = (self.prev_state.clone(), prev_action) {
            let feats = self.pool.encode(&ps, Some(pa));
            let _ = self.reward_learner.observe(&feats, reward, learn);
            if let Some((prep, goal, true)) = self.active_plan
                && pa == goal
            {
                if learn {
                    self.update_plan_gate(prep, goal, reward);
                }
                self.active_plan = None;
            } else if learn
                && let Some(ppa) = self.prev_prev_action
                && self.find_gate(ppa, pa).is_some()
            {
                self.update_plan_gate(ppa, pa, reward);
            }
            if learn {
                for (b, l) in self.effect_learners.iter_mut().enumerate() {
                    let _ = l.observe(&feats, f32::from(bit(state, b)), true);
                }
            }
            self.prev_prev_action = Some(pa);
        } else {
            self.prev_prev_action = None;
        }
        self.prev_state = Some(state.to_vec());
        if (next_u32(&mut self.rng) % 100) < explore_pct {
            self.active_plan = None;
            return self.rand_act();
        }
        match self.query_action(state) {
            Some((act, plan_opt)) => {
                self.active_plan = match (self.active_plan, plan_opt) {
                    (Some((p, g, false)), Some(_)) => Some((p, g, true)),
                    (_, Some((p, g))) => Some((p, g, false)),
                    _ => None,
                };
                act
            }
            None => {
                self.active_plan = None;
                self.rand_act()
            }
        }
    }

    fn update_plan_gate(&mut self, prep: u16, goal: u16, reward: f32) {
        let rc = reward.clamp(0.0, 1.0);
        let pos = self
            .plan_gates
            .iter()
            .position(|g| g.prep == prep && g.goal == goal);
        let idx = match pos {
            Some(i) => i,
            None => {
                self.plan_gates.push(PlanGate {
                    prep,
                    goal,
                    gate: EvidenceGate::new(),
                    attempts: 0,
                    reward_ema: 0.5,
                });
                self.plan_gates.len() - 1
            }
        };
        let pg = &mut self.plan_gates[idx];
        pg.gate
            .observe(brier_loss(1.0, rc), brier_loss(0.0, rc), 0.85, rc < 0.5);
        pg.attempts += 1;
        pg.reward_ema += (1.0 / pg.attempts as f32).max(0.30) * (rc - pg.reward_ema);
    }
}
