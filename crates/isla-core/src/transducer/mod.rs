//! Stage 6 unified action-conditioned predictive transducer (`UnifiedAgent`).
//!
//! Unites ISLA v2 into one closed-loop substrate with a single world model `(graph, heads, readouts)`:
//! - Action-conditioned deterministic recursive state discovery `G(q_t, [obs_t, one_hot(prev_act)])`
//!   via a complete bit-symmetric 2-state local refinement basis + structural splits/rewires,
//!   prospective paired Brier-advantage LCB against matched-age baselines, lexicographic
//!   non-regression (`ro > h=0 > h=1 > h=2`), learned `init_q`, and separated reachability
//!   pruning + Moore bisimulation collapse;
//! - Unified `FeaturePool` / `ConceptPool` / `OpLibrary` shared across all per-state readouts
//!   and observable effect learners;
//! - Agent-level Functional Self (`self_err`) + immutable `TransducerPrior` snapshot for partial-
//!   reversal localization and unaffected-context preservation across discovered hidden states;
//! - Read-only multi-step subgoal planning through BOTH observable `effect_learners` and learned
//!   internal state transitions `G(q, u)`, verified online by `PlanGate`s.

use crate::abstractor::OpLibrary;
use crate::expr::{FeatureConfig, FeaturePool, bit, next_u32};
use crate::gate::{EvidenceGate, brier_loss};
use crate::learner::{HypothesisLearner, LeafStats, LearnerConfig};
use serde::{Deserialize, Serialize};

mod graph;

use graph::{
    DIST_MIN_DIFF, HorizonEntry, MAX_HORIZON, MAX_REJECTED, MAX_SHADOWS, MAX_STATES, SHADOW_WARMUP,
    ShadowTransducer, TransGraph, TransRule, fresh_heads, predict_world_raw, push_h_entry,
    snap_heads, total_splits,
};

/// Bounded immutable snapshot of a mature transducer `(graph, heads, readouts)` used by Functional
/// Self (`self_err`) to localize partial reversals and preserve unaffected contexts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct TransducerPrior {
    graph: TransGraph,
    heads: Vec<[LeafStats; MAX_HORIZON]>,
    readouts: Vec<HypothesisLearner>,
    init_q: u8,
    age: u64,
    world_err_ema: f32,
    prior_err_ema: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct PlanGate {
    prep: u16,
    goal: u16,
    gate: EvidenceGate,
    attempts: u64,
    reward_ema: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnifiedConfig {
    pub obs_dim: usize,
    pub num_dim: usize,
    pub num_actions: usize,
    pub max_concepts: usize,
    pub max_states: usize,
    pub horizon: usize,
    pub enable_bisim: bool,
    pub seed: u64,
}

impl UnifiedConfig {
    pub fn new(obs_dim: usize, num_actions: usize, seed: u64) -> Self {
        Self {
            obs_dim,
            num_dim: 0,
            num_actions,
            max_concepts: 0,
            max_states: MAX_STATES,
            horizon: MAX_HORIZON,
            enable_bisim: true,
            seed,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnifiedPred {
    pub pred: f32,
    pub conf: f32,
    pub state: u8,
    pub suspended: bool,
    pub p_self_error: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnifiedStats {
    pub promotions: u64,
    pub pruned_unreachable: u64,
    pub bisim_merged: u64,
    pub max_states_seen: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct UnifiedModel {
    cfg: UnifiedConfig,
    graph: TransGraph,
    heads: Vec<[LeafStats; MAX_HORIZON]>,
    readouts: Vec<HypothesisLearner>,
    shadows: Vec<ShadowTransducer>,
    edge_hits: Vec<[u32; 2]>,
    recent_rejected: Vec<u64>,
    init_q: u8,
    init_loss: Vec<f32>,
    has_episodes: bool,
    pool: FeaturePool,
    effect_learners: Vec<HypothesisLearner>,
    self_err: HypothesisLearner,
    self_cfg: LearnerConfig,
    prior: Option<TransducerPrior>,
    prior_cooldown: u32,
    plan_gates: Vec<PlanGate>,
    stats: UnifiedStats,
    tick: u64,
    rng: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct PrevStep {
    q: u8,
    pq_prior: u8,
    obs: Vec<u8>,
    nums: Vec<u32>,
    pqs: Vec<u8>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct UnifiedRuntime {
    cur_q: u8,
    prior_q: u8,
    h_hist: [Option<HorizonEntry>; MAX_HORIZON],
    prev_step: Option<PrevStep>,
    prev_prev_act: Option<u16>,
    active_plan: Option<(u16, u16, bool)>,
    ep_step: u32,
    probe_valid: bool,
    init_probes: Vec<(u8, f32, u32)>,
}

impl UnifiedRuntime {
    fn at(init_q: u8, prior_init_q: u8, n_states: usize, track_probes: bool) -> Self {
        let init_probes = if track_probes && n_states >= 2 {
            (0..n_states as u8).map(|q| (q, 0.0f32, 0u32)).collect()
        } else {
            Vec::new()
        };
        Self {
            cur_q: init_q,
            prior_q: prior_init_q,
            h_hist: [None; MAX_HORIZON],
            prev_step: None,
            prev_prev_act: None,
            active_plan: None,
            ep_step: 0,
            probe_valid: !init_probes.is_empty(),
            init_probes,
        }
    }
}

/// Unified ISLA v2 agent combining action-conditioned recursive state discovery, agent-level
/// Functional Self (`self_err` + `TransducerPrior`), `ConceptPool`/`OpLibrary`, and planning.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnifiedAgent {
    model: UnifiedModel,
    runtime: UnifiedRuntime,
}

fn build_trans_input(obs: &[u8], od: usize, prev_act: Option<u16>, na: usize) -> Vec<u8> {
    let mut u = Vec::with_capacity(od + na);
    u.extend((0..od).map(|i| bit(obs, i)));
    u.extend((0..na).map(|i| u8::from(prev_act == Some(i as u16))));
    u
}

impl UnifiedAgent {
    pub fn new(mut cfg: UnifiedConfig) -> Self {
        cfg.max_states = cfg.max_states.clamp(2, MAX_STATES);
        cfg.horizon = cfg.horizon.clamp(1, MAX_HORIZON);
        let fcfg = FeatureConfig {
            raw_dim: cfg.obs_dim,
            num_actions: cfg.num_actions,
            lag_steps: usize::from(cfg.num_actions > 0),
            max_concepts: cfg.max_concepts,
            seed: cfg.seed ^ 0x6a00_0001,
        };
        let ro_cfg = LearnerConfig {
            max_depth: 3,
            seed: cfg.seed ^ 0x6a00_0002,
        };
        let self_cfg = LearnerConfig {
            max_depth: 3,
            seed: cfg.seed ^ 0x5e1f_6a00,
        };
        let eff = |b: usize| {
            HypothesisLearner::new(LearnerConfig {
                max_depth: 3,
                seed: cfg.seed ^ 0x6a00_1000 ^ (b as u64 + 1).wrapping_mul(0x9e37_79b9),
            })
        };
        Self {
            model: UnifiedModel {
                cfg,
                graph: TransGraph(vec![TransRule::Always(0)]),
                heads: vec![fresh_heads()],
                readouts: vec![HypothesisLearner::new(ro_cfg)],
                shadows: Vec::new(),
                edge_hits: vec![[0, 0]],
                recent_rejected: Vec::new(),
                init_q: 0,
                init_loss: vec![0.25],
                has_episodes: false,
                pool: FeaturePool::new(fcfg),
                effect_learners: (0..cfg.obs_dim).map(eff).collect(),
                self_err: HypothesisLearner::new(self_cfg),
                self_cfg,
                prior: None,
                prior_cooldown: 0,
                plan_gates: Vec::new(),
                stats: UnifiedStats {
                    max_states_seen: 1,
                    ..UnifiedStats::default()
                },
                tick: 0,
                rng: cfg.seed ^ 0x6a00_9999,
            },
            runtime: UnifiedRuntime::at(0, 0, 1, false),
        }
    }
    pub fn n_states(&self) -> usize {
        self.model.graph.0.len()
    }
    pub fn current_state(&self) -> u8 {
        self.runtime.cur_q
    }
    pub fn init_state(&self) -> u8 {
        self.model.init_q
    }
    pub fn stats(&self) -> UnifiedStats {
        self.model.stats
    }
    pub fn has_prior(&self) -> bool {
        self.model.prior.is_some()
    }
    pub fn reward_diagnostics(&self) -> (usize, usize, bool, u64) {
        (
            total_splits(&self.model.readouts),
            self.model.self_err.active_splits(),
            self.model.prior.is_some(),
            self.model.stats.promotions,
        )
    }
    pub fn pinned_concepts(&self) -> usize {
        self.model.pool.pinned_concepts()
    }
    pub fn model_bytes(&self) -> Result<Vec<u8>, String> {
        crate::save_bytes(&self.model)
    }
    pub fn reset_runtime(&mut self) {
        let p_init = self.model.prior.as_ref().map_or(0, |p| p.init_q);
        self.runtime = UnifiedRuntime::at(self.model.init_q, p_init, 0, false);
    }
    pub fn reset_episode(&mut self) {
        let m = &mut self.model;
        m.has_episodes = true;
        let ns = m.graph.0.len();
        if self.runtime.probe_valid && self.runtime.init_probes.len() == ns && ns >= 2 {
            for (q0, &(_, lsum, cnt)) in self.runtime.init_probes.iter().enumerate() {
                if cnt > 0 {
                    let ep_l = lsum / cnt as f32;
                    m.init_loss[q0] += 0.25 * (ep_l - m.init_loss[q0]);
                }
            }
            let cur_l = m.init_loss[m.init_q as usize];
            if let Some((best, &bl)) = m
                .init_loss
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(b.1))
                && cur_l > 0.26
                && bl + 0.20 < cur_l
                && m.graph.reachable_count(best as u8) >= m.graph.reachable_count(m.init_q)
            {
                m.init_q = best as u8;
            }
        }
        let p_init = m.prior.as_ref().map_or(0, |p| p.init_q);
        self.runtime = UnifiedRuntime::at(m.init_q, p_init, ns, true);
        for s in &mut m.shadows {
            s.cur_q = m.init_q.min((s.graph.0.len() - 1) as u8);
            s.h_hist = [None; MAX_HORIZON];
            s.base_hist = [None; MAX_HORIZON];
        }
    }
    fn encode_xac(&self, obs: &[u8], nums: &[u32], lib: &OpLibrary, act: Option<u16>) -> Vec<u8> {
        let op = |id: usize, xs: &[u32]| {
            lib.get(id)
                .is_some_and(|(_, e)| e.eval(xs, lib).0 == Some(true))
        };
        self.model.pool.encode_ops(obs, nums, &op, act)
    }
    fn is_world_mature(&self, q: u8) -> bool {
        let m = &self.model;
        let ro = &m.readouts[q as usize];
        if ro.active_splits() >= 1 {
            ro.is_mature()
        } else {
            m.graph.0.len() >= 2
                && m.heads[q as usize][0].n_eff >= 12.0
                && m.heads[q as usize][0].brier_ema <= 0.12
        }
    }
    fn predict_meta_at(
        &self,
        q: u8,
        pq_prior: u8,
        obs: &[u8],
        nums: &[u32],
        lib: &OpLibrary,
        act: Option<u16>,
    ) -> UnifiedPred {
        let m = &self.model;
        let xac = self.encode_xac(obs, nums, lib, act);
        let (pw, cw) = predict_world_raw(&m.heads, &m.readouts, q, &xac);
        let (p_err, _, supp) = m.self_err.predict_support(&xac);
        let has_split = m.self_err.active_splits() >= 1;
        let mk = |pred, conf, suspended| UnifiedPred {
            pred,
            conf,
            state: q,
            suspended,
            p_self_error: p_err,
        };
        if let Some(pr) = &m.prior {
            let (pp, cp) = predict_world_raw(&pr.heads, &pr.readouts, pq_prior, &xac);
            if has_split && supp >= 0.50 && p_err < 0.25 && (cw < 0.60 || cp > cw + 0.10) {
                return mk(pp, cp, false);
            }
            let broken = has_split && supp >= 0.50 && p_err >= 0.35;
            let fixed = m.readouts[q as usize].active_splits() >= 1
                && cw >= 0.55
                && (pw - pp).abs() >= 0.35;
            return mk(pw, cw, broken && !fixed);
        }
        mk(pw, cw, has_split && p_err >= 0.35 && supp >= 0.55)
    }
    fn predict_next_obs(&self, obs: &[u8], nums: &[u32], lib: &OpLibrary, a: u16) -> Vec<u8> {
        let xac = self.encode_xac(obs, nums, lib, Some(a));
        self.model
            .effect_learners
            .iter()
            .enumerate()
            .map(|(b, l)| {
                let (p, c) = l.predict(&xac);
                if c >= 0.15 {
                    u8::from(p >= 0.5)
                } else {
                    bit(obs, b)
                }
            })
            .collect()
    }
    fn find_gate(&self, p: u16, g: u16) -> Option<&PlanGate> {
        self.model
            .plan_gates
            .iter()
            .find(|x| x.prep == p && x.goal == g)
    }
    fn query_action_at(
        &self,
        q: u8,
        pq_prior: u8,
        obs: &[u8],
        nums: &[u32],
        lib: &OpLibrary,
    ) -> Option<(u16, Option<(u16, u16)>)> {
        if let Some((prep, goal, false)) = self.runtime.active_plan {
            let mp = self.predict_meta_at(q, pq_prior, obs, nums, lib, Some(goal));
            if !mp.suspended && mp.pred >= 0.55 {
                return Some((goal, Some((prep, goal))));
            }
        }
        let na = self.model.cfg.num_actions as u16;
        // 1. Direct 1-step trusted action (matches frozen `CausalAgent`: `p >= 0.60 && c >= 0.25`).
        let mut best_d: Option<(u16, f32)> = None;
        for a in 0..na {
            let mp = self.predict_meta_at(q, pq_prior, obs, nums, lib, Some(a));
            if !mp.suspended
                && mp.pred >= 0.60
                && mp.conf >= 0.25
                && best_d.is_none_or(|(_, bp)| mp.pred > bp)
            {
                best_d = Some((a, mp.pred));
            }
        }
        if let Some((a, _)) = best_d {
            return Some((a, None));
        }
        // 2. Read-only 2-step subgoal planning through observable effects AND internal `G(q, u)`.
        let od = self.model.cfg.obs_dim;
        let mut best_plan: Option<(u16, u16, f32)> = None;
        for prep in 0..na {
            let nobs = self.predict_next_obs(obs, nums, lib, prep);
            let u_next = build_trans_input(&nobs, od, Some(prep), na as usize);
            let q_next = self.model.graph.step(q, &u_next).0;
            let p_next = self
                .model
                .prior
                .as_ref()
                .map_or(0, |pr| pr.graph.step(pq_prior, &u_next).0);
            if q_next == q && nobs == obs {
                continue;
            }
            for goal in 0..na {
                let mp = self.predict_meta_at(q_next, p_next, &nobs, nums, lib, Some(goal));
                let eg = self.find_gate(prep, goal);
                let blk = eg.is_some_and(|g| {
                    g.attempts >= 2 && g.reward_ema < 0.25 && g.gate.authority() < 0.25
                });
                if !mp.suspended && mp.pred >= 0.60 && mp.conf >= 0.20 && !blk {
                    let sc = eg.map_or(0.55 * mp.pred, |g| {
                        0.45 * mp.pred + 0.55 * g.gate.authority().max(g.reward_ema)
                    });
                    if best_plan.is_none_or(|(_, _, bs)| sc > bs) {
                        best_plan = Some((prep, goal, sc));
                    }
                }
            }
        }
        best_plan.map(|(p, g, _)| (p, Some((p, g))))
    }
    /// Strictly read-only prediction matching `clone().step_pred_frozen(obs, nums, lib)`.
    pub fn query_pred(&self, obs: &[u8], nums: &[u32], lib: &OpLibrary) -> UnifiedPred {
        let u = build_trans_input(
            obs,
            self.model.cfg.obs_dim,
            None,
            self.model.cfg.num_actions,
        );
        let nq = self.model.graph.step(self.runtime.cur_q, &u).0;
        let np = self
            .model
            .prior
            .as_ref()
            .map_or(0, |pr| pr.graph.step(self.runtime.prior_q, &u).0);
        self.predict_meta_at(nq, np, obs, nums, lib, None)
    }
    /// Parameter-invariant frozen prediction rollout (advances runtime cursors only).
    pub fn step_pred_frozen(&mut self, obs: &[u8], nums: &[u32], lib: &OpLibrary) -> UnifiedPred {
        let u = build_trans_input(
            obs,
            self.model.cfg.obs_dim,
            None,
            self.model.cfg.num_actions,
        );
        self.runtime.cur_q = self.model.graph.step(self.runtime.cur_q, &u).0;
        if let Some(pr) = &self.model.prior {
            self.runtime.prior_q = pr.graph.step(self.runtime.prior_q, &u).0;
        }
        self.predict_meta_at(
            self.runtime.cur_q,
            self.runtime.prior_q,
            obs,
            nums,
            lib,
            None,
        )
    }
    /// Strictly read-only action query matching `clone().select_action_frozen(obs, nums, lib, prev_act)`.
    pub fn query_action_num(
        &self,
        obs: &[u8],
        nums: &[u32],
        lib: &OpLibrary,
        prev_act: Option<u16>,
    ) -> Option<(u16, Option<(u16, u16)>)> {
        let u = build_trans_input(
            obs,
            self.model.cfg.obs_dim,
            prev_act,
            self.model.cfg.num_actions,
        );
        let nq = self.model.graph.step(self.runtime.cur_q, &u).0;
        let np = self
            .model
            .prior
            .as_ref()
            .map_or(0, |pr| pr.graph.step(self.runtime.prior_q, &u).0);
        self.query_action_at(nq, np, obs, nums, lib)
    }
    /// Parameter-invariant frozen control step (advances runtime cursors & `active_plan` only).
    pub fn select_action_frozen(
        &mut self,
        obs: &[u8],
        nums: &[u32],
        lib: &OpLibrary,
        prev_act: Option<u16>,
    ) -> Option<u16> {
        let u = build_trans_input(
            obs,
            self.model.cfg.obs_dim,
            prev_act,
            self.model.cfg.num_actions,
        );
        self.runtime.cur_q = self.model.graph.step(self.runtime.cur_q, &u).0;
        if let Some(pr) = &self.model.prior {
            self.runtime.prior_q = pr.graph.step(self.runtime.prior_q, &u).0;
        }
        let picked = self.query_action_at(self.runtime.cur_q, self.runtime.prior_q, obs, nums, lib);
        let Some((act, po)) = picked else {
            self.runtime.active_plan = None;
            return None;
        };
        self.runtime.active_plan = match (self.runtime.active_plan, po) {
            (Some((p, g, false)), Some(_)) => Some((p, g, true)),
            (_, Some((p, g))) => Some((p, g, false)),
            _ => None,
        };
        Some(act)
    }
    fn advance_all(&mut self, u: &[u8], learn: bool, count_hits: bool) -> (u8, u8) {
        let (nq, br) = self.model.graph.step(self.runtime.cur_q, u);
        let np = self
            .model
            .prior
            .as_ref()
            .map_or(0, |pr| pr.graph.step(self.runtime.prior_q, u).0);
        if learn {
            if count_hits && let Some(h) = self.model.edge_hits.get_mut(self.runtime.cur_q as usize)
            {
                h[br] = h[br].saturating_add(1);
            }
            for s in &mut self.model.shadows {
                s.cur_q = s.graph.step(s.cur_q, u).0;
            }
            if self.runtime.probe_valid {
                for (pq, _, _) in &mut self.runtime.init_probes {
                    *pq = self.model.graph.step(*pq, u).0;
                }
            }
        }
        self.runtime.cur_q = nq;
        self.runtime.prior_q = np;
        self.runtime.ep_step = self.runtime.ep_step.saturating_add(1);
        (nq, np)
    }
    pub fn observe_pred(
        &mut self,
        obs: &[u8],
        nums: &[u32],
        lib: &OpLibrary,
        target: f32,
    ) -> UnifiedPred {
        let u = build_trans_input(
            obs,
            self.model.cfg.obs_dim,
            None,
            self.model.cfg.num_actions,
        );
        let (nq, np) = self.advance_all(&u, true, true);
        let pre = self.predict_meta_at(nq, np, obs, nums, lib, None);
        let pqs: Vec<u8> = self
            .runtime
            .init_probes
            .iter()
            .map(|&(q, _, _)| q)
            .collect();
        self.settle_step(nq, np, obs, nums, lib, None, target, None, &pqs);
        pre
    }
    #[allow(clippy::too_many_arguments)]
    pub fn step_num(
        &mut self,
        obs: &[u8],
        nums: &[u32],
        lib: &OpLibrary,
        prev_act: Option<u16>,
        rew: f32,
        exp: u32,
        learn: bool,
    ) -> u16 {
        if let (Some(prev), Some(a)) = (self.runtime.prev_step.take(), prev_act) {
            if learn {
                self.settle_step(
                    prev.q,
                    prev.pq_prior,
                    &prev.obs,
                    &prev.nums,
                    lib,
                    Some(a),
                    rew,
                    Some(obs),
                    &prev.pqs,
                );
            }
            if let Some((prep, goal, true)) = self.runtime.active_plan
                && a == goal
            {
                if learn {
                    self.update_plan_gate(prep, goal, rew);
                }
                self.runtime.active_plan = None;
            } else if learn
                && let Some(ppa) = self.runtime.prev_prev_act
                && self.find_gate(ppa, a).is_some()
            {
                self.update_plan_gate(ppa, a, rew);
            }
            self.runtime.prev_prev_act = Some(a);
        } else {
            self.runtime.prev_prev_act = None;
        }
        let u = build_trans_input(
            obs,
            self.model.cfg.obs_dim,
            prev_act,
            self.model.cfg.num_actions,
        );
        let (nq, np) = self.advance_all(&u, learn, prev_act.is_some());
        let pqs: Vec<u8> = self
            .runtime
            .init_probes
            .iter()
            .map(|&(q, _, _)| q)
            .collect();
        self.runtime.prev_step = Some(PrevStep {
            q: nq,
            pq_prior: np,
            obs: obs.to_vec(),
            nums: nums.to_vec(),
            pqs,
        });
        let picked = (!(learn && next_u32(&mut self.model.rng) % 100 < exp))
            .then(|| self.query_action_at(nq, np, obs, nums, lib))
            .flatten();
        let Some((act, po)) = picked else {
            self.runtime.active_plan = None;
            let na = self.model.cfg.num_actions.max(1);
            return if learn {
                (next_u32(&mut self.model.rng) as usize % na) as u16
            } else {
                0
            };
        };
        self.runtime.active_plan = match (self.runtime.active_plan, po) {
            (Some((p, g, false)), Some(_)) => Some((p, g, true)),
            (_, Some((p, g))) => Some((p, g, false)),
            _ => None,
        };
        act
    }
    fn update_plan_gate(&mut self, prep: u16, goal: u16, reward: f32) {
        let rc = reward.clamp(0.0, 1.0);
        let pos = self
            .model
            .plan_gates
            .iter()
            .position(|g| g.prep == prep && g.goal == goal);
        let idx = pos.unwrap_or_else(|| {
            self.model.plan_gates.push(PlanGate {
                prep,
                goal,
                gate: EvidenceGate::new(),
                attempts: 0,
                reward_ema: 0.5,
            });
            self.model.plan_gates.len() - 1
        });
        let pg = &mut self.model.plan_gates[idx];
        pg.gate
            .observe(brier_loss(1.0, rc), brier_loss(0.0, rc), 0.85, rc < 0.5);
        pg.attempts += 1;
        pg.reward_ema += (1.0 / pg.attempts as f32).max(0.30) * (rc - pg.reward_ema);
    }
    fn update_init_probes(&mut self, xac: &[u8], yc: f32, pqs: &[u8]) {
        if !self.runtime.probe_valid || pqs.len() != self.runtime.init_probes.len() {
            return;
        }
        if self.runtime.ep_step <= 12 {
            for (i, &pq) in pqs.iter().enumerate() {
                let p = predict_world_raw(&self.model.heads, &self.model.readouts, pq, xac).0;
                let e = &mut self.runtime.init_probes[i];
                e.1 += brier_loss(p, yc);
                e.2 += 1;
            }
        }
        if self.model.cfg.num_actions == 0 && self.runtime.ep_step == 8 {
            let cur_i = self.model.init_q as usize;
            let cur_l = self.runtime.init_probes[cur_i].1 / 8.0;
            if let Some((best, &(bq, bl, _))) = self
                .runtime
                .init_probes
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.1.total_cmp(&b.1.1))
                && best != cur_i
                && bl / 8.0 + 0.30 < cur_l
            {
                self.model.init_q = best as u8;
                self.model.init_loss.fill(0.25);
                self.model.init_loss[best] = bl / 8.0;
                self.runtime.cur_q = bq;
                self.runtime.h_hist = [None; MAX_HORIZON];
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn settle_step(
        &mut self,
        q: u8,
        pq_prior: u8,
        obs: &[u8],
        nums: &[u32],
        lib: &OpLibrary,
        act: Option<u16>,
        target: f32,
        next_obs: Option<&[u8]>,
        pqs: &[u8],
    ) {
        let yc = target.clamp(0.0, 1.0);
        let xac = self.encode_xac(obs, nums, lib, act);
        if self.model.has_episodes {
            self.update_init_probes(&xac, yc, pqs);
        }
        let pre = self.predict_meta_at(q, pq_prior, obs, nums, lib, act);
        let (pw, cw) = predict_world_raw(&self.model.heads, &self.model.readouts, q, &xac);
        let main_ro_active = self.model.readouts[q as usize].active_splits() >= 1;
        // Archive immutable PriorSnapshot on first high-confidence contradiction of a mature model.
        self.model.prior_cooldown = self.model.prior_cooldown.saturating_sub(1);
        if self.model.prior.is_none()
            && self.model.prior_cooldown == 0
            && cw >= 0.65
            && (pw - yc).abs() >= 0.45
            && self.is_world_mature(q)
        {
            self.model.prior = Some(TransducerPrior {
                graph: self.model.graph.clone(),
                heads: self.model.heads.clone(),
                readouts: self.model.readouts.clone(),
                init_q: self.model.init_q,
                age: 0,
                world_err_ema: 0.25,
                prior_err_ema: 0.25,
            });
            self.runtime.prior_q = self.runtime.cur_q;
            self.model.self_err = HypothesisLearner::new(self.model.self_cfg);
        }
        let pause_transducer = self.model.prior.is_some();
        let (m, rt) = (&mut self.model, &mut self.runtime);
        let horizon = m.cfg.horizon;
        m.tick = m.tick.saturating_add(1);
        push_h_entry(&mut rt.h_hist, snap_heads(&m.heads, q));

        let mut promoted = None;
        for (si, sh) in m.shadows.iter_mut().enumerate() {
            let sq = sh.cur_q;
            push_h_entry(&mut sh.h_hist, snap_heads(&sh.heads, sq));
            push_h_entry(&mut sh.base_hist, snap_heads(&sh.base_heads, q));
            sh.counts.0 += 1;
            sh.counts.1 += u64::from(sq == sh.watch_q);
            let rp = sh.readouts[sq as usize].predict(&xac).0;
            let bp = sh.base_readouts[q as usize].predict(&xac).0;
            if sh.counts.0 > SHADOW_WARMUP
                && total_splits(&sh.readouts) >= 1
                && (rp - bp).abs() >= DIST_MIN_DIFF
            {
                sh.ro_vs_main.observe(rp, pw, yc);
                sh.ro_vs_base.observe(rp, bp, yc);
            }
            let _ = sh.readouts[sq as usize].observe(&xac, yc, true);
            let _ = sh.base_readouts[q as usize].observe(&xac, yc, true);
            for h in 0..horizon {
                if let (Some(se), Some(be), Some(me)) =
                    (sh.h_hist[h], sh.base_hist[h], rt.h_hist[h])
                {
                    let (ss, bs, ms) = (se.snaps[h], be.snaps[h], me.snaps[h]);
                    let mp = if h == 0 && main_ro_active {
                        pw
                    } else {
                        ms.pred
                    };
                    if sh.counts.0 > SHADOW_WARMUP
                        && ss.n_eff >= 3.0
                        && bs.n_eff >= 3.0
                        && (ss.pred - bs.pred).abs() >= DIST_MIN_DIFF
                    {
                        sh.h_vs_main[h].observe(ss.pred, mp, yc);
                        sh.h_vs_base[h].observe(ss.pred, bs.pred, yc);
                    }
                    sh.heads[se.q as usize][h].update(yc);
                    sh.base_heads[be.q as usize][h].update(yc);
                }
            }
            if !pause_transducer {
                promoted = promoted.or_else(|| sh.is_promoted(horizon).then_some(si));
            }
        }

        let shield = m.prior.is_none() && pre.suspended;
        let _ = m.readouts[q as usize].observe_guarded(&xac, yc, true, shield);
        let (ep, ec) = m.prior.as_ref().map_or((pre.pred, pre.conf), |pr| {
            let pq_eval = pq_prior.min((pr.heads.len() - 1) as u8);
            predict_world_raw(&pr.heads, &pr.readouts, pq_eval, &xac)
        });
        let err = f32::from(ec >= 0.45 && (ep - yc).abs() >= 0.45);
        let _ = m.self_err.observe(&xac, err, true);
        if let Some(pr) = &mut m.prior {
            pr.age = pr.age.saturating_add(1);
            let a = (1.0 / pr.age as f32).max(0.05);
            pr.world_err_ema += a * (brier_loss(pw, yc) - pr.world_err_ema);
            pr.prior_err_ema += a * (brier_loss(ep, yc) - pr.prior_err_ema);
            let (we, pe) = (pr.world_err_ema, pr.prior_err_ema);
            let world_ready = (0..m.readouts.len()).all(|sq| {
                let ro = &m.readouts[sq];
                if ro.active_splits() >= 1 {
                    ro.is_mature()
                } else {
                    m.heads[sq][0].n_eff < 6.0 || m.heads[sq][0].brier_ema <= 0.12
                }
            });
            let better = we <= pe - 0.04 || (we < 0.14 && we <= pe + 0.02);
            let overtaken = pr.age >= 48 && world_ready && better;
            let dead =
                (pr.age >= 80 && m.self_err.active_splits() == 0 && pe >= 0.30) || pr.age >= 240;
            if overtaken || dead {
                m.prior = None;
                m.self_err = HypothesisLearner::new(m.self_cfg);
                if dead && !overtaken {
                    m.prior_cooldown = 320;
                }
            }
        }
        if let Some(nobs) = next_obs {
            for (b, l) in m.effect_learners.iter_mut().enumerate() {
                let _ = l.observe(&xac, f32::from(bit(nobs, b)), true);
            }
        }
        for h in 0..horizon {
            if let Some(me) = rt.h_hist[h] {
                m.heads[me.q as usize][h].update(yc);
            }
        }
        self.sync_pool(lib);

        let (m, rt) = (&mut self.model, &mut self.runtime);
        if let Some(si) = promoted {
            let mut sh = m.shadows.swap_remove(si);
            let new_ns = sh.graph.0.len();
            for sq in 0..m.heads.len().min(new_ns) {
                if sh.heads[sq][0].n_eff < 6.0 && sq as u8 != sh.watch_q {
                    sh.heads[sq] = m.heads[sq].clone();
                }
            }
            (m.graph, m.heads, m.readouts) = (sh.graph, sh.heads, sh.readouts);
            m.edge_hits = vec![[0, 0]; new_ns];
            m.init_loss.resize(new_ns, 0.25);
            m.recent_rejected.clear();
            (rt.cur_q, rt.h_hist, rt.probe_valid) = (sh.cur_q, sh.h_hist, false);
            m.shadows.clear();
            m.prior_cooldown = 0;
            m.stats.promotions += 1;
            m.stats.max_states_seen = m.stats.max_states_seen.max(new_ns);
            return;
        }
        let base_sp = total_splits(&m.readouts);
        let has_act = m.cfg.num_actions > 0;
        let mut kept = Vec::with_capacity(m.shadows.len());
        for sh in m.shadows.drain(..) {
            if sh.is_alive(base_sp, horizon, has_act) {
                kept.push(sh);
            } else {
                let gh = sh.graph.hash64();
                if !m.recent_rejected.contains(&gh) {
                    if m.recent_rejected.len() >= MAX_REJECTED {
                        m.recent_rejected.remove(0);
                    }
                    m.recent_rejected.push(gh);
                }
            }
        }
        m.shadows = kept;
        let allow_struct = m.prior.is_none();
        if allow_struct && m.tick.is_multiple_of(40) {
            self.minimize_quotient();
        }
        if allow_struct
            && self.model.tick.is_multiple_of(6)
            && self.model.shadows.len() < MAX_SHADOWS
        {
            self.try_nominate();
        }
    }
    fn sync_pool(&mut self, lib: &OpLibrary) {
        let m = &mut self.model;
        if m.pool.max_concepts() == 0 {
            return;
        }
        let mut used = m.self_err.used_features();
        for l in &m.readouts {
            used.extend(l.used_features());
        }
        for l in &m.effect_learners {
            used.extend(l.used_features());
        }
        if let Some(pr) = &m.prior {
            for l in &pr.readouts {
                used.extend(l.used_features());
            }
        }
        let ars: Vec<_> = (0..lib.len())
            .filter_map(|i| lib.get(i).map(|x| x.0))
            .collect();
        let needs_rot = m.pool.has_empty_concept()
            || m.readouts
                .iter()
                .any(HypothesisLearner::needs_concept_rotation)
            || (total_splits(&m.readouts) == 0 && m.tick.is_multiple_of(20));
        let inv = m
            .pool
            .sync_concepts_ops(m.tick, &used, m.cfg.num_dim, &ars, needs_rot);
        if !inv.is_empty() {
            m.recent_rejected.clear();
            m.self_err.invalidate_features(&inv);
            for l in &mut m.readouts {
                l.invalidate_features(&inv);
            }
            for l in &mut m.effect_learners {
                l.invalidate_features(&inv);
            }
            for sh in &mut m.shadows {
                for l in &mut sh.readouts {
                    l.invalidate_features(&inv);
                }
                for l in &mut sh.base_readouts {
                    l.invalidate_features(&inv);
                }
            }
            if let Some(pr) = &m.prior
                && pr
                    .readouts
                    .iter()
                    .any(|r| r.used_features().iter().any(|f| inv.contains(f)))
            {
                m.prior = None;
                m.self_err = HypothesisLearner::new(m.self_cfg);
            }
        }
    }
    fn try_nominate(&mut self) {
        let m = &mut self.model;
        let ns = m.graph.0.len();
        let trans_dim = m.cfg.obs_dim + m.cfg.num_actions;
        if trans_dim == 0 {
            return;
        }
        let active_q = |q: usize| {
            m.heads[q][0].n_eff >= 6.0 || m.edge_hits[q][0].saturating_add(m.edge_hits[q][1]) >= 6
        };
        let mut rv = vec![0.0f32; ns];
        for q in 0..ns {
            let mut r = m.heads[q][..m.cfg.horizon]
                .iter()
                .fold(0.0f32, |a, h| a.max(h.brier_ema));
            for (_, p, _) in m.readouts[q].rules() {
                r = r.max(p * (1.0 - p));
            }
            if active_q(q) {
                rv[q] = r;
            }
        }
        for _ in 0..ns {
            for q in 0..ns {
                if active_q(q) {
                    for dst in m.graph.0[q].targets() {
                        rv[q] = rv[q].max(0.60 * rv[dst as usize]);
                    }
                }
            }
        }
        let mut cands: Vec<(usize, f32)> = rv
            .into_iter()
            .enumerate()
            .filter(|&(_, r)| r >= 0.04)
            .collect();
        if cands.is_empty() {
            return;
        }
        cands.sort_by(|a, b| b.1.total_cmp(&a.1));
        let start_ci = if (next_u32(&mut m.rng) & 1) == 0 {
            0
        } else {
            next_u32(&mut m.rng) as usize % cands.len()
        };
        let has_live = |g: &TransGraph| m.shadows.iter().any(|s| s.graph == *g);
        let pick_fresh = |slice: &[(TransGraph, u8, Vec<u8>)], rng: &mut u64| -> Option<usize> {
            let fresh: Vec<usize> = slice
                .iter()
                .enumerate()
                .filter(|(_, (g, _, _))| !has_live(g) && !m.recent_rejected.contains(&g.hash64()))
                .map(|(i, _)| i)
                .collect();
            (!fresh.is_empty()).then(|| fresh[next_u32(rng) as usize % fresh.len()])
        };
        let mut fallback: Option<(u8, TransGraph, u8, Vec<u8>)> = None;
        for off in 0..cands.len() {
            let tgt = cands[(start_ci + off) % cands.len()].0 as u8;
            let mut fams: [Vec<(TransGraph, u8, Vec<u8>)>; 3] =
                [Vec::new(), Vec::new(), Vec::new()];
            if ns >= 2 {
                let (a, bc) = fams.split_at_mut(1);
                m.graph.push_structural_refinements(
                    tgt,
                    trans_dim,
                    m.cfg.max_states,
                    &m.edge_hits,
                    &mut a[0],
                    &mut bc[0],
                );
            }
            if ns < m.cfg.max_states {
                m.graph.push_local_refinements(tgt, trans_dim, &mut fams[2]);
            }
            let avail: Vec<(usize, usize)> = fams
                .iter()
                .enumerate()
                .filter_map(|(fi, v)| pick_fresh(v, &mut m.rng).map(|idx| (fi, idx)))
                .collect();
            if !avail.is_empty() {
                let (fi, idx) = avail[next_u32(&mut m.rng) as usize % avail.len()];
                let (g, wq, rqs) = fams[fi].swap_remove(idx);
                let sh = ShadowTransducer::new(
                    g,
                    self.runtime.cur_q,
                    wq,
                    &rqs,
                    tgt,
                    &m.graph,
                    &m.heads,
                    &m.readouts,
                    m.cfg.obs_dim,
                );
                m.shadows.push(sh);
                return;
            }
            if fallback.is_none() {
                let any: Vec<(usize, usize)> = fams
                    .iter()
                    .enumerate()
                    .flat_map(|(fi, v)| {
                        v.iter()
                            .enumerate()
                            .filter(|(_, (g, _, _))| !has_live(g))
                            .map(move |(i, _)| (fi, i))
                    })
                    .collect();
                if !any.is_empty() {
                    let (fi, idx) = any[next_u32(&mut m.rng) as usize % any.len()];
                    let (g, wq, rqs) = fams[fi].swap_remove(idx);
                    fallback = Some((tgt, g, wq, rqs));
                }
            }
        }
        if let Some((tgt, g, wq, rqs)) = fallback {
            let sh = ShadowTransducer::new(
                g,
                self.runtime.cur_q,
                wq,
                &rqs,
                tgt,
                &m.graph,
                &m.heads,
                &m.readouts,
                m.cfg.obs_dim,
            );
            m.shadows.push(sh);
        }
    }
    fn minimize_quotient(&mut self) {
        let (m, rt) = (&mut self.model, &mut self.runtime);
        let ns = m.graph.0.len();
        if ns < 2 {
            return;
        }
        let start = if m.has_episodes { m.init_q } else { rt.cur_q };
        let reach = m.graph.reachable_from(start);
        let active: Vec<usize> = (0..ns).filter(|&q| reach[q]).collect();
        let pruned = ns - active.len();
        let mut cls = vec![0u8; ns];
        let k = if m.cfg.enable_bisim {
            let ok = |q: usize| {
                m.heads[q][0].n_eff >= 10.0
                    && (m.readouts[q].active_splits() == 0 || m.heads[q][0].brier_ema < 0.01)
            };
            let mut reps = Vec::<usize>::new();
            for &q in &active {
                let close = |&r: &usize| {
                    let d = |h: usize| {
                        (m.heads[q][h].predict().0 - m.heads[r][h].predict().0).abs() < 0.12
                    };
                    ok(r) && (0..m.cfg.horizon).all(d)
                };
                cls[q] = ok(q)
                    .then(|| reps.iter().position(close))
                    .flatten()
                    .unwrap_or_else(|| {
                        reps.push(q);
                        reps.len() - 1
                    }) as u8;
            }
            let mut k = reps.len();
            for _ in 0..ns {
                let (mut sigs, mut nxt) = (Vec::new(), vec![0u8; ns]);
                for &q in &active {
                    let s = (cls[q], m.graph.0[q].remap(&cls));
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
            return;
        }
        let f: Vec<_> = (0..k)
            .map(|c| *active.iter().find(|&&q| cls[q] == c as u8).unwrap())
            .collect();
        m.graph.0 = f.iter().map(|&r| m.graph.0[r].remap(&cls)).collect();
        m.heads = f.iter().map(|&r| m.heads[r].clone()).collect();
        m.readouts = f.iter().map(|&r| m.readouts[r].clone()).collect();
        m.init_loss = f.iter().map(|&r| m.init_loss[r]).collect();
        m.edge_hits = vec![[0, 0]; k];
        m.init_q = if reach[m.init_q as usize] {
            cls[m.init_q as usize]
        } else {
            0
        };
        rt.cur_q = if reach[rt.cur_q as usize] {
            cls[rt.cur_q as usize]
        } else {
            m.init_q
        };
        rt.h_hist = [None; MAX_HORIZON];
        rt.probe_valid = false;
        m.shadows.clear();
        m.recent_rejected.clear();
        m.stats.pruned_unreachable += pruned as u64;
        m.stats.bisim_merged += merged as u64;
    }
}
