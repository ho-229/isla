//! Strictly read-only, domain-agnostic backward-chaining AND/OR hierarchical subgoal planner
//! (`CausalSubgoalPlanner`) and subgoal-scaffolded active epistemic curiosity (`CuriosityMemory` + `plan_curiosity_action`).

use crate::{agency::ReafferenceField, recruit::ResidualRecruitZone, stream::ChannelAgency, stream_zones::{CrossChannelConjZone, StreamGoalZone}};
use serde::{Deserialize, Serialize};

const MIN_EDGE_AUTH: f32 = 0.50; const MAX_CHAIN_DEPTH: usize = 12; const PLAN_GAMMA: f32 = 0.90;
const CONFIRM_CAP: u16 = 44; const CONFIRM_RISING_CAP: u16 = 110; const CONFIRM_SSA_CAP: u16 = 48;
const PROBE_CAP: u16 = 14; const PAIR_CAP: u16 = 6; const PAIR_MAX_CH: usize = 12;

/// Read-only view of matured 2D proprioceptive motor grounding for 2D->stream bridge channels.
#[derive(Clone, Copy)]
pub struct BridgeMotor<'a> { pub offset: usize, pub width: i32, pub height: i32, pub agency: &'a ReafferenceField }

/// Auditable read-only subgoal plan returned by [`crate::Agent::query_subgoal_plan`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubgoalPlan { pub goal_channel: usize, pub goal_auth: f32, pub first_action: u16, pub planned_steps: f32, pub expected_net_value: f32, pub subgoal_chain: Vec<(usize, u8)> }

/// Epistemic frontier kind targeted by active curiosity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CuriosityKind { ConfirmEdge, ConfirmSSA, ExploreReachable, ExplorePair }

/// Auditable read-only active-curiosity plan returned by [`crate::Agent::query_curiosity_plan`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CuriosityPlan { pub kind: CuriosityKind, pub target_channel: usize, pub source_channel: usize, pub probe_action: u16, pub first_action: u16, pub planned_steps: f32, pub visits: u16 }

/// Graph-owned visit memory for finite, Noisy-TV-immune epistemic frontier probing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CuriosityMemory { channels: usize, num_actions: usize, has_prev: bool, updates: u64, prev_obs: Vec<u8>, #[serde(default)] prev_valid_len: usize, sa_visits: Vec<u16>, pair_visits: Vec<u16> }

impl CuriosityMemory {
    pub fn new(channels: u16, num_actions: u16) -> Self {
        let (nc, na) = (usize::from(channels), usize::from(num_actions));
        Self { channels: nc, num_actions: na, has_prev: false, updates: 0, prev_obs: vec![0; nc], prev_valid_len: nc, sa_visits: vec![0; nc * 2 * na], pair_visits: if nc <= PAIR_MAX_CH { vec![0u16; nc * nc * na] } else { Vec::new() } }
    }
    pub fn clear_continuity(&mut self) { self.has_prev = false; self.prev_valid_len = 0; self.prev_obs.fill(0); }
    pub fn reconnect(&mut self, opening: &[u8]) { self.reconnect_masked(opening, opening.len()); }
    pub fn reconnect_masked(&mut self, opening: &[u8], valid_len: usize) { self.clear_continuity(); if opening.len() == self.channels { self.prev_obs.copy_from_slice(opening); self.prev_valid_len = valid_len.min(self.channels); self.has_prev = true; } }
    pub fn step(&mut self, obs: Option<&[u8]>, prev_action: Option<u16>, learn: bool) { self.step_masked(obs, obs.map_or(0, <[u8]>::len), prev_action, learn); }
    pub fn step_masked(&mut self, obs: Option<&[u8]>, valid_len: usize, prev_action: Option<u16>, learn: bool) {
        let Some(o) = obs else { self.clear_continuity(); return; };
        if o.len() != self.channels { return; }
        let cur_vl = valid_len.min(self.channels);
        if !self.has_prev { self.prev_obs.copy_from_slice(o); self.prev_valid_len = cur_vl; self.has_prev = true; return; }
        let prev_vl = self.prev_valid_len.min(self.channels);
        if learn && let Some(a) = prev_action && usize::from(a) < self.num_actions {
            let (ai, na) = (usize::from(a), self.num_actions);
            self.updates = self.updates.saturating_add(1);
            for (c, &pv) in self.prev_obs[..prev_vl].iter().enumerate() { let i = (c * 2 + usize::from(pv != 0)) * na + ai; self.sa_visits[i] = self.sa_visits[i].saturating_add(1); }
            if !self.pair_visits.is_empty() { for i in 0..prev_vl { if self.prev_obs[i] == 0 { continue; } for j in (i + 1)..prev_vl { if self.prev_obs[j] != 0 { let k = (i * self.channels + j) * na + ai; self.pair_visits[k] = self.pair_visits[k].saturating_add(1); } } } }
        }
        self.prev_obs.copy_from_slice(o); self.prev_valid_len = cur_vl;
    }
    pub fn migrate_and_validate(&mut self, nc: usize, na: usize) -> Result<(), crate::CoreError> {
        if self.channels != nc || self.num_actions != na || self.prev_obs.len() != nc || self.sa_visits.len() != nc * 2 * na {
            return Err(crate::CoreError::Serialization("CuriosityMemory dimension mismatch".into()));
        }
        if self.prev_valid_len == 0 && self.has_prev { self.prev_valid_len = nc; }
        Ok(())
    }
    #[inline] pub fn updates(&self) -> u64 { self.updates }
    #[inline] pub fn sa(&self, c: usize, bit: u8, a: u16) -> u16 { self.sa_visits.get((c * 2 + usize::from(bit != 0)) * self.num_actions + usize::from(a)).copied().unwrap_or(0) }
    #[inline] pub fn pair(&self, i: usize, j: usize, a: u16) -> u16 { if self.pair_visits.is_empty() { return u16::MAX; } self.pair_visits.get((i.min(j) * self.channels + i.max(j)) * self.num_actions + usize::from(a)).copied().unwrap_or(u16::MAX) }
}

#[derive(Clone)] struct CausalOp { reqs: Vec<(usize, u8)>, action: Option<u16>, step_cost: f32, eff_cost: f32 }
#[derive(Clone)] struct SubPlan { first_action: u16, steps: f32, effort: f32, chain: Vec<(usize, u8)> }
#[inline] fn p_tgt(p: f32, bit: u8) -> f32 { if bit == 1 { p } else { 1.0 - p } }
fn keep_near_best(cands: Vec<(f32, CausalOp)>) -> Vec<CausalOp> { let cut = (cands.iter().map(|x| x.0).fold(0.0f32, f32::max) - 0.08).max(0.65); cands.into_iter().filter(|x| x.0 >= cut).map(|x| x.1).collect() }

struct PlanCtx<'a> { cur: &'a [u8], prev: &'a [u8], na: usize, use_cost: bool, stream: &'a ChannelAgency, cross: Option<&'a CrossChannelConjZone>, recruit: Option<&'a ResidualRecruitZone>, goal: Option<&'a StreamGoalZone>, bridge: Option<BridgeMotor<'a>> }

impl<'a> PlanCtx<'a> {
    #[inline] fn eff(&self, a: u16) -> f32 { if self.use_cost { self.goal.map_or(0.0, |g| g.action_effort(a)) } else { 0.0 } }
    #[inline] fn rank(&self, p: &SubPlan) -> f32 { p.steps + if self.use_cost { 6.0 * p.effort } else { 0.0 } }
    #[inline] fn stream_auth1(&self, c: usize) -> f32 { if self.stream.config().use_event_driven && !self.stream.is_ever_active(c) { 0.0 } else { self.stream.gate(c, 1).map_or(0.0, |g| g.authority()) } }
    fn is_controllable(&self, c: usize) -> bool {
        self.bridge.is_some_and(|bm| bm.agency.local_gate.authority() >= MIN_EDGE_AUTH && c >= bm.offset && (c - bm.offset) <= 2)
            || self.stream_auth1(c) >= MIN_EDGE_AUTH
            || self.cross.is_some_and(|xc| xc.best_plan_edge(c, MIN_EDGE_AUTH).is_some())
            || self.recruit.is_some_and(|rc| rc.best_ssa_edge(c, MIN_EDGE_AUTH).is_some())
    }
    fn tier_ops(&self, tier: u8, c: usize, tgt: u8) -> Vec<CausalOp> {
        let mut ops = Vec::new();
        match tier {
            0 => if let Some(rc) = self.recruit {
                let mut cands = Vec::new();
                for (s1, s2, _, _) in rc.mature_ssa_edges(c, MIN_EDGE_AUTH) {
                    for v1 in 0..=1u8 { for v2 in 0..=1u8 { for a in 0..self.na as u16 {
                        let p = p_tgt(rc.query_ssa_from(c, s1, s2, v1, v2, a).unwrap_or(0.5), tgt);
                        if p < 0.65 { continue; }
                        let (p1, p2) = (p_tgt(rc.query_ssa_from(c, s1, s2, 1 - v1, v2, a).unwrap_or(0.5), tgt), p_tgt(rc.query_ssa_from(c, s1, s2, v1, 1 - v2, a).unwrap_or(0.5), tgt));
                        if p - p1 >= 0.40 && p - p2 >= 0.40 { cands.push((p, CausalOp { reqs: vec![(s1, v1), (s2, v2)], action: Some(a), step_cost: 1.0 / p.min(1.0), eff_cost: self.eff(a) })); }
                    } } }
                }
                return keep_near_best(cands);
            },
            1 => if let Some(xc) = self.cross {
                let mut cands = Vec::new();
                for (s, ls, _, _) in xc.mature_plan_edges(c, MIN_EDGE_AUTH) {
                    for sv in 0..=1u8 { for a in 0..self.na as u16 {
                        if !xc.cross_visited(c, s, ls, self.cur[c], sv, a) { continue; }
                        let p = p_tgt(xc.query_cross_from(c, s, ls, self.cur[c], sv, a).unwrap_or(0.5), tgt);
                        if p < 0.65 { continue; }
                        let state_cf = xc.cross_visited(c, s, ls, self.cur[c], 1 - sv, a)
                            && p - p_tgt(xc.query_cross_from(c, s, ls, self.cur[c], 1 - sv, a).unwrap_or(0.5), tgt) >= 0.45;
                        let live_sv = if ls == 1 { self.cur[s] == sv } else { self.prev[s] == sv };
                        let act_cf = live_sv && (0..self.na as u16).any(|a2| a2 != a && xc.cross_visited(c, s, ls, self.cur[c], sv, a2)
                            && p - p_tgt(xc.query_cross_from(c, s, ls, self.cur[c], sv, a2).unwrap_or(0.5), tgt) >= 0.45);
                        if state_cf || act_cf {
                            let (reqs, sc) = if live_sv { (Vec::new(), 1.0 / p.min(1.0)) } else if ls == 1 { (vec![(s, sv)], 1.0 / p.min(1.0)) } else { (vec![(s, sv)], 2.0 / p.min(1.0)) };
                            cands.push((p, CausalOp { reqs, action: Some(a), step_cost: sc, eff_cost: self.eff(a) }));
                        }
                    } }
                }
                return keep_near_best(cands);
            },
            2 => {
                if let Some(bm) = self.bridge && bm.agency.local_gate.authority() >= MIN_EDGE_AUTH && c >= bm.offset {
                    let (bi, want) = (c - bm.offset, if tgt == 1 { 1 } else { -1 });
                    if bi <= 1 {
                        let rem = bm.agency.belief_peak().map_or(2.0, |(px, py, _)| { let (pos, half) = if bi == 0 { (px, bm.width / 2) } else { (py, bm.height / 2) }; if tgt == 1 { (half - pos).max(1) as f32 } else { (pos - (half - 1)).max(1) as f32 } });
                        let dir = if bi == 0 { (want, 0) } else { (0, want) };
                        for a in 0..self.na as u16 { if bm.agency.cardinal_dir(a) == Some(dir) { ops.push(CausalOp { reqs: Vec::new(), action: Some(a), step_cost: rem, eff_cost: rem * self.eff(a) }); } }
                    } else if bi == 2 && tgt == 1 {
                        for a in 0..self.na as u16 { if bm.agency.cardinal_dir(a).is_some() { ops.push(CausalOp { reqs: Vec::new(), action: Some(a), step_cost: 1.0, eff_cost: self.eff(a) }); } }
                    }
                }
                if ops.is_empty() && self.stream_auth1(c) >= MIN_EDGE_AUTH {
                    let ps: Vec<f32> = (0..self.na as u16).map(|a| p_tgt(self.stream.query_channel_from(c, 1, self.cur[c], a).unwrap_or(0.5), tgt)).collect();
                    for a in 0..self.na {
                        let bo = ps.iter().enumerate().filter(|&(j, _)| j != a).map(|(_, &v)| v).fold(0.0f32, f32::max);
                        if ps[a] >= 0.65 || (ps[a] >= 0.30 && ps[a] >= bo + 0.25) { ops.push(CausalOp { reqs: Vec::new(), action: Some(a as u16), step_cost: 1.0 / ps[a].min(1.0), eff_cost: self.eff(a as u16) }); }
                    }
                }
            }
            _ => if let Some(xc) = self.cross && let Some((s, p0, p1)) = xc.best_state_relay(c, 1) {
                for sb in 0..=1u8 { let p = p_tgt(if sb == 0 { p0 } else { p1 }, tgt); if p >= 0.65 { ops.push(CausalOp { reqs: vec![(s, sb)], action: None, step_cost: 1.0 / p.min(1.0), eff_cost: 0.0 }); } }
            },
        }
        ops
    }
    fn is_persistent(&self, c: usize, bit: u8) -> bool {
        let avg = |f: &dyn Fn(u16) -> f32| (0..self.na as u16).map(|a| p_tgt(f(a), bit)).sum::<f32>() / self.na as f32;
        if let Some(rc) = self.recruit && let Some((s1, s2, _, _, _)) = rc.best_ssa_edge(c, MIN_EDGE_AUTH) { return avg(&|a| rc.query_ssa_from(c, s1, s2, self.cur[s1], self.cur[s2], a).unwrap_or(0.5)) >= 0.65; }
        if let Some(xc) = self.cross && let Some((s, ls, _, _)) = xc.best_plan_edge(c, MIN_EDGE_AUTH) { return avg(&|a| xc.query_cross_from(c, s, ls, bit, self.cur[s], a).unwrap_or(0.5)) >= 0.65; }
        if self.stream_auth1(c) >= MIN_EDGE_AUTH { return avg(&|a| self.stream.query_channel_from(c, 1, bit, a).unwrap_or(0.5)) >= 0.65; }
        true
    }
    fn predict_next_1step(&self, c: usize, a: u16) -> f32 {
        if let Some(rc) = self.recruit && let Some((s1, s2, _, _, _)) = rc.best_ssa_edge(c, MIN_EDGE_AUTH) { return rc.query_ssa_from(c, s1, s2, self.cur[s1], self.cur[s2], a).unwrap_or(0.5); }
        if let Some(xc) = self.cross && let Some((s, ls, _, _)) = xc.best_plan_edge(c, MIN_EDGE_AUTH) { return xc.query_cross_from(c, s, ls, self.cur[c], if ls == 1 { self.cur[s] } else { self.prev[s] }, a).unwrap_or(0.5); }
        if self.stream_auth1(c) >= MIN_EDGE_AUTH { return self.stream.query_channel_from(c, 1, self.cur[c], a).unwrap_or(0.5); }
        if let Some(xc) = self.cross && let Some((s, p0, p1)) = xc.best_state_relay(c, 1) { return if self.cur[s] == 0 { p0 } else { p1 }; }
        self.cross.map_or_else(|| self.stream.query_world(c).unwrap_or(0.5), |xc| xc.base_prob(c))
    }
    fn solve_pair(&self, p1: usize, b1: u8, p2: usize, b2: u8, depth: usize, visited: &mut Vec<(usize, u8)>) -> Option<SubPlan> {
        let (a1, a2) = (self.solve(p1, b1, depth, visited)?, self.solve(p2, b2, depth, visited)?);
        let f1 = match (self.is_persistent(p1, b1), self.is_persistent(p2, b2)) { (true, false) => true, (false, true) => false, _ => (self.rank(&a1), p1) <= (self.rank(&a2), p2) };
        let (mut first, second) = if f1 { (a1, a2) } else { (a2, a1) };
        first.steps += second.steps; first.effort += second.effort; first.chain.extend(second.chain); Some(first)
    }
    fn solve(&self, c: usize, tgt: u8, depth: usize, visited: &mut Vec<(usize, u8)>) -> Option<SubPlan> {
        if depth == 0 || visited.contains(&(c, tgt)) { return None; }
        visited.push((c, tgt)); let mut best: Option<SubPlan> = None;
        for tier in 0..4u8 {
            for op in self.tier_ops(tier, c, tgt) {
                let unmet: Vec<(usize, u8)> = op.reqs.iter().copied().filter(|&(p, b)| self.cur[p] != b).collect();
                let cand = match unmet.as_slice() {
                    [] => op.action.map(|a| SubPlan { first_action: a, steps: op.step_cost, effort: op.eff_cost, chain: vec![(c, tgt)] }),
                    &[(p, b)] => self.solve(p, b, depth - 1, visited).map(|mut s| { s.steps += op.step_cost; s.effort += op.eff_cost; s.chain.push((c, tgt)); s }),
                    &[(p1, b1), (p2, b2)] => self.solve_pair(p1, b1, p2, b2, depth - 1, visited).map(|mut s| { s.steps += op.step_cost; s.effort += op.eff_cost; s.chain.push((c, tgt)); s }),
                    _ => None,
                };
                if let Some(cp) = cand && best.as_ref().is_none_or(|b| self.rank(&cp) < self.rank(b) - 1e-6) { best = Some(cp); }
            }
            if best.is_some() { break; }
        }
        visited.pop(); best
    }
    fn scaffold(&self, reqs: &[(usize, u8)], probe_a: u16, visited: &mut Vec<(usize, u8)>) -> Option<(u16, f32)> {
        let unmet: Vec<(usize, u8)> = reqs.iter().copied().filter(|&(p, b)| self.cur[p] != b).collect(); visited.clear();
        match unmet.as_slice() { [] => Some((probe_a, 1.0)), &[(p, b)] => self.solve(p, b, MAX_CHAIN_DEPTH, visited).map(|s| (s.first_action, s.steps + 1.0)), &[(p1, b1), (p2, b2)] => self.solve_pair(p1, b1, p2, b2, MAX_CHAIN_DEPTH, visited).map(|s| (s.first_action, s.steps + 1.0)), _ => None }
    }
}

/// Strictly read-only hierarchical AND/OR subgoal planner over mature learned causal edges.
pub fn plan_subgoal_action(stream: &ChannelAgency, cross: Option<&CrossChannelConjZone>, recruit: Option<&ResidualRecruitZone>, goal: &StreamGoalZone, use_cost: bool, bridge: Option<BridgeMotor<'_>>) -> Option<SubgoalPlan> {
    let (nc, na) = (usize::from(stream.config().channels), usize::from(stream.config().num_actions));
    let (mut pos_goals, mut hazards) = (Vec::new(), Vec::new());
    for c in 0..nc { let (Some(g), w) = (goal.gate(c), goal.utility_weight(c)) else { continue; }; let ga = g.authority(); if ga >= MIN_EDGE_AUTH { if w >= 0.15 { pos_goals.push((c, w, ga)); } else if w <= -0.15 { hazards.push((c, w)); } } }
    if pos_goals.is_empty() { return None; }
    let cur: Vec<u8> = (0..nc).map(|c| cross.and_then(|x| x.state_bit(c, 1)).unwrap_or_else(|| stream.prev_bit(c))).collect();
    let prev: Vec<u8> = (0..nc).map(|c| cross.and_then(|x| x.state_bit(c, 2)).unwrap_or(0)).collect();
    let ctx = PlanCtx { cur: &cur, prev: &prev, na, use_cost, stream, cross, recruit, goal: Some(goal), bridge };
    let (mut best, mut visited) = (None::<SubgoalPlan>, Vec::with_capacity(MAX_CHAIN_DEPTH));
    for (gc, w_u, g_auth) in pos_goals {
        visited.clear();
        let Some(sp) = ctx.solve(gc, 1, MAX_CHAIN_DEPTH, &mut visited) else { continue; };
        let haz_pen: f32 = hazards.iter().map(|&(h, hw)| hw * ctx.predict_next_1step(h, sp.first_action)).sum();
        let net = PLAN_GAMMA.powf((sp.steps - 1.0).max(0.0)) * w_u - if use_cost { sp.effort } else { 0.0 } + haz_pen;
        if net > 0.05 && best.as_ref().is_none_or(|b| net > b.expected_net_value + 1e-6) { best = Some(SubgoalPlan { goal_channel: gc, goal_auth: g_auth, first_action: sp.first_action, planned_steps: sp.steps, expected_net_value: net, subgoal_chain: sp.chain }); }
    }
    best
}

/// Strictly read-only subgoal-scaffolded active epistemic curiosity planner (Noisy-TV immune, 2-factor counterfactual control).
pub fn plan_curiosity_action(stream: &ChannelAgency, cross: Option<&CrossChannelConjZone>, recruit: Option<&ResidualRecruitZone>, goal: Option<&StreamGoalZone>, mem: &CuriosityMemory, bridge: Option<BridgeMotor<'_>>) -> Option<CuriosityPlan> {
    let (nc, na) = (usize::from(stream.config().channels), usize::from(stream.config().num_actions));
    let cur: Vec<u8> = (0..nc).map(|c| cross.and_then(|x| x.state_bit(c, 1)).unwrap_or_else(|| stream.prev_bit(c))).collect();
    let prev: Vec<u8> = (0..nc).map(|c| cross.and_then(|x| x.state_bit(c, 2)).unwrap_or(0)).collect();
    let ctx = PlanCtx { cur: &cur, prev: &prev, na, use_cost: false, stream, cross, recruit, goal, bridge };
    let ctrl: Vec<bool> = (0..nc).map(|c| ctx.is_controllable(c)).collect();
    let mut visited = Vec::with_capacity(MAX_CHAIN_DEPTH);
    let pick = |b: &mut Option<(f32, CuriosityPlan)>, sc: f32, p: CuriosityPlan| { if b.as_ref().is_none_or(|x| sc > x.0 + 1e-6) { *b = Some((sc, p)); } };

    if let Some(xc) = cross {
        let mut best = None;
        for dst in 0..nc {
            if cur[dst] != 0 || ctx.stream_auth1(dst) >= 0.58 || xc.best_plan_edge(dst, 0.58).is_some() { continue; }
            for src in 0..nc {
            if src == dst || !ctrl[src] { continue; }
            let Some(g) = xc.cross_gate(dst, src, 1, 1) else { continue; };
            let auth = g.authority();
            if auth >= 0.58 || !(auth >= 0.05 || (g.wins >= 2 && g.brier_ema() < 0.08)) { continue; }
            let cap = if auth >= 0.05 { CONFIRM_RISING_CAP } else { CONFIRM_CAP };
            for sv in 0..=1u8 { for a in 0..na as u16 {
                if !xc.cross_visited(dst, src, 1, 0, sv, a) { continue; }
                let p = xc.query_cross_from(dst, src, 1, 0, sv, a).unwrap_or(0.5);
                if p < 0.58 { continue; }
                let pf = xc.query_cross_from(dst, src, 1, 0, 1 - sv, a).unwrap_or(0.5);
                if p - pf < 0.30 { continue; }
                let (vp, vn) = (mem.sa(src, sv, a), mem.sa(src, 1 - sv, a));
                let ret_ctrl = g.retractions > 0 && p >= 0.85 && p - pf >= 0.65 && g.brier_ema() < 0.05 && vn < vp && cur[src] == 1 - sv;
                let edge_tries = g.distinguishable.min(u64::from(u16::MAX)) as u16;
                let phase_fb = vp >= cap && !ret_ctrl && g.wins >= 2 && g.losses * 4 <= g.wins && g.brier_ema() < 0.04 && edge_tries < cap;
                if vp >= cap && !ret_ctrl && !phase_fb { continue; }
                let use_v = if phase_fb { edge_tries } else { vp };
                let v_oth: u16 = (0..na as u16).filter(|&j| j != a).map(|j| mem.sa(src, sv, j)).fold(0u16, u16::saturating_add);
                let ac = (0..na as u16).filter(|&j| j != a).min_by_key(|&j| mem.sa(src, sv, j)).unwrap_or(a);
                let probe = if (vp.saturating_add(v_oth)) % 2 == 1 { ac } else { a };
                let Some((fa, st)) = (if (ret_ctrl || usize::from(vn) * 2 < usize::from(vp)) && cur[src] == 1 - sv { Some((a, 1.0)) } else { ctx.scaffold(&[(src, sv)], probe, &mut visited) }) else { continue; };
                pick(&mut best, (p - pf) * 20.0 + cap.saturating_sub(use_v) as f32 + if cur[src] == sv { 4.0 } else { 0.0 } - 0.5 * st, CuriosityPlan { kind: CuriosityKind::ConfirmEdge, target_channel: dst, source_channel: src, probe_action: probe, first_action: fa, planned_steps: st, visits: use_v });
            } }
        } }
        if let Some((_, p)) = best { return Some(p); }
    }
    if let Some(rc) = recruit {
        let mut best = None;
        for dst in 0..nc { if cur[dst] != 0 { continue; } for (s1, s2, auth, wins, losses, age) in rc.candidate_ssa_edges(dst) {
            if auth >= 0.62 || !ctrl[s1] || !ctrl[s2] || !(auth >= 0.05 || (age >= 40 && wins >= 2 && wins + 4 >= losses)) { continue; }
            for a in 0..na as u16 {
                let p = rc.query_ssa_from(dst, s1, s2, 1, 1, a).unwrap_or(0.5);
                if p < 0.58 || p - rc.query_ssa_from(dst, s1, s2, 0, 1, a).unwrap_or(0.5) < 0.30 || p - rc.query_ssa_from(dst, s1, s2, 1, 0, a).unwrap_or(0.5) < 0.30 { continue; }
                let vp = mem.pair(s1, s2, a); if vp >= CONFIRM_SSA_CAP { continue; }
                let v_oth: u16 = (0..na as u16).filter(|&j| j != a).map(|j| mem.pair(s1, s2, j)).fold(0u16, u16::saturating_add);
                let ac = (0..na as u16).filter(|&j| j != a).min_by_key(|&j| mem.pair(s1, s2, j)).unwrap_or(a);
                let probe = if (vp.saturating_add(v_oth)) % 2 == 1 { ac } else { a };
                let Some((fa, st)) = ctx.scaffold(&[(s1, 1), (s2, 1)], probe, &mut visited) else { continue; };
                pick(&mut best, (CONFIRM_SSA_CAP - vp) as f32 + 20.0 - 0.5 * st, CuriosityPlan { kind: CuriosityKind::ConfirmSSA, target_channel: dst, source_channel: s1, probe_action: probe, first_action: fa, planned_steps: st, visits: vp });
            }
        } }
        if let Some((_, p)) = best { return Some(p); }
    }
    let mut best_ex = None;
    for c in 0..nc {
        if !ctrl[c] { continue; }
        let Some((a_min, v_min)) = (0..na as u16).map(|a| (a, mem.sa(c, 1, a))).min_by_key(|&(_, v)| v) else { continue; };
        if v_min >= PROBE_CAP { continue; }
        let Some((fa, st)) = ctx.scaffold(&[(c, 1)], a_min, &mut visited) else { continue; };
        pick(&mut best_ex, (PROBE_CAP - v_min) as f32 * 4.0 + if cur[c] == 1 { 2.0 } else { 0.0 } - 0.25 * st, CuriosityPlan { kind: CuriosityKind::ExploreReachable, target_channel: c, source_channel: c, probe_action: a_min, first_action: fa, planned_steps: st, visits: v_min });
    }
    if let Some((_, p)) = best_ex { return Some(p); }
    if nc <= PAIR_MAX_CH && recruit.is_some() {
        let mut best_p = None;
        for i in 0..nc { if !ctrl[i] || !ctx.is_persistent(i, 1) { continue; } for j in (i + 1)..nc {
            if !ctrl[j] || !ctx.is_persistent(j, 1) { continue; }
            let Some((a_min, v_min)) = (0..na as u16).map(|a| (a, mem.pair(i, j, a))).min_by_key(|&(_, v)| v) else { continue; };
            if v_min >= PAIR_CAP { continue; }
            let Some((fa, st)) = ctx.scaffold(&[(i, 1), (j, 1)], a_min, &mut visited) else { continue; };
            pick(&mut best_p, (PAIR_CAP - v_min) as f32 * 4.0 - 0.25 * st, CuriosityPlan { kind: CuriosityKind::ExplorePair, target_channel: j, source_channel: i, probe_action: a_min, first_action: fa, planned_steps: st, visits: v_min });
        } }
        if let Some((_, p)) = best_p { return Some(p); }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{graph::Mode, stream::StreamConfig};
    #[test] fn subgoal_and_curiosity_deep_chain_and_noise_immunity_both_modes() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let (mut st, mut xc, mut gz) = (ChannelAgency::new(StreamConfig::new(5, 4, 2, 9600, mode)).unwrap(), CrossChannelConjZone::new(5, 4, 2, 2, 9601, mode).unwrap(), StreamGoalZone::new(5, 4, mode).unwrap());
            let (mut s, mut r) = ([0u8; 5], 9600u64); st.reconnect(&s).unwrap(); xc.reconnect(&s).unwrap();
            for _ in 0..800 { r = r.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1); let a = ((r >> 32) % 4) as u16; let mut ns = s; if s[3] == 1 && a == 3 { ns = [0, 0, 0, 0, 1]; } else { ns[4] = 0; if a == 0 { ns[0] = 1; } if s[0] == 1 && a == 1 { ns[1] = 1; } if s[1] == 1 && a == 2 { ns[2] = 1; } if s[2] == 1 && a == 3 { ns[3] = 1; } } st.step(Some(&ns), Some(a), true).unwrap(); xc.step(Some(&ns), Some(a), true).unwrap(); gz.step(Some(&ns), Some(a), 0.0, 0.01, true).unwrap(); s = ns; }
            assert!(plan_subgoal_action(&st, Some(&xc), None, &gz, true, None).is_none());
            for _ in 0..40 { gz.step(Some(&[0, 0, 0, 0, 1]), Some(3), 1.0, 0.01, true).unwrap(); gz.step(Some(&[0; 5]), Some(0), 0.0, 0.01, true).unwrap(); }
            st.reconnect(&[0; 5]).unwrap(); xc.reconnect(&[0; 5]).unwrap();
            let plan = plan_subgoal_action(&st, Some(&xc), None, &gz, true, None).expect("5-step chain plan");
            assert_eq!((plan.goal_channel, plan.first_action, plan.subgoal_chain.len()), (4, 0, 5));

            let (mut st2, mut xc2, mut cm) = (ChannelAgency::new(StreamConfig::new(6, 4, 2, 9610, mode)).unwrap(), CrossChannelConjZone::new(6, 4, 2, 2, 9611, mode).unwrap(), CuriosityMemory::new(6, 4));
            let (mut s2, mut r2, mut pa) = ([0u8; 6], 9610u64, None); st2.reconnect(&s2).unwrap(); xc2.reconnect(&s2).unwrap(); cm.reconnect(&s2);
            for _ in 0..1_500 {
                st2.step(Some(&s2), pa, true).unwrap(); xc2.step(Some(&s2), pa, true).unwrap(); cm.step(Some(&s2), pa, true);
                r2 = r2.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let a = if (r2 >> 32) % 5 != 0 && let Some(cp) = plan_curiosity_action(&st2, Some(&xc2), None, None, &cm, None) { cp.first_action } else { ((r2 >> 40) % 4) as u16 };
                s2 = [u8::from(a == 0), u8::from(s2[0] == 1 && a == 1), u8::from(s2[1] == 1 && a == 2), u8::from(s2[2] == 1 && a == 3), u8::from(s2[3] == 1 && a == 0), ((r2 >> 48) & 1) as u8]; pa = Some(a);
            }
            assert!(xc2.max_authority(4) >= 0.55 && xc2.max_authority(5) == 0.0 && st2.max_authority(5) == 0.0);
        }
    }
}
