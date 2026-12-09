//! Strictly read-only, domain-agnostic backward-chaining AND/OR hierarchical subgoal planner
//! (`CausalSubgoalPlanner`) over online-learned sparse spiking causal graphs (`StreamStack`).
//! Zero task labels or oracle state: goals come only from experienced utility (`StreamGoalZone`).

use crate::{agency::ReafferenceField, recruit::ResidualRecruitZone, stream::ChannelAgency, stream_zones::{CrossChannelConjZone, StreamGoalZone}};
use serde::{Deserialize, Serialize};

const MIN_EDGE_AUTH: f32 = 0.50;
const MAX_CHAIN_DEPTH: usize = 12;
const PLAN_GAMMA: f32 = 0.90;

/// Read-only view of matured 2D proprioceptive motor grounding for 2D->stream bridge channels.
#[derive(Clone, Copy)]
pub struct BridgeMotor<'a> { pub offset: usize, pub width: i32, pub height: i32, pub agency: &'a ReafferenceField }

/// Auditable read-only subgoal plan returned by [`crate::Agent::query_subgoal_plan`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubgoalPlan {
    pub goal_channel: usize, pub goal_auth: f32, pub first_action: u16,
    pub planned_steps: f32, pub expected_net_value: f32, pub subgoal_chain: Vec<(usize, u8)>,
}

#[derive(Clone)] struct CausalOp { reqs: Vec<(usize, u8)>, action: Option<u16>, step_cost: f32, eff_cost: f32 }
#[derive(Clone)] struct SubPlan { first_action: u16, steps: f32, effort: f32, chain: Vec<(usize, u8)> }
#[inline] fn p_tgt(p: f32, bit: u8) -> f32 { if bit == 1 { p } else { 1.0 - p } }
fn keep_near_best(cands: Vec<(f32, CausalOp)>) -> Vec<CausalOp> { let cut = (cands.iter().map(|x| x.0).fold(0.0f32, f32::max) - 0.08).max(0.65); cands.into_iter().filter(|x| x.0 >= cut).map(|x| x.1).collect() }

struct PlanCtx<'a> {
    cur: &'a [u8], prev: &'a [u8], na: usize, use_cost: bool,
    stream: &'a ChannelAgency, cross: Option<&'a CrossChannelConjZone>,
    recruit: Option<&'a ResidualRecruitZone>, goal: &'a StreamGoalZone, bridge: Option<BridgeMotor<'a>>,
}

impl<'a> PlanCtx<'a> {
    #[inline] fn eff(&self, a: u16) -> f32 { if self.use_cost { self.goal.action_effort(a) } else { 0.0 } }
    #[inline] fn rank(&self, p: &SubPlan) -> f32 { p.steps + if self.use_cost { 6.0 * p.effort } else { 0.0 } }

    fn tier_ops(&self, tier: u8, c: usize, tgt: u8) -> Vec<CausalOp> {
        let mut ops = Vec::new();
        match tier {
            0 => if let Some(rc) = self.recruit {
                let mut cands = Vec::new();
                for (s1, s2, _, _) in rc.mature_ssa_edges(c, MIN_EDGE_AUTH) {
                    for v1 in 0..=1u8 { for v2 in 0..=1u8 { for a in 0..self.na as u16 {
                        let p = p_tgt(rc.query_ssa_from(c, s1, s2, v1, v2, a).unwrap_or(0.5), tgt);
                        if p < 0.65 { continue; }
                        let p1 = p_tgt(rc.query_ssa_from(c, s1, s2, 1 - v1, v2, a).unwrap_or(0.5), tgt);
                        let p2 = p_tgt(rc.query_ssa_from(c, s1, s2, v1, 1 - v2, a).unwrap_or(0.5), tgt);
                        if p - p1 >= 0.40 && p - p2 >= 0.40 { cands.push((p, CausalOp { reqs: vec![(s1, v1), (s2, v2)], action: Some(a), step_cost: 1.0 / p.min(1.0), eff_cost: self.eff(a) })); }
                    } } }
                }
                return keep_near_best(cands);
            },
            1 => if let Some(xc) = self.cross {
                let mut cands = Vec::new();
                for (s, ls, _, _) in xc.mature_plan_edges(c, MIN_EDGE_AUTH) {
                    for sv in 0..=1u8 { for a in 0..self.na as u16 {
                        let p = p_tgt(xc.query_cross_from(c, s, ls, self.cur[c], sv, a).unwrap_or(0.5), tgt);
                        if p < 0.65 { continue; }
                        let pf = p_tgt(xc.query_cross_from(c, s, ls, self.cur[c], 1 - sv, a).unwrap_or(0.5), tgt);
                        if p - pf >= 0.45 {
                            let (reqs, sc) = if ls == 1 { (vec![(s, sv)], 1.0 / p.min(1.0)) } else if self.prev[s] == sv { (Vec::new(), 1.0 / p.min(1.0)) } else { (vec![(s, sv)], 2.0 / p.min(1.0)) };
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
                if ops.is_empty() && self.stream.gate(c, 1).is_some_and(|g| g.authority() >= MIN_EDGE_AUTH) {
                    let ps: Vec<f32> = (0..self.na as u16).map(|a| p_tgt(self.stream.query_channel_from(c, 1, self.cur[c], a).unwrap_or(0.5), tgt)).collect();
                    for a in 0..self.na {
                        let best_other = ps.iter().enumerate().filter(|&(j, _)| j != a).map(|(_, &v)| v).fold(0.0f32, f32::max);
                        if ps[a] >= 0.65 || (ps[a] >= 0.30 && ps[a] >= best_other + 0.25) { ops.push(CausalOp { reqs: Vec::new(), action: Some(a as u16), step_cost: 1.0 / ps[a].min(1.0), eff_cost: self.eff(a as u16) }); }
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
        if self.stream.gate(c, 1).is_some_and(|g| g.authority() >= MIN_EDGE_AUTH) { return avg(&|a| self.stream.query_channel_from(c, 1, bit, a).unwrap_or(0.5)) >= 0.65; }
        true
    }

    fn predict_next_1step(&self, c: usize, a: u16) -> f32 {
        if let Some(rc) = self.recruit && let Some((s1, s2, _, _, _)) = rc.best_ssa_edge(c, MIN_EDGE_AUTH) { return rc.query_ssa_from(c, s1, s2, self.cur[s1], self.cur[s2], a).unwrap_or(0.5); }
        if let Some(xc) = self.cross && let Some((s, ls, _, _)) = xc.best_plan_edge(c, MIN_EDGE_AUTH) { return xc.query_cross_from(c, s, ls, self.cur[c], if ls == 1 { self.cur[s] } else { self.prev[s] }, a).unwrap_or(0.5); }
        if self.stream.gate(c, 1).is_some_and(|g| g.authority() >= MIN_EDGE_AUTH) { return self.stream.query_channel_from(c, 1, self.cur[c], a).unwrap_or(0.5); }
        if let Some(xc) = self.cross && let Some((s, p0, p1)) = xc.best_state_relay(c, 1) { return if self.cur[s] == 0 { p0 } else { p1 }; }
        self.cross.map_or_else(|| self.stream.query_world(c).unwrap_or(0.5), |xc| xc.base_prob(c))
    }

    fn solve(&self, c: usize, tgt: u8, depth: usize, visited: &mut Vec<(usize, u8)>) -> Option<SubPlan> {
        if depth == 0 || visited.contains(&(c, tgt)) { return None; }
        visited.push((c, tgt));
        let mut best: Option<SubPlan> = None;
        for tier in 0..4u8 {
            for op in self.tier_ops(tier, c, tgt) {
                let unmet: Vec<(usize, u8)> = op.reqs.iter().copied().filter(|&(p, b)| self.cur[p] != b).collect();
                let cand = match unmet.as_slice() {
                    [] => op.action.map(|a| SubPlan { first_action: a, steps: op.step_cost, effort: op.eff_cost, chain: vec![(c, tgt)] }),
                    &[(p, b)] => self.solve(p, b, depth - 1, visited).map(|mut sub| { sub.steps += op.step_cost; sub.effort += op.eff_cost; sub.chain.push((c, tgt)); sub }),
                    &[(p1, b1), (p2, b2)] => match (self.solve(p1, b1, depth - 1, visited), self.solve(p2, b2, depth - 1, visited)) {
                        (Some(a1), Some(a2)) => {
                            let first_is_1 = match (self.is_persistent(p1, b1), self.is_persistent(p2, b2)) { (true, false) => true, (false, true) => false, _ => (self.rank(&a1), p1) <= (self.rank(&a2), p2) };
                            let (mut first, second) = if first_is_1 { (a1, a2) } else { (a2, a1) };
                            first.steps += second.steps + op.step_cost; first.effort += second.effort + op.eff_cost;
                            first.chain.extend(second.chain); first.chain.push((c, tgt)); Some(first)
                        }
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(cp) = cand && best.as_ref().is_none_or(|b| self.rank(&cp) < self.rank(b) - 1e-6) { best = Some(cp); }
            }
            if best.is_some() { break; }
        }
        visited.pop(); best
    }
}

/// Strictly read-only hierarchical AND/OR subgoal planner over mature learned causal edges.
pub fn plan_subgoal_action(
    stream: &ChannelAgency, cross: Option<&CrossChannelConjZone>, recruit: Option<&ResidualRecruitZone>,
    goal: &StreamGoalZone, use_cost: bool, bridge: Option<BridgeMotor<'_>>,
) -> Option<SubgoalPlan> {
    let (nc, na) = (usize::from(stream.config().channels), usize::from(stream.config().num_actions));
    let (mut pos_goals, mut hazards) = (Vec::new(), Vec::new());
    for c in 0..nc {
        let (Some(g), w) = (goal.gate(c), goal.utility_weight(c)) else { continue; };
        let ga = g.authority();
        if ga >= MIN_EDGE_AUTH { if w >= 0.15 { pos_goals.push((c, w, ga)); } else if w <= -0.15 { hazards.push((c, w)); } }
    }
    if pos_goals.is_empty() { return None; }
    let cur: Vec<u8> = (0..nc).map(|c| cross.and_then(|x| x.state_bit(c, 1)).unwrap_or_else(|| stream.prev_bit(c))).collect();
    let prev: Vec<u8> = (0..nc).map(|c| cross.and_then(|x| x.state_bit(c, 2)).unwrap_or(0)).collect();
    let ctx = PlanCtx { cur: &cur, prev: &prev, na, use_cost, stream, cross, recruit, goal, bridge };
    let (mut best, mut visited) = (None::<SubgoalPlan>, Vec::with_capacity(MAX_CHAIN_DEPTH));
    for (gc, w_u, g_auth) in pos_goals {
        visited.clear();
        let Some(sp) = ctx.solve(gc, 1, MAX_CHAIN_DEPTH, &mut visited) else { continue; };
        let haz_pen: f32 = hazards.iter().map(|&(h, hw)| hw * ctx.predict_next_1step(h, sp.first_action)).sum();
        let net = PLAN_GAMMA.powf((sp.steps - 1.0).max(0.0)) * w_u - if use_cost { sp.effort } else { 0.0 } + haz_pen;
        if net > 0.05 && best.as_ref().is_none_or(|b| net > b.expected_net_value + 1e-6) {
            best = Some(SubgoalPlan { goal_channel: gc, goal_auth: g_auth, first_action: sp.first_action, planned_steps: sp.steps, expected_net_value: net, subgoal_chain: sp.chain });
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{graph::Mode, stream::StreamConfig};

    #[test]
    fn subgoal_planner_zero_utility_wall_and_deep_chain_both_modes() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let (mut st, mut xc, mut gz) = (ChannelAgency::new(StreamConfig::new(5, 4, 2, 9600, mode)).unwrap(), CrossChannelConjZone::new(5, 4, 2, 2, 9601, mode).unwrap(), StreamGoalZone::new(5, 4, mode).unwrap());
            let (mut s, mut r) = ([0u8; 5], 9600u64);
            st.reconnect(&s).unwrap(); xc.reconnect(&s).unwrap();
            for _ in 0..800 {
                r = r.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let a = ((r >> 32) % 4) as u16; let mut ns = s;
                if s[3] == 1 && a == 3 { ns = [0, 0, 0, 0, 1]; } else {
                    ns[4] = 0; if a == 0 { ns[0] = 1; } if s[0] == 1 && a == 1 { ns[1] = 1; } if s[1] == 1 && a == 2 { ns[2] = 1; } if s[2] == 1 && a == 3 { ns[3] = 1; }
                }
                st.step(Some(&ns), Some(a), true).unwrap(); xc.step(Some(&ns), Some(a), true).unwrap(); gz.step(Some(&ns), Some(a), 0.0, 0.01, true).unwrap(); s = ns;
            }
            assert!(plan_subgoal_action(&st, Some(&xc), None, &gz, true, None).is_none());
            for _ in 0..40 { gz.step(Some(&[0, 0, 0, 0, 1]), Some(3), 1.0, 0.01, true).unwrap(); gz.step(Some(&[0; 5]), Some(0), 0.0, 0.01, true).unwrap(); }
            st.reconnect(&[0; 5]).unwrap(); xc.reconnect(&[0; 5]).unwrap();
            let plan = plan_subgoal_action(&st, Some(&xc), None, &gz, true, None).expect("5-step chain plan");
            assert_eq!((plan.goal_channel, plan.first_action, plan.subgoal_chain.len()), (4, 0, 5));
        }
    }
}
