//! Compile-time read-only internal rollout view (`RolloutView<'_>`), inspection snapshots,
//! and causal-intervention helpers for `UnifiedDynAgent` (strictly one-way DAG leaf over `mod.rs`).

use super::{
    DynRuntime, UnifiedDynAgent, UnifiedDynStats, UnifiedModel, UnifiedUnitInfo, advance_runtime,
};
use crate::dynamics::Src;
use crate::dynamics::unified_nom::lookup_state;

/// Output of one strictly read-only imagined step inside `RolloutView`.
/// `pred_obs` is `None` whenever `predict_obs` is disabled or `act` is out of bounds
/// (never echoing external ground truth or stale observations as a fake prediction).
#[derive(Clone, Debug, PartialEq)]
pub struct RolloutStep {
    pub pred_obs: Option<Vec<f64>>,
    pub pred_reward: f64,
    pub pred_q: Vec<f64>,
}

/// Compile-time read-only internal rollout handle sharing the exact same state evolution equation
/// and prediction heads as real execution while structurally forbidding any learning, crediting,
/// or mutation to the live `UnifiedDynAgent`.
pub struct RolloutView<'a> {
    model: &'a UnifiedModel,
    rt: DynRuntime,
}

impl<'a> RolloutView<'a> {
    /// Predict future observation, reward, and Q-values for candidate action `act`, then advance
    /// ONLY the private rollout runtime using the model's own predicted next observation.
    pub fn step(&mut self, act: usize) -> RolloutStep {
        let pred_q = self.model.query_q_values_from(&self.rt.states);
        let pred_reward = self.model.query_reward_from(&self.rt.states, act);
        let pred_obs = self.model.query_next_obs_from(&self.rt.states, act);
        let feed_obs = pred_obs
            .as_deref()
            .unwrap_or(self.rt.last_obs.as_slice())
            .to_vec();
        let outcome = if self.model.cfg.observe_outcome {
            pred_reward.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let _ = advance_runtime(
            self.model,
            &mut self.rt,
            &feed_obs,
            Some(act),
            outcome,
            None,
        );
        RolloutStep {
            pred_obs,
            pred_reward,
            pred_q,
        }
    }

    /// Strictly read-only step advancing the private rollout runtime with an externally supplied
    /// observation while reporting ONLY the model's genuine prediction (`None` if disabled/invalid).
    pub fn step_with_obs(&mut self, act: usize, next_obs: &[f64]) -> RolloutStep {
        let pred_q = self.model.query_q_values_from(&self.rt.states);
        let pred_reward = self.model.query_reward_from(&self.rt.states, act);
        let pred_obs = self.model.query_next_obs_from(&self.rt.states, act);
        let outcome = if self.model.cfg.observe_outcome {
            pred_reward.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let _ = advance_runtime(self.model, &mut self.rt, next_obs, Some(act), outcome, None);
        RolloutStep {
            pred_obs,
            pred_reward,
            pred_q,
        }
    }

    pub fn query_q_values(&self) -> Vec<f64> {
        self.model.query_q_values_from(&self.rt.states)
    }

    pub fn query_next_obs(&self, act: usize) -> Option<Vec<f64>> {
        self.model.query_next_obs_from(&self.rt.states, act)
    }

    pub fn unit_state(&self, id: u64) -> Option<f64> {
        self.rt
            .states
            .iter()
            .find(|(uid, _)| *uid == id)
            .map(|(_, v)| *v)
    }
}

impl UnifiedDynAgent {
    /// Start a strictly read-only multi-step internal rollout from the current dynamical state.
    pub fn start_rollout(&self) -> RolloutView<'_> {
        RolloutView {
            model: &self.model,
            rt: self.rt.clone(),
        }
    }

    /// Execute a multi-step imagined action sequence purely via `&self` (zero mutation/credit).
    pub fn rollout_plan(&self, actions: &[usize]) -> Vec<RolloutStep> {
        let mut rv = self.start_rollout();
        actions.iter().map(|&a| rv.step(a)).collect()
    }

    // --- Experimental causal-intervention helper (readout plasticity swap) ---

    pub fn swap_readout_plasticity_from(&mut self, other: &Self) {
        for (dst, src) in self.model.r_core.iter_mut().zip(other.model.r_core.iter()) {
            dst.copy_plasticity_from(src);
        }
    }

    pub fn units(&self) -> Vec<UnifiedUnitInfo> {
        self.model
            .units
            .iter()
            .map(|u| UnifiedUnitInfo {
                id: u.id,
                j: u.j,
                k: u.k,
                l: u.l,
                alpha: u.alpha,
                state: lookup_state(&self.rt.states, u.id),
                x_mean: u.x_mean,
                c: u.c,
                energy: u.energy,
                surplus_ema: u.surplus_ema,
                act_gain_mean: u.act_stat.total_gain(),
                swap_gain_mean: u.swap_stat.total_gain(),
                pred_gain_mean: u.stat.gain_mean(),
                in_bg_baseline: self.model.bg_ids.contains(&u.id),
                direct_gain_total: u.direct_gain_total,
                trophic_in_total: u.trophic_in_total,
                proven: u.proven,
                act_proven: u.act_proven,
                age: u.age,
            })
            .collect()
    }

    pub fn stats(&self) -> UnifiedDynStats {
        let mut active_unit_count = 0usize;
        let mut proven_dormant_count = 0usize;
        let mut max_c_now = 0.0f64;
        let mut pass_buf_total = 0.0;
        for u in &self.model.units {
            if u.c > 0.0 {
                active_unit_count += 1;
            } else if u.proven {
                proven_dormant_count += 1;
            }
            if u.c > max_c_now {
                max_c_now = u.c;
            }
            pass_buf_total += u.pass_buf;
        }
        UnifiedDynStats {
            step: self.model.step,
            unit_count: self.model.units.len(),
            active_unit_count,
            bg_unit_count: self.model.bg_ids.len(),
            proven_dormant_count,
            max_c_now,
            max_c_seen: self.model.max_c_seen,
            active_steps_total: self.model.active_steps_total,
            ext_surplus_ema: self.model.ext_surplus_ema,
            ext_act_surplus_ema: self.model.ext_act_surplus_ema,
            ext_injected_total: self.model.ext_injected_total.total(),
            energy_gained_total: self.model.energy_gained_total.total(),
            pass_buf_total,
            evicted_pass_buf_total: self.model.evicted_pass_buf_total.total(),
            mutations_total: self.model.mutations_total,
            evictions_total: self.model.evictions_total,
            swaps_total: self.model.swaps_total,
            nomination_ops_total: self.model.nomination_ops_total,
        }
    }

    pub fn active_set_consistent(&self) -> bool {
        let cap = self.model.cfg.max_active_units.max(1);
        if self.model.active_ids.len() > cap {
            return false;
        }
        let mut live: Vec<u64> = self
            .model
            .units
            .iter()
            .filter(|u| u.c > 0.0)
            .map(|u| u.id)
            .collect();
        live.sort_unstable();
        live == self.model.active_ids
    }

    pub fn dangling_ref_count(&self) -> usize {
        let mut count = 0usize;
        for u in &self.model.units {
            for s in [u.j.src, u.k.src, u.l.src] {
                if let Src::Unit(pid) = s
                    && !self.model.units.iter().any(|x| x.id == pid)
                {
                    count += 1;
                }
            }
        }
        count
    }

    pub fn conservation_error(&self) -> f64 {
        let st = self.stats();
        (st.energy_gained_total + st.pass_buf_total + st.evicted_pass_buf_total
            - st.ext_injected_total)
            .abs()
    }
}

#[cfg(test)]
mod tests {
    use super::super::{SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig};
    use crate::save_bytes;

    #[test]
    fn fixed_origin_prevents_cross_action_coordinate_drift() {
        let mut cfg = UnifiedDynConfig::new(1, 2, 13001);
        cfg.substeps = 1;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        let xs = [-1.0, -0.5, 0.0, 0.5, 1.0];
        for rep in 0..40usize {
            for &x in &xs {
                for act in 0..2usize {
                    let y = 0.5 + 0.4 * x;
                    let nx = xs[(rep + act) % xs.len()];
                    ag.step_observe(&[x], None);
                    ag.step_transition(act, y, &[nx], false, true);
                }
            }
        }
        ag.step_observe(&[0.0], None);
        let q0_before = ag.query_reward(0);
        assert!((q0_before - 0.5).abs() < 1e-3, "q0_before={q0_before}");

        for _ in 0..160 {
            ag.step_observe(&[1.0], None);
            ag.step_transition(1, 0.9, &[1.0], false, true);
        }
        ag.step_observe(&[0.0], None);
        let q0_after = ag.query_reward(0);
        assert_eq!(
            q0_before.to_bits(),
            q0_after.to_bits(),
            "action 0 prediction drifted from {q0_before} to {q0_after}"
        );
    }

    #[test]
    fn rollout_view_is_strictly_readonly_exact_and_explicit_none() {
        // Explicit None when predict_obs == false
        let mut cfg_off = UnifiedDynConfig::new(2, 2, 13000);
        cfg_off.predict_obs = false;
        let mut ag_off = UnifiedDynAgent::new(cfg_off);
        ag_off.step_observe(&[0.2, -0.3], None);
        let mut rv_off = ag_off.start_rollout();
        assert!(rv_off.step_with_obs(0, &[0.9, 0.9]).pred_obs.is_none());
        assert!(rv_off.step(0).pred_obs.is_none());

        let mut cfg = UnifiedDynConfig::new(2, 2, 13002);
        cfg.substeps = 1;
        cfg.predict_obs = true;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        ag.add_unit(
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        let mut p = 0.0f64;
        let mut v = 0.0f64;
        let mut rng = 13002u64 * 1009 + 1;
        ag.step_observe(&[p, v], None);
        for _ in 0..4_000 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let act = (rng & 1) as usize;
            let u = if act == 1 { 1.0 } else { -1.0 };
            v = 0.8 * v + 0.2 * u;
            p = 0.7 * p + 0.3 * v;
            ag.step_transition(act, 0.0, &[p, v], false, true);
        }
        let snap_full = save_bytes(&ag).unwrap();
        let snap_model = ag.model_bytes().unwrap();
        let plan = [1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1];
        let steps = ag.rollout_plan(&plan);
        assert_eq!(snap_full, save_bytes(&ag).unwrap());
        assert_eq!(snap_model, ag.model_bytes().unwrap());

        let mut tp = p;
        let mut tv = v;
        let mut sq = 0.0;
        for (&a, st) in plan.iter().zip(steps.iter()) {
            let po = st.pred_obs.as_ref().expect("predict_obs enabled");
            let u = if a == 1 { 1.0 } else { -1.0 };
            tv = 0.8 * tv + 0.2 * u;
            tp = 0.7 * tp + 0.3 * tv;
            sq += (po[0] - tp).powi(2) + (po[1] - tv).powi(2);
        }
        let rmse = (sq / (2.0 * plan.len() as f64)).sqrt();
        assert!(rmse < 1e-4, "16-step rollout rmse={rmse}");
    }
}
