//! Compile-time read-only internal rollout view (`RolloutView<'_>`), inspection snapshots,
//! and causal-intervention helpers for `UnifiedDynAgent` (strictly one-way DAG leaf over `mod.rs`).

use super::{
    DynRuntime, UnifiedDynAgent, UnifiedDynStats, UnifiedModel, UnifiedUnitInfo, advance_runtime,
};
use crate::dynamics::Src;
use crate::dynamics::unified_nom::lookup_state;
use crate::dynamics::unified_stats::{
    CompositeCreditSnap, CompositePolicy, DormantMetaSnap, KahanSum, RolloutMode,
};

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
    use_latent: bool,
}

impl<'a> RolloutView<'a> {
    /// Predict future observation, reward, and Q-values for candidate action `act`, then advance
    /// ONLY the private rollout runtime (either via self-fed `ObsFed` or linear `Latent` state
    /// transition `state_core[act]`).
    pub fn step(&mut self, act: usize) -> RolloutStep {
        let pred_q = self.model.query_q_values_from(&self.rt.states);
        let pred_reward = self.model.query_reward_from(&self.rt.states, act);
        let pred_obs = self.model.query_next_obs_from(&self.rt.states, act);
        if self.use_latent {
            let next_active = self.model.predict_next_active_states(&self.rt.states, act);
            for (aid, val) in next_active {
                if let Some(ent) = self.rt.states.iter_mut().find(|(uid, _)| *uid == aid) {
                    ent.1 = val;
                } else {
                    self.rt.states.push((aid, val));
                }
            }
            if let Some(po) = pred_obs.as_ref() {
                self.rt.last_obs.clone_from(po);
            }
            self.rt.last_prev_act = Some(act);
        } else {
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
        }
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
    /// Start a strictly read-only multi-step internal rollout (`RolloutMode::ObsFed`).
    pub fn start_rollout(&self) -> RolloutView<'_> {
        self.start_rollout_mode(RolloutMode::ObsFed)
    }

    /// Start a strictly read-only multi-step internal rollout with an explicit rollout mode
    /// (`ObsFed`, `Latent`, or online real-experience `Auto`).
    pub fn start_rollout_mode(&self, mode: RolloutMode) -> RolloutView<'_> {
        let use_latent = match mode {
            RolloutMode::ObsFed => false,
            RolloutMode::Latent => self.model.cfg.predict_obs && !self.model.state_core.is_empty(),
            RolloutMode::Auto => {
                self.model.cfg.predict_obs
                    && !self.model.state_core.is_empty()
                    && self.model.prefer_latent_rollout()
            }
        };
        RolloutView {
            model: &self.model,
            rt: self.rt.clone(),
            use_latent,
        }
    }

    /// Execute a multi-step imagined action sequence purely via `&self` (`RolloutMode::ObsFed`).
    pub fn rollout_plan(&self, actions: &[usize]) -> Vec<RolloutStep> {
        self.rollout_plan_mode(actions, RolloutMode::ObsFed)
    }

    /// Execute a multi-step imagined action sequence purely via `&self` under `mode`.
    pub fn rollout_plan_mode(&self, actions: &[usize], mode: RolloutMode) -> Vec<RolloutStep> {
        let mut rv = self.start_rollout_mode(mode);
        actions.iter().map(|&a| rv.step(a)).collect()
    }

    /// Execute a read-only 2-step `Latent` rollout calibrated by each channel's real-experience
    /// quadratic compositional credit `G(lambda)` under `policy`:
    /// `y_cal(a0, a1, d) = mean_{a'} y_lat(a', a1, d) + lambda_d * (y_lat(a0, a1, d) - mean)`.
    pub fn rollout_plan_calibrated(
        &self,
        actions: &[usize],
        policy: CompositePolicy,
    ) -> Vec<RolloutStep> {
        let mut steps = self.rollout_plan_mode(actions, RolloutMode::Latent);
        if actions.len() >= 2
            && let Some(mat) = self.model.predict_two_step_latent_matrix(&self.rt.states)
        {
            let a0 = actions[0];
            let a1 = actions[1];
            let act_dim = self.model.cfg.act_dim;
            if a0 < act_dim
                && a1 < act_dim
                && let Some(po) = steps[1].pred_obs.as_mut()
            {
                let inv_a = 1.0 / (act_dim as f64);
                for (d, out_d) in po.iter_mut().enumerate() {
                    let mut mean_d = 0.0;
                    for row in &mat {
                        mean_d += row[a1][d] * inv_a;
                    }
                    let lam = self
                        .model
                        .composite_heads
                        .get(d)
                        .and_then(|row| row.get(a1))
                        .map_or(0.0, |h| h.effective_lambda(policy));
                    *out_d = mean_d + lam * (mat[a0][a1][d] - mean_d);
                }
            }
        }
        steps
    }

    /// Read-only snapshot of one specific `(obs_channel, second_action)` 2-step usage head.
    pub fn composite_credit_for(
        &self,
        obs_channel: usize,
        second_action: usize,
        policy: CompositePolicy,
    ) -> Option<CompositeCreditSnap> {
        self.model
            .composite_heads
            .get(obs_channel)
            .and_then(|row| row.get(second_action))
            .map(|h| h.snapshot(policy))
    }

    /// Read-only channel summary of 2-step compositional `G(lambda)` credit across second actions.
    /// Prefers any certified usage head (so false certification on any arm is never hidden), then
    /// highest `|effective_lambda|`, then most observations.
    pub fn composite_credit(
        &self,
        obs_channel: usize,
        policy: CompositePolicy,
    ) -> Option<CompositeCreditSnap> {
        let row = self.model.composite_heads.get(obs_channel)?;
        row.iter().map(|h| h.snapshot(policy)).max_by(|a, b| {
            a.certified
                .cmp(&b.certified)
                .then_with(|| {
                    a.effective_lambda
                        .abs()
                        .total_cmp(&b.effective_lambda.abs())
                })
                .then_with(|| a.n_obs.cmp(&b.n_obs))
        })
    }

    // --- Experimental causal-intervention helper (readout plasticity swap) ---

    pub fn swap_readout_plasticity_from(&mut self, other: &Self) {
        for (dst, src) in self.model.r_core.iter_mut().zip(other.model.r_core.iter()) {
            dst.copy_plasticity_from(src);
        }
    }

    /// Experimental causal-intervention helper: transplant learned dormant meta-geometry
    /// `(gamma_0, eta, c_struct)` onto a common checkpoint while keeping units, weights, and
    /// consolidated templates `w_mem` fixed.
    pub fn transplant_dormant_meta_from(&mut self, other: &Self) {
        self.model.dormant.copy_meta_from(&other.model.dormant);
    }

    /// Read-only snapshot of dormant memory geometry and meta-plasticity state.
    pub fn dormant_meta(&self) -> DormantMetaSnap {
        let phi = self.model.linear_features(&self.rt.states);
        let qref = self.model.dormant_query_ref();
        self.model.dormant.snapshot(&qref, &self.rt.states, &phi)
    }

    /// Read-only incumbent-only Q-values (same-state counterfactual removing dormant contribution).
    pub fn query_q_values_without_dormant(&self) -> Vec<f64> {
        let phi = self.model.linear_features(&self.rt.states);
        if self.model.cfg.dormant_mode == crate::dynamics::unified_stats::DormantMode::Off {
            self.model.query_q_values_from(&self.rt.states)
        } else {
            let qref = self.model.dormant_query_ref();
            self.model.dormant.query_incumbent_only_q(&qref, &phi)
        }
    }

    /// Read-only consolidated reward usage template `w_mem` of unit `id`.
    pub fn unit_consolidated_weights(&self, id: u64) -> Option<Vec<f64>> {
        self.model
            .units
            .iter()
            .find(|u| u.id == id)
            .map(|u| u.w_mem.clone())
    }

    /// Read-only FWL trial reward weights `w_trial` of unit `id` (for auditing dormant washout).
    pub fn unit_trial_weights(&self, id: u64) -> Option<Vec<f64>> {
        self.model
            .units
            .iter()
            .find(|u| u.id == id)
            .map(|u| u.w_trial.clone())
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
                ext_grounded: u.ext_grounded,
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
            dormant_evals_total: self.model.dormant.evals_total,
            prefer_latent_rollout: self.model.prefer_latent_rollout(),
            arbiter_adv_ema: self.model.arbiter_adv_ema,
            arbiter_n: self.model.arbiter_n,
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
        let mut acc = KahanSum::default();
        acc.add_kahan(self.model.energy_gained_total);
        for u in &self.model.units {
            acc.add(u.pass_buf);
        }
        acc.add_kahan(self.model.evicted_pass_buf_total);
        acc.sub_kahan(self.model.ext_injected_total);
        acc.total().abs()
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

    #[test]
    fn latent_auto_calibrated_rollouts_are_readonly_and_ckpt_exact() {
        use super::super::{CompositePolicy, RolloutMode};
        use crate::load_bytes;

        let mut cfg = UnifiedDynConfig::new(2, 2, 9201);
        cfg.substeps = 2;
        cfg.predict_obs = true;
        cfg.enable_gating = true;
        let mut ag_a = UnifiedDynAgent::new(cfg.clone());
        let mut ag_b = UnifiedDynAgent::new(cfg);

        // Pre-seed one active unit and one permanently closed-gate unit (`l = -1` -> `1 - rho = 0`)
        for ag in [&mut ag_a, &mut ag_b] {
            ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                0.5,
                true,
            );
            ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::new(Src::ConstOne, true),
                0.5,
                true,
            );
            ag.step_observe(&[0.0, 0.0], None);
        }

        let mut p = 0.0f64;
        let mut v = 0.0f64;
        for t in 0..160usize {
            let a = t & 1;
            let u = if a == 1 { 1.0 } else { -1.0 };
            v = 0.8 * v + 0.2 * u;
            p = 0.7 * p + 0.3 * v;
            ag_a.step_transition(a, 0.0, &[p, v], false, true);
            ag_b.step_transition(a, 0.0, &[p, v], false, true);
            if t == 79 {
                let ckpt = save_bytes(&ag_b).unwrap();
                ag_b = load_bytes(&ckpt).unwrap();
            }
        }
        assert_eq!(save_bytes(&ag_a).unwrap(), save_bytes(&ag_b).unwrap());

        let snap_full = save_bytes(&ag_a).unwrap();
        let snap_model = ag_a.model_bytes().unwrap();
        let _ = ag_a.rollout_plan_mode(&[0, 1, 0, 1], RolloutMode::Latent);
        let _ = ag_a.rollout_plan_mode(&[0, 1, 0, 1], RolloutMode::Auto);
        for pol in [
            CompositePolicy::BinaryFull,
            CompositePolicy::NonNegContinuous,
            CompositePolicy::SignedContinuous,
            CompositePolicy::Combined,
        ] {
            let steps = ag_a.rollout_plan_calibrated(&[0, 1], pol);
            assert!(
                steps[1]
                    .pred_obs
                    .as_ref()
                    .unwrap()
                    .iter()
                    .all(|x| x.is_finite())
            );
            let snap = ag_a.composite_credit(0, pol).unwrap();
            assert!(snap.lambda_hat.is_finite());
        }
        assert_eq!(snap_full, save_bytes(&ag_a).unwrap());
        assert_eq!(snap_model, ag_a.model_bytes().unwrap());

        // Frozen execution leaves `model_bytes()` byte-identical even with arbiter & composite active.
        ag_a.step_transition(1, 0.0, &[0.2, -0.1], false, false);
        assert_eq!(snap_model, ag_a.model_bytes().unwrap());
    }

    #[test]
    fn arbiter_is_bit_invariant_to_intermediate_observations_p0a() {
        // P0-A exact causal fork test: fork from the same checkpoint at steps 11, 101, 401;
        // alter ONLY the first intermediate observation `o_{t+1}` while keeping the action
        // sequence identical -> BOTH `ObsFed` and `Latent` arbiter branches MUST remain
        // bit-for-bit identical (`0.0` diff)!
        for &fork_step in &[11usize, 101, 401] {
            for s in 0..24u64 {
                let mut cfg = UnifiedDynConfig::new(2, 2, 9200 + s);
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
                let mut rng = (9200 + s) * 131 + 7;
                ag.step_observe(&[p, v], None);
                for _ in 0..fork_step {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    let a = (rng & 1) as usize;
                    let u = if a == 1 { 1.0 } else { -1.0 };
                    v = 0.8 * v + 0.2 * u;
                    p = 0.7 * p + 0.3 * v;
                    ag.step_transition(a, 0.0, &[p, v], false, true);
                }
                // Ensure an arbiter ticket is pending at fork origin (advance up to H steps if needed)
                while ag.arbiter_branch_states().is_none() {
                    v = 0.8 * v + 0.2;
                    p = 0.7 * p + 0.3 * v;
                    ag.step_transition(1, 0.0, &[p, v], false, true);
                }
                let mut fork_a = ag.clone();
                let mut fork_b = ag.clone();
                // Step 1: identical action `1`, DRASTICALLY DIFFERENT intermediate obs!
                fork_a.step_transition(1, 0.0, &[0.5, 0.4], false, true);
                fork_b.step_transition(1, 0.0, &[-0.8, -0.7], false, true);
                // Step 2: identical action `0` & identical obs `[0.1, -0.2]`
                fork_a.step_transition(0, 0.0, &[0.1, -0.2], false, true);
                fork_b.step_transition(0, 0.0, &[0.1, -0.2], false, true);
                if let (Some((of_a, lat_a)), Some((of_b, lat_b))) = (
                    fork_a.arbiter_branch_states(),
                    fork_b.arbiter_branch_states(),
                ) {
                    assert_eq!(
                        of_a.len(),
                        of_b.len(),
                        "ObsFed len mismatch at fork_step={fork_step}"
                    );
                    for ((id_a, va), (id_b, vb)) in of_a.iter().zip(of_b.iter()) {
                        assert_eq!(id_a, id_b);
                        assert_eq!(
                            va.to_bits(),
                            vb.to_bits(),
                            "P0-A leak in ObsFed at step={fork_step}: {va} vs {vb}"
                        );
                    }
                    for ((id_a, va), (id_b, vb)) in lat_a.iter().zip(lat_b.iter()) {
                        assert_eq!(id_a, id_b);
                        assert_eq!(
                            va.to_bits(),
                            vb.to_bits(),
                            "P0-A leak in Latent at step={fork_step}: {va} vs {vb}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn block_target_is_strictly_precommitted_and_joint_w2_is_exact() {
        use crate::dynamics::unified_stats::BlockStat;

        // 1. Strict block-length pre-commitment: fork from the same `BlockStat` state before
        //    block start and pass wildly different step-2 `w2` values -> `blk_target` MUST remain
        //    identical (`32, 32, 32`) because it depends ONLY on strictly past `w2_ema`!
        let mut base = BlockStat::new();
        for _ in 0..32 {
            base.observe_ipw(0.0, 1.0, 1.0, false, 0.985);
        }
        let mut f1 = base.clone();
        let mut f2 = base.clone();
        let mut f3 = base.clone();
        f1.observe_ipw(0.1, 1.0, 1.0, true, 0.985);
        f2.observe_ipw(0.1, 25.0, 25.0, true, 0.985);
        f3.observe_ipw(0.1, 500.0, 500.0, true, 0.985);
        assert_eq!(f1.current_blk_target(), 16);
        assert_eq!(f2.current_blk_target(), 16);
        assert_eq!(f3.current_blk_target(), 16);

        // 2. Exact coupled 2-action joint second moment (Codex counterexample:
        //    p0 = 0.05 -> w0 = 10, E[w1^2|a0=0] = 5.26316; 1-p0 = 0.95 -> w0 = 0.52632, E[w1^2|a0=1] = 1.0;
        //    true E[w0^2 * w1^2] = 0.05 * 100 * 5.2631579 + 0.95 * (0.5/0.95)^2 * 1.0 = 26.578947,
        //    whereas naive product proxy E[w0^2] * E[w1^2] = 6.385!).
        let p0 = 0.05f64;
        let w0_rare = 0.5 / p0;
        let w0_comm = 0.5 / (1.0 - p0);
        let e_w0_sq = 0.25 / p0 + 0.25 / (1.0 - p0);
        let e_w1_sq_rare = 0.25 / 0.05 + 0.25 / 0.95;
        let e_w1_sq_comm = 1.0f64;
        let true_joint_w2 =
            p0 * w0_rare * w0_rare * e_w1_sq_rare + (1.0 - p0) * w0_comm * w0_comm * e_w1_sq_comm;
        assert!((true_joint_w2 - 26.578947).abs() < 1e-4);

        let mut st = BlockStat::new();
        // Exact stratified 20-cycle periodic stream (1 rare : 19 common) reproduces exact expectation
        for i in 0..80_000usize {
            let rare = i % 20 == 0;
            let (w0, w1_sq) = if rare {
                (w0_rare, e_w1_sq_rare)
            } else {
                (w0_comm, e_w1_sq_comm)
            };
            st.observe_ipw(0.0, w0 * w0 * w1_sq, e_w0_sq * w1_sq, true, 0.999);
        }
        let est = st.mean_w2_real();
        assert!(
            (est - true_joint_w2).abs() / true_joint_w2 < 0.02,
            "Joint w2 estimator drifted from exact {true_joint_w2:.4}: got {est:.4}"
        );
    }

    #[test]
    fn absent_channel_never_chatters_zero_to_one_p0() {
        for dir_f in [false, true] {
            let mut cfg = UnifiedDynConfig::new(2, 2, 794_200);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 6;
            cfg.predict_obs = false;
            cfg.enable_gating = false;
            cfg.enable_adaptive_rls = true;
            cfg.enable_directional_forgetting = dir_f;
            cfg.alpha_pool = vec![1.0, 0.5];
            let mut ag = UnifiedDynAgent::new(cfg);

            let mut rng = 794_200u64 * 65537 + 3;
            let next_u64 = |s: &mut u64| -> u64 {
                let mut x = *s;
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *s = x;
                x
            };
            let next_sign =
                |s: &mut u64| -> f64 { if (next_u64(s) & 1) == 0 { -1.0 } else { 1.0 } };

            // Phase 1: train both C0=[s0, 0] and C1=[0, s1] for 4,096 steps
            for t in 0..4096usize {
                let sv = next_sign(&mut rng);
                let obs = if (t & 1) == 0 { [sv, 0.0] } else { [0.0, sv] };
                ag.step_observe(&obs, None);
                let q = ag.query_q_values();
                let best = if (q[1] - q[0]).abs() <= 1e-12 {
                    (next_u64(&mut rng) & 1) as usize
                } else {
                    usize::from(q[1] > q[0])
                };
                let explore = (next_u64(&mut rng) & 3) == 0;
                let act = if explore {
                    (next_u64(&mut rng) & 1) as usize
                } else {
                    best
                };
                let mu = if (q[1] - q[0]).abs() <= 1e-12 {
                    0.5
                } else if act == best {
                    0.875
                } else {
                    0.125
                };
                let u = if act == 1 { 1.0 } else { -1.0 };
                ag.step_transition_with_prob(act, Some(mu), u * sv, &obs, false, true);
            }

            // Record every existing unit that touches Obs(1) (directly or via parent)
            let touches_obs1 = |ag: &UnifiedDynAgent| -> Vec<u64> {
                let us = ag.units();
                let mut hit: Vec<u64> = us
                    .iter()
                    .filter(|u| {
                        [u.j.src, u.k.src, u.l.src]
                            .iter()
                            .any(|s| matches!(s, Src::Obs(1)))
                    })
                    .map(|u| u.id)
                    .collect();
                for _ in 0..4 {
                    for u in &us {
                        if !hit.contains(&u.id)
                            && [u.j.src, u.k.src, u.l.src]
                                .iter()
                                .any(|s| matches!(s, Src::Unit(pid) if hit.contains(pid)))
                        {
                            hit.push(u.id);
                        }
                    }
                }
                hit
            };

            let c1_ids = touches_obs1(&ag);
            let mut prev_c: Vec<(u64, bool)> = ag
                .units()
                .into_iter()
                .filter(|u| c1_ids.contains(&u.id))
                .map(|u| (u.id, u.c > 0.0))
                .collect();
            let mut reactivations = 0usize;

            // Phase 2: 2,048 steps of ONLY C0 (s1 == 0 identically!) with flipped sign
            for _ in 0..2048usize {
                let sv = next_sign(&mut rng);
                let obs = [sv, 0.0];
                ag.step_observe(&obs, None);
                let q = ag.query_q_values();
                let best = if (q[1] - q[0]).abs() <= 1e-12 {
                    (next_u64(&mut rng) & 1) as usize
                } else {
                    usize::from(q[1] > q[0])
                };
                let explore = (next_u64(&mut rng) & 3) == 0;
                let act = if explore {
                    (next_u64(&mut rng) & 1) as usize
                } else {
                    best
                };
                let mu = if (q[1] - q[0]).abs() <= 1e-12 {
                    0.5
                } else if act == best {
                    0.875
                } else {
                    0.125
                };
                let u = if act == 1 { 1.0 } else { -1.0 };
                ag.step_transition_with_prob(act, Some(mu), -u * sv, &obs, false, true);

                let now_us = ag.units();
                for (id, was_on) in &mut prev_c {
                    let is_on = now_us
                        .iter()
                        .find(|u| u.id == *id)
                        .is_some_and(|u| u.c > 0.0);
                    if !*was_on && is_on {
                        reactivations += 1;
                    }
                    *was_on = is_on;
                }
            }

            assert_eq!(
                reactivations, 0,
                "Absent Obs(1) units chattered 0->1 {reactivations} times during zero-evidence absence (dir_f={dir_f})"
            );
            assert!(ag.conservation_error() < 1e-12);
            assert!(ag.active_set_consistent());
        }
    }
}
