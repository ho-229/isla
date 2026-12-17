//! Stage 11.2: Autonomous relation purpose discovery from predicted futures (`R(s_hat_{t+1}) -> U`),
//! action-contrast controllability (`K_R`), reversible purpose bindings (`Perm::Think -> Perm::Act`),
//! and experience-calibrated lead-time / slack gating (`tau_C - tau_R`).
//!
//! Composes existing `RelationAgent` substrates (`world`, `pos_ctx`, `neg_ctx`, `cond_rel`) with
//! zero hardcoded domain coordinates, zero external pair enumeration, and zero labeled pretraining.

use super::super::evidence::{ActionOutcomeStats, HypId, Perm, SurpriseMonitor};
use super::super::{RelationAgent, RelationConfig, RelationPred};
use crate::{load_bytes, save_bytes};
use serde::{Deserialize, Serialize};

const MIN_CTRL_OBS: u64 = 8;
const CTRL_REL_SPREAD: f64 = 1e-2;
const CTRL_CONFIRM_RATE: f64 = 0.58;
const MIN_COND_ALIGNED: u64 = 3;
const MIN_COND_OPPOSED: u64 = 3;
const MIN_POS_ALIGNED: u64 = 2;
const MIN_POS_OPPOSED: u64 = 8;
const PURPOSE_ADV_MARGIN: f64 = 0.15;

/// Origin of a candidate embodied purpose hypothesis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PurposeSource {
    /// Conditional outcome contrast `R(s_hat) | C` (e.g. survival vs failure inside event context `C`).
    Conditional,
    /// Direct sparse positive utility `R(s_hat)` (e.g. localized goal disk).
    DirectPositive,
    /// Direct avoidance of negative event context `C(s_hat)` (only actionable if `K_C > 0`).
    DangerAvoid,
}

/// Desired optimization direction on relational distance `d_R`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PurposeDir {
    /// Minimize `d_R` (approach / align).
    Approach,
    /// Maximize `d_R` (avoid / separate).
    Avoid,
}

/// Public read-only inspection snapshot of a purpose hypothesis.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PurposeInfo {
    pub id: HypId,
    pub source: PurposeSource,
    pub concept_id: HypId,
    pub dir: PurposeDir,
    pub perm: Perm,
    pub controllable: bool,
    pub revocations: u32,
}

/// Configuration for `PurposeAgent` (all primary benchmarks use `PurposeConfig::new(...)`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PurposeConfig {
    pub cont_dim: usize,
    pub disc_dim: usize,
    pub num_actions: usize,
    pub seed: u64,
    /// `true` (default): learn event contexts & outcome relations from pre-action predicted futures
    /// `s_hat_{t+1} = F(s_t, a_t)` (Scheme B). `false`: single-flag ablation on current state `s_t` (Scheme A).
    pub use_predicted_future: bool,
    /// Forwarded to internal continuous `world: RelationAgent`.
    pub enable_spatial_regimes: bool,
    /// `true` (default): gate conditional purpose action via learned slack `tau_C - tau_R` when
    /// action effort differs across actions. `false`: single-flag ablation always engaging.
    pub enable_lead_time: bool,
}

impl PurposeConfig {
    pub fn new(cont_dim: usize, disc_dim: usize, num_actions: usize, seed: u64) -> Self {
        Self {
            cont_dim,
            disc_dim,
            num_actions,
            seed,
            use_predicted_future: true,
            enable_spatial_regimes: true,
            enable_lead_time: true,
        }
    }
}

/// Read-only aggregate telemetry counters for `PurposeAgent`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PurposeStats {
    pub steps: u64,
    pub cond_observations: u64,
    pub purpose_promotions: u64,
    pub purpose_revocations: u64,
    pub lead_margin: f64,
    pub coast_decisions: u64,
    pub engage_decisions: u64,
}

/// Action decision returned by `PurposeAgent::query_action` / `select_action_frozen`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PurposeDecision {
    pub action: u16,
    pub purpose_id: HypId,
    pub coasted_by_slack: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PurposeHyp {
    id: HypId,
    source: PurposeSource,
    concept_id: HypId,
    dir: PurposeDir,
    perm: Perm,
    revocations: u32,
    ctrl_n: u64,
    ctrl_spread_ema: f64,
    ctrl_scale_ema: f64,
    #[serde(default)]
    ctrl_step_ema: f64,
    ctrl_confirm_n: u64,
    ctrl_confirm_hits: u64,
    max_margin_rate_ema: f64,
    aligned_stats: ActionOutcomeStats,
    opposed_stats: ActionOutcomeStats,
    active_surp: SurpriseMonitor,
}

impl PurposeHyp {
    fn new(id: HypId, source: PurposeSource, concept_id: HypId, dir: PurposeDir) -> Self {
        Self {
            id,
            source,
            concept_id,
            dir,
            perm: Perm::Think,
            revocations: 0,
            ctrl_n: 0,
            ctrl_spread_ema: 0.0,
            ctrl_scale_ema: 0.0,
            ctrl_step_ema: 0.0,
            ctrl_confirm_n: 0,
            ctrl_confirm_hits: 0,
            max_margin_rate_ema: 0.0,
            aligned_stats: ActionOutcomeStats::default(),
            opposed_stats: ActionOutcomeStats::default(),
            active_surp: SurpriseMonitor::new(),
        }
    }

    fn info(&self) -> PurposeInfo {
        PurposeInfo {
            id: self.id,
            source: self.source,
            concept_id: self.concept_id,
            dir: self.dir,
            perm: self.perm,
            controllable: self.is_controllable(),
            revocations: self.revocations,
        }
    }

    fn is_controllable(&self) -> bool {
        if self.ctrl_n < MIN_CTRL_OBS {
            return false;
        }
        let spread_ok = self.ctrl_spread_ema > CTRL_REL_SPREAD * self.ctrl_scale_ema.max(1e-6)
            && (self.ctrl_step_ema <= 1e-6 || self.ctrl_spread_ema >= 0.15 * self.ctrl_step_ema);
        let confirm_ok = self.ctrl_confirm_n < 4
            || (self.ctrl_confirm_hits as f64 / self.ctrl_confirm_n as f64) >= CTRL_CONFIRM_RATE;
        spread_ok && confirm_ok
    }

    fn observe_spread(&mut self, spread: f64, scale: f64, step_change: f64, margin_rate: f64) {
        self.ctrl_n = self.ctrl_n.saturating_add(1);
        let a = if self.ctrl_n <= 8 {
            1.0 / (self.ctrl_n as f64)
        } else {
            0.08
        };
        self.ctrl_spread_ema = (1.0 - a) * self.ctrl_spread_ema + a * spread.max(0.0);
        self.ctrl_scale_ema = (1.0 - a) * self.ctrl_scale_ema + a * scale.max(0.0);
        if step_change >= 0.0 {
            self.ctrl_step_ema = (1.0 - a) * self.ctrl_step_ema + a * step_change;
        }
        if margin_rate > 1e-6 {
            if self.max_margin_rate_ema <= 1e-9 {
                self.max_margin_rate_ema = margin_rate;
            } else {
                self.max_margin_rate_ema = 0.90 * self.max_margin_rate_ema + 0.10 * margin_rate;
            }
        }
    }

    fn observe_empirical_ctrl(&mut self, pred_delta_vs_mean: f64, actual_delta: f64) {
        if pred_delta_vs_mean.abs() <= 1e-6 {
            return;
        }
        self.ctrl_confirm_n = self.ctrl_confirm_n.saturating_add(1);
        if pred_delta_vs_mean * actual_delta > 0.0 {
            self.ctrl_confirm_hits = self.ctrl_confirm_hits.saturating_add(1);
        }
    }

    /// Record a prospective real outcome (`utility`) and return `(promoted, revoked)`.
    fn observe_outcome(&mut self, aligned: bool, utility: f64) -> (bool, bool) {
        let mut promoted = false;
        let mut revoked = false;
        if aligned {
            self.aligned_stats.update(utility);
        } else {
            self.opposed_stats.update(utility);
        }
        if self.perm == Perm::Act && aligned {
            let mid = 0.5 * (self.aligned_stats.mean + self.opposed_stats.mean);
            let bad = utility < mid;
            let err_sq = if bad {
                (utility - self.aligned_stats.mean).powi(2).min(4.0)
            } else {
                0.0
            };
            let surp_hit = self.active_surp.observe_binary_capped(err_sq, 2.0);
            let adv_lost = self.aligned_stats.n_eff >= 6.0
                && self.opposed_stats.n_eff >= 3.0
                && self.aligned_stats.mean <= self.opposed_stats.mean + 0.05;
            if adv_lost || (surp_hit && self.aligned_stats.mean < self.opposed_stats.mean + 0.35) {
                self.revoke();
                revoked = true;
            }
        }
        if !revoked && self.perm == Perm::Think && self.is_controllable() {
            let (min_a, min_o) = match self.source {
                PurposeSource::DirectPositive => (MIN_POS_ALIGNED, MIN_POS_OPPOSED),
                PurposeSource::Conditional | PurposeSource::DangerAvoid => {
                    (MIN_COND_ALIGNED, MIN_COND_OPPOSED)
                }
            };
            if self.aligned_stats.n_total >= min_a
                && self.opposed_stats.n_total >= min_o
                && self.aligned_stats.mean > self.opposed_stats.mean + PURPOSE_ADV_MARGIN
            {
                self.perm = Perm::Act;
                self.active_surp = SurpriseMonitor::new();
                promoted = true;
            }
        }
        (promoted, revoked)
    }

    fn revoke(&mut self) {
        if self.perm != Perm::Think {
            self.perm = Perm::Think;
            self.revocations = self.revocations.saturating_add(1);
        }
        self.aligned_stats = ActionOutcomeStats::default();
        self.opposed_stats = ActionOutcomeStats::default();
        self.active_surp = SurpriseMonitor::new();
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PurposeModel {
    cfg: PurposeConfig,
    next_id: u32,
    world: RelationAgent,
    pos_ctx: RelationAgent,
    neg_ctx: RelationAgent,
    cond_rel: RelationAgent,
    purposes: Vec<PurposeHyp>,
    effort_ema: Vec<f64>,
    effort_n: Vec<u64>,
    seen_pos: u64,
    seen_neg: u64,
    lead_margin: f64,
    safe_streak: u32,
    stats: PurposeStats,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct PurposeRuntime {
    recent_coast_steps: u32,
}

/// Autonomous embodied agent uniting continuous world dynamics (`world`), event contexts
/// (`pos_ctx`, `neg_ctx`), conditional outcome relations (`cond_rel`), controllability (`K_R`),
/// revocable purpose bindings (`Perm::Think -> Perm::Act`), and lead-time slack gating.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PurposeAgent {
    model: PurposeModel,
    rt: PurposeRuntime,
}

impl PurposeAgent {
    pub fn new(cfg: PurposeConfig) -> Self {
        let mut w_cfg = RelationConfig::continuous(
            cfg.cont_dim,
            cfg.disc_dim,
            cfg.num_actions,
            cfg.cont_dim,
            cfg.seed,
        );
        w_cfg.enable_spatial_regimes = cfg.enable_spatial_regimes;
        let world = RelationAgent::new(w_cfg);
        let pos_ctx = RelationAgent::new(RelationConfig::binary(
            cfg.cont_dim,
            0,
            0,
            cfg.seed ^ 0xA115_0001,
        ));
        let mut neg_cfg = RelationConfig::binary(cfg.cont_dim, 0, 0, cfg.seed ^ 0xB226_0002);
        neg_cfg.halfspace_only = true;
        let neg_ctx = RelationAgent::new(neg_cfg);
        let cond_rel = RelationAgent::new(RelationConfig::binary(
            cfg.cont_dim,
            0,
            0,
            cfg.seed ^ 0xC337_0003,
        ));
        let na = cfg.num_actions.max(1);
        let stats = PurposeStats {
            lead_margin: 3.0,
            ..PurposeStats::default()
        };
        Self {
            model: PurposeModel {
                cfg,
                next_id: 1,
                world,
                pos_ctx,
                neg_ctx,
                cond_rel,
                purposes: Vec::new(),
                effort_ema: vec![0.0; na],
                effort_n: vec![0; na],
                seen_pos: 0,
                seen_neg: 0,
                lead_margin: 3.0,
                safe_streak: 0,
                stats,
            },
            rt: PurposeRuntime::default(),
        }
    }

    pub fn save_bytes(&self) -> Result<Vec<u8>, String> {
        save_bytes(self)
    }

    pub fn load_bytes(bytes: &[u8]) -> Result<Self, String> {
        load_bytes(bytes)
    }

    pub fn model_bytes(&self) -> Result<Vec<u8>, String> {
        let m = &self.model;
        save_bytes(&(
            &m.cfg,
            m.next_id,
            m.world.model_bytes()?,
            m.pos_ctx.model_bytes()?,
            m.neg_ctx.model_bytes()?,
            m.cond_rel.model_bytes()?,
            &m.purposes,
            &m.effort_ema,
            &m.effort_n,
            m.seen_pos,
            m.seen_neg,
            m.lead_margin,
            m.safe_streak,
            &m.stats,
        ))
    }

    pub fn reset_episode(&mut self) {
        self.model.world.reset_episode();
        self.model.pos_ctx.reset_episode();
        self.model.neg_ctx.reset_episode();
        self.model.cond_rel.reset_episode();
        self.rt.recent_coast_steps = 0;
    }

    pub fn reset_runtime(&mut self) {
        self.model.world.reset_runtime();
        self.model.pos_ctx.reset_runtime();
        self.model.neg_ctx.reset_runtime();
        self.model.cond_rel.reset_runtime();
        self.rt.recent_coast_steps = 0;
    }

    pub fn world(&self) -> &RelationAgent {
        &self.model.world
    }

    pub fn pos_ctx(&self) -> &RelationAgent {
        &self.model.pos_ctx
    }

    pub fn neg_ctx(&self) -> &RelationAgent {
        &self.model.neg_ctx
    }

    pub fn cond_rel(&self) -> &RelationAgent {
        &self.model.cond_rel
    }

    pub fn stats(&self) -> PurposeStats {
        let mut s = self.model.stats.clone();
        s.lead_margin = self.model.lead_margin;
        s
    }

    pub fn purpose_infos(&self) -> Vec<PurposeInfo> {
        self.model.purposes.iter().map(PurposeHyp::info).collect()
    }

    pub fn active_purposes(&self) -> Vec<PurposeInfo> {
        self.model
            .purposes
            .iter()
            .filter(|p| p.perm == Perm::Act)
            .map(PurposeHyp::info)
            .collect()
    }

    pub fn effort_means(&self) -> &[f64] {
        &self.model.effort_ema
    }

    pub fn lead_margin(&self) -> f64 {
        self.model.lead_margin
    }

    fn rel_for(&self, source: PurposeSource) -> &RelationAgent {
        match source {
            PurposeSource::Conditional => &self.model.cond_rel,
            PurposeSource::DirectPositive => &self.model.pos_ctx,
            PurposeSource::DangerAvoid => &self.model.neg_ctx,
        }
    }

    fn eval_distance(&self, source: PurposeSource, cid: HypId, state: &[f64]) -> Option<f64> {
        let rel = self.rel_for(source);
        rel.concept_distance(cid, state, &[], None)
            .or_else(|| rel.concept_margin(cid, state, &[], None))
    }

    fn eval_margin(&self, source: PurposeSource, cid: HypId, state: &[f64]) -> Option<f64> {
        self.rel_for(source).concept_margin(cid, state, &[], None)
    }

    fn coast_action(&self) -> Option<u16> {
        let na = self.model.cfg.num_actions;
        if na == 0 || self.model.effort_n.iter().any(|&n| n < 4) {
            return None;
        }
        let mut min_e = f64::INFINITY;
        let mut max_e = f64::NEG_INFINITY;
        let mut best_a = 0usize;
        for (a, &e) in self.model.effort_ema.iter().enumerate().take(na) {
            if e < min_e {
                min_e = e;
                best_a = a;
            }
            max_e = max_e.max(e);
        }
        (max_e - min_e > 1e-3).then_some(best_a as u16)
    }

    fn rollout_action_scores(
        &self,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
        source: PurposeSource,
        cid: HypId,
    ) -> (Vec<Option<f64>>, Vec<Option<f64>>) {
        let na = self.model.cfg.num_actions;
        let delay = self.model.world.inferred_action_delay().min(2);
        let horizon = delay + 1;
        let coast = self.coast_action();
        let mut dists = vec![None; na];
        let mut margins = vec![None; na];
        for a in 0..na {
            let mut seq = Vec::with_capacity(horizon);
            seq.push(a as u16);
            for _ in 1..horizon {
                seq.push(coast.unwrap_or(a as u16));
            }
            let preds = self
                .model
                .world
                .rollout_base_frozen(cont, disc, prev_act, &seq);
            let valid = preds.len() == horizon
                && preds.iter().all(|p| {
                    p.perm != Perm::Think
                        && p.values.len() >= self.model.cfg.cont_dim
                        && p.values.iter().all(|v| v.is_finite())
                });
            if valid && let Some(last) = preds.last() {
                let st = &last.values[..self.model.cfg.cont_dim];
                dists[a] = self.eval_distance(source, cid, st);
                margins[a] = self.eval_margin(source, cid, st);
            }
        }
        (dists, margins)
    }

    fn select_active_purpose(&self) -> Option<&PurposeHyp> {
        self.model
            .purposes
            .iter()
            .filter(|p| p.perm == Perm::Act && p.is_controllable())
            .max_by(|a, b| {
                let pa = match a.source {
                    PurposeSource::Conditional => 2u8,
                    PurposeSource::DirectPositive => 1u8,
                    PurposeSource::DangerAvoid => 0u8,
                };
                let pb = match b.source {
                    PurposeSource::Conditional => 2u8,
                    PurposeSource::DirectPositive => 1u8,
                    PurposeSource::DangerAvoid => 0u8,
                };
                pa.cmp(&pb).then_with(|| {
                    (a.aligned_stats.mean - a.opposed_stats.mean)
                        .total_cmp(&(b.aligned_stats.mean - b.opposed_stats.mean))
                })
            })
    }

    fn should_coast_by_slack(
        &self,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
        ph: &PurposeHyp,
        coast: u16,
        dists: &[Option<f64>],
    ) -> bool {
        if !self.model.cfg.enable_lead_time || ph.source != PurposeSource::Conditional {
            return false;
        }
        let Some(c_id) = self.model.neg_ctx.active_concept_of_mode(0) else {
            return false;
        };
        let Some(mc_now) = self.model.neg_ctx.concept_margin(c_id, cont, &[], None) else {
            return false;
        };
        if mc_now <= 1e-6 {
            return false;
        }
        let drift_pred = self
            .model
            .world
            .query_base(cont, disc, prev_act, Some(coast));
        if drift_pred.perm == Perm::Think || drift_pred.values.len() < self.model.cfg.cont_dim {
            return false;
        }
        let Some(mc_next) = self.model.neg_ctx.concept_margin(
            c_id,
            &drift_pred.values[..self.model.cfg.cont_dim],
            &[],
            None,
        ) else {
            return false;
        };
        let v_c = mc_now - mc_next;
        if v_c <= 1e-4 {
            // Danger context is stationary or moving away: no need to spend effort now.
            return true;
        }
        let tau_c = mc_now / v_c;
        let delay = self.model.world.inferred_action_delay() as f64;
        let d_now = self
            .eval_distance(ph.source, ph.concept_id, cont)
            .unwrap_or(0.0)
            .max(0.0)
            .sqrt();
        let d_coast = dists
            .get(coast as usize)
            .and_then(|v| *v)
            .map(|d| d.max(0.0).sqrt());
        let mut step_rate = ph.max_margin_rate_ema;
        if let Some(dc) = d_coast {
            for &d in dists.iter().flatten() {
                step_rate = step_rate.max((dc - d.max(0.0).sqrt()).max(0.0));
            }
        }
        // Account for autonomous world drift in `R` (e.g. target moving away while coasting).
        let drift_away = d_coast.map_or(0.0, |dc| (dc - d_now).max(0.0));
        let net_rate = step_rate - drift_away;
        if net_rate <= 0.25 * step_rate.max(1e-5) {
            return false;
        }
        let tau_r = match ph.dir {
            PurposeDir::Approach => delay + d_now / net_rate,
            PurposeDir::Avoid => delay + (0.25 / net_rate).min(12.0),
        };
        let eff_margin = self.model.lead_margin + 2.5 * delay;
        (tau_c - tau_r) > eff_margin
    }

    /// Strictly read-only action query (`model_bytes()` and runtime invariant).
    pub fn query_action(
        &self,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
    ) -> Option<PurposeDecision> {
        let ph = self.select_active_purpose()?;
        let (dists, _) = self.rollout_action_scores(cont, disc, prev_act, ph.source, ph.concept_id);
        let mut best: Option<(u16, f64)> = None;
        for (a, d_opt) in dists.iter().enumerate() {
            let Some(d) = *d_opt else {
                continue;
            };
            let better = match (best, ph.dir) {
                (None, _) => true,
                (Some((_, bd)), PurposeDir::Approach) => d < bd - 1e-12,
                (Some((_, bd)), PurposeDir::Avoid) => d > bd + 1e-12,
            };
            if better {
                best = Some((a as u16, d));
            }
        }
        let (best_act, _) = best?;
        if let Some(coast) = self.coast_action()
            && self.should_coast_by_slack(cont, disc, prev_act, ph, coast, &dists)
        {
            return Some(PurposeDecision {
                action: coast,
                purpose_id: ph.id,
                coasted_by_slack: true,
            });
        }
        Some(PurposeDecision {
            action: best_act,
            purpose_id: ph.id,
            coasted_by_slack: false,
        })
    }

    /// Frozen closed-loop action selection advancing runtime cursors ONLY (`model_bytes()` invariant).
    pub fn select_action_frozen(
        &mut self,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
    ) -> Option<PurposeDecision> {
        let decision = self.query_action(cont, disc, prev_act);
        if let Some(d) = decision {
            let _ = self
                .model
                .world
                .step_frozen(cont, disc, prev_act, Some(d.action));
        }
        decision
    }

    fn sync_purpose_for(
        &mut self,
        source: PurposeSource,
        active_cid: Option<HypId>,
        desired_dir: Option<PurposeDir>,
    ) {
        for ph in &mut self.model.purposes {
            if ph.source != source {
                continue;
            }
            let still_matches = active_cid == Some(ph.concept_id) && desired_dir == Some(ph.dir);
            if !still_matches && ph.perm == Perm::Act {
                ph.revoke();
                self.model.stats.purpose_revocations =
                    self.model.stats.purpose_revocations.saturating_add(1);
            }
        }
        if let (Some(cid), Some(dir)) = (active_cid, desired_dir) {
            let exists = self
                .model
                .purposes
                .iter()
                .any(|p| p.source == source && p.concept_id == cid && p.dir == dir);
            if !exists {
                self.model.next_id = self.model.next_id.saturating_add(1);
                let id = HypId(self.model.next_id);
                self.model
                    .purposes
                    .push(PurposeHyp::new(id, source, cid, dir));
            }
        }
    }

    fn sync_candidate_purposes(&mut self) {
        let cond_cid = self.model.cond_rel.active_concept_of_mode(0);
        let cond_dir = cond_cid.and_then(|cid| {
            let pred = self.model.cond_rel.concept_predicate(cid)?;
            let inv = self.model.cond_rel.is_active_cls_inverted(0);
            let inside_is_good = !inv;
            let approach = if pred.sign >= 0.0 {
                inside_is_good
            } else {
                !inside_is_good
            };
            Some(if approach {
                PurposeDir::Approach
            } else {
                PurposeDir::Avoid
            })
        });
        self.sync_purpose_for(PurposeSource::Conditional, cond_cid, cond_dir);

        let pos_cid = if self.model.seen_neg == 0 {
            self.model.pos_ctx.active_concept_of_mode(0)
        } else {
            None
        };
        let pos_dir = pos_cid.and_then(|cid| {
            let pred = self.model.pos_ctx.concept_predicate(cid)?;
            let inv = self.model.pos_ctx.is_active_cls_inverted(0);
            let approach = if pred.sign >= 0.0 { !inv } else { inv };
            Some(if approach {
                PurposeDir::Approach
            } else {
                PurposeDir::Avoid
            })
        });
        self.sync_purpose_for(PurposeSource::DirectPositive, pos_cid, pos_dir);

        let neg_cid = if self.model.seen_pos == 0 {
            self.model.neg_ctx.active_concept_of_mode(0)
        } else {
            None
        };
        let neg_dir = neg_cid.map(|_| PurposeDir::Avoid);
        self.sync_purpose_for(PurposeSource::DangerAvoid, neg_cid, neg_dir);
    }

    fn update_controllability(
        &mut self,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
        act: u16,
        next_cont: Option<&[f64]>,
    ) {
        let n_p = self.model.purposes.len();
        if n_p == 0 {
            return;
        }
        let delay = self.model.world.inferred_action_delay().min(2);
        let coast = self.coast_action();
        let mut updates = Vec::with_capacity(n_p);
        for i in 0..n_p {
            let source = self.model.purposes[i].source;
            let cid = self.model.purposes[i].concept_id;
            let (dists, _) = self.rollout_action_scores(cont, disc, prev_act, source, cid);
            let vals: Vec<f64> = dists.iter().flatten().copied().collect();
            if vals.len() < 2 {
                continue;
            }
            let min_d = vals.iter().copied().fold(f64::INFINITY, f64::min);
            let max_d = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mean_d = vals.iter().sum::<f64>() / (vals.len() as f64);
            let spread = (max_d - min_d).max(0.0);
            let mut m_rate = 0.0f64;
            let d_ref = coast
                .and_then(|c| dists.get(c as usize).and_then(|v| *v))
                .or_else(|| self.eval_distance(source, cid, cont))
                .map(|d| d.max(0.0).sqrt());
            if let Some(dr) = d_ref {
                for &d in dists.iter().flatten() {
                    m_rate = m_rate.max((dr - d.max(0.0).sqrt()).abs());
                }
            }
            let pred_delta = dists
                .get(act as usize)
                .and_then(|v| *v)
                .map(|da| da - mean_d)
                .filter(|pd| pd.abs() >= 0.20 * spread);
            // Subtract autonomous world drift (`mean_d`) so empirical controllability checks
            // whether the executed action shifted `d_R` relative to the action-average future.
            let actual_delta = if delay == 0
                && let Some(nxt) = next_cont
                && let Some(d1) = self.eval_distance(source, cid, nxt)
            {
                Some(d1 - mean_d)
            } else {
                None
            };
            let step_change = if let Some(nxt) = next_cont
                && let (Some(d0), Some(d1)) = (
                    self.eval_distance(source, cid, cont),
                    self.eval_distance(source, cid, nxt),
                ) {
                (d1 - d0).abs()
            } else {
                -1.0
            };
            updates.push((
                i,
                spread,
                mean_d.abs().max(spread),
                step_change,
                m_rate,
                pred_delta,
                actual_delta,
            ));
        }
        for (i, spread, scale, step_change, m_rate, pred_delta, actual_delta) in updates {
            let ph = &mut self.model.purposes[i];
            ph.observe_spread(spread, scale, step_change, m_rate);
            if let (Some(pd), Some(ad)) = (pred_delta, actual_delta) {
                ph.observe_empirical_ctrl(pd, ad);
            }
            if ph.perm == Perm::Act && !ph.is_controllable() {
                ph.revoke();
                self.model.stats.purpose_revocations =
                    self.model.stats.purpose_revocations.saturating_add(1);
            }
        }
    }

    /// Observe one real embodied transition `(cont, act -> next_cont, utility, effort)`.
    /// Captures the internal pre-action prediction `s_hat_{t+1}` BEFORE updating `world`,
    /// preserving pre-reset geometry on terminal/failure events while respecting `missingness`.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_step(
        &mut self,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
        act: u16,
        next_cont: Option<&[f64]>,
        utility: f64,
        effort: f64,
        learn: bool,
    ) -> RelationPred {
        let pre_decision = self.query_action(cont, disc, prev_act);
        if let Some(d) = pre_decision {
            if d.coasted_by_slack {
                if learn {
                    self.model.stats.coast_decisions =
                        self.model.stats.coast_decisions.saturating_add(1);
                }
                if act == d.action {
                    self.rt.recent_coast_steps = 20;
                }
            } else {
                if learn {
                    self.model.stats.engage_decisions =
                        self.model.stats.engage_decisions.saturating_add(1);
                }
                self.rt.recent_coast_steps = self.rt.recent_coast_steps.saturating_sub(1);
            }
        } else {
            self.rt.recent_coast_steps = self.rt.recent_coast_steps.saturating_sub(1);
        }

        let world_pred = self.model.world.query_base(cont, disc, prev_act, Some(act));
        let z_eval: Option<Vec<f64>> = if self.model.cfg.use_predicted_future {
            (world_pred.perm != Perm::Think
                && world_pred.values.len() >= self.model.cfg.cont_dim
                && world_pred.values.iter().all(|v| v.is_finite()))
            .then(|| world_pred.values[..self.model.cfg.cont_dim].to_vec())
        } else if cont.len() >= self.model.cfg.cont_dim {
            Some(cont[..self.model.cfg.cont_dim].to_vec())
        } else {
            None
        };

        if learn {
            self.update_controllability(cont, disc, prev_act, act, next_cont);
        }

        // Advance/train continuous forward world model ONLY on real observed transitions.
        if let Some(nxt) = next_cont {
            let _ = self
                .model
                .world
                .observe(cont, disc, prev_act, Some(act), Some(nxt), learn);
        } else {
            let _ = self
                .model
                .world
                .step_frozen(cont, disc, prev_act, Some(act));
        }

        if !learn {
            return world_pred;
        }
        self.model.stats.steps = self.model.stats.steps.saturating_add(1);

        let ai = usize::from(act);
        if ai < self.model.effort_ema.len() {
            self.model.effort_n[ai] = self.model.effort_n[ai].saturating_add(1);
            let a = (1.0 / self.model.effort_n[ai] as f64).max(0.05);
            self.model.effort_ema[ai] = (1.0 - a) * self.model.effort_ema[ai] + a * effort;
        }
        if utility > 0.0 {
            self.model.seen_pos = self.model.seen_pos.saturating_add(1);
        } else if utility < 0.0 {
            self.model.seen_neg = self.model.seen_neg.saturating_add(1);
        }

        let Some(ze) = z_eval else {
            return world_pred;
        };
        let two_sided = self.model.seen_pos > 0 && self.model.seen_neg > 0;
        let in_neg_ctx = self.model.neg_ctx.active_concept_of_mode(0).is_some()
            && self.model.neg_ctx.query(&ze, &[], None, None).values[0] >= 0.50;
        let is_cond_event = if two_sided {
            utility != 0.0
        } else {
            self.model.seen_neg > 0 && (utility < 0.0 || in_neg_ctx)
        };

        // Update prospective outcome validation on existing purpose hypotheses BEFORE updating
        // underlying classifiers (`Propose != Validate` discipline).
        let cond_inside = self.model.cond_rel.active_concept_of_mode(0).map(|_| {
            let p_raw = self.model.cond_rel.query(&ze, &[], None, None).values[0];
            let inv = self.model.cond_rel.is_active_cls_inverted(0);
            let p_pos = if inv { 1.0 - p_raw } else { p_raw };
            p_pos >= 0.5
        });
        let pos_inside = self.model.pos_ctx.active_concept_of_mode(0).map(|_| {
            let p_raw = self.model.pos_ctx.query(&ze, &[], None, None).values[0];
            let inv = self.model.pos_ctx.is_active_cls_inverted(0);
            let p_pos = if inv { 1.0 - p_raw } else { p_raw };
            p_pos >= 0.5
        });
        let neg_inside = self
            .model
            .neg_ctx
            .active_concept_of_mode(0)
            .map(|_| self.model.neg_ctx.query(&ze, &[], None, None).values[0] >= 0.5);

        let mut had_active_cond = false;
        for i in 0..self.model.purposes.len() {
            let (source, cid, dir) = (
                self.model.purposes[i].source,
                self.model.purposes[i].concept_id,
                self.model.purposes[i].dir,
            );
            let sign = self
                .rel_for(source)
                .concept_predicate(cid)
                .map_or(1.0, |p| p.sign);
            let aligned_opt = match source {
                PurposeSource::Conditional if is_cond_event => cond_inside.map(|inside| {
                    let near = if sign >= 0.0 { inside } else { !inside };
                    (dir == PurposeDir::Approach && near) || (dir == PurposeDir::Avoid && !near)
                }),
                PurposeSource::DirectPositive if self.model.seen_pos > 0 => {
                    pos_inside.map(|inside| {
                        let near = if sign >= 0.0 { inside } else { !inside };
                        (dir == PurposeDir::Approach && near) || (dir == PurposeDir::Avoid && !near)
                    })
                }
                PurposeSource::DangerAvoid if self.model.seen_neg > 0 => {
                    neg_inside.map(|inside| !inside)
                }
                _ => None,
            };
            if let Some(aligned) = aligned_opt {
                if source == PurposeSource::Conditional && self.model.purposes[i].perm == Perm::Act
                {
                    had_active_cond = true;
                }
                let (prom, rev) = self.model.purposes[i].observe_outcome(aligned, utility);
                if prom {
                    self.model.stats.purpose_promotions =
                        self.model.stats.purpose_promotions.saturating_add(1);
                }
                if rev {
                    self.model.stats.purpose_revocations =
                        self.model.stats.purpose_revocations.saturating_add(1);
                }
            }
        }

        // Experience-calibrated lead-time safety margin (`P2`).
        if had_active_cond && is_cond_event {
            if utility < 0.0 && self.rt.recent_coast_steps > 0 {
                self.model.lead_margin = (self.model.lead_margin + 1.5).min(24.0);
                self.model.safe_streak = 0;
            } else if utility >= 0.0 {
                self.model.safe_streak = self.model.safe_streak.saturating_add(1);
                if self.model.safe_streak >= 12 {
                    self.model.lead_margin = (self.model.lead_margin - 0.15).max(1.5);
                    self.model.safe_streak = 0;
                }
            }
        }

        // Train underlying event context & conditional outcome contrast models (zero duplicate frames).
        let _ = self.model.pos_ctx.observe(
            &ze,
            &[],
            None,
            None,
            Some(&[f64::from(utility > 0.0)]),
            true,
        );
        let neg_y = if two_sided {
            f64::from(utility != 0.0)
        } else {
            f64::from(utility < 0.0)
        };
        let _ = self
            .model
            .neg_ctx
            .observe(&ze, &[], None, None, Some(&[neg_y]), true);
        if is_cond_event {
            let cond_y = if two_sided {
                f64::from(utility > 0.0)
            } else {
                f64::from(utility >= 0.0)
            };
            let _ = self
                .model
                .cond_rel
                .observe(&ze, &[], None, None, Some(&[cond_y]), true);
            self.model.stats.cond_observations =
                self.model.stats.cond_observations.saturating_add(1);
        }

        self.sync_candidate_purposes();
        world_pred
    }
}
