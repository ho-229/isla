//! Stage 12.7 Takeover Credit (`G_i^(k)`) controller (`TakeoverController`) wrapping `UnifiedDynAgent`.
//!
//! Architectural boundaries (zero new unit equation, zero separate metacognition module,
//! all verification horizons live in `TakeoverConfig`):
//! 1. Strict credit-attribution consistency (P0): every step carries an explicit `PolicyRole`;
//!    eviction of incumbent, challenger, or probation opponent immediately cancels the active audit;
//!    any `missing/censored` feedback gap immediately discards in-progress partial blocks and
//!    unpaired halves so no block or pair ever stitches discontinuous control history.
//! 2. Strictly contemporaneous paired contrast (P0): both initial trials (`inc == None`, paired vs
//!    contemporaneous uniform) and replacement trials (`inc == Some`, paired vs incumbent) — as
//!    well as long-horizon probation — compare strictly contiguous pairs with independent per-pair
//!    randomized arm order (`AB` / `BA`), never against stale historical baselines or fixed phases.
//! 3. Exit-capable verification lifecycle & effective feedback clock (P0): nomination and cooldowns
//!    advance on effective rewarded steps (`fb_step`) to prevent feedback-schedule phase locking;
//!    incompletable trials/probations under short feedback windows exit cleanly as `Incomplete`
//!    (`Unknown`) without increasing action authority (restoring any live `prev_inc` or returning
//!    to the substrate), releasing temporary retention without falsely refuting the candidate.
//! 4. Finite-resource revocable structural retention: approved incumbent, in-flight challenger,
//!    and probation rollback incumbent (plus their transitive `ancestor_cone`) receive revocable
//!    eviction protection via `UnifiedDynAgent::set_retained_roots`, still consuming `max_units`
//!    capacity with zero free energy, conductance, or action authority.

use serde::{Deserialize, Serialize};

use super::unified::UnifiedDynAgent;
use super::unified_stats::cornish_fisher_t;

/// Takeover verification discipline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VerifyMode {
    /// Full `K`-step contemporaneous self-controlled trajectory trial + long-horizon probation.
    FullTakeover,
    /// Ablation baseline: promotes immediately upon passing the 1-step observational screen.
    OneStepOnly,
}

/// Control handoff discipline once a structural unit is approved.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HandoffMode {
    /// Approved structural unit controls every normal step (both rewarded and missing-feedback).
    PureStruct,
    /// Causal gap handoff: substrate controls while feedback arrives; if the previous step had
    /// `missing/censored` feedback (`reward_obs == None`), hands off to the approved structural unit.
    GapHandoff,
}

/// Explicit experimental configuration for `TakeoverController`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TakeoverConfig {
    pub verify_mode: VerifyMode,
    pub handoff_mode: HandoffMode,
    pub enable_protection: bool,
    pub block_len: usize,
    pub max_pairs: usize,
    pub probation_stride: usize,
    pub probation_pairs: usize,
    pub max_gap_aborts: usize,
    pub screen_z: f64,
    pub trial_z: f64,
}

impl Default for TakeoverConfig {
    fn default() -> Self {
        Self {
            verify_mode: VerifyMode::FullTakeover,
            handoff_mode: HandoffMode::GapHandoff,
            enable_protection: true,
            block_len: 16,
            max_pairs: 12,
            probation_stride: 96,
            probation_pairs: 6,
            max_gap_aborts: 4,
            screen_z: 3.65,
            trial_z: 2.25,
        }
    }
}

/// Explicit tag identifying which policy generated an executed step (P0 attribution consistency).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PolicyRole {
    NormalSubstrate,
    NormalStruct(u64),
    TrialWarmStart {
        cand_id: u64,
        in_cand_arm: bool,
    },
    TrialControl {
        cand_id: u64,
        in_cand_arm: bool,
        exec_unit: Option<u64>,
    },
    ProbationWarmStart {
        new_id: u64,
        in_new_arm: bool,
    },
    ProbationControl {
        new_id: u64,
        in_new_arm: bool,
        exec_unit: Option<u64>,
    },
}

impl PolicyRole {
    #[inline]
    pub fn is_verification(self) -> bool {
        matches!(
            self,
            Self::TrialWarmStart { .. }
                | Self::TrialControl { .. }
                | Self::ProbationWarmStart { .. }
                | Self::ProbationControl { .. }
        )
    }
}

/// Read-only accounting summary separating verification cost, incomplete exits, and invariants.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TakeoverStats {
    pub step: u64,
    pub fb_step: u64,
    pub inc_id: Option<u64>,
    pub in_trial: bool,
    pub in_probation: bool,
    pub retained_cone_len: usize,
    pub trials_started: u64,
    pub trials_accepted: u64,
    pub trials_rejected: u64,
    pub rollbacks: u64,
    pub aborted_trials_eviction: u64,
    pub aborted_probations_eviction: u64,
    pub aborted_trials_incomplete: u64,
    pub aborted_probations_incomplete: u64,
    pub aborted_blocks_gap: u64,
    pub misattributed_steps: u64,
    pub verify_steps: u64,
    pub verify_reward: f64,
    pub normal_fb_steps: u64,
    pub normal_fb_reward: f64,
    pub missing_steps: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ArmStat {
    blocks: u64,
    raw_n: u64,
    blk_wy: f64,
    blk_w: f64,
    blk_n: u64,
    blk_ticks: u64,
    sum_w: f64,
    sum_w2: f64,
    mean: f64,
    m2: f64,
}

impl ArmStat {
    fn new() -> Self {
        Self {
            blocks: 0,
            raw_n: 0,
            blk_wy: 0.0,
            blk_w: 0.0,
            blk_n: 0,
            blk_ticks: 0,
            sum_w: 0.0,
            sum_w2: 0.0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    fn tick(&mut self, sample: Option<(f64, f64)>) {
        self.blk_ticks += 1;
        if let Some((w, y)) = sample {
            self.blk_wy += w * y;
            self.blk_w += w;
            self.blk_n += 1;
            self.raw_n += 1;
        }
        if self.blk_n >= 1 && self.blk_ticks >= 32 && self.blk_w > 1e-12 {
            let wb = self.blk_w;
            let yb = self.blk_wy / wb;
            self.blocks += 1;
            self.sum_w = 0.90 * self.sum_w + wb;
            self.sum_w2 = 0.81 * self.sum_w2 + wb * wb;
            let d = yb - self.mean;
            self.mean += (wb / self.sum_w) * d;
            let d2 = yb - self.mean;
            self.m2 = (0.90 * self.m2 + wb * d * d2).max(0.0);
            self.blk_wy = 0.0;
            self.blk_w = 0.0;
            self.blk_n = 0;
            self.blk_ticks = 0;
        }
    }

    fn n_eff(&self) -> f64 {
        if self.blocks < 2 || self.sum_w2 <= 1e-12 {
            0.0
        } else {
            (self.sum_w * self.sum_w) / self.sum_w2
        }
    }

    fn se_sq(&self, var_prior: f64) -> Option<f64> {
        if self.blocks < 2 || self.sum_w <= 1e-12 || self.sum_w2 <= 1e-12 {
            return None;
        }
        let denom = self.sum_w - self.sum_w2 / self.sum_w;
        let ne = self.n_eff();
        if denom <= 1e-12 || ne < 1.5 {
            return None;
        }
        let mean_blk_n = ((self.raw_n as f64) / (self.blocks as f64)).max(1.0);
        let eff_prior = (var_prior / mean_blk_n).max(1e-18);
        let var = (self.m2 / denom).max(eff_prior);
        Some(var / ne)
    }
}

/// Strictly state-dependent slow linear contrast head (NO fast intercept).
#[derive(Clone, Debug, Serialize, Deserialize)]
struct UnitHead {
    id: u64,
    x_mean: f64,
    x_var: f64,
    w: Vec<f64>,
    n_act: Vec<u64>,
    age: u64,
    arm_for: ArmStat,
    arm_against: ArmStat,
    screen_inc_id: Option<u64>,
    cooldown_until_fb: u64,
    refuted_count: u32,
}

impl UnitHead {
    fn new(id: u64, act_dim: usize) -> Self {
        Self {
            id,
            x_mean: 0.0,
            x_var: 0.0,
            w: vec![0.0; act_dim],
            n_act: vec![0; act_dim],
            age: 0,
            arm_for: ArmStat::new(),
            arm_against: ArmStat::new(),
            screen_inc_id: None,
            cooldown_until_fb: 0,
            refuted_count: 0,
        }
    }

    fn greedy_action(&self, x_raw: f64) -> Option<usize> {
        if self.x_var < 1e-6 || self.w.is_empty() {
            return None;
        }
        let xc = x_raw - self.x_mean;
        let mut best_a = 0usize;
        let mut best_q = self.w[0] * xc;
        let mut min_q = best_q;
        for (a, &wa) in self.w.iter().enumerate().skip(1) {
            let q = wa * xc;
            if q > best_q {
                best_q = q;
                best_a = a;
            }
            if q < min_q {
                min_q = q;
            }
        }
        if (best_q - min_q).abs() <= 1e-6 {
            None
        } else {
            Some(best_a)
        }
    }

    fn policy_probs(&self, x_raw: f64, eps: f64) -> Vec<f64> {
        let k = self.w.len();
        let base = eps / (k as f64);
        match self.greedy_action(x_raw) {
            Some(g) => (0..k)
                .map(|a| if a == g { (1.0 - eps) + base } else { base })
                .collect(),
            None => vec![1.0 / (k as f64); k],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn observe_1step(
        &mut self,
        x_raw: f64,
        act: usize,
        probs: &[f64],
        inc_id: Option<u64>,
        inc_pi: Option<usize>,
        r_val: f64,
        r_ema: f64,
        learn: bool,
    ) {
        if self.screen_inc_id != inc_id {
            self.screen_inc_id = inc_id;
            self.arm_for = ArmStat::new();
            self.arm_against = ArmStat::new();
        }
        let xc = x_raw - self.x_mean;
        let ready = self.n_act.iter().all(|&n| n >= 16)
            && self.x_var >= 1e-6
            && probs.iter().all(|&p| p >= 0.02);
        let (s_for, s_ag) = if ready && let Some(g) = self.greedy_action(x_raw) {
            let w_exec = 1.0 / probs[act];
            match inc_pi {
                Some(ai) if ai != g => {
                    if act == g {
                        (Some((w_exec, r_val)), None)
                    } else if act == ai {
                        (None, Some((w_exec, r_val)))
                    } else {
                        (None, None)
                    }
                }
                Some(_) => (None, None),
                None => {
                    if act == g {
                        (Some((w_exec, r_val)), None)
                    } else {
                        (None, Some((w_exec, r_val)))
                    }
                }
            }
        } else {
            (None, None)
        };
        self.arm_for.tick(s_for);
        self.arm_against.tick(s_ag);

        if learn {
            let inv_v = 1.0 / (self.x_var + 0.01);
            let pred = self.w[act] * xc;
            let lr = 0.008 * inv_v.min(25.0);
            self.w[act] =
                (self.w[act] * 0.9998 + lr * ((r_val - r_ema) - pred) * xc).clamp(-50.0, 50.0);
            self.n_act[act] += 1;
            self.age += 1;
            let bm = (1.0 / (self.age as f64)).max(0.002);
            let dx = x_raw - self.x_mean;
            self.x_mean += bm * dx;
            self.x_var = ((1.0 - bm) * self.x_var + bm * dx * (x_raw - self.x_mean)).max(0.0);
        }
    }

    fn is_cooled_down(&self, fb_step: u64) -> bool {
        fb_step >= self.cooldown_until_fb
    }

    fn mark_refuted(&mut self, fb_step: u64, penalty: u32, base_cooldown: u64) {
        self.refuted_count = self.refuted_count.saturating_add(penalty);
        self.cooldown_until_fb =
            fb_step.saturating_add(base_cooldown * u64::from(self.refuted_count));
    }

    /// Brief yield after an `Incomplete` audit (does NOT increment `refuted_count`).
    fn defer_incomplete(&mut self, fb_step: u64, yield_steps: u64) {
        self.cooldown_until_fb = self
            .cooldown_until_fb
            .max(fb_step.saturating_add(yield_steps));
    }

    fn screen_passes(&self, var_prior: f64, screen_z: f64) -> Option<f64> {
        let min_b = self.arm_for.blocks.min(self.arm_against.blocks);
        let min_ne = self.arm_for.n_eff().min(self.arm_against.n_eff());
        if min_b < 8 || min_ne < 6.0 {
            return None;
        }
        let diff = self.arm_for.mean - self.arm_against.mean;
        if diff <= 0.02 {
            return None;
        }
        let (Some(vf), Some(va)) = (
            self.arm_for.se_sq(var_prior),
            self.arm_against.se_sq(var_prior),
        ) else {
            return None;
        };
        let se = (vf + va).sqrt();
        if se <= 1e-12 {
            return None;
        }
        let df = (min_ne - 1.0).max(1.0);
        if (diff / se) >= cornish_fisher_t(screen_z, df) {
            Some(diff)
        } else {
            None
        }
    }
}

/// Strictly contemporaneous paired block differences (`cand_mean - ref_mean`).
#[derive(Clone, Debug, Serialize, Deserialize)]
struct PairedStats {
    diffs: Vec<f64>,
}

impl PairedStats {
    fn new() -> Self {
        Self { diffs: Vec::new() }
    }

    fn push_pair(&mut self, cand_mean: f64, ref_mean: f64) {
        self.diffs.push(cand_mean - ref_mean);
    }

    fn len(&self) -> usize {
        self.diffs.len()
    }

    fn mean_diff(&self) -> f64 {
        if self.diffs.is_empty() {
            0.0
        } else {
            self.diffs.iter().sum::<f64>() / (self.diffs.len() as f64)
        }
    }

    fn t_diff(&self, var_floor_pair: f64) -> f64 {
        let n = self.diffs.len();
        if n < 3 {
            return 0.0;
        }
        let m = self.mean_diff();
        if m.abs() <= 1e-15 {
            return 0.0;
        }
        let ss: f64 = self.diffs.iter().map(|&d| (d - m) * (d - m)).sum();
        let var = (ss / ((n - 1) as f64)).max(var_floor_pair).max(1e-6);
        m / (var / (n as f64)).sqrt()
    }
}

/// Shared contemporaneous pair cursor with independent per-pair randomized AB/BA order.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct PairCursor {
    block_len: usize,
    cand_first: bool,
    in_first_arm: bool,
    step_in_block: usize,
    cur_sum: f64,
    cur_cnt: usize,
    pending_first_mean: Option<f64>,
    consec_gap_aborts: usize,
    fb_steps_since_progress: usize,
}

impl PairCursor {
    fn new(block_len: usize, cand_first: bool) -> Self {
        Self {
            block_len: block_len.max(4),
            cand_first,
            in_first_arm: true,
            step_in_block: 0,
            cur_sum: 0.0,
            cur_cnt: 0,
            pending_first_mean: None,
            consec_gap_aborts: 0,
            fb_steps_since_progress: 0,
        }
    }

    #[inline]
    fn in_cand_arm(&self) -> bool {
        self.cand_first == self.in_first_arm
    }

    #[inline]
    fn has_partial_progress(&self) -> bool {
        self.step_in_block > 0 || !self.in_first_arm || self.pending_first_mean.is_some()
    }

    fn reset_partial(&mut self, next_cand_first: bool) {
        self.cand_first = next_cand_first;
        self.step_in_block = 0;
        self.cur_sum = 0.0;
        self.cur_cnt = 0;
        self.pending_first_mean = None;
        self.in_first_arm = true;
    }

    fn start_measurement(&mut self, next_cand_first: bool) {
        self.reset_partial(next_cand_first);
        self.consec_gap_aborts = 0;
        self.fb_steps_since_progress = 0;
    }

    fn note_fb_step(&mut self) {
        self.fb_steps_since_progress += 1;
    }

    /// Abort any partial block/arm on a feedback gap; returns `(had_partial, timed_out)`.
    fn abort_on_gap(&mut self, max_gap_aborts: usize, next_cand_first: bool) -> (bool, bool) {
        if !self.has_partial_progress() {
            return (false, false);
        }
        self.reset_partial(next_cand_first);
        self.consec_gap_aborts += 1;
        (true, self.timed_out(max_gap_aborts))
    }

    /// Advance one valid contiguous step inside the current arm.
    /// Returns `Some((cand_mean, ref_mean))` when a full contiguous AB or BA pair completes.
    fn record_step(&mut self, r_val: f64, next_cand_first: bool) -> Option<(f64, f64)> {
        if self.step_in_block >= 1 {
            self.cur_sum += r_val;
            self.cur_cnt += 1;
        }
        self.step_in_block += 1;
        if self.step_in_block < self.block_len {
            return None;
        }
        let bmean = self.cur_sum / (self.cur_cnt.max(1) as f64);
        self.step_in_block = 0;
        self.cur_sum = 0.0;
        self.cur_cnt = 0;
        if self.in_first_arm {
            self.pending_first_mean = Some(bmean);
            self.in_first_arm = false;
            None
        } else {
            let m1 = self.pending_first_mean.take().unwrap_or(bmean);
            let pair = if self.cand_first {
                (m1, bmean)
            } else {
                (bmean, m1)
            };
            self.cand_first = next_cand_first;
            self.in_first_arm = true;
            self.consec_gap_aborts = 0;
            self.fb_steps_since_progress = 0;
            Some(pair)
        }
    }

    fn timed_out(&self, max_gap_aborts: usize) -> bool {
        let max_aborts = max_gap_aborts.max(1);
        let max_fb = (2 * self.block_len) * (max_aborts + 1);
        self.consec_gap_aborts >= max_aborts || self.fb_steps_since_progress >= max_fb
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ActiveTrial {
    cand_id: u64,
    cand_head: UnitHead,
    vs_inc_id: Option<u64>, // `Some(id)` => paired vs incumbent; `None` => paired vs contemporaneous uniform
    max_pairs: usize,
    cursor: PairCursor,
    stats: PairedStats,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ProbationAudit {
    new_id: u64,
    prev_inc: Option<UnitHead>, // `Some` => paired vs prev incumbent; `None` => paired vs contemporaneous uniform
    stride: usize,
    step_counter: usize,
    measuring: bool,
    cursor: PairCursor,
    stats: PairedStats,
    target_pairs: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct TakeoverModel {
    cfg: TakeoverConfig,
    heads: Vec<UnitHead>,
    inc: Option<UnitHead>,
    trial: Option<ActiveTrial>,
    probation: Option<ProbationAudit>,
    r_ema: f64,
    r_var_ema: f64,
    rng: u64,
    step: u64,
    fb_step: u64,
    trials_started: u64,
    trials_accepted: u64,
    trials_rejected: u64,
    rollbacks: u64,
    aborted_trials_eviction: u64,
    aborted_probations_eviction: u64,
    aborted_trials_incomplete: u64,
    aborted_probations_incomplete: u64,
    aborted_blocks_gap: u64,
    misattributed_steps: u64,
    verify_steps: u64,
    verify_reward: f64,
    normal_fb_steps: u64,
    normal_fb_reward: f64,
    missing_steps: u64,
}

/// Stage 12.7 Takeover Credit controller wrapping `UnifiedDynAgent`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TakeoverController {
    ag: UnifiedDynAgent,
    tm: TakeoverModel,
    last_fb_missing: bool,
    last_cont_step: Option<u64>,
}

impl TakeoverController {
    pub fn new(ag: UnifiedDynAgent, cfg: TakeoverConfig) -> Self {
        let seed_mix = ag.config().seed ^ 0x7a3b_c9d1_5e2f_4109;
        let mut c = Self {
            ag,
            tm: TakeoverModel {
                cfg,
                heads: Vec::new(),
                inc: None,
                trial: None,
                probation: None,
                r_ema: 0.5,
                r_var_ema: 0.25,
                rng: if seed_mix == 0 {
                    0x9e37_79b9_7f4a_7c15
                } else {
                    seed_mix
                },
                step: 0,
                fb_step: 0,
                trials_started: 0,
                trials_accepted: 0,
                trials_rejected: 0,
                rollbacks: 0,
                aborted_trials_eviction: 0,
                aborted_probations_eviction: 0,
                aborted_trials_incomplete: 0,
                aborted_probations_incomplete: 0,
                aborted_blocks_gap: 0,
                misattributed_steps: 0,
                verify_steps: 0,
                verify_reward: 0.0,
                normal_fb_steps: 0,
                normal_fb_reward: 0.0,
                missing_steps: 0,
            },
            last_fb_missing: false,
            last_cont_step: None,
        };
        c.sync_heads_and_retention();
        c
    }

    pub fn substrate(&self) -> &UnifiedDynAgent {
        &self.ag
    }

    pub fn substrate_mut(&mut self) -> &mut UnifiedDynAgent {
        &mut self.ag
    }

    pub fn conservation_error(&self) -> f64 {
        self.ag.conservation_error()
    }

    pub fn query_native_policy(&self, base_eps: f64) -> Vec<f64> {
        self.ag.query_action_policy(base_eps).0
    }

    pub fn config(&self) -> &TakeoverConfig {
        &self.tm.cfg
    }

    pub fn model_bytes(&self) -> Result<Vec<u8>, String> {
        crate::save_bytes(&(self.ag.model_bytes()?, &self.tm))
    }

    pub fn stats(&self) -> TakeoverStats {
        TakeoverStats {
            step: self.tm.step,
            fb_step: self.tm.fb_step,
            inc_id: self.tm.inc.as_ref().map(|i| i.id),
            in_trial: self.tm.trial.is_some(),
            in_probation: self.tm.probation.is_some(),
            retained_cone_len: self.ag.retained_cone().len(),
            trials_started: self.tm.trials_started,
            trials_accepted: self.tm.trials_accepted,
            trials_rejected: self.tm.trials_rejected,
            rollbacks: self.tm.rollbacks,
            aborted_trials_eviction: self.tm.aborted_trials_eviction,
            aborted_probations_eviction: self.tm.aborted_probations_eviction,
            aborted_trials_incomplete: self.tm.aborted_trials_incomplete,
            aborted_probations_incomplete: self.tm.aborted_probations_incomplete,
            aborted_blocks_gap: self.tm.aborted_blocks_gap,
            misattributed_steps: self.tm.misattributed_steps,
            verify_steps: self.tm.verify_steps,
            verify_reward: self.tm.verify_reward,
            normal_fb_steps: self.tm.normal_fb_steps,
            normal_fb_reward: self.tm.normal_fb_reward,
            missing_steps: self.tm.missing_steps,
        }
    }

    /// Read-only inspection of a candidate's refutation counter (verifies `Incomplete != Refuted`).
    pub fn unit_refuted_count(&self, id: u64) -> Option<u32> {
        self.tm
            .heads
            .iter()
            .find(|h| h.id == id)
            .map(|h| h.refuted_count)
    }

    /// Synchronize heads, immediately cancel any active trial/probation referencing an evicted
    /// unit or opponent (P0 attribution consistency), and update revocable retention roots.
    fn sync_heads_and_retention(&mut self) {
        let act_dim = self.ag.config().act_dim;
        let live: Vec<u64> = self.ag.units().into_iter().map(|u| u.id).collect();
        self.tm.heads.retain(|h| live.contains(&h.id));
        for &id in &live {
            if !self.tm.heads.iter().any(|h| h.id == id) {
                self.tm.heads.push(UnitHead::new(id, act_dim));
            }
        }
        if let Some(inc) = &self.tm.inc
            && !live.contains(&inc.id)
        {
            self.tm.inc = None;
        }
        if let Some(tr) = &self.tm.trial {
            let cand_alive = live.contains(&tr.cand_id);
            let opp_alive = tr.vs_inc_id.is_none_or(|oid| {
                live.contains(&oid) && self.tm.inc.as_ref().is_some_and(|i| i.id == oid)
            });
            if !cand_alive || !opp_alive {
                self.tm.trial = None;
                self.tm.aborted_trials_eviction += 1;
            }
        }
        if let Some(pb) = &self.tm.probation {
            let new_alive = live.contains(&pb.new_id)
                && self.tm.inc.as_ref().is_some_and(|i| i.id == pb.new_id);
            let prev_alive = pb.prev_inc.as_ref().is_none_or(|p| live.contains(&p.id));
            if !new_alive || !prev_alive {
                self.tm.probation = None;
                self.tm.aborted_probations_eviction += 1;
            }
        }
        if self.tm.cfg.enable_protection {
            let mut roots = Vec::new();
            if let Some(inc) = &self.tm.inc {
                roots.push(inc.id);
            }
            if let Some(tr) = &self.tm.trial {
                roots.push(tr.cand_id);
            }
            if let Some(pb) = &self.tm.probation {
                roots.push(pb.new_id);
                if let Some(prev) = &pb.prev_inc {
                    roots.push(prev.id);
                }
            }
            self.ag.set_retained_roots(&roots);
        } else if !self.ag.retained_roots().is_empty() {
            self.ag.set_retained_roots(&[]);
        }
    }

    fn query_unit_probs(&self, head: &UnitHead, base_eps: f64) -> Option<Vec<f64>> {
        self.ag
            .unit_state(head.id)
            .map(|x| head.policy_probs(x, base_eps))
    }

    fn query_normal_tagged(&self, base_eps: f64) -> (Vec<f64>, PolicyRole) {
        // Under probation, the newly approved incumbent sustains control without substrate
        // life-support so slow echoes cannot recharge between paired probation checks.
        let use_struct = self.tm.probation.is_some()
            || match self.tm.cfg.handoff_mode {
                HandoffMode::PureStruct => true,
                HandoffMode::GapHandoff => self.last_fb_missing,
            };
        if use_struct
            && let Some(inc) = &self.tm.inc
            && let Some(ps) = self.query_unit_probs(inc, base_eps)
        {
            return (ps, PolicyRole::NormalStruct(inc.id));
        }
        (
            self.ag.query_action_policy(base_eps).0,
            PolicyRole::NormalSubstrate,
        )
    }

    /// Read-only policy query (`&self`, zero mutation) returning `(action_probs, policy_role)`.
    pub fn query_policy(&self, base_eps: f64) -> (Vec<f64>, PolicyRole) {
        let act_dim = self.ag.config().act_dim;
        let uniform = || vec![1.0 / (act_dim as f64); act_dim];
        if self.last_fb_missing {
            return self.query_normal_tagged(base_eps);
        }
        if let Some(tr) = &self.tm.trial {
            let in_cand = tr.cursor.in_cand_arm();
            if tr.cursor.step_in_block == 0 {
                return (
                    uniform(),
                    PolicyRole::TrialWarmStart {
                        cand_id: tr.cand_id,
                        in_cand_arm: in_cand,
                    },
                );
            }
            if in_cand {
                if let Some(ps) = self.query_unit_probs(&tr.cand_head, base_eps) {
                    return (
                        ps,
                        PolicyRole::TrialControl {
                            cand_id: tr.cand_id,
                            in_cand_arm: true,
                            exec_unit: Some(tr.cand_id),
                        },
                    );
                }
            } else if let Some(oid) = tr.vs_inc_id {
                if let Some(inc) = &self.tm.inc
                    && inc.id == oid
                    && let Some(ps) = self.query_unit_probs(inc, base_eps)
                {
                    return (
                        ps,
                        PolicyRole::TrialControl {
                            cand_id: tr.cand_id,
                            in_cand_arm: false,
                            exec_unit: Some(oid),
                        },
                    );
                }
            } else {
                return (
                    uniform(),
                    PolicyRole::TrialControl {
                        cand_id: tr.cand_id,
                        in_cand_arm: false,
                        exec_unit: None,
                    },
                );
            }
        }
        if let Some(pb) = &self.tm.probation
            && pb.measuring
        {
            let in_new = pb.cursor.in_cand_arm();
            if pb.cursor.step_in_block == 0 {
                return (
                    uniform(),
                    PolicyRole::ProbationWarmStart {
                        new_id: pb.new_id,
                        in_new_arm: in_new,
                    },
                );
            }
            if in_new {
                if let Some(inc) = &self.tm.inc
                    && inc.id == pb.new_id
                    && let Some(ps) = self.query_unit_probs(inc, base_eps)
                {
                    return (
                        ps,
                        PolicyRole::ProbationControl {
                            new_id: pb.new_id,
                            in_new_arm: true,
                            exec_unit: Some(pb.new_id),
                        },
                    );
                }
            } else if let Some(prev) = &pb.prev_inc {
                if let Some(ps) = self.query_unit_probs(prev, base_eps) {
                    return (
                        ps,
                        PolicyRole::ProbationControl {
                            new_id: pb.new_id,
                            in_new_arm: false,
                            exec_unit: Some(prev.id),
                        },
                    );
                }
            } else {
                return (
                    uniform(),
                    PolicyRole::ProbationControl {
                        new_id: pb.new_id,
                        in_new_arm: false,
                        exec_unit: None,
                    },
                );
            }
        }
        self.query_normal_tagged(base_eps)
    }

    /// Read-only frozen action query (`&self`, zero mutation): uses approved structural unit if present.
    pub fn query_frozen_action(&self) -> Option<usize> {
        if let Some(inc) = &self.tm.inc
            && let Some(x) = self.ag.unit_state(inc.id)
        {
            inc.greedy_action(x)
        } else {
            self.ag.query_action()
        }
    }

    /// Read-only native substrate greedy action query (for forked handoff counterfactuals).
    pub fn query_native_action(&self) -> Option<usize> {
        self.ag.query_action()
    }

    pub fn step_observe(&mut self, obs: &[f64], prev_act: Option<usize>) {
        self.ag.step_observe(obs, prev_act);
        self.sync_heads_and_retention();
    }

    /// Frozen step (`learn = false`): advances substrate internal state without mutating `model_bytes()`.
    pub fn step_frozen(&mut self, act: usize, next_obs: &[f64]) {
        self.ag.step_transition(act, 0.0, next_obs, false, false);
    }

    fn draw_cand_first(&mut self) -> bool {
        let mut x = self.tm.rng;
        if x == 0 {
            x = 0x9e37_79b9_7f4a_7c15;
        }
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.tm.rng = x;
        (x & 1) == 0
    }

    /// Exit an incompletable probation without increasing action authority: restore `prev_inc`
    /// if still alive (or return to substrate if `None`), keep candidate unrefuted, and yield briefly.
    fn exit_probation_incomplete(&mut self, pb: ProbationAudit) {
        self.tm.aborted_probations_incomplete += 1;
        if let Some(h) = self.tm.heads.iter_mut().find(|h| h.id == pb.new_id) {
            h.defer_incomplete(self.tm.fb_step, 256);
        }
        self.tm.inc = pb
            .prev_inc
            .filter(|prev| self.ag.unit_state(prev.id).is_some());
    }

    /// Discard any in-progress partial block or unpaired half across a discontinuity (P0 invariant),
    /// and exit as `Incomplete` if consecutive gap aborts exhaust the bounded audit budget.
    fn discard_partial_blocks_on_gap(&mut self) {
        let max_aborts = self.tm.cfg.max_gap_aborts.max(1);
        if let Some(mut tr) = self.tm.trial.take() {
            let mut keep = true;
            let next_ord = self.draw_cand_first();
            let (had_partial, timed_out) = tr.cursor.abort_on_gap(max_aborts, next_ord);
            if had_partial {
                self.tm.aborted_blocks_gap += 1;
                if timed_out {
                    self.tm.aborted_trials_incomplete += 1;
                    if let Some(h) = self.tm.heads.iter_mut().find(|h| h.id == tr.cand_id) {
                        h.defer_incomplete(self.tm.fb_step, 256);
                    }
                    keep = false;
                }
            }
            if keep {
                self.tm.trial = Some(tr);
            }
        }
        if let Some(mut pb) = self.tm.probation.take() {
            if pb.measuring {
                let next_ord = self.draw_cand_first();
                let (had_partial, timed_out) = pb.cursor.abort_on_gap(max_aborts, next_ord);
                if had_partial {
                    self.tm.aborted_blocks_gap += 1;
                    if timed_out {
                        self.exit_probation_incomplete(pb);
                        return;
                    }
                }
            }
            self.tm.probation = Some(pb);
        }
    }

    /// Complete one real transition. `reward_obs = None` indicates `missing/censored` feedback:
    /// strictly no learning, no credit attribution, and immediate discard of partial blocks.
    pub fn step_transition(
        &mut self,
        act: usize,
        probs: &[f64],
        role: PolicyRole,
        reward_obs: Option<f64>,
        next_obs: &[f64],
        allow_takeover_search: bool,
    ) {
        // 1. Pre-step consistency check & state snapshot BEFORE stepping substrate
        self.sync_heads_and_retention();
        let states_before: Vec<(u64, f64)> = self
            .tm
            .heads
            .iter()
            .filter_map(|h| self.ag.unit_state(h.id).map(|x| (h.id, x)))
            .collect();
        let inc_id_before = self.tm.inc.as_ref().map(|i| i.id);
        let inc_pi_before = self.tm.inc.as_ref().and_then(|i| {
            states_before
                .iter()
                .find(|&&(id, _)| id == i.id)
                .and_then(|&(_, x)| i.greedy_action(x))
        });

        let has_fb = reward_obs.is_some();
        let r_val = reward_obs.unwrap_or(0.0);

        // 2. Step substrate (strictly `learn = false` on missing/censored feedback!)
        self.ag
            .step_transition_with_policy(act, Some(probs), r_val, next_obs, false, has_fb);

        if !has_fb {
            self.tm.missing_steps += 1;
            self.last_fb_missing = true;
            self.last_cont_step = None;
            self.discard_partial_blocks_on_gap();
            self.sync_heads_and_retention();
            self.tm.step += 1;
            return;
        }

        self.tm.fb_step += 1;
        if role.is_verification() {
            self.tm.verify_steps += 1;
            self.tm.verify_reward += r_val;
        } else {
            self.tm.normal_fb_steps += 1;
            self.tm.normal_fb_reward += r_val;
        }

        let is_contiguous =
            self.last_cont_step == Some(self.tm.step.saturating_sub(1)) && !self.last_fb_missing;
        self.last_fb_missing = false;
        self.last_cont_step = Some(self.tm.step);

        let r_centered = r_val - self.tm.r_ema;
        self.tm.r_ema = 0.995 * self.tm.r_ema + 0.005 * r_val;
        self.tm.r_var_ema = (0.995 * self.tm.r_var_ema + 0.005 * r_centered * r_centered).max(1e-4);
        let var_floor_1step = self.tm.r_var_ema;
        let blk_eff = (self.tm.cfg.block_len.saturating_sub(1)).max(1) as f64;
        let var_floor_pair = (2.0 * self.tm.r_var_ema) / blk_eff;
        let max_aborts = self.tm.cfg.max_gap_aborts.max(1);

        // 3. Update per-unit slow contrast heads & 1-step disagreement screen
        for h in &mut self.tm.heads {
            if let Some(&(_, x)) = states_before.iter().find(|&&(id, _)| id == h.id) {
                h.observe_1step(
                    x,
                    act,
                    probs,
                    inc_id_before,
                    inc_pi_before,
                    r_val,
                    self.tm.r_ema,
                    true,
                );
            }
        }
        if self.tm.trial.is_none()
            && self.tm.probation.is_none()
            && let Some(inc) = &mut self.tm.inc
            && let Some(&(_, x)) = states_before.iter().find(|&&(id, _)| id == inc.id)
        {
            inc.observe_1step(x, act, probs, None, None, r_val, self.tm.r_ema, true);
        }

        // 4. Re-sync after substrate step (handles eviction BEFORE crediting!)
        self.sync_heads_and_retention();

        // 5. Advance active contemporaneous trial OR probation ONLY when role matches & contiguous
        if let Some(mut tr) = self.tm.trial.take() {
            tr.cursor.note_fb_step();
            let in_cand = tr.cursor.in_cand_arm();
            let role_ok = match role {
                PolicyRole::TrialWarmStart {
                    cand_id,
                    in_cand_arm,
                } => {
                    tr.cursor.step_in_block == 0
                        && cand_id == tr.cand_id
                        && in_cand_arm == in_cand
                        && (tr.cursor.in_first_arm || is_contiguous)
                }
                PolicyRole::TrialControl {
                    cand_id,
                    in_cand_arm,
                    exec_unit,
                } => {
                    tr.cursor.step_in_block >= 1
                        && is_contiguous
                        && cand_id == tr.cand_id
                        && in_cand_arm == in_cand
                        && if in_cand {
                            exec_unit == Some(tr.cand_id)
                        } else {
                            exec_unit == tr.vs_inc_id
                        }
                }
                _ => false,
            };
            let mut keep_trial = true;
            if !role_ok {
                if role.is_verification() {
                    self.tm.misattributed_steps += 1;
                }
                let next_ord = self.draw_cand_first();
                tr.cursor.reset_partial(next_ord);
                if tr.cursor.timed_out(max_aborts) {
                    self.tm.aborted_trials_incomplete += 1;
                    if let Some(h) = self.tm.heads.iter_mut().find(|h| h.id == tr.cand_id) {
                        h.defer_incomplete(self.tm.fb_step, 256);
                    }
                    keep_trial = false;
                }
            } else {
                let next_ord = self.draw_cand_first();
                if let Some((cm, rm)) = tr.cursor.record_step(r_val, next_ord) {
                    tr.stats.push_pair(cm, rm);
                    let n = tr.stats.len();
                    let t_val = tr.stats.t_diff(var_floor_pair);
                    let mean_adv = tr.stats.mean_diff();
                    let crit =
                        cornish_fisher_t(self.tm.cfg.trial_z, (n.saturating_sub(1)).max(1) as f64);
                    let early_refute = if tr.vs_inc_id.is_some() {
                        (n >= 4 && t_val <= -0.5) || (n >= 7 && t_val <= 0.8)
                    } else {
                        (n >= 4 && t_val <= 0.5) || (n >= 7 && t_val <= 1.2)
                    };
                    let passed = n >= 6 && mean_adv > 0.0 && t_val >= crit;
                    if early_refute {
                        self.tm.trials_rejected += 1;
                        if let Some(h) = self.tm.heads.iter_mut().find(|h| h.id == tr.cand_id) {
                            h.mark_refuted(self.tm.fb_step, 1, 2_000);
                        }
                        keep_trial = false;
                    } else if passed {
                        self.tm.trials_accepted += 1;
                        let new_id = tr.cand_id;
                        let prev = self.tm.inc.replace(tr.cand_head.clone());
                        if self.tm.cfg.probation_pairs > 0 {
                            let pb_ord = self.draw_cand_first();
                            self.tm.probation = Some(ProbationAudit {
                                new_id,
                                prev_inc: prev,
                                stride: self.tm.cfg.probation_stride.max(16),
                                step_counter: 0,
                                measuring: false,
                                cursor: PairCursor::new(self.tm.cfg.block_len, pb_ord),
                                stats: PairedStats::new(),
                                target_pairs: self.tm.cfg.probation_pairs,
                            });
                        }
                        keep_trial = false;
                    } else if n >= tr.max_pairs {
                        self.tm.trials_rejected += 1;
                        if let Some(h) = self.tm.heads.iter_mut().find(|h| h.id == tr.cand_id) {
                            h.mark_refuted(self.tm.fb_step, 1, 1_500);
                        }
                        keep_trial = false;
                    }
                }
            }
            if keep_trial {
                self.tm.trial = Some(tr);
            }
        } else if let Some(mut pb) = self.tm.probation.take() {
            let mut keep_pb = true;
            if !pb.measuring {
                pb.step_counter += 1;
                if pb.step_counter >= pb.stride {
                    pb.step_counter = 0;
                    pb.measuring = true;
                    let next_ord = self.draw_cand_first();
                    pb.cursor.start_measurement(next_ord);
                }
            } else {
                pb.cursor.note_fb_step();
                let in_new = pb.cursor.in_cand_arm();
                let role_ok = match role {
                    PolicyRole::ProbationWarmStart { new_id, in_new_arm } => {
                        pb.cursor.step_in_block == 0
                            && new_id == pb.new_id
                            && in_new_arm == in_new
                            && (pb.cursor.in_first_arm || is_contiguous)
                    }
                    PolicyRole::ProbationControl {
                        new_id,
                        in_new_arm,
                        exec_unit,
                    } => {
                        pb.cursor.step_in_block >= 1
                            && is_contiguous
                            && new_id == pb.new_id
                            && in_new_arm == in_new
                            && if in_new {
                                exec_unit == Some(pb.new_id)
                            } else {
                                exec_unit == pb.prev_inc.as_ref().map(|p| p.id)
                            }
                    }
                    _ => false,
                };
                if !role_ok {
                    if role.is_verification() {
                        self.tm.misattributed_steps += 1;
                    }
                    let next_ord = self.draw_cand_first();
                    pb.cursor.reset_partial(next_ord);
                    if pb.cursor.timed_out(max_aborts) {
                        self.exit_probation_incomplete(pb);
                        self.sync_heads_and_retention();
                        self.tm.step += 1;
                        return;
                    }
                } else {
                    let next_ord = self.draw_cand_first();
                    if let Some((cm, rm)) = pb.cursor.record_step(r_val, next_ord) {
                        pb.stats.push_pair(cm, rm);
                        pb.measuring = false;
                        let n = pb.stats.len();
                        let t_val = pb.stats.t_diff(var_floor_pair);
                        let collapsed = if pb.prev_inc.is_some() {
                            n >= 4 && t_val <= -2.0
                        } else {
                            (n >= 4 && t_val <= 0.0) || (n >= pb.target_pairs && t_val <= 0.5)
                        };
                        if collapsed {
                            if let Some(bad) = self.tm.inc.take()
                                && let Some(h) = self.tm.heads.iter_mut().find(|h| h.id == bad.id)
                            {
                                h.mark_refuted(self.tm.fb_step, 2, 4_000);
                            }
                            self.tm.inc = pb.prev_inc.take();
                            self.tm.rollbacks += 1;
                            keep_pb = false;
                        } else if n >= pb.target_pairs {
                            keep_pb = false;
                        }
                    }
                }
            }
            if keep_pb {
                self.tm.probation = Some(pb);
            }
        } else if allow_takeover_search
            && self.tm.fb_step >= 600
            && self.tm.fb_step.is_multiple_of(128)
        {
            let inc_id = self.tm.inc.as_ref().map(|i| i.id);
            let mut best: Option<(usize, f64)> = None;
            for (idx, h) in self.tm.heads.iter().enumerate() {
                if Some(h.id) == inc_id || !h.is_cooled_down(self.tm.fb_step) {
                    continue;
                }
                if let Some(diff) = h.screen_passes(var_floor_1step, self.tm.cfg.screen_z)
                    && best.is_none_or(|b| diff > b.1)
                {
                    best = Some((idx, diff));
                }
            }
            if let Some((bidx, _)) = best {
                let cand = self.tm.heads[bidx].clone();
                match self.tm.cfg.verify_mode {
                    VerifyMode::OneStepOnly => {
                        self.tm.trials_started += 1;
                        self.tm.trials_accepted += 1;
                        self.tm.inc = Some(cand);
                    }
                    VerifyMode::FullTakeover => {
                        self.tm.trials_started += 1;
                        let init_ord = self.draw_cand_first();
                        self.tm.trial = Some(ActiveTrial {
                            cand_id: cand.id,
                            cand_head: cand,
                            vs_inc_id: inc_id,
                            max_pairs: self.tm.cfg.max_pairs.max(6),
                            cursor: PairCursor::new(self.tm.cfg.block_len, init_ord),
                            stats: PairedStats::new(),
                        });
                    }
                }
            }
        }

        // 6. Final retention sync after any state transitions (immediately grants/revokes protection!)
        self.sync_heads_and_retention();
        self.tm.step += 1;
    }
}
