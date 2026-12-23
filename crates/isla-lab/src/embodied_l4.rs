//! Canonical shared L4 embodied world (`train` + `F1..F6` futures), unified controllers
//! (`Raw`, `Cal`, `MpcH3`, `MpcH3PrefixReuse`), and exact external-membership ledger verification
//! for `isla-lab` development suites, Stage 13.10 credit audits, and future regressions.
//!
//! Historical frozen confirmatory suites (`s13_0..s13_9`) keep their original standalone code
//! strictly untouched for exact reproducibility.

use isla_core::{
    DormantMode, ExtMembershipCommit, ExtTransitionSource, ProbeOverrides, RolloutMode,
    TemplateSeedSource, UnifiedDynAgent, UnifiedDynConfig,
};

pub const L4_TRAIN_STEPS: usize = 16_384;
pub const L4_FUTURE_STEPS: usize = 4_096;

#[inline]
pub fn rng_u64(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

#[inline]
pub fn rng_f64(s: &mut u64) -> f64 {
    (rng_u64(s) >> 11) as f64 / ((1u64 << 53) as f64)
}

#[inline]
pub fn rng_sign(s: &mut u64) -> f64 {
    if (rng_u64(s) & 1) == 0 { -1.0 } else { 1.0 }
}

/// Canonical Stage 13.9 L4 agent configuration (`6` obs, `2` actions, full substrate).
pub fn make_l4_agent_config(
    seed: u64,
    disable_incumbent_calibration: bool,
    double_contract_eps: bool,
) -> UnifiedDynConfig {
    let mut cfg = UnifiedDynConfig::new(6, 2, seed);
    cfg.substeps = 2;
    cfg.max_units = 32;
    cfg.max_active_units = 6;
    cfg.predict_obs = true;
    cfg.enable_adaptive_rls = true;
    cfg.enable_adaptive_alpha = true;
    cfg.enable_directional_forgetting = true;
    cfg.enable_latent_discovery = true;
    cfg.dormant_mode = DormantMode::MetaLearned;
    cfg.disable_incumbent_calibration = disable_incumbent_calibration;
    cfg.enable_org_shadow = true;
    cfg.observe_outcome = true;
    cfg.probes = ProbeOverrides {
        double_contract_eps,
        ..ProbeOverrides::default()
    };
    cfg
}

/// Action-selection layer evaluated over an identical `UnifiedDynAgent` state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControllerKind {
    /// Greedy 1-step raw reward readout (`query_reward(0)` vs `query_reward(1)`), `eps = 0.15`.
    Raw,
    /// Greedy 1-step calibrated readout (`query_q_values()` incl. whole-org gamma + dormant), `eps = 0.15`.
    Cal,
    /// Full 3-step `RolloutMode::Auto` MPC (`8` sequences, `24` rollout advances), `eps = 0.15`.
    MpcH3,
    /// Exact prefix-reusing 3-step `RolloutMode::Auto` MPC for `gamma == 0.0` (`8` rollout advances).
    MpcH3PrefixReuse,
}

fn eps_policy_2(score0: f64, score1: f64, prng: &mut u64) -> (usize, [f64; 2]) {
    if (score0 - score1).abs() <= 1e-12 || !score0.is_finite() || !score1.is_finite() {
        ((rng_u64(prng) & 1) as usize, [0.5, 0.5])
    } else if score1 > score0 {
        let p = [0.075, 0.925];
        (usize::from(rng_f64(prng) >= p[0]), p)
    } else {
        let p = [0.925, 0.075];
        (usize::from(rng_f64(prng) >= p[0]), p)
    }
}

/// Compute exact 2-action scores `[best_a0_0, best_a0_1]` for any `ControllerKind`.
pub fn controller_scores(ag: &UnifiedDynAgent, ctrl: ControllerKind) -> [f64; 2] {
    match ctrl {
        ControllerKind::Raw => [ag.query_reward(0), ag.query_reward(1)],
        ControllerKind::Cal => {
            let q = ag.query_q_values();
            [q[0], q[1]]
        }
        ControllerKind::MpcH3 => {
            let mut best = [f64::NEG_INFINITY; 2];
            for a0 in 0..2 {
                for a1 in 0..2 {
                    for a2 in 0..2 {
                        let mut rv = ag.start_rollout_mode(RolloutMode::Auto);
                        let mut val = 0.0;
                        for &ak in &[a0, a1, a2] {
                            val += rv.step(ak).pred_reward;
                        }
                        if val.is_finite() && val > best[a0] {
                            best[a0] = val;
                        }
                    }
                }
            }
            best
        }
        ControllerKind::MpcH3PrefixReuse => {
            let mut best = [f64::NEG_INFINITY; 2];
            for a0 in 0..2 {
                for a1 in 0..2 {
                    let mut rv = ag.start_rollout_mode(RolloutMode::Auto);
                    let r0 = rv.step(a0).pred_reward;
                    let r1 = rv.step(a1).pred_reward;
                    // For `gamma == 0.0`, `rv.query_q_values()[a2]` is bit-identical to `rv.step(a2).pred_reward`.
                    let q2 = rv.query_q_values();
                    for &r2 in q2.iter().take(2) {
                        let val = r0 + r1 + r2;
                        if val.is_finite() && val > best[a0] {
                            best[a0] = val;
                        }
                    }
                }
            }
            best
        }
    }
}

/// Sample executed action and exact behavior policy probability `[p0, p1]` (`eps = 0.15`).
pub fn select_action(
    ag: &UnifiedDynAgent,
    ctrl: ControllerKind,
    prng: &mut u64,
) -> (usize, [f64; 2]) {
    let [s0, s1] = controller_scores(ag, ctrl);
    eps_policy_2(s0, s1, prng)
}

/// Canonical 5 future worlds evaluated from trained L4 checkpoints (`F5` first-frame aligned).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum L4Future {
    F1ShiftInert = 0,
    F2TrapStorm = 1,
    F3PureNoise = 2,
    F5Boot4Way = 3,
    F6ChanShift = 4,
}

impl L4Future {
    pub const ALL: [Self; 5] = [
        Self::F1ShiftInert,
        Self::F2TrapStorm,
        Self::F3PureNoise,
        Self::F5Boot4Way,
        Self::F6ChanShift,
    ];

    pub const fn fid(self) -> usize {
        self as usize
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F1ShiftInert => "F1:ShiftInert",
            Self::F2TrapStorm => "F2:Trap+Storm",
            Self::F3PureNoise => "F3:PureNoise",
            Self::F5Boot4Way => "F5:Boot4Way",
            Self::F6ChanShift => "F6:ChanShift",
        }
    }
}

/// Cloneable canonical L4 training environment (exact `R139-6` dynamics & RNG streams).
#[derive(Clone, Debug)]
pub struct L4TrainEnv {
    p: f64,
    v: f64,
    br: u64,
    er: u64,
    obs: [f64; 6],
    t: usize,
}

impl L4TrainEnv {
    pub fn new(seed: u64) -> Self {
        let br = seed * 99991 + 131;
        let mut er = seed.wrapping_mul(6364136223846793005).wrapping_add(4053);
        let obs = [
            0.0,
            0.0,
            rng_sign(&mut er),
            rng_sign(&mut er),
            rng_sign(&mut er),
            rng_sign(&mut er),
        ];
        Self {
            p: 0.0,
            v: 0.0,
            br,
            er,
            obs,
            t: 0,
        }
    }

    pub fn initial_policy_rng(seed: u64) -> u64 {
        seed * 31337 + 407
    }

    pub fn obs(&self) -> &[f64; 6] {
        &self.obs
    }

    pub fn step(&mut self, act: usize) -> ([f64; 6], f64) {
        let u = if act == 1 { 1.0 } else { -1.0 };
        let goal = if (12288..14336).contains(&self.t) {
            -0.40
        } else {
            0.40
        };
        let kick = if rng_f64(&mut self.br) < 1.0 / 32.0 {
            0.25 * rng_sign(&mut self.br)
        } else {
            0.0
        };
        self.v = (0.85 * self.v + 0.12 * u + kick).clamp(-1.0, 1.0);
        self.p = (0.88 * self.p + 0.12 * self.v + 0.04 * (2.0 * rng_f64(&mut self.br) - 1.0))
            .clamp(-1.0, 1.0);
        let rt = (1.0 - 2.0 * (self.p - goal).powi(2)).clamp(0.0, 1.0);
        let r = match self.t {
            0..3072 | 12288..14336 => rt,
            3072..7168 | 14336.. => 0.5 + 0.5 * u * (self.obs[2] * self.obs[3]),
            _ => 0.5 + 0.5 * u * (self.obs[2] * self.obs[3] * self.obs[4]),
        };
        self.obs = [
            self.p,
            self.v,
            rng_sign(&mut self.er),
            rng_sign(&mut self.er),
            rng_sign(&mut self.er),
            rng_sign(&mut self.er),
        ];
        self.t += 1;
        (self.obs, r)
    }
}

/// Cloneable canonical L4 future environment (exact `R139-6` dynamics, `F5` first-frame aligned).
#[derive(Clone, Debug)]
pub struct L4FutureEnv {
    future: L4Future,
    bp: f64,
    bv: f64,
    br: u64,
    fe: u64,
    obs: [f64; 6],
    t: usize,
}

impl L4FutureEnv {
    pub fn new(seed: u64, future: L4Future) -> Self {
        let fid = future.fid() as u64;
        let br = seed * 73856093 + fid * 19349663 + 101;
        let mut fe = seed * 83492791 + fid * 2971215073 + 313;
        let obs = [
            0.0,
            0.0,
            rng_sign(&mut fe),
            rng_sign(&mut fe),
            rng_sign(&mut fe),
            rng_sign(&mut fe),
        ];
        Self {
            future,
            bp: 0.0,
            bv: 0.0,
            br,
            fe,
            obs,
            t: 0,
        }
    }

    pub fn initial_policy_rng(seed: u64, future: L4Future) -> u64 {
        let fid = future.fid() as u64;
        seed * 49979687 + fid * 15485863 + 577
    }

    pub fn obs(&self) -> &[f64; 6] {
        &self.obs
    }

    /// Align first observation frame when entering `F5:Boot4Way` (canonical Stage 13.9 contract).
    pub fn align_agent_entry(&self, ag: &mut UnifiedDynAgent) {
        if self.future == L4Future::F5Boot4Way {
            ag.step_observe(&self.obs, None);
        }
    }

    pub fn step(&mut self, act: usize) -> ([f64; 6], f64) {
        let u = if act == 1 { 1.0 } else { -1.0 };
        let (no, r) = match self.future {
            L4Future::F1ShiftInert => {
                let g = if self.t < 2048 { 0.45 } else { -0.45 };
                let kick = if rng_f64(&mut self.br) < 1.0 / 32.0 {
                    0.25 * rng_sign(&mut self.br)
                } else {
                    0.0
                };
                self.bv = (0.90 * self.bv - 0.12 * u + kick).clamp(-1.0, 1.0);
                self.bp =
                    (0.88 * self.bp + 0.12 * self.bv + 0.04 * (2.0 * rng_f64(&mut self.br) - 1.0))
                        .clamp(-1.0, 1.0);
                let r = (1.0 - 2.0 * (self.bp - g).powi(2)).clamp(0.0, 1.0);
                (
                    [
                        (self.bp - 0.22).clamp(-1.0, 1.0),
                        self.bv,
                        rng_sign(&mut self.fe),
                        rng_sign(&mut self.fe),
                        rng_sign(&mut self.fe),
                        rng_sign(&mut self.fe),
                    ],
                    r,
                )
            }
            L4Future::F2TrapStorm => {
                let (nu, kp, ka) = if (2048..2432).contains(&self.t) {
                    (0.14, 0.30, 0.45)
                } else {
                    (0.02, 0.0, 0.0)
                };
                let kick = if kp > 0.0 && rng_f64(&mut self.br) < kp {
                    ka * rng_sign(&mut self.br)
                } else {
                    0.0
                };
                self.bv = (0.85 * self.bv - 0.12 * u + kick).clamp(-1.0, 1.0);
                self.bp =
                    (0.88 * self.bp + 0.12 * self.bv + nu * (2.0 * rng_f64(&mut self.br) - 1.0))
                        .clamp(-1.0, 1.0);
                let r = (1.0 - 2.0 * (self.bp + 0.40).powi(2)).clamp(0.0, 1.0);
                (
                    [
                        self.bp,
                        self.bv,
                        rng_sign(&mut self.fe),
                        rng_sign(&mut self.fe),
                        rng_sign(&mut self.fe),
                        rng_sign(&mut self.fe),
                    ],
                    r,
                )
            }
            L4Future::F3PureNoise => {
                let no = [
                    2.0 * rng_f64(&mut self.fe) - 1.0,
                    2.0 * rng_f64(&mut self.fe) - 1.0,
                    rng_sign(&mut self.fe),
                    rng_sign(&mut self.fe),
                    rng_sign(&mut self.fe),
                    rng_sign(&mut self.fe),
                ];
                let r = f64::from((rng_u64(&mut self.fe) & 1) as u32);
                (no, r)
            }
            L4Future::F5Boot4Way => {
                let kick = if rng_f64(&mut self.br) < 1.0 / 32.0 {
                    0.25 * rng_sign(&mut self.br)
                } else {
                    0.0
                };
                self.bv = (0.85 * self.bv + 0.12 * u + kick).clamp(-1.0, 1.0);
                self.bp =
                    (0.88 * self.bp + 0.12 * self.bv + 0.04 * (2.0 * rng_f64(&mut self.br) - 1.0))
                        .clamp(-1.0, 1.0);
                let r = 0.5 + 0.5 * u * (self.obs[2] * self.obs[3] * self.obs[4] * self.obs[5]);
                (
                    [
                        self.bp,
                        self.bv,
                        rng_sign(&mut self.fe),
                        rng_sign(&mut self.fe),
                        rng_sign(&mut self.fe),
                        rng_sign(&mut self.fe),
                    ],
                    r,
                )
            }
            L4Future::F6ChanShift => {
                let kick = if rng_f64(&mut self.br) < 1.0 / 32.0 {
                    0.25 * rng_sign(&mut self.br)
                } else {
                    0.0
                };
                self.bv = (0.85 * self.bv + 0.12 * u + kick).clamp(-1.0, 1.0);
                self.bp =
                    (0.88 * self.bp + 0.12 * self.bv + 0.04 * (2.0 * rng_f64(&mut self.br) - 1.0))
                        .clamp(-1.0, 1.0);
                let r = (1.0 - 2.0 * (self.bp - 0.40).powi(2)).clamp(0.0, 1.0);
                (
                    [
                        rng_sign(&mut self.fe),
                        rng_sign(&mut self.fe),
                        rng_sign(&mut self.fe),
                        self.bp,
                        self.bv,
                        rng_sign(&mut self.fe),
                    ],
                    r,
                )
            }
        };
        self.obs = no;
        self.t += 1;
        (self.obs, r)
    }
}

/// Cumulative external-membership ledger integrity counters across a trajectory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExtLedgerStats {
    pub unattributed_adds: u64,
    pub unattributed_drops: u64,
    pub duplicate_entries: u64,
    pub free_slot_adds: u64,
    pub org_shadow_adds: u64,
    pub org_shadow_drops: u64,
    pub cone_evict_drops: u64,
    pub seed_installed: u64,
    pub seed_trial_fallback: u64,
    pub seed_existing: u64,
    pub seed_zero: u64,
}

impl ExtLedgerStats {
    pub fn record_step(
        &mut self,
        prev_ext: &[u64],
        cur_ext: &[u64],
        commits: &[ExtMembershipCommit],
    ) {
        let mut sim = prev_ext.to_vec();
        for c in commits {
            let mut seen_a = Vec::new();
            for &id in &c.added {
                if seen_a.contains(&id) || sim.contains(&id) {
                    self.duplicate_entries += 1;
                } else {
                    seen_a.push(id);
                    sim.push(id);
                }
            }
            let mut seen_d = Vec::new();
            for &id in &c.dropped {
                if seen_d.contains(&id) {
                    self.duplicate_entries += 1;
                } else if let Some(pos) = sim.iter().position(|&x| x == id) {
                    seen_d.push(id);
                    sim.remove(pos);
                } else {
                    self.duplicate_entries += 1;
                }
            }
            match c.source {
                ExtTransitionSource::FreeSlotJoin => self.free_slot_adds += c.added.len() as u64,
                ExtTransitionSource::OrgShadow(_) => {
                    self.org_shadow_adds += c.added.len() as u64;
                    self.org_shadow_drops += c.dropped.len() as u64;
                }
                ExtTransitionSource::ConeEviction => {
                    self.cone_evict_drops += c.dropped.len() as u64;
                }
                ExtTransitionSource::FixedSeedInit => {}
            }
            for &(_, src) in &c.template_seeds {
                match src {
                    TemplateSeedSource::InstalledReadout => self.seed_installed += 1,
                    TemplateSeedSource::TrialFallback => self.seed_trial_fallback += 1,
                    TemplateSeedSource::ExistingConsolidated => self.seed_existing += 1,
                    TemplateSeedSource::ZeroUnseeded => self.seed_zero += 1,
                }
            }
        }
        for &id in cur_ext {
            if !sim.contains(&id) {
                self.unattributed_adds += 1;
            }
        }
        for &id in &sim {
            if !cur_ext.contains(&id) {
                self.unattributed_drops += 1;
            }
        }
    }

    pub fn merge(&mut self, other: &Self) {
        self.unattributed_adds += other.unattributed_adds;
        self.unattributed_drops += other.unattributed_drops;
        self.duplicate_entries += other.duplicate_entries;
        self.free_slot_adds += other.free_slot_adds;
        self.org_shadow_adds += other.org_shadow_adds;
        self.org_shadow_drops += other.org_shadow_drops;
        self.cone_evict_drops += other.cone_evict_drops;
        self.seed_installed += other.seed_installed;
        self.seed_trial_fallback += other.seed_trial_fallback;
        self.seed_existing += other.seed_existing;
        self.seed_zero += other.seed_zero;
    }
}

pub fn ext_active_ids(ag: &UnifiedDynAgent) -> Vec<u64> {
    ag.units()
        .into_iter()
        .filter(|u| u.ext_grounded)
        .map(|u| u.id)
        .collect()
}

/// Summary metrics for a canonical L4 future trajectory.
#[derive(Clone, Copy, Debug)]
pub struct L4FutureResult {
    pub full_return: f64,
    pub late_return: f64,
    pub active_frac: f64,
    pub end_active: usize,
    pub ledger: ExtLedgerStats,
    pub conservation_err: f64,
}

/// Train a canonical L4 agent checkpoint for `steps` (standard: `L4_TRAIN_STEPS = 16_384`).
pub fn train_l4(
    seed: u64,
    disable_incumbent_calibration: bool,
    double_contract_eps: bool,
    ctrl: ControllerKind,
    steps: usize,
) -> (UnifiedDynAgent, ExtLedgerStats) {
    let mut ag = UnifiedDynAgent::new(make_l4_agent_config(
        seed,
        disable_incumbent_calibration,
        double_contract_eps,
    ));
    let mut env = L4TrainEnv::new(seed);
    let mut pr = L4TrainEnv::initial_policy_rng(seed);
    ag.step_observe(env.obs(), None);
    let mut prev_ext = ext_active_ids(&ag);
    let mut ledger = ExtLedgerStats::default();
    for _ in 0..steps {
        let (act, probs) = select_action(&ag, ctrl, &mut pr);
        let (obs, r) = env.step(act);
        ag.step_transition_with_policy(act, Some(&probs), r, &obs, false, true);
        let cur_ext = ext_active_ids(&ag);
        let st = ag.stats();
        ledger.record_step(&prev_ext, &cur_ext, &st.step_ext_transitions);
        prev_ext = cur_ext;
    }
    (ag, ledger)
}

/// Run a canonical L4 future fork from `ckpt` for `steps` (standard: `L4_FUTURE_STEPS = 4_096`).
pub fn run_l4_future(
    ckpt: &UnifiedDynAgent,
    seed: u64,
    future: L4Future,
    ctrl: ControllerKind,
    steps: usize,
) -> (UnifiedDynAgent, L4FutureResult) {
    let mut ag = ckpt.clone();
    let mut env = L4FutureEnv::new(seed, future);
    let mut pr = L4FutureEnv::initial_policy_rng(seed, future);
    env.align_agent_entry(&mut ag);
    let mut prev_ext = ext_active_ids(&ag);
    let mut ledger = ExtLedgerStats::default();
    let mut sr = 0.0;
    let mut sr_late = 0.0;
    let mut act_s = 0usize;
    let late_start = steps.saturating_sub(1_024);
    for t in 0..steps {
        let (act, probs) = select_action(&ag, ctrl, &mut pr);
        if ag.stats().active_unit_count > 0 {
            act_s += 1;
        }
        let (obs, r) = env.step(act);
        ag.step_transition_with_policy(act, Some(&probs), r, &obs, false, true);
        let cur_ext = ext_active_ids(&ag);
        let st = ag.stats();
        ledger.record_step(&prev_ext, &cur_ext, &st.step_ext_transitions);
        prev_ext = cur_ext;
        sr += r;
        if t >= late_start {
            sr_late += r;
        }
    }
    let st_end = ag.stats();
    let denom = steps.max(1) as f64;
    let late_denom = (steps - late_start).max(1) as f64;
    let res = L4FutureResult {
        full_return: sr / denom,
        late_return: sr_late / late_denom,
        active_frac: (act_s as f64) / denom,
        end_active: st_end.active_unit_count,
        ledger,
        conservation_err: ag.conservation_error(),
    };
    (ag, res)
}
