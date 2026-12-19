//! Stage 12 minimal unified dynamical substrate:
//! - Single universal bounded gated bilinear unit (`x_i in [-1, 1]`)
//! - Decoupled behavioral authority (`authorized` core with local online `SmallRls`
//!   separated into immediate reward `R_hat`, shared state value `V_state`, and
//!   action-caused excess continuation value `U_hat`) vs structural vitality (`E_i`
//!   in a bounded neutral/trial reservoir)
//! - Strictly prospective leave-one-unit-out counterfactual credit (for authorized units)
//!   and bias-cancelled Welford t-statistic residual probes (for trial units), with
//!   organism-level conservation and cycle-safe upstream trophic energy flow
//! - Slow local 1-edit mutation and energy-based recycling (zero brute-force enumeration,
//!   zero backpropagation, zero domain labels, zero hardcoded cognitive slots).

use serde::{Deserialize, Serialize};

pub mod takeover;
pub mod unified;
mod unified_nom;
mod unified_stats;
pub use takeover::{
    HandoffMode, PolicyRole, TakeoverConfig, TakeoverController, TakeoverStats, VerifyMode,
};
pub use unified::{UnifiedDynAgent, UnifiedDynConfig, UnifiedDynStats, UnifiedUnitInfo};

const ALPHAS: [f64; 4] = [1.0, 0.5, 0.25, 0.125];
const CORE_RIDGE: f64 = 0.04;
const PROBE_RIDGE: f64 = 0.08;
const RLS_LAMBDA: f64 = 0.9992;
const PROBE_LAMBDA: f64 = 0.9985;
const RLS_MAX_DIAG: f64 = 500.0;

#[inline]
fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = 0x9e37_79b9_7f4a_7c15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[inline]
fn next_f64(state: &mut u64) -> f64 {
    ((next_u64(state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn next_usize(state: &mut u64, bound: usize) -> usize {
    if bound <= 1 {
        0
    } else {
        (next_u64(state) as usize) % bound
    }
}

/// Compact online Recursive Least Squares head (Sherman-Morrison rank-1 update, zero backprop).
#[derive(Clone, Debug, Serialize, Deserialize)]
struct SmallRls {
    dim: usize,
    ridge: f64,
    w: Vec<f64>,
    p: Vec<f64>,
    n: u64,
}

impl SmallRls {
    fn new(dim: usize, ridge: f64) -> Self {
        let mut p = vec![0.0; dim * dim];
        let diag = 1.0 / ridge;
        for i in 0..dim {
            p[i * dim + i] = diag;
        }
        Self {
            dim,
            ridge,
            w: vec![0.0; dim],
            p,
            n: 0,
        }
    }

    fn rebuild_preserving(&self, old_keys: &[FeatKey], new_keys: &[FeatKey]) -> Self {
        let mut next = Self::new(new_keys.len(), self.ridge);
        if !self.w.is_empty() && !next.w.is_empty() {
            next.w[0] = self.w[0];
        }
        for (ni, nk) in new_keys.iter().enumerate().skip(1) {
            if let Some(oi) = old_keys.iter().position(|ok| ok == nk) {
                next.w[ni] = self.w[oi];
                next.p[ni * next.dim + ni] =
                    (1.0 / self.ridge).min(self.p[oi * self.dim + oi] * 4.0);
            }
        }
        next.n = self.n;
        next
    }

    #[inline]
    fn predict(&self, x: &[f64]) -> f64 {
        let mut s = 0.0;
        for (wi, &xi) in self.w.iter().zip(x.iter()) {
            s += wi * xi;
        }
        s
    }

    #[inline]
    fn weight(&self, idx: usize) -> f64 {
        self.w[idx]
    }

    #[inline]
    fn weights(&self) -> &[f64] {
        &self.w
    }

    #[inline]
    fn samples(&self) -> u64 {
        self.n
    }

    fn update(&mut self, x: &[f64], target: f64, lambda: f64) {
        let d = self.dim;
        if d == 0 || x.len() != d {
            return;
        }
        let mut px = vec![0.0; d];
        for i in 0..d {
            let row = i * d;
            let mut sum = 0.0;
            for j in 0..d {
                sum += self.p[row + j] * x[j];
            }
            px[i] = sum;
        }
        let mut xpx = 0.0;
        for i in 0..d {
            xpx += x[i] * px[i];
        }
        let denom = lambda + xpx;
        if denom <= 1e-12 || !denom.is_finite() {
            return;
        }
        let err = target - self.predict(x);
        let inv_denom = 1.0 / denom;
        for i in 0..d {
            self.w[i] = (self.w[i] + px[i] * inv_denom * err).clamp(-15.0, 15.0);
        }
        let inv_lam = 1.0 / lambda;
        for i in 0..d {
            let row = i * d;
            let pxi = px[i] * inv_denom;
            for j in i..d {
                let v = (self.p[row + j] - pxi * px[j]) * inv_lam;
                self.p[row + j] = v;
                self.p[j * d + i] = v;
            }
        }
        let mut max_diag = 0.0f64;
        for i in 0..d {
            let diag = self.p[i * d + i];
            if diag > max_diag {
                max_diag = diag;
            }
        }
        if max_diag > RLS_MAX_DIAG {
            let s = RLS_MAX_DIAG / max_diag;
            for v in &mut self.p {
                *v *= s;
            }
        }
        self.n += 1;
    }
}

/// Anonymous signal source feeding any of a unit's three ports `(j, k, l)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Src {
    ConstOne,
    Obs(usize),
    Act(usize),
    Unit(u64),
    /// Payoff of the last executed action, available only on the following tick.
    Outcome,
}

/// Signed port reference (allows negation on any port).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SignedSrc {
    pub src: Src,
    pub neg: bool,
}

impl SignedSrc {
    pub const ONE: Self = Self {
        src: Src::ConstOne,
        neg: false,
    };

    pub const fn new(src: Src, neg: bool) -> Self {
        Self { src, neg }
    }
}

/// Canonical feature key indexed strictly by stable `UnitId` (never raw vector index).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FeatKey {
    Bias,
    Lin(u64),
    Prod(u64, u64),
}

impl FeatKey {
    #[inline]
    fn uses_unit(self, id: u64) -> bool {
        match self {
            FeatKey::Bias => false,
            FeatKey::Lin(a) => a == id,
            FeatKey::Prod(a, b) => a == id || b == id,
        }
    }
}

/// Configuration for the minimal unified dynamical agent.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DynConfig {
    pub obs_dim: usize,
    pub act_dim: usize,
    pub seed: u64,
    pub max_units: usize,
    pub max_auth_units: usize,
    pub gamma: f64,
    pub surplus_ema: f64,
    pub surplus_deadzone: f64,
    pub promote_min_gain: f64,
    pub promote_t_stat: f64,
    pub promote_eval_samples: u64,
    pub energy_decay: f64,
    pub maint_cost: f64,
    pub init_energy: f64,
    pub trophic_share: f64,
    pub mutate_interval: u64,
    pub grace_steps: u64,
    pub enable_gating: bool,
    pub enable_trophic_credit: bool,
    pub shuffle_trophic_recipient: bool,
    pub enable_evolution: bool,
    /// Expose the received scalar to mutation as one extra source, clipped like an observation.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub observe_outcome: bool,
}

impl DynConfig {
    pub fn new(obs_dim: usize, act_dim: usize, seed: u64) -> Self {
        Self {
            obs_dim,
            act_dim,
            seed,
            max_units: 16,
            max_auth_units: 4,
            gamma: 0.80,
            surplus_ema: 0.015,
            surplus_deadzone: 0.002,
            promote_min_gain: 0.001,
            promote_t_stat: 3.3,
            promote_eval_samples: 6, // minimum prospective time-separated blocks (each >= 6 residual steps & >= 32 ticks)
            energy_decay: 0.002,
            maint_cost: 0.0008,
            init_energy: 0.45,
            trophic_share: 0.45,
            mutate_interval: 28,
            grace_steps: 320,
            enable_gating: true,
            enable_trophic_credit: true,
            shuffle_trophic_recipient: false,
            enable_evolution: true,
            observe_outcome: false,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct TrialProbe {
    partner_ids: Vec<u64>,
    bias_rls: Vec<SmallRls>,
    rls: Vec<SmallRls>,
    samples: u64,
    eval_n: u64, // number of completed time-separated blocks
    block_sum: f64,
    block_cnt: u64,
    block_ticks: u64,
    gain_mean: f64,
    gain_m2: f64,
    best_partner: Option<u64>,
    partner_score: Vec<f64>,
}

impl TrialProbe {
    fn new(act_dim: usize, partner_ids: Vec<u64>) -> Self {
        let dim = 3 + partner_ids.len(); // [1, x_i, x_i^2, x_i * x_p...]
        Self {
            bias_rls: (0..act_dim)
                .map(|_| SmallRls::new(1, PROBE_RIDGE))
                .collect(),
            rls: (0..act_dim)
                .map(|_| SmallRls::new(dim, PROBE_RIDGE))
                .collect(),
            partner_score: vec![0.0; partner_ids.len()],
            partner_ids,
            samples: 0,
            eval_n: 0,
            block_sum: 0.0,
            block_cnt: 0,
            block_ticks: 0,
            gain_mean: 0.0,
            gain_m2: 0.0,
            best_partner: None,
        }
    }

    fn t_stat(&self) -> f64 {
        if self.eval_n < 2 {
            return 0.0;
        }
        let var = (self.gain_m2 / ((self.eval_n - 1) as f64)).max(0.0);
        let se = (var / (self.eval_n as f64)).sqrt();
        if se <= 1e-12 {
            if self.gain_mean > 1e-6 { 10.0 } else { 0.0 }
        } else {
            self.gain_mean / se
        }
    }

    fn raw_features(&self, x_i: f64, states: &[(u64, f64)]) -> Vec<f64> {
        let mut f = Vec::with_capacity(3 + self.partner_ids.len());
        f.push(1.0);
        f.push(x_i);
        f.push(x_i * x_i);
        for &pid in &self.partner_ids {
            f.push(x_i * lookup_state(states, pid));
        }
        f
    }

    fn step_prospective(
        &mut self,
        act: usize,
        x_i: f64,
        states: &[(u64, f64)],
        err_live: f64,
    ) -> f64 {
        let f = self.raw_features(x_i, states);
        let pred_bias = self.bias_rls[act].predict(&[1.0]);
        let pred_full = self.rls[act].predict(&f);
        let err_b = err_live - pred_bias;
        let err_f = err_live - pred_full;
        // Matched bias-only cancellation: pure mean-tracking gives gain == 0.
        let gain = err_b * err_b - err_f * err_f;

        let mut best_p = None;
        let mut best_v = 0.0f64;
        for (pi, &pid) in self.partner_ids.iter().enumerate() {
            let contrib = (self.rls[act].weight(3 + pi) * f[3 + pi]).abs();
            self.partner_score[pi] = 0.98 * self.partner_score[pi] + 0.02 * contrib;
            if self.partner_score[pi] > best_v {
                best_v = self.partner_score[pi];
                best_p = Some(pid);
            }
        }
        let own_v = (self.rls[act].weight(1) * f[1]).abs() + (self.rls[act].weight(2) * f[2]).abs();
        self.best_partner = if best_v > 0.75 * own_v && best_v > 0.02 {
            best_p
        } else {
            None
        };

        // Time-and-count blocked Welford stats (prevents single-regime autocorrelation inflation).
        self.block_ticks += 1;
        if self.rls[act].samples() >= 12 && err_b * err_b > 1e-4 {
            self.block_sum += gain;
            self.block_cnt += 1;
            if self.block_cnt >= 6 && self.block_ticks >= 32 {
                let bmean = self.block_sum / (self.block_cnt as f64);
                self.eval_n += 1;
                let d = bmean - self.gain_mean;
                self.gain_mean += d / (self.eval_n as f64);
                let d2 = bmean - self.gain_mean;
                self.gain_m2 += d * d2;
                self.block_sum = 0.0;
                self.block_cnt = 0;
                self.block_ticks = 0;
            }
        }

        self.samples += 1;
        self.bias_rls[act].update(&[1.0], err_live, PROBE_LAMBDA);
        self.rls[act].update(&f, err_live, PROBE_LAMBDA);
        gain
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct UnitSpec {
    id: u64,
    j: SignedSrc,
    k: SignedSrc,
    l: SignedSrc,
    alpha: f64,
    authorized: bool,
    energy: f64,
    pass_buf: f64,
    surplus_ema: f64,
    direct_gain_total: f64,
    trophic_in_total: f64,
    age: u64,
    auth_age: u64,
    x_mean: f64,
    x_var: f64,
    probe: TrialProbe,
}

impl UnitSpec {
    fn canonical_key(&self) -> (SignedSrc, SignedSrc, SignedSrc, u64) {
        canonical_tuple(self.j, self.k, self.l, self.alpha)
    }

    fn distinct_unit_parents(&self, units: &[UnitSpec]) -> Vec<u64> {
        let mut out = Vec::new();
        for s in [self.j.src, self.k.src, self.l.src] {
            if let Src::Unit(pid) = s
                && pid != self.id
                && units.iter().any(|u| u.id == pid)
                && !out.contains(&pid)
            {
                out.push(pid);
            }
        }
        out
    }
}

/// Public read-only snapshot of a living unit.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UnitInfo {
    pub id: u64,
    pub j: SignedSrc,
    pub k: SignedSrc,
    pub l: SignedSrc,
    pub alpha: f64,
    pub authorized: bool,
    pub state: f64,
    pub energy: f64,
    pub surplus_ema: f64,
    pub probe_gain_mean: f64,
    pub probe_t_stat: f64,
    pub direct_gain_total: f64,
    pub trophic_in_total: f64,
    pub age: u64,
}

/// Public read-only summary statistics.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DynStats {
    pub step: u64,
    pub unit_count: usize,
    pub auth_unit_count: usize,
    pub gated_unit_count: usize,
    pub ext_surplus_ema: f64,
    pub ext_injected_total: f64,
    pub energy_gained_total: f64,
    pub pass_buf_total: f64,
    pub evicted_pass_buf_total: f64,
    pub max_unit_energy: f64,
    pub mutations_total: u64,
    pub promotions_total: u64,
    pub evictions_total: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct DynModel {
    cfg: DynConfig,
    units: Vec<UnitSpec>,
    auth_ids: Vec<u64>,
    core_keys: Vec<FeatKey>,
    core_feat_mean: Vec<f64>,
    core_feat_n: Vec<u64>,
    r_core: Vec<SmallRls>,
    u_core: Vec<SmallRls>,
    v_state: SmallRls,
    base_r: Vec<f64>,
    act_n: Vec<u64>,
    next_unit_id: u64,
    step: u64,
    ext_surplus_ema: f64,
    ext_injected_total: f64,
    energy_gained_total: f64,
    evicted_pass_buf_total: f64,
    mutations_total: u64,
    promotions_total: u64,
    evictions_total: u64,
    rng: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct DynRuntime {
    states: Vec<(u64, f64)>,
    last_gates: Vec<(u64, f64)>,
    prev_obs: Vec<f64>,
    prev_act: Option<usize>,
}

/// Minimal unified dynamical learner.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DynAgent {
    model: DynModel,
    rt: DynRuntime,
}

impl DynAgent {
    pub fn new(cfg: DynConfig) -> Self {
        let act_dim = cfg.act_dim;
        let obs_dim = cfg.obs_dim;
        let rng = cfg.seed ^ 0x517c_c1b7_2722_0a95;
        let core_keys = vec![FeatKey::Bias];
        Self {
            model: DynModel {
                cfg,
                units: Vec::new(),
                auth_ids: Vec::new(),
                core_keys,
                core_feat_mean: vec![0.0],
                core_feat_n: vec![0],
                r_core: (0..act_dim).map(|_| SmallRls::new(1, CORE_RIDGE)).collect(),
                u_core: (0..act_dim)
                    .map(|_| SmallRls::new(1, PROBE_RIDGE))
                    .collect(),
                v_state: SmallRls::new(1, PROBE_RIDGE),
                base_r: vec![0.0; act_dim],
                act_n: vec![0; act_dim],
                next_unit_id: 1,
                step: 0,
                ext_surplus_ema: 0.0,
                ext_injected_total: 0.0,
                energy_gained_total: 0.0,
                evicted_pass_buf_total: 0.0,
                mutations_total: 0,
                promotions_total: 0,
                evictions_total: 0,
                rng,
            },
            rt: DynRuntime {
                states: Vec::new(),
                last_gates: Vec::new(),
                prev_obs: vec![0.0; obs_dim],
                prev_act: None,
            },
        }
    }

    pub fn config(&self) -> &DynConfig {
        &self.model.cfg
    }

    /// Serialize persistent learned model only (excludes transient runtime state).
    pub fn model_bytes(&self) -> Result<Vec<u8>, String> {
        crate::save_bytes(&self.model)
    }

    /// Reset transient runtime state (`x_i = 0.0`, `prev_act = None`) without touching model.
    pub fn reset_episode(&mut self) {
        for (_, v) in &mut self.rt.states {
            *v = 0.0;
        }
        self.rt.last_gates.clear();
        for v in &mut self.rt.prev_obs {
            *v = 0.0;
        }
        self.rt.prev_act = None;
    }

    /// Directly insert an authorized unit (for E0 / algebraic invariant tests / fixed controls).
    pub fn add_unit(&mut self, j: SignedSrc, k: SignedSrc, l: SignedSrc, alpha: f64) -> u64 {
        let id = self.spawn_unit_internal(j, k, l, alpha, true);
        self.rebuild_core();
        id
    }

    fn spawn_unit_internal(
        &mut self,
        j: SignedSrc,
        k: SignedSrc,
        l: SignedSrc,
        alpha: f64,
        authorized: bool,
    ) -> u64 {
        let id = self.model.next_unit_id;
        self.model.next_unit_id += 1;
        let l_eff = if self.model.cfg.enable_gating {
            l
        } else {
            SignedSrc::ONE
        };
        let partners = self.collect_partners(id, j, k, l_eff);
        let probe = TrialProbe::new(self.model.cfg.act_dim, partners);
        let u = UnitSpec {
            id,
            j,
            k,
            l: l_eff,
            alpha: alpha.clamp(0.0, 1.0),
            authorized,
            energy: self.model.cfg.init_energy,
            pass_buf: 0.0,
            surplus_ema: 0.0,
            direct_gain_total: 0.0,
            trophic_in_total: 0.0,
            age: 0,
            auth_age: 0,
            x_mean: 0.0,
            x_var: 0.0,
            probe,
        };
        self.model.units.push(u);
        if authorized && !self.model.auth_ids.contains(&id) {
            self.model.auth_ids.push(id);
        }
        self.rt.states.push((id, 0.0));
        id
    }

    fn collect_partners(&self, self_id: u64, j: SignedSrc, k: SignedSrc, l: SignedSrc) -> Vec<u64> {
        let mut partners: Vec<u64> = Vec::new();
        // Put structural parents FIRST so synergies like `u * m` are never truncated.
        for s in [j.src, k.src, l.src] {
            if let Src::Unit(pid) = s
                && pid != self_id
                && self.model.units.iter().any(|u| u.id == pid)
                && !partners.contains(&pid)
            {
                partners.push(pid);
            }
        }
        for &aid in &self.model.auth_ids {
            if aid != self_id && !partners.contains(&aid) {
                partners.push(aid);
            }
        }
        partners.truncate(4);
        partners
    }

    /// Override a unit's current transient state (strictly clamped to `[-1, 1]`).
    pub fn set_unit_state(&mut self, id: u64, val: f64) {
        if let Some((_, v)) = self.rt.states.iter_mut().find(|(uid, _)| *uid == id) {
            *v = val.clamp(-1.0, 1.0);
        }
    }

    /// Read a unit's current transient state.
    pub fn unit_state(&self, id: u64) -> Option<f64> {
        self.rt
            .states
            .iter()
            .find(|(uid, _)| *uid == id)
            .map(|(_, v)| *v)
    }

    /// Inspect all living units (read-only).
    pub fn units(&self) -> Vec<UnitInfo> {
        self.model
            .units
            .iter()
            .map(|u| UnitInfo {
                id: u.id,
                j: u.j,
                k: u.k,
                l: u.l,
                alpha: u.alpha,
                authorized: u.authorized,
                state: lookup_state(&self.rt.states, u.id),
                energy: u.energy,
                surplus_ema: u.surplus_ema,
                probe_gain_mean: u.probe.gain_mean,
                probe_t_stat: u.probe.t_stat(),
                direct_gain_total: u.direct_gain_total,
                trophic_in_total: u.trophic_in_total,
                age: u.age,
            })
            .collect()
    }

    /// Inspect aggregate model statistics (read-only).
    pub fn stats(&self) -> DynStats {
        let gated_unit_count = self
            .model
            .units
            .iter()
            .filter(|u| u.l != SignedSrc::ONE)
            .count();
        let pass_buf_total: f64 = self.model.units.iter().map(|u| u.pass_buf).sum();
        let max_unit_energy = self
            .model
            .units
            .iter()
            .map(|u| u.energy)
            .fold(0.0f64, f64::max);
        DynStats {
            step: self.model.step,
            unit_count: self.model.units.len(),
            auth_unit_count: self.model.auth_ids.len(),
            gated_unit_count,
            ext_surplus_ema: self.model.ext_surplus_ema,
            ext_injected_total: self.model.ext_injected_total,
            energy_gained_total: self.model.energy_gained_total,
            pass_buf_total,
            evicted_pass_buf_total: self.model.evicted_pass_buf_total,
            max_unit_energy,
            mutations_total: self.model.mutations_total,
            promotions_total: self.model.promotions_total,
            evictions_total: self.model.evictions_total,
        }
    }

    /// Count port references across living units pointing to a non-existent unit ID (invariant: 0).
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

    /// Advance fast dynamics one synchronous tick on `(obs, prev_act)`.
    pub fn step_observe(&mut self, obs: &[f64], prev_act: Option<usize>) {
        let _ = self.step_observe_with_gate_override(obs, prev_act, None);
    }

    /// Advance fast dynamics one synchronous tick, optionally overriding the gate `(1+x_l)/2`
    /// for specified units (used for matched-write-rate counterfactual timing-shuffle controls).
    pub fn step_observe_with_gate_override(
        &mut self,
        obs: &[f64],
        prev_act: Option<usize>,
        gate_override: Option<&[(u64, f64)]>,
    ) -> Vec<(u64, f64)> {
        self.advance(obs, prev_act, 0.0, gate_override)
    }

    fn advance(
        &mut self,
        obs: &[f64],
        prev_act: Option<usize>,
        outcome: f64,
        gate_override: Option<&[(u64, f64)]>,
    ) -> Vec<(u64, f64)> {
        let old_states = self.rt.states.clone();
        let read = |s| eval_signed(s, obs, prev_act, outcome, &old_states);
        let mut new_states = Vec::with_capacity(self.model.units.len());
        let mut gates = Vec::with_capacity(self.model.units.len());

        for u in &self.model.units {
            let x_old = lookup_state(&old_states, u.id);
            let vj = read(u.j);
            let vk = read(u.k);
            let g_gate = if let Some(ov) = gate_override
                && let Some((_, g)) = ov.iter().find(|(uid, _)| *uid == u.id)
            {
                g.clamp(0.0, 1.0)
            } else if !self.model.cfg.enable_gating || u.l == SignedSrc::ONE {
                1.0
            } else {
                let vl = read(u.l);
                (0.5 * (1.0 + vl)).clamp(0.0, 1.0)
            };
            let rate = (u.alpha * g_gate).clamp(0.0, 1.0);
            let x_new = (x_old + rate * (vj * vk - x_old)).clamp(-1.0, 1.0);
            new_states.push((u.id, x_new));
            gates.push((u.id, g_gate));
        }

        self.rt.states = new_states;
        self.rt.last_gates = gates.clone();
        self.rt.prev_obs.clear();
        self.rt
            .prev_obs
            .extend(obs.iter().map(|v| v.clamp(-1.0, 1.0)));
        self.rt.prev_act = prev_act;
        gates
    }

    /// Read-only Q-value vector (`R_hat + gamma * U_hat`) for all actions at current state.
    pub fn query_q_values(&self) -> Vec<f64> {
        let phi = self.core_features(&self.rt.states);
        (0..self.model.cfg.act_dim)
            .map(|a| {
                self.model.r_core[a].predict(&phi)
                    + self.model.cfg.gamma * self.model.u_core[a].predict(&phi)
            })
            .collect()
    }

    /// Read-only greedy action query (`&self`; guarantees byte-identical serialized state).
    pub fn query_action(&self) -> Option<usize> {
        let qs = self.query_q_values();
        if qs.is_empty() {
            return None;
        }
        let mut best_a = 0usize;
        let mut best_q = qs[0];
        let mut min_q = qs[0];
        for (a, &q) in qs.iter().enumerate().skip(1) {
            if q > best_q {
                best_q = q;
                best_a = a;
            }
            if q < min_q {
                min_q = q;
            }
        }
        if (best_q - min_q).abs() <= 1e-9 {
            None
        } else {
            Some(best_a)
        }
    }

    /// Complete one transition `(act, reward, next_obs, terminal, learn)`.
    pub fn step_transition(
        &mut self,
        act: usize,
        reward: f64,
        next_obs: &[f64],
        terminal: bool,
        learn: bool,
    ) {
        if act >= self.model.cfg.act_dim {
            return;
        }
        let outcome = if self.model.cfg.observe_outcome {
            reward.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        if !learn {
            if terminal {
                self.reset_episode();
            } else {
                self.advance(next_obs, Some(act), outcome, None);
            }
            return;
        }

        // 1. Snapshot states & authorized core predictions BEFORE advancing state or updating weights.
        let states_before = self.rt.states.clone();
        let raw_phi_before = self.raw_core_features(&states_before);
        let phi_before = self.center_core_features(&raw_phi_before);
        let r_pred = self.model.r_core[act].predict(&phi_before);
        let v_base_pred = self.model.v_state.predict(&phi_before);
        let base_r_act = self.model.base_r[act];

        // 2. Advance fast dynamics to next state and compute action-centered continuation excess.
        let (v_next_obs, u_target) = if terminal {
            self.reset_episode();
            (0.0, 0.0)
        } else {
            self.advance(next_obs, Some(act), outcome, None);
            let qs_next = self.query_q_values();
            let v_next = qs_next
                .into_iter()
                .fold(f64::NEG_INFINITY, f64::max)
                .clamp(-10.0, 10.0);
            (v_next, v_next - v_base_pred)
        };

        // 3. Strictly prospective leave-one-unit-out surplus (authorized) + bias-cancelled probe (trial).
        let err_r = reward - r_pred;
        let l_full = err_r * err_r;
        let err_base = reward - base_r_act;
        let l_base = err_base * err_base;
        let s_ext_step = l_base - l_full;

        let alpha_s = self.model.cfg.surplus_ema;
        self.model.ext_surplus_ema =
            (1.0 - alpha_s) * self.model.ext_surplus_ema + alpha_s * s_ext_step;

        let mut step_auth_g = vec![0.0; self.model.units.len()];
        let r_w = self.model.r_core[act].weights().to_vec();
        let u_w = self.model.u_core[act].weights().to_vec();
        let u_pred = self.model.u_core[act].predict(&phi_before);
        let l_u_full = (u_target - u_pred) * (u_target - u_pred);
        let g2 = self.model.cfg.gamma * self.model.cfg.gamma;

        for (idx, u) in self.model.units.iter_mut().enumerate() {
            let x_i = lookup_state(&states_before, u.id);
            let b = (1.0 / ((u.age + 1) as f64)).max(0.005);
            let dx = x_i - u.x_mean;
            u.x_mean += b * dx;
            u.x_var = ((1.0 - b) * u.x_var + b * dx * (x_i - u.x_mean)).max(0.0);

            if u.authorized {
                let mut delta_r = 0.0;
                let mut delta_u = 0.0;
                for (ki, key) in self.model.core_keys.iter().enumerate() {
                    if key.uses_unit(u.id) {
                        delta_r += r_w[ki] * phi_before[ki];
                        delta_u += u_w[ki] * phi_before[ki];
                    }
                }
                let err_mr = reward - (r_pred - delta_r);
                let g_r = (err_mr * err_mr - l_full).min(l_base.max(0.25));
                let err_mu = u_target - (u_pred - delta_u);
                let g_u = (err_mu * err_mu - l_u_full).min(1.0);
                step_auth_g[idx] = g_r + 0.25 * g2 * g_u;
            } else {
                let _ = u.probe.step_prospective(act, x_i, &states_before, err_r);
            }
        }

        // 4. Update authorized core RLS heads (ONLY for executed `act`; zero backprop)
        //    and running feature means (strictly post-evaluation).
        self.update_core_feat_means(&raw_phi_before);
        self.model.act_n[act] += 1;
        let base_lr = (1.0 / (self.model.act_n[act] as f64)).max(0.01);
        self.model.base_r[act] += base_lr * (reward - self.model.base_r[act]);
        self.model.r_core[act].update(&phi_before, reward, RLS_LAMBDA);
        if !terminal {
            self.model
                .v_state
                .update(&phi_before, v_next_obs, PROBE_LAMBDA);
            self.model.u_core[act].update(&phi_before, u_target, PROBE_LAMBDA);
        } else {
            self.model.u_core[act].update(&phi_before, 0.0, PROBE_LAMBDA);
        }

        // 5. Conservative organism-level surplus + cycle-safe trophic energy flow.
        self.update_economy(&step_auth_g);

        // 6. Authority promotion / demotion & slow structural evolution.
        self.model.step += 1;
        if self.model.cfg.enable_evolution {
            self.maybe_promote_or_demote();
            if self.model.cfg.mutate_interval > 0
                && self
                    .model
                    .step
                    .is_multiple_of(self.model.cfg.mutate_interval)
            {
                self.evolve_step();
            }
        }
    }

    fn update_economy(&mut self, step_auth_g: &[f64]) {
        let alpha_s = self.model.cfg.surplus_ema;
        let dz = self.model.cfg.surplus_deadzone;
        let mut raw_pos = vec![0.0; self.model.units.len()];
        let mut sum_pos = 0.0;
        for (idx, u) in self.model.units.iter_mut().enumerate() {
            u.age += 1;
            if u.authorized {
                u.auth_age += 1;
                u.surplus_ema = (1.0 - alpha_s) * u.surplus_ema + alpha_s * step_auth_g[idx];
                let pos = (u.surplus_ema - dz).max(0.0);
                raw_pos[idx] = pos;
                sum_pos += pos;
            }
        }

        // Strict organism-level conservation: total newly injected resource <= max(0, ext_surplus_ema - dz).
        let ext_cap = (self.model.ext_surplus_ema - dz).max(0.0);
        let scale = if sum_pos > ext_cap && sum_pos > 1e-12 {
            ext_cap / sum_pos
        } else {
            1.0
        };
        let mut g_inj = Vec::with_capacity(self.model.units.len());
        let mut step_injected = 0.0;
        for &p in &raw_pos {
            let v = p * scale;
            g_inj.push(v);
            step_injected += v;
        }
        self.model.ext_injected_total += step_injected;

        // Cycle-safe conservative upstream trophic transfer:
        // Sum_i (kept_i + new_pass_buf_i) == Sum_i (g_inj_i + old_pass_buf_i) EXACTLY.
        let n = self.model.units.len();
        let beta = if self.model.cfg.enable_trophic_credit {
            self.model.cfg.trophic_share.clamp(0.0, 0.9)
        } else {
            0.0
        };
        let mut kept = vec![0.0; n];
        let mut next_pass = vec![0.0; n];
        let mut trophic_in = vec![0.0; n];

        for i in 0..n {
            let f_i = g_inj[i] + self.model.units[i].pass_buf;
            if f_i <= 0.0 {
                continue;
            }
            let parents = if beta > 0.0 {
                self.model.units[i].distinct_unit_parents(&self.model.units)
            } else {
                Vec::new()
            };
            if parents.is_empty() {
                kept[i] = f_i;
            } else {
                kept[i] = (1.0 - beta) * f_i;
                let share = (beta * f_i) / (parents.len() as f64);
                if self.model.cfg.shuffle_trophic_recipient && n > 1 {
                    let src_id = self.model.units[i].id;
                    for pid in parents {
                        let cands: Vec<usize> = (0..n)
                            .filter(|&k| k != i && self.model.units[k].id != pid)
                            .collect();
                        let ridx = if !cands.is_empty() {
                            let mut h = self.model.cfg.seed
                                ^ src_id.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                                ^ pid.wrapping_mul(0xbf58_476d_1ce4_e5b9);
                            cands[(next_u64(&mut h) as usize) % cands.len()]
                        } else {
                            (i + 1) % n
                        };
                        next_pass[ridx] += share;
                        trophic_in[ridx] += share;
                    }
                } else {
                    for pid in parents {
                        if let Some(pidx) = self.model.units.iter().position(|u| u.id == pid) {
                            next_pass[pidx] += share;
                            trophic_in[pidx] += share;
                        }
                    }
                }
            }
        }

        let decay = 1.0 - self.model.cfg.energy_decay;
        let maint = self.model.cfg.maint_cost;
        for i in 0..n {
            let u = &mut self.model.units[i];
            let harm = if u.authorized {
                (-u.surplus_ema - dz).max(0.0)
            } else {
                0.0
            };
            u.pass_buf = next_pass[i];
            u.direct_gain_total += g_inj[i];
            u.trophic_in_total += trophic_in[i];
            self.model.energy_gained_total += kept[i];
            u.energy = (u.energy * decay + kept[i] - harm - maint).clamp(0.0, 10.0);
        }
    }

    fn maybe_promote_or_demote(&mut self) {
        let mut changed = false;

        // 1. Demote any mature authorized unit that turned harmful, stalled as a zero-energy
        //    zombie (e.g. after losing an un-fed parent), or collapsed to a constant state.
        let dz = self.model.cfg.surplus_deadzone;
        let demote_ids: Vec<u64> = self
            .model
            .units
            .iter()
            .filter(|u| {
                u.authorized
                    && ((u.auth_age >= 120 && u.x_var < 1e-4)
                        || (u.auth_age >= self.model.cfg.grace_steps
                            && (u.surplus_ema < -3.0 * dz
                                || (u.energy <= 0.01 && u.surplus_ema <= 0.5 * dz))))
            })
            .map(|u| u.id)
            .collect();
        for did in demote_ids {
            if let Some(u) = self.model.units.iter_mut().find(|u| u.id == did) {
                u.authorized = false;
                u.auth_age = 0;
                u.probe = TrialProbe::new(self.model.cfg.act_dim, Vec::new());
            }
            self.model.auth_ids.retain(|&id| id != did);
            changed = true;
        }

        // If any unit was demoted, rebuild the core and reset all trial probes immediately
        // before considering promotions (prevents stale pre-demotion probes from re-promoting).
        if changed {
            self.rebuild_core();
            let specs: Vec<(u64, SignedSrc, SignedSrc, SignedSrc)> = self
                .model
                .units
                .iter()
                .map(|u| (u.id, u.j, u.k, u.l))
                .collect();
            let act_dim = self.model.cfg.act_dim;
            let mut new_partners = Vec::with_capacity(specs.len());
            for (uid, j, k, l) in specs {
                new_partners.push(self.collect_partners(uid, j, k, l));
            }
            for (u, partners) in self.model.units.iter_mut().zip(new_partners) {
                if !u.authorized {
                    u.probe = TrialProbe::new(act_dim, partners);
                }
            }
            return;
        }

        // 2. Find strongest non-constant trial candidate passing prospective significance gate.
        let min_n = self.model.cfg.promote_eval_samples;
        let min_g = self.model.cfg.promote_min_gain;
        let min_t = self.model.cfg.promote_t_stat;
        let best_cand = self
            .model
            .units
            .iter()
            .filter(|u| {
                !u.authorized
                    && u.x_var >= 1e-4
                    && u.probe.eval_n >= min_n
                    && u.probe.gain_mean > min_g
                    && u.probe.t_stat() >= min_t
            })
            .max_by(|a, b| {
                a.probe
                    .gain_mean
                    .partial_cmp(&b.probe.gain_mean)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|u| {
                (
                    u.id,
                    u.probe.gain_mean,
                    u.probe.t_stat(),
                    u.probe.best_partner,
                )
            });

        if let Some((cid, cgain, ctstat, partner_opt)) = best_cand {
            let need_slot = self.model.auth_ids.len() >= self.model.cfg.max_auth_units;
            let mut can_promote = !need_slot;
            if need_slot {
                if let Some((wid, wsurp)) = self
                    .model
                    .units
                    .iter()
                    .filter(|u| u.authorized && u.auth_age >= 120)
                    .min_by(|a, b| {
                        a.surplus_ema
                            .partial_cmp(&b.surplus_ema)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .map(|u| (u.id, u.surplus_ema))
                    && cgain > wsurp.max(0.0) + min_g
                    && ctstat >= min_t + 0.4
                {
                    if let Some(wu) = self.model.units.iter_mut().find(|u| u.id == wid) {
                        wu.authorized = false;
                        wu.auth_age = 0;
                    }
                    self.model.auth_ids.retain(|&id| id != wid);
                    can_promote = true;
                }
            }
            if can_promote {
                if let Some(cu) = self.model.units.iter_mut().find(|u| u.id == cid) {
                    cu.authorized = true;
                    cu.auth_age = 0;
                    cu.surplus_ema = cgain;
                }
                self.model.auth_ids.push(cid);
                self.model.promotions_total += 1;
                changed = true;

                // If promotion depended on a multiplicative synergy with a living neutral partner
                // (e.g. `u * m`), co-authorize that partner when space allows.
                if let Some(pid) = partner_opt
                    && !self.model.auth_ids.contains(&pid)
                    && self.model.auth_ids.len() < self.model.cfg.max_auth_units
                    && let Some(pu) = self.model.units.iter_mut().find(|u| u.id == pid)
                {
                    pu.authorized = true;
                    pu.auth_age = 0;
                    pu.surplus_ema = 0.5 * cgain;
                    self.model.auth_ids.push(pid);
                }
            }
        }

        if changed {
            self.rebuild_core();
            let specs: Vec<(u64, SignedSrc, SignedSrc, SignedSrc)> = self
                .model
                .units
                .iter()
                .map(|u| (u.id, u.j, u.k, u.l))
                .collect();
            let act_dim = self.model.cfg.act_dim;
            let mut new_partners = Vec::with_capacity(specs.len());
            for (uid, j, k, l) in specs {
                new_partners.push(self.collect_partners(uid, j, k, l));
            }
            for (u, partners) in self.model.units.iter_mut().zip(new_partners) {
                if !u.authorized {
                    u.probe = TrialProbe::new(act_dim, partners);
                }
            }
        }
    }

    fn rebuild_core(&mut self) {
        let mut new_keys = vec![FeatKey::Bias];
        let mut sorted_auth = self.model.auth_ids.clone();
        sorted_auth.sort_unstable();
        self.model.auth_ids = sorted_auth;
        for &id in &self.model.auth_ids {
            new_keys.push(FeatKey::Lin(id));
        }
        for (i, &a) in self.model.auth_ids.iter().enumerate() {
            for &b in self.model.auth_ids.iter().skip(i) {
                new_keys.push(FeatKey::Prod(a, b));
            }
        }
        let old_keys = &self.model.core_keys;
        let mut new_means = vec![0.0; new_keys.len()];
        let mut new_ns = vec![0u64; new_keys.len()];
        for (ni, nk) in new_keys.iter().enumerate().skip(1) {
            if let Some(oi) = old_keys.iter().position(|ok| ok == nk) {
                new_means[ni] = self.model.core_feat_mean[oi];
                new_ns[ni] = self.model.core_feat_n[oi];
            }
        }
        for r in &mut self.model.r_core {
            *r = r.rebuild_preserving(old_keys, &new_keys);
        }
        for u in &mut self.model.u_core {
            *u = u.rebuild_preserving(old_keys, &new_keys);
        }
        self.model.v_state = self.model.v_state.rebuild_preserving(old_keys, &new_keys);
        self.model.core_keys = new_keys;
        self.model.core_feat_mean = new_means;
        self.model.core_feat_n = new_ns;
    }

    fn evolve_step(&mut self) {
        if self.model.cfg.max_units == 0 {
            return;
        }
        if self.model.units.len() >= self.model.cfg.max_units {
            let grace = self.model.cfg.grace_steps;
            let hard_grace = grace.saturating_mul(3);
            let is_promising = |u: &UnitSpec| -> bool {
                !u.authorized && u.probe.eval_n >= 2 && u.probe.t_stat() > 1.5 && u.age < hard_grace
            };
            let init_e = self.model.cfg.init_energy;
            let victim = self
                .model
                .units
                .iter()
                .filter(|u| !u.authorized && u.age >= grace && !is_promising(u))
                .filter_map(|u| {
                    let cone = self.dependent_cone(u.id);
                    let mut has_auth_desc = false;
                    for &cid in &cone {
                        if cid == u.id {
                            continue;
                        }
                        let Some(c) = self.model.units.iter().find(|x| x.id == cid) else {
                            continue;
                        };
                        if c.age < grace
                            || is_promising(c)
                            || (c.authorized && c.auth_age < 240)
                            || (!c.authorized && c.energy > init_e)
                        {
                            return None;
                        }
                        if c.authorized {
                            has_auth_desc = true;
                        }
                    }
                    let eligible = if has_auth_desc {
                        u.energy <= 0.01
                    } else {
                        u.energy <= init_e
                    };
                    if eligible { Some((u, cone)) } else { None }
                })
                .min_by(|(a, _), (b, _)| {
                    let key = |u: &UnitSpec| -> (u8, f64, u64) {
                        let earned = u.trophic_in_total > 0.05 && u.energy > 0.05;
                        let tier = if earned { 1 } else { 0 };
                        let score = if tier == 1 { u.energy } else { 0.0 };
                        (tier, score, u.id)
                    };
                    let ka = key(a);
                    let kb = key(b);
                    ka.0.cmp(&kb.0)
                        .then_with(|| ka.1.partial_cmp(&kb.1).unwrap_or(std::cmp::Ordering::Equal))
                        .then_with(|| ka.2.cmp(&kb.2))
                })
                .map(|(_, cone)| cone);
            let Some(vcone) = victim else {
                return;
            };
            self.evict_cone(&vcone);
        }

        for _ in 0..16 {
            let (j, k, l, alpha) = self.sample_mutant();
            let l_eff = if self.model.cfg.enable_gating {
                l
            } else {
                SignedSrc::ONE
            };
            let key = canonical_tuple(j, k, l_eff, alpha);
            if self.model.units.iter().all(|u| u.canonical_key() != key) {
                let _ = self.spawn_unit_internal(j, k, l_eff, alpha, false);
                self.model.mutations_total += 1;
                return;
            }
        }
    }

    fn sample_mutant(&mut self) -> (SignedSrc, SignedSrc, SignedSrc, f64) {
        let n_units = self.model.units.len();
        let roll = next_f64(&mut self.model.rng);

        // Mode 1: Elementary sensory/action receptor `(Ext, 1, 1)`.
        if n_units == 0 || roll < 0.18 {
            let j = self.sample_external_src(false);
            let alpha = ALPHAS[next_usize(&mut self.model.rng, ALPHAS.len())];
            return (j, SignedSrc::ONE, SignedSrc::ONE, alpha);
        }

        // Mode 2 (when gating enabled): Symmetric gated-memory motif `(Ext/Unit, 1, +-Ext/Unit)` —
        // exact degree-2 dual of the pairwise product motif.
        if self.model.cfg.enable_gating && roll < 0.40 {
            let j = if next_f64(&mut self.model.rng) < 0.75 {
                self.sample_external_src(false)
            } else {
                self.sample_any_src(false)
            };
            let l = self.sample_any_src(true);
            let alpha = ALPHAS[next_usize(&mut self.model.rng, ALPHAS.len())];
            return (j, SignedSrc::ONE, l, alpha);
        }

        // Mode 3: Local 1-edit mutation of an existing living unit.
        if roll < 0.68 {
            let parent = self.pick_parent_unit().clone();
            let mut j = parent.j;
            let mut k = parent.k;
            let mut l = parent.l;
            let mut alpha = parent.alpha;
            let edit_kinds = if self.model.cfg.enable_gating { 5 } else { 3 };
            match next_usize(&mut self.model.rng, edit_kinds) {
                0 => j = self.sample_any_src(false),
                1 => {
                    k = if next_f64(&mut self.model.rng) < 0.20 {
                        SignedSrc::ONE
                    } else {
                        self.sample_any_src(false)
                    };
                }
                2 => alpha = ALPHAS[next_usize(&mut self.model.rng, ALPHAS.len())],
                3 => {
                    l = if next_f64(&mut self.model.rng) < 0.20 {
                        SignedSrc::ONE
                    } else {
                        self.sample_any_src(true)
                    };
                }
                _ => {
                    if l != SignedSrc::ONE {
                        l.neg = !l.neg;
                    } else {
                        l = self.sample_any_src(true);
                    }
                }
            }
            return (j, k, l, alpha);
        }

        // Mode 4: Parsimonious pairwise product `(Ext * Unit, Ext * Ext, or Unit * Unit)`.
        let (j, k) = if next_f64(&mut self.model.rng) < 0.58 {
            (
                self.sample_external_src(false),
                SignedSrc::new(
                    Src::Unit(self.model.units[next_usize(&mut self.model.rng, n_units)].id),
                    false,
                ),
            )
        } else if next_f64(&mut self.model.rng) < 0.68 {
            (
                self.sample_external_src(false),
                self.sample_external_src(false),
            )
        } else {
            (self.sample_any_src(false), self.sample_any_src(false))
        };
        let alpha = ALPHAS[next_usize(&mut self.model.rng, ALPHAS.len())];
        (j, k, SignedSrc::ONE, alpha)
    }

    fn pick_parent_unit(&mut self) -> &UnitSpec {
        let total: f64 = self
            .model
            .units
            .iter()
            .map(|u| 0.20 + u.energy.max(0.0) + if u.authorized { 0.5 } else { 0.0 })
            .sum();
        let mut r = next_f64(&mut self.model.rng) * total;
        for u in &self.model.units {
            r -= 0.20 + u.energy.max(0.0) + if u.authorized { 0.5 } else { 0.0 };
            if r <= 0.0 {
                return u;
            }
        }
        self.model.units.last().expect("non-empty units")
    }

    fn sample_external_src(&mut self, allow_neg: bool) -> SignedSrc {
        let obs_dim = self.model.cfg.obs_dim;
        let inputs = obs_dim + usize::from(self.model.cfg.observe_outcome);
        let act_dim = self.model.cfg.act_dim;
        let use_obs = inputs > 0 && (act_dim == 0 || next_f64(&mut self.model.rng) < 0.82);
        let src = if use_obs {
            let i = next_usize(&mut self.model.rng, inputs);
            if i == obs_dim {
                Src::Outcome
            } else {
                Src::Obs(i)
            }
        } else if act_dim > 0 {
            Src::Act(next_usize(&mut self.model.rng, act_dim))
        } else {
            Src::ConstOne
        };
        let neg = allow_neg && next_f64(&mut self.model.rng) < 0.5;
        SignedSrc::new(src, neg)
    }

    fn sample_any_src(&mut self, allow_neg: bool) -> SignedSrc {
        let n_units = self.model.units.len();
        let src = if n_units > 0 && next_f64(&mut self.model.rng) < 0.55 {
            let idx = next_usize(&mut self.model.rng, n_units);
            Src::Unit(self.model.units[idx].id)
        } else {
            return self.sample_external_src(allow_neg);
        };
        let neg = allow_neg && next_f64(&mut self.model.rng) < 0.5;
        SignedSrc::new(src, neg)
    }

    fn dependent_cone(&self, root_id: u64) -> Vec<u64> {
        let mut cone = vec![root_id];
        loop {
            let mut added = false;
            for u in &self.model.units {
                if cone.contains(&u.id) {
                    continue;
                }
                let refs_cone = [u.j.src, u.k.src, u.l.src]
                    .into_iter()
                    .any(|s| matches!(s, Src::Unit(pid) if cone.contains(&pid)));
                if refs_cone {
                    cone.push(u.id);
                    added = true;
                }
            }
            if !added {
                break;
            }
        }
        cone
    }

    fn evict_cone(&mut self, cone: &[u64]) {
        let mut auth_removed = false;
        let mut i = 0usize;
        while i < self.model.units.len() {
            if cone.contains(&self.model.units[i].id) {
                let u = self.model.units.remove(i);
                self.model.evicted_pass_buf_total += u.pass_buf;
                if u.authorized {
                    auth_removed = true;
                }
                self.model.evictions_total += 1;
            } else {
                i += 1;
            }
        }
        self.rt.states.retain(|(uid, _)| !cone.contains(uid));
        if auth_removed {
            self.model.auth_ids.retain(|id| !cone.contains(id));
            self.rebuild_core();
            let specs: Vec<(u64, SignedSrc, SignedSrc, SignedSrc)> = self
                .model
                .units
                .iter()
                .map(|u| (u.id, u.j, u.k, u.l))
                .collect();
            let act_dim = self.model.cfg.act_dim;
            let mut new_partners = Vec::with_capacity(specs.len());
            for (uid, j, k, l) in specs {
                new_partners.push(self.collect_partners(uid, j, k, l));
            }
            for (u, partners) in self.model.units.iter_mut().zip(new_partners) {
                if !u.authorized {
                    u.probe = TrialProbe::new(act_dim, partners);
                }
            }
        }
    }

    fn raw_core_features(&self, states: &[(u64, f64)]) -> Vec<f64> {
        self.model
            .core_keys
            .iter()
            .map(|k| match *k {
                FeatKey::Bias => 1.0,
                FeatKey::Lin(a) => lookup_state(states, a),
                FeatKey::Prod(a, b) => lookup_state(states, a) * lookup_state(states, b),
            })
            .collect()
    }

    fn center_core_features(&self, raw: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(raw.len());
        for (i, &v) in raw.iter().enumerate() {
            if i == 0 {
                out.push(v);
            } else {
                out.push(v - self.model.core_feat_mean[i]);
            }
        }
        out
    }

    fn core_features(&self, states: &[(u64, f64)]) -> Vec<f64> {
        let raw = self.raw_core_features(states);
        self.center_core_features(&raw)
    }

    fn update_core_feat_means(&mut self, raw: &[f64]) {
        for i in 1..raw.len() {
            self.model.core_feat_n[i] += 1;
            let b = (1.0 / (self.model.core_feat_n[i] as f64)).max(0.005);
            self.model.core_feat_mean[i] += b * (raw[i] - self.model.core_feat_mean[i]);
        }
    }
}

fn canonical_tuple(
    mut j: SignedSrc,
    mut k: SignedSrc,
    l: SignedSrc,
    alpha: f64,
) -> (SignedSrc, SignedSrc, SignedSrc, u64) {
    if j.neg && k.neg {
        j.neg = false;
        k.neg = false;
    }
    if j > k {
        std::mem::swap(&mut j, &mut k);
    }
    (j, k, l, alpha.to_bits())
}

#[inline]
fn lookup_state(states: &[(u64, f64)], id: u64) -> f64 {
    states
        .iter()
        .find(|(uid, _)| *uid == id)
        .map_or(0.0, |(_, v)| *v)
}

#[inline]
fn eval_signed(
    s: SignedSrc,
    obs: &[f64],
    prev_act: Option<usize>,
    outcome: f64,
    states: &[(u64, f64)],
) -> f64 {
    let raw = match s.src {
        Src::ConstOne => 1.0,
        Src::Obs(idx) => obs.get(idx).copied().unwrap_or(0.0).clamp(-1.0, 1.0),
        Src::Act(a) => match prev_act {
            Some(pa) if pa == a => 1.0,
            Some(_) => -1.0,
            None => 0.0,
        },
        Src::Unit(id) => lookup_state(states, id),
        Src::Outcome => outcome,
    };
    if s.neg { -raw } else { raw }
}
