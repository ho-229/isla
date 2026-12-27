//! Stage 14.0 Anonymous Multi-Hop Local Predictive-Coding Core (`MetaPhasePoolAgent`):
//!   - Exact analytical ZOH continuous-time complex damped pole ODE (`ReceptorBank`) with
//!     explicit `Option<f64>` missingness support (distinct from literal `Some(0.0)`).
//!   - ONE unified input vector & ONE continuous-time `DendUnit` relaxation equation across a
//!     continuous `tau` spectrum (`tau = 0` instantaneous limit to `tau = 2.4`), with 1:1 lateral
//!     receptivity (`sc_lat == sc_obs`), local presynaptic-energy-gated homeostasis (`LAT_HOME_DEC`),
//!     and mature-only unborn-spine pruning (`LAT_UNBORN_DEC` at `tot_mass >= 64`).
//!   - Strict unified pre-update evidence boundary (`theta_{t-1}`), frame-start `sp_bus_x2` snapshot
//!     (zero same-frame cross-peer reflow), root-masked multi-hop spatial propagation, and causal
//!     hold-out invariance (`val_dep = exp(-6 * dep^2)`).
//!   - Anonymous multi-hop synchronous peer relaxation (`N_LAT_PASSES = 2`, zero `BusAuth` /
//!     `bus_cf` / `LatSender` / hardcoded 2-stage DAG), with read-only `PeerLesion` causal probing.
//!   - Identifiability-preserving `V + u^T D` separation under deterministic policies (`z_act == 0`),
//!     unconditional physical-time TD eligibility decay (`reward = None`), explicit `terminal`
//!     boundaries, and versioned/dimension-validated checkpoints.

mod query;
mod step;
mod units;

#[cfg(test)]
mod tests;

use serde::{Deserialize, Serialize};
use units::{AsmRt, ChannelStats, PeerSlot, ReceptorBank, WorldAsm};

pub(crate) const CHECKPOINT_VERSION: u32 = 1;
pub(crate) const REST_FLOOR_GAP: f64 = 0.40;
pub(crate) const MEM_RHO: f64 = 0.94;
pub(crate) const BASE_BETA: f64 = 24.0;
pub(crate) const TINY_NULL_BIAS: f64 = 0.08;
pub(crate) const FIRE_THRESH: f64 = 0.075;
pub(crate) const RLS_P_INIT: f64 = 0.25;
pub(crate) const BASE_PLAST: f64 = 0.55;
pub(crate) const BASE_INHIB: f64 = 1.00;
pub(crate) const THOMPSON_SCALE: f64 = 1.5;
pub(crate) const LAT_HOME_DEC: f64 = 0.025;
pub(crate) const LAT_UNBORN_DEC: f64 = 0.020;
pub(crate) const N_LAT_PASSES: usize = 2;
pub(crate) const MAX_UNITS_PER_ASM: usize = 15;
pub(crate) const MIN_UNITS_PER_ASM: usize = 2;

/// Log-spaced continuous-time complex damped poles `(decay_a, freq_w)` for phase-localized memory.
pub(crate) const COMPLEX_POLES: &[(f64, f64)] =
    &[(0.04, 0.0), (0.06, 0.14), (0.09, 0.28), (0.14, 0.52)];
pub(crate) const DELAYED_FEATS_PER_OBS: usize = 7;
pub(crate) const FEATS_PER_OBS: usize = 1 + DELAYED_FEATS_PER_OBS;
/// Continuous relaxation time-constant spectrum `tau` across assembly units (`0.0` = instantaneous).
pub(crate) const UNIT_TAUS: &[f64] = &[2.4, 0.85, 0.25, 0.0];

#[inline]
pub(crate) fn next_u64(s: &mut u64) -> u64 {
    let mut x = if *s == 0 { 0x9e37_79b9_7f4a_7c15 } else { *s };
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    x
}

#[inline]
pub(crate) fn next_f64(s: &mut u64) -> f64 {
    (next_u64(s) >> 11) as f64 / ((1u64 << 53) as f64)
}

#[inline]
pub(crate) fn next_gauss(s: &mut u64) -> f64 {
    let u1 = next_f64(s).clamp(1e-12, 1.0 - 1e-12);
    let u2 = next_f64(s);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

#[inline]
pub(crate) fn next_sign(s: &mut u64) -> f64 {
    if (next_u64(s) & 1) == 0 { -1.0 } else { 1.0 }
}

#[inline]
pub(crate) fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

#[inline]
pub(crate) fn gate_act(drive: f64, beta: f64) -> f64 {
    let a = sigmoid(beta * (drive - FIRE_THRESH));
    if a >= 0.01 { a } else { 0.0 }
}

#[inline]
pub(crate) fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[inline]
pub(crate) fn phase_rho(mass: f64, half: f64, cap: f64) -> f64 {
    cap * (mass.max(0.0) / (mass.max(0.0) + half))
}

#[inline]
pub(crate) fn clamp_dt(dt: f64) -> f64 {
    if dt.is_finite() {
        dt.clamp(1e-4, 20.0)
    } else {
        1.0
    }
}

/// Presynaptic-energy-gated local synaptic homeostasis factor (strictly `1.0` when peer is silent
/// `si == 0` or receiver is crystallized `dend_rho -> 1`).
#[inline]
pub(crate) fn lat_home_dec(dend_rho: f64, lr_s_m: f64, mod_abs: f64, si: f64) -> f64 {
    (1.0 - LAT_HOME_DEC * (1.0 - dend_rho) * lr_s_m * mod_abs * (si * si).min(2.25))
        .clamp(0.85, 1.0)
}

/// Read-only causal lesion configuration for frozen inference ablations (never mutates state).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PeerLesion {
    /// Disable spatial-to-spatial multi-hop feeding (`L1 -> L2`).
    pub cut_spatial_to_spatial: bool,
    /// Disable all lateral peer broadcasts (both spatial and utility).
    pub cut_all_lateral: bool,
    /// Optional cap on Jacobi relaxation passes (e.g. `Some(1)` tests 1-hop vs 2-hop utility chains).
    pub max_lat_passes: Option<usize>,
}

impl PeerLesion {
    /// True iff this lesion leaves the live multi-hop propagation topology completely unchanged.
    #[inline]
    pub fn is_noop(&self) -> bool {
        !self.cut_spatial_to_spatial
            && !self.cut_all_lateral
            && self.max_lat_passes.is_none_or(|p| p >= N_LAT_PASSES)
    }
}

/// Configuration for `MetaPhasePoolAgent` (only live parameters; zero dead legacy switches).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetaPhaseConfig {
    pub obs_dim: usize,
    pub act_dim: usize,
    pub num_assemblies: usize,
    pub k_active: usize,
    pub units_per_asm: usize,
    pub seed: u64,
    pub enable_phase_transition: bool,
    pub enable_crystal_bus: bool,
    pub enable_td: bool,
    pub td_gamma: f64,
    pub td_lambda: f64,
    pub effort_cost: f64,
    pub lr_synapse: f64,
}

impl MetaPhaseConfig {
    pub fn new(obs_dim: usize, act_dim: usize, seed: u64) -> Self {
        Self {
            obs_dim,
            act_dim,
            num_assemblies: 20,
            k_active: 4,
            units_per_asm: 8,
            seed,
            enable_phase_transition: true,
            enable_crystal_bus: true,
            enable_td: true,
            td_gamma: 0.88,
            td_lambda: 0.80,
            effort_cost: 0.05,
            lr_synapse: 0.045,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.obs_dim == 0 {
            return Err("MetaPhaseConfig: obs_dim must be >= 1".to_string());
        }
        if self.act_dim == 0 {
            return Err("MetaPhaseConfig: act_dim must be >= 1".to_string());
        }
        if self.num_assemblies < 2 {
            return Err("MetaPhaseConfig: num_assemblies must be >= 2".to_string());
        }
        if self.units_per_asm < MIN_UNITS_PER_ASM || self.units_per_asm > MAX_UNITS_PER_ASM {
            return Err(format!(
                "MetaPhaseConfig: units_per_asm must be in {MIN_UNITS_PER_ASM}..={MAX_UNITS_PER_ASM}, got {}",
                self.units_per_asm
            ));
        }
        if self.k_active == 0 || self.k_active > self.num_assemblies {
            return Err(format!(
                "MetaPhaseConfig: k_active must be in 1..={}, got {}",
                self.num_assemblies, self.k_active
            ));
        }
        if !self.td_gamma.is_finite() || !(0.0..=0.999).contains(&self.td_gamma) {
            return Err("MetaPhaseConfig: td_gamma must be finite in [0, 0.999]".to_string());
        }
        if !self.td_lambda.is_finite() || !(0.0..=1.0).contains(&self.td_lambda) {
            return Err("MetaPhaseConfig: td_lambda must be finite in [0, 1]".to_string());
        }
        if !self.effort_cost.is_finite() || self.effort_cost < 0.0 {
            return Err("MetaPhaseConfig: effort_cost must be finite >= 0".to_string());
        }
        if !self.lr_synapse.is_finite() || self.lr_synapse < 0.0 {
            return Err("MetaPhaseConfig: lr_synapse must be finite >= 0".to_string());
        }
        Ok(())
    }

    pub fn clamped(mut self) -> Self {
        self.obs_dim = self.obs_dim.max(1);
        self.act_dim = self.act_dim.max(1);
        self.num_assemblies = self.num_assemblies.max(2);
        self.units_per_asm = self
            .units_per_asm
            .clamp(MIN_UNITS_PER_ASM, MAX_UNITS_PER_ASM);
        self.k_active = self.k_active.clamp(1, self.num_assemblies);
        self.td_gamma = if self.td_gamma.is_finite() {
            self.td_gamma.clamp(0.0, 0.999)
        } else {
            0.88
        };
        self.td_lambda = if self.td_lambda.is_finite() {
            self.td_lambda.clamp(0.0, 1.0)
        } else {
            0.80
        };
        self.effort_cost = if self.effort_cost.is_finite() {
            self.effort_cost.max(0.0)
        } else {
            0.05
        };
        self.lr_synapse = if self.lr_synapse.is_finite() {
            self.lr_synapse.max(0.0)
        } else {
            0.045
        };
        self
    }
}

/// Read-only live diagnostic summary of `MetaPhasePoolAgent` (zero constant-zero legacy fields).
#[derive(Clone, Debug, Default)]
pub struct MetaPhaseStats {
    pub step: u64,
    pub sim_time: f64,
    pub null_prob: f64,
    pub active_util: usize,
    pub util_act_gate: f64,
    pub channel_r2: Vec<f64>,
    pub spatial_r2: Vec<f64>,
    pub mean_sens_r2: f64,
    pub mean_spatial_r2: f64,
    pub util_r2: f64,
    pub util_r2_v: f64,
    pub util_r2_d: f64,
    pub active_rho_sens: f64,
    pub active_rho_util: f64,
    pub active_lateral_senders: usize,
    pub active_spatial_senders: usize,
    pub asm_util_mass: Vec<f64>,
    pub n_sens_only: usize,
    pub n_util_only: usize,
    pub n_joint: usize,
    pub confirmed_per_ch: Vec<usize>,
    pub applied_spont: f64,
    pub max_elig_j: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct MetaPhaseModel {
    pub(crate) version: u32,
    pub(crate) cfg: MetaPhaseConfig,
    pub(crate) n_ch: usize,
    pub(crate) sp_enabled: bool,
    pub(crate) lat_stride: usize,
    pub(crate) act_off: usize,
    pub(crate) lat_off: usize,
    pub(crate) in_dim: usize,
    pub(crate) ch_stats: Vec<ChannelStats>,
    pub(crate) sp_stats: Vec<ChannelStats>,
    pub(crate) asms: Vec<WorldAsm>,
    pub(crate) act_seen: Vec<u64>,
    pub(crate) act_ema: Vec<f64>,
    pub(crate) greedy_match_ema: f64,
    pub(crate) greedy_n: u64,
    pub(crate) dt_ema: f64,
    pub(crate) sim_time: f64,
    pub(crate) step: u64,
    pub(crate) rng: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct MetaPhaseRuntime {
    pub(crate) receptors: ReceptorBank,
    pub(crate) h_reflex: Vec<Vec<f64>>,
    pub(crate) h_act: Vec<Vec<Vec<f64>>>,
    pub(crate) h_reflex_sp: Vec<Vec<f64>>,
    pub(crate) sp_bus_x2: Vec<[f64; 2]>,
    pub(crate) asm_rt: Vec<AsmRt>,
    pub(crate) c_bus: Vec<f64>,
    pub(crate) peers: Vec<PeerSlot>,
    pub(crate) last_s: Vec<f64>,
    pub(crate) last_obs: Vec<f64>,
    pub(crate) last_obs_present: Vec<bool>,
    pub(crate) last_norm_obs: Vec<f64>,
    pub(crate) last_delayed: Vec<f64>,
    pub(crate) last_dt: f64,
    pub(crate) last_mu: Option<Vec<f64>>,
    pub(crate) last_u: Vec<f64>,
    pub(crate) last_eff_spont: f64,
    pub(crate) has_obs: bool,
    pub(crate) rt_rng: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetaPhasePoolAgent {
    pub(crate) version: u32,
    pub(crate) model: MetaPhaseModel,
    pub(crate) rt: MetaPhaseRuntime,
}

impl MetaPhasePoolAgent {
    /// Fallible constructor enforcing strict dimension and hyperparameter bounds.
    pub fn try_new(cfg: MetaPhaseConfig) -> Result<Self, String> {
        cfg.validate()?;
        Ok(Self::build_validated(cfg))
    }

    /// Clamping constructor (never panics on out-of-range dimensions; stores clamped `cfg`).
    pub fn new(cfg: MetaPhaseConfig) -> Self {
        Self::build_validated(cfg.clamped())
    }

    fn build_validated(cfg: MetaPhaseConfig) -> Self {
        let (od, ad, k, nu) = (
            cfg.obs_dim,
            cfg.act_dim,
            cfg.num_assemblies,
            cfg.units_per_asm,
        );
        let n_ch = od + 1;
        let sp_enabled = od >= 2;
        let lat_stride = ad + if sp_enabled { 2 } else { 0 };
        let act_off = 1 + od * FEATS_PER_OBS;
        let lat_off = act_off + ad;
        let lat_dim = k * lat_stride;
        let in_dim = lat_off + lat_dim;
        let mut rng = cfg.seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x2500_a7d1;
        let rt_rng = next_u64(&mut rng);
        let asms = (0..k)
            .map(|_| WorldAsm::new(in_dim, od, act_off, ad, nu, sp_enabled, &mut rng))
            .collect();
        let asm_rt = (0..k).map(|_| AsmRt::new(nu, od)).collect();
        let init_drives = |n: usize| -> Vec<Vec<f64>> {
            (0..n)
                .map(|c| {
                    (0..k)
                        .map(|m| -0.04 - 0.0005 * (((m + c * 3) % k) as f64))
                        .collect()
                })
                .collect()
        };
        let init_act_drives = |n: usize| -> Vec<Vec<Vec<f64>>> {
            (0..n)
                .map(|c| {
                    (0..k)
                        .map(|m| vec![-0.04 - 0.0005 * (((m + c * 3) % k) as f64); ad])
                        .collect()
                })
                .collect()
        };
        Self {
            version: CHECKPOINT_VERSION,
            model: MetaPhaseModel {
                version: CHECKPOINT_VERSION,
                cfg,
                n_ch,
                sp_enabled,
                lat_stride,
                act_off,
                lat_off,
                in_dim,
                ch_stats: (0..n_ch).map(|_| ChannelStats::new()).collect(),
                sp_stats: if sp_enabled {
                    (0..od).map(|_| ChannelStats::new()).collect()
                } else {
                    Vec::new()
                },
                asms,
                act_seen: vec![0; ad],
                act_ema: vec![0.0; ad],
                greedy_match_ema: 0.5,
                greedy_n: 0,
                dt_ema: 1.0,
                sim_time: 0.0,
                step: 0,
                rng,
            },
            rt: MetaPhaseRuntime {
                receptors: ReceptorBank::new(od),
                h_reflex: init_drives(n_ch),
                h_act: init_act_drives(n_ch),
                h_reflex_sp: if sp_enabled {
                    init_drives(od)
                } else {
                    Vec::new()
                },
                sp_bus_x2: if sp_enabled {
                    vec![[0.0625; 2]; k]
                } else {
                    Vec::new()
                },
                asm_rt,
                c_bus: vec![0.0; lat_dim],
                peers: Vec::new(),
                last_s: vec![0.0; in_dim],
                last_obs: vec![0.0; od],
                last_obs_present: vec![true; od],
                last_norm_obs: vec![0.0; od],
                last_delayed: vec![0.0; od * DELAYED_FEATS_PER_OBS],
                last_dt: 1.0,
                last_mu: None,
                last_u: vec![0.0; ad],
                last_eff_spont: 1.0,
                has_obs: false,
                rt_rng,
            },
        }
    }

    pub fn config(&self) -> &MetaPhaseConfig {
        &self.model.cfg
    }

    pub fn model_bytes(&self) -> Result<Vec<u8>, String> {
        crate::save_bytes(&self.model)
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        crate::save_bytes(self)
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        let ag: Self = crate::load_bytes(b)?;
        ag.validate_integrity()?;
        Ok(ag)
    }

    pub(crate) fn validate_integrity(&self) -> Result<(), String> {
        if self.version != CHECKPOINT_VERSION || self.model.version != CHECKPOINT_VERSION {
            return Err(format!(
                "MetaPhasePoolAgent: checkpoint version mismatch (got agent={}, model={}, expected={})",
                self.version, self.model.version, CHECKPOINT_VERSION
            ));
        }
        self.model.cfg.validate()?;
        let cfg = &self.model.cfg;
        let (od, ad, k, nu) = (
            cfg.obs_dim,
            cfg.act_dim,
            cfg.num_assemblies,
            cfg.units_per_asm,
        );
        let n_ch = od + 1;
        let sp_en = od >= 2;
        let lat_stride = ad + if sp_en { 2 } else { 0 };
        let act_off = 1 + od * FEATS_PER_OBS;
        let lat_off = act_off + ad;
        let lat_dim = k * lat_stride;
        let in_dim = lat_off + lat_dim;
        let rls_d = 1 + od + nu;
        if self.model.n_ch != n_ch
            || self.model.sp_enabled != sp_en
            || self.model.lat_stride != lat_stride
            || self.model.act_off != act_off
            || self.model.lat_off != lat_off
            || self.model.in_dim != in_dim
        {
            return Err("MetaPhasePoolAgent: model layout metadata mismatch".to_string());
        }
        if self.model.ch_stats.len() != n_ch
            || self.model.sp_stats.len() != if sp_en { od } else { 0 }
            || self.model.asms.len() != k
            || self.model.act_seen.len() != ad
            || self.model.act_ema.len() != ad
        {
            return Err("MetaPhasePoolAgent: model array length mismatch".to_string());
        }
        for (m, asm) in self.model.asms.iter().enumerate() {
            asm.validate_integrity(m, in_dim, n_ch, od, ad, nu, rls_d, sp_en)?;
        }
        if self.rt.asm_rt.len() != k
            || self.rt.h_reflex.len() != n_ch
            || self.rt.h_act.len() != n_ch
            || self.rt.h_reflex_sp.len() != if sp_en { od } else { 0 }
            || self.rt.sp_bus_x2.len() != if sp_en { k } else { 0 }
            || self.rt.c_bus.len() != lat_dim
            || self.rt.last_s.len() != in_dim
            || self.rt.last_obs.len() != od
            || self.rt.last_obs_present.len() != od
            || self.rt.last_norm_obs.len() != od
            || self.rt.last_delayed.len() != od * DELAYED_FEATS_PER_OBS
            || self.rt.last_u.len() != ad
        {
            return Err("MetaPhasePoolAgent: runtime buffer length mismatch".to_string());
        }
        if self.rt.h_reflex.iter().any(|v| v.len() != k)
            || self
                .rt
                .h_act
                .iter()
                .any(|v| v.len() != k || v.iter().any(|a| a.len() != ad))
            || self.rt.h_reflex_sp.iter().any(|v| v.len() != k)
        {
            return Err("MetaPhasePoolAgent: runtime drive length mismatch".to_string());
        }
        for (m, art) in self.rt.asm_rt.iter().enumerate() {
            if art.z.len() != nu || art.prev_z.len() != nu || art.elig_j.len() != rls_d {
                return Err(format!("MetaPhasePoolAgent: asm_rt[{m}] length mismatch"));
            }
        }
        self.rt.receptors.validate_integrity(od)?;
        Ok(())
    }

    pub fn set_crystal_bus(&mut self, enable_crystal_bus: bool) {
        self.model.cfg.enable_crystal_bus = enable_crystal_bus;
    }

    pub fn reset_episode(&mut self) {
        self.rt.receptors.reset_states();
        for a in &mut self.rt.asm_rt {
            a.reset_states();
        }
        self.rt.c_bus.fill(0.0);
        self.rt.peers.clear();
        self.rt.last_s.fill(0.0);
        self.rt.last_obs.fill(0.0);
        self.rt.last_obs_present.fill(true);
        self.rt.last_norm_obs.fill(0.0);
        self.rt.last_delayed.fill(0.0);
        self.rt.last_dt = 1.0;
        self.rt.last_mu = None;
        self.rt.last_u.fill(0.0);
        self.rt.has_obs = false;
    }
}
