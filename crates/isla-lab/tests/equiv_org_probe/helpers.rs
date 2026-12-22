//! Read-Only Equivalent Organization Transformation Probe (T1-T5) on Stage 13.6 D2.
//!
//! Strictly ZERO modifications to `crates/isla-core` or the main repository:
//! every transformation operates exclusively on serialized JSON via
//! `isla_core::{save_bytes, load_bytes}` and evaluates all 6 observation surfaces:
//!   S1. Raw predictions (reward + next-obs)
//!   S2. Calibrated predictions (`G` incumbent-only and `G+D` full) + greedy flips
//!   S3. 3-step multi-mode rollouts (`ObsFed`, `Latent`, `Auto`) & actual MPC action distribution
//!   S4. Credit / survival signals (single vs joint LOO MSE delta, raw LOO action flips, alpha/beta)
//!   S5. 1-step identical real transition (`learn = true`) response across S1-S4
//!   S6. 256-step continuation (fixed-stream `learn = true` AND free closed-loop MPC)

use isla_core::dynamics::{UnifiedDynAgent, UnifiedDynConfig};
use isla_core::{DormantMode, RolloutMode, load_bytes, save_bytes};
use serde::ser::{Impossible, SerializeStruct, Serializer};
use serde_json::{Value, json};

pub(crate) const EARLY_STEPS: usize = 16_384;
pub(crate) const FUTURE_STEPS: usize = 4_096;
const EPS_EXPLORE: f64 = 0.15;

// ============================================================================
// Ultra-Fast Selective Read-Only Serializer (Zero Full-Graph JSON Overhead)
// ============================================================================

#[derive(Clone, Debug, Default, serde::Deserialize)]
pub(crate) struct FastHead {
    pub(crate) w: Vec<f64>,
}

#[derive(Clone, Debug, Default, serde::Deserialize)]
pub(crate) struct FastSlot {
    pub(crate) unit_id: u64,
    pub(crate) gamma: Vec<f64>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct FastSnap {
    pub(crate) ext_active_ids: Vec<u64>,
    pub(crate) r_core: Vec<FastHead>,
    pub(crate) inc_slots: Vec<FastSlot>,
}

impl FastSnap {
    pub(crate) fn from_agent(ag: &UnifiedDynAgent) -> Self {
        use serde::Serialize;
        let mut s = Self::default();
        ag.serialize(&mut s).expect("fast serialize");
        s
    }

    pub(crate) fn raw_rewards(&self, ag: &UnifiedDynAgent) -> Vec<f64> {
        let mut phi = Vec::with_capacity(1 + self.ext_active_ids.len());
        phi.push(1.0);
        for &id in &self.ext_active_ids {
            phi.push(ag.unit_state(id).unwrap_or(0.0));
        }
        self.r_core
            .iter()
            .map(|h| h.w.iter().zip(phi.iter()).map(|(wi, xi)| wi * xi).sum())
            .collect()
    }

    pub(crate) fn inc_gamma(&self, uid: u64, act: usize) -> f64 {
        self.inc_slots
            .iter()
            .find(|s| s.unit_id == uid)
            .and_then(|s| s.gamma.get(act).copied())
            .unwrap_or(1.0)
    }

    pub(crate) fn eval_inc_cal_rv(
        &self,
        rv: &isla_core::dynamics::RolloutView<'_>,
        act: usize,
    ) -> f64 {
        let Some(h) = self.r_core.get(act) else {
            return 0.0;
        };
        let mut s = h.w.first().copied().unwrap_or(0.0);
        for (idx, &id) in self.ext_active_ids.iter().enumerate() {
            let x = rv.unit_state(id).unwrap_or(0.0);
            let w = h.w.get(1 + idx).copied().unwrap_or(0.0);
            s += self.inc_gamma(id, act) * w * x;
        }
        s
    }
}

impl SerializeStruct for &mut FastSnap {
    type Ok = ();
    type Error = serde_json::Error;
    fn serialize_field<T: ?Sized + serde::Serialize>(
        &mut self,
        k: &'static str,
        v: &T,
    ) -> Result<(), Self::Error> {
        match k {
            "model" | "dormant" => v.serialize(&mut **self)?,
            "ext_active_ids" => {
                self.ext_active_ids = serde_json::from_slice(&serde_json::to_vec(v)?)?;
            }
            "r_core" => {
                self.r_core = serde_json::from_slice(&serde_json::to_vec(v)?)?;
            }
            "inc_slots" => {
                self.inc_slots = serde_json::from_slice(&serde_json::to_vec(v)?)?;
            }
            _ => {}
        }
        Ok(())
    }
    fn end(self) -> Result<(), Self::Error> {
        Ok(())
    }
}

macro_rules! fast_never_scalar {
    ($($name:ident : $t:ty),*) => {
        $(fn $name(self, _: $t) -> Result<(), serde_json::Error> { unreachable!() })*
    };
}

impl Serializer for &mut FastSnap {
    type Ok = ();
    type Error = serde_json::Error;
    type SerializeStruct = Self;
    type SerializeSeq = Impossible<(), Self::Error>;
    type SerializeTuple = Impossible<(), Self::Error>;
    type SerializeTupleStruct = Impossible<(), Self::Error>;
    type SerializeTupleVariant = Impossible<(), Self::Error>;
    type SerializeMap = Impossible<(), Self::Error>;
    type SerializeStructVariant = Impossible<(), Self::Error>;

    fn serialize_struct(self, _: &'static str, _: usize) -> Result<Self, Self::Error> {
        Ok(self)
    }
    fast_never_scalar!(
        serialize_bool: bool,
        serialize_i8: i8,
        serialize_i16: i16,
        serialize_i32: i32,
        serialize_i64: i64,
        serialize_u8: u8,
        serialize_u16: u16,
        serialize_u32: u32,
        serialize_u64: u64,
        serialize_f32: f32,
        serialize_f64: f64,
        serialize_char: char,
        serialize_str: &str,
        serialize_bytes: &[u8],
        serialize_unit_struct: &'static str
    );
    fn serialize_unit(self) -> Result<(), Self::Error> {
        unreachable!()
    }
    fn serialize_none(self) -> Result<(), Self::Error> {
        unreachable!()
    }
    fn serialize_some<T: ?Sized + serde::Serialize>(self, _: &T) -> Result<(), Self::Error> {
        unreachable!()
    }
    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
    ) -> Result<(), Self::Error> {
        unreachable!()
    }
    fn serialize_newtype_struct<T: ?Sized + serde::Serialize>(
        self,
        _: &'static str,
        _: &T,
    ) -> Result<(), Self::Error> {
        unreachable!()
    }
    fn serialize_newtype_variant<T: ?Sized + serde::Serialize>(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: &T,
    ) -> Result<(), Self::Error> {
        unreachable!()
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        unreachable!()
    }
    fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, Self::Error> {
        unreachable!()
    }
    fn serialize_tuple_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        unreachable!()
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        unreachable!()
    }
    fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        unreachable!()
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        unreachable!()
    }
}

// ============================================================================
// Exact Observatory RNG, Physics, and 3-Step Auto MPC (Bit-Exact Match)
// ============================================================================

#[inline]
pub(crate) fn rng_u64(state: &mut u64) -> u64 {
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
pub(crate) fn rng_f64(state: &mut u64) -> f64 {
    ((rng_u64(state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
pub(crate) fn rng_sign(state: &mut u64) -> f64 {
    if (rng_u64(state) & 1) == 0 { -1.0 } else { 1.0 }
}

pub(crate) fn make_whole_organism(seed: u64, dormant_mode: DormantMode) -> UnifiedDynAgent {
    let mut cfg = UnifiedDynConfig::new(6, 2, seed);
    cfg.substeps = 2;
    cfg.max_units = 32;
    cfg.max_active_units = 6;
    cfg.predict_obs = true;
    cfg.enable_gating = true;
    cfg.enable_evolution = true;
    cfg.enable_residual_nomination = true;
    cfg.enable_second_order_nomination = true;
    cfg.enable_dormant_retention = true;
    cfg.enable_action_value = true;
    cfg.enable_predictive_survival = true;
    cfg.enable_predictive_baseline = true;
    cfg.enable_adaptive_rls = true;
    cfg.enable_adaptive_alpha = true;
    cfg.enable_directional_forgetting = true;
    cfg.enable_latent_discovery = true;
    cfg.dormant_mode = dormant_mode;
    UnifiedDynAgent::new(cfg)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct BodyParams {
    pub(crate) gamma_v: f64,
    pub(crate) gamma_p: f64,
    pub(crate) act_gain: f64,
    pub(crate) act_sign: f64,
    pub(crate) goal: f64,
    pub(crate) sensor_shift: f64,
    pub(crate) noise_uni: f64,
    pub(crate) kick_prob: f64,
    pub(crate) kick_amp: f64,
}

impl BodyParams {
    pub(crate) fn cozy() -> Self {
        Self {
            gamma_v: 0.85,
            gamma_p: 0.88,
            act_gain: 0.12,
            act_sign: 1.0,
            goal: 0.40,
            sensor_shift: 0.0,
            noise_uni: 0.02,
            kick_prob: 0.0,
            kick_amp: 0.0,
        }
    }

    pub(crate) fn standard() -> Self {
        Self {
            gamma_v: 0.85,
            gamma_p: 0.88,
            act_gain: 0.12,
            act_sign: 1.0,
            goal: 0.40,
            sensor_shift: 0.0,
            noise_uni: 0.04,
            kick_prob: 1.0 / 32.0,
            kick_amp: 0.25,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct BodyState {
    pub(crate) p: f64,
    pub(crate) v: f64,
    pub(crate) cue: f64,
    pub(crate) cue_timer: u64,
    pub(crate) rng: u64,
}

impl BodyState {
    pub(crate) fn new(seed: u64) -> Self {
        let mut rng = seed ^ 0xa5a5_5a5a_1234_5678;
        let cue = rng_sign(&mut rng);
        let cue_timer = 16 + (rng_u64(&mut rng) % 33);
        Self {
            p: 0.0,
            v: 0.0,
            cue,
            cue_timer,
            rng,
        }
    }

    pub(crate) fn step_physics(&mut self, act: usize, bp: &BodyParams) -> (f64, f64, f64) {
        let u = if act == 1 { 1.0 } else { -1.0 };
        let kick = if bp.kick_prob > 0.0 && rng_f64(&mut self.rng) < bp.kick_prob {
            bp.kick_amp * rng_sign(&mut self.rng)
        } else {
            0.0
        };
        let noise = bp.noise_uni * (2.0 * rng_f64(&mut self.rng) - 1.0);
        self.v = (bp.gamma_v * self.v + bp.act_gain * bp.act_sign * u + kick).clamp(-1.0, 1.0);
        self.p = (bp.gamma_p * self.p + 0.12 * self.v + noise).clamp(-1.0, 1.0);
        self.cue_timer = self.cue_timer.saturating_sub(1);
        if self.cue_timer == 0 {
            self.cue = rng_sign(&mut self.rng);
            self.cue_timer = 16 + (rng_u64(&mut self.rng) % 33);
        }
        let r = (1.0 - 2.0 * (self.p - bp.goal).powi(2)).clamp(0.0, 1.0);
        ((self.p + bp.sensor_shift).clamp(-1.0, 1.0), self.v, r)
    }
}

pub(crate) fn mpc_action_dist(
    ag: &UnifiedDynAgent,
    mode: RolloutMode,
) -> ([f64; 2], [f64; 2], i32) {
    let mut best_by_a0 = [f64::NEG_INFINITY; 2];
    for a0 in 0..2 {
        for a1 in 0..2 {
            for a2 in 0..2 {
                let mut rv = ag.start_rollout_mode(mode);
                let s0 = rv.step(a0);
                let s1 = rv.step(a1);
                let s2 = rv.step(a2);
                let val = s0.pred_reward + 0.9 * s1.pred_reward + 0.81 * s2.pred_reward;
                if val.is_finite() && val > best_by_a0[a0] {
                    best_by_a0[a0] = val;
                }
            }
        }
    }
    if (best_by_a0[0] - best_by_a0[1]).abs() <= 1e-12
        || !best_by_a0[0].is_finite()
        || !best_by_a0[1].is_finite()
    {
        ([0.5, 0.5], best_by_a0, 0)
    } else if best_by_a0[1] > best_by_a0[0] {
        ([0.5 * EPS_EXPLORE, 1.0 - 0.5 * EPS_EXPLORE], best_by_a0, 1)
    } else {
        ([1.0 - 0.5 * EPS_EXPLORE, 0.5 * EPS_EXPLORE], best_by_a0, -1)
    }
}

pub(crate) fn act_mpc_auto_step(ag: &UnifiedDynAgent, prng: &mut u64) -> (usize, [f64; 2]) {
    let (probs, _, greedy) = mpc_action_dist(ag, RolloutMode::Auto);
    let act = if greedy == 0 {
        (rng_u64(prng) & 1) as usize
    } else if rng_f64(prng) < probs[0] {
        0
    } else {
        1
    };
    (act, probs)
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum EarlyLife {
    CozySuccess = 1,
    CompositionalScaffold = 4,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum UnseenFuture {
    ShiftedInertial = 0,
    TrapThenStorm = 1,
    PureNoise = 2,
    Bootstrap4Way = 4,
    ChannelTransplant = 5,
}

#[derive(Clone, Debug)]
pub(crate) struct FutureEnv {
    pub(crate) future: UnseenFuture,
    pub(crate) body: BodyState,
    pub(crate) erng: u64,
    pub(crate) prng: u64,
    pub(crate) obs: [f64; 6],
    pub(crate) t: usize,
}

impl FutureEnv {
    pub(crate) fn new(seed: u64, future: UnseenFuture) -> Self {
        let body = BodyState::new(seed * 73856093 + (future as u64) * 19349663 + 101);
        let mut erng = seed * 83492791 + (future as u64) * 2971215073 + 313;
        let prng = seed * 49979687 + (future as u64) * 15485863 + 577;
        // Verbatim RNG draw sequence of `life_history_observatory.rs:625-652`!
        let mut obs = [
            0.0,
            0.0,
            rng_sign(&mut erng),
            rng_sign(&mut erng),
            rng_sign(&mut erng),
            rng_sign(&mut erng),
        ];
        if matches!(future, UnseenFuture::ChannelTransplant) {
            obs = [
                rng_sign(&mut erng),
                rng_sign(&mut erng),
                rng_sign(&mut erng),
                0.0,
                0.0,
                rng_sign(&mut erng),
            ];
        } else if matches!(future, UnseenFuture::PureNoise) {
            obs = [
                2.0 * rng_f64(&mut erng) - 1.0,
                2.0 * rng_f64(&mut erng) - 1.0,
                rng_sign(&mut erng),
                rng_sign(&mut erng),
                rng_sign(&mut erng),
                rng_sign(&mut erng),
            ];
        }
        Self {
            future,
            body,
            erng,
            prng,
            obs,
            t: 0,
        }
    }

    pub(crate) fn step_env(&mut self, act: usize) -> ([f64; 6], f64) {
        let t = self.t;
        self.t += 1;
        let u_act = if act == 1 { 1.0 } else { -1.0 };
        let (next_obs, r) = match self.future {
            UnseenFuture::ShiftedInertial => {
                let mut bp = BodyParams::standard();
                bp.gamma_v = 0.90;
                bp.act_sign = -1.0;
                bp.sensor_shift = -0.22;
                bp.goal = if t < 2048 { 0.45 } else { -0.45 };
                let (op, ov, r) = self.body.step_physics(act, &bp);
                (
                    [
                        op,
                        ov,
                        rng_sign(&mut self.erng),
                        rng_sign(&mut self.erng),
                        rng_sign(&mut self.erng),
                        rng_sign(&mut self.erng),
                    ],
                    r,
                )
            }
            UnseenFuture::TrapThenStorm => {
                let mut bp = BodyParams::cozy();
                bp.act_sign = -1.0;
                bp.goal = -0.40;
                if (2048..2432).contains(&t) {
                    bp.noise_uni = 0.14;
                    bp.kick_prob = 0.30;
                    bp.kick_amp = 0.45;
                }
                let (op, ov, r) = self.body.step_physics(act, &bp);
                (
                    [
                        op,
                        ov,
                        rng_sign(&mut self.erng),
                        rng_sign(&mut self.erng),
                        rng_sign(&mut self.erng),
                        rng_sign(&mut self.erng),
                    ],
                    r,
                )
            }
            UnseenFuture::PureNoise => {
                let no = [
                    2.0 * rng_f64(&mut self.erng) - 1.0,
                    2.0 * rng_f64(&mut self.erng) - 1.0,
                    rng_sign(&mut self.erng),
                    rng_sign(&mut self.erng),
                    rng_sign(&mut self.erng),
                    rng_sign(&mut self.erng),
                ];
                let r = if (rng_u64(&mut self.erng) & 1) == 0 {
                    0.0
                } else {
                    1.0
                };
                (no, r)
            }
            UnseenFuture::Bootstrap4Way => {
                let bp = BodyParams::standard();
                let (op, ov, _) = self.body.step_physics(act, &bp);
                let r = 0.5 + 0.5 * u_act * (self.obs[2] * self.obs[3] * self.obs[4] * self.obs[5]);
                (
                    [
                        op,
                        ov,
                        rng_sign(&mut self.erng),
                        rng_sign(&mut self.erng),
                        rng_sign(&mut self.erng),
                        rng_sign(&mut self.erng),
                    ],
                    r,
                )
            }
            UnseenFuture::ChannelTransplant => {
                let bp = BodyParams::standard();
                let (op, ov, r) = self.body.step_physics(act, &bp);
                (
                    [
                        rng_sign(&mut self.erng),
                        rng_sign(&mut self.erng),
                        rng_sign(&mut self.erng),
                        op,
                        ov,
                        rng_sign(&mut self.erng),
                    ],
                    r,
                )
            }
        };
        self.obs = next_obs;
        (next_obs, r)
    }
}

pub(crate) fn run_early_life_exact(seed: u64, life: EarlyLife) -> UnifiedDynAgent {
    let mut ag = make_whole_organism(seed, DormantMode::MetaLearned);
    let mut body = BodyState::new(seed * 99991 + (life as u64) * 31 + 7);
    let mut erng = seed * 6364136223846793005u64.wrapping_add((life as u64) * 1009 + 17);
    let mut prng = seed * 31337 + (life as u64) * 97 + 19;

    let mut obs = [
        0.0,
        0.0,
        rng_sign(&mut erng),
        rng_sign(&mut erng),
        rng_sign(&mut erng),
        rng_sign(&mut erng),
    ];
    ag.step_observe(&obs, None);

    for t in 0..EARLY_STEPS {
        let (act, probs) = act_mpc_auto_step(&ag, &mut prng);
        let u_act = if act == 1 { 1.0 } else { -1.0 };
        let (next_obs, r) = match life {
            EarlyLife::CozySuccess => {
                let bp = BodyParams::cozy();
                let (op, ov, r) = body.step_physics(act, &bp);
                (
                    [
                        op,
                        ov,
                        rng_sign(&mut erng),
                        rng_sign(&mut erng),
                        rng_sign(&mut erng),
                        rng_sign(&mut erng),
                    ],
                    r,
                )
            }
            EarlyLife::CompositionalScaffold => {
                let mut bp = BodyParams::standard();
                if (12288..14336).contains(&t) {
                    bp.goal = -0.40;
                }
                let (op, ov, r_track) = body.step_physics(act, &bp);
                let r = match t {
                    0..3072 => r_track,
                    3072..7168 => 0.5 + 0.5 * u_act * (obs[2] * obs[3]),
                    7168..12288 => 0.5 + 0.5 * u_act * (obs[2] * obs[3] * obs[4]),
                    12288..14336 => r_track,
                    _ => 0.5 + 0.5 * u_act * (obs[2] * obs[3]),
                };
                (
                    [
                        op,
                        ov,
                        rng_sign(&mut erng),
                        rng_sign(&mut erng),
                        rng_sign(&mut erng),
                        rng_sign(&mut erng),
                    ],
                    r,
                )
            }
        };
        ag.step_transition_with_policy(act, Some(&probs), r, &next_obs, false, true);
        obs = next_obs;
    }
    ag
}

pub(crate) fn advance_future_to(
    seed: u64,
    base: &UnifiedDynAgent,
    future: UnseenFuture,
    steps: usize,
) -> (UnifiedDynAgent, FutureEnv) {
    let mut ag = base.clone();
    let mut env = FutureEnv::new(seed, future);
    for _ in 0..steps {
        let (act, probs) = act_mpc_auto_step(&ag, &mut env.prng);
        let (next_obs, r) = env.step_env(act);
        ag.step_transition_with_policy(act, Some(&probs), r, &next_obs, false, true);
    }
    (ag, env)
}

// ============================================================================
// Linear Algebra & Full JSON State Transformation Helpers
// ============================================================================

pub(crate) fn to_json(ag: &UnifiedDynAgent) -> Value {
    let bytes = save_bytes(ag).expect("save_bytes");
    serde_json::from_slice(&bytes).expect("parse agent json")
}

pub(crate) fn from_json(v: &Value) -> UnifiedDynAgent {
    let bytes = serde_json::to_vec(v).expect("encode agent json");
    load_bytes(&bytes).expect("load_bytes")
}

pub(crate) fn as_f64_vec(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("f64 array")
        .iter()
        .map(|x| x.as_f64().expect("f64 elem"))
        .collect()
}

pub(crate) fn as_u64_vec(v: &Value) -> Vec<u64> {
    v.as_array()
        .expect("u64 array")
        .iter()
        .map(|x| x.as_u64().expect("u64 elem"))
        .collect()
}

pub(crate) fn set_f64_vec(dst: &mut Value, vals: &[f64]) {
    *dst = Value::Array(vals.iter().map(|&x| json!(x)).collect());
}

pub(crate) fn set_u64_vec(dst: &mut Value, vals: &[u64]) {
    *dst = Value::Array(vals.iter().map(|&x| json!(x)).collect());
}

pub(crate) fn mat_inv(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut aug = vec![0.0; n * 2 * n];
    for i in 0..n {
        for j in 0..n {
            aug[i * 2 * n + j] = a[i * n + j];
        }
        aug[i * 2 * n + n + i] = 1.0;
    }
    for col in 0..n {
        let mut piv = col;
        let mut best = aug[col * 2 * n + col].abs();
        for r in (col + 1)..n {
            let v = aug[r * 2 * n + col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best < 1e-15 || !best.is_finite() {
            return None;
        }
        if piv != col {
            for c in 0..(2 * n) {
                aug.swap(col * 2 * n + c, piv * 2 * n + c);
            }
        }
        let inv_p = 1.0 / aug[col * 2 * n + col];
        for c in 0..(2 * n) {
            aug[col * 2 * n + c] *= inv_p;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let f = aug[r * 2 * n + col];
            if f != 0.0 {
                for c in 0..(2 * n) {
                    aug[r * 2 * n + c] -= f * aug[col * 2 * n + c];
                }
            }
        }
    }
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = aug[i * 2 * n + n + j];
        }
    }
    Some(out)
}

pub(crate) fn mat_mul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            let aip = a[i * k + p];
            for j in 0..n {
                out[i * n + j] += aip * b[p * n + j];
            }
        }
    }
    out
}

pub(crate) fn mat_transpose(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * m];
    for i in 0..m {
        for j in 0..n {
            out[j * m + i] = a[i * n + j];
        }
    }
    out
}

pub(crate) fn mat_vec(a: &[f64], x: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m];
    for i in 0..m {
        let mut s = 0.0;
        for j in 0..n {
            s += a[i * n + j] * x[j];
        }
        out[i] = s;
    }
    out
}

pub(crate) fn permute_lin_rls(obj: &mut Value, perm: &[usize]) {
    let d = obj["dim"].as_u64().unwrap() as usize;
    if d != perm.len() {
        return;
    }
    let w_old = as_f64_vec(&obj["w"]);
    let h_old = as_f64_vec(&obj["h"]);
    let cs_old = as_f64_vec(&obj["col_scale"]);
    let p_old = as_f64_vec(&obj["p"]);
    let w_new: Vec<f64> = perm.iter().map(|&o| w_old[o]).collect();
    let h_new: Vec<f64> = perm.iter().map(|&o| h_old[o]).collect();
    let cs_new: Vec<f64> = if cs_old.len() == d {
        perm.iter().map(|&o| cs_old[o]).collect()
    } else {
        cs_old
    };
    let mut p_new = vec![0.0; d * d];
    for ni in 0..d {
        for nj in 0..d {
            p_new[ni * d + nj] = p_old[perm[ni] * d + perm[nj]];
        }
    }
    set_f64_vec(&mut obj["w"], &w_new);
    set_f64_vec(&mut obj["h"], &h_new);
    set_f64_vec(&mut obj["col_scale"], &cs_new);
    set_f64_vec(&mut obj["p"], &p_new);
}

pub(crate) fn permute_proj_cov(obj: &mut Value, perm: &[usize]) {
    let d = obj["dim"].as_u64().unwrap() as usize;
    if d != perm.len() {
        return;
    }
    let p_old = as_f64_vec(&obj["p"]);
    let mut p_new = vec![0.0; d * d];
    for ni in 0..d {
        for nj in 0..d {
            p_new[ni * d + nj] = p_old[perm[ni] * d + perm[nj]];
        }
    }
    set_f64_vec(&mut obj["p"], &p_new);
}

pub(crate) fn apply_permutation_selective(
    ag: &UnifiedDynAgent,
    rev_basis: bool,
    rev_units: bool,
    rev_dormant_entries: bool,
    rev_rt: bool,
) -> UnifiedDynAgent {
    let mut v = to_json(ag);
    if rev_basis {
        let ext_old = as_u64_vec(&v["model"]["ext_active_ids"]);
        let act_old = as_u64_vec(&v["model"]["active_ids"]);
        let m = ext_old.len();
        let a_len = act_old.len();

        let mut ext_new = ext_old;
        ext_new.reverse();
        let mut act_new = act_old;
        act_new.reverse();

        let mut ext_perm = vec![0usize; 1 + m];
        for ni in 0..m {
            ext_perm[1 + ni] = 1 + (m - 1 - ni);
        }
        let mut act_perm = vec![0usize; 1 + a_len];
        for ni in 0..a_len {
            act_perm[1 + ni] = 1 + (a_len - 1 - ni);
        }

        set_u64_vec(&mut v["model"]["ext_active_ids"], &ext_new);
        set_u64_vec(&mut v["model"]["active_ids"], &act_new);

        for head in v["model"]["r_core"].as_array_mut().unwrap() {
            permute_lin_rls(head, &ext_perm);
        }
        for head in v["model"]["u_core"].as_array_mut().unwrap() {
            permute_lin_rls(head, &ext_perm);
        }
        permute_lin_rls(&mut v["model"]["v_state"], &ext_perm);
        for row in v["model"]["obs_core"].as_array_mut().unwrap() {
            for head in row.as_array_mut().unwrap() {
                permute_lin_rls(head, &ext_perm);
            }
        }
        for row in v["model"]["state_core"].as_array_mut().unwrap() {
            let arr = row.as_array_mut().unwrap();
            if arr.len() == a_len {
                arr.reverse();
                for head in arr.iter_mut() {
                    permute_lin_rls(head, &act_perm);
                }
            }
        }
        for u in v["model"]["units"].as_array_mut().unwrap() {
            let q = as_f64_vec(&u["q_proj"]);
            if q.len() == 1 + m {
                let q_new: Vec<f64> = ext_perm.iter().map(|&o| q[o]).collect();
                set_f64_vec(&mut u["q_proj"], &q_new);
            }
            permute_proj_cov(&mut u["phi_proj"], &ext_perm);
        }
        if let Some(slots) = v["model"]["dormant"]["inc_slots"].as_array_mut() {
            slots.reverse();
        }
        if let Some(snap) = v["arbiter_ticket"]
            .as_object_mut()
            .and_then(|t| t.get_mut("frozen_snap"))
        {
            let s_ext = as_u64_vec(&snap["ext_active_ids"]);
            let s_act = as_u64_vec(&snap["active_ids"]);
            let sm = s_ext.len();
            let sa = s_act.len();
            let mut s_ext_new = s_ext;
            s_ext_new.reverse();
            let mut s_act_new = s_act;
            s_act_new.reverse();
            let mut sp_ext = vec![0usize; 1 + sm];
            for ni in 0..sm {
                sp_ext[1 + ni] = 1 + (sm - 1 - ni);
            }
            let mut sp_act = vec![0usize; 1 + sa];
            for ni in 0..sa {
                sp_act[1 + ni] = 1 + (sa - 1 - ni);
            }
            set_u64_vec(&mut snap["ext_active_ids"], &s_ext_new);
            set_u64_vec(&mut snap["active_ids"], &s_act_new);
            for head in snap["r_core"].as_array_mut().unwrap() {
                permute_lin_rls(head, &sp_ext);
            }
            for row in snap["obs_core"].as_array_mut().unwrap() {
                for head in row.as_array_mut().unwrap() {
                    permute_lin_rls(head, &sp_ext);
                }
            }
            for row in snap["state_core"].as_array_mut().unwrap() {
                let arr = row.as_array_mut().unwrap();
                if arr.len() == sa {
                    arr.reverse();
                    for head in arr.iter_mut() {
                        permute_lin_rls(head, &sp_act);
                    }
                }
            }
        }
    }
    if rev_units {
        v["model"]["units"].as_array_mut().unwrap().reverse();
    }
    if rev_dormant_entries && let Some(entries) = v["model"]["dormant"]["entries"].as_array_mut() {
        entries.reverse();
    }
    if rev_rt {
        v["rt"]["states"].as_array_mut().unwrap().reverse();
        v["rt"]["v_states"].as_array_mut().unwrap().reverse();
        v["rt"]["last_gates"].as_array_mut().unwrap().reverse();
    }
    from_json(&v)
}

pub(crate) fn apply_basis_permutation(
    ag: &UnifiedDynAgent,
    reverse_units: bool,
) -> UnifiedDynAgent {
    apply_permutation_selective(ag, true, reverse_units, reverse_units, reverse_units)
}

pub(crate) fn apply_naive_ext_reverse(ag: &UnifiedDynAgent) -> UnifiedDynAgent {
    let mut v = to_json(ag);
    let mut ext_new = as_u64_vec(&v["model"]["ext_active_ids"]);
    ext_new.reverse();
    set_u64_vec(&mut v["model"]["ext_active_ids"], &ext_new);
    from_json(&v)
}

pub(crate) fn transform_lin_rls_covariant(
    obj: &mut Value,
    t_inv_t: &[f64],
    d: usize,
    diag_scales: Option<&[f64]>,
) {
    let dim = obj["dim"].as_u64().unwrap() as usize;
    assert_eq!(dim, d);
    let w_old = as_f64_vec(&obj["w"]);
    let h_old = as_f64_vec(&obj["h"]);
    let p_old = as_f64_vec(&obj["p"]);
    let t_inv = mat_transpose(t_inv_t, d, d);

    let w_new = mat_vec(t_inv_t, &w_old, d, d);
    let h_new = mat_vec(t_inv_t, &h_old, d, d);
    let tmp = mat_mul(t_inv_t, &p_old, d, d, d);
    let p_new = mat_mul(&tmp, &t_inv, d, d, d);

    set_f64_vec(&mut obj["w"], &w_new);
    set_f64_vec(&mut obj["h"], &h_new);
    set_f64_vec(&mut obj["p"], &p_new);
    if let Some(ds) = diag_scales {
        let mut cs = as_f64_vec(&obj["col_scale"]);
        if cs.len() != d {
            cs = vec![1.0; d];
        }
        for i in 0..d {
            cs[i] *= ds[i];
        }
        set_f64_vec(&mut obj["col_scale"], &cs);
    }
}

pub(crate) fn merge_lin_rls_cols(
    obj: &mut Value,
    keep_col: usize,
    drop_col: usize,
    sign: f64,
    info_space_merge: bool,
) {
    let d = obj["dim"].as_u64().unwrap() as usize;
    assert!(keep_col < d && drop_col < d && keep_col != drop_col);
    let d_new = d - 1;
    let ridge = obj["ridge"].as_f64().unwrap();
    let w_old = as_f64_vec(&obj["w"]);
    let h_old = as_f64_vec(&obj["h"]);
    let cs_old = as_f64_vec(&obj["col_scale"]);
    let p_old = as_f64_vec(&obj["p"]);

    let mut old_to_new = vec![usize::MAX; d];
    let mut k = 0usize;
    for i in 0..d {
        if i != drop_col {
            old_to_new[i] = k;
            k += 1;
        }
    }
    let keep_new = old_to_new[keep_col];
    let mut m_mat = vec![0.0; d * d_new];
    for i in 0..d {
        if i == drop_col {
            m_mat[i * d_new + keep_new] = sign;
        } else {
            m_mat[i * d_new + old_to_new[i]] = 1.0;
        }
    }
    let m_t = mat_transpose(&m_mat, d, d_new);
    let w_new = mat_vec(&m_t, &w_old, d_new, d);
    let h_new = mat_vec(&m_t, &h_old, d_new, d);
    let mut cs_new = Vec::with_capacity(d_new);
    for i in 0..d {
        if i != drop_col {
            cs_new.push(cs_old.get(i).copied().unwrap_or(1.0));
        }
    }
    let p_new = if let Some(mut r_old) = mat_inv(&p_old, d) {
        if !info_space_merge {
            for i in 0..d {
                r_old[i * d + i] -= ridge;
            }
        }
        let tmp = mat_mul(&m_t, &r_old, d_new, d, d);
        let mut r_new = mat_mul(&tmp, &m_mat, d_new, d, d_new);
        if !info_space_merge {
            for i in 0..d_new {
                r_new[i * d_new + i] += ridge;
            }
        }
        mat_inv(&r_new, d_new).unwrap_or_else(|| {
            let mut fb = vec![0.0; d_new * d_new];
            for i in 0..d_new {
                fb[i * d_new + i] = 1.0 / ridge;
            }
            fb
        })
    } else {
        let mut fb = vec![0.0; d_new * d_new];
        for i in 0..d_new {
            fb[i * d_new + i] = 1.0 / ridge;
        }
        fb
    };

    obj["dim"] = json!(d_new);
    set_f64_vec(&mut obj["w"], &w_new);
    set_f64_vec(&mut obj["h"], &h_new);
    set_f64_vec(&mut obj["col_scale"], &cs_new);
    set_f64_vec(&mut obj["p"], &p_new);
}

pub(crate) fn merge_proj_cov_cols(obj: &mut Value, keep_col: usize, drop_col: usize, sign: f64) {
    let d = obj["dim"].as_u64().unwrap() as usize;
    if d <= 1 || keep_col >= d || drop_col >= d || keep_col == drop_col {
        return;
    }
    let d_new = d - 1;
    let ridge = obj["ridge"].as_f64().unwrap();
    let p_old = as_f64_vec(&obj["p"]);
    let mut old_to_new = vec![usize::MAX; d];
    let mut k = 0usize;
    for i in 0..d {
        if i != drop_col {
            old_to_new[i] = k;
            k += 1;
        }
    }
    let keep_new = old_to_new[keep_col];
    let mut m_mat = vec![0.0; d * d_new];
    for i in 0..d {
        if i == drop_col {
            m_mat[i * d_new + keep_new] = sign;
        } else {
            m_mat[i * d_new + old_to_new[i]] = 1.0;
        }
    }
    let m_t = mat_transpose(&m_mat, d, d_new);
    let p_new = if let Some(r_old) = mat_inv(&p_old, d) {
        let tmp = mat_mul(&m_t, &r_old, d_new, d, d);
        let r_new = mat_mul(&tmp, &m_mat, d_new, d, d_new);
        mat_inv(&r_new, d_new).unwrap_or_else(|| {
            let mut fb = vec![0.0; d_new * d_new];
            for i in 0..d_new {
                fb[i * d_new + i] = 1.0 / ridge;
            }
            fb
        })
    } else {
        let mut fb = vec![0.0; d_new * d_new];
        for i in 0..d_new {
            fb[i * d_new + i] = 1.0 / ridge;
        }
        fb
    };
    obj["dim"] = json!(d_new);
    set_f64_vec(&mut obj["p"], &p_new);
}

pub(crate) fn merge_active_pair(
    ag: &UnifiedDynAgent,
    keep_id: u64,
    drop_id: u64,
    sign: f64,
    info_space_merge: bool,
    gamma_strategy: &str,
) -> UnifiedDynAgent {
    let mut v = to_json(ag);
    let ext_old = as_u64_vec(&v["model"]["ext_active_ids"]);
    let act_old = as_u64_vec(&v["model"]["active_ids"]);
    let keep_ext = ext_old.iter().position(|&id| id == keep_id).unwrap();
    let drop_ext = ext_old.iter().position(|&id| id == drop_id).unwrap();
    let keep_act = act_old.iter().position(|&id| id == keep_id).unwrap();
    let drop_act = act_old.iter().position(|&id| id == drop_id).unwrap();

    let act_dim = v["model"]["cfg"]["act_dim"].as_u64().unwrap() as usize;
    let mut pre_w_keep = vec![0.0; act_dim];
    let mut pre_w_drop = vec![0.0; act_dim];
    for a in 0..act_dim {
        let w = as_f64_vec(&v["model"]["r_core"][a]["w"]);
        pre_w_keep[a] = w[1 + keep_ext];
        pre_w_drop[a] = w[1 + drop_ext];
    }

    let mut ext_new = ext_old.clone();
    ext_new.remove(drop_ext);
    let mut act_new = act_old.clone();
    act_new.remove(drop_act);
    set_u64_vec(&mut v["model"]["ext_active_ids"], &ext_new);
    set_u64_vec(&mut v["model"]["active_ids"], &act_new);

    for head in v["model"]["r_core"].as_array_mut().unwrap() {
        merge_lin_rls_cols(head, 1 + keep_ext, 1 + drop_ext, sign, info_space_merge);
    }
    for head in v["model"]["u_core"].as_array_mut().unwrap() {
        merge_lin_rls_cols(head, 1 + keep_ext, 1 + drop_ext, sign, info_space_merge);
    }
    if v["model"]["v_state"]["dim"].as_u64().unwrap() as usize == 1 + ext_old.len() {
        merge_lin_rls_cols(
            &mut v["model"]["v_state"],
            1 + keep_ext,
            1 + drop_ext,
            sign,
            info_space_merge,
        );
    }
    for row in v["model"]["obs_core"].as_array_mut().unwrap() {
        for head in row.as_array_mut().unwrap() {
            merge_lin_rls_cols(head, 1 + keep_ext, 1 + drop_ext, sign, info_space_merge);
        }
    }
    for row in v["model"]["state_core"].as_array_mut().unwrap() {
        let arr = row.as_array_mut().unwrap();
        if arr.len() == act_old.len() {
            arr.remove(drop_act);
            for head in arr.iter_mut() {
                merge_lin_rls_cols(head, 1 + keep_act, 1 + drop_act, sign, info_space_merge);
            }
        }
    }

    if let Some(slots) = v["model"]["dormant"]["inc_slots"].as_array_mut() {
        let g_keep = slots
            .iter()
            .find(|s| s["unit_id"].as_u64() == Some(keep_id))
            .map(|s| as_f64_vec(&s["gamma"]))
            .unwrap_or_else(|| vec![1.0; act_dim]);
        let g_drop = slots
            .iter()
            .find(|s| s["unit_id"].as_u64() == Some(drop_id))
            .map(|s| as_f64_vec(&s["gamma"]))
            .unwrap_or_else(|| vec![1.0; act_dim]);

        slots.retain(|s| s["unit_id"].as_u64() != Some(drop_id));
        if let Some(sk) = slots
            .iter_mut()
            .find(|s| s["unit_id"].as_u64() == Some(keep_id))
        {
            let mut g_new = vec![1.0; act_dim];
            for a in 0..act_dim {
                g_new[a] = match gamma_strategy {
                    "keep" => g_keep[a],
                    "avg" => 0.5 * (g_keep[a] + g_drop[a]),
                    "eff_clamped" => {
                        let w_sum = pre_w_keep[a] + sign * pre_w_drop[a];
                        let w_cal = g_keep[a] * pre_w_keep[a] + sign * g_drop[a] * pre_w_drop[a];
                        if w_sum.abs() > 1e-12 {
                            (w_cal / w_sum).clamp(0.0, 1.0)
                        } else {
                            0.5 * (g_keep[a] + g_drop[a])
                        }
                    }
                    _ => g_keep[a],
                };
            }
            set_f64_vec(&mut sk["gamma"], &g_new);
        }
    }
    if let Some(entries) = v["model"]["dormant"]["entries"].as_array_mut() {
        entries.retain(|e| e["unit_id"].as_u64() != Some(drop_id));
    }
    if let Some(ret) = v["model"]["dormant"]["active_returnees"].as_array_mut() {
        ret.retain(|id| id.as_u64() != Some(drop_id));
    }

    let bg_old = as_u64_vec(&v["model"]["bg_ids"]);
    if bg_old.contains(&drop_id) {
        let mut bg_new = bg_old;
        bg_new.retain(|&id| id != drop_id);
        set_u64_vec(&mut v["model"]["bg_ids"], &bg_new);
        let d_bg = 1 + bg_new.len();
        v["model"]["v_bg"]["dim"] = json!(d_bg);
        set_f64_vec(&mut v["model"]["v_bg"]["w"], &vec![0.0; d_bg]);
        set_f64_vec(&mut v["model"]["v_bg"]["h"], &vec![0.0; d_bg]);
        set_f64_vec(&mut v["model"]["v_bg"]["col_scale"], &vec![1.0; d_bg]);
        let mut p_bg = vec![0.0; d_bg * d_bg];
        let ridge = v["model"]["v_bg"]["ridge"].as_f64().unwrap();
        for i in 0..d_bg {
            p_bg[i * d_bg + i] = 1.0 / ridge;
        }
        set_f64_vec(&mut v["model"]["v_bg"]["p"], &p_bg);
    }

    let drop_pass_buf = v["model"]["units"]
        .as_array()
        .unwrap()
        .iter()
        .find(|u| u["id"].as_u64() == Some(drop_id))
        .and_then(|u| u["pass_buf"].as_f64())
        .unwrap_or(0.0);
    if drop_pass_buf != 0.0 {
        let cur_sum = v["model"]["evicted_pass_buf_total"]["sum"]
            .as_f64()
            .unwrap_or(0.0);
        v["model"]["evicted_pass_buf_total"]["sum"] = json!(cur_sum + drop_pass_buf);
    }
    let units = v["model"]["units"].as_array_mut().unwrap();
    units.retain(|u| u["id"].as_u64() != Some(drop_id));
    for u in units.iter_mut() {
        for field in ["j", "k", "l"] {
            if u[field]["src"].get("Unit").and_then(|x| x.as_u64()) == Some(drop_id) {
                u[field]["src"] = json!({"Unit": keep_id});
                if sign < 0.0 {
                    let neg = u[field]["neg"].as_bool().unwrap();
                    u[field]["neg"] = json!(!neg);
                }
            }
        }
        let q = as_f64_vec(&u["q_proj"]);
        if q.len() == 1 + ext_old.len() {
            let mut q_new = Vec::with_capacity(ext_old.len());
            for (idx, &val) in q.iter().enumerate() {
                if idx == 1 + drop_ext {
                    continue;
                } else if idx == 1 + keep_ext {
                    q_new.push(val + sign * q[1 + drop_ext]);
                } else {
                    q_new.push(val);
                }
            }
            set_f64_vec(&mut u["q_proj"], &q_new);
        }
        merge_proj_cov_cols(&mut u["phi_proj"], 1 + keep_ext, 1 + drop_ext, sign);
        if u["swap_target"].as_u64() == Some(drop_id) {
            u["swap_target"] = Value::Null;
        }
        if let Some(st_arr) = u["state_trials"].as_array_mut() {
            st_arr.retain(|st| st["target_id"].as_u64() != Some(drop_id));
        }
    }

    for rt_field in ["states", "v_states", "last_gates"] {
        if let Some(arr) = v["rt"][rt_field].as_array_mut() {
            arr.retain(|pair| pair[0].as_u64() != Some(drop_id));
        }
    }
    if let Some(snaps) = v["rt"]["last_substep_states"].as_array_mut() {
        for s in snaps.iter_mut() {
            if let Some(arr) = s.as_array_mut() {
                arr.retain(|pair| pair[0].as_u64() != Some(drop_id));
            }
        }
    }
    v["arbiter_ticket"] = Value::Null;
    v["composite_ticket"] = Value::Null;
    let ep = v["model"]["active_epoch"].as_u64().unwrap_or(0);
    v["model"]["active_epoch"] = json!(ep + 1);
    from_json(&v)
}

// ============================================================================
// Fast 6-Surface Unified Comparison Evaluator
// ============================================================================

#[derive(Clone, Debug, Default)]
pub(crate) struct SurfaceReport {
    pub(crate) s1_raw_r_diff: f64,
    pub(crate) s1_obs_diff: f64,
    pub(crate) s2_cal_g_diff: f64,
    pub(crate) s2_cal_gd_diff: f64,
    pub(crate) s2_raw_flip: bool,
    pub(crate) s2_g_flip: bool,
    pub(crate) s2_gd_flip: bool,
    pub(crate) s3_roll_r_obsfed: f64,
    pub(crate) s3_roll_obs_obsfed: f64,
    pub(crate) s3_roll_r_latent: f64,
    pub(crate) s3_roll_obs_latent: f64,
    pub(crate) s3_roll_r_auto: f64,
    pub(crate) s3_mpc_prob_l1: f64,
    pub(crate) s3_mpc_flip: bool,
    pub(crate) s4_loo_sum_abs_diff: f64,
    pub(crate) s4_alpha_max_diff: f64,
    pub(crate) s4_beta_max_diff: f64,
}

pub(crate) fn greedy_choice(vals: &[f64]) -> i32 {
    if vals.len() < 2 {
        return 0;
    }
    if (vals[0] - vals[1]).abs() <= 1e-9 {
        0
    } else if vals[1] > vals[0] {
        1
    } else {
        -1
    }
}

pub(crate) fn loo_abs_contrib_sum_fast(snap: &FastSnap, ag: &UnifiedDynAgent) -> f64 {
    let units = ag.units();
    let mut total = 0.0;
    for h in &snap.r_core {
        for (idx, &id) in snap.ext_active_ids.iter().enumerate() {
            if let Some(u) = units.iter().find(|u| u.id == id) {
                let w = h.w.get(1 + idx).copied().unwrap_or(0.0);
                total += (w * (u.state - u.x_mean)).abs();
            }
        }
    }
    total
}

pub(crate) fn compare_surfaces(
    a: &UnifiedDynAgent,
    b: &UnifiedDynAgent,
    include_rollout: bool,
) -> SurfaceReport {
    let mut rep = SurfaceReport::default();
    let sa = FastSnap::from_agent(a);
    let sb = FastSnap::from_agent(b);

    let raw_a = sa.raw_rewards(a);
    let raw_b = sb.raw_rewards(b);
    for (x, y) in raw_a.iter().zip(raw_b.iter()) {
        rep.s1_raw_r_diff = rep.s1_raw_r_diff.max((x - y).abs());
    }
    rep.s2_raw_flip = greedy_choice(&raw_a) != greedy_choice(&raw_b);

    for act in 0..raw_a.len() {
        if let (Some(oa), Some(ob)) = (a.query_next_obs(act), b.query_next_obs(act)) {
            for (x, y) in oa.iter().zip(ob.iter()) {
                rep.s1_obs_diff = rep.s1_obs_diff.max((x - y).abs());
            }
        }
    }

    let ga = a.query_q_values_without_dormant();
    let gb = b.query_q_values_without_dormant();
    for (x, y) in ga.iter().zip(gb.iter()) {
        rep.s2_cal_g_diff = rep.s2_cal_g_diff.max((x - y).abs());
    }
    rep.s2_g_flip = greedy_choice(&ga) != greedy_choice(&gb);

    let gda = a.query_q_values();
    let gdb = b.query_q_values();
    for (x, y) in gda.iter().zip(gdb.iter()) {
        rep.s2_cal_gd_diff = rep.s2_cal_gd_diff.max((x - y).abs());
    }
    rep.s2_gd_flip = greedy_choice(&gda) != greedy_choice(&gdb);

    if include_rollout {
        for a0 in 0..2 {
            for a1 in 0..2 {
                for a2 in 0..2 {
                    let plan = [a0, a1, a2];
                    for mode in [RolloutMode::ObsFed, RolloutMode::Latent, RolloutMode::Auto] {
                        let mut ra = a.start_rollout_mode(mode);
                        let mut rb = b.start_rollout_mode(mode);
                        for &act in &plan {
                            let sta = ra.step(act);
                            let stb = rb.step(act);
                            let dr = (sta.pred_reward - stb.pred_reward).abs();
                            let mut dobs = 0.0f64;
                            if let (Some(oa), Some(ob)) =
                                (sta.pred_obs.as_ref(), stb.pred_obs.as_ref())
                            {
                                for (x, y) in oa.iter().zip(ob.iter()) {
                                    dobs = dobs.max((x - y).abs());
                                }
                            }
                            match mode {
                                RolloutMode::ObsFed => {
                                    rep.s3_roll_r_obsfed = rep.s3_roll_r_obsfed.max(dr);
                                    rep.s3_roll_obs_obsfed = rep.s3_roll_obs_obsfed.max(dobs);
                                }
                                RolloutMode::Latent => {
                                    rep.s3_roll_r_latent = rep.s3_roll_r_latent.max(dr);
                                    rep.s3_roll_obs_latent = rep.s3_roll_obs_latent.max(dobs);
                                }
                                RolloutMode::Auto => {
                                    rep.s3_roll_r_auto = rep.s3_roll_r_auto.max(dr);
                                }
                            }
                        }
                    }
                }
            }
        }
        let (pa, _, ga_mpc) = mpc_action_dist(a, RolloutMode::Auto);
        let (pb, _, gb_mpc) = mpc_action_dist(b, RolloutMode::Auto);
        rep.s3_mpc_prob_l1 = (pa[0] - pb[0]).abs() + (pa[1] - pb[1]).abs();
        rep.s3_mpc_flip = ga_mpc != gb_mpc;
    }

    rep.s4_loo_sum_abs_diff =
        (loo_abs_contrib_sum_fast(&sa, a) - loo_abs_contrib_sum_fast(&sb, b)).abs();
    let ua = a.units();
    let ub = b.units();
    for u in &ua {
        if let Some(v) = ub.iter().find(|x| x.id == u.id) {
            rep.s4_alpha_max_diff = rep.s4_alpha_max_diff.max((u.alpha - v.alpha).abs());
        }
    }
    let la = a.readout_lambdas();
    let lb = b.readout_lambdas();
    for (x, y) in la.iter().zip(lb.iter()) {
        rep.s4_beta_max_diff = rep.s4_beta_max_diff.max((x - y).abs());
    }
    rep
}

pub(crate) fn eval_1step_and_256step(
    orig: &UnifiedDynAgent,
    trans: &UnifiedDynAgent,
    env: &FutureEnv,
    horizon: usize,
) -> (SurfaceReport, f64, f64, usize, f64, f64, usize) {
    let mut oa = orig.clone();
    let mut ta = trans.clone();
    let mut e_rec = env.clone();
    let mut s5_rep = SurfaceReport::default();
    let mut max_raw_256 = 0.0f64;
    let mut max_cal_256 = 0.0f64;
    let mut mpc_flips_256 = 0usize;

    for step in 0..horizon {
        let (act, probs) = act_mpc_auto_step(&oa, &mut e_rec.prng);
        let (_, _, ga) = mpc_action_dist(&oa, RolloutMode::Auto);
        let (_, _, gb) = mpc_action_dist(&ta, RolloutMode::Auto);
        if ga != gb {
            mpc_flips_256 += 1;
        }
        let (next_obs, r) = e_rec.step_env(act);
        oa.step_transition_with_policy(act, Some(&probs), r, &next_obs, false, true);
        ta.step_transition_with_policy(act, Some(&probs), r, &next_obs, false, true);
        let rep = compare_surfaces(&oa, &ta, step == 0);
        max_raw_256 = max_raw_256.max(rep.s1_raw_r_diff);
        max_cal_256 = max_cal_256.max(rep.s2_cal_gd_diff);
        if step == 0 {
            s5_rep = rep;
        }
    }

    let mut oa_free = orig.clone();
    let mut ta_free = trans.clone();
    let mut eo = env.clone();
    let mut et = env.clone();
    let mut r_orig = 0.0;
    let mut r_trans = 0.0;
    let mut act_diff_free = 0usize;
    for _ in 0..horizon {
        let (ao, po) = act_mpc_auto_step(&oa_free, &mut eo.prng);
        let (at, pt) = act_mpc_auto_step(&ta_free, &mut et.prng);
        if ao != at {
            act_diff_free += 1;
        }
        let (no_o, ro) = eo.step_env(ao);
        let (no_t, rt) = et.step_env(at);
        oa_free.step_transition_with_policy(ao, Some(&po), ro, &no_o, false, true);
        ta_free.step_transition_with_policy(at, Some(&pt), rt, &no_t, false, true);
        r_orig += ro;
        r_trans += rt;
    }

    (
        s5_rep,
        max_raw_256,
        max_cal_256,
        mpc_flips_256,
        r_orig / (horizon as f64),
        r_trans / (horizon as f64),
        act_diff_free,
    )
}
