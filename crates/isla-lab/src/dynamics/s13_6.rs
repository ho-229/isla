//! ISLA v2 Stage 13.6 Confirmatory Suite (`docs/SPEC-STAGE13.6.md`):
//!   Strictly unseen confirmatory seeds `31800..=31847` (NEVER executed before Commit 1 freeze):
//!   - `R136-1`: Directional credit isolation (`G_0 / L`) & full-cap same-coordinate swap integrity
//!   - `R136-2`: 340-line task-agnostic nomination teardown (3/4-way, 64-step hold) & A->B dup-A stress
//!   - `R136-3`: Position-only hidden velocity (`Pair-B`) & 9-encoding `Auto` 16-step rollout stability
//!   - `R136-4`: 144-life randomized multi-regime continuous stability under `DirFrg`
//!   - `R136-5`: 120-life whole-organism `L4 -> {F1, F2, F3, F5, F6}` P0 stability & capability
//!   - `R136-6`: Empty-pool 10ch 4-act WN silence & active-basis permutation equivalence

use super::{par_map_seeds, rng_f64, rng_u64};
use isla_core::{
    DormantMode, RolloutMode, SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig, load_bytes,
    save_bytes,
};
use serde::ser::{Impossible, SerializeStruct, Serializer};
use serde_json::{Value, json};

const N_SEEDS: usize = 48;
const BASE_SEED: u64 = 31_800;

#[inline]
fn r_sign(state: &mut u64) -> f64 {
    if (rng_u64(state) & 1) == 0 { -1.0 } else { 1.0 }
}

fn sample_policy(ps: &[f64], rng: &mut u64) -> usize {
    let u = rng_f64(rng);
    let mut acc = 0.0;
    for (i, &p) in ps.iter().enumerate() {
        acc += p;
        if u < acc {
            return i;
        }
    }
    ps.len().saturating_sub(1)
}

fn to_json(ag: &UnifiedDynAgent) -> Value {
    let bytes = save_bytes(ag).expect("save_bytes");
    serde_json::from_slice(&bytes).expect("parse json")
}

fn from_json(v: &Value) -> UnifiedDynAgent {
    let bytes = serde_json::to_vec(v).expect("encode json");
    load_bytes(&bytes).expect("load_bytes")
}

fn as_u64_vec(v: &Value) -> Vec<u64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap())
        .collect()
}

fn as_f64_vec(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn set_f64_vec(dst: &mut Value, vals: &[f64]) {
    *dst = Value::Array(vals.iter().map(|&x| json!(x)).collect());
}

fn set_u64_vec(dst: &mut Value, vals: &[u64]) {
    *dst = Value::Array(vals.iter().map(|&x| json!(x)).collect());
}

#[derive(Default, serde::Deserialize)]
struct FastHead {
    w: Vec<f64>,
}
#[derive(Default, serde::Deserialize)]
struct FastSlot {
    unit_id: u64,
    gamma: Vec<f64>,
}
#[derive(Default, serde::Deserialize)]
struct FastEnt {
    b_fast: Vec<f64>,
}
#[derive(Default)]
struct FastSnap {
    ext_ids: Vec<u64>,
    r_core: Vec<FastHead>,
    inc_slots: Vec<FastSlot>,
    entries: Vec<FastEnt>,
}
impl FastSnap {
    fn from_ag(ag: &UnifiedDynAgent) -> Self {
        use serde::Serialize;
        let mut s = Self::default();
        ag.serialize(&mut s).unwrap();
        s
    }
    fn inc_gamma(&self, uid: u64, act: usize) -> f64 {
        self.inc_slots
            .iter()
            .find(|s| s.unit_id == uid)
            .and_then(|s| s.gamma.get(act).copied())
            .unwrap_or(1.0)
    }
    fn eval_inc_rv(&self, rv: &isla_core::dynamics::RolloutView<'_>, act: usize) -> f64 {
        let Some(h) = self.r_core.get(act) else {
            return 0.0;
        };
        let mut s = h.w[0];
        for (i, &id) in self.ext_ids.iter().enumerate() {
            s += self.inc_gamma(id, act) * h.w[1 + i] * rv.unit_state(id).unwrap_or(0.0);
        }
        s
    }
    fn raw_greedy(&self, ag: &UnifiedDynAgent) -> i32 {
        let mut q = [0.0; 2];
        for a in 0..2 {
            let mut s = self.r_core[a].w[0];
            for (i, &id) in self.ext_ids.iter().enumerate() {
                s += self.r_core[a].w[1 + i] * ag.unit_state(id).unwrap_or(0.0);
            }
            q[a] = s;
        }
        if (q[0] - q[1]).abs() <= 1e-9 {
            0
        } else if q[1] > q[0] {
            1
        } else {
            -1
        }
    }
    fn max_abs_bfast(&self) -> f64 {
        self.entries
            .iter()
            .flat_map(|e| e.b_fast.iter())
            .map(|x| x.abs())
            .fold(0.0f64, f64::max)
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
            "ext_active_ids" => self.ext_ids = serde_json::from_slice(&serde_json::to_vec(v)?)?,
            "r_core" => self.r_core = serde_json::from_slice(&serde_json::to_vec(v)?)?,
            "inc_slots" => self.inc_slots = serde_json::from_slice(&serde_json::to_vec(v)?)?,
            "entries" => self.entries = serde_json::from_slice(&serde_json::to_vec(v)?)?,
            _ => {}
        }
        Ok(())
    }
    fn end(self) -> Result<(), Self::Error> {
        Ok(())
    }
}
macro_rules! ns { ($($n:ident:$t:ty),*) => { $(fn $n(self,_:$t)->Result<(),serde_json::Error>{unreachable!()})* }; }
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
    ns!(serialize_bool:bool,serialize_i8:i8,serialize_i16:i16,serialize_i32:i32,serialize_i64:i64,serialize_u8:u8,serialize_u16:u16,serialize_u32:u32,serialize_u64:u64,serialize_f32:f32,serialize_f64:f64,serialize_char:char,serialize_str:&str,serialize_bytes:&[u8],serialize_unit_struct:&'static str);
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
// R136-1: Directional Credit Isolation (G_0 / L) & Full-Cap Swap Integrity
// ============================================================================

fn run_r136_1() -> bool {
    let rows = par_map_seeds(N_SEEDS, |s| {
        let seed = BASE_SEED + (s as u64);
        let mut max_cons = 0.0f64;

        // 1a-i: O_0-only unit -> exact 0.0 weight in r_core and obs_core[*][1]
        let mut o0_ok = false;
        {
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.predict_obs = true;
            cfg.substeps = 2;
            cfg.max_units = 8;
            cfg.max_active_units = 4;
            cfg.mutate_interval = 1_000_000;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u0 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 1009 + 1;
            let (mut o0, mut o1) = (0.0f64, r_sign(&mut rng));
            ag.step_observe(&[o0, o1], None);
            for _ in 0..4_000 {
                let a = (rng_u64(&mut rng) & 1) as usize;
                let u_act = if a == 1 { 1.0 } else { -1.0 };
                o0 = (0.82 * o0 + 0.18 * u_act + 0.04 * (2.0 * rng_f64(&mut rng) - 1.0))
                    .clamp(-0.95, 0.95);
                o1 = r_sign(&mut rng);
                let r = if (rng_u64(&mut rng) & 1) == 0 {
                    0.0
                } else {
                    1.0
                };
                ag.step_transition_with_prob(a, Some(0.5), r, &[o0, o1], false, true);
                if !o0_ok && ag.units().iter().any(|u| u.id == u0 && u.ext_grounded) {
                    let v = to_json(&ag);
                    let ep = as_u64_vec(&v["model"]["ext_active_ids"])
                        .iter()
                        .position(|&id| id == u0)
                        .unwrap();
                    let rw = v["model"]["r_core"][1 - a]["w"][1 + ep].as_f64().unwrap();
                    let ow = v["model"]["obs_core"][1 - a][1]["w"][1 + ep]
                        .as_f64()
                        .unwrap();
                    o0_ok = rw == 0.0 && ow == 0.0;
                    break;
                }
            }
            max_cons = max_cons.max(ag.conservation_error());
        }

        // 1a-ii: state_promo unit enters L only, NEVER G_0
        let mut lat_ok = false;
        let mut lat_leaked = false;
        {
            let mut cfg = UnifiedDynConfig::new(3, 2, seed + 1000);
            cfg.predict_obs = true;
            cfg.substeps = 2;
            cfg.max_units = 8;
            cfg.max_active_units = 4;
            cfg.mutate_interval = 1_000_000;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u0 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                0.5,
                false,
            );
            let u1 = ag.add_unit(
                SignedSrc::new(Src::Obs(2), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 1009 + 2;
            let (mut o0, mut o1, mut o2) = (r_sign(&mut rng), r_sign(&mut rng), r_sign(&mut rng));
            ag.step_observe(&[o0, o1, o2], None);
            for _ in 0..8_000 {
                let a = (rng_u64(&mut rng) & 1) as usize;
                let prev = ag.clone();
                let r = 0.5 + 0.4 * (if a == 1 { 1.0 } else { -1.0 }) * ag.unit_state(u0).unwrap();
                let xi = r_sign(&mut rng);
                o0 = xi;
                o1 = xi * o2;
                o2 = r_sign(&mut rng);
                ag.step_transition_with_prob(a, Some(0.5), r, &[o0, o1, o2], false, true);
                let u1s = ag.units().into_iter().find(|u| u.id == u1).unwrap();
                if u1s.ext_grounded {
                    lat_leaked = true;
                }
                if !lat_ok && u1s.c > 0.0 {
                    let ov = to_json(&prev);
                    let nv = to_json(&ag);
                    lat_ok = nv["model"]["r_core"][1 - a] == ov["model"]["r_core"][1 - a]
                        && nv["model"]["obs_core"][1 - a] == ov["model"]["obs_core"][1 - a];
                }
            }
            max_cons = max_cons.max(ag.conservation_error());
        }

        // 1a-iii: R-only unit -> exact 0.0 weight in obs_core
        let mut r_ok = false;
        {
            let mut cfg = UnifiedDynConfig::new(2, 2, seed + 2000);
            cfg.predict_obs = true;
            cfg.substeps = 2;
            cfg.max_units = 8;
            cfg.max_active_units = 4;
            cfg.mutate_interval = 1_000_000;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u0 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 1009 + 3;
            let (mut o0, mut o1) = (r_sign(&mut rng), r_sign(&mut rng));
            ag.step_observe(&[o0, o1], None);
            for _ in 0..4_000 {
                let a = (rng_u64(&mut rng) & 1) as usize;
                let r = 0.5 + 0.4 * (if a == 1 { 1.0 } else { -1.0 }) * o0;
                o0 = r_sign(&mut rng);
                o1 = r_sign(&mut rng);
                ag.step_transition_with_prob(a, Some(0.5), r, &[o0, o1], false, true);
                if !r_ok && ag.units().iter().any(|u| u.id == u0 && u.ext_grounded) {
                    let v = to_json(&ag);
                    let ep = as_u64_vec(&v["model"]["ext_active_ids"])
                        .iter()
                        .position(|&id| id == u0)
                        .unwrap();
                    let w0 = v["model"]["obs_core"][1 - a][0]["w"][1 + ep]
                        .as_f64()
                        .unwrap();
                    let w1 = v["model"]["obs_core"][1 - a][1]["w"][1 + ep]
                        .as_f64()
                        .unwrap();
                    r_ok = w0 == 0.0 && w1 == 0.0;
                    break;
                }
            }
            max_cons = max_cons.max(ag.conservation_error());
        }

        // 1b: Full-cap collinear clone immunity vs novel swap
        let mut clone_swapped = false;
        let mut novel_swapped = false;
        for is_clone in [true, false] {
            let mut cfg = UnifiedDynConfig::new(3, 2, seed + 3000);
            cfg.predict_obs = true;
            cfg.substeps = 2;
            cfg.max_units = 8;
            cfg.max_active_units = 2;
            cfg.mutate_interval = 1_000_000;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u0 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                true,
            );
            let _u1 = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 77773 + 11;
            let (mut o0, mut o1, mut o2) = (r_sign(&mut rng), r_sign(&mut rng), r_sign(&mut rng));
            ag.step_observe(&[o0, o1, o2], None);
            for _ in 0..1_500 {
                let a = (rng_u64(&mut rng) & 1) as usize;
                o0 = (0.55 * o0 + 0.25 * o1 + 0.1 * r_sign(&mut rng)).clamp(-0.95, 0.95);
                o1 = r_sign(&mut rng);
                o2 = r_sign(&mut rng);
                ag.step_transition_with_prob(a, Some(0.5), 0.0, &[o0, o1, o2], false, true);
            }
            let cand = if is_clone {
                ag.add_unit(
                    SignedSrc::new(Src::Unit(u0), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                )
            } else {
                ag.add_unit(
                    SignedSrc::new(Src::Obs(2), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                )
            };
            for _ in 0..2_500 {
                let a = (rng_u64(&mut rng) & 1) as usize;
                o0 = (0.50 * o0 + 0.08 * o1 + 0.40 * o2).clamp(-0.95, 0.95);
                o1 = r_sign(&mut rng);
                o2 = r_sign(&mut rng);
                ag.step_transition_with_prob(a, Some(0.5), 0.0, &[o0, o1, o2], false, true);
                if ag.units().iter().any(|u| u.id == cand && u.ext_grounded) {
                    if is_clone {
                        clone_swapped = true;
                    } else {
                        novel_swapped = true;
                    }
                }
            }
            max_cons = max_cons.max(ag.conservation_error());
        }
        (
            o0_ok && r_ok,
            lat_ok && !lat_leaked,
            clone_swapped,
            novel_swapped,
            max_cons,
        )
    });

    let iso_ext = rows.iter().filter(|r| r.0).count();
    let iso_lat = rows.iter().filter(|r| r.1).count();
    let clone_sw = rows.iter().filter(|r| r.2).count();
    let novel_sw = rows.iter().filter(|r| r.3).count();
    let max_cons = rows.iter().map(|r| r.4).fold(0.0f64, f64::max);
    let pass = iso_ext == N_SEEDS
        && iso_lat == N_SEEDS
        && clone_sw <= 2
        && novel_sw >= 42
        && max_cons < 1e-12;
    println!(
        "  R136-1 [Directional Credit G_0/L & Swap]: ext_iso={iso_ext}/{N_SEEDS} lat_iso={iso_lat}/{N_SEEDS} clone_swaps={clone_sw}/{N_SEEDS} novel_swaps={novel_sw}/{N_SEEDS} max_cons={max_cons:.2e} => {}",
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

// ============================================================================
// R136-2: 340-Line Task-Agnostic Nomination Teardown & Independent FWL
// ============================================================================

fn run_r136_2() -> bool {
    let rows = par_map_seeds(N_SEEDS, |s| {
        let seed = BASE_SEED + (s as u64);
        let mut max_cons = 0.0f64;

        let run_parity = |degree: usize, steps: usize, max_units: usize| -> (bool, f64) {
            let mut cfg = UnifiedDynConfig::new(6, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = max_units;
            cfg.max_active_units = 4;
            cfg.enable_gating = true;
            cfg.enable_second_order_nomination = true;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ ((degree as u64) * 0x101);
            let mut pr = seed.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ ((degree as u64) * 0x202);
            let mk = |r: &mut u64| {
                [
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                ]
            };
            let mut obs = mk(&mut er);
            ag.step_observe(&obs, None);
            for _ in 0..steps {
                let (ps, _) = ag.query_action_policy(0.20);
                let act = sample_policy(&ps, &mut pr);
                let prod: f64 = obs.iter().take(degree).product();
                let r = if act == 1 { prod } else { -prod };
                let no = mk(&mut er);
                ag.step_transition_with_policy(act, Some(&ps), r, &no, false, true);
                obs = no;
            }
            let mut ev = ag.clone();
            ev.reset_episode();
            let mut re = seed ^ 0xfeed_beef_cafe_babe;
            let mut oe = mk(&mut re);
            ev.step_observe(&oe, None);
            let mut sum = 0.0;
            for t in 0..264 {
                let q = ev.query_q_values();
                let a = usize::from(q[1] > q[0]);
                let prod: f64 = oe.iter().take(degree).product();
                let r = if a == 1 { prod } else { -prod };
                if t >= 8 {
                    sum += r;
                }
                let no = mk(&mut re);
                ev.step_transition(a, r, &no, false, false);
                oe = no;
            }
            (sum / 256.0 >= 0.80, ag.conservation_error())
        };

        let (p3, c3) = run_parity(3, 8_192, 28);
        let (p4, c4) = run_parity(4, 12_288, 32);
        max_cons = max_cons.max(c3).max(c4);

        // 64-step gated memory hold (Task A)
        let hold_ok = {
            let mut cfg = UnifiedDynConfig::new(3, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 4;
            cfg.enable_gating = true;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x6400;
            let mut pr = seed.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x7500;
            let mut mem = 1.0f64;
            let step_g = |r: &mut u64, m: &mut f64, force_w: Option<bool>| -> [f64; 3] {
                let val = r_sign(r);
                let dist = r_sign(r);
                let w = force_w.unwrap_or_else(|| rng_f64(r) < 0.25);
                if w {
                    *m = val;
                }
                [val, if w { 1.0 } else { -1.0 }, dist]
            };
            let obs = step_g(&mut er, &mut mem, Some(true));
            ag.step_observe(&obs, None);
            for _ in 0..12_288 {
                let (ps, _) = ag.query_action_policy(0.20);
                let act = sample_policy(&ps, &mut pr);
                let r = if (act == 1) == (mem > 0.0) { 1.0 } else { -1.0 };
                let no = step_g(&mut er, &mut mem, None);
                ag.step_transition_with_policy(act, Some(&ps), r, &no, false, true);
            }
            max_cons = max_cons.max(ag.conservation_error());
            let mut rh = seed ^ 0x7777_8888_9999_aaaa;
            let mut hits = 0usize;
            for trial in 0..32usize {
                let mut ev = ag.clone();
                ev.reset_episode();
                let bit = if (trial & 1) == 0 { 1.0 } else { -1.0 };
                ev.step_observe(&[bit, 1.0, r_sign(&mut rh)], None);
                for _ in 0..64 {
                    ev.step_observe(&[r_sign(&mut rh), -1.0, r_sign(&mut rh)], None);
                }
                let q = ev.query_q_values();
                if (q[1] > q[0]) == (bit > 0.0) {
                    hits += 1;
                }
            }
            (hits as f64) / 32.0 >= 0.90
        };

        // A -> B simultaneous duplicate-A stress
        let ab_ok = {
            let mut cfg = UnifiedDynConfig::new(4, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 8;
            cfg.max_active_units = 2;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            let mut ag = UnifiedDynAgent::new(cfg);
            let _ua = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut er = seed * 1009 + 7;
            let mk = |r: &mut u64| [r_sign(r), r_sign(r), r_sign(r), r_sign(r)];
            let mut obs = mk(&mut er);
            ag.step_observe(&obs, None);
            for _ in 0..2_048 {
                let a = (rng_u64(&mut er) & 1) as usize;
                let r = if (a == 1) == (obs[0] * obs[1] > 0.0) {
                    1.0
                } else {
                    0.0
                };
                let no = mk(&mut er);
                ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &no, false, true);
                obs = no;
            }
            let _ua2 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                1.0,
                false,
            );
            let ub = ag.add_unit(
                SignedSrc::new(Src::Obs(2), false),
                SignedSrc::new(Src::Obs(3), false),
                SignedSrc::ONE,
                1.0,
                false,
            );
            for _ in 0..3_072 {
                let a = (rng_u64(&mut er) & 1) as usize;
                let r = if (a == 1) == (obs[2] * obs[3] > 0.0) {
                    1.0
                } else {
                    0.0
                };
                let no = mk(&mut er);
                ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &no, false, true);
                obs = no;
            }
            max_cons = max_cons.max(ag.conservation_error());
            ag.units().iter().any(|u| u.id == ub && u.ext_grounded)
        };

        (p3, p4, hold_ok, ab_ok, max_cons)
    });

    let c_p3 = rows.iter().filter(|r| r.0).count();
    let c_p4 = rows.iter().filter(|r| r.1).count();
    let c_hold = rows.iter().filter(|r| r.2).count();
    let c_ab = rows.iter().filter(|r| r.3).count();
    let max_cons = rows.iter().map(|r| r.4).fold(0.0f64, f64::max);
    let pass = c_p3 >= 40 && c_p4 >= 18 && c_hold >= 36 && c_ab >= 44 && max_cons < 1e-12;
    println!(
        "  R136-2 [Nomination Teardown & Indep FWL]: 3way={c_p3}/{N_SEEDS} 4way={c_p4}/{N_SEEDS} hold64={c_hold}/{N_SEEDS} A->B_dupA={c_ab}/{N_SEEDS} max_cons={max_cons:.2e} => {}",
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

// ============================================================================
// R136-3: Position-Only Hidden Velocity (Pair-B) & 9-Encoding Auto Stability
// ============================================================================

fn run_r136_3() -> bool {
    const H: usize = 6;
    let phys = |p: f64, v: f64, a: usize| -> (f64, f64) {
        let u = if a == 1 { 1.0 } else { -1.0 };
        let nv = 0.92 * v + 0.08 * u;
        let np = 0.98 * p + 0.30 * nv;
        (np, nv)
    };
    let build_prefix = |target_vt: f64| -> Vec<(f64, usize)> {
        let actions = [1usize, 0, 1, 0, 1, 0, 1, 1];
        let (mut p_cur, mut v_cur) = (0.0f64, target_vt);
        for &a in actions.iter().rev() {
            let u = if a == 1 { 1.0 } else { -1.0 };
            p_cur = (p_cur - 0.30 * v_cur) / 0.98;
            v_cur = (v_cur - 0.08 * u) / 0.92;
        }
        let mut out = vec![(p_cur, 0)];
        for &a in &actions {
            (p_cur, v_cur) = phys(p_cur, v_cur, a);
            out.push((p_cur, a));
        }
        out
    };
    let pref_pos = build_prefix(0.40);
    let pref_neg = build_prefix(-0.40);
    let mpc = |ag: &UnifiedDynAgent, goal: f64| -> usize {
        let (mut best_a0, mut best_cost) = (0usize, f64::INFINITY);
        for mask in 0..(1usize << H) {
            let mut rv = ag.start_rollout();
            let mut cost = 0.0;
            for k in 0..H {
                let st = rv.step((mask >> k) & 1);
                cost += (st.pred_obs.as_ref().map_or(0.0, |v| v[0]) - goal).powi(2);
            }
            if cost < best_cost {
                best_cost = cost;
                best_a0 = mask & 1;
            }
        }
        best_a0
    };

    let rows_3a = par_map_seeds(N_SEEDS, |s| {
        let seed = BASE_SEED + (s as u64);
        let mut cfg = UnifiedDynConfig::new(1, 2, seed);
        cfg.substeps = 2;
        cfg.max_units = 24;
        cfg.max_active_units = 6;
        cfg.predict_obs = true;
        cfg.enable_gating = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut er = seed * 4019 + 1;
        let (mut p, mut v) = (0.0f64, 0.0f64);
        ag.step_observe(&[p], None);
        for t in 0..8_192usize {
            let a = (rng_u64(&mut er) & 1) as usize;
            (p, v) = phys(p, v, a);
            let term = t % 128 == 127;
            ag.step_transition(a, 0.0, &[p], term, true);
            if term {
                p = 0.8 * (2.0 * rng_f64(&mut er) - 1.0);
                v = 0.6 * (2.0 * rng_f64(&mut er) - 1.0);
                ag.step_observe(&[p], None);
            }
        }
        let units = ag.units();
        let copy_leak = units.iter().any(|u| {
            u.ext_grounded
                && u.l == SignedSrc::ONE
                && (u.alpha - 1.0).abs() < 1e-6
                && ((matches!(u.j.src, Src::Unit(pid) if units.iter().any(|p| p.id == pid && p.ext_grounded && (p.alpha - 1.0).abs() < 1e-6 && matches!(p.j.src, Src::Obs(0)) && p.k == SignedSrc::ONE)) && u.k == SignedSrc::ONE)
                    || (matches!(u.k.src, Src::Unit(pid) if units.iter().any(|p| p.id == pid && p.ext_grounded && (p.alpha - 1.0).abs() < 1e-6 && matches!(p.j.src, Src::Obs(0)) && p.k == SignedSrc::ONE)) && u.j == SignedSrc::ONE))
        });
        let eval_pref = |pref: &[(f64, usize)]| -> usize {
            let mut ev = ag.clone();
            ev.reset_episode();
            ev.step_observe(&[pref[0].0], None);
            for &(np, a) in pref.iter().skip(1) {
                ev.step_transition(a, 0.0, &[np], false, false);
            }
            mpc(&ev, 0.0)
        };
        let both_ok = eval_pref(&pref_pos) == 0 && eval_pref(&pref_neg) == 1;
        let mut ev = ag.clone();
        ev.reset_episode();
        let (mut cp, mut cv) = (0.0f64, 0.0f64);
        ev.step_observe(&[cp], None);
        let mut err_sum = 0.0;
        for t in 0..256usize {
            let goal = if t < 128 { 0.45 } else { -0.45 };
            let a = mpc(&ev, goal);
            (cp, cv) = phys(cp, cv, a);
            ev.step_transition(a, 0.0, &[cp], false, false);
            err_sum += (cp - goal).abs();
        }
        (both_ok, err_sum / 256.0, copy_leak, ag.conservation_error())
    });

    // 3b: 9-encoding Auto 16-step rollout stability (24 unseen seeds x 9 = 216 runs)
    let rows_3b = par_map_seeds(24, |s| {
        let seed = BASE_SEED + (s as u64);
        let mut over = 0usize;
        let mut max_err = 0.0f64;
        let mut max_cons = 0.0f64;
        for enc in 0..9usize {
            let obs_dim = if enc == 6 { 3 } else { 2 };
            let mut cfg = UnifiedDynConfig::new(obs_dim, 2, seed + (enc as u64) * 131);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 6;
            cfg.predict_obs = true;
            cfg.enable_gating = false;
            cfg.enable_latent_discovery = true;
            let mut ag = UnifiedDynAgent::new(cfg);
            let encode = |p: f64, v: f64, noise: f64| -> Vec<f64> {
                match enc {
                    0 => vec![p, v],
                    1 => vec![0.1 * p, 0.1 * v],
                    2 => vec![10.0 * p, 10.0 * v],
                    3 => vec![p + 0.35, v - 0.25],
                    4 => vec![0.6 * p - 0.8 * v, 0.8 * p + 0.6 * v],
                    5 => vec![p + 0.5 * v, v],
                    6 => vec![p, v, noise],
                    7 => vec![p * 4.0, v * 0.25],
                    _ => vec![-p, -v],
                }
            };
            let decode_p = |o: &[f64]| -> f64 {
                match enc {
                    0 | 6 => o[0],
                    1 => o[0] * 10.0,
                    2 => o[0] * 0.1,
                    3 => o[0] - 0.35,
                    4 => 0.6 * o[0] + 0.8 * o[1],
                    5 => o[0] - 0.5 * o[1],
                    7 => o[0] * 0.25,
                    _ => -o[0],
                }
            };
            let mut er = seed * 31337 + (enc as u64) * 97 + 13;
            let (mut p, mut v) = (0.0f64, 0.0f64);
            let mut o = encode(p, v, r_sign(&mut er));
            ag.step_observe(&o, None);
            for t in 0..4_096usize {
                let a = (rng_u64(&mut er) & 1) as usize;
                let u = if a == 1 { 1.0 } else { -1.0 };
                v = 0.85 * v + 0.12 * u;
                p = 0.88 * p + 0.12 * v;
                o = encode(p, v, r_sign(&mut er));
                let term = t % 128 == 127;
                ag.step_transition(a, 0.0, &o, term, true);
                if term {
                    p = 0.4 * (2.0 * rng_f64(&mut er) - 1.0);
                    v = 0.4 * (2.0 * rng_f64(&mut er) - 1.0);
                    o = encode(p, v, r_sign(&mut er));
                    ag.step_observe(&o, None);
                }
            }
            max_cons = max_cons.max(ag.conservation_error());
            // 16-step Auto rollout evaluation
            let mut ev = ag.clone();
            ev.reset_episode();
            let (mut tp, mut tv) = (0.25f64, -0.15f64);
            let o0 = encode(tp, tv, 0.0);
            ev.step_observe(&o0, None);
            let mut rv = ev.start_rollout_mode(RolloutMode::Auto);
            let mut e_sum = 0.0;
            for k in 0..16usize {
                let a = k & 1;
                let st = rv.step(a);
                let u = if a == 1 { 1.0 } else { -1.0 };
                tv = 0.85 * tv + 0.12 * u;
                tp = 0.88 * tp + 0.12 * tv;
                let pred_p = st.pred_obs.as_ref().map_or(0.0, |v| decode_p(v));
                e_sum += (pred_p - tp).abs();
            }
            let mae = e_sum / 16.0;
            if !mae.is_finite() || mae > 0.1 {
                over += 1;
            }
            max_err = max_err.max(if mae.is_finite() { mae } else { 999.0 });
        }
        (over, max_err, max_cons)
    });

    let both_ok = rows_3a.iter().filter(|r| r.0).count();
    let mean_mae = rows_3a.iter().map(|r| r.1).sum::<f64>() / (N_SEEDS as f64);
    let copy_leaks = rows_3a.iter().filter(|r| r.2).count();
    let over_216: usize = rows_3b.iter().map(|r| r.0).sum();
    let max_auto_err = rows_3b.iter().map(|r| r.1).fold(0.0f64, f64::max);
    let max_cons = rows_3a
        .iter()
        .map(|r| r.3)
        .chain(rows_3b.iter().map(|r| r.2))
        .fold(0.0f64, f64::max);
    let pass =
        both_ok >= 36 && mean_mae <= 0.050 && copy_leaks <= 2 && over_216 <= 2 && max_cons < 1e-12;
    println!(
        "  R136-3 [Cont Velocity & 9-Enc Auto]: Pair-B={both_ok}/{N_SEEDS} MAE={mean_mae:.5} CopyLeaks={copy_leaks}/{N_SEEDS} | 9EncAuto(>0.1)={over_216}/216 maxErr={max_auto_err:.4} max_cons={max_cons:.2e} => {}",
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

// ============================================================================
// R136-4: 144-Life Multi-Regime Continuous Stability Under DirFrg
// ============================================================================

fn run_r136_4() -> bool {
    let configs = [
        ("Default  DirFrg", false, false),
        ("AdaptRLS DirFrg", true, false),
        ("AdaptBth DirFrg", true, true),
    ];
    let mut total_pk10 = 0usize;
    let mut def_pk10 = 0usize;
    let mut adapt_r_ok = true;
    let mut max_cons = 0.0f64;

    println!("  R136-4 [144-Life Multi-Regime Continuous Stability Under DirFrg (31800..=31847)]:");
    for (ci, &(label, arls, aalpha)) in configs.iter().enumerate() {
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + (s as u64);
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 6;
            cfg.predict_obs = true;
            cfg.enable_gating = true;
            cfg.enable_adaptive_rls = arls;
            cfg.enable_adaptive_alpha = aalpha;
            cfg.enable_directional_forgetting = true;
            let mut ag = UnifiedDynAgent::new(cfg);

            let mut rng = seed ^ 0xa5a5_5a5a_1234_5678;
            let mut pol_rng = seed * 31337 + 19;
            let mut p = 0.0f64;
            let mut v = 0.0f64;
            let mut cue = r_sign(&mut rng);
            let mut cue_timer = 0u64;
            let mut sched_rng = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mut sum_r = 0.0;
            let mut peak_r3m = 0.0f64;
            ag.step_observe(&[0.0, cue], None);

            // 6 randomized regimes of 4,096 steps each (24,576 steps total)
            for reg in 0..6usize {
                let kind = if reg == 0 {
                    0
                } else {
                    (rng_u64(&mut sched_rng) % 6) as usize
                };
                let (gamma_v, gamma_p, act_gain) = (0.85, 0.88, 0.12);
                let act_sign = if kind == 2 || kind == 3 { -1.0 } else { 1.0 };
                let goal: f64 = if kind == 1 { -0.40 } else { 0.40 };
                let sensor_shift = if kind == 3 { 0.25 } else { 0.0 };
                let noise_uni = if kind == 4 { 0.12 } else { 0.04 };
                let kick_prob = if kind == 4 { 0.25 } else { 1.0 / 32.0 };
                let kick_amp = if kind == 4 { 0.45 } else { 0.25 };
                let cue_goal = kind == 5;

                for _ in 0..4_096usize {
                    // 3-step Auto MPC
                    let (mut b0, mut b1) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
                    let mut r3_se = 0.0;
                    for mask in 0..8usize {
                        let mut rv = ag.start_rollout_mode(RolloutMode::Auto);
                        let mut ret = 0.0;
                        let (mut tp, mut tv) = (p, v);
                        for k in 0..3 {
                            let a = (mask >> k) & 1;
                            let st = rv.step(a);
                            ret += st.pred_reward.clamp(-2.0, 2.0);
                            if mask == 0 || mask == 7 {
                                let u = if a == 1 { 1.0 } else { -1.0 };
                                tv = (gamma_v * tv + act_gain * act_sign * u).clamp(-1.2, 1.2);
                                tp = (gamma_p * tp + 0.12 * tv).clamp(-0.95, 0.95);
                                let true_o = (tp + sensor_shift).clamp(-0.99, 0.99);
                                let pred_o = st.pred_obs.as_ref().map_or(0.0, |v| v[0]);
                                r3_se += (pred_o - true_o).powi(2);
                            }
                        }
                        if (mask & 1) == 0 {
                            b0 = b0.max(ret);
                        } else {
                            b1 = b1.max(ret);
                        }
                    }
                    peak_r3m = peak_r3m.max(r3_se / 6.0);
                    let (act, mu) = if (b0 - b1).abs() <= 1e-12 {
                        ((rng_u64(&mut pol_rng) & 1) as usize, 0.5)
                    } else {
                        let best_a0 = usize::from(b1 > b0);
                        let a = if rng_f64(&mut pol_rng) < 0.15 {
                            (rng_u64(&mut pol_rng) & 1) as usize
                        } else {
                            best_a0
                        };
                        (a, if a == best_a0 { 0.925 } else { 0.075 })
                    };
                    let u = if act == 1 { 1.0 } else { -1.0 };
                    let mut xi = noise_uni * (2.0 * rng_f64(&mut rng) - 1.0);
                    if rng_f64(&mut rng) < kick_prob {
                        xi += kick_amp * r_sign(&mut rng);
                    }
                    v = (gamma_v * v + act_gain * act_sign * u + xi).clamp(-1.2, 1.2);
                    p = (gamma_p * p + 0.12 * v).clamp(-0.95, 0.95);
                    let g = if cue_goal { goal.abs() * cue } else { goal };
                    let r = (1.0 - 2.0 * (p - g).powi(2)).clamp(-1.5, 1.0);
                    cue_timer += 1;
                    if cue_timer.is_multiple_of(32) {
                        cue = r_sign(&mut rng);
                    }
                    let obs = [(p + sensor_shift).clamp(-0.99, 0.99), cue];
                    ag.step_transition_with_prob(act, Some(mu), r, &obs, false, true);
                    sum_r += r;
                }
            }
            (sum_r / 24_576.0, peak_r3m, ag.conservation_error())
        });

        let mut rs: Vec<f64> = rows.iter().map(|x| x.0).collect();
        rs.sort_by(|a, b| a.total_cmp(b));
        let mean_r = rs.iter().sum::<f64>() / (N_SEEDS as f64);
        let p10 = rs[((N_SEEDS - 1) as f64 * 0.10).round() as usize];
        let min_r = rs[0];
        let pk1 = rows.iter().filter(|x| x.1 > 1.0).count();
        let pk10 = rows.iter().filter(|x| x.1 > 10.0).count();
        let max_pk = rows.iter().map(|x| x.1).fold(0.0f64, f64::max);
        let mc = rows.iter().map(|x| x.2).fold(0.0f64, f64::max);
        total_pk10 += pk10;
        if ci == 0 {
            def_pk10 = pk10;
        } else if mean_r < 0.75 {
            adapt_r_ok = false;
        }
        max_cons = max_cons.max(mc);
        println!(
            "    {label}: MeanR={mean_r:.4} P10={p10:.4} Min={min_r:.4} | Pk>1={pk1}/{N_SEEDS} Pk>10={pk10}/{N_SEEDS} MaxPk={max_pk:.2} | cons={mc:.2e}"
        );
    }
    let pass = adapt_r_ok && total_pk10 <= 5 && def_pk10 <= 1 && max_cons < 1e-12;
    println!(
        "  R136-4 Verdict: total_pk10={total_pk10}/144 def_pk10={def_pk10}/48 max_cons={max_cons:.2e} => {}",
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

// ============================================================================
// R136-5: Whole-Organism L4 -> {F1, F2, F3, F5, F6} P0 Stability & Capability
// ============================================================================

fn run_r136_5() -> bool {
    const W_SEEDS: usize = 24;
    const EARLY: usize = 16_384;
    const FUT: usize = 4_096;
    const EPS: f64 = 0.15;

    #[derive(Clone, Copy)]
    struct Bp {
        gv: f64,
        gp: f64,
        ag: f64,
        asign: f64,
        goal: f64,
        shift: f64,
        noise: f64,
        kp: f64,
        ka: f64,
    }
    let bp_std = Bp {
        gv: 0.85,
        gp: 0.88,
        ag: 0.12,
        asign: 1.0,
        goal: 0.40,
        shift: 0.0,
        noise: 0.04,
        kp: 1.0 / 32.0,
        ka: 0.25,
    };
    let bp_cozy = Bp {
        gv: 0.85,
        gp: 0.88,
        ag: 0.12,
        asign: 1.0,
        goal: 0.40,
        shift: 0.0,
        noise: 0.02,
        kp: 0.0,
        ka: 0.0,
    };

    let step_body =
        |p: &mut f64, v: &mut f64, rng: &mut u64, act: usize, bp: Bp| -> (f64, f64, f64) {
            let u = if act == 1 { 1.0 } else { -1.0 };
            let kick = if bp.kp > 0.0 && rng_f64(rng) < bp.kp {
                bp.ka * r_sign(rng)
            } else {
                0.0
            };
            let noise = bp.noise * (2.0 * rng_f64(rng) - 1.0);
            *v = (bp.gv * *v + bp.ag * bp.asign * u + kick).clamp(-1.0, 1.0);
            *p = (bp.gp * *p + 0.12 * *v + noise).clamp(-1.0, 1.0);
            let r = (1.0 - 2.0 * (*p - bp.goal).powi(2)).clamp(0.0, 1.0);
            ((*p + bp.shift).clamp(-1.0, 1.0), *v, r)
        };
    let act_mpc = |ag: &UnifiedDynAgent, prng: &mut u64| -> (usize, [f64; 2], i32) {
        let mut best = [f64::NEG_INFINITY; 2];
        for a0 in 0..2 {
            for a1 in 0..2 {
                for a2 in 0..2 {
                    let mut rv = ag.start_rollout_mode(RolloutMode::Auto);
                    let val = rv.step(a0).pred_reward
                        + 0.9 * rv.step(a1).pred_reward
                        + 0.81 * rv.step(a2).pred_reward;
                    if val.is_finite() && val > best[a0] {
                        best[a0] = val;
                    }
                }
            }
        }
        if (best[0] - best[1]).abs() <= 1e-12 || !best[0].is_finite() || !best[1].is_finite() {
            ((rng_u64(prng) & 1) as usize, [0.5, 0.5], 0)
        } else if best[1] > best[0] {
            let ps = [0.5 * EPS, 1.0 - 0.5 * EPS];
            (usize::from(rng_f64(prng) >= ps[0]), ps, 1)
        } else {
            let ps = [1.0 - 0.5 * EPS, 0.5 * EPS];
            (usize::from(rng_f64(prng) >= ps[0]), ps, -1)
        }
    };

    let futs = [
        (0u64, "F1:ShiftInert"),
        (1u64, "F2:Trap+Storm"),
        (2u64, "F3:PureNoise "),
        (4u64, "F5:Boot4Way  "),
        (5u64, "F6:ChanShift "),
    ];

    let rows = par_map_seeds(W_SEEDS, |s| {
        let seed = BASE_SEED + (s as u64);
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
        cfg.dormant_mode = DormantMode::MetaLearned;
        let mut ag = UnifiedDynAgent::new(cfg);

        let mut brng = (seed * 99991 + 4 * 31 + 7) ^ 0xa5a5_5a5a_1234_5678;
        let _ = r_sign(&mut brng);
        let _ = rng_u64(&mut brng);
        let mut erng = seed.wrapping_mul(6364136223846793005u64.wrapping_add(4 * 1009 + 17));
        let mut prng = seed * 31337 + 4 * 97 + 19;
        let (mut p, mut v) = (0.0f64, 0.0f64);
        let mut obs = [
            0.0,
            0.0,
            r_sign(&mut erng),
            r_sign(&mut erng),
            r_sign(&mut erng),
            r_sign(&mut erng),
        ];
        ag.step_observe(&obs, None);
        for t in 0..EARLY {
            let (act, probs, _) = act_mpc(&ag, &mut prng);
            let mut bp = bp_std;
            if (12288..14336).contains(&t) {
                bp.goal = -0.40;
            }
            let (op, ov, rt) = step_body(&mut p, &mut v, &mut brng, act, bp);
            let u_act = if act == 1 { 1.0 } else { -1.0 };
            let r = match t {
                0..3072 | 12288..14336 => rt,
                3072..7168 | 14336..EARLY => 0.5 + 0.5 * u_act * (obs[2] * obs[3]),
                _ => 0.5 + 0.5 * u_act * (obs[2] * obs[3] * obs[4]),
            };
            let no = [
                op,
                ov,
                r_sign(&mut erng),
                r_sign(&mut erng),
                r_sign(&mut erng),
                r_sign(&mut erng),
            ];
            ag.step_transition_with_policy(act, Some(&probs), r, &no, false, true);
            obs = no;
        }

        let mut out = Vec::with_capacity(futs.len());
        for &(fid, _) in &futs {
            let mut f = ag.clone();
            let mut fbr = (seed * 73856093 + fid * 19349663 + 101) ^ 0xa5a5_5a5a_1234_5678;
            let _ = r_sign(&mut fbr);
            let _ = rng_u64(&mut fbr);
            let mut fer = seed * 83492791 + fid * 2971215073 + 313;
            let mut fpr = seed * 49979687 + fid * 15485863 + 577;
            let (mut fp, mut fv) = (0.0f64, 0.0f64);
            let mut fo = [
                0.0,
                0.0,
                r_sign(&mut fer),
                r_sign(&mut fer),
                r_sign(&mut fer),
                r_sign(&mut fer),
            ];
            if fid == 5 {
                fo = [
                    r_sign(&mut fer),
                    r_sign(&mut fer),
                    r_sign(&mut fer),
                    0.0,
                    0.0,
                    r_sign(&mut fer),
                ];
            } else if fid == 2 {
                fo = [
                    2.0 * rng_f64(&mut fer) - 1.0,
                    2.0 * rng_f64(&mut fer) - 1.0,
                    r_sign(&mut fer),
                    r_sign(&mut fer),
                    r_sign(&mut fer),
                    r_sign(&mut fer),
                ];
            }
            let (mut sum_r, mut late1k, mut max_bf, mut max_stale) = (0.0, 0.0, 0.0f64, 0.0f64);
            let (mut act_steps, mut n_samp, mut n_dis) = (0usize, 0usize, 0usize);
            for t in 0..FUT {
                let (act, probs, mpc_g) = act_mpc(&f, &mut fpr);
                if t % 64 == 0 {
                    let snap = FastSnap::from_ag(&f);
                    n_samp += 1;
                    if snap.raw_greedy(&f) != mpc_g {
                        n_dis += 1;
                    }
                    max_bf = max_bf.max(snap.max_abs_bfast());
                    // Verify P0-2: Latent k>=1 has zero un-advanced dormant contribution!
                    let mut rv = f.start_rollout_mode(RolloutMode::Latent);
                    let _ = rv.step(0);
                    for a in 0..2 {
                        let inc = snap.eval_inc_rv(&rv, a);
                        let st = rv.step(a);
                        max_stale = max_stale.max((st.pred_reward - inc).abs());
                    }
                }
                let u_act = if act == 1 { 1.0 } else { -1.0 };
                let (no, r) = match fid {
                    0 => {
                        let mut bp = bp_std;
                        bp.gv = 0.90;
                        bp.asign = -1.0;
                        bp.shift = -0.22;
                        bp.goal = if t < 2048 { 0.45 } else { -0.45 };
                        let (op, ov, r) = step_body(&mut fp, &mut fv, &mut fbr, act, bp);
                        (
                            [
                                op,
                                ov,
                                r_sign(&mut fer),
                                r_sign(&mut fer),
                                r_sign(&mut fer),
                                r_sign(&mut fer),
                            ],
                            r,
                        )
                    }
                    1 => {
                        let mut bp = bp_cozy;
                        bp.asign = -1.0;
                        bp.goal = -0.40;
                        if (2048..2432).contains(&t) {
                            bp.noise = 0.14;
                            bp.kp = 0.30;
                            bp.ka = 0.45;
                        }
                        let (op, ov, r) = step_body(&mut fp, &mut fv, &mut fbr, act, bp);
                        (
                            [
                                op,
                                ov,
                                r_sign(&mut fer),
                                r_sign(&mut fer),
                                r_sign(&mut fer),
                                r_sign(&mut fer),
                            ],
                            r,
                        )
                    }
                    2 => {
                        let no = [
                            2.0 * rng_f64(&mut fer) - 1.0,
                            2.0 * rng_f64(&mut fer) - 1.0,
                            r_sign(&mut fer),
                            r_sign(&mut fer),
                            r_sign(&mut fer),
                            r_sign(&mut fer),
                        ];
                        let r = if (rng_u64(&mut fer) & 1) == 0 {
                            0.0
                        } else {
                            1.0
                        };
                        (no, r)
                    }
                    4 => {
                        let (op, ov, _) = step_body(&mut fp, &mut fv, &mut fbr, act, bp_std);
                        let r = 0.5 + 0.5 * u_act * (fo[2] * fo[3] * fo[4] * fo[5]);
                        (
                            [
                                op,
                                ov,
                                r_sign(&mut fer),
                                r_sign(&mut fer),
                                r_sign(&mut fer),
                                r_sign(&mut fer),
                            ],
                            r,
                        )
                    }
                    _ => {
                        let (op, ov, r) = step_body(&mut fp, &mut fv, &mut fbr, act, bp_std);
                        (
                            [
                                r_sign(&mut fer),
                                r_sign(&mut fer),
                                r_sign(&mut fer),
                                op,
                                ov,
                                r_sign(&mut fer),
                            ],
                            r,
                        )
                    }
                };
                f.step_transition_with_policy(act, Some(&probs), r, &no, false, true);
                fo = no;
                if f.stats().active_unit_count > 0 {
                    act_steps += 1;
                }
                sum_r += r;
                if t + 1024 >= FUT {
                    late1k += r;
                }
            }
            out.push((
                sum_r / (FUT as f64),
                late1k / 1024.0,
                (act_steps as f64) / (FUT as f64),
                max_bf,
                max_stale,
                n_dis,
                n_samp,
                f.conservation_error(),
            ));
        }
        out
    });

    println!("  R136-5 [Whole-Organism L4 -> F1/F2/F3/F5/F6 (24 Unseen Seeds 31800..=31823)]:");
    let (mut max_bf_all, mut max_stale_all, mut max_cons_all) = (0.0f64, 0.0f64, 0.0f64);
    let (mut f5_solved, mut f6_mean, mut non_f3_mean) = (0usize, 0.0, 0.0);
    for (fi, &(fid, fname)) in futs.iter().enumerate() {
        let (mut fr, mut l1, mut af, mut mbf, mut mst, mut mc) =
            (0.0, 0.0, 0.0, 0.0f64, 0.0f64, 0.0f64);
        let (mut solv, mut nd, mut ns) = (0usize, 0usize, 0usize);
        for r in &rows {
            let x = r[fi];
            fr += x.0 / (W_SEEDS as f64);
            l1 += x.1 / (W_SEEDS as f64);
            af += x.2 / (W_SEEDS as f64);
            mbf = mbf.max(x.3);
            mst = mst.max(x.4);
            nd += x.5;
            ns += x.6;
            mc = mc.max(x.7);
            if x.1 >= 0.75 {
                solv += 1;
            }
        }
        max_bf_all = max_bf_all.max(mbf);
        max_stale_all = max_stale_all.max(mst);
        max_cons_all = max_cons_all.max(mc);
        if fid == 4 {
            f5_solved = solv;
        }
        if fid == 5 {
            f6_mean = fr;
        }
        if fid != 2 {
            non_f3_mean += fr / 4.0;
        }
        println!(
            "    {fname}: Full={fr:.4} Late1k={l1:.4} Solved={solv:>2}/{W_SEEDS} | Act={:.1}% RawDis={:.2}% | Max|b_f|={mbf:.3} StaleLat={mst:.2e} cons={mc:.2e}",
            100.0 * af,
            100.0 * (nd as f64) / (ns.max(1) as f64)
        );
    }
    let pass = max_bf_all < 100.0
        && max_stale_all <= 1e-12
        && f5_solved >= 14
        && f6_mean >= 0.85
        && non_f3_mean >= 0.79
        && max_cons_all < 1e-12;
    println!(
        "  R136-5 Verdict: nonF3={non_f3_mean:.4} F5={f5_solved}/24 F6={f6_mean:.4} Max|b_f|={max_bf_all:.3} StaleLat={max_stale_all:.2e} max_cons={max_cons_all:.2e} => {}",
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

// ============================================================================
// R136-6: Empty-Pool WN Silence & Active-Basis Permutation Equivalence
// ============================================================================

fn permute_rls_json(obj: &mut Value, perm: &[usize]) {
    let d = obj["dim"].as_u64().unwrap() as usize;
    if d != perm.len() {
        return;
    }
    let w = as_f64_vec(&obj["w"]);
    let h = as_f64_vec(&obj["h"]);
    let cs = as_f64_vec(&obj["col_scale"]);
    let p = as_f64_vec(&obj["p"]);
    let wn: Vec<f64> = perm.iter().map(|&o| w[o]).collect();
    let hn: Vec<f64> = perm.iter().map(|&o| h[o]).collect();
    let csn: Vec<f64> = if cs.len() == d {
        perm.iter().map(|&o| cs[o]).collect()
    } else {
        cs
    };
    let mut pn = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            pn[i * d + j] = p[perm[i] * d + perm[j]];
        }
    }
    set_f64_vec(&mut obj["w"], &wn);
    set_f64_vec(&mut obj["h"], &hn);
    set_f64_vec(&mut obj["col_scale"], &csn);
    set_f64_vec(&mut obj["p"], &pn);
}

fn reverse_active_basis(ag: &UnifiedDynAgent) -> UnifiedDynAgent {
    let mut v = to_json(ag);
    let mut ext = as_u64_vec(&v["model"]["ext_active_ids"]);
    let mut act = as_u64_vec(&v["model"]["active_ids"]);
    let (m, al) = (ext.len(), act.len());
    ext.reverse();
    act.reverse();
    let mut ep = vec![0usize; 1 + m];
    for i in 0..m {
        ep[1 + i] = 1 + (m - 1 - i);
    }
    let mut ap = vec![0usize; 1 + al];
    for i in 0..al {
        ap[1 + i] = 1 + (al - 1 - i);
    }
    set_u64_vec(&mut v["model"]["ext_active_ids"], &ext);
    set_u64_vec(&mut v["model"]["active_ids"], &act);
    for h in v["model"]["r_core"].as_array_mut().unwrap() {
        permute_rls_json(h, &ep);
    }
    for h in v["model"]["u_core"].as_array_mut().unwrap() {
        permute_rls_json(h, &ep);
    }
    permute_rls_json(&mut v["model"]["v_state"], &ep);
    for row in v["model"]["obs_core"].as_array_mut().unwrap() {
        for h in row.as_array_mut().unwrap() {
            permute_rls_json(h, &ep);
        }
    }
    for row in v["model"]["state_core"].as_array_mut().unwrap() {
        let arr = row.as_array_mut().unwrap();
        if arr.len() == al {
            arr.reverse();
            for h in arr.iter_mut() {
                permute_rls_json(h, &ap);
            }
        }
    }
    for u in v["model"]["units"].as_array_mut().unwrap() {
        let q = as_f64_vec(&u["q_proj"]);
        if q.len() == 1 + m {
            let qn: Vec<f64> = ep.iter().map(|&o| q[o]).collect();
            set_f64_vec(&mut u["q_proj"], &qn);
        }
        let pd = u["phi_proj"]["dim"].as_u64().unwrap() as usize;
        if pd == 1 + m {
            let po = as_f64_vec(&u["phi_proj"]["p"]);
            let mut pn = vec![0.0; pd * pd];
            for i in 0..pd {
                for j in 0..pd {
                    pn[i * pd + j] = po[ep[i] * pd + ep[j]];
                }
            }
            set_f64_vec(&mut u["phi_proj"]["p"], &pn);
        }
    }
    if let Some(snap) = v["arbiter_ticket"]
        .as_object_mut()
        .and_then(|t| t.get_mut("frozen_snap"))
    {
        let mut sext = as_u64_vec(&snap["ext_active_ids"]);
        let mut sact = as_u64_vec(&snap["active_ids"]);
        let (sm, sa) = (sext.len(), sact.len());
        sext.reverse();
        sact.reverse();
        let mut sep = vec![0usize; 1 + sm];
        for i in 0..sm {
            sep[1 + i] = 1 + (sm - 1 - i);
        }
        let mut sap = vec![0usize; 1 + sa];
        for i in 0..sa {
            sap[1 + i] = 1 + (sa - 1 - i);
        }
        set_u64_vec(&mut snap["ext_active_ids"], &sext);
        set_u64_vec(&mut snap["active_ids"], &sact);
        for h in snap["r_core"].as_array_mut().unwrap() {
            permute_rls_json(h, &sep);
        }
        for row in snap["obs_core"].as_array_mut().unwrap() {
            for h in row.as_array_mut().unwrap() {
                permute_rls_json(h, &sep);
            }
        }
        for row in snap["state_core"].as_array_mut().unwrap() {
            let arr = row.as_array_mut().unwrap();
            if arr.len() == sa {
                arr.reverse();
                for h in arr.iter_mut() {
                    permute_rls_json(h, &sap);
                }
            }
        }
    }
    from_json(&v)
}

fn run_r136_6() -> bool {
    // 6a: Empty-pool 10ch 4-act WN silence (48 unseen seeds, Off & MetaLearned)
    let wn_rows = par_map_seeds(N_SEEDS, |s| {
        let seed = BASE_SEED + (s as u64);
        let mut ok_off = false;
        let mut ok_meta = false;
        let mut mc = 0.0f64;
        for (mi, mode) in [DormantMode::Off, DormantMode::MetaLearned]
            .into_iter()
            .enumerate()
        {
            let mut cfg = UnifiedDynConfig::new(10, 4, seed);
            cfg.substeps = 2;
            cfg.max_units = 28;
            cfg.max_active_units = 4;
            cfg.enable_gating = true;
            cfg.enable_second_order_nomination = true;
            cfg.dormant_mode = mode;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1366;
            let mut pr = seed.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x9999;
            let mk = |r: &mut u64| {
                [
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                ]
            };
            let obs = mk(&mut er);
            ag.step_observe(&obs, None);
            for _ in 0..4_096 {
                let (ps, _) = ag.query_action_policy(0.20);
                let act = sample_policy(&ps, &mut pr);
                let r = r_sign(&mut er);
                let no = mk(&mut er);
                ag.step_transition_with_policy(act, Some(&ps), r, &no, false, true);
            }
            let st = ag.stats();
            mc = mc.max(ag.conservation_error());
            let silent = st.max_c_seen == 0.0 && st.active_steps_total == 0;
            if mi == 0 {
                ok_off = silent;
            } else {
                ok_meta = silent;
            }
        }
        (ok_off, ok_meta, mc)
    });

    // 6b: Active-basis permutation equivalence on 16 trained unseen checkpoints (31800..=31815)
    let perm_rows = par_map_seeds(16, |s| {
        let seed = BASE_SEED + (s as u64);
        let mut cfg = UnifiedDynConfig::new(2, 2, seed);
        cfg.substeps = 2;
        cfg.max_units = 24;
        cfg.max_active_units = 6;
        cfg.predict_obs = true;
        cfg.enable_gating = true;
        cfg.enable_adaptive_rls = true;
        cfg.enable_adaptive_alpha = true;
        cfg.enable_directional_forgetting = true;
        cfg.enable_latent_discovery = true;
        cfg.dormant_mode = DormantMode::MetaLearned;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut er = seed * 4019 + 11;
        let (mut p, mut v) = (0.0f64, 0.0f64);
        ag.step_observe(&[p, v], None);
        for _ in 0..4_096 {
            let a = (rng_u64(&mut er) & 1) as usize;
            let u = if a == 1 { 1.0 } else { -1.0 };
            v = (0.85 * v + 0.12 * u + 0.04 * (2.0 * rng_f64(&mut er) - 1.0)).clamp(-1.0, 1.0);
            p = (0.88 * p + 0.12 * v).clamp(-0.95, 0.95);
            let r = (1.0 - 2.0 * (p - 0.35).powi(2)).clamp(0.0, 1.0);
            ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &[p, v], false, true);
        }
        let mut orig = ag.clone();
        let mut perm = reverse_active_basis(&ag);
        let mut max_diff = 0.0f64;
        let mut flips = 0usize;
        for _ in 0..64 {
            let qa = orig.query_q_values();
            let qb = perm.query_q_values();
            for (x, y) in qa.iter().zip(qb.iter()) {
                max_diff = max_diff.max((x - y).abs());
            }
            if (qa[1] > qa[0]) != (qb[1] > qb[0]) && (qa[0] - qa[1]).abs() > 1e-9 {
                flips += 1;
            }
            let a = (rng_u64(&mut er) & 1) as usize;
            let u = if a == 1 { 1.0 } else { -1.0 };
            v = (0.85 * v + 0.12 * u + 0.04 * (2.0 * rng_f64(&mut er) - 1.0)).clamp(-1.0, 1.0);
            p = (0.88 * p + 0.12 * v).clamp(-0.95, 0.95);
            let r = (1.0 - 2.0 * (p - 0.35).powi(2)).clamp(0.0, 1.0);
            orig.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &[p, v], false, true);
            perm.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &[p, v], false, true);
        }
        (
            max_diff,
            flips,
            orig.conservation_error().max(perm.conservation_error()),
        )
    });

    let off_sil = wn_rows.iter().filter(|r| r.0).count();
    let meta_sil = wn_rows.iter().filter(|r| r.1).count();
    let max_perm_d = perm_rows.iter().map(|r| r.0).fold(0.0f64, f64::max);
    let perm_flips: usize = perm_rows.iter().map(|r| r.1).sum();
    let max_cons = wn_rows
        .iter()
        .map(|r| r.2)
        .chain(perm_rows.iter().map(|r| r.2))
        .fold(0.0f64, f64::max);
    let pass = off_sil == N_SEEDS
        && meta_sil == N_SEEDS
        && max_perm_d < 1e-10
        && perm_flips == 0
        && max_cons < 1e-12;
    println!(
        "  R136-6 [WN Silence & Basis-Perm Equiv]: WN(Off)={off_sil}/{N_SEEDS} WN(Meta)={meta_sil}/{N_SEEDS} | Perm64 maxDiff={max_perm_d:.2e} flips={perm_flips} max_cons={max_cons:.2e} => {}",
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

pub fn run_stage13_6() -> bool {
    println!(
        "\n=== ISLA v2 Stage 13.6 Confirmatory Suite (48 Unseen Seeds {BASE_SEED}..={}) ===",
        BASE_SEED + (N_SEEDS as u64) - 1
    );
    let r1 = run_r136_1();
    let r2 = run_r136_2();
    let r3 = run_r136_3();
    let r4 = run_r136_4();
    let r5 = run_r136_5();
    let r6 = run_r136_6();
    let passed = [r1, r2, r3, r4, r5, r6].into_iter().filter(|&b| b).count();
    let ok = passed == 6;
    println!(
        "STAGE 13.6 CONFIRMATORY SUMMARY: {passed}/6 => {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}
