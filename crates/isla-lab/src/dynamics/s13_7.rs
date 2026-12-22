//! ISLA v2 Stage 13.7 Confirmatory Suite (`R137-1`..`R137-6`, 48 Unseen Seeds `31900..=31947`).
//!
//! Frozen in Commit 1 (`docs/SPEC-STAGE13.7.md`) BEFORE running unseen seeds in Commit 2.
//! Evaluates the 3-timescale convergence hypothesis:
//!   Arm 1a/1b : Stage 13.6 (`inc_slots` ON,  `org_shadow` OFF, `observe_outcome` OFF/ON)
//!   Arm 2a/2b : Unified    (`inc_slots` OFF, `org_shadow` OFF, `observe_outcome` OFF/ON)
//!   Arm 3a/3b : Stage 13.7 (`inc_slots` OFF, `org_shadow` ON,  `observe_outcome` OFF/ON)

use isla_core::dynamics::{SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig};
use isla_core::{DormantMode, RolloutMode, load_bytes, save_bytes};
use serde::ser::{Impossible, SerializeStruct, Serializer};
use serde_json::{Value, json};

use super::{par_map_seeds, rng_f64, rng_u64};

const SEED_BASE: u64 = 31_900;
const N_SEEDS: usize = 48;
const N_SEEDS_24: usize = 24;

#[inline]
fn r_sign(s: &mut u64) -> f64 {
    if (rng_u64(s) & 1) == 0 { -1.0 } else { 1.0 }
}

#[derive(Clone, Copy, Debug)]
struct ArmSpec {
    name: &'static str,
    disable_inc_cal: bool,
    enable_org_shadow: bool,
    observe_outcome: bool,
}

const ARMS_6: [ArmSpec; 6] = [
    ArmSpec {
        name: "Arm1a(13.6 Out=0)",
        disable_inc_cal: false,
        enable_org_shadow: false,
        observe_outcome: false,
    },
    ArmSpec {
        name: "Arm1b(13.6 Out=1)",
        disable_inc_cal: false,
        enable_org_shadow: false,
        observe_outcome: true,
    },
    ArmSpec {
        name: "Arm2a(NoG  Out=0)",
        disable_inc_cal: true,
        enable_org_shadow: false,
        observe_outcome: false,
    },
    ArmSpec {
        name: "Arm2b(NoG  Out=1)",
        disable_inc_cal: true,
        enable_org_shadow: false,
        observe_outcome: true,
    },
    ArmSpec {
        name: "Arm3a(OrgS Out=0)",
        disable_inc_cal: true,
        enable_org_shadow: true,
        observe_outcome: false,
    },
    ArmSpec {
        name: "Arm3b(OrgS Out=1)",
        disable_inc_cal: true,
        enable_org_shadow: true,
        observe_outcome: true,
    },
];

fn apply_arm(cfg: &mut UnifiedDynConfig, arm: ArmSpec) {
    cfg.disable_incumbent_calibration = arm.disable_inc_cal;
    cfg.enable_org_shadow = arm.enable_org_shadow;
    cfg.observe_outcome = arm.observe_outcome;
}

fn eps_greedy_2(q: &[f64], eps: f64, rng: &mut u64) -> (usize, [f64; 2]) {
    if (q[1] - q[0]).abs() <= 1e-12 {
        ((rng_u64(rng) & 1) as usize, [0.5, 0.5])
    } else {
        let best = usize::from(q[1] > q[0]);
        let p = if best == 1 {
            [0.5 * eps, 1.0 - 0.5 * eps]
        } else {
            [1.0 - 0.5 * eps, 0.5 * eps]
        };
        (usize::from(rng_f64(rng) >= p[0]), p)
    }
}

fn greedy_2(q: &[f64], rng: &mut u64) -> usize {
    if (q[1] - q[0]).abs() <= 1e-12 {
        (rng_u64(rng) & 1) as usize
    } else {
        usize::from(q[1] > q[0])
    }
}

fn to_json(ag: &UnifiedDynAgent) -> Value {
    serde_json::from_slice(&save_bytes(ag).expect("save")).expect("json")
}

fn from_json(v: &Value) -> UnifiedDynAgent {
    load_bytes(&serde_json::to_vec(v).expect("enc")).expect("load")
}

fn as_f64_vec(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("f64 arr")
        .iter()
        .map(|x| x.as_f64().expect("f64"))
        .collect()
}

fn set_f64_vec(dst: &mut Value, vals: &[f64]) {
    *dst = Value::Array(vals.iter().map(|&x| json!(x)).collect());
}

// ============================================================================
// Lightweight Read-Only Serializer for R137-4 (Max|b_fast| & Latent k>=1 Check)
// ============================================================================

#[derive(Clone, Debug, Default, serde::Deserialize)]
struct FastHead {
    w: Vec<f64>,
}

#[derive(Clone, Debug, Default, serde::Deserialize)]
struct FastSlot {
    unit_id: u64,
    gamma: Vec<f64>,
}

#[derive(Clone, Debug, Default, serde::Deserialize)]
struct FastEntry {
    b_fast: Vec<f64>,
}

#[derive(Clone, Debug, Default)]
struct FastDormSnap {
    ext_ids: Vec<u64>,
    r_core: Vec<FastHead>,
    inc_slots: Vec<FastSlot>,
    entries: Vec<FastEntry>,
}

impl FastDormSnap {
    fn from_agent(ag: &UnifiedDynAgent) -> Self {
        use serde::Serialize;
        let mut s = Self::default();
        ag.serialize(&mut s).expect("fast ser");
        s
    }

    fn max_abs_b_fast(&self) -> f64 {
        self.entries
            .iter()
            .flat_map(|e| e.b_fast.iter())
            .map(|x| x.abs())
            .fold(0.0f64, f64::max)
    }

    fn eval_inc_rv(&self, rv: &isla_core::RolloutView<'_>, act: usize) -> f64 {
        let Some(h) = self.r_core.get(act) else {
            return 0.0;
        };
        let mut s = h.w.first().copied().unwrap_or(0.0);
        for (idx, &id) in self.ext_ids.iter().enumerate() {
            let x = rv.unit_state(id).unwrap_or(0.0);
            let w = h.w.get(1 + idx).copied().unwrap_or(0.0);
            let g = self
                .inc_slots
                .iter()
                .find(|sl| sl.unit_id == id)
                .and_then(|sl| sl.gamma.get(act).copied())
                .unwrap_or(1.0);
            s += g * w * x;
        }
        s
    }
}

impl SerializeStruct for &mut FastDormSnap {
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

macro_rules! fast_never {
    ($($name:ident : $t:ty),*) => {
        $(fn $name(self, _: $t) -> Result<(), serde_json::Error> { unreachable!() })*
    };
}

impl Serializer for &mut FastDormSnap {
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
    fast_never!(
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
// R137-1: Historical Reliability (Frozen Weights) & Zero-Marginal Synergy (48 Seeds)
// ============================================================================

fn run_r137_1() -> bool {
    println!(
        "\n--- R137-1: Historical Reliability (Frozen-Weight State Adaptation) & Zero-Marginal Synergy ({N_SEEDS} Unseen Seeds) ---"
    );
    let mut stats = Vec::new();
    let mut max_cons = 0.0f64;

    for arm in ARMS_6 {
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = SEED_BASE + (s as u64);
            let run_1a = |prewire: bool, fix_pair: bool| -> (f64, f64, f64) {
                let mut cfg = UnifiedDynConfig::new(2, 2, seed + if prewire { 11 } else { 23 });
                cfg.substeps = 2;
                cfg.max_units = if prewire { 8 } else { 32 };
                cfg.max_active_units = 4;
                cfg.enable_evolution = !prewire;
                cfg.enable_gating = true;
                cfg.dormant_mode = DormantMode::Off;
                cfg.alpha_pool = vec![1.0, 0.25, 0.125, 0.0625];
                apply_arm(&mut cfg, arm);
                if fix_pair {
                    cfg.observe_outcome = true;
                }
                let mut ag = UnifiedDynAgent::new(cfg);
                if prewire {
                    let u_s = ag.add_unit(
                        SignedSrc::new(Src::Act(1), false),
                        SignedSrc::new(Src::Outcome, false),
                        SignedSrc::ONE,
                        1.0,
                        fix_pair,
                    );
                    let u_d = ag.add_unit(
                        SignedSrc::new(Src::Unit(u_s), false),
                        SignedSrc::ONE,
                        SignedSrc::ONE,
                        1.0,
                        false,
                    );
                    let u_z = ag.add_unit(
                        SignedSrc::new(Src::Unit(u_s), false),
                        SignedSrc::new(Src::Unit(u_d), false),
                        SignedSrc::ONE,
                        0.08,
                        false,
                    );
                    let _u_m = ag.add_unit(
                        SignedSrc::new(Src::Unit(u_s), false),
                        SignedSrc::new(Src::Unit(u_z), false),
                        SignedSrc::ONE,
                        1.0,
                        fix_pair,
                    );
                }
                let mut er = seed.wrapping_mul(6364136223846793005).wrapping_add(17);
                let mut pr = seed * 31337 + 91;
                let mut regime = r_sign(&mut er);
                let mut h = r_sign(&mut er);
                let mut obs = [r_sign(&mut er), r_sign(&mut er)];
                ag.step_observe(&obs, None);
                let mut p_stay = 0.5f64;
                let mut h_prev = h;
                let (mut ag_hits, mut by_hits) = (0usize, 0usize);
                for t in 0..(12_288 + 2_048) {
                    let learn = t < 12_288;
                    let q = ag.query_q_values();
                    let (act, probs) = if learn {
                        eps_greedy_2(&q, 0.20, &mut pr)
                    } else {
                        (greedy_2(&q, &mut pr), [0.5, 0.5])
                    };
                    let u_a = if act == 1 { 1.0 } else { -1.0 };
                    let r = u_a * h;
                    if !learn {
                        if u_a == h {
                            ag_hits += 1;
                        }
                        let bp = if (2.0 * p_stay - 1.0) * h_prev >= 0.0 {
                            1.0
                        } else {
                            -1.0
                        };
                        if bp == h {
                            by_hits += 1;
                        }
                    }
                    if t > 0 {
                        let same = h == h_prev;
                        let ls = if same { 0.80 } else { 0.20 };
                        let lf = if same { 0.20 } else { 0.80 };
                        let pp = (p_stay * ls) / (p_stay * ls + (1.0 - p_stay) * lf);
                        p_stay = pp * (63.0 / 64.0) + (1.0 - pp) * (1.0 / 64.0);
                    }
                    h_prev = h;
                    if rng_f64(&mut er) < 1.0 / 64.0 {
                        regime = -regime;
                    }
                    let flp = if rng_f64(&mut er) < 0.20 { -1.0 } else { 1.0 };
                    h = h * regime * flp;
                    obs = [r_sign(&mut er), r_sign(&mut er)];
                    ag.step_transition_with_policy(
                        act,
                        if learn { Some(&probs) } else { None },
                        r,
                        &obs,
                        false,
                        learn,
                    );
                }
                (
                    (ag_hits as f64) / 2048.0,
                    (by_hits as f64) / 2048.0,
                    ag.conservation_error(),
                )
            };
            let (fz_4u, bayes, c1) = run_1a(true, false);
            let (fz_emp, _, c2) = run_1a(false, false);
            let (fz_fix, _, c3) = if arm.name.starts_with("Arm3b") {
                run_1a(true, true)
            } else {
                (0.0, 0.0, 0.0)
            };

            let run_1b = |wn: bool| -> (f64, usize, f64) {
                let mut cfg = UnifiedDynConfig::new(2, 2, seed + if wn { 77 } else { 55 });
                cfg.substeps = 2;
                cfg.max_units = 6;
                cfg.max_active_units = 4;
                cfg.enable_evolution = false;
                cfg.enable_gating = false;
                apply_arm(&mut cfg, arm);
                let mut ag = UnifiedDynAgent::new(cfg);
                let u_s = ag.add_unit(
                    SignedSrc::new(Src::Obs(0), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                let u_z = ag.add_unit(
                    SignedSrc::new(Src::Obs(1), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    0.125,
                    false,
                );
                let _u_sz = ag.add_unit(
                    SignedSrc::new(Src::Unit(u_s), false),
                    SignedSrc::new(Src::Unit(u_z), false),
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                let mut er = seed * 99991 + 31;
                let mut pr = seed * 12347 + 7;
                let mut reg = if (rng_u64(&mut er) & 1) == 0 {
                    0.0
                } else {
                    1.0
                };
                let mut zt = 0.5;
                let mut obs = [r_sign(&mut er), reg];
                ag.step_observe(&obs, None);
                let (tr, te) = if wn { (4_096, 0) } else { (8_192, 2_048) };
                let mut hits = 0usize;
                for t in 0..(tr + te) {
                    let learn = t < tr;
                    let q = ag.query_q_values();
                    let (act, probs) = if learn {
                        eps_greedy_2(&q, 0.25, &mut pr)
                    } else {
                        (greedy_2(&q, &mut pr), [0.5, 0.5])
                    };
                    let u_a = if act == 1 { 1.0 } else { -1.0 };
                    let ts = if zt >= 0.5 { obs[0] } else { -obs[0] };
                    let r = if wn {
                        r_sign(&mut er)
                    } else {
                        u_a * ts * if rng_f64(&mut er) < 0.15 { -1.0 } else { 1.0 }
                    };
                    if !learn && u_a == ts {
                        hits += 1;
                    }
                    if rng_f64(&mut er) < 1.0 / 64.0 {
                        reg = 1.0 - reg;
                    }
                    let zo = if rng_f64(&mut er) < 0.20 {
                        1.0 - reg
                    } else {
                        reg
                    };
                    zt = 0.875 * zt + 0.125 * zo;
                    obs = [r_sign(&mut er), zo];
                    ag.step_transition_with_policy(
                        act,
                        if learn { Some(&probs) } else { None },
                        r,
                        &obs,
                        false,
                        learn,
                    );
                }
                let st = ag.stats();
                (
                    if te > 0 {
                        (hits as f64) / (te as f64)
                    } else {
                        0.0
                    },
                    usize::from(st.max_c_seen > 0.0 || st.active_unit_count > 0),
                    ag.conservation_error(),
                )
            };
            let (syn, _, c4) = run_1b(false);
            let (_, fa, c5) = run_1b(true);
            (
                fz_4u,
                fz_emp,
                fz_fix,
                syn,
                fa,
                bayes,
                c1.max(c2).max(c3).max(c4).max(c5),
            )
        });
        let n = N_SEEDS as f64;
        let m4 = rows.iter().map(|r| r.0).sum::<f64>() / n;
        let me = rows.iter().map(|r| r.1).sum::<f64>() / n;
        let mf = rows.iter().map(|r| r.2).sum::<f64>() / n;
        let ms = rows.iter().map(|r| r.3).sum::<f64>() / n;
        let fa: usize = rows.iter().map(|r| r.4).sum();
        let mb = rows.iter().map(|r| r.5).sum::<f64>() / n;
        let mc = rows.iter().map(|r| r.6).fold(0.0f64, f64::max);
        max_cons = max_cons.max(mc);
        println!(
            "  {:<18} | 1A:4u={:>6.2}% Emp={:>6.2}% | 1B:Syn={:>6.2}% WN_FA={:>2}/48 | Bayes={:>5.2}% cons={mc:.2e}",
            arm.name,
            100.0 * m4,
            100.0 * me,
            100.0 * ms,
            fa,
            100.0 * mb
        );
        if mf > 0.0 {
            println!("    [1A Reference] Fix2={:.2}%", 100.0 * mf);
        }
        stats.push((m4, ms, fa));
    }
    let ok = stats[5].0 >= 0.69
        && stats[5].0 >= stats[1].0 + 0.08
        && stats[0].0 <= 0.525
        && stats[2].0 <= 0.525
        && stats[4].0 <= 0.525
        && stats[4].1 >= 0.88
        && stats[5].1 >= 0.88
        && stats[4].1 >= stats[0].1 + 0.12
        && stats[4].2 == 0
        && stats[5].2 == 0
        && max_cons < 1e-12;
    println!(
        "  R137-1 Verdict: max_cons={max_cons:.2e} => {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

// ============================================================================
// R137-2: CE-1 Duplicate Immortality, Absent Safety, & GL(d) Rot45/Shear (48 Seeds)
// ============================================================================

fn split_active_dup(ag: &UnifiedDynAgent, shift: f64) -> UnifiedDynAgent {
    let mut v = to_json(ag);
    let ext: Vec<u64> = v["model"]["ext_active_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap())
        .collect();
    let orig = ext[0];
    let nid = v["model"]["next_unit_id"].as_u64().unwrap();
    v["model"]["next_unit_id"] = json!(nid + 1);
    let mut cu = v["model"]["units"]
        .as_array()
        .unwrap()
        .iter()
        .find(|u| u["id"].as_u64() == Some(orig))
        .unwrap()
        .clone();
    cu["id"] = json!(nid);
    v["model"]["units"].as_array_mut().unwrap().push(cu);
    for k in ["states", "v_states", "last_gates"] {
        let val = v["rt"][k]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p[0].as_u64() == Some(orig))
            .unwrap()[1]
            .clone();
        v["rt"][k].as_array_mut().unwrap().push(json!([nid, val]));
    }
    if let Some(snaps) = v["rt"]["last_substep_states"].as_array_mut() {
        for s in snaps.iter_mut() {
            let val = s
                .as_array()
                .unwrap()
                .iter()
                .find(|p| p[0].as_u64() == Some(orig))
                .unwrap()[1]
                .clone();
            s.as_array_mut().unwrap().push(json!([nid, val]));
        }
    }
    v["model"]["ext_active_ids"] = json!([orig, nid]);
    v["model"]["active_ids"] = json!([orig, nid]);
    for h in v["model"]["r_core"].as_array_mut().unwrap() {
        let w = as_f64_vec(&h["w"]);
        let hh = as_f64_vec(&h["h"]);
        let p = as_f64_vec(&h["p"]);
        h["dim"] = json!(3);
        h["w"] = json!([w[0], 0.5 * w[1] + shift, 0.5 * w[1] - shift]);
        h["h"] = json!([hh[0], 0.5 * hh[1], 0.5 * hh[1]]);
        h["col_scale"] = json!([1.0, 1.0, 1.0]);
        h["p"] = json!([
            p[0],
            0.5 * p[1],
            0.5 * p[1],
            0.5 * p[2],
            0.25 * p[3] + 0.01,
            0.25 * p[3] - 0.01,
            0.5 * p[2],
            0.25 * p[3] - 0.01,
            0.25 * p[3] + 0.01
        ]);
    }
    for u in v["model"]["units"].as_array_mut().unwrap() {
        u["q_proj"] = json!([0.0, 0.0, 0.0]);
        u["phi_proj"]["dim"] = json!(3);
        let r = u["phi_proj"]["ridge"].as_f64().unwrap();
        let mut p3 = vec![0.0; 9];
        for i in 0..3 {
            p3[i * 3 + i] = 1.0 / r;
        }
        u["phi_proj"]["p"] = json!(p3);
    }
    from_json(&v)
}

fn mat_inv_3(m: &[f64; 9]) -> [f64; 9] {
    let mut a = [[0.0f64; 6]; 3];
    for r in 0..3 {
        for c in 0..3 {
            a[r][c] = m[r * 3 + c];
        }
        a[r][3 + r] = 1.0;
    }
    for col in 0..3 {
        let piv = a[col][col];
        for item in &mut a[col] {
            *item /= piv;
        }
        for r in 0..3 {
            if r != col {
                let f = a[r][col];
                for c in 0..6 {
                    a[r][c] -= f * a[col][c];
                }
            }
        }
    }
    let mut out = [0.0; 9];
    for r in 0..3 {
        for c in 0..3 {
            out[r * 3 + c] = a[r][3 + c];
        }
    }
    out
}

fn apply_gl2_transform(ag: &UnifiedDynAgent, t2: [f64; 4]) -> UnifiedDynAgent {
    let mut v = to_json(ag);
    let ext: Vec<u64> = v["model"]["ext_active_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap())
        .collect();
    let (id0, id1) = (ext[0], ext[1]);
    let tf = [1.0, 0.0, 0.0, 0.0, t2[0], t2[1], 0.0, t2[2], t2[3]];
    let ti = mat_inv_3(&tf);
    let mut tit = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            tit[i * 3 + j] = ti[j * 3 + i];
        }
    }
    let xf_pair = |arr: &mut Value| {
        let a = arr.as_array_mut().unwrap();
        let x0 = a.iter().find(|p| p[0].as_u64() == Some(id0)).unwrap()[1]
            .as_f64()
            .unwrap();
        let x1 = a.iter().find(|p| p[0].as_u64() == Some(id1)).unwrap()[1]
            .as_f64()
            .unwrap();
        let y0 = t2[0] * x0 + t2[1] * x1;
        let y1 = t2[2] * x0 + t2[3] * x1;
        for p in a.iter_mut() {
            if p[0].as_u64() == Some(id0) {
                p[1] = json!(y0);
            } else if p[0].as_u64() == Some(id1) {
                p[1] = json!(y1);
            }
        }
    };
    xf_pair(&mut v["rt"]["states"]);
    xf_pair(&mut v["rt"]["v_states"]);
    let lo = as_f64_vec(&v["rt"]["last_obs"]);
    set_f64_vec(
        &mut v["rt"]["last_obs"],
        &[t2[0] * lo[0] + t2[1] * lo[1], t2[2] * lo[0] + t2[3] * lo[1]],
    );
    let xf_rls = |h: &mut Value| {
        let w = as_f64_vec(&h["w"]);
        let hh = as_f64_vec(&h["h"]);
        let p = as_f64_vec(&h["p"]);
        let mut wn = vec![0.0; 3];
        let mut hn = vec![0.0; 3];
        let mut tmp = vec![0.0; 9];
        let mut pn = vec![0.0; 9];
        for i in 0..3 {
            for j in 0..3 {
                wn[i] += tit[i * 3 + j] * w[j];
                hn[i] += tit[i * 3 + j] * hh[j];
                for k in 0..3 {
                    tmp[i * 3 + j] += tit[i * 3 + k] * p[k * 3 + j];
                }
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    pn[i * 3 + j] += tmp[i * 3 + k] * ti[k * 3 + j];
                }
            }
        }
        set_f64_vec(&mut h["w"], &wn);
        set_f64_vec(&mut h["h"], &hn);
        set_f64_vec(&mut h["p"], &pn);
    };
    for h in v["model"]["r_core"].as_array_mut().unwrap() {
        xf_rls(h);
    }
    for row in v["model"]["obs_core"].as_array_mut().unwrap() {
        let arr = row.as_array_mut().unwrap();
        for h in arr.iter_mut() {
            xf_rls(h);
        }
        let w0 = as_f64_vec(&arr[0]["w"]);
        let w1 = as_f64_vec(&arr[1]["w"]);
        let h0 = as_f64_vec(&arr[0]["h"]);
        let h1 = as_f64_vec(&arr[1]["h"]);
        set_f64_vec(
            &mut arr[0]["w"],
            &(0..3)
                .map(|i| t2[0] * w0[i] + t2[1] * w1[i])
                .collect::<Vec<_>>(),
        );
        set_f64_vec(
            &mut arr[1]["w"],
            &(0..3)
                .map(|i| t2[2] * w0[i] + t2[3] * w1[i])
                .collect::<Vec<_>>(),
        );
        set_f64_vec(
            &mut arr[0]["h"],
            &(0..3)
                .map(|i| t2[0] * h0[i] + t2[1] * h1[i])
                .collect::<Vec<_>>(),
        );
        set_f64_vec(
            &mut arr[1]["h"],
            &(0..3)
                .map(|i| t2[2] * h0[i] + t2[3] * h1[i])
                .collect::<Vec<_>>(),
        );
    }
    let units = v["model"]["units"].as_array_mut().unwrap();
    let m0 = units
        .iter()
        .find(|u| u["id"].as_u64() == Some(id0))
        .unwrap()["x_mean"]
        .as_f64()
        .unwrap();
    let m1 = units
        .iter()
        .find(|u| u["id"].as_u64() == Some(id1))
        .unwrap()["x_mean"]
        .as_f64()
        .unwrap();
    for u in units.iter_mut() {
        if u["id"].as_u64() == Some(id0) {
            u["x_mean"] = json!(t2[0] * m0 + t2[1] * m1);
        } else if u["id"].as_u64() == Some(id1) {
            u["x_mean"] = json!(t2[2] * m0 + t2[3] * m1);
        }
    }
    from_json(&v)
}

fn run_r137_2() -> bool {
    println!(
        "\n--- R137-2: CE-1 Duplicate Pruning, Absent-Channel Safety, & GL(d) Rot45/Shear ({N_SEEDS} Unseen Seeds) ---"
    );
    let mut max_cons = 0.0f64;
    let test_arms = [ARMS_6[0], ARMS_6[4], ARMS_6[5]];
    let mut res_2a = Vec::new();
    let mut abs_drop = [0usize; 3];

    for (ai, &arm) in test_arms.iter().enumerate() {
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = SEED_BASE + 1000 + (s as u64);
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 4;
            cfg.max_active_units = 4;
            cfg.enable_gating = false;
            cfg.enable_evolution = false;
            cfg.enable_dormant_retention = false;
            apply_arm(&mut cfg, arm);
            let mut ag = UnifiedDynAgent::new(cfg);
            let _u0 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut er = seed * 1009 + 17;
            let mut obs = [r_sign(&mut er), r_sign(&mut er)];
            ag.step_observe(&obs, None);
            for _ in 0..512 {
                let a = (rng_u64(&mut er) & 1) as usize;
                let u = if a == 1 { 1.0 } else { -1.0 };
                let r = 0.5 + 0.5 * u * (obs[0] * obs[1]);
                obs = [r_sign(&mut er), r_sign(&mut er)];
                ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &obs, false, true);
            }
            let mut ev = split_active_dup(&ag, 0.0);
            let mut ca = split_active_dup(&ag, 2.0);
            let mut real = ca.clone();
            let mut re = er ^ 0xdead;
            let mut rc = er ^ 0xdead;
            for _ in 0..3_072 {
                let a = (rng_u64(&mut re) & 1) as usize;
                let r = if (rng_u64(&mut re) & 1) == 0 {
                    0.0
                } else {
                    1.0
                };
                let no = [r_sign(&mut re), r_sign(&mut re)];
                ev.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &no, false, true);
                let a2 = (rng_u64(&mut rc) & 1) as usize;
                let r2 = if (rng_u64(&mut rc) & 1) == 0 {
                    0.0
                } else {
                    1.0
                };
                let no2 = [r_sign(&mut rc), r_sign(&mut rc)];
                ca.step_transition_with_policy(a2, Some(&[0.5, 0.5]), r2, &no2, false, true);
            }
            let mut r2 = er ^ 0x1234;
            let mut o2 = obs;
            for _ in 0..1_024 {
                let a = (rng_u64(&mut r2) & 1) as usize;
                let u = if a == 1 { 1.0 } else { -1.0 };
                let r = 0.5 + 0.5 * u * (o2[0] * o2[1]);
                o2 = [r_sign(&mut r2), r_sign(&mut r2)];
                real.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o2, false, true);
            }
            let mut hits = 0usize;
            for _ in 0..256 {
                let a = greedy_2(&real.query_q_values(), &mut r2);
                let u = if a == 1 { 1.0 } else { -1.0 };
                if u == o2[0] * o2[1] {
                    hits += 1;
                }
                o2 = [r_sign(&mut r2), r_sign(&mut r2)];
                real.step_transition_with_policy(a, None, 0.0, &o2, false, false);
            }
            // Empty-pool 10ch 4act WN silence
            let mut wcfg = UnifiedDynConfig::new(10, 4, seed + 555);
            wcfg.max_units = 24;
            wcfg.max_active_units = 4;
            wcfg.dormant_mode = DormantMode::MetaLearned;
            apply_arm(&mut wcfg, arm);
            let mut wag = UnifiedDynAgent::new(wcfg);
            let mut wr = seed * 7919 + 3;
            let mut wo = [0.0; 10];
            for x in &mut wo {
                *x = r_sign(&mut wr);
            }
            wag.step_observe(&wo, None);
            for _ in 0..4_096 {
                let a = (rng_u64(&mut wr) & 3) as usize;
                let r = r_sign(&mut wr);
                for x in &mut wo {
                    *x = r_sign(&mut wr);
                }
                wag.step_transition_with_policy(a, Some(&[0.25; 4]), r, &wo, false, true);
            }
            let wns =
                usize::from(wag.stats().max_c_seen == 0.0 && wag.stats().active_steps_total == 0);

            // 2b: Absent/unexcited channel preservation
            let mut acfg = UnifiedDynConfig::new(2, 2, seed + 888);
            acfg.substeps = 1;
            acfg.max_units = 4;
            acfg.max_active_units = 2;
            acfg.enable_gating = false;
            acfg.enable_evolution = false;
            apply_arm(&mut acfg, arm);
            let mut aag = UnifiedDynAgent::new(acfg);
            let ua0 = aag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut ar = seed * 3313 + 5;
            let mut ao = [r_sign(&mut ar), 0.0];
            aag.step_observe(&ao, None);
            for _ in 0..600 {
                let a = (rng_u64(&mut ar) & 1) as usize;
                let u = if a == 1 { 1.0 } else { -1.0 };
                let r = 0.5 + 0.5 * u * ao[0];
                ao = [r_sign(&mut ar), 0.0];
                aag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &ao, false, true);
            }
            let was_in = aag.units().iter().any(|u| u.id == ua0 && u.ext_grounded);
            let mut a_drop = 0usize;
            for _ in 0..1_200 {
                let a = (rng_u64(&mut ar) & 1) as usize;
                let r = if (rng_u64(&mut ar) & 1) == 0 {
                    0.0
                } else {
                    1.0
                };
                ao = [0.0, r_sign(&mut ar)];
                aag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &ao, false, true);
            }
            if was_in && aag.stats().org_drop_commits > 0 {
                a_drop = 1;
            }
            let cons = ev
                .conservation_error()
                .max(ca.conservation_error())
                .max(real.conservation_error())
                .max(wag.conservation_error())
                .max(aag.conservation_error());
            (
                usize::from(ev.stats().active_unit_count > 0),
                usize::from(ca.stats().active_unit_count > 0),
                (hits as f64) / 256.0,
                wns,
                a_drop,
                cons,
            )
        });
        let ev3: usize = rows.iter().map(|r| r.0).sum();
        let ca3: usize = rows.iter().map(|r| r.1).sum();
        let rk = rows.iter().map(|r| r.2).sum::<f64>() / (N_SEEDS as f64);
        let ws: usize = rows.iter().map(|r| r.3).sum();
        let ad: usize = rows.iter().map(|r| r.4).sum();
        let mc = rows.iter().map(|r| r.5).fold(0.0f64, f64::max);
        max_cons = max_cons.max(mc);
        abs_drop[ai] = ad;
        println!(
            "  {:<18} | Evn3k={:>2}/48 Can3k={:>2}/48 | RealKeep={:>6.2}% | EmpWN={:>2}/48 | AbsDrop={:>2}/48 cons={mc:.2e}",
            arm.name,
            ev3,
            ca3,
            100.0 * rk,
            ws,
            ad
        );
        res_2a.push((ev3, ca3, rk, ws));
    }

    // 2c: GL(d) Rot45 & Shear Reversal Stress (24 unseen seeds, MetaLearned + NoG + OrgShadow)
    let c45 = std::f64::consts::FRAC_1_SQRT_2;
    let gl_rows = par_map_seeds(N_SEEDS_24, |s| {
        let seed = SEED_BASE + (s as u64);
        let mut max_d = 0.0f64;
        let mut flips = 0usize;
        for t2 in [[c45, -c45, c45, c45], [1.0, 0.6, 0.0, 1.0]] {
            let mut cfg = UnifiedDynConfig::new(2, 2, seed + 2200);
            cfg.substeps = 1;
            cfg.max_units = 4;
            cfg.max_active_units = 2;
            cfg.predict_obs = true;
            cfg.enable_gating = false;
            cfg.enable_evolution = false;
            cfg.enable_dormant_retention = false;
            cfg.enable_predictive_survival = false;
            cfg.enable_predictive_baseline = false;
            cfg.enable_latent_discovery = false;
            cfg.dormant_mode = DormantMode::MetaLearned;
            cfg.disable_incumbent_calibration = true;
            cfg.enable_org_shadow = true;
            cfg.readout_lambda = 0.80;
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
            let mut er = seed * 3571 + 29;
            let step_l = |o: [f64; 2], a: usize, rev: bool, r: &mut u64| -> ([f64; 2], f64) {
                let u = if a == 1 { 1.0 } else { -1.0 };
                let (sc, rs) = if rev { (0.08, -1.0) } else { (1.0, 1.0) };
                let no = [
                    (0.65 * o[0]
                        + 0.15 * o[1]
                        + 0.06 * sc * u
                        + 0.08 * sc * (2.0 * rng_f64(r) - 1.0))
                        .clamp(-0.45, 0.45),
                    (-0.10 * o[0] + 0.60 * o[1] - 0.05 * sc * u
                        + 0.08 * sc * (2.0 * rng_f64(r) - 1.0))
                        .clamp(-0.45, 0.45),
                ];
                let rw = 0.5 + rs * 0.4 * u * (0.8 * o[0] - 0.5 * o[1]) + 0.05 * (o[0] + o[1]);
                (no, rw)
            };
            let mut o = [0.1, -0.1];
            ag.step_observe(&o, None);
            for _ in 0..512 {
                let a = (rng_u64(&mut er) & 1) as usize;
                let (no, rw) = step_l(o, a, false, &mut er);
                ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), rw, &no, false, true);
                o = no;
            }
            let mut tr = apply_gl2_transform(&ag, t2);
            let mut oa = ag.clone();
            for _ in 0..256 {
                let a = (rng_u64(&mut er) & 1) as usize;
                let (no, rw) = step_l(o, a, true, &mut er);
                let no_t = [t2[0] * no[0] + t2[1] * no[1], t2[2] * no[0] + t2[3] * no[1]];
                oa.step_transition_with_policy(a, Some(&[0.5, 0.5]), rw, &no, false, true);
                tr.step_transition_with_policy(a, Some(&[0.5, 0.5]), rw, &no_t, false, true);
                let qa = oa.query_q_values_without_dormant();
                let qb = tr.query_q_values_without_dormant();
                for (x, y) in qa.iter().zip(qb.iter()) {
                    max_d = max_d.max((x - y).abs());
                }
                if (qa[1] > qa[0]) != (qb[1] > qb[0]) && (qa[1] - qa[0]).abs() > 1e-9 {
                    flips += 1;
                }
                o = no;
            }
        }
        (max_d, flips)
    });
    let gl_diff = gl_rows.iter().map(|r| r.0).fold(0.0f64, f64::max);
    let gl_flips: usize = gl_rows.iter().map(|r| r.1).sum();
    println!(
        "  2c [GL(d) Rot45+Shear Reversal Stress, 24 seeds]: max_calG_diff={gl_diff:.2e} flips={gl_flips}"
    );

    let ok = res_2a[0].1 >= 44
        && res_2a[1].1 <= 2
        && res_2a[2].1 <= 2
        && res_2a[1].0 <= 2
        && res_2a[2].0 <= 2
        && res_2a[1].2 >= 0.99
        && res_2a[2].2 >= 0.99
        && res_2a[1].3 == N_SEEDS
        && res_2a[2].3 == N_SEEDS
        && abs_drop[1] == 0
        && abs_drop[2] == 0
        && gl_diff <= 1e-12
        && gl_flips == 0
        && max_cons < 1e-12;
    println!(
        "  R137-2 Verdict: max_cons={max_cons:.2e} => {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

// ============================================================================
// R137-3: Hidden Velocity Pair-B & Higher-Order Parity (48 Unseen Seeds)
// ============================================================================

fn run_r137_3() -> bool {
    println!(
        "\n--- R137-3: Hidden Velocity Pair-B & 3/4-Way Parity Under Outcome Control ({N_SEEDS} Unseen Seeds) ---"
    );
    let phys = |p: f64, v: f64, a: usize| -> (f64, f64) {
        let u = if a == 1 { 1.0 } else { -1.0 };
        let nv = 0.92 * v + 0.08 * u;
        (0.98 * p + 0.30 * nv, nv)
    };
    let build_pref = |vt: f64, acts: [usize; 8]| -> Vec<(f64, usize)> {
        let (mut p, mut v) = (0.0, vt);
        for &a in acts.iter().rev() {
            let u = if a == 1 { 1.0 } else { -1.0 };
            p = (p - 0.30 * v) / 0.98;
            v = (v - 0.08 * u) / 0.92;
        }
        let mut out = vec![(p, 0)];
        for &a in &acts {
            (p, v) = phys(p, v, a);
            out.push((p, a));
        }
        out
    };
    let pref_pos = build_pref(0.40, [1, 0, 1, 0, 1, 0, 1, 1]);
    let pref_neg = build_pref(-0.40, [1, 0, 1, 0, 1, 0, 1, 1]);
    let mpc6 = |ag: &UnifiedDynAgent, goal: f64| -> usize {
        let (mut ba, mut bc) = (0, f64::INFINITY);
        for mask in 0..64usize {
            let mut rv = ag.start_rollout();
            let mut cost = 0.0;
            for k in 0..6 {
                let st = rv.step((mask >> k) & 1);
                let pp = st.pred_obs.as_ref().map_or(0.0, |v| v[0]);
                cost += (pp - goal).powi(2);
            }
            if cost < bc {
                bc = cost;
                ba = mask & 1;
            }
        }
        ba
    };

    let mut max_cons = 0.0f64;
    let mut pb_res = Vec::new();
    for arm in [ARMS_6[0], ARMS_6[4], ARMS_6[5]] {
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = SEED_BASE + 3000 + (s as u64);
            let mut cfg = UnifiedDynConfig::new(1, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 6;
            cfg.predict_obs = true;
            cfg.enable_gating = false;
            apply_arm(&mut cfg, arm);
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed * 4019 + 1;
            let (mut p, mut v) = (0.0, 0.0);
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
            let ev_p = |pref: &[(f64, usize)]| -> usize {
                let mut e = ag.clone();
                e.reset_episode();
                e.step_observe(&[pref[0].0], None);
                for &(np, a) in pref.iter().skip(1) {
                    e.step_transition(a, 0.0, &[np], false, false);
                }
                mpc6(&e, 0.0)
            };
            let both_ok = ev_p(&pref_pos) == 0 && ev_p(&pref_neg) == 1;
            let mut e = ag.clone();
            e.reset_episode();
            let (mut cp, mut cv) = (0.0, 0.0);
            e.step_observe(&[cp], None);
            let mut mae = 0.0;
            for t in 0..256usize {
                let g = if t < 128 { 0.45 } else { -0.45 };
                let a = mpc6(&e, g);
                (cp, cv) = phys(cp, cv, a);
                e.step_transition(a, 0.0, &[cp], false, false);
                mae += (cp - g).abs();
            }
            (usize::from(both_ok), mae / 256.0, ag.conservation_error())
        });
        let pb: usize = rows.iter().map(|r| r.0).sum();
        let mae = rows.iter().map(|r| r.1).sum::<f64>() / (N_SEEDS as f64);
        let mc = rows.iter().map(|r| r.2).fold(0.0f64, f64::max);
        max_cons = max_cons.max(mc);
        println!(
            "  3a {:<18} | Pair-B={pb:>2}/48 | MPC_MAE={mae:.5} | cons={mc:.2e}",
            arm.name
        );
        pb_res.push((pb, mae));
    }

    // 3b: 3-way & 4-way parity for Arm3a (48 unseen seeds)
    let par_rows = par_map_seeds(N_SEEDS, |s| {
        let seed = SEED_BASE + 3500 + (s as u64);
        let run_p = |k: usize, steps: usize| -> (usize, f64) {
            let mut cfg = UnifiedDynConfig::new(6, 2, seed + (k as u64) * 101);
            cfg.substeps = 2;
            cfg.max_units = if k == 3 { 28 } else { 32 };
            cfg.max_active_units = 4;
            cfg.enable_gating = true;
            apply_arm(&mut cfg, ARMS_6[4]);
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed * 99991 + (k as u64) * 17;
            let mut pr = seed * 7777 + 3;
            let mut o = [0.0; 6];
            for x in &mut o {
                *x = r_sign(&mut er);
            }
            ag.step_observe(&o, None);
            for _ in 0..steps {
                let (a, probs) = eps_greedy_2(&ag.query_q_values(), 0.20, &mut pr);
                let u = if a == 1 { 1.0 } else { -1.0 };
                let prod: f64 = o.iter().take(k).product();
                let r = 0.5 + 0.5 * u * prod;
                for x in &mut o {
                    *x = r_sign(&mut er);
                }
                ag.step_transition_with_policy(a, Some(&probs), r, &o, false, true);
            }
            let mut hits = 0usize;
            for _ in 0..512 {
                let a = greedy_2(&ag.query_q_values(), &mut pr);
                let u = if a == 1 { 1.0 } else { -1.0 };
                let prod: f64 = o.iter().take(k).product();
                if u == prod {
                    hits += 1;
                }
                for x in &mut o {
                    *x = r_sign(&mut er);
                }
                ag.step_transition_with_policy(a, None, 0.0, &o, false, false);
            }
            (
                usize::from((hits as f64) / 512.0 >= 0.80),
                ag.conservation_error(),
            )
        };
        let (p3, c3) = run_p(3, 8_192);
        let (p4, c4) = run_p(4, 12_288);
        (p3, p4, c3.max(c4))
    });
    let w3: usize = par_rows.iter().map(|r| r.0).sum();
    let w4: usize = par_rows.iter().map(|r| r.1).sum();
    let mc_p = par_rows.iter().map(|r| r.2).fold(0.0f64, f64::max);
    max_cons = max_cons.max(mc_p);
    println!("  3b Arm3a(OrgS Out=0) | 3way={w3}/48 | 4way={w4}/48 | cons={mc_p:.2e}");

    let ok = pb_res[1].0 >= 36
        && pb_res[2].0 >= 36
        && pb_res[1].1 <= 0.048
        && pb_res[2].1 <= 0.048
        && pb_res[1].0 == pb_res[2].0
        && pb_res[1].1.to_bits() == pb_res[2].1.to_bits()
        && w3 >= 44
        && w4 >= 18
        && max_cons < 1e-12;
    println!(
        "  R137-3 Verdict: max_cons={max_cons:.2e} => {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

// ============================================================================
// R137-4: Whole-Organism L4 -> {F1, F2, F3, F5, F6} 4-Arm Comparison (24 Seeds)
// ============================================================================

#[derive(Clone, Debug)]
struct BodyState {
    p: f64,
    v: f64,
    rng: u64,
}

impl BodyState {
    fn new(seed: u64) -> Self {
        Self {
            p: 0.0,
            v: 0.0,
            rng: seed ^ 0xa5a5_5a5a_1234_5678,
        }
    }
    fn step(
        &mut self,
        act: usize,
        gamma_v: f64,
        act_sign: f64,
        goal: f64,
        shift: f64,
        noise_uni: f64,
        kick_prob: f64,
        kick_amp: f64,
    ) -> (f64, f64, f64) {
        let u = if act == 1 { 1.0 } else { -1.0 };
        let kick = if kick_prob > 0.0 && rng_f64(&mut self.rng) < kick_prob {
            kick_amp * r_sign(&mut self.rng)
        } else {
            0.0
        };
        let n = noise_uni * (2.0 * rng_f64(&mut self.rng) - 1.0);
        self.v = (gamma_v * self.v + 0.12 * act_sign * u + kick).clamp(-1.0, 1.0);
        self.p = (0.88 * self.p + 0.12 * self.v + n).clamp(-1.0, 1.0);
        let r = (1.0 - 2.0 * (self.p - goal).powi(2)).clamp(0.0, 1.0);
        ((self.p + shift).clamp(-1.0, 1.0), self.v, r)
    }
}

fn act_mpc3(ag: &UnifiedDynAgent, prng: &mut u64) -> (usize, [f64; 2], i32) {
    let mut best = [f64::NEG_INFINITY; 2];
    for a0 in 0..2 {
        for a1 in 0..2 {
            for a2 in 0..2 {
                let mut rv = ag.start_rollout_mode(RolloutMode::Auto);
                let s0 = rv.step(a0);
                let s1 = rv.step(a1);
                let s2 = rv.step(a2);
                let val = s0.pred_reward + 0.9 * s1.pred_reward + 0.81 * s2.pred_reward;
                if val.is_finite() && val > best[a0] {
                    best[a0] = val;
                }
            }
        }
    }
    if (best[0] - best[1]).abs() <= 1e-12 || !best[0].is_finite() || !best[1].is_finite() {
        (((rng_u64(prng) & 1) as usize), [0.5, 0.5], 0)
    } else if best[1] > best[0] {
        let p = [0.075, 0.925];
        (usize::from(rng_f64(prng) >= p[0]), p, 1)
    } else {
        let p = [0.925, 0.075];
        (usize::from(rng_f64(prng) >= p[0]), p, -1)
    }
}

fn run_r137_4() -> bool {
    println!(
        "\n--- R137-4: Whole-Organism L4 -> F1/F2/F3/F5/F6 4-Arm Comparison ({N_SEEDS_24} Unseen Seeds, 480 Lives) ---"
    );
    let l4_arms = [ARMS_6[0], ARMS_6[2], ARMS_6[4], ARMS_6[5]];
    let mut summary = Vec::new();
    let mut max_bf_all = 0.0f64;
    let mut max_stale_all = 0.0f64;
    let mut max_cons = 0.0f64;

    for arm in l4_arms {
        let rows = par_map_seeds(N_SEEDS_24, |s| {
            let seed = SEED_BASE + (s as u64);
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
            apply_arm(&mut cfg, arm);
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut body = BodyState::new(seed * 99991 + 131);
            let mut er = seed.wrapping_mul(6364136223846793005).wrapping_add(4053);
            let mut pr = seed * 31337 + 407;
            let mut obs = [
                0.0,
                0.0,
                r_sign(&mut er),
                r_sign(&mut er),
                r_sign(&mut er),
                r_sign(&mut er),
            ];
            ag.step_observe(&obs, None);
            for t in 0..16_384usize {
                let (act, probs, _) = act_mpc3(&ag, &mut pr);
                let u = if act == 1 { 1.0 } else { -1.0 };
                let goal = if (12288..14336).contains(&t) {
                    -0.40
                } else {
                    0.40
                };
                let (op, ov, rt) = body.step(act, 0.85, 1.0, goal, 0.0, 0.04, 1.0 / 32.0, 0.25);
                let r = match t {
                    0..3072 | 12288..14336 => rt,
                    3072..7168 | 14336.. => 0.5 + 0.5 * u * (obs[2] * obs[3]),
                    _ => 0.5 + 0.5 * u * (obs[2] * obs[3] * obs[4]),
                };
                obs = [
                    op,
                    ov,
                    r_sign(&mut er),
                    r_sign(&mut er),
                    r_sign(&mut er),
                    r_sign(&mut er),
                ];
                ag.step_transition_with_policy(act, Some(&probs), r, &obs, false, true);
            }

            let run_f = |fid: usize| -> (f64, f64, f64, f64, f64, f64, f64) {
                let mut x = ag.clone();
                let mut b = BodyState::new(seed * 73856093 + (fid as u64) * 19349663 + 101);
                let mut fe = seed * 83492791 + (fid as u64) * 2971215073 + 313;
                let mut fp = seed * 49979687 + (fid as u64) * 15485863 + 577;
                let mut o = [
                    0.0,
                    0.0,
                    r_sign(&mut fe),
                    r_sign(&mut fe),
                    r_sign(&mut fe),
                    r_sign(&mut fe),
                ];
                let (mut sr, mut l1k, mut act_s, mut rdis) = (0.0, 0.0, 0usize, 0usize);
                let (mut mbf, mut mstale) = (0.0f64, 0.0f64);
                for t in 0..4_096usize {
                    if t % 256 == 0 {
                        let snap = FastDormSnap::from_agent(&x);
                        mbf = mbf.max(snap.max_abs_b_fast());
                        let mut rv = x.start_rollout_mode(RolloutMode::Latent);
                        let _ = rv.step(0);
                        for k in 1..3 {
                            let a = k & 1;
                            let inc = snap.eval_inc_rv(&rv, a);
                            let st = rv.step(a);
                            mstale = mstale.max((st.pred_reward - inc).abs());
                        }
                    }
                    let (act, probs, gm) = act_mpc3(&x, &mut fp);
                    let qr = x.query_q_values_without_dormant();
                    let gq = if (qr[1] - qr[0]).abs() <= 1e-12 {
                        0
                    } else if qr[1] > qr[0] {
                        1
                    } else {
                        -1
                    };
                    if gm != 0 && gq != 0 && gm != gq {
                        rdis += 1;
                    }
                    if x.stats().active_unit_count > 0 {
                        act_s += 1;
                    }
                    let u = if act == 1 { 1.0 } else { -1.0 };
                    let (no, r) = match fid {
                        0 => {
                            let g = if t < 2048 { 0.45 } else { -0.45 };
                            let (op, ov, r) =
                                b.step(act, 0.90, -1.0, g, -0.22, 0.04, 1.0 / 32.0, 0.25);
                            (
                                [
                                    op,
                                    ov,
                                    r_sign(&mut fe),
                                    r_sign(&mut fe),
                                    r_sign(&mut fe),
                                    r_sign(&mut fe),
                                ],
                                r,
                            )
                        }
                        1 => {
                            let (nu, kp, ka) = if (2048..2432).contains(&t) {
                                (0.14, 0.30, 0.45)
                            } else {
                                (0.02, 0.0, 0.0)
                            };
                            let (op, ov, r) = b.step(act, 0.85, -1.0, -0.40, 0.0, nu, kp, ka);
                            (
                                [
                                    op,
                                    ov,
                                    r_sign(&mut fe),
                                    r_sign(&mut fe),
                                    r_sign(&mut fe),
                                    r_sign(&mut fe),
                                ],
                                r,
                            )
                        }
                        2 => {
                            let no = [
                                2.0 * rng_f64(&mut fe) - 1.0,
                                2.0 * rng_f64(&mut fe) - 1.0,
                                r_sign(&mut fe),
                                r_sign(&mut fe),
                                r_sign(&mut fe),
                                r_sign(&mut fe),
                            ];
                            let r = if (rng_u64(&mut fe) & 1) == 0 {
                                0.0
                            } else {
                                1.0
                            };
                            (no, r)
                        }
                        3 => {
                            let (op, ov, _) =
                                b.step(act, 0.85, 1.0, 0.40, 0.0, 0.04, 1.0 / 32.0, 0.25);
                            let r = 0.5 + 0.5 * u * (o[2] * o[3] * o[4] * o[5]);
                            (
                                [
                                    op,
                                    ov,
                                    r_sign(&mut fe),
                                    r_sign(&mut fe),
                                    r_sign(&mut fe),
                                    r_sign(&mut fe),
                                ],
                                r,
                            )
                        }
                        _ => {
                            let (op, ov, r) =
                                b.step(act, 0.85, 1.0, 0.40, 0.0, 0.04, 1.0 / 32.0, 0.25);
                            (
                                [
                                    r_sign(&mut fe),
                                    r_sign(&mut fe),
                                    r_sign(&mut fe),
                                    op,
                                    ov,
                                    r_sign(&mut fe),
                                ],
                                r,
                            )
                        }
                    };
                    o = no;
                    x.step_transition_with_policy(act, Some(&probs), r, &o, false, true);
                    sr += r;
                    if t >= 3072 {
                        l1k += r;
                    }
                }
                (
                    sr / 4096.0,
                    l1k / 1024.0,
                    (act_s as f64) / 4096.0,
                    (rdis as f64) / 4096.0,
                    mbf,
                    mstale,
                    x.conservation_error(),
                )
            };
            [run_f(0), run_f(1), run_f(2), run_f(3), run_f(4)]
        });
        let n = N_SEEDS_24 as f64;
        let f1 = rows.iter().map(|r| r[0].0).sum::<f64>() / n;
        let f2 = rows.iter().map(|r| r[1].0).sum::<f64>() / n;
        let f3a = rows.iter().map(|r| r[2].2).sum::<f64>() / n;
        let f5 = rows.iter().map(|r| r[3].0).sum::<f64>() / n;
        let f5s = rows.iter().filter(|r| r[3].1 >= 0.75).count();
        let f6 = rows.iter().map(|r| r[4].0).sum::<f64>() / n;
        let nf3 = 0.25 * (f1 + f2 + f5 + f6);
        let rdis = rows
            .iter()
            .map(|r| (r[0].3 + r[1].3 + r[2].3 + r[3].3 + r[4].3) / 5.0)
            .sum::<f64>()
            / n;
        let mbf = rows
            .iter()
            .flat_map(|r| r.iter())
            .map(|x| x.4)
            .fold(0.0f64, f64::max);
        let mst = rows
            .iter()
            .flat_map(|r| r.iter())
            .map(|x| x.5)
            .fold(0.0f64, f64::max);
        let mc = rows
            .iter()
            .flat_map(|r| r.iter())
            .map(|x| x.6)
            .fold(0.0f64, f64::max);
        max_bf_all = max_bf_all.max(mbf);
        max_stale_all = max_stale_all.max(mst);
        max_cons = max_cons.max(mc);
        println!(
            "  {:<18} | F1={f1:.4} F2={f2:.4} F5={f5:.4}({f5s:>2}/24) F6={f6:.4} | nonF3={nf3:.4} F3Act={:>5.1}% RawDis={:>5.2}% | |bf|={mbf:.2} Stale={mst:.1e}",
            arm.name,
            100.0 * f3a,
            100.0 * rdis
        );
        summary.push((nf3, f5s, f6, f3a));
    }
    let ok = summary[2].0 >= 0.805
        && summary[3].0 >= 0.805
        && summary[2].1 >= 16
        && summary[3].1 >= 16
        && summary[2].2 >= 0.88
        && summary[3].2 >= 0.88
        && summary[2].0 > summary[1].0
        && summary[2].3 <= summary[0].3 - 0.05
        && max_bf_all < 100.0
        && max_stale_all <= 1e-12
        && max_cons < 1e-12;
    println!(
        "  R137-4 Verdict: max|bf|={max_bf_all:.3} Stale={max_stale_all:.1e} cons={max_cons:.2e} => {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

// ============================================================================
// R137-5: Honest Accountability on 32-Step Unannounced Silent Return (48 Seeds)
// ============================================================================

fn run_r137_5() -> bool {
    println!(
        "\n--- R137-5: Honest Accountability on 32-Step Unannounced Silent Return A->B->A ({N_SEEDS} Unseen Seeds) ---"
    );
    let v_int = [1.0, -1.0, 0.25, -0.25];
    let v_rev = [-1.0, 1.0, -0.25, 0.25];
    let v_prm = [0.25, -0.25, 1.0, -1.0];
    let arms = [ARMS_6[0], ARMS_6[2], ARMS_6[4], ARMS_6[5]];
    let mut max_cons = 0.0f64;
    let mut arm1_base = (0.0, 0.0);
    let mut arm2_adp_m128 = 0.0;
    let mut arm3a_adp_m128 = 0.0;

    for adapt in [false, true] {
        println!("  [adaptRLS={adapt}, DirFrg={adapt}]");
        for (ai, &arm) in arms.iter().enumerate() {
            let rows = par_map_seeds(N_SEEDS, |s| {
                let seed = SEED_BASE + 5000 + (s as u64);
                let mut cfg = UnifiedDynConfig::new(10, 4, seed);
                cfg.substeps = 2;
                cfg.max_units = 24;
                cfg.max_active_units = 4;
                cfg.enable_adaptive_rls = adapt;
                cfg.enable_directional_forgetting = adapt;
                cfg.dormant_mode = DormantMode::Anisotropic;
                apply_arm(&mut cfg, arm);
                let mut ag = UnifiedDynAgent::new(cfg);
                let mut er = seed.wrapping_mul(6364136223846793005).wrapping_add(13);
                let mut pr = seed * 31337 + 29;
                let mut obs = [0.0; 10];
                for x in &mut obs {
                    *x = r_sign(&mut er);
                }
                ag.step_observe(&obs, None);
                let step4 = |ag: &mut UnifiedDynAgent,
                             er: &mut u64,
                             pr: &mut u64,
                             obs: &mut [f64; 10],
                             i0: usize,
                             i1: usize,
                             v: [f64; 4]|
                 -> f64 {
                    let q = ag.query_q_values();
                    let mut best = 0;
                    for a in 1..4 {
                        if q[a] > q[best] {
                            best = a;
                        }
                    }
                    let tied = (0..4).filter(|&a| (q[a] - q[best]).abs() <= 1e-12).count();
                    let (act, probs) = if tied > 1 {
                        ((rng_u64(pr) & 3) as usize, [0.25; 4])
                    } else {
                        let mut p = [0.25 / 4.0; 4];
                        p[best] += 0.75;
                        let u = rng_f64(pr);
                        let mut acc = 0.0;
                        let mut ch = 3;
                        for (a, &pa) in p.iter().enumerate() {
                            acc += pa;
                            if u < acc {
                                ch = a;
                                break;
                            }
                        }
                        (ch, p)
                    };
                    let r = v[act] * obs[i0] * obs[i1];
                    for x in obs.iter_mut() {
                        *x = r_sign(er);
                    }
                    ag.step_transition_with_policy(act, Some(&probs), r, obs, false, true);
                    r
                };
                for _ in 0..2_048 {
                    step4(&mut ag, &mut er, &mut pr, &mut obs, 0, 1, v_int);
                }
                for _ in 0..3_072 {
                    step4(&mut ag, &mut er, &mut pr, &mut obs, 2, 3, v_int);
                }
                let fork = |vr: [f64; 4]| -> (f64, f64, f64) {
                    let mut x = ag.clone();
                    let (mut e2, mut p2, mut o2) = (er, pr, obs);
                    let (mut s32, mut s128) = (0.0, 0.0);
                    for t in 0..128 {
                        let r = step4(&mut x, &mut e2, &mut p2, &mut o2, 0, 1, vr);
                        if t < 32 {
                            s32 += r;
                        }
                        s128 += r;
                    }
                    (s32 / 32.0, s128 / 128.0, x.conservation_error())
                };
                let (i32, i128, c1) = fork(v_int);
                let (r32, r128, c2) = fork(v_rev);
                let (p32, p128, c3) = fork(v_prm);
                (i32, i128, r32, r128, p32, p128, c1.max(c2).max(c3))
            });
            let n = N_SEEDS as f64;
            let i32 = rows.iter().map(|r| r.0).sum::<f64>() / n;
            let i128 = rows.iter().map(|r| r.1).sum::<f64>() / n;
            let r32 = rows.iter().map(|r| r.2).sum::<f64>() / n;
            let r128 = rows.iter().map(|r| r.3).sum::<f64>() / n;
            let p32 = rows.iter().map(|r| r.4).sum::<f64>() / n;
            let p128 = rows.iter().map(|r| r.5).sum::<f64>() / n;
            let mc = rows.iter().map(|r| r.6).fold(0.0f64, f64::max);
            max_cons = max_cons.max(mc);
            println!(
                "    {:<18} | Int={i32:+.4}/{i128:+.4} | Rev={r32:+.4}/{r128:+.4} | Prm={p32:+.4}/{p128:+.4}",
                arm.name
            );
            if !adapt && ai == 0 {
                arm1_base = (i32, r32);
            }
            if adapt && ai == 1 {
                arm2_adp_m128 = (i128 + r128 + p128) / 3.0;
            }
            if adapt && ai == 2 {
                arm3a_adp_m128 = (i128 + r128 + p128) / 3.0;
            }
        }
    }
    let ok = arm1_base.0 >= 0.35
        && arm1_base.1 >= 0.38
        && arm3a_adp_m128 >= arm2_adp_m128 + 0.03
        && max_cons < 1e-12;
    println!(
        "  R137-5 Verdict: Arm1_m32=({:+.4},{:+.4}) Arm3a_adp_m128={arm3a_adp_m128:+.4} vs Arm2a={arm2_adp_m128:+.4} cons={max_cons:.2e} => {}",
        arm1_base.0,
        arm1_base.1,
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

// ============================================================================
// R137-6: Multi-Regime Continuous Stability Under DirFrg + OrgShadow (48 Seeds)
// ============================================================================

fn run_r137_6() -> bool {
    println!(
        "\n--- R137-6: Multi-Regime Continuous Stability Under DirFrg + Unified OrgShadow ({N_SEEDS} Unseen Seeds x 2) ---"
    );
    let cfgs = [
        ("AdaptRLS DirFrg+OrgS", true, false),
        ("AdaptBth DirFrg+OrgS", true, true),
    ];
    let mut max_cons = 0.0f64;
    let mut tot_pk10 = 0usize;
    let mut rls_pk10 = 0usize;
    let mut mean_ok = true;

    for (ci, &(label, ad_rls, ad_alp)) in cfgs.iter().enumerate() {
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = SEED_BASE + 6000 + (s as u64);
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 6;
            cfg.predict_obs = true;
            cfg.enable_gating = false;
            cfg.enable_adaptive_rls = ad_rls;
            cfg.enable_adaptive_alpha = ad_alp;
            cfg.enable_directional_forgetting = true;
            cfg.disable_incumbent_calibration = true;
            cfg.enable_org_shadow = true;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut rng = seed.wrapping_mul(6364136223846793005).wrapping_add(131);
            let mut pol_rng = seed * 31337 + 17;
            let mut sched_rng = seed * 7919 + 53;
            let (mut p, mut v, mut cue) = (0.0f64, 0.0f64, r_sign(&mut rng));
            let mut cue_timer = 0u64;
            ag.step_observe(&[p, cue], None);
            let mut sum_r = 0.0;
            let mut peak_r3m = 0.0f64;
            for reg in 0..6usize {
                let kind = if reg == 0 {
                    0
                } else {
                    (rng_u64(&mut sched_rng) % 6) as usize
                };
                let act_sign = if kind == 2 || kind == 3 { -1.0 } else { 1.0 };
                let goal: f64 = if kind == 1 { -0.40 } else { 0.40 };
                let shift = if kind == 3 { 0.25 } else { 0.0 };
                let noise_uni = if kind == 4 { 0.12 } else { 0.04 };
                let kick_prob = if kind == 4 { 0.25 } else { 1.0 / 32.0 };
                let kick_amp = if kind == 4 { 0.45 } else { 0.25 };
                let cue_goal = kind == 5;
                for _ in 0..4_096usize {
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
                                tv = (0.85 * tv + 0.12 * act_sign * u).clamp(-1.2, 1.2);
                                tp = (0.88 * tp + 0.12 * tv).clamp(-0.95, 0.95);
                                let true_o = (tp + shift).clamp(-0.99, 0.99);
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
                        let best = usize::from(b1 > b0);
                        let a = if rng_f64(&mut pol_rng) < 0.15 {
                            (rng_u64(&mut pol_rng) & 1) as usize
                        } else {
                            best
                        };
                        (a, if a == best { 0.925 } else { 0.075 })
                    };
                    let u = if act == 1 { 1.0 } else { -1.0 };
                    let mut xi = noise_uni * (2.0 * rng_f64(&mut rng) - 1.0);
                    if rng_f64(&mut rng) < kick_prob {
                        xi += kick_amp * r_sign(&mut rng);
                    }
                    v = (0.85 * v + 0.12 * act_sign * u + xi).clamp(-1.2, 1.2);
                    p = (0.88 * p + 0.12 * v).clamp(-0.95, 0.95);
                    let g = if cue_goal { goal.abs() * cue } else { goal };
                    let r = (1.0 - 2.0 * (p - g).powi(2)).clamp(-1.5, 1.0);
                    cue_timer += 1;
                    if cue_timer.is_multiple_of(32) {
                        cue = r_sign(&mut rng);
                    }
                    let obs = [(p + shift).clamp(-0.99, 0.99), cue];
                    ag.step_transition_with_prob(act, Some(mu), r, &obs, false, true);
                    sum_r += r;
                }
            }
            (sum_r / 24_576.0, peak_r3m, ag.conservation_error())
        });
        let mut rs: Vec<f64> = rows.iter().map(|r| r.0).collect();
        rs.sort_by(|a, b| a.total_cmp(b));
        let mean_r = rs.iter().sum::<f64>() / (N_SEEDS as f64);
        let p10 = rs[N_SEEDS / 10];
        let min_r = rs[0];
        let pk1 = rows.iter().filter(|r| r.1 > 1.0).count();
        let pk10 = rows.iter().filter(|r| r.1 > 10.0).count();
        let mpk = rows.iter().map(|r| r.1).fold(0.0f64, f64::max);
        let mc = rows.iter().map(|r| r.2).fold(0.0f64, f64::max);
        max_cons = max_cons.max(mc);
        tot_pk10 += pk10;
        if ci == 0 {
            rls_pk10 = pk10;
        }
        if mean_r < 0.82 {
            mean_ok = false;
        }
        println!(
            "  {label}: MeanR={mean_r:.4} P10={p10:.4} Min={min_r:.4} | Pk>1={pk1:>2}/48 Pk>10={pk10:>2}/48 MaxPk={mpk:.2} | cons={mc:.2e}"
        );
    }
    let ok = mean_ok && rls_pk10 <= 1 && tot_pk10 <= 3 && max_cons < 1e-12;
    println!(
        "  R137-6 Verdict: total_pk10={tot_pk10}/96 rls_pk10={rls_pk10}/48 cons={max_cons:.2e} => {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

pub fn run_stage13_7() -> bool {
    println!(
        "\n=== ISLA v2 Stage 13.7 Confirmatory Suite ({N_SEEDS} Unseen Seeds {SEED_BASE}..={}) ===",
        SEED_BASE + (N_SEEDS as u64) - 1
    );
    let r1 = run_r137_1();
    let r2 = run_r137_2();
    let r3 = run_r137_3();
    let r4 = run_r137_4();
    let r5 = run_r137_5();
    let r6 = run_r137_6();
    let passed = [r1, r2, r3, r4, r5, r6].into_iter().filter(|&x| x).count();
    let all = passed == 6;
    println!(
        "\nSTAGE 13.7 CONFIRMATORY SUMMARY: R137-1={} R137-2={} R137-3={} R137-4={} R137-5={} R137-6={} => {} ({passed}/6)",
        if r1 { "PASS" } else { "FAIL" },
        if r2 { "PASS" } else { "FAIL" },
        if r3 { "PASS" } else { "FAIL" },
        if r4 { "PASS" } else { "FAIL" },
        if r5 { "PASS" } else { "FAIL" },
        if r6 { "PASS" } else { "FAIL" },
        if all { "PASS" } else { "FAIL" },
    );
    all
}
