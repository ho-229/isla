//! ISLA v2 Stage 13.8 Confirmatory Suite (`R138-1`..`R138-6`, 48 Unseen Seeds `32000..=32047`).
//!
//! Frozen in Commit 1 (`docs/SPEC-STAGE13.8.md`) BEFORE running unseen seeds in Commit 2.
//! Evaluates true architectural subtraction:
//!   - Whole-organization scalar reliability `gamma_{S, a}` replacing deleted `IncSlotCal`;
//!   - Unified symmetric `OrgProposal(S -> S')` replacing deleted 1D `w_swap` and asymmetric DropShadow.

use isla_core::dynamics::{SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig};
use isla_core::{DormantMode, RolloutMode, load_bytes, save_bytes};
use serde::ser::{Impossible, SerializeStruct, Serializer};
use serde_json::{Value, json};

use super::{par_map_seeds, rng_f64, rng_u64};

const SEED_BASE: u64 = 32_000;
const N_SEEDS: usize = 48;
const N_SEEDS_24: usize = 24;

#[inline]
fn r_sign(s: &mut u64) -> f64 {
    if (rng_u64(s) & 1) == 0 { -1.0 } else { 1.0 }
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

// Fast read-only snapshot for `Max|b_fast|` and `StaleLat` checks in R138-5.
#[derive(Clone, Debug, Default, serde::Deserialize)]
struct FastHead {
    w: Vec<f64>,
}

#[derive(Clone, Debug, Default, serde::Deserialize)]
struct FastEntry {
    b_fast: Vec<f64>,
}

#[derive(Clone, Debug, Default)]
struct FastDormSnap {
    ext_ids: Vec<u64>,
    r_core: Vec<FastHead>,
    inc_gamma: Vec<f64>,
    entries: Vec<FastEntry>,
}

impl FastDormSnap {
    fn from_agent(ag: &UnifiedDynAgent) -> Self {
        let mut s = Self::default();
        let _ = serde::Serialize::serialize(ag, &mut s);
        s
    }
    fn max_abs_b_fast(&self) -> f64 {
        self.entries
            .iter()
            .flat_map(|e| e.b_fast.iter())
            .fold(0.0f64, |m, &b| m.max(b.abs()))
    }
    fn eval_inc_rv(&self, rv: &isla_core::dynamics::RolloutView<'_>, act: usize) -> f64 {
        let Some(h) = self.r_core.get(act) else {
            return 0.0;
        };
        let g = self.inc_gamma.get(act).copied().unwrap_or(1.0);
        let mut s = h.w.first().copied().unwrap_or(0.0);
        for (idx, &id) in self.ext_ids.iter().enumerate() {
            let x = rv.unit_state(id).unwrap_or(0.0);
            let w = h.w.get(1 + idx).copied().unwrap_or(0.0);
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
        key: &'static str,
        v: &T,
    ) -> Result<(), Self::Error> {
        match key {
            "model" | "dormant" => v.serialize(&mut **self)?,
            "ext_active_ids" => self.ext_ids = serde_json::from_slice(&serde_json::to_vec(v)?)?,
            "r_core" => self.r_core = serde_json::from_slice(&serde_json::to_vec(v)?)?,
            "inc_gamma" => self.inc_gamma = serde_json::from_slice(&serde_json::to_vec(v)?)?,
            "entries" => self.entries = serde_json::from_slice(&serde_json::to_vec(v)?)?,
            _ => {}
        }
        Ok(())
    }
    fn end(self) -> Result<(), Self::Error> {
        Ok(())
    }
}

impl Serializer for &mut FastDormSnap {
    type Ok = ();
    type Error = serde_json::Error;
    type SerializeSeq = Impossible<(), serde_json::Error>;
    type SerializeTuple = Impossible<(), serde_json::Error>;
    type SerializeTupleStruct = Impossible<(), serde_json::Error>;
    type SerializeTupleVariant = Impossible<(), serde_json::Error>;
    type SerializeMap = Impossible<(), serde_json::Error>;
    type SerializeStruct = Self;
    type SerializeStructVariant = Impossible<(), serde_json::Error>;
    fn serialize_bool(self, _: bool) -> Result<(), Self::Error> {
        Ok(())
    }
    fn serialize_i8(self, _: i8) -> Result<(), Self::Error> {
        Ok(())
    }
    fn serialize_i16(self, _: i16) -> Result<(), Self::Error> {
        Ok(())
    }
    fn serialize_i32(self, _: i32) -> Result<(), Self::Error> {
        Ok(())
    }
    fn serialize_i64(self, _: i64) -> Result<(), Self::Error> {
        Ok(())
    }
    fn serialize_u8(self, _: u8) -> Result<(), Self::Error> {
        Ok(())
    }
    fn serialize_u16(self, _: u16) -> Result<(), Self::Error> {
        Ok(())
    }
    fn serialize_u32(self, _: u32) -> Result<(), Self::Error> {
        Ok(())
    }
    fn serialize_u64(self, _: u64) -> Result<(), Self::Error> {
        Ok(())
    }
    fn serialize_f32(self, _: f32) -> Result<(), Self::Error> {
        Ok(())
    }
    fn serialize_f64(self, _: f64) -> Result<(), Self::Error> {
        Ok(())
    }
    fn serialize_char(self, _: char) -> Result<(), Self::Error> {
        Ok(())
    }
    fn serialize_str(self, _: &str) -> Result<(), Self::Error> {
        Ok(())
    }
    fn serialize_bytes(self, _: &[u8]) -> Result<(), Self::Error> {
        Ok(())
    }
    fn serialize_none(self) -> Result<(), Self::Error> {
        Ok(())
    }
    fn serialize_some<T: ?Sized + serde::Serialize>(self, v: &T) -> Result<(), Self::Error> {
        v.serialize(self)
    }
    fn serialize_unit(self) -> Result<(), Self::Error> {
        Ok(())
    }
    fn serialize_unit_struct(self, _: &'static str) -> Result<(), Self::Error> {
        Ok(())
    }
    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
    ) -> Result<(), Self::Error> {
        Ok(())
    }
    fn serialize_newtype_struct<T: ?Sized + serde::Serialize>(
        self,
        _: &'static str,
        v: &T,
    ) -> Result<(), Self::Error> {
        v.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + serde::Serialize>(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: &T,
    ) -> Result<(), Self::Error> {
        Ok(())
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Err(serde::ser::Error::custom("n/a"))
    }
    fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, Self::Error> {
        Err(serde::ser::Error::custom("n/a"))
    }
    fn serialize_tuple_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        Err(serde::ser::Error::custom("n/a"))
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Err(serde::ser::Error::custom("n/a"))
    }
    fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Err(serde::ser::Error::custom("n/a"))
    }
    fn serialize_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Ok(self)
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Err(serde::ser::Error::custom("n/a"))
    }
}

fn split_active_cancel(ag: &UnifiedDynAgent, shift: f64) -> UnifiedDynAgent {
    let mut v = to_json(ag);
    let ext: Vec<u64> = v["model"]["ext_active_ids"]
        .as_array()
        .expect("ext")
        .iter()
        .map(|x| x.as_u64().expect("id"))
        .collect();
    let orig = ext[0];
    let nid = v["model"]["next_unit_id"].as_u64().expect("nid");
    v["model"]["next_unit_id"] = json!(nid + 1);
    let mut cu = v["model"]["units"]
        .as_array()
        .expect("u")
        .iter()
        .find(|u| u["id"].as_u64() == Some(orig))
        .expect("orig")
        .clone();
    cu["id"] = json!(nid);
    v["model"]["units"].as_array_mut().expect("um").push(cu);
    for k in ["states", "v_states", "last_gates"] {
        let val = v["rt"][k]
            .as_array()
            .expect("rt")
            .iter()
            .find(|p| p[0].as_u64() == Some(orig))
            .expect("p")[1]
            .clone();
        v["rt"][k]
            .as_array_mut()
            .expect("rtm")
            .push(json!([nid, val]));
    }
    if let Some(snaps) = v["rt"]["last_substep_states"].as_array_mut() {
        for s in snaps.iter_mut() {
            let val = s
                .as_array()
                .expect("s")
                .iter()
                .find(|p| p[0].as_u64() == Some(orig))
                .expect("sp")[1]
                .clone();
            s.as_array_mut().expect("sm").push(json!([nid, val]));
        }
    }
    v["model"]["ext_active_ids"] = json!([orig, nid]);
    v["model"]["active_ids"] = json!([orig, nid]);
    for h in v["model"]["r_core"].as_array_mut().expect("rc") {
        let w: Vec<f64> = h["w"]
            .as_array()
            .expect("w")
            .iter()
            .map(|x| x.as_f64().expect("f"))
            .collect();
        let hh: Vec<f64> = h["h"]
            .as_array()
            .expect("h")
            .iter()
            .map(|x| x.as_f64().expect("f"))
            .collect();
        let p: Vec<f64> = h["p"]
            .as_array()
            .expect("p")
            .iter()
            .map(|x| x.as_f64().expect("f"))
            .collect();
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
    for u in v["model"]["units"].as_array_mut().expect("um2") {
        u["q_proj"] = json!([0.0, 0.0, 0.0]);
        u["phi_proj"]["dim"] = json!(3);
        let r = u["phi_proj"]["ridge"].as_f64().expect("ridge");
        let mut p3 = vec![0.0; 9];
        for i in 0..3 {
            p3[i * 3 + i] = 1.0 / r;
        }
        u["phi_proj"]["p"] = json!(p3);
    }
    from_json(&v)
}

fn gl2_transform_static(ag: &UnifiedDynAgent, tmat: [[f64; 2]; 2]) -> UnifiedDynAgent {
    let det = tmat[0][0] * tmat[1][1] - tmat[0][1] * tmat[1][0];
    let tinv = [
        [tmat[1][1] / det, -tmat[0][1] / det],
        [-tmat[1][0] / det, tmat[0][0] / det],
    ];
    let mut v = to_json(ag);
    let ext: Vec<u64> = v["model"]["ext_active_ids"]
        .as_array()
        .expect("ext")
        .iter()
        .map(|x| x.as_u64().expect("id"))
        .collect();
    for h in v["model"]["r_core"].as_array_mut().expect("rc") {
        let mut w: Vec<f64> = h["w"]
            .as_array()
            .expect("w")
            .iter()
            .map(|x| x.as_f64().expect("f"))
            .collect();
        let w1 = tinv[0][0] * w[1] + tinv[1][0] * w[2];
        let w2 = tinv[0][1] * w[1] + tinv[1][1] * w[2];
        w[1] = w1;
        w[2] = w2;
        h["w"] = json!(w);
    }
    let st = v["rt"]["states"].as_array_mut().expect("st");
    let p0 = st
        .iter()
        .position(|e| e[0].as_u64() == Some(ext[0]))
        .expect("p0");
    let p1 = st
        .iter()
        .position(|e| e[0].as_u64() == Some(ext[1]))
        .expect("p1");
    let x0 = st[p0][1].as_f64().expect("x0");
    let x1 = st[p1][1].as_f64().expect("x1");
    st[p0][1] = json!(tmat[0][0] * x0 + tmat[0][1] * x1);
    st[p1][1] = json!(tmat[1][0] * x0 + tmat[1][1] * x1);
    from_json(&v)
}

// ============================================================================
// R138-1: Elimination of Add/Drop Self-Cancellation & Synergy (48 Unseen Seeds)
// ============================================================================

fn run_r138_1() -> bool {
    println!(
        "\n--- R138-1: Elimination of Add/Drop Self-Cancellation (1A 4u/Empty, 1B Synergy/WN, {N_SEEDS} Unseen Seeds) ---"
    );
    let mut max_cons = 0.0f64;
    let mut res = Vec::new();
    for (label, org, out) in [
        ("NoOrg  Out=1", false, true),
        ("SymOrg Out=0", true, false),
        ("SymOrg Out=1", true, true),
    ] {
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = SEED_BASE + (s as u64);
            let run_1a = |prewire: bool| -> (f64, u64, u64, f64) {
                let mut cfg = UnifiedDynConfig::new(2, 2, seed + if prewire { 11 } else { 23 });
                cfg.substeps = 2;
                cfg.max_units = if prewire { 8 } else { 32 };
                cfg.max_active_units = 4;
                cfg.enable_evolution = !prewire;
                cfg.enable_gating = true;
                cfg.dormant_mode = DormantMode::Off;
                cfg.alpha_pool = vec![1.0, 0.25, 0.125, 0.0625];
                cfg.enable_org_shadow = org;
                cfg.observe_outcome = out;
                let mut ag = UnifiedDynAgent::new(cfg);
                if prewire {
                    let u_s = ag.add_unit(
                        SignedSrc::new(Src::Act(1), false),
                        SignedSrc::new(Src::Outcome, false),
                        SignedSrc::ONE,
                        1.0,
                        false,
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
                        false,
                    );
                }
                let mut er = seed.wrapping_mul(6364136223846793005).wrapping_add(17);
                let mut pr = seed * 31337 + 91;
                let mut regime = r_sign(&mut er);
                let mut h = r_sign(&mut er);
                let mut obs = [r_sign(&mut er), r_sign(&mut er)];
                ag.step_observe(&obs, None);
                let mut hits = 0usize;
                for t in 0..(12_288 + 2_048) {
                    let learn = t < 12_288;
                    let q = ag.query_q_values();
                    let (act, probs) = if learn {
                        eps_greedy_2(&q, 0.20, &mut pr)
                    } else {
                        (greedy_2(&q, &mut pr), [0.5, 0.5])
                    };
                    let u = if act == 1 { 1.0 } else { -1.0 };
                    let r = u * h;
                    if !learn && u == h {
                        hits += 1;
                    }
                    if rng_f64(&mut er) < (1.0 / 64.0) {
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
                let st = ag.stats();
                (
                    (hits as f64) / 2048.0,
                    st.org_add_commits,
                    st.org_drop_commits,
                    ag.conservation_error(),
                )
            };
            let (a4, add4, drp4, c1) = run_1a(true);
            let (ae, adde, drpe, c2) = run_1a(false);

            let run_1b = |wn: bool| -> (f64, usize, f64) {
                let mut cfg = UnifiedDynConfig::new(2, 2, seed + if wn { 77 } else { 55 });
                cfg.substeps = 2;
                cfg.max_units = 6;
                cfg.max_active_units = 4;
                cfg.enable_evolution = false;
                cfg.enable_gating = false;
                cfg.dormant_mode = DormantMode::Off;
                cfg.enable_org_shadow = org;
                cfg.observe_outcome = out;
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
                let mut zt = 0.5f64;
                let mut o = [r_sign(&mut er), reg];
                ag.step_observe(&o, None);
                let (tr, te) = if wn { (4_096, 0) } else { (8_192, 2_048) };
                let mut hits = 0usize;
                for t in 0..(tr + te) {
                    let learn = t < tr;
                    let (a, probs) = if learn {
                        eps_greedy_2(&ag.query_q_values(), 0.25, &mut pr)
                    } else {
                        (greedy_2(&ag.query_q_values(), &mut pr), [0.5, 0.5])
                    };
                    let u = if a == 1 { 1.0 } else { -1.0 };
                    let want = if zt >= 0.5 { o[0] } else { -o[0] };
                    let r = if wn {
                        r_sign(&mut er)
                    } else {
                        u * want * if rng_f64(&mut er) < 0.15 { -1.0 } else { 1.0 }
                    };
                    if !learn && u == want {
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
                    o = [r_sign(&mut er), zo];
                    ag.step_transition_with_policy(
                        a,
                        if learn { Some(&probs) } else { None },
                        r,
                        &o,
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
            let (syn, _, c3) = run_1b(false);
            let (_, wn_fa, c4) = run_1b(true);
            (
                a4,
                add4,
                drp4,
                ae,
                adde,
                drpe,
                syn,
                wn_fa,
                c1.max(c2).max(c3).max(c4),
            )
        });
        let n = N_SEEDS as f64;
        let a4 = rows.iter().map(|r| r.0).sum::<f64>() / n;
        let add4: u64 = rows.iter().map(|r| r.1).sum();
        let drp4: u64 = rows.iter().map(|r| r.2).sum();
        let ae = rows.iter().map(|r| r.3).sum::<f64>() / n;
        let adde: u64 = rows.iter().map(|r| r.4).sum();
        let drpe: u64 = rows.iter().map(|r| r.5).sum();
        let syn = rows.iter().map(|r| r.6).sum::<f64>() / n;
        let wn: usize = rows.iter().map(|r| r.7).sum();
        let mc = rows.iter().map(|r| r.8).fold(0.0f64, f64::max);
        max_cons = max_cons.max(mc);
        println!(
            "  {label:<14} | 1A_4u={:.2}%(add={add4:>2},drop={drp4:>2}) | 1A_Emp={:.2}%(add={adde:>2},drop={drpe:>2}) | 1B_Syn={:.2}% | WN_FA={wn}/48",
            100.0 * a4,
            100.0 * ae,
            100.0 * syn
        );
        res.push((a4, drp4, ae, syn, wn));
    }
    let ok = res[2].0 >= 0.71
        && (res[2].0 - res[0].0) >= 0.10
        && res[2].1 <= 6
        && res[1].0 <= 0.525
        && res[2].2 >= res[0].2 - 0.015
        && res[1].3 >= 0.90
        && res[2].3 >= 0.90
        && (res[1].3 - res[0].3) >= 0.10
        && res[1].4 == 0
        && res[2].4 == 0
        && max_cons < 1e-12;
    println!(
        "  R138-1 Verdict: max_cons={max_cons:.2e} => {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

// ============================================================================
// R138-2: CE-1 Duplicates, Absent Safety & GL(2) WITH Whole-Org Calibration ON
// ============================================================================

fn run_r138_2() -> bool {
    println!(
        "\n--- R138-2: CE-1 Duplicates, Absent Safety & GL(2) WITH Whole-Org Gamma ON ({N_SEEDS} Unseen Seeds) ---"
    );
    let rows = par_map_seeds(N_SEEDS, |s| {
        let seed = SEED_BASE + 1000 + (s as u64);
        let mk_dup = |org: bool| {
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 4;
            cfg.max_active_units = 4;
            cfg.enable_gating = false;
            cfg.enable_evolution = false;
            cfg.enable_dormant_retention = false;
            cfg.dormant_mode = DormantMode::MetaLearned;
            cfg.disable_incumbent_calibration = false;
            cfg.enable_org_shadow = org;
            let mut ag = UnifiedDynAgent::new(cfg);
            let _ = ag.add_unit(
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
            (ag, er)
        };
        let (ag_no, er_no) = mk_dup(false);
        let mut can_no = split_active_cancel(&ag_no, 2.0);
        let mut rno = er_no ^ 0xdead;
        for _ in 0..3_072 {
            let a = (rng_u64(&mut rno) & 1) as usize;
            let r = if (rng_u64(&mut rno) & 1) == 0 {
                0.0
            } else {
                1.0
            };
            let no = [r_sign(&mut rno), r_sign(&mut rno)];
            can_no.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &no, false, true);
        }
        let (ag, er) = mk_dup(true);
        let mut evn = split_active_cancel(&ag, 0.0);
        let mut can = split_active_cancel(&ag, 2.0);
        let mut real = can.clone();
        let mut rr = er ^ 0xdead;
        for _ in 0..3_072 {
            let a = (rng_u64(&mut rr) & 1) as usize;
            let r = if (rng_u64(&mut rr) & 1) == 0 {
                0.0
            } else {
                1.0
            };
            let no = [r_sign(&mut rr), r_sign(&mut rr)];
            evn.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &no, false, true);
            can.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &no, false, true);
        }
        let mut r2 = er ^ 0xbeef;
        let mut o2 = [r_sign(&mut r2), r_sign(&mut r2)];
        real.step_observe(&o2, None);
        for _ in 0..2_048 {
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

        // Empty-pool 10ch-4act WN silence
        let mut wcfg = UnifiedDynConfig::new(10, 4, seed + 300);
        wcfg.substeps = 2;
        wcfg.max_units = 24;
        wcfg.max_active_units = 4;
        wcfg.dormant_mode = DormantMode::MetaLearned;
        wcfg.disable_incumbent_calibration = false;
        wcfg.enable_org_shadow = true;
        let mut wag = UnifiedDynAgent::new(wcfg);
        let mut wr = seed * 3331 + 19;
        let mut wo = [0.0; 10];
        for x in &mut wo {
            *x = r_sign(&mut wr);
        }
        wag.step_observe(&wo, None);
        for _ in 0..3_072 {
            let a = (rng_u64(&mut wr) & 3) as usize;
            let r = r_sign(&mut wr);
            for x in &mut wo {
                *x = r_sign(&mut wr);
            }
            wag.step_transition_with_policy(a, Some(&[0.25; 4]), r, &wo, false, true);
        }
        let emp_wn = usize::from(wag.stats().max_c_seen == 0.0);

        // Absent channel safety
        let mut acfg = UnifiedDynConfig::new(2, 2, seed + 500);
        acfg.substeps = 1;
        acfg.max_units = 4;
        acfg.max_active_units = 2;
        acfg.enable_evolution = false;
        acfg.enable_gating = false;
        acfg.dormant_mode = DormantMode::MetaLearned;
        acfg.disable_incumbent_calibration = false;
        acfg.enable_org_shadow = true;
        let mut aag = UnifiedDynAgent::new(acfg);
        let au0 = aag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut ar = seed * 4001 + 7;
        let mut ao = [r_sign(&mut ar), 0.0];
        aag.step_observe(&ao, None);
        for t in 0..600 {
            let a = t & 1;
            let u = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.5 * u * ao[0];
            ao = [r_sign(&mut ar), 0.0];
            aag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &ao, false, true);
        }
        let was_in = aag.units().iter().any(|u| u.id == au0 && u.ext_grounded);
        for t in 0..1_200 {
            let a = t & 1;
            let r = if (rng_u64(&mut ar) & 1) == 0 {
                0.0
            } else {
                1.0
            };
            let no = [0.0, r_sign(&mut ar)];
            aag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &no, false, true);
        }
        let abs_drop = usize::from(was_in && aag.stats().org_drop_commits > 0);

        // Dynamic Rot45 + static Shear GL(2) reversal stress WITH calibration ON
        let mk_gl = || {
            let mut gcfg = UnifiedDynConfig::new(2, 2, seed + 900);
            gcfg.substeps = 1;
            gcfg.max_units = 4;
            gcfg.max_active_units = 2;
            gcfg.enable_evolution = false;
            gcfg.enable_gating = false;
            gcfg.dormant_mode = DormantMode::MetaLearned;
            gcfg.disable_incumbent_calibration = false;
            gcfg.enable_org_shadow = true;
            let mut gag = UnifiedDynAgent::new(gcfg);
            gag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                true,
            );
            gag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                true,
            );
            gag
        };
        let mut ga = mk_gl();
        let mut gb = mk_gl();
        let c = std::f64::consts::FRAC_1_SQRT_2;
        let rot = |o: [f64; 2]| [c * (o[0] + o[1]), c * (-o[0] + o[1])];
        let mut gr = seed * 8887 + 13;
        let mut go = [0.5 * r_sign(&mut gr), 0.5 * r_sign(&mut gr)];
        ga.step_observe(&go, None);
        gb.step_observe(&rot(go), None);
        let mut max_d = 0.0f64;
        let mut flips = 0usize;
        let mut min_g = 1.0f64;
        for t in 0..300usize {
            let qa = ga.query_q_values();
            let qb = gb.query_q_values();
            max_d = max_d.max((qa[0] - qb[0]).abs().max((qa[1] - qb[1]).abs()));
            if (qa[1] > qa[0]) != (qb[1] > qb[0]) && (qa[1] - qa[0]).abs() > 1e-12 {
                flips += 1;
            }
            let a = (rng_u64(&mut gr) & 1) as usize;
            let u = if a == 1 { 1.0 } else { -1.0 };
            let sgn = if t < 200 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.8 * sgn * u * (0.7 * go[0] - 0.5 * go[1]);
            go = [0.5 * r_sign(&mut gr), 0.5 * r_sign(&mut gr)];
            ga.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &go, false, true);
            gb.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &rot(go), false, true);
            if t == 230 {
                let va = to_json(&ga);
                for ai in 0..2 {
                    min_g = min_g.min(
                        va["model"]["dormant"]["inc_gamma"][ai]
                            .as_f64()
                            .unwrap_or(1.0),
                    );
                }
            }
        }
        let qa = ga.query_q_values();
        let qsh = gl2_transform_static(&ga, [[1.0, 0.7], [0.0, 1.0]]).query_q_values();
        max_d = max_d.max((qa[0] - qsh[0]).abs().max((qa[1] - qsh[1]).abs()));
        if (qa[1] > qa[0]) != (qsh[1] > qsh[0]) && (qa[1] - qa[0]).abs() > 1e-12 {
            flips += 1;
        }
        let mc = can_no
            .conservation_error()
            .max(evn.conservation_error())
            .max(can.conservation_error())
            .max(real.conservation_error())
            .max(wag.conservation_error())
            .max(aag.conservation_error())
            .max(ga.conservation_error());
        (
            usize::from(can_no.stats().active_unit_count > 0),
            usize::from(evn.stats().active_unit_count > 0),
            usize::from(can.stats().active_unit_count > 0),
            (hits as f64) / 256.0,
            emp_wn,
            abs_drop,
            max_d,
            flips,
            min_g,
            mc,
        )
    });
    let no_can: usize = rows.iter().map(|r| r.0).sum();
    let evn_s: usize = rows.iter().map(|r| r.1).sum();
    let can_s: usize = rows.iter().map(|r| r.2).sum();
    let real = rows.iter().map(|r| r.3).sum::<f64>() / (N_SEEDS as f64);
    let emp_wn: usize = rows.iter().map(|r| r.4).sum();
    let abs_d: usize = rows.iter().map(|r| r.5).sum();
    let max_gl = rows.iter().map(|r| r.6).fold(0.0f64, f64::max);
    let flips: usize = rows.iter().map(|r| r.7).sum();
    let min_g = rows.iter().map(|r| r.8).fold(1.0f64, f64::min);
    let max_cons = rows.iter().map(|r| r.9).fold(0.0f64, f64::max);
    println!(
        "  2a NoOrg_Can={no_can}/48 | SymOrg+WholeG Evn3k={evn_s}/48 Can3k={can_s}/48 RealKeep={:.2}% EmpWN={emp_wn}/48 AbsDrop={abs_d}/48",
        100.0 * real
    );
    println!(
        "  2b GL(2) Rot45+Shear (WholeG ON): max_q_diff={max_gl:.2e} flips={flips} min_gamma={min_g:.3}"
    );
    let ok = no_can >= 44
        && evn_s <= 1
        && can_s <= 2
        && real >= 0.99
        && emp_wn == N_SEEDS
        && abs_d == 0
        && max_gl <= 1e-12
        && flips == 0
        && min_g < 0.85
        && max_cons < 1e-12;
    println!(
        "  R138-2 Verdict: max_cons={max_cons:.2e} => {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

// ============================================================================
// R138-3: 32-Step Unannounced Silent Return Restored WITHOUT IncSlotCal
// ============================================================================

fn run_r138_3() -> bool {
    println!(
        "\n--- R138-3: 32-Step Unannounced Silent Return A->B->A Without IncSlotCal ({N_SEEDS} Unseen Seeds) ---"
    );
    let v_int = [1.0, -1.0, 0.25, -0.25];
    let v_rev = [-1.0, 1.0, -0.25, 0.25];
    let v_prm = [0.25, -0.25, 1.0, -1.0];
    let mut max_cons = 0.0f64;
    let mut all_ok = true;

    for adapt in [false, true] {
        println!("  [adaptRLS={adapt}, DirFrg={adapt}]");
        let mut arms_m32 = Vec::new();
        for (name, dis_inc) in [("NoGamma+SymOrg   ", true), ("WholeGamma+SymOrg", false)] {
            let rows = par_map_seeds(N_SEEDS, |s| {
                let seed = SEED_BASE + 2000 + (s as u64);
                let mut cfg = UnifiedDynConfig::new(10, 4, seed);
                cfg.substeps = 2;
                cfg.max_units = 24;
                cfg.max_active_units = 4;
                cfg.enable_adaptive_rls = adapt;
                cfg.enable_directional_forgetting = adapt;
                cfg.dormant_mode = DormantMode::Anisotropic;
                cfg.disable_incumbent_calibration = dis_inc;
                cfg.enable_org_shadow = true;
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
                "    {name} | Int={i32:+.4}/{i128:+.4} | Rev={r32:+.4}/{r128:+.4} | Prm={p32:+.4}/{p128:+.4}"
            );
            arms_m32.push((i32, r32, p32));
        }
        let (ng, wg) = (arms_m32[0], arms_m32[1]);
        if !(wg.0 >= 0.35
            && wg.1 >= 0.38
            && wg.2 >= 0.18
            && (wg.0 - ng.0) >= 0.20
            && (wg.1 - ng.1) >= 0.20
            && (wg.2 - ng.2) >= 0.12)
        {
            all_ok = false;
        }
    }
    let ok = all_ok && max_cons < 1e-12;
    println!(
        "  R138-3 Verdict: max_cons={max_cons:.2e} => {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

// ============================================================================
// R138-4: Full-Basis OrgProposal(Swap) Integrity & Pair-B (48 Unseen Seeds)
// ============================================================================

fn run_r138_4() -> bool {
    println!(
        "\n--- R138-4: Full-Basis OrgProposal(Swap) Integrity & Pair-B Hidden Velocity ({N_SEEDS} Unseen Seeds) ---"
    );
    let mut max_cons = 0.0f64;

    // 4a: Asymmetric 80/20 swap selection bias
    let mut bias_res = [0usize; 2];
    for (idx, inc_strong) in [true, false].into_iter().enumerate() {
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = SEED_BASE + 3000 + (s as u64);
            let mut cfg = UnifiedDynConfig::new(2, 1, seed);
            cfg.substeps = 1;
            cfg.max_units = 2;
            cfg.max_active_units = 1;
            cfg.predict_obs = false;
            cfg.enable_evolution = false;
            cfg.enable_action_value = false;
            cfg.enable_gating = false;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u_st = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let u_wk = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let cand_id = if inc_strong { u_wk } else { u_st };
            let mut er = seed * 3313 + 1;
            let gen_step = |er: &mut u64, only_inc: bool| -> ([f64; 2], f64) {
                let sgn = r_sign(er);
                let in_80 = if only_inc {
                    inc_strong
                } else {
                    rng_f64(er) < 0.80
                };
                (if in_80 { [sgn, 0.0] } else { [0.0, sgn] }, 0.5 + 0.5 * sgn)
            };
            let (obs0, mut cur_r) = gen_step(&mut er, true);
            ag.step_observe(&obs0, None);
            for t in 0..5_000usize {
                let (no, nr) = gen_step(&mut er, t < 800);
                ag.step_transition(0, cur_r, &no, false, true);
                cur_r = nr;
            }
            let act_id = ag.units().into_iter().find(|u| u.c > 0.0).map(|u| u.id);
            (
                usize::from(act_id == Some(cand_id)),
                ag.conservation_error(),
            )
        });
        bias_res[idx] = rows.iter().map(|r| r.0).sum();
        max_cons = max_cons.max(rows.iter().map(|r| r.1).fold(0.0f64, f64::max));
    }
    println!(
        "  4a [80/20 Swap Bias]       : weak_mis_swap={}/48 | strong_upgrade={}/48",
        bias_res[0], bias_res[1]
    );

    // 4b: Collinear clone vs novel full-cap swap
    let clone_rows = par_map_seeds(N_SEEDS, |s| {
        let seed = SEED_BASE + 3200 + (s as u64);
        let mut sw = [0usize; 2];
        let mut mc = 0.0f64;
        for (ci, is_clone) in [true, false].into_iter().enumerate() {
            let mut cfg = UnifiedDynConfig::new(3, 2, seed);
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
            let _ = ag.add_unit(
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
                    sw[ci] = 1;
                }
            }
            mc = mc.max(ag.conservation_error());
        }
        (sw[0], sw[1], mc)
    });
    let clone_sw: usize = clone_rows.iter().map(|r| r.0).sum();
    let novel_sw: usize = clone_rows.iter().map(|r| r.1).sum();
    max_cons = max_cons.max(clone_rows.iter().map(|r| r.2).fold(0.0f64, f64::max));
    println!(
        "  4b [Clone vs Novel Swap]   : clone_swaps={clone_sw}/48 | novel_swaps={novel_sw}/48"
    );

    // 4c: Multi-channel 36% -> 81% Lyapunov non-ping-pong
    let lyap_rows = par_map_seeds(N_SEEDS, |s| {
        let seed = SEED_BASE + 3400 + (s as u64);
        let mut cfg = UnifiedDynConfig::new(2, 2, seed);
        cfg.substeps = 2;
        cfg.max_units = 24;
        cfg.max_active_units = 1;
        cfg.predict_obs = true;
        cfg.enable_action_value = true;
        cfg.enable_gating = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut er = seed * 3011 + 1;
        let mut o = [r_sign(&mut er), r_sign(&mut er)];
        ag.step_observe(&o, None);
        for t in 0..12_000usize {
            let a = (rng_u64(&mut er) & 1) as usize;
            let no0 = if rng_f64(&mut er) < 0.80 { o[0] } else { -o[0] };
            let no1 = if t < 4_000 {
                r_sign(&mut er)
            } else if rng_f64(&mut er) < 0.95 {
                o[1]
            } else {
                -o[1]
            };
            o = [no0, no1];
            ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), 0.0, &o, false, true);
        }
        let act_s1 = ag
            .units()
            .iter()
            .any(|u| u.c > 0.0 && (u.j.src == Src::Obs(1) || u.k.src == Src::Obs(1)));
        (
            usize::from(act_s1),
            ag.stats().swaps_total,
            ag.conservation_error(),
        )
    });
    let p2_s1: usize = lyap_rows.iter().map(|r| r.0).sum();
    let avg_sw = lyap_rows.iter().map(|r| r.1 as f64).sum::<f64>() / (N_SEEDS as f64);
    max_cons = max_cons.max(lyap_rows.iter().map(|r| r.2).fold(0.0f64, f64::max));
    println!("  4c [Lyapunov 36%->81% Swap]: p2_s1={p2_s1}/48 | mean_swaps={avg_sw:.2}");

    // 4d: Zero-reward hidden-velocity Pair-B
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
    let mut pb_res = Vec::new();
    for (name, org, out) in [
        ("NoOrg  Out=0", false, false),
        ("SymOrg Out=0", true, false),
        ("SymOrg Out=1", true, true),
    ] {
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = SEED_BASE + 3600 + (s as u64);
            let mut cfg = UnifiedDynConfig::new(1, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 6;
            cfg.predict_obs = true;
            cfg.enable_gating = false;
            cfg.enable_org_shadow = org;
            cfg.observe_outcome = out;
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
        println!("  4d Pair-B {name:<14} | both_ok={pb:>2}/48 | MPC_MAE={mae:.5}");
        pb_res.push((pb, mae));
    }

    let ok = bias_res[0] <= 1
        && bias_res[1] >= 46
        && clone_sw == 0
        && novel_sw >= 46
        && p2_s1 >= 40
        && avg_sw <= 3.0
        && pb_res[1].0 >= 32
        && pb_res[2].0 >= 32
        && pb_res[1].1 <= 0.048
        && pb_res[2].1 <= 0.048
        && pb_res[1].0 == pb_res[2].0
        && pb_res[1].1.to_bits() == pb_res[2].1.to_bits()
        && max_cons < 1e-12;
    println!(
        "  R138-4 Verdict: max_cons={max_cons:.2e} => {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

// ============================================================================
// R138-5: Whole-Organism L4 -> {F1, F2, F3, F5, F6} 4-Arm Comparison (24 Seeds)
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
    #[allow(clippy::too_many_arguments)]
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

fn run_r138_5() -> bool {
    println!(
        "\n--- R138-5: Whole-Organism L4 -> F1/F2/F3/F5/F6 4-Arm Comparison ({N_SEEDS_24} Unseen Seeds, 480 Lives) ---"
    );
    let arms = [
        ("ArmA(WholeG NoOrg  0)", false, false, false),
        ("ArmB(NoG    SymOrg 1)", true, true, true),
        ("ArmC(WholeG SymOrg 0)", false, true, false),
        ("ArmD(WholeG SymOrg 1)", false, true, true),
    ];
    let mut summary = Vec::new();
    let mut max_bf_all = 0.0f64;
    let mut max_stale_all = 0.0f64;
    let mut max_cons = 0.0f64;

    for &(label, dis_inc, org, out) in &arms {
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
            cfg.disable_incumbent_calibration = dis_inc;
            cfg.enable_org_shadow = org;
            cfg.observe_outcome = out;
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
            "  {label:<22} | F1={f1:.4} F2={f2:.4} F5={f5:.4}({f5s:>2}/24) F6={f6:.4} | nonF3={nf3:.4} F3Act={:>5.1}% RawDis={:>5.2}% | |bf|={mbf:.2} Stale={mst:.1e}",
            100.0 * f3a,
            100.0 * rdis
        );
        summary.push((nf3, f6, f3a));
    }
    let ok = summary[1].0 >= 0.805
        && summary[2].0 >= 0.805
        && summary[3].0 >= 0.805
        && summary[2].1 >= 0.88
        && summary[3].1 >= 0.88
        && summary[2].2 <= summary[0].2 - 0.10
        && summary[3].2 <= summary[0].2 - 0.10
        && max_bf_all < 100.0
        && max_stale_all <= 1e-12
        && max_cons < 1e-12;
    println!(
        "  R138-5 Verdict: max|bf|={max_bf_all:.3} Stale={max_stale_all:.1e} cons={max_cons:.2e} => {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

// ============================================================================
// R138-6: Multi-Regime Continuous Stability Under DirFrg+WholeG+SymOrg (48x2)
// ============================================================================

fn run_r138_6() -> bool {
    println!(
        "\n--- R138-6: Multi-Regime Continuous Stability Under DirFrg + WholeGamma + SymOrg ({N_SEEDS} Unseen Seeds x 2) ---"
    );
    let mut max_cons = 0.0f64;
    let mut tot_pk10 = 0usize;
    let mut rls_pk10 = 0usize;
    let mut mean_ok = true;

    for (ci, &(label, ad_alp)) in [
        ("AdaptRLS DirFrg+WholeG+SymOrg", false),
        ("AdaptBth DirFrg+WholeG+SymOrg", true),
    ]
    .iter()
    .enumerate()
    {
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = SEED_BASE + 5000 + (s as u64);
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 6;
            cfg.predict_obs = true;
            cfg.enable_adaptive_rls = true;
            cfg.enable_adaptive_alpha = ad_alp;
            cfg.enable_directional_forgetting = true;
            cfg.dormant_mode = DormantMode::MetaLearned;
            cfg.disable_incumbent_calibration = false;
            cfg.enable_org_shadow = true;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut rng = seed.wrapping_mul(6364136223846793005).wrapping_add(17);
            let mut pol_rng = seed * 31337 + 91;
            let mut perm = [0usize, 1, 2, 3, 4, 5];
            for i in (1..6).rev() {
                let j = (rng_u64(&mut rng) as usize) % (i + 1);
                perm.swap(i, j);
            }
            let (mut p, mut v) = (0.0f64, 0.0f64);
            let mut cue = r_sign(&mut rng);
            let mut cue_timer = 0usize;
            ag.step_observe(&[p, cue], None);
            let (mut sum_r, mut peak_r3m) = (0.0f64, 0.0f64);
            for &kind in &perm {
                let act_sign = if kind == 1 { -1.0 } else { 1.0 };
                let goal: f64 = if kind == 2 { -0.45 } else { 0.45 };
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
        "  R138-6 Verdict: total_pk10={tot_pk10}/96 rls_pk10={rls_pk10}/48 cons={max_cons:.2e} => {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

pub fn run_stage13_8() -> bool {
    println!("=== ISLA v2 Stage 13.8 Confirmatory Suite (48 Unseen Seeds 32000..=32047) ===");
    let r1 = run_r138_1();
    let r2 = run_r138_2();
    let r3 = run_r138_3();
    let r4 = run_r138_4();
    let r5 = run_r138_5();
    let r6 = run_r138_6();
    let passed = [r1, r2, r3, r4, r5, r6].into_iter().filter(|&b| b).count();
    let all = passed == 6;
    println!(
        "\nSTAGE 13.8 SUMMARY: R138-1={} R138-2={} R138-3={} R138-4={} R138-5={} R138-6={} => {} ({passed}/6)",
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
