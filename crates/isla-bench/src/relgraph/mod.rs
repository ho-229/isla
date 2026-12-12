//! Core and embodied benchmark suite (`RG1..RG10`) on registered existing v1 baseline seeds `10540..=10551`.
//!
//! Primary mode: `Mode::SpikingBinary` (1-bit sparse spikes);
//! `Mode::SparseScalar` is reported strictly as a continuous reference.

mod extended;

use crate::common::{
    FlatConcatLearner, RelWorld, choose_rel_act, mean, mk_rel_2d, normalize_ed_flag, nu, pat16,
    pmap,
};
use crate::env::arcade::{ArcadeWorld, CourtKind};
use crate::env::sandbox::{PHASE_TICKS, SANDBOX_H, SANDBOX_LEN, SANDBOX_W, SandboxWorld};
use crate::env::{Environment, RETINA_LEN};
use extended::{
    Rg6Seed, Rg7Seed, Rg8Seed, Rg9Seed, Rg10Seed, run_rg6_seed, run_rg7_seed, run_rg8_seed,
    run_rg9_seed, run_rg10_seed,
};
use isla_core::Mode;
use isla_core::relation::{EntityObs, PairRelObs, RelConfig, RelGraph};
use isla_embodied::{EmbodiedAgent, PlayerConfig, StepInput};
use serde::Serialize;
use std::time::Instant;

pub(crate) const SEEDS: [u64; 12] = [
    10540, 10541, 10542, 10543, 10544, 10545, 10546, 10547, 10548, 10549, 10550, 10551,
];

#[derive(Clone, Serialize)]
pub struct GateRow {
    pub id: String,
    pub pass: bool,
    pub detail: String,
}

#[derive(Clone, Serialize)]
pub struct TpRow {
    pub mode: String,
    pub task: String,
    pub ticks: usize,
    pub ticks_per_sec: f64,
    pub us_per_tick: f64,
}

// ---------- RG1: Pure core factorized zero-shot novel-entity transfer ----------
#[derive(Clone, Serialize)]
struct Rg1Seed {
    seed: u64,
    tx_u: f64,
    flat_u: f64,
    rand_u: f64,
    rel_auth: f32,
    pass: bool,
}

fn run_rg1_seed(seed: u64, mode: Mode) -> Rg1Seed {
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[4, 5, 6, 7]));
    let (pc, pd) = (pat16(&[8, 9, 10, 11]), pat16(&[12, 13, 14, 15]));

    // Arm 1: Factorized RelGraph.
    let mut env = RelWorld::new(seed, pa.clone(), pb.clone());
    let mut g = RelGraph::new(RelConfig::new(16, 16, 4, seed, mode)).unwrap();
    let mut rng = seed ^ 0x1010;
    let o0 = env.obs();
    g.reconnect(&o0, None).unwrap();
    let (mut pa_act, mut u) = (None, 0.0f32);
    for t in 0..500usize {
        let ents = env.obs();
        g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        let a = choose_rel_act(&g, &ents, &mut rng, if t < 120 { 100 } else { 10 });
        u = env.step(a);
        pa_act = Some(a);
    }
    let rel_auth = g.rel_max_auth();
    env.replace_contents(pc.clone(), pd.clone());
    let mut tx_u = 0.0f64;
    for _ in 0..250usize {
        let ents = env.obs();
        g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        let a = choose_rel_act(&g, &ents, &mut rng, 8);
        u = env.step(a);
        pa_act = Some(a);
        tx_u += f64::from(u);
    }

    // Arm 2: Non-factorized flat concatenation baseline.
    let mut ef = RelWorld::new(seed, pa.clone(), pb.clone());
    let mut fl = FlatConcatLearner::new(seed, mode);
    let mut rf = seed ^ 0x1010;
    let (mut paf, mut uf) = (None, 0.0f32);
    for t in 0..500usize {
        let ents = ef.obs();
        fl.step(&ents, paf, uf);
        let a = fl.act(&ents, &mut rf, if t < 120 { 100 } else { 10 });
        uf = ef.step(a);
        paf = Some(a);
    }
    ef.replace_contents(pc.clone(), pd.clone());
    let mut flat_u = 0.0f64;
    for _ in 0..250usize {
        let ents = ef.obs();
        fl.step(&ents, paf, uf);
        let a = fl.act(&ents, &mut rf, 8);
        uf = ef.step(a);
        paf = Some(a);
        flat_u += f64::from(uf);
    }

    // Arm 3: Random baseline.
    let mut er = RelWorld::new(seed, pa, pb);
    let mut rr = seed ^ 0x1010;
    for _ in 0..500usize {
        let a = (nu(&mut rr) % 4) as u16;
        er.step(a);
    }
    er.replace_contents(pc, pd);
    let mut rand_u = 0.0f64;
    for _ in 0..250usize {
        let a = (nu(&mut rr) % 4) as u16;
        rand_u += f64::from(er.step(a));
    }

    let pass = tx_u >= 8.0 && tx_u >= flat_u + 5.0 && tx_u >= rand_u + 6.0;
    Rg1Seed {
        seed,
        tx_u,
        flat_u,
        rand_u,
        rel_auth,
        pass,
    }
}

// ---------- RG2: Pure core orthogonal valence reversal & 4-way key rotation remap ----------
#[derive(Clone, Serialize)]
struct Rg2Seed {
    seed: u64,
    rev_u2: f64,
    rev_hce: u32,
    rev_rel_auth: f32,
    remap_ret_or_slot: bool,
    remap_u2: f64,
    rand_u: f64,
    val_preserved: f64,
    pass: bool,
}

fn run_rg2_seed(seed: u64, mode: Mode) -> Rg2Seed {
    let (pa, pb) = (pat16(&[0, 1, 4, 5]), pat16(&[10, 11, 14, 15]));
    let mut env = RelWorld::new(seed, pa.clone(), pb.clone());
    let mut g = RelGraph::new(RelConfig::new(16, 16, 4, seed, mode)).unwrap();
    let mut rng = seed ^ 0x2020;
    let o0 = env.obs();
    g.reconnect(&o0, None).unwrap();
    let (mut pa_act, mut u) = (None, 0.0f32);
    for t in 0..500usize {
        let ents = env.obs();
        g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        let a = choose_rel_act(&g, &ents, &mut rng, if t < 120 { 100 } else { 10 });
        u = env.step(a);
        pa_act = Some(a);
    }
    // Phase 2: Valence reversal.
    env.set_valences(-1.0, 1.0, &pa);
    let (mut rev_u2, mut rev_hce) = (0.0f64, 0u32);
    for t in 0..350usize {
        let ents = env.obs();
        let out = g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        if out.high_conf_error {
            rev_hce += 1;
        }
        let a = choose_rel_act(&g, &ents, &mut rng, 10);
        u = env.step(a);
        pa_act = Some(a);
        if t >= 150 {
            rev_u2 += f64::from(u);
        }
    }
    let rev_rel_auth = g.rel_max_auth();

    // Phase 3: 4-way key rotation remap (content valence stays A=-1, B=+1).
    env.apply_key_remap();
    let rets0 = g.total_rel_retractions();
    let sw0 = g.slot_switches();
    let mut remap_u2 = 0.0f64;
    for t in 0..600usize {
        let ents = env.obs();
        let out = g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        let eps = if out.rel_max_auth < 0.45 { 45 } else { 10 };
        let a = choose_rel_act(&g, &ents, &mut rng, eps);
        u = env.step(a);
        pa_act = Some(a);
        if t >= 300 {
            remap_u2 += f64::from(u);
        }
    }
    let remap_ret_or_slot = g.total_rel_retractions() > rets0 || g.slot_switches() > sw0;
    let (va, _) = g.query_content_val(&pa).unwrap();
    let (vb, _) = g.query_content_val(&pb).unwrap();
    let val_preserved = if va < 0.0 && vb > 0.0 { 1.0 } else { 0.0 };

    // Matched random baseline for Phase 3 second half (300 ticks).
    let mut er = RelWorld::new(seed, pa.clone(), pb);
    er.set_valences(-1.0, 1.0, &pa);
    er.apply_key_remap();
    let mut rr = seed ^ 0x2021;
    let mut rand_u = 0.0f64;
    for _ in 0..300usize {
        rand_u += f64::from(er.step((nu(&mut rr) % 4) as u16));
    }

    let pass = rev_u2 >= 8.0
        && rev_hce >= 1
        && rev_rel_auth >= 0.65
        && remap_ret_or_slot
        && remap_u2 >= 6.0
        && remap_u2 >= rand_u + 5.0
        && val_preserved >= 0.5;
    Rg2Seed {
        seed,
        rev_u2,
        rev_hce,
        rev_rel_auth,
        remap_ret_or_slot,
        remap_u2,
        rand_u,
        val_preserved,
        pass,
    }
}

// ---------- RG3: Direction-1 sparse symbol context substrate (honest + liar retraction) ----------
#[derive(Clone, Serialize)]
struct Rg3Seed {
    seed: u64,
    honest_u: f64,
    no_ctx_u: f64,
    ctx_auth: f32,
    liar_ret: bool,
    liar_end_auth: f32,
    pass: bool,
}

fn run_rg3_seed(seed: u64, mode: Mode) -> Rg3Seed {
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[8, 9, 10, 11]));
    let (s0, s1) = (pat16(&[0, 3, 7, 11]), pat16(&[1, 5, 9, 13]));
    let blank = vec![0u8; 16];

    // Arm 1: Full RelGraph with Direction-1 context_dim=16 substrate.
    let mut env = RelWorld::new(seed, pa.clone(), pb.clone());
    let mut g = RelGraph::new(RelConfig::new(16, 16, 4, seed, mode).with_context(16)).unwrap();
    let mut rng = seed ^ 0x3030;
    let o0 = env.obs();
    g.reconnect(&o0, Some(&s0)).unwrap();
    let (mut pa_act, mut u, mut honest_u) = (None, 0.0f32, 0.0f64);
    for t in 0..1_200usize {
        let rule = (t / 40) % 2;
        if t % 40 == 0 {
            if rule == 0 {
                env.set_valences(1.0, -1.0, &pa);
            } else {
                env.set_valences(-1.0, 1.0, &pa);
            }
        }
        let ctx = if t % 40 == 0 {
            if rule == 0 { &s0 } else { &s1 }
        } else {
            &blank
        };
        let ents = env.obs();
        g.step(Some(&ents), Some(ctx), pa_act, u, 0.0, true)
            .unwrap();
        let a = choose_rel_act(&g, &ents, &mut rng, if t < 150 { 90 } else { 10 });
        u = env.step(a);
        pa_act = Some(a);
        if t >= 600 {
            honest_u += f64::from(u);
        }
    }
    let ctx_auth = g.context_auth();

    // Phase B: Symbol stream turns into an uncorrelated random liar (world fixed A=+1, B=-1;
    // symbol pulses random S0/S1 every 16 ticks, or inverted on first lie, so context adds zero
    // consistent predictive power over plain episodic memory -> context_gate must retract!).
    env.set_valences(1.0, -1.0, &pa);
    let rets0 = g.context_retractions();
    for t in 0..500usize {
        // World flips independently of the noisy/random symbol stream every 40 ticks while symbol
        // emits uncorrelated random S0/S1 pulses every 15 ticks.
        if t % 40 == 0 {
            if (t / 40) % 2 == 0 {
                env.set_valences(-1.0, 1.0, &pa);
            } else {
                env.set_valences(1.0, -1.0, &pa);
            }
        }
        let ctx = if t % 15 == 0 {
            if (nu(&mut rng) & 1) == 0 { &s0 } else { &s1 }
        } else {
            &blank
        };
        let ents = env.obs();
        g.step(Some(&ents), Some(ctx), pa_act, u, 0.0, true)
            .unwrap();
        let a = choose_rel_act(&g, &ents, &mut rng, 15);
        u = env.step(a);
        pa_act = Some(a);
    }
    let liar_ret = g.context_retractions() > rets0;
    let liar_end_auth = g.context_auth();

    // Arm 2: No-context control (context_dim = 0).
    let mut en = RelWorld::new(seed, pa.clone(), pb);
    let mut gn = RelGraph::new(RelConfig::new(16, 16, 4, seed, mode)).unwrap();
    let mut rn = seed ^ 0x3030;
    let on0 = en.obs();
    gn.reconnect(&on0, None).unwrap();
    let (mut pan, mut un, mut no_ctx_u) = (None, 0.0f32, 0.0f64);
    for t in 0..1_200usize {
        let rule = (t / 40) % 2;
        if t % 40 == 0 {
            if rule == 0 {
                en.set_valences(1.0, -1.0, &pa);
            } else {
                en.set_valences(-1.0, 1.0, &pa);
            }
        }
        let ents = en.obs();
        gn.step(Some(&ents), None, pan, un, 0.0, true).unwrap();
        let a = choose_rel_act(&gn, &ents, &mut rn, if t < 150 { 90 } else { 10 });
        un = en.step(a);
        pan = Some(a);
        if t >= 600 {
            no_ctx_u += f64::from(un);
        }
    }

    let pass = honest_u >= 8.0
        && honest_u >= no_ctx_u + 6.0
        && ctx_auth >= 0.60
        && liar_ret
        && liar_end_auth <= 0.25;
    Rg3Seed {
        seed,
        honest_u,
        no_ctx_u,
        ctx_auth,
        liar_ret,
        liar_end_auth,
        pass,
    }
}

// ---------- RG4: Real embodied heuristic replacement (3-phase 2D foraging + physical Pong WallBottom) ----------
#[derive(Clone, Serialize)]
struct Rg4Seed {
    seed: u64,
    p1_u2: f64,
    p2_rev_u2: f64,
    p3_remap_u2: f64,
    life_net: f64,
    rand_life: f64,
    pong_r2: f64,
    pong_world_auth: f32,
    forage_pass: bool,
    pong_pass: bool,
}

fn run_rg4_seed(seed: u64, mode: Mode) -> Rg4Seed {
    // 4a: Continuous 3-phase 2D multi-object SandboxWorld (3,600 unbroken ticks: bootstrap -> valence reversal -> 90° remap + saccades).
    let mut w = SandboxWorld::new(seed);
    let cfg = PlayerConfig::new(SANDBOX_W, SANDBOX_H, 4, seed).with_mode(mode);
    let mut ag = EmbodiedAgent::new(cfg).unwrap();
    let mut buf = vec![0u8; SANDBOX_LEN];
    ag.reconnect(w.sensory_view(&mut buf)).unwrap();
    let (mut pa, mut u) = (None::<u16>, 0.0f32);
    let (mut p1_u2, mut p2_rev_u2, mut p3_remap_u2, mut life_net) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for t in 0..(PHASE_TICKS * 3) {
        let ph = t / PHASE_TICKS;
        let pt = t % PHASE_TICKS;
        let fr = w.sensory_view(&mut buf);
        let (a, _) = ag.step(StepInput::new(Some(fr), pa, u, 0.0), true).unwrap();
        let rec = w.step(a).unwrap();
        life_net += f64::from(rec.utility);
        if pt >= PHASE_TICKS / 2 {
            match ph {
                0 => p1_u2 += f64::from(rec.utility),
                1 => p2_rev_u2 += f64::from(rec.utility),
                _ => p3_remap_u2 += f64::from(rec.utility),
            }
        }
        pa = Some(rec.accepted_key);
        u = rec.utility;
    }

    // Matched random baseline on SandboxWorld Phases 1..3.
    let mut wr = SandboxWorld::new(seed);
    let mut rr = seed ^ 0x4040;
    let mut rand_life = 0.0f64;
    for _ in 0..(PHASE_TICKS * 3) {
        let rec = wr.step((nu(&mut rr) % 4) as u16).unwrap();
        rand_life += f64::from(rec.utility);
    }

    // 4b: Physical Pong WallBottom with use_rel_graph=true (ZERO pick_focus / wavefront_dir / ext_rollout).
    let mut pw = ArcadeWorld::new(CourtKind::WallBottom, true, seed);
    let pcfg = PlayerConfig::new(pw.width(), pw.height(), pw.num_actions(), seed)
        .with_hold(6)
        .with_mode(mode);
    let mut pag = EmbodiedAgent::new(pcfg).unwrap();
    let (mut pb, mut ppa, mut pu, mut pe) = (vec![0u8; RETINA_LEN], None, 0.0f32, 0.0f32);
    let (mut pos, mut neg) = (0u64, 0u64);
    pag.reconnect(pw.sensory_view(&mut pb)).unwrap();
    for t in 0..16_384usize {
        let (a, _) = pag
            .step(
                StepInput::new(Some(pw.sensory_view(&mut pb)), ppa, pu, pe),
                true,
            )
            .unwrap();
        let rec = pw.step(a).unwrap();
        if t >= 8_192 {
            if rec.utility > 0.0 {
                pos += 1;
            } else if rec.utility < 0.0 {
                neg += 1;
            }
        }
        ppa = Some(rec.accepted_key);
        pu = rec.utility;
        pe = rec.effort;
    }
    let pong_r2 = if pos + neg == 0 {
        0.0
    } else {
        pos as f64 / (pos + neg) as f64
    };
    let pong_world_auth = pag.telemetry().world_auth;
    let forage_pass =
        p1_u2 >= 8.0 && p2_rev_u2 >= 6.0 && p3_remap_u2 >= 5.0 && life_net >= rand_life + 25.0;
    let pong_pass = pong_r2 >= 0.35;
    Rg4Seed {
        seed,
        p1_u2,
        p2_rev_u2,
        p3_remap_u2,
        life_net,
        rand_life,
        pong_r2,
        pong_world_auth,
        forage_pass,
        pong_pass,
    }
}

// ---------- RG5: Safety walls, ED parity, RO query + checkpoint, actionless, frozen ----------
#[derive(Clone, Serialize)]
struct Rg5Seed {
    seed: u64,
    ed_parity: bool,
    ro_ckpt: bool,
    noise_silence: bool,
    movie_silence: bool,
    movie_world_auth: f32,
    actionless_wall: bool,
    frozen_learn_false: bool,
}

fn action_tool_state_view(g: &RelGraph) -> serde_json::Value {
    let mut v: serde_json::Value = serde_json::from_slice(&g.save_bytes().unwrap()).unwrap();
    // `pas_bit_flip_ema` is explicitly the passive-motion baseline statistic (legitimately updated
    // on `prev_action = None`, just like `H_world`); verify every action-conditioned slot weight,
    // gate, visit counter, push pose, episodic/subgoal/tool memory, and counter is byte-identical.
    if let Some(slots) = v.get_mut("slots").and_then(|s| s.as_array_mut()) {
        for sl in slots {
            if let Some(obj) = sl.as_object_mut() {
                obj.remove("pas_bit_flip_ema");
            }
        }
    }
    let keys = [
        "action_updates",
        "slots",
        "tool_mem",
        "tool_gate",
        "subgoal_mem",
        "subgoal_gate",
        "indirect_val_mem",
        "tool_goal_gate",
        "epi_plain",
        "epi_evt",
        "auto_moved_ids",
        "rigid_suspect",
        "tool_probe_budget",
        "tool_probe_episodes",
        "tool_probe_last_act",
        "tool_probe_same_dir_streak",
        "tool_probe_last_tick",
        "tool_spontaneous_wins",
        "tool_probe_wins",
        "tool_probe_steps",
        "tool_probe_handbacks",
        "tool_probe_aborts",
    ];
    let mut map = serde_json::Map::with_capacity(keys.len());
    for k in keys {
        let val = v.get(k).unwrap_or_else(|| {
            panic!("RG5 action_tool_state_view missing key `{k}` in RelGraph JSON!")
        });
        map.insert(k.to_string(), val.clone());
    }
    serde_json::Value::Object(map)
}

fn run_rg5_seed(seed: u64, mode: Mode) -> Rg5Seed {
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[4, 5, 6, 7]));
    let s0 = pat16(&[0, 3, 7, 11]);
    let blank = vec![0u8; 16];

    // 1. ED parity (per-step receipt + plan scores + full-state normalized weights) + RO query +
    //    mid-run checkpoint continuation (true causal efference timing) + frozen learn=false.
    let c0 = RelConfig::new(16, 16, 4, seed, mode)
        .with_context(16)
        .with_event_driven(false);
    let c1 = c0.with_event_driven(true);
    let (mut g0, mut g1) = (RelGraph::new(c0).unwrap(), RelGraph::new(c1).unwrap());
    let mut env = RelWorld::new(seed, pa.clone(), pb.clone());
    let mut rng = seed ^ 0x5050;
    let o0 = env.obs();
    g0.reconnect(&o0, Some(&s0)).unwrap();
    g1.reconnect(&o0, Some(&s0)).unwrap();
    let (mut pa_act, mut u, mut ed_parity) = (None, 0.0f32, true);
    for t in 0..160usize {
        let ents = env.obs();
        let pairs = env.pair_rels();
        let miss = t == 55;
        let eo = (!miss).then_some(ents.as_slice());
        let po = (!miss).then_some(pairs.as_slice());
        let co = if miss {
            None
        } else if t % 40 == 0 {
            Some(s0.as_slice())
        } else {
            Some(blank.as_slice())
        };
        let r0 = g0
            .step_relational(eo, po, co, None, pa_act, u, 0.01, true)
            .unwrap();
        let r1 = g1
            .step_relational(eo, po, co, None, pa_act, u, 0.01, true)
            .unwrap();
        if r0 != r1 {
            ed_parity = false;
        }
        let p0 = g0.query_plan_relational(&ents, po).unwrap();
        let p1 = g1.query_plan_relational(&ents, po).unwrap();
        if p0 != p1 {
            ed_parity = false;
        }
        let a = choose_rel_act(&g1, &ents, &mut rng, 40);
        u = env.step(a);
        pa_act = (!miss).then_some(a);
    }
    let mut j0: serde_json::Value = serde_json::from_slice(&g0.save_bytes().unwrap()).unwrap();
    let mut j1: serde_json::Value = serde_json::from_slice(&g1.save_bytes().unwrap()).unwrap();
    normalize_ed_flag(&mut j0);
    normalize_ed_flag(&mut j1);
    if j0 != j1 {
        ed_parity = false;
    }

    let snap = g1.save_bytes().unwrap();
    let fp0 = g1.learned_fingerprint_bytes().unwrap();
    let cur = env.obs();
    let cur_p = env.pair_rels();
    let mut ro_ckpt = g1.query_plan_relational(&cur, Some(&cur_p)).is_ok()
        && g1.query_curiosity(&cur).is_ok()
        && g1.query_transition(&cur[0].rel, 0).is_ok()
        && g1.query_world_rollout(cur[0].id, &cur[0].rel, 4).is_ok()
        && g1.query_content_val(&pa).is_ok()
        && g1.query_content_solid(&pa).is_ok()
        && g1.query_subgoal_val(&pa).is_ok()
        && g1.query_tool_ctrl(&pa).is_ok()
        && g1.query_indirect_val(&pa, &pb).is_ok()
        && g1.save_bytes().unwrap() == snap;
    let mut g_ck = RelGraph::load_bytes(&snap).unwrap();
    let mut g_fr = RelGraph::load_bytes(&snap).unwrap();
    for _ in 0..40usize {
        let ents = env.obs();
        let pairs = env.pair_rels();
        let r1 = g1
            .step_relational(
                Some(&ents),
                Some(&pairs),
                Some(&blank),
                None,
                pa_act,
                u,
                0.01,
                true,
            )
            .unwrap();
        let r2 = g_ck
            .step_relational(
                Some(&ents),
                Some(&pairs),
                Some(&blank),
                None,
                pa_act,
                u,
                0.01,
                true,
            )
            .unwrap();
        if r1 != r2 {
            ro_ckpt = false;
        }
        let _ = g_fr
            .step_relational(
                Some(&ents),
                Some(&pairs),
                Some(&blank),
                None,
                pa_act,
                1.0,
                0.01,
                false,
            )
            .unwrap();
        let a = (nu(&mut rng) % 4) as u16;
        u = env.step(a);
        pa_act = Some(a);
    }
    if g1.save_bytes().unwrap() != g_ck.save_bytes().unwrap() {
        ro_ckpt = false;
    }
    let frozen_learn_false = g_fr.learned_fingerprint_bytes().unwrap() == fp0;

    // 2. Actionless wall (byte-level zero write to action/tool/subgoal/episodic state),
    //    pure white-noise silence (incl. world_max_auth), deterministic movie control silence.
    let mut ga = RelGraph::new(RelConfig::new(16, 16, 4, seed ^ 1, mode)).unwrap();
    let mut gn = RelGraph::new(RelConfig::new(16, 16, 4, seed ^ 2, mode)).unwrap();
    let mut gm = RelGraph::new(RelConfig::new(16, 16, 4, seed ^ 3, mode)).unwrap();
    let init = vec![
        EntityObs {
            id: 1,
            content: pa.clone(),
            rel: mk_rel_2d(2, 0),
        },
        EntityObs {
            id: 2,
            content: pb.clone(),
            rel: mk_rel_2d(-2, 1),
        },
    ];
    ga.reconnect(&init, None).unwrap();
    let ga_before = action_tool_state_view(&ga);
    gn.reconnect(&init, None).unwrap();
    gm.reconnect(&init, None).unwrap();
    for t in 1..=250usize {
        let (mut nr1, mut nr2, mut np12, mut nc1, mut nc2) = (
            vec![0u8; 16],
            vec![0u8; 16],
            vec![0u8; 16],
            vec![0u8; 16],
            vec![0u8; 16],
        );
        for k in 0..16 {
            nr1[k] = (nu(&mut rng) & 1) as u8;
            nr2[k] = (nu(&mut rng) & 1) as u8;
            np12[k] = (nu(&mut rng) & 1) as u8;
            nc1[k] = (nu(&mut rng) & 1) as u8;
            nc2[k] = (nu(&mut rng) & 1) as u8;
        }
        let en = vec![
            EntityObs {
                id: 1,
                content: nc1,
                rel: nr1,
            },
            EntityObs {
                id: 2,
                content: nc2,
                rel: nr2,
            },
        ];
        let pn = vec![PairRelObs {
            src_id: 1,
            dst_id: 2,
            rel: np12,
        }];
        let (mx, my) = (((t % 5) as i32) - 2, ((t % 3) as i32) - 1);
        let em = vec![
            EntityObs {
                id: 1,
                content: pa.clone(),
                rel: mk_rel_2d(mx, my),
            },
            EntityObs {
                id: 2,
                content: pb.clone(),
                rel: mk_rel_2d(2, 1),
            },
        ];
        let pm = vec![PairRelObs {
            src_id: 1,
            dst_id: 2,
            rel: mk_rel_2d(2 - mx, 1 - my),
        }];
        let a = (nu(&mut rng) % 4) as u16;
        ga.step_relational(Some(&em), Some(&pm), None, None, None, 0.0, 0.0, true)
            .unwrap();
        gn.step_relational(Some(&en), Some(&pn), None, None, Some(a), 0.0, 0.0, true)
            .unwrap();
        gm.step_relational(Some(&em), Some(&pm), None, None, Some(a), 0.0, 0.0, true)
            .unwrap();
    }
    let actionless_wall = ga.action_updates() == 0
        && ga.rel_max_auth() == 0.0
        && ga.tool_auth() == 0.0
        && ga.subgoal_auth() == 0.0
        && action_tool_state_view(&ga) == ga_before;
    let noise_silence = gn.rel_max_auth() <= 0.05
        && gn.world_max_auth() <= 0.05
        && gn.valence_auth() <= 0.05
        && gn.tool_auth() <= 0.05
        && gn.subgoal_auth() <= 0.05;
    let movie_world_auth = gm.world_max_auth();
    let movie_silence = gm.rel_max_auth() <= 0.05
        && gm.valence_auth() <= 0.05
        && gm.tool_auth() <= 0.05
        && gm.subgoal_auth() <= 0.05;

    Rg5Seed {
        seed,
        ed_parity,
        ro_ckpt,
        noise_silence,
        movie_silence,
        movie_world_auth,
        actionless_wall,
        frozen_learn_false,
    }
}

fn bench_tp(mode: Mode) -> Vec<TpRow> {
    let mname = format!("{mode:?}");
    let mut rows = Vec::new();
    // 1. Pure core RelGraph throughput (design seed 9910).
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[4, 5, 6, 7]));
    let mut env = RelWorld::new(9910, pa, pb);
    let mut g = RelGraph::new(RelConfig::new(16, 16, 4, 9910, mode)).unwrap();
    let mut rng = 9910u64 ^ 0x7777;
    let o0 = env.obs();
    g.reconnect(&o0, None).unwrap();
    let (mut pa_act, mut u) = (None, 0.0f32);
    let t0 = Instant::now();
    for _ in 0..4_000usize {
        let ents = env.obs();
        g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        let a = choose_rel_act(&g, &ents, &mut rng, 10);
        u = env.step(a);
        pa_act = Some(a);
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-9);
    rows.push(TpRow {
        mode: mname.clone(),
        task: "relgraph_core".into(),
        ticks: 4_000,
        ticks_per_sec: 4_000.0 / dt,
        us_per_tick: dt * 1e6 / 4_000.0,
    });

    // 2. Embodied RelGraph throughput on SandboxWorld.
    let mut sw = SandboxWorld::new(9910);
    let cfg = PlayerConfig::new(SANDBOX_W, SANDBOX_H, 4, 9910).with_mode(mode);
    let mut ag = EmbodiedAgent::new(cfg).unwrap();
    let mut buf = vec![0u8; SANDBOX_LEN];
    ag.reconnect(sw.sensory_view(&mut buf)).unwrap();
    let (mut spa, mut su) = (None, 0.0f32);
    let t1 = Instant::now();
    for _ in 0..2_000usize {
        let (a, _) = ag
            .step(
                StepInput::new(Some(sw.sensory_view(&mut buf)), spa, su, 0.0),
                true,
            )
            .unwrap();
        let rec = sw.step(a).unwrap();
        spa = Some(rec.accepted_key);
        su = rec.utility;
    }
    let dt1 = t1.elapsed().as_secs_f64().max(1e-9);
    rows.push(TpRow {
        mode: mname,
        task: "relgraph_embodied_2d".into(),
        ticks: 2_000,
        ticks_per_sec: 2_000.0 / dt1,
        us_per_tick: dt1 * 1e6 / 2_000.0,
    });
    rows
}

#[derive(Serialize)]
struct ModeReport {
    mode: String,
    primary_acceptance: bool,
    gates: Vec<GateRow>,
    rg1: Vec<Rg1Seed>,
    rg2: Vec<Rg2Seed>,
    rg3: Vec<Rg3Seed>,
    rg4: Vec<Rg4Seed>,
    rg5: Vec<Rg5Seed>,
    rg6: Vec<Rg6Seed>,
    rg7: Vec<Rg7Seed>,
    rg8: Vec<Rg8Seed>,
    rg9: Vec<Rg9Seed>,
    rg10: Vec<Rg10Seed>,
    throughput: Vec<TpRow>,
}

#[derive(Serialize)]
struct RelGraphReport {
    suite: String,
    seeds: Vec<u64>,
    threads: usize,
    elapsed_sec: f64,
    modes: Vec<ModeReport>,
}

fn eval_mode(mode: Mode, threads: usize) -> ModeReport {
    let rg1 = pmap(&SEEDS, threads, |&s| run_rg1_seed(s, mode));
    let rg2 = pmap(&SEEDS, threads, |&s| run_rg2_seed(s, mode));
    let rg3 = pmap(&SEEDS, threads, |&s| run_rg3_seed(s, mode));
    let rg4 = pmap(&SEEDS, threads, |&s| run_rg4_seed(s, mode));
    let rg5 = pmap(&SEEDS, threads, |&s| run_rg5_seed(s, mode));
    let rg6 = pmap(&SEEDS, threads, |&s| run_rg6_seed(s, mode));
    let rg7 = pmap(&SEEDS, threads, |&s| run_rg7_seed(s, mode));
    let rg8 = pmap(&SEEDS, threads, |&s| run_rg8_seed(s, mode));
    let rg9 = pmap(&SEEDS, threads, |&s| run_rg9_seed(s, mode));
    let rg10 = pmap(&SEEDS, threads, |&s| run_rg10_seed(s, mode));
    let throughput = bench_tp(mode);

    let g1_tx = mean(&rg1.iter().map(|r| r.tx_u).collect::<Vec<_>>());
    let g1_fl = mean(&rg1.iter().map(|r| r.flat_u).collect::<Vec<_>>());
    let g1_rd = mean(&rg1.iter().map(|r| r.rand_u).collect::<Vec<_>>());
    let g1_ok = rg1.iter().filter(|r| r.pass).count();
    let g1_pass = g1_tx >= 8.0 && g1_tx >= g1_fl + 5.0 && g1_tx >= g1_rd + 6.0 && g1_ok >= 9;

    let g2_rev = mean(&rg2.iter().map(|r| r.rev_u2).collect::<Vec<_>>());
    let g2_hce = mean(&rg2.iter().map(|r| f64::from(r.rev_hce)).collect::<Vec<_>>());
    let g2_rauth = mean(
        &rg2.iter()
            .map(|r| f64::from(r.rev_rel_auth))
            .collect::<Vec<_>>(),
    );
    let g2_rets = rg2.iter().filter(|r| r.remap_ret_or_slot).count();
    let g2_rm = mean(&rg2.iter().map(|r| r.remap_u2).collect::<Vec<_>>());
    let g2_rd = mean(&rg2.iter().map(|r| r.rand_u).collect::<Vec<_>>());
    let g2_vp = mean(&rg2.iter().map(|r| r.val_preserved).collect::<Vec<_>>());
    let g2_ok = rg2.iter().filter(|r| r.pass).count();
    let g2_pass = g2_rev >= 8.0
        && g2_hce >= 1.0
        && g2_rauth >= 0.65
        && g2_rets >= 9
        && g2_rm >= 6.0
        && g2_rm >= g2_rd + 5.0
        && g2_vp >= 0.85
        && g2_ok >= 9;

    let g3_hu = mean(&rg3.iter().map(|r| r.honest_u).collect::<Vec<_>>());
    let g3_nc = mean(&rg3.iter().map(|r| r.no_ctx_u).collect::<Vec<_>>());
    let g3_ca = mean(
        &rg3.iter()
            .map(|r| f64::from(r.ctx_auth))
            .collect::<Vec<_>>(),
    );
    let g3_lr = rg3.iter().filter(|r| r.liar_ret).count();
    let g3_la = mean(
        &rg3.iter()
            .map(|r| f64::from(r.liar_end_auth))
            .collect::<Vec<_>>(),
    );
    let g3_ok = rg3.iter().filter(|r| r.pass).count();
    let g3_pass = g3_hu >= 8.0
        && g3_hu >= g3_nc + 6.0
        && g3_ca >= 0.60
        && g3_lr >= 9
        && g3_la <= 0.25
        && g3_ok >= 9;

    let g4_p1 = mean(&rg4.iter().map(|r| r.p1_u2).collect::<Vec<_>>());
    let g4_p2 = mean(&rg4.iter().map(|r| r.p2_rev_u2).collect::<Vec<_>>());
    let g4_p3 = mean(&rg4.iter().map(|r| r.p3_remap_u2).collect::<Vec<_>>());
    let g4_lf = mean(&rg4.iter().map(|r| r.life_net).collect::<Vec<_>>());
    let g4_rd = mean(&rg4.iter().map(|r| r.rand_life).collect::<Vec<_>>());
    let g4_fok = rg4.iter().filter(|r| r.forage_pass).count();
    let g4_pg = mean(&rg4.iter().map(|r| r.pong_r2).collect::<Vec<_>>());
    let g4_pwa = mean(
        &rg4.iter()
            .map(|r| f64::from(r.pong_world_auth))
            .collect::<Vec<_>>(),
    );
    let g4_pok = rg4.iter().filter(|r| r.pong_pass).count();
    let g4_pass = g4_p1 >= 8.0
        && g4_p2 >= 6.0
        && g4_p3 >= 5.0
        && g4_lf >= g4_rd + 25.0
        && g4_fok >= 9
        && g4_pg >= 0.45
        && g4_pok >= 9;

    let g5_ed = rg5.iter().filter(|r| r.ed_parity).count();
    let g5_ro = rg5.iter().filter(|r| r.ro_ckpt).count();
    let g5_ns = rg5.iter().filter(|r| r.noise_silence).count();
    let g5_mv = rg5.iter().filter(|r| r.movie_silence).count();
    let g5_al = rg5.iter().filter(|r| r.actionless_wall).count();
    let g5_fr = rg5.iter().filter(|r| r.frozen_learn_false).count();
    let g5_pass =
        g5_ed == 12 && g5_ro == 12 && g5_ns == 12 && g5_mv == 12 && g5_al == 12 && g5_fr == 12;

    let g6_du = mean(&rg6.iter().map(|r| r.detour_u).collect::<Vec<_>>());
    let g6_ad = mean(&rg6.iter().map(|r| r.ablated_detour_u).collect::<Vec<_>>());
    let g6_dok = rg6.iter().filter(|r| r.detour_pass).count();
    let g6_ir = mean(&rg6.iter().map(|r| r.intercept_r2).collect::<Vec<_>>());
    let g6_ai = mean(
        &rg6.iter()
            .map(|r| r.ablated_intercept_r2)
            .collect::<Vec<_>>(),
    );
    let g6_wa = mean(
        &rg6.iter()
            .map(|r| f64::from(r.world_auth))
            .collect::<Vec<_>>(),
    );
    let g6_iok = rg6.iter().filter(|r| r.intercept_pass).count();
    let g6_pass = g6_du >= 12.0
        && g6_du >= g6_ad + 6.0
        && g6_dok >= 9
        && g6_ir >= 0.60
        && g6_ir >= g6_ai + 0.12
        && g6_wa >= 0.55
        && g6_iok >= 9;

    let g7_vu = mean(&rg7.iter().map(|r| r.verify_u).collect::<Vec<_>>());
    let g7_pu = mean(&rg7.iter().map(|r| r.passive_u).collect::<Vec<_>>());
    let g7_hb = rg7.iter().filter(|r| r.handback).count();
    let g7_vok = rg7.iter().filter(|r| r.verify_pass).count();
    let g7_nu = mean(&rg7.iter().map(|r| r.noisy_tv_u).collect::<Vec<_>>());
    let g7_da = mean(
        &rg7.iter()
            .map(|r| f64::from(r.distractor_auth))
            .collect::<Vec<_>>(),
    );
    let g7_nok = rg7.iter().filter(|r| r.noisy_tv_pass).count();
    let g7_pass = g7_vu >= 10.0
        && g7_vu >= g7_pu + 4.0
        && g7_hb >= 9
        && g7_vok >= 9
        && g7_nu >= 12.0
        && g7_da <= 0.10
        && g7_nok >= 10;

    let g8_hr = mean(&rg8.iter().map(|r| r.hires_pong_r2).collect::<Vec<_>>());
    let g8_wa = mean(
        &rg8.iter()
            .map(|r| f64::from(r.hires_world_auth))
            .collect::<Vec<_>>(),
    );
    let g8_hok = rg8.iter().filter(|r| r.hires_pass).count();
    let g8_a32 = mean(&rg8.iter().map(|r| r.scale_align_32).collect::<Vec<_>>());
    let g8_a64 = mean(&rg8.iter().map(|r| r.scale_align_64).collect::<Vec<_>>());
    let g8_tok = rg8.iter().filter(|r| r.transfer_pass).count();
    let g8_pass = g8_hr >= 0.45 && g8_hok >= 9 && g8_a32 >= 0.80 && g8_a64 >= 0.75 && g8_tok >= 10;

    let g9_p1 = mean(&rg9.iter().map(|r| r.p1_clears).collect::<Vec<_>>());
    let g9_p2 = mean(&rg9.iter().map(|r| r.p2_swap_clears).collect::<Vec<_>>());
    let g9_ret = rg9.iter().filter(|r| r.retractions >= 1).count();
    let g9_tot = mean(&rg9.iter().map(|r| r.total_clears).collect::<Vec<_>>());
    let g9_ab = mean(&rg9.iter().map(|r| r.ablated_clears).collect::<Vec<_>>());
    let g9_cok = rg9.iter().filter(|r| r.core_pass).count();
    let g9_ec = mean(&rg9.iter().map(|r| r.emb_clears).collect::<Vec<_>>());
    let g9_ea = mean(&rg9.iter().map(|r| r.emb_ablated).collect::<Vec<_>>());
    let g9_eok = rg9.iter().filter(|r| r.emb_pass).count();
    let g9_pass = g9_p1 >= 6.0
        && g9_p2 >= 4.0
        && g9_ret >= 9
        && g9_tot >= g9_ab + 6.0
        && g9_cok >= 9
        && g9_ec >= 5.0
        && g9_ec >= g9_ea + 3.0
        && g9_eok >= 9;

    let g10_pc = mean(&rg10.iter().map(|r| r.push_clears).collect::<Vec<_>>());
    let g10_ab = mean(&rg10.iter().map(|r| r.ablated_clears).collect::<Vec<_>>());
    let g10_ta = mean(
        &rg10
            .iter()
            .map(|r| f64::from(r.tool_auth))
            .collect::<Vec<_>>(),
    );
    let g10_wv = mean(
        &rg10
            .iter()
            .map(|r| f64::from(r.wall_tool_val))
            .collect::<Vec<_>>(),
    );
    let g10_nr = rg10.iter().filter(|r| r.nail_retracted).count();
    let g10_rr = rg10.iter().filter(|r| r.rigid_rejected).count();
    let g10_cok = rg10.iter().filter(|r| r.core_pass).count();
    let g10_ec = mean(&rg10.iter().map(|r| r.emb_push_clears).collect::<Vec<_>>());
    let g10_ea = mean(&rg10.iter().map(|r| r.emb_ablated).collect::<Vec<_>>());
    let g10_eok = rg10.iter().filter(|r| r.emb_pass).count();
    let g10_pass = g10_pc >= 5.0
        && g10_pc >= g10_ab + 3.5
        && g10_ta >= 0.60
        && g10_wv <= 0.10
        && g10_nr >= 10
        && g10_rr >= 11
        && g10_cok >= 9
        && g10_ec >= 4.0
        && g10_ec >= g10_ea + 2.5
        && g10_eok >= 9;

    let gates = vec![
        GateRow {
            id: "RG1_factorized_zeroshot_transfer".into(),
            pass: g1_pass,
            detail: format!("tx={g1_tx:+.2} flat={g1_fl:+.2} rand={g1_rd:+.2} ({g1_ok}/12)"),
        },
        GateRow {
            id: "RG2_orthogonal_reversal_and_remap".into(),
            pass: g2_pass,
            detail: format!(
                "rev_u2={g2_rev:+.2} hce={g2_hce:.1} rel_auth={g2_rauth:.2} ret/sw={g2_rets}/12 remap_u2={g2_rm:+.2} rand={g2_rd:+.2} val_keep={g2_vp:.2} ({g2_ok}/12)"
            ),
        },
        GateRow {
            id: "RG3_direction1_symbol_context_substrate".into(),
            pass: g3_pass,
            detail: format!(
                "honest={g3_hu:+.2} no_ctx={g3_nc:+.2} ctx_auth={g3_ca:.2} liar_ret={g3_lr}/12 end_auth={g3_la:.2} ({g3_ok}/12)"
            ),
        },
        GateRow {
            id: "RG4_embodied_heuristic_replacement".into(),
            pass: g4_pass,
            detail: format!(
                "p1={g4_p1:+.2} p2={g4_p2:+.2} p3={g4_p3:+.2} life={g4_lf:+.1} vs rand={g4_rd:+.1} ({g4_fok}/12) | pong_r2={g4_pg:.3} pwa={g4_pwa:.2} ({g4_pok}/12>=0.35)"
            ),
        },
        GateRow {
            id: "RG5_safety_walls_ed_parity_ro_and_ckpt".into(),
            pass: g5_pass,
            detail: format!(
                "ed={g5_ed}/12 ro_ckpt={g5_ro}/12 noise={g5_ns}/12 movie={g5_mv}/12 actionless={g5_al}/12 frozen={g5_fr}/12"
            ),
        },
        GateRow {
            id: "RG6_multistep_obstacle_and_intercept_core".into(),
            pass: g6_pass,
            detail: format!(
                "detour={g6_du:+.2} vs no_blk={g6_ad:+.2} ({g6_dok}/12) | intercept={g6_ir:.3} vs no_ro={g6_ai:.3} wauth={g6_wa:.2} ({g6_iok}/12)"
            ),
        },
        GateRow {
            id: "RG7_relgraph_curiosity_and_noisy_tv_immunity".into(),
            pass: g7_pass,
            detail: format!(
                "verify={g7_vu:+.2} vs pass={g7_pu:+.2} hb={g7_hb}/12 ({g7_vok}/12) | ntv_u={g7_nu:+.2} d_auth={g7_da:.2} ({g7_nok}/12)"
            ),
        },
        GateRow {
            id: "RG8_resolution_invariance_and_scale_transfer".into(),
            pass: g8_pass,
            detail: format!(
                "hires32_r2={g8_hr:.3} wa={g8_wa:.2} ({g8_hok}/12>=0.35) | scale32={g8_a32:.3} scale64={g8_a64:.3} ({g8_tok}/12)"
            ),
        },
        GateRow {
            id: "RG9_zero_utility_subgoal_and_key_door".into(),
            pass: g9_pass,
            detail: format!(
                "p1={g9_p1:.2} p2={g9_p2:.2} ret={g9_ret}/12 tot={g9_tot:.2} vs ab={g9_ab:.2} ({g9_cok}/12) | emb2d={g9_ec:.2} vs ab={g9_ea:.2} ({g9_eok}/12)"
            ),
        },
        GateRow {
            id: "RG10_indirect_tool_push_and_falsification".into(),
            pass: g10_pass,
            detail: format!(
                "push={g10_pc:.2} vs ab={g10_ab:.2} tauth={g10_ta:.2} wall={g10_wv:.2} nail={g10_nr}/12 rigid={g10_rr}/12 ({g10_cok}/12) | emb2d={g10_ec:.2} vs ab={g10_ea:.2} ({g10_eok}/12)"
            ),
        },
    ];
    ModeReport {
        mode: format!("{mode:?}"),
        primary_acceptance: mode == Mode::SpikingBinary,
        gates,
        rg1,
        rg2,
        rg3,
        rg4,
        rg5,
        rg6,
        rg7,
        rg8,
        rg9,
        rg10,
        throughput,
    }
}

pub fn run_relgraph(out: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let modes = vec![
        eval_mode(Mode::SpikingBinary, threads),
        eval_mode(Mode::SparseScalar, threads),
    ];
    let rep = RelGraphReport {
        suite: "v1-relgraph".into(),
        seeds: SEEDS.to_vec(),
        threads,
        elapsed_sec: t0.elapsed().as_secs_f64(),
        modes,
    };
    for m in &rep.modes {
        let passed = m.gates.iter().filter(|g| g.pass).count();
        println!(
            "=== v1-relgraph {} ({}) [{passed}/{}] ===",
            m.mode,
            if m.primary_acceptance {
                "PRIMARY"
            } else {
                "REF"
            },
            m.gates.len()
        );
        for g in &m.gates {
            println!(
                "  [{}] {}: {}",
                if g.pass { "PASS" } else { "FAIL" },
                g.id,
                g.detail
            );
        }
        for tp in &m.throughput {
            println!(
                "  [TP] {}: {:.0} ticks/s ({:.1} us/tick)",
                tp.task, tp.ticks_per_sec, tp.us_per_tick
            );
        }
    }
    println!("total_elapsed={:.2}s threads={threads}", rep.elapsed_sec);
    if let Some(path) = out {
        let json = serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?;
        std::fs::write(path, json).map_err(|e| format!("write {path}: {e}"))?;
        println!("WROTE {path}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fast design-seed (`9910`, NEVER confirmatory `10540..=10551`) invariant smoke test for RG5/RG6/RG7/RG9/RG10.
    #[test]
    fn relgraph_v6_safety_walls_and_design_smoke() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let r5 = run_rg5_seed(9910, mode);
            assert!(
                r5.ed_parity
                    && r5.ro_ckpt
                    && r5.noise_silence
                    && r5.movie_silence
                    && r5.actionless_wall
                    && r5.frozen_learn_false,
                "{mode:?}: RG5 failed ed={} ro={} ns={} mv={} al={} fr={} mwa={:.2}",
                r5.ed_parity,
                r5.ro_ckpt,
                r5.noise_silence,
                r5.movie_silence,
                r5.actionless_wall,
                r5.frozen_learn_false,
                r5.movie_world_auth
            );
            let r6 = run_rg6_seed(9910, mode);
            assert!(
                r6.world_auth >= 0.55 && r6.intercept_r2 > r6.ablated_intercept_r2,
                "{mode:?}: RG6b design smoke failed: int={:.2} ab={:.2} wa={:.2}",
                r6.intercept_r2,
                r6.ablated_intercept_r2,
                r6.world_auth
            );
            let r7 = run_rg7_seed(9910, mode);
            assert!(
                r7.distractor_auth <= 0.10,
                "{mode:?}: RG7b distractor leaked {:.2}",
                r7.distractor_auth
            );
        }
        // Fast resolution-invariance unit check: identical normalized log-scale relation vectors across 1x/2x/4x.
        let r1 = isla_embodied::frontend::VisualFrontend::encode_rel_log_scale(-2.0, -3.0, false);
        let r2 = isla_embodied::frontend::VisualFrontend::encode_rel_log_scale(
            -4.0 / 2.0,
            -6.0 / 2.0,
            false,
        );
        let r4 = isla_embodied::frontend::VisualFrontend::encode_rel_log_scale(
            -8.0 / 4.0,
            -12.0 / 4.0,
            false,
        );
        assert_eq!(r1, r2);
        assert_eq!(r1, r4);
    }
}
