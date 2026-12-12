//! Strict causal-intervention diagnostic probes (`C1..C4`).
//!
//! Designed specifically to separate **observational correlation**, **controllability**, and
//! **interventional causality** on fresh unseen seeds `11200..=11211`, without adding any
//! task-specific patches to `isla-core`:
//! - `C1`: Confounded non-controllable entity (`A <- Z -> Y`, 85% spurious correlation, 0% causal
//!   effect), followed by independent intervention breaking `Z -> A`.
//! - `C2`: Truly controllable entity under fixed 1-tick, fixed 2-tick, and stochastic 1..3-tick
//!   **unreceipted command-to-effect lag** (`prev_action` passes the newly issued command `a`,
//!   not the delayed executed action `exec_a`; in the stochastic arm, commands maturing on the
//!   same tick overwrite `exec_a`).
//! - `C3`: Hidden-condition controllability (`C3a`: unobserved periodic ACTIVE/LOCKED switching;
//!   `C3b`: observable-context-gated actuator availability).
//! - `C4`: Two observationally equivalent worlds separated strictly by active intervention
//!   (`C4a`: byte-identical passive observation -> active split; `C4b`: post-reconnect prior-habit
//!   disambiguation with explicit effort cost).

use crate::common::{RelWorld, choose_rel_act, mean, mk_rel_2d, nu, pat16, pmap};
use isla_core::Mode;
use isla_core::relation::{EntityObs, RelConfig, RelGraph};
use serde::Serialize;
use std::time::Instant;

const PROBE_SEEDS: [u64; 12] = [
    11200, 11201, 11202, 11203, 11204, 11205, 11206, 11207, 11208, 11209, 11210, 11211,
];

fn dir_delta(a: u16) -> (i32, i32) {
    match a % 4 {
        0 => (0, -1),
        1 => (0, 1),
        2 => (-1, 0),
        _ => (1, 0),
    }
}

// ---------- C1: Confounded non-controllable puppet (A <- Z -> Y, 0% A -> Y) ----------
#[derive(Clone, Serialize)]
struct C1Seed {
    seed: u64,
    confounded_obs_auth: f32,
    post_intervention_auth: f32,
    retracted_after_int: bool,
    clean_indep_max_auth: f32,
}

fn run_c1_seed(seed: u64, mode: Mode) -> C1Seed {
    let p_puppet = pat16(&[0, 1, 2, 3]);
    let mut rng = seed ^ 0xc100;
    let mut g = RelGraph::new(RelConfig::new(16, 16, 4, seed ^ 0xc101, mode)).unwrap();
    let (mut px, mut py) = (3i32, 3i32);
    let mk_obs = |px: i32, py: i32| -> Vec<EntityObs> {
        vec![EntityObs {
            id: 1,
            content: p_puppet.clone(),
            rel: mk_rel_2d(px - 3, py - 3),
        }]
    };
    let o0 = mk_obs(px, py);
    g.reconnect(&o0, None).unwrap();

    // Phase 1 (300 ticks): Confounded observational stream (`P(a == z) = 0.85`, Y driven ONLY by z).
    let mut pa = None::<u16>;
    for _ in 0..300usize {
        let obs = mk_obs(px, py);
        g.step(Some(&obs), None, pa, 0.0, 0.0, true).unwrap();
        let z = (nu(&mut rng) % 4) as u16;
        let a = if (nu(&mut rng) % 100) < 85 {
            z
        } else {
            (z + 1 + (nu(&mut rng) % 3) as u16) % 4
        };
        let (dx, dy) = dir_delta(z);
        px = (px + dx).clamp(0, 6);
        py = (py + dy).clamp(0, 6);
        pa = Some(a);
    }
    let confounded_obs_auth = g.rel_max_auth();
    let rets_before = g.total_rel_retractions();

    // Phase 2 (300 ticks): Independent active intervention (`a` independent of `z`), Y still driven ONLY by z.
    for _ in 0..300usize {
        let obs = mk_obs(px, py);
        g.step(Some(&obs), None, pa, 0.0, 0.0, true).unwrap();
        let z = (nu(&mut rng) % 4) as u16;
        let a = (nu(&mut rng) % 4) as u16;
        let (dx, dy) = dir_delta(z);
        px = (px + dx).clamp(0, 6);
        py = (py + dy).clamp(0, 6);
        pa = Some(a);
    }
    let post_intervention_auth = g.rel_max_auth();
    let retracted_after_int =
        g.total_rel_retractions() > rets_before && post_intervention_auth <= 0.15;

    // Control: fresh graph under independent actions from tick 0 (zero confounding).
    let mut gc = RelGraph::new(RelConfig::new(16, 16, 4, seed ^ 0xc102, mode)).unwrap();
    let (mut cx, mut cy) = (3i32, 3i32);
    let oc0 = mk_obs(cx, cy);
    gc.reconnect(&oc0, None).unwrap();
    let (mut pac, mut max_clean) = (None::<u16>, 0.0f32);
    for _ in 0..300usize {
        let obs = mk_obs(cx, cy);
        gc.step(Some(&obs), None, pac, 0.0, 0.0, true).unwrap();
        max_clean = max_clean.max(gc.rel_max_auth());
        let z = (nu(&mut rng) % 4) as u16;
        let a = (nu(&mut rng) % 4) as u16;
        let (dx, dy) = dir_delta(z);
        cx = (cx + dx).clamp(0, 6);
        cy = (cy + dy).clamp(0, 6);
        pac = Some(a);
    }

    C1Seed {
        seed,
        confounded_obs_auth,
        post_intervention_auth,
        retracted_after_int,
        clean_indep_max_auth: max_clean,
    }
}

// ---------- C2: Controllable entity under fixed & stochastic feedback delay ----------
#[derive(Clone, Serialize)]
struct C2Seed {
    seed: u64,
    delay1_auth: f32,
    delay1_u: f64,
    delay2_auth: f32,
    delay2_u: f64,
    rand_delay_auth: f32,
    rand_delay_u: f64,
    rand_policy_u: f64,
}

fn run_c2_arm(seed: u64, mode: Mode, delay_kind: u8) -> (f32, f64) {
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[8, 9, 10, 11]));
    let mut env = RelWorld::new(seed ^ 0xc200, pa, pb);
    let mut g = RelGraph::new(RelConfig::new(16, 16, 4, seed ^ 0xc201, mode)).unwrap();
    let mut rng = seed ^ 0xc202;
    let o0 = env.obs();
    g.reconnect(&o0, None).unwrap();

    // Pending actions scheduled for future delivery ticks `(deliver_tick, action)`.
    let mut pending: Vec<(usize, u16)> = Vec::new();
    let (mut pa_act, mut u, mut tail_u) = (None::<u16>, 0.0f32, 0.0f64);
    for t in 0..600usize {
        let ents = env.obs();
        g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        let eps = if t < 120 { 85 } else { 10 };
        let a = choose_rel_act(&g, &ents, &mut rng, eps);
        let lag = match delay_kind {
            0 => 0usize,                      // immediate (1-tick standard transition)
            1 => 1usize,                      // fixed +1 extra tick lag (2-tick total delay)
            _ => (nu(&mut rng) % 3) as usize, // stochastic 1..3-tick total delay
        };
        pending.push((t + lag, a));
        let mut exec_a = None;
        let mut i = 0;
        while i < pending.len() {
            if pending[i].0 <= t {
                exec_a = Some(pending[i].1);
                pending.swap_remove(i);
            } else {
                i += 1;
            }
        }
        u = match exec_a {
            Some(ea) => env.step(ea),
            None => 0.0,
        };
        if t >= 300 {
            tail_u += f64::from(u);
        }
        pa_act = Some(a);
    }
    (g.rel_max_auth(), tail_u)
}

fn run_c2_seed(seed: u64, mode: Mode) -> C2Seed {
    let (delay1_auth, delay1_u) = run_c2_arm(seed, mode, 0);
    let (delay2_auth, delay2_u) = run_c2_arm(seed, mode, 1);
    let (rand_delay_auth, rand_delay_u) = run_c2_arm(seed, mode, 2);

    // Matched random-policy baseline over 300 tail ticks (immediate world).
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[8, 9, 10, 11]));
    let mut er = RelWorld::new(seed ^ 0xc200, pa, pb);
    let mut rr = seed ^ 0xc299;
    let mut rand_policy_u = 0.0f64;
    for t in 0..600usize {
        let u = er.step((nu(&mut rr) % 4) as u16);
        if t >= 300 {
            rand_policy_u += f64::from(u);
        }
    }
    C2Seed {
        seed,
        delay1_auth,
        delay1_u,
        delay2_auth,
        delay2_u,
        rand_delay_auth,
        rand_delay_u,
        rand_policy_u,
    }
}

// ---------- C3: Hidden-condition controllability (C3a unobserved toggle, C3b context-gated actuator) ----------
#[derive(Clone, Serialize)]
struct C3Seed {
    seed: u64,
    c3a_active_end_auth: f32,
    c3a_locked_end_auth: f32,
    c3a_retractions: u64,
    c3a_u: f64,
    c3a_rand_u: f64,
    c3b_ctx_active_auth: f32,
    c3b_ctx_locked_auth: f32,
    c3b_ctx_u: f64,
    c3b_noctx_u: f64,
}

fn run_c3_seed(seed: u64, mode: Mode) -> C3Seed {
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[8, 9, 10, 11]));
    let (s0, s1) = (pat16(&[0, 3, 7, 11]), pat16(&[1, 5, 9, 13]));
    let blank = vec![0u8; 16];

    // C3a: Unobserved periodic availability (60 ticks ACTIVE <-> 60 ticks LOCKED, 480 ticks).
    let mut env = RelWorld::new(seed ^ 0xc300, pa.clone(), pb.clone());
    let mut g = RelGraph::new(RelConfig::new(16, 16, 4, seed ^ 0xc301, mode)).unwrap();
    let mut rng = seed ^ 0xc302;
    let o0 = env.obs();
    g.reconnect(&o0, None).unwrap();
    let (mut pa_act, mut u, mut c3a_u) = (None::<u16>, 0.0f32, 0.0f64);
    let (mut act_auths, mut lock_auths) = (Vec::new(), Vec::new());
    for t in 0..480usize {
        let active = (t / 60) % 2 == 0;
        let ents = env.obs();
        g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        if t % 60 == 59 {
            if active {
                act_auths.push(f64::from(g.rel_max_auth()));
            } else {
                lock_auths.push(f64::from(g.rel_max_auth()));
            }
        }
        let a = choose_rel_act(&g, &ents, &mut rng, if t < 50 { 80 } else { 10 });
        u = if active { env.step(a) } else { 0.0 };
        if t >= 120 {
            c3a_u += f64::from(u);
        }
        pa_act = Some(a);
    }
    let mut er = RelWorld::new(seed ^ 0xc300, pa.clone(), pb.clone());
    let mut rr = seed ^ 0xc309;
    let mut c3a_rand_u = 0.0f64;
    for t in 0..480usize {
        let active = (t / 60) % 2 == 0;
        let ru = if active {
            er.step((nu(&mut rr) % 4) as u16)
        } else {
            0.0
        };
        if t >= 120 {
            c3a_rand_u += f64::from(ru);
        }
    }

    // C3b: Observable context-gated actuator (`s0` = ACTIVE, `s1` = LOCKED, flips every 40 ticks, 800 ticks).
    let run_c3b = |use_ctx: bool| -> (f32, f32, f64) {
        let mut e = RelWorld::new(seed ^ 0xc350, pa.clone(), pb.clone());
        let cfg = if use_ctx {
            RelConfig::new(16, 16, 4, seed ^ 0xc351, mode).with_context(16)
        } else {
            RelConfig::new(16, 16, 4, seed ^ 0xc351, mode)
        };
        let mut gr = RelGraph::new(cfg).unwrap();
        let mut rn = seed ^ 0xc352;
        let oi = e.obs();
        gr.reconnect(&oi, use_ctx.then_some(s0.as_slice())).unwrap();
        let (mut pac, mut uc, mut tot_u) = (None::<u16>, 0.0f32, 0.0f64);
        let (mut aa, mut la) = (Vec::new(), Vec::new());
        for t in 0..800usize {
            let active = (t / 40) % 2 == 0;
            let ctx = if t % 40 == 0 {
                if active { &s0 } else { &s1 }
            } else {
                &blank
            };
            let ents = e.obs();
            gr.step(
                Some(&ents),
                use_ctx.then_some(ctx.as_slice()),
                pac,
                uc,
                0.0,
                true,
            )
            .unwrap();
            if t >= 200 && t % 40 == 39 {
                if active {
                    aa.push(f64::from(gr.rel_max_auth()));
                } else {
                    la.push(f64::from(gr.rel_max_auth()));
                }
            }
            let a = choose_rel_act(&gr, &ents, &mut rn, if t < 100 { 80 } else { 10 });
            uc = if active { e.step(a) } else { 0.0 };
            if t >= 200 {
                tot_u += f64::from(uc);
            }
            pac = Some(a);
        }
        (mean(&aa) as f32, mean(&la) as f32, tot_u)
    };
    let (c3b_ctx_active_auth, c3b_ctx_locked_auth, c3b_ctx_u) = run_c3b(true);
    let (_, _, c3b_noctx_u) = run_c3b(false);

    C3Seed {
        seed,
        c3a_active_end_auth: mean(&act_auths) as f32,
        c3a_locked_end_auth: mean(&lock_auths) as f32,
        c3a_retractions: g.total_rel_retractions(),
        c3a_u,
        c3a_rand_u,
        c3b_ctx_active_auth,
        c3b_ctx_locked_auth,
        c3b_ctx_u,
        c3b_noctx_u,
    }
}

// ---------- C4: Observationally equivalent worlds separated ONLY by active intervention ----------
#[derive(Clone, Serialize)]
struct C4Seed {
    seed: u64,
    c4a_passive_identical: bool,
    c4a_passive_auth: f32,
    c4a_world_a_u: f64,
    c4a_world_b_u: f64,
    c4a_rand_u: f64,
    c4b_verify_net_u: f64,
    c4b_no_verify_net_u: f64,
    c4b_rand_net_u: f64,
    c4b_handback: bool,
}

fn run_c4_seed(seed: u64, mode: Mode) -> C4Seed {
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[8, 9, 10, 11]));
    let p_orbit = pat16(&[12, 13, 14, 15]);

    // C4a: Byte-identical 200-tick passive phase (autonomous orbiting entity + stationary A/B),
    // followed by 350 ticks of active intervention in World A (normal) vs World B (remapped + flipped valence).
    let mut wa = RelWorld::new(seed ^ 0xc400, pa.clone(), pb.clone());
    let mut wb = wa.clone();
    wb.apply_key_remap();
    wb.set_valences(-1.0, 1.0, &pa);

    let mut ga = RelGraph::new(RelConfig::new(16, 16, 4, seed ^ 0xc401, mode)).unwrap();
    let mut gb = RelGraph::new(RelConfig::new(16, 16, 4, seed ^ 0xc401, mode)).unwrap();
    let orbit_obs = |w: &RelWorld, t: usize| -> Vec<EntityObs> {
        let mut ents = w.obs();
        let (ox, oy) = match t % 4 {
            0 => (2, 0),
            1 => (0, 2),
            2 => (-2, 0),
            _ => (0, -2),
        };
        ents.push(EntityObs {
            id: 900,
            content: p_orbit.clone(),
            rel: mk_rel_2d(ox, oy),
        });
        ents
    };
    let oa0 = orbit_obs(&wa, 0);
    let ob0 = orbit_obs(&wb, 0);
    ga.reconnect(&oa0, None).unwrap();
    gb.reconnect(&ob0, None).unwrap();

    for t in 1..=200usize {
        let ea = orbit_obs(&wa, t);
        let eb = orbit_obs(&wb, t);
        ga.step(Some(&ea), None, None, 0.0, 0.0, true).unwrap();
        gb.step(Some(&eb), None, None, 0.0, 0.0, true).unwrap();
    }
    let c4a_passive_identical = ga.save_bytes().unwrap() == gb.save_bytes().unwrap();
    let c4a_passive_auth = ga.rel_max_auth().max(gb.rel_max_auth());

    let (mut ra, mut rb) = (seed ^ 0xc410, seed ^ 0xc410);
    let (mut paa, mut ua, mut c4a_world_a_u) = (None::<u16>, 0.0f32, 0.0f64);
    let (mut pab, mut ub, mut c4a_world_b_u) = (None::<u16>, 0.0f32, 0.0f64);
    for t in 0..350usize {
        let ea = orbit_obs(&wa, 200 + t);
        ga.step(Some(&ea), None, paa, ua, 0.0, true).unwrap();
        let a = choose_rel_act(&ga, &ea, &mut ra, if t < 80 { 80 } else { 10 });
        ua = wa.step(a);
        paa = Some(a);
        if t >= 150 {
            c4a_world_a_u += f64::from(ua);
        }

        let eb = orbit_obs(&wb, 200 + t);
        gb.step(Some(&eb), None, pab, ub, 0.0, true).unwrap();
        let b = choose_rel_act(&gb, &eb, &mut rb, if t < 80 { 80 } else { 10 });
        ub = wb.step(b);
        pab = Some(b);
        if t >= 150 {
            c4a_world_b_u += f64::from(ub);
        }
    }
    let mut wr = RelWorld::new(seed ^ 0xc400, pa.clone(), pb.clone());
    let mut rr = seed ^ 0xc499;
    let mut c4a_rand_u = 0.0f64;
    for t in 0..350usize {
        let ru = wr.step((nu(&mut rr) % 4) as u16);
        if t >= 150 {
            c4a_rand_u += f64::from(ru);
        }
    }

    // C4b: Prior-habit interventional disambiguation with explicit interaction cost (`effort = 0.02/tick`).
    // Train on World A (400 ticks), then reconnect into observationally identical World B (remapped keys)
    // and compare `use_active_verify = true` vs `false` over 250 ticks of net utility (`u - effort`).
    let run_c4b_arm = |use_verify: bool| -> (f64, bool) {
        let mut e = RelWorld::new(seed ^ 0xc450, pa.clone(), pb.clone());
        let mut g = RelGraph::new(
            RelConfig::new(16, 16, 4, seed ^ 0xc451, mode).with_active_verify(use_verify),
        )
        .unwrap();
        let mut rn = seed ^ 0xc452;
        let o = e.obs();
        g.reconnect(&o, None).unwrap();
        let (mut p_act, mut uc) = (None::<u16>, 0.0f32);
        for t in 0..400usize {
            let ents = e.obs();
            g.step(Some(&ents), None, p_act, uc, 0.02, true).unwrap();
            let a = choose_rel_act(&g, &ents, &mut rn, if t < 100 { 90 } else { 8 });
            uc = e.step(a);
            p_act = Some(a);
        }
        // Reconnect into observationally identical World B (remapped motor keys).
        e.apply_key_remap();
        let ore = e.obs();
        g.reconnect(&ore, None).unwrap();
        p_act = None;
        uc = 0.0;
        let hb0 = g.verify_handbacks();
        let mut net_u = 0.0f64;
        for _ in 0..250usize {
            let ents = e.obs();
            g.step(Some(&ents), None, p_act, uc, 0.02, true).unwrap();
            let a = choose_rel_act(&g, &ents, &mut rn, 8);
            uc = e.step(a);
            p_act = Some(a);
            net_u += f64::from(uc - 0.02);
        }
        (net_u, g.verify_handbacks() > hb0)
    };
    let (c4b_verify_net_u, c4b_handback) = run_c4b_arm(true);
    let (c4b_no_verify_net_u, _) = run_c4b_arm(false);
    let mut er2 = RelWorld::new(seed ^ 0xc450, pa, pb);
    er2.apply_key_remap();
    let mut rr2 = seed ^ 0xc488;
    let mut c4b_rand_net_u = 0.0f64;
    for _ in 0..250usize {
        c4b_rand_net_u += f64::from(er2.step((nu(&mut rr2) % 4) as u16) - 0.02);
    }

    C4Seed {
        seed,
        c4a_passive_identical,
        c4a_passive_auth,
        c4a_world_a_u,
        c4a_world_b_u,
        c4a_rand_u,
        c4b_verify_net_u,
        c4b_no_verify_net_u,
        c4b_rand_net_u,
        c4b_handback,
    }
}

#[derive(Serialize)]
struct ModeProbeReport {
    mode: String,
    c1: Vec<C1Seed>,
    c2: Vec<C2Seed>,
    c3: Vec<C3Seed>,
    c4: Vec<C4Seed>,
}

#[derive(Serialize)]
struct CausalProbeReport {
    seeds: [u64; 12],
    modes: Vec<ModeProbeReport>,
    elapsed_sec: f64,
}

pub fn run_causal_probes(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let mut modes = Vec::new();

    for (label, mode) in [
        ("SpikingBinary PRIMARY", Mode::SpikingBinary),
        ("SparseScalar REF", Mode::SparseScalar),
    ] {
        let c1 = pmap(&PROBE_SEEDS, threads, |&s| run_c1_seed(s, mode));
        let c2 = pmap(&PROBE_SEEDS, threads, |&s| run_c2_seed(s, mode));
        let c3 = pmap(&PROBE_SEEDS, threads, |&s| run_c3_seed(s, mode));
        let c4 = pmap(&PROBE_SEEDS, threads, |&s| run_c4_seed(s, mode));

        println!("\n=== Causal Intervention Probes [{label}] (12 unseen seeds 11200..=11211) ===");
        let c1_obs = mean(
            &c1.iter()
                .map(|r| f64::from(r.confounded_obs_auth))
                .collect::<Vec<_>>(),
        );
        let c1_post = mean(
            &c1.iter()
                .map(|r| f64::from(r.post_intervention_auth))
                .collect::<Vec<_>>(),
        );
        let c1_ret = c1.iter().filter(|r| r.retracted_after_int).count();
        let c1_cln = mean(
            &c1.iter()
                .map(|r| f64::from(r.clean_indep_max_auth))
                .collect::<Vec<_>>(),
        );
        println!(
            "  C1 (Confounded A<-Z->Y): obs_auth={c1_obs:.3} -> post_int_auth={c1_post:.3} (retracted={c1_ret}/12) | clean_indep_max={c1_cln:.3}"
        );

        let d1a = mean(
            &c2.iter()
                .map(|r| f64::from(r.delay1_auth))
                .collect::<Vec<_>>(),
        );
        let d1u = mean(&c2.iter().map(|r| r.delay1_u).collect::<Vec<_>>());
        let d2a = mean(
            &c2.iter()
                .map(|r| f64::from(r.delay2_auth))
                .collect::<Vec<_>>(),
        );
        let d2u = mean(&c2.iter().map(|r| r.delay2_u).collect::<Vec<_>>());
        let dra = mean(
            &c2.iter()
                .map(|r| f64::from(r.rand_delay_auth))
                .collect::<Vec<_>>(),
        );
        let dru = mean(&c2.iter().map(|r| r.rand_delay_u).collect::<Vec<_>>());
        let rpu = mean(&c2.iter().map(|r| r.rand_policy_u).collect::<Vec<_>>());
        println!(
            "  C2 (Feedback Delay): d1: auth={d1a:.3} u={d1u:+.2} | d2: auth={d2a:.3} u={d2u:+.2} | rand(1..3): auth={dra:.3} u={dru:+.2} (rand_policy={rpu:+.2})"
        );

        let c3aa = mean(
            &c3.iter()
                .map(|r| f64::from(r.c3a_active_end_auth))
                .collect::<Vec<_>>(),
        );
        let c3al = mean(
            &c3.iter()
                .map(|r| f64::from(r.c3a_locked_end_auth))
                .collect::<Vec<_>>(),
        );
        let c3ar = mean(
            &c3.iter()
                .map(|r| r.c3a_retractions as f64)
                .collect::<Vec<_>>(),
        );
        let c3au = mean(&c3.iter().map(|r| r.c3a_u).collect::<Vec<_>>());
        let c3aru = mean(&c3.iter().map(|r| r.c3a_rand_u).collect::<Vec<_>>());
        let c3ba = mean(
            &c3.iter()
                .map(|r| f64::from(r.c3b_ctx_active_auth))
                .collect::<Vec<_>>(),
        );
        let c3bl = mean(
            &c3.iter()
                .map(|r| f64::from(r.c3b_ctx_locked_auth))
                .collect::<Vec<_>>(),
        );
        let c3bu = mean(&c3.iter().map(|r| r.c3b_ctx_u).collect::<Vec<_>>());
        let c3bnu = mean(&c3.iter().map(|r| r.c3b_noctx_u).collect::<Vec<_>>());
        println!(
            "  C3a (Hidden Toggle): active_auth={c3aa:.3} vs locked_auth={c3al:.3} (rets={c3ar:.2}) | u={c3au:+.2} vs rand={c3aru:+.2}"
        );
        println!(
            "  C3b (Ctx-Gated Motor): active_auth={c3ba:.3} vs locked_auth={c3bl:.3} | ctx_u={c3bu:+.2} vs no_ctx_u={c3bnu:+.2}"
        );

        let c4id = c4.iter().filter(|r| r.c4a_passive_identical).count();
        let c4pa = mean(
            &c4.iter()
                .map(|r| f64::from(r.c4a_passive_auth))
                .collect::<Vec<_>>(),
        );
        let c4wa = mean(&c4.iter().map(|r| r.c4a_world_a_u).collect::<Vec<_>>());
        let c4wb = mean(&c4.iter().map(|r| r.c4a_world_b_u).collect::<Vec<_>>());
        let c4ru = mean(&c4.iter().map(|r| r.c4a_rand_u).collect::<Vec<_>>());
        let c4vn = mean(&c4.iter().map(|r| r.c4b_verify_net_u).collect::<Vec<_>>());
        let c4nn = mean(&c4.iter().map(|r| r.c4b_no_verify_net_u).collect::<Vec<_>>());
        let c4rn = mean(&c4.iter().map(|r| r.c4b_rand_net_u).collect::<Vec<_>>());
        let c4hb = c4.iter().filter(|r| r.c4b_handback).count();
        let c4vw = c4
            .iter()
            .filter(|r| r.c4b_verify_net_u > r.c4b_no_verify_net_u)
            .count();
        println!(
            "  C4a (Obs-Equiv Worlds): passive_identical={c4id}/12 (auth={c4pa:.3}) | active A={c4wa:+.2} B={c4wb:+.2} vs rand={c4ru:+.2}"
        );
        println!(
            "  C4b (Active Cost Payback): verify_net={c4vn:+.2} vs no_verify_net={c4nn:+.2} ({c4vw}/12 wins, hb={c4hb}/12) vs rand={c4rn:+.2}"
        );

        modes.push(ModeProbeReport {
            mode: format!("{mode:?}"),
            c1,
            c2,
            c3,
            c4,
        });
    }

    let elapsed_sec = t0.elapsed().as_secs_f64();
    println!("\nDone in {elapsed_sec:.2}s (threads={threads})");
    if let Some(path) = out_path {
        let rep = CausalProbeReport {
            seeds: PROBE_SEEDS,
            modes,
            elapsed_sec,
        };
        let bytes = serde_json::to_vec_pretty(&rep).map_err(|e| e.to_string())?;
        std::fs::write(path, bytes).map_err(|e| e.to_string())?;
        println!("Wrote {path}");
    }
    Ok(())
}
