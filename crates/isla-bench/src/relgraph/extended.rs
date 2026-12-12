//! Extended `RelGraph` benchmarks (`RG6..RG10`): obstacle detour & passive trajectory intercept,
//! active verification & Noisy-TV immunity, resolution-invariant transfer, endogenous subgoals,
//! and indirect entity-to-entity tool push with triple falsification.

use crate::common::{RelWorld, choose_rel_act, mk_rel_2d, nu, pat16, rect_hit, rect_sep};
use crate::env::arcade::{ArcadeWorld, CourtKind};
use crate::env::{Environment, RETINA_LEN};
use isla_core::Mode;
use isla_core::relation::{EntityObs, PairRelObs, RelConfig, RelGraph};
use isla_embodied::{EmbodiedAgent, PlayerConfig, SensoryInput, StepInput};
use serde::Serialize;

// ---------- RG6: Pure core multi-step obstacle detour (6a) + passive trajectory intercept (6b) ----------
#[derive(Clone, Serialize)]
pub(super) struct Rg6Seed {
    pub(super) seed: u64,
    pub(super) detour_u: f64,
    pub(super) ablated_detour_u: f64,
    pub(super) intercept_r2: f64,
    pub(super) ablated_intercept_r2: f64,
    pub(super) world_auth: f32,
    pub(super) detour_pass: bool,
    pub(super) intercept_pass: bool,
}

fn mk_rel_25(dx: i32, dy: i32) -> Vec<u8> {
    let (adx, ady) = (dx.abs(), dy.abs());
    let d = adx + ady;
    vec![
        u8::from(dx < 0),
        u8::from(dx == 0),
        u8::from(dx > 0),
        u8::from(dy < 0),
        u8::from(dy == 0),
        u8::from(dy > 0),
        u8::from(d <= 1),
        u8::from(d == 2),
        u8::from((3..=4).contains(&d)),
        u8::from((5..=7).contains(&d)),
        u8::from(d >= 8),
        u8::from(adx == 1),
        u8::from(adx == 2),
        u8::from(adx == 3),
        u8::from(adx == 4),
        u8::from(adx == 5),
        u8::from(adx == 6),
        u8::from(adx >= 7),
        u8::from(ady == 1),
        u8::from(ady == 2),
        u8::from(ady == 3),
        u8::from(ady == 4),
        u8::from(ady == 5),
        u8::from(ady == 6),
        u8::from(ady >= 7),
    ]
}

fn run_rg6a_arm(seed: u64, mode: Mode, use_multistep_block: bool) -> f64 {
    let (pa, pw) = (pat16(&[0, 1, 2, 3]), pat16(&[12, 13, 14, 15]));
    let walls = [(3i32, 2i32), (3, 3), (3, 4)];
    let mut g = RelGraph::new(
        RelConfig::new(16, 16, 4, seed, mode).with_multistep_block(use_multistep_block),
    )
    .unwrap();
    let mut rng = seed ^ 0x6a00;
    let (mut sx, mut sy) = (4i32, 3i32);
    let (mut fx, mut fy, mut fid) = (5i32, 3i32, 10u32);
    let mk = |sx: i32, sy: i32, fx: i32, fy: i32, fid: u32| -> Vec<EntityObs> {
        let mut v = vec![EntityObs {
            id: fid,
            content: pa.clone(),
            rel: mk_rel_2d(fx - sx, fy - sy),
        }];
        for (wi, &(wx, wy)) in walls.iter().enumerate() {
            v.push(EntityObs {
                id: 100 + wi as u32,
                content: pw.clone(),
                rel: mk_rel_2d(wx - sx, wy - sy),
            });
        }
        v
    };
    let o0 = mk(sx, sy, fx, fy, fid);
    g.reconnect(&o0, None).unwrap();
    let (mut pa_act, mut u, mut net) = (None, 0.0f32, 0.0f64);
    for t in 0..700usize {
        let ents = mk(sx, sy, fx, fy, fid);
        g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        let a = if t < 120 {
            (nu(&mut rng) % 4) as u16
        } else {
            choose_rel_act(&g, &ents, &mut rng, 4)
        };
        let (dx, dy) = match a {
            0 => (0, -1),
            1 => (0, 1),
            2 => (-1, 0),
            _ => (1, 0),
        };
        let (nx, ny) = ((sx + dx).clamp(0, 6), (sy + dy).clamp(0, 6));
        if !walls.contains(&(nx, ny)) {
            sx = nx;
            sy = ny;
        }
        u = if sx == fx && sy == fy {
            fid += 1;
            fx = if sx >= 4 { 1 } else { 5 };
            fy = 3;
            1.0
        } else {
            0.0
        };
        if t >= 180 {
            net += f64::from(u);
        }
        pa_act = Some(a);
    }
    net
}

fn run_rg6b_arm(seed: u64, mode: Mode, use_world_rollout: bool) -> (f64, f32) {
    let pb = pat16(&[0, 2, 4, 6]);
    let mut g = RelGraph::new(
        RelConfig::new(16, 25, 3, seed ^ 0x6b00, mode)
            .with_world_rollout(use_world_rollout)
            .with_active_verify(false),
    )
    .unwrap();
    let mut rng = seed ^ 0x6b11;
    let (mut sx, mut bx, mut by, mut vx) = (5i32, 1i32, 0i32, 1i32);
    let mk = |sx: i32, bx: i32, by: i32| -> Vec<EntityObs> {
        vec![EntityObs {
            id: 1,
            content: pb.clone(),
            rel: mk_rel_25(bx - sx, by - 5),
        }]
    };
    let o0 = mk(sx, bx, by);
    g.reconnect(&o0, None).unwrap();
    let (mut pa_act, mut u) = (None::<u16>, 0.0f32);
    let (mut hits, mut misses) = (0u64, 0u64);
    for t in 0..4_500usize {
        let ents = mk(sx, bx, by);
        g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        // 2 passive autonomous drift steps per 1 self action step (`t % 3 != 2`), so reactive
        // chasing of `r_t` moves the wrong way on fast diagonal trajectories while `H_dyn` rollout anticipates intercept!
        if t % 3 != 2 {
            bx += vx;
            if bx <= 0 {
                bx = 0;
                vx = 1;
            } else if bx >= 10 {
                bx = 10;
                vx = -1;
            }
            by += 1;
            if by >= 5 {
                let hit = (bx - sx).abs() <= 1;
                u = if hit { 1.0 } else { -1.0 };
                if t >= 2_250 {
                    if hit {
                        hits += 1;
                    } else {
                        misses += 1;
                    }
                }
                let side = (nu(&mut rng) & 1) as i32;
                bx = if side == 0 {
                    (nu(&mut rng) % 2) as i32
                } else {
                    9 + (nu(&mut rng) % 2) as i32
                };
                vx = if side == 0 { 1 } else { -1 };
                by = 0;
            } else {
                u = 0.0;
            }
            pa_act = None;
        } else {
            let a = if t < 750 || (nu(&mut rng) % 100) < 6 {
                (nu(&mut rng) % 3) as u16
            } else {
                g.query_plan(&ents)
                    .unwrap()
                    .map_or((nu(&mut rng) % 3) as u16, |p| p.best_action)
            };
            let dx = match a {
                0 => -1,
                2 => 1,
                _ => 0,
            };
            sx = (sx + dx).clamp(1, 9);
            u = 0.0;
            pa_act = Some(a);
        }
    }
    let r2 = if hits + misses == 0 {
        0.0
    } else {
        hits as f64 / (hits + misses) as f64
    };
    (r2, g.world_max_auth())
}

pub(super) fn run_rg6_seed(seed: u64, mode: Mode) -> Rg6Seed {
    let detour_u = run_rg6a_arm(seed, mode, true);
    let ablated_detour_u = run_rg6a_arm(seed, mode, false);
    let (intercept_r2, world_auth) = run_rg6b_arm(seed, mode, true);
    let (ablated_intercept_r2, _) = run_rg6b_arm(seed, mode, false);
    let detour_pass = detour_u >= 12.0 && detour_u >= ablated_detour_u + 6.0;
    let intercept_pass =
        intercept_r2 >= 0.60 && intercept_r2 >= ablated_intercept_r2 + 0.12 && world_auth >= 0.55;
    Rg6Seed {
        seed,
        detour_u,
        ablated_detour_u,
        intercept_r2,
        ablated_intercept_r2,
        world_auth,
        detour_pass,
        intercept_pass,
    }
}

// ---------- RG7: Active verification post-remap acceleration (7a) + Noisy-TV immunity (7b) ----------
#[derive(Clone, Serialize)]
pub(super) struct Rg7Seed {
    pub(super) seed: u64,
    pub(super) verify_u: f64,
    pub(super) passive_u: f64,
    pub(super) handback: bool,
    pub(super) noisy_tv_u: f64,
    pub(super) distractor_auth: f32,
    pub(super) verify_pass: bool,
    pub(super) noisy_tv_pass: bool,
}

fn run_rg7a_arm(seed: u64, mode: Mode, use_active_verify: bool) -> (f64, bool) {
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[8, 9, 10, 11]));
    let mut env = RelWorld::new(seed ^ 0x7a00, pa, pb);
    let mut g = RelGraph::new(
        RelConfig::new(16, 16, 4, seed ^ 0x7a00, mode).with_active_verify(use_active_verify),
    )
    .unwrap();
    let mut rng = seed ^ 0x7a11;
    let o0 = env.obs();
    g.reconnect(&o0, None).unwrap();
    let (mut pa_act, mut u) = (None, 0.0f32);
    for t in 0..400usize {
        let ents = env.obs();
        g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        let a = choose_rel_act(&g, &ents, &mut rng, if t < 100 { 90 } else { 8 });
        u = env.step(a);
        pa_act = Some(a);
    }
    // Silent 4-way key rotation remap + tight 250-tick recovery window!
    // Pure causal ablation: both arms call `query_plan` directly (`use_active_verify = true` vs `false`).
    env.apply_key_remap();
    let hb0 = g.verify_handbacks();
    let mut rec_u = 0.0f64;
    for _ in 0..250usize {
        let ents = env.obs();
        let _out = g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        let a = choose_rel_act(&g, &ents, &mut rng, 8);
        u = env.step(a);
        pa_act = Some(a);
        rec_u += f64::from(u);
    }
    (rec_u, g.verify_handbacks() > hb0)
}

pub(super) fn run_rg7_seed(seed: u64, mode: Mode) -> Rg7Seed {
    let (verify_u, handback) = run_rg7a_arm(seed, mode, true);
    let (passive_u, _) = run_rg7a_arm(seed, mode, false);

    // 7b: High-entropy flashing Noisy-TV distractor alongside normal food/poison entities.
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[8, 9, 10, 11]));
    let mut env = RelWorld::new(seed ^ 0x7b00, pa.clone(), pb);
    let mut g = RelGraph::new(RelConfig::new(16, 16, 4, seed ^ 0x7b00, mode)).unwrap();
    let mut rng = seed ^ 0x7b11;
    let mk_noise_ent = |rng: &mut u64| -> EntityObs {
        let mut nc = vec![0u8; 16];
        let mut nr = vec![0u8; 16];
        for b in &mut nc {
            *b = (nu(rng) & 1) as u8;
        }
        for b in &mut nr {
            *b = (nu(rng) & 1) as u8;
        }
        EntityObs {
            id: 999,
            content: nc,
            rel: nr,
        }
    };
    let mut o0 = env.obs();
    o0.push(mk_noise_ent(&mut rng));
    g.reconnect(&o0, None).unwrap();
    let (mut pa_act, mut u, mut noisy_tv_u) = (None, 0.0f32, 0.0f64);
    for t in 0..600usize {
        let mut ents = env.obs();
        ents.push(mk_noise_ent(&mut rng));
        g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
        let a = choose_rel_act(&g, &ents, &mut rng, if t < 80 { 80 } else { 8 });
        u = env.step(a);
        pa_act = Some(a);
        if t >= 200 {
            noisy_tv_u += f64::from(u);
        }
    }
    // Distractor-only probe verifies zero false authority leakage under active curiosity (true causal efference timing).
    let mut gd = RelGraph::new(RelConfig::new(16, 16, 4, seed ^ 0x7b22, mode)).unwrap();
    let init_d = vec![mk_noise_ent(&mut rng)];
    gd.reconnect(&init_d, None).unwrap();
    let mut pa_d: Option<u16> = None;
    for _ in 0..250usize {
        let d_ents = vec![mk_noise_ent(&mut rng)];
        gd.step(Some(&d_ents), None, pa_d, 0.0, 0.0, true).unwrap();
        let a = gd
            .query_curiosity(&d_ents)
            .unwrap()
            .map_or((nu(&mut rng) % 4) as u16, |cp| cp.action);
        pa_d = Some(a);
    }
    let distractor_auth = gd.rel_max_auth().max(gd.world_max_auth());
    let verify_pass = verify_u >= 10.0 && verify_u >= passive_u + 4.0 && handback;
    let noisy_tv_pass = noisy_tv_u >= 12.0 && distractor_auth <= 0.10;
    Rg7Seed {
        seed,
        verify_u,
        passive_u,
        handback,
        noisy_tv_u,
        distractor_auth,
        verify_pass,
        noisy_tv_pass,
    }
}

// ---------- RG8: Resolution-invariant foveal log-scale coding & zero-shot cross-resolution transfer ----------
#[derive(Clone, Serialize)]
pub(super) struct Rg8Seed {
    pub(super) seed: u64,
    pub(super) hires_pong_r2: f64,
    pub(super) hires_world_auth: f32,
    pub(super) scale_align_32: f64,
    pub(super) scale_align_64: f64,
    pub(super) hires_pass: bool,
    pub(super) transfer_pass: bool,
}

fn eval_frozen_scale_transfer(rg_frozen: &RelGraph, seed: u64, mode: Mode, w: u16, h: u16) -> f64 {
    let mut pw = ArcadeWorld::new(CourtKind::WallBottom, true, seed);
    let cfg = PlayerConfig::new(w, h, pw.num_actions(), seed ^ 0x8f00)
        .with_hold(6)
        .with_mode(mode);
    let mut ag = EmbodiedAgent::new(cfg).unwrap();
    let mut buf = vec![0u8; usize::from(w) * usize::from(h)];
    pw.render_into_res(usize::from(w), usize::from(h), &mut buf);
    ag.reconnect(SensoryInput {
        width: w,
        height: h,
        cells: &buf,
    })
    .unwrap();
    let (mut pa, mut u, mut e) = (None::<u16>, 0.0f32, 0.0f32);
    let (mut ok, mut tot) = (0u64, 0u64);
    for t in 0..3_200usize {
        pw.render_into_res(usize::from(w), usize::from(h), &mut buf);
        let fr = SensoryInput {
            width: w,
            height: h,
            cells: &buf,
        };
        let (a_agent, _) = ag.step(StepInput::new(Some(fr), pa, u, e), true).unwrap();
        // Once ReafferenceField legally locks onto self on the target resolution (`local_auth >= 0.60`),
        // query the FROZEN `16x9`-trained `RelGraph` read-only on the high-res extracted entities!
        let tel = ag.telemetry();
        if t >= 300 && tel.body_auth >= 0.60 && tel.self_id.is_some() {
            let ndx = pw.observer_norm_dx();
            if ndx.abs() >= 0.14 {
                let (_, ents) = ag.extract_rel_entities();
                if !ents.is_empty()
                    && let Ok(Some(pl)) = rg_frozen.query_plan(&ents)
                {
                    tot += 1;
                    if (ndx < 0.0 && pl.best_action == 0) || (ndx > 0.0 && pl.best_action == 2) {
                        ok += 1;
                    }
                    if tot >= 300 {
                        break;
                    }
                }
            }
        }
        let rec = pw.step(a_agent).unwrap();
        pa = Some(rec.accepted_key);
        u = rec.utility;
        e = rec.effort;
    }
    if tot == 0 {
        0.0
    } else {
        ok as f64 / tot as f64
    }
}

pub(super) fn run_rg8_seed(seed: u64, mode: Mode) -> Rg8Seed {
    // 8a: Native 32x18 (4x pixel count) embodied physical Pong with the EXACT same `RelGraph`!
    let (w32, h18) = (32u16, 18u16);
    let mut pw = ArcadeWorld::new(CourtKind::WallBottom, true, seed);
    let pcfg = PlayerConfig::new(w32, h18, pw.num_actions(), seed)
        .with_hold(6)
        .with_mode(mode);
    let mut pag = EmbodiedAgent::new(pcfg).unwrap();
    let mut buf32 = vec![0u8; usize::from(w32) * usize::from(h18)];
    pw.render_into_res(usize::from(w32), usize::from(h18), &mut buf32);
    pag.reconnect(SensoryInput {
        width: w32,
        height: h18,
        cells: &buf32,
    })
    .unwrap();
    let (mut pa, mut pu, mut pe) = (None::<u16>, 0.0f32, 0.0f32);
    let (mut pos, mut neg) = (0u64, 0u64);
    for t in 0..16_384usize {
        pw.render_into_res(usize::from(w32), usize::from(h18), &mut buf32);
        let fr = SensoryInput {
            width: w32,
            height: h18,
            cells: &buf32,
        };
        let (a, _) = pag
            .step(StepInput::new(Some(fr), pa, pu, pe), true)
            .unwrap();
        let rec = pw.step(a).unwrap();
        if t >= 8_192 {
            if rec.utility > 0.0 {
                pos += 1;
            } else if rec.utility < 0.0 {
                neg += 1;
            }
        }
        pa = Some(rec.accepted_key);
        pu = rec.utility;
        pe = rec.effort;
    }
    let hires_pong_r2 = if pos + neg == 0 {
        0.0
    } else {
        pos as f64 / (pos + neg) as f64
    };
    let hires_world_auth = pag.telemetry().world_auth;

    // 8b: Train on standard 16x9 Pong, freeze `RelGraph` via checkpoint, then test zero-shot
    // action alignment on 32x18 (2x) and 64x36 (4x = 16x pixels) with ZERO retraining!
    let mut pw16 = ArcadeWorld::new(CourtKind::WallBottom, true, seed ^ 0x8080);
    let pcfg16 = PlayerConfig::new(
        pw16.width(),
        pw16.height(),
        pw16.num_actions(),
        seed ^ 0x8080,
    )
    .with_hold(6)
    .with_mode(mode);
    let mut pag16 = EmbodiedAgent::new(pcfg16).unwrap();
    let mut buf16 = vec![0u8; RETINA_LEN];
    pag16.reconnect(pw16.sensory_view(&mut buf16)).unwrap();
    let (mut pa16, mut pu16, mut pe16) = (None::<u16>, 0.0f32, 0.0f32);
    for _ in 0..16_384usize {
        let (a, _) = pag16
            .step(
                StepInput::new(Some(pw16.sensory_view(&mut buf16)), pa16, pu16, pe16),
                true,
            )
            .unwrap();
        let rec = pw16.step(a).unwrap();
        pa16 = Some(rec.accepted_key);
        pu16 = rec.utility;
        pe16 = rec.effort;
    }
    let snap16 = pag16.core_save_bytes().unwrap();
    let mut rg_frozen = RelGraph::load_bytes(&snap16).unwrap();
    rg_frozen.clear_continuity();
    let scale_align_32 = eval_frozen_scale_transfer(&rg_frozen, seed ^ 0x8320, mode, 32, 18);
    let scale_align_64 = eval_frozen_scale_transfer(&rg_frozen, seed ^ 0x8640, mode, 64, 36);
    let hires_pass = hires_pong_r2 >= 0.35;
    let transfer_pass = scale_align_32 >= 0.80 && scale_align_64 >= 0.75;
    Rg8Seed {
        seed,
        hires_pong_r2,
        hires_world_auth,
        scale_align_32,
        scale_align_64,
        hires_pass,
        transfer_pass,
    }
}

// ---------- RG9: Zero-utility endogenous working memory subgoal & Key-Door (9a core + 9b 2D pixels) ----------
#[derive(Clone, Serialize)]
pub(super) struct Rg9Seed {
    pub(super) seed: u64,
    pub(super) p1_clears: f64,
    pub(super) p2_swap_clears: f64,
    pub(super) retractions: u64,
    pub(super) total_clears: f64,
    pub(super) ablated_clears: f64,
    pub(super) core_pass: bool,
    pub(super) emb_clears: f64,
    pub(super) emb_ablated: f64,
    pub(super) emb_pass: bool,
}

fn run_rg9a_arm(seed: u64, mode: Mode, use_subgoal: bool) -> (f64, f64, u64) {
    let (p_key, p_dec, p_door) = (
        pat16(&[0, 1, 2, 3]),
        pat16(&[4, 5, 6, 7]),
        pat16(&[12, 13, 14, 15]),
    );
    let mut g =
        RelGraph::new(RelConfig::new(16, 16, 4, seed ^ 0x9a00, mode).with_subgoal(use_subgoal))
            .unwrap();
    let mut rng = seed ^ 0x9a11;
    let (w, h) = (7i32, 7i32);
    let (mut sx, mut sy) = (3i32, 3i32);
    let (mut kx, mut ky, mut kid, mut k_alive) = (1i32, 1i32, 1u32, true);
    let (mut dxp, mut dyp, mut did, mut d_alive) = (5i32, 1i32, 2u32, true);
    let (mut door_x, mut door_y, mut door_id) = (3i32, 5i32, 3u32);
    let mut next_id = 4u32;
    let mut unlocked = false;
    let mut swapped = false;

    let pick_pos = |r: &mut u64, avoid: &[(i32, i32)]| -> (i32, i32) {
        for _ in 0..64 {
            let x = (nu(r) % w as u32) as i32;
            let y = (nu(r) % h as u32) as i32;
            if !avoid.contains(&(x, y)) {
                return (x, y);
            }
        }
        (0, 0)
    };
    let mk_obs = |sx: i32,
                  sy: i32,
                  kx: i32,
                  ky: i32,
                  kid: u32,
                  ka: bool,
                  dxp: i32,
                  dyp: i32,
                  did: u32,
                  da: bool,
                  door_x: i32,
                  door_y: i32,
                  door_id: u32|
     -> Vec<EntityObs> {
        let mut v = Vec::new();
        if ka {
            v.push(EntityObs {
                id: kid,
                content: p_key.clone(),
                rel: mk_rel_2d(kx - sx, ky - sy),
            });
        }
        if da {
            v.push(EntityObs {
                id: did,
                content: p_dec.clone(),
                rel: mk_rel_2d(dxp - sx, dyp - sy),
            });
        }
        v.push(EntityObs {
            id: door_id,
            content: p_door.clone(),
            rel: mk_rel_2d(door_x - sx, door_y - sy),
        });
        v
    };

    let o0 = mk_obs(
        sx, sy, kx, ky, kid, k_alive, dxp, dyp, did, d_alive, door_x, door_y, door_id,
    );
    g.reconnect(&o0, None).unwrap();
    let (mut pa, mut u) = (None::<u16>, 0.0f32);
    let (mut p1_clears, mut p2_clears) = (0u32, 0u32);
    let mut rets_at_swap = 0u64;

    for t in 0..1200usize {
        if t == 600 {
            swapped = true;
            unlocked = false;
            if !k_alive {
                let p = pick_pos(&mut rng, &[(sx, sy), (dxp, dyp), (door_x, door_y)]);
                kx = p.0;
                ky = p.1;
                kid = next_id;
                next_id += 1;
                k_alive = true;
            }
            if !d_alive {
                let p = pick_pos(&mut rng, &[(sx, sy), (kx, ky), (door_x, door_y)]);
                dxp = p.0;
                dyp = p.1;
                did = next_id;
                next_id += 1;
                d_alive = true;
            }
            rets_at_swap = g.subgoal_retractions();
        }
        let ents = mk_obs(
            sx, sy, kx, ky, kid, k_alive, dxp, dyp, did, d_alive, door_x, door_y, door_id,
        );
        g.step(Some(&ents), None, pa, u, 0.0, true).unwrap();
        let eps = if t < 100 { 80 } else { 8 };
        let a = choose_rel_act(&g, &ents, &mut rng, eps);
        let (ddx, ddy) = match a {
            0 => (0, -1),
            1 => (0, 1),
            2 => (-1, 0),
            _ => (1, 0),
        };
        let (nx, ny) = ((sx + ddx).clamp(0, w - 1), (sy + ddy).clamp(0, h - 1));
        u = 0.0;
        if nx == door_x && ny == door_y {
            if unlocked {
                sx = nx;
                sy = ny;
                u = 1.0;
                unlocked = false;
                if t < 600 {
                    p1_clears += 1;
                } else {
                    p2_clears += 1;
                }
                let p = pick_pos(&mut rng, &[(sx, sy)]);
                door_x = p.0;
                door_y = p.1;
                door_id = next_id;
                next_id += 1;
                let p2 = pick_pos(&mut rng, &[(sx, sy), (door_x, door_y)]);
                kx = p2.0;
                ky = p2.1;
                kid = next_id;
                next_id += 1;
                k_alive = true;
                let p3 = pick_pos(&mut rng, &[(sx, sy), (door_x, door_y), (kx, ky)]);
                dxp = p3.0;
                dyp = p3.1;
                did = next_id;
                next_id += 1;
                d_alive = true;
            }
        } else {
            sx = nx;
            sy = ny;
            if k_alive && sx == kx && sy == ky {
                k_alive = false;
                if !swapped {
                    unlocked = true;
                }
            }
            if d_alive && sx == dxp && sy == dyp {
                d_alive = false;
                if swapped {
                    unlocked = true;
                }
            }
        }
        pa = Some(a);
    }
    let swap_rets = g.subgoal_retractions().saturating_sub(rets_at_swap);
    (f64::from(p1_clears), f64::from(p2_clears), swap_rets)
}

fn run_rg9b_arm(seed: u64, mode: Mode, use_subgoal: bool) -> f64 {
    let (w, h) = (10i32, 8i32);
    let cfg = PlayerConfig::new(w as u16, h as u16, 4, seed ^ 0x9b00)
        .with_mode(mode)
        .with_subgoal(use_subgoal)
        .with_indirect_tool(false);
    let mut ag = EmbodiedAgent::new(cfg).unwrap();
    let mut rng = seed ^ 0x9b11;
    let (mut sx, mut sy) = (4i32, 3i32);
    let (mut kx, mut ky, mut k_alive) = (1i32, 1i32, true);
    let (mut dxp, mut dyp, mut d_alive) = (8i32, 1i32, true);
    let (mut drx, mut dry) = (4i32, 6i32);
    let mut unlocked = false;

    let spawn_rect =
        |r: &mut u64, rw: i32, rh: i32, avoid: &[(i32, i32, i32, i32)]| -> (i32, i32) {
            for _ in 0..128 {
                let x = (nu(r) % (w - rw + 1) as u32) as i32;
                let y = (nu(r) % (h - rh + 1) as u32) as i32;
                let cand = (x, y, rw, rh);
                if avoid.iter().all(|&o| rect_sep(cand, o)) {
                    return (x, y);
                }
            }
            for y in 0..=(h - rh) {
                for x in 0..=(w - rw) {
                    let cand = (x, y, rw, rh);
                    if avoid.iter().all(|&o| rect_sep(cand, o)) {
                        return (x, y);
                    }
                }
            }
            (0, 0)
        };
    let render = |sx: i32,
                  sy: i32,
                  kx: i32,
                  ky: i32,
                  ka: bool,
                  dxp: i32,
                  dyp: i32,
                  da: bool,
                  drx: i32,
                  dry: i32,
                  buf: &mut [u8]| {
        buf.fill(0);
        buf[(sy * w + sx) as usize] = 1;
        if ka {
            buf[(ky * w + kx) as usize] = 1;
            buf[(ky * w + kx + 1) as usize] = 1;
        }
        if da {
            buf[(dyp * w + dxp) as usize] = 1;
            buf[((dyp + 1) * w + dxp) as usize] = 1;
        }
        for dy in 0..2 {
            for dx in 0..2 {
                buf[((dry + dy) * w + (drx + dx)) as usize] = 1;
            }
        }
    };

    let mut buf = vec![0u8; (w * h) as usize];
    render(
        sx, sy, kx, ky, k_alive, dxp, dyp, d_alive, drx, dry, &mut buf,
    );
    ag.reconnect(SensoryInput::new(w as u16, h as u16, &buf))
        .unwrap();
    let (mut pa, mut u, mut clears) = (None::<u16>, 0.0f32, 0u32);
    for _ in 0..1600usize {
        render(
            sx, sy, kx, ky, k_alive, dxp, dyp, d_alive, drx, dry, &mut buf,
        );
        let (a, _) = ag
            .step(
                StepInput::new(
                    Some(SensoryInput::new(w as u16, h as u16, &buf)),
                    pa,
                    u,
                    0.0,
                ),
                true,
            )
            .unwrap();
        let (ddx, ddy) = match a {
            0 => (0, -1),
            1 => (0, 1),
            2 => (-1, 0),
            _ => (1, 0),
        };
        let (nx, ny) = ((sx + ddx).clamp(0, w - 1), (sy + ddy).clamp(0, h - 1));
        u = 0.0;
        if rect_hit(nx, ny, (drx, dry, 2, 2)) {
            if unlocked {
                sx = nx;
                sy = ny;
                u = 1.0;
                unlocked = false;
                clears += 1;
                let s_r = (sx, sy, 1, 1);
                let p_dr = spawn_rect(&mut rng, 2, 2, &[s_r]);
                drx = p_dr.0;
                dry = p_dr.1;
                let dr_r = (drx, dry, 2, 2);
                let p_k = spawn_rect(&mut rng, 2, 1, &[s_r, dr_r]);
                kx = p_k.0;
                ky = p_k.1;
                k_alive = true;
                let k_r = (kx, ky, 2, 1);
                let p_d = spawn_rect(&mut rng, 1, 2, &[s_r, dr_r, k_r]);
                dxp = p_d.0;
                dyp = p_d.1;
                d_alive = true;
            }
        } else {
            sx = nx;
            sy = ny;
            if k_alive && rect_hit(sx, sy, (kx, ky, 2, 1)) {
                k_alive = false;
                unlocked = true;
            }
            if d_alive && rect_hit(sx, sy, (dxp, dyp, 1, 2)) {
                d_alive = false;
            }
        }
        pa = Some(a);
    }
    f64::from(clears)
}

pub(super) fn run_rg9_seed(seed: u64, mode: Mode) -> Rg9Seed {
    let (p1_clears, p2_swap_clears, retractions) = run_rg9a_arm(seed, mode, true);
    let (ab_p1, ab_p2, _) = run_rg9a_arm(seed, mode, false);
    let total_clears = p1_clears + p2_swap_clears;
    let ablated_clears = ab_p1 + ab_p2;
    let core_pass = p1_clears >= 6.0
        && p2_swap_clears >= 4.0
        && retractions >= 1
        && total_clears >= ablated_clears + 6.0;
    let emb_clears = run_rg9b_arm(seed, mode, true);
    let emb_ablated = run_rg9b_arm(seed, mode, false);
    let emb_pass = emb_clears >= 5.0 && emb_clears >= emb_ablated + 3.0;
    Rg9Seed {
        seed,
        p1_clears,
        p2_swap_clears,
        retractions,
        total_clears,
        ablated_clears,
        core_pass,
        emb_clears,
        emb_ablated,
        emb_pass,
    }
}

// ---------- RG10: Indirect entity-to-entity tool push & triple falsification (10a core + 10b 2D pixels) ----------
#[derive(Clone, Serialize)]
pub(super) struct Rg10Seed {
    pub(super) seed: u64,
    pub(super) push_clears: f64,
    pub(super) ablated_clears: f64,
    pub(super) tool_auth: f32,
    pub(super) wall_tool_val: f32,
    pub(super) wall_tool_conf: f32,
    pub(super) nail_retracted: bool,
    pub(super) nail_end_auth: f32,
    pub(super) rigid_end_auth: f32,
    pub(super) rigid_rejected: bool,
    pub(super) core_pass: bool,
    pub(super) emb_push_clears: f64,
    pub(super) emb_ablated: f64,
    pub(super) emb_pass: bool,
}

fn run_rg10a_arm(
    seed: u64,
    mode: Mode,
    use_indirect_tool: bool,
) -> (f64, f32, f32, f32, bool, f32) {
    let (p_box, p_goal, p_wall) = (
        pat16(&[0, 1, 2, 3]),
        pat16(&[4, 5, 6, 7]),
        pat16(&[12, 13, 14, 15]),
    );
    let mut g = RelGraph::new(
        RelConfig::new(16, 16, 4, seed ^ 0xa000, mode).with_indirect_tool(use_indirect_tool),
    )
    .unwrap();
    let mut rng = seed ^ 0xa011;
    let (w, h) = (7i32, 7i32);
    let walls = [(0i32, 0i32), (6, 0), (0, 6), (6, 6)];
    let (mut sx, mut sy) = (1i32, 3i32);
    let (mut bx, mut by, mut bid) = (3i32, 3i32, 1u32);
    let (mut gx, mut gy, mut gid) = (5i32, 3i32, 2u32);
    let mut next_id = 10u32;

    let mk = |sx: i32,
              sy: i32,
              bx: i32,
              by: i32,
              bid: u32,
              gx: i32,
              gy: i32,
              gid: u32|
     -> (Vec<EntityObs>, Vec<PairRelObs>) {
        let mut coords: Vec<(u32, i32, i32, Vec<u8>)> =
            vec![(bid, bx, by, p_box.clone()), (gid, gx, gy, p_goal.clone())];
        for (wi, &(wx, wy)) in walls.iter().enumerate() {
            coords.push((1_000_000 + wi as u32, wx, wy, p_wall.clone()));
        }
        let ents: Vec<EntityObs> = coords
            .iter()
            .map(|(id, x, y, c)| EntityObs {
                id: *id,
                content: c.clone(),
                rel: mk_rel_2d(*x - sx, *y - sy),
            })
            .collect();
        let mut pairs = Vec::new();
        for (i, &(id1, x1, y1, _)) in coords.iter().enumerate() {
            for (j, &(id2, x2, y2, _)) in coords.iter().enumerate() {
                if i != j {
                    pairs.push(PairRelObs {
                        src_id: id1,
                        dst_id: id2,
                        rel: mk_rel_2d(x2 - x1, y2 - y1),
                    });
                }
            }
        }
        (ents, pairs)
    };

    let (e0, _) = mk(sx, sy, bx, by, bid, gx, gy, gid);
    g.reconnect(&e0, None).unwrap();
    let (mut pa, mut u, mut clears) = (None::<u16>, 0.0f32, 0u32);
    for t in 0..900usize {
        let (ents, pairs) = mk(sx, sy, bx, by, bid, gx, gy, gid);
        // Same observation budget across both arms: always deliver `pairs`, toggling only `use_indirect_tool`.
        let po = Some(pairs.as_slice());
        g.step_relational(Some(&ents), po, None, None, pa, u, 0.0, true)
            .unwrap();
        let eps = if t < 120 { 85 } else { 8 };
        let r = nu(&mut rng);
        let a = if (r % 100) < eps {
            ((r >> 8) % 4) as u16
        } else {
            g.query_plan_relational(&ents, po)
                .unwrap()
                .map_or(((r >> 8) % 4) as u16, |p| p.best_action)
        };
        let (dx, dy) = match a {
            0 => (0, -1),
            1 => (0, 1),
            2 => (-1, 0),
            _ => (1, 0),
        };
        let (nx, ny) = ((sx + dx).clamp(0, w - 1), (sy + dy).clamp(0, h - 1));
        u = 0.0;
        if nx == bx && ny == by {
            let (nbx, nby) = (bx + dx, by + dy);
            if (1..w - 1).contains(&nbx)
                && (1..h - 1).contains(&nby)
                && !walls.contains(&(nbx, nby))
            {
                sx = nx;
                sy = ny;
                bx = nbx;
                by = nby;
                if bx == gx && by == gy {
                    u = 1.0;
                    clears += 1;
                    for _ in 0..64 {
                        let x = 2 + (nu(&mut rng) % 3) as i32;
                        let y = 2 + (nu(&mut rng) % 3) as i32;
                        if (x, y) != (sx, sy) {
                            bx = x;
                            by = y;
                            break;
                        }
                    }
                    for _ in 0..64 {
                        let x = 1 + (nu(&mut rng) % 5) as i32;
                        let y = 1 + (nu(&mut rng) % 5) as i32;
                        if (x, y) != (sx, sy) && (x, y) != (bx, by) && !walls.contains(&(x, y)) {
                            gx = x;
                            gy = y;
                            break;
                        }
                    }
                    bid = next_id;
                    next_id += 1;
                    gid = next_id;
                    next_id += 1;
                }
            }
        } else if !walls.contains(&(nx, ny)) {
            sx = nx;
            sy = ny;
        }
        pa = Some(a);
    }
    let tool_auth = g.tool_auth();
    let (wall_tool_val, wall_tool_conf) = g.query_tool_ctrl(&p_wall).unwrap();
    if !use_indirect_tool {
        return (
            f64::from(clears),
            tool_auth,
            wall_tool_val,
            wall_tool_conf,
            false,
            0.0,
        );
    }
    // Phase 2: Nailed-box falsification in place (250 ticks).
    let rets_before = g.tool_retractions();
    for _ in 0..250usize {
        let (ents, pairs) = mk(sx, sy, bx, by, bid, gx, gy, gid);
        g.step_relational(Some(&ents), Some(&pairs), None, None, pa, 0.0, 0.0, true)
            .unwrap();
        let r = nu(&mut rng);
        let a = if (r % 100) < 10 {
            ((r >> 8) % 4) as u16
        } else {
            g.query_plan_relational(&ents, Some(&pairs))
                .unwrap()
                .map_or(((r >> 8) % 4) as u16, |p| p.best_action)
        };
        let (dx, dy) = match a {
            0 => (0, -1),
            1 => (0, 1),
            2 => (-1, 0),
            _ => (1, 0),
        };
        let (nx, ny) = ((sx + dx).clamp(0, w - 1), (sy + dy).clamp(0, h - 1));
        if !(nx == bx && ny == by) && !walls.contains(&(nx, ny)) {
            sx = nx;
            sy = ny;
        }
        pa = Some(a);
    }
    let nail_end_auth = g.tool_auth();
    let nail_retracted = g.tool_retractions() > rets_before && nail_end_auth < 0.35;
    (
        f64::from(clears),
        tool_auth,
        wall_tool_val,
        wall_tool_conf,
        nail_retracted,
        nail_end_auth,
    )
}

fn run_rg10a_rigid(seed: u64, mode: Mode) -> f32 {
    let (p_box, p_wall) = (pat16(&[0, 1, 2, 3]), pat16(&[12, 13, 14, 15]));
    let mut gr = RelGraph::new(RelConfig::new(16, 16, 4, seed ^ 0xa300, mode)).unwrap();
    let mut rng = seed ^ 0xa311;
    let (mut sx, mut sy) = (2i32, 3i32);
    let mk_r = |sx: i32, sy: i32| -> (Vec<EntityObs>, Vec<PairRelObs>) {
        let (rx, ry, lx, ly) = (sx + 1, sy, 5i32, 1i32);
        let ents = vec![
            EntityObs {
                id: 1,
                content: p_box.clone(),
                rel: mk_rel_2d(rx - sx, ry - sy),
            },
            EntityObs {
                id: 2,
                content: p_wall.clone(),
                rel: mk_rel_2d(lx - sx, ly - sy),
            },
        ];
        let pairs = vec![
            PairRelObs {
                src_id: 1,
                dst_id: 2,
                rel: mk_rel_2d(lx - rx, ly - ry),
            },
            PairRelObs {
                src_id: 2,
                dst_id: 1,
                rel: mk_rel_2d(rx - lx, ry - ly),
            },
        ];
        (ents, pairs)
    };
    let (e0, _) = mk_r(sx, sy);
    gr.reconnect(&e0, None).unwrap();
    let mut pa = None;
    for _ in 0..200usize {
        let (ents, pairs) = mk_r(sx, sy);
        gr.step_relational(Some(&ents), Some(&pairs), None, None, pa, 0.0, 0.0, true)
            .unwrap();
        let a = (nu(&mut rng) % 4) as u16;
        let (dx, dy) = match a {
            0 => (0, -1),
            1 => (0, 1),
            2 => (-1, 0),
            _ => (1, 0),
        };
        sx = (sx + dx).clamp(0, 5);
        sy = (sy + dy).clamp(0, 6);
        pa = Some(a);
    }
    gr.tool_auth()
}

fn run_rg10b_arm(seed: u64, mode: Mode, use_indirect_tool: bool) -> f64 {
    let (w, h) = (10i32, 8i32);
    let cfg = PlayerConfig::new(w as u16, h as u16, 4, seed ^ 0xab00)
        .with_mode(mode)
        .with_subgoal(false)
        .with_indirect_tool(use_indirect_tool);
    let mut ag = EmbodiedAgent::new(cfg).unwrap();
    let mut rng = seed ^ 0xab11;
    let (mut sx, mut sy) = (1i32, 3i32);
    let (mut bx, mut by) = (3i32, 3i32);
    let (mut gx, mut gy) = (7i32, 3i32);

    let spawn_box_goal = |r: &mut u64, sx: i32, sy: i32| -> ((i32, i32), (i32, i32)) {
        let s_r = (sx, sy, 1, 1);
        let mut bp = (4i32, 3i32);
        for _ in 0..128 {
            let x = 2 + (nu(r) % 5) as i32; // bx in 2..=6 (2x1 inside 1..=8)
            let y = 2 + (nu(r) % 4) as i32; // by in 2..=5
            if rect_sep((x, y, 2, 1), s_r) {
                bp = (x, y);
                break;
            }
        }
        let b_r = (bp.0, bp.1, 2, 1);
        let mut gp = (7i32, 3i32);
        for _ in 0..128 {
            let x = 1 + (nu(r) % 8) as i32; // gx in 1..=8
            let y = 1 + (nu(r) % 5) as i32; // gy in 1..=5 (1x2 inside 1..=6)
            if rect_sep((x, y, 1, 2), s_r) && rect_sep((x, y, 1, 2), b_r) {
                gp = (x, y);
                break;
            }
        }
        (bp, gp)
    };
    let render = |sx: i32, sy: i32, bx: i32, by: i32, gx: i32, gy: i32, buf: &mut [u8]| {
        buf.fill(0);
        buf[(sy * w + sx) as usize] = 1;
        buf[(by * w + bx) as usize] = 1;
        buf[(by * w + bx + 1) as usize] = 1;
        buf[(gy * w + gx) as usize] = 1;
        buf[((gy + 1) * w + gx) as usize] = 1;
    };

    let mut buf = vec![0u8; (w * h) as usize];
    render(sx, sy, bx, by, gx, gy, &mut buf);
    ag.reconnect(SensoryInput::new(w as u16, h as u16, &buf))
        .unwrap();
    let (mut pa, mut u, mut clears) = (None::<u16>, 0.0f32, 0u32);
    for _ in 0..1600usize {
        render(sx, sy, bx, by, gx, gy, &mut buf);
        let (a, _) = ag
            .step(
                StepInput::new(
                    Some(SensoryInput::new(w as u16, h as u16, &buf)),
                    pa,
                    u,
                    0.0,
                ),
                true,
            )
            .unwrap();
        let (dx, dy) = match a {
            0 => (0, -1),
            1 => (0, 1),
            2 => (-1, 0),
            _ => (1, 0),
        };
        let (nx, ny) = ((sx + dx).clamp(0, w - 1), (sy + dy).clamp(0, h - 1));
        u = 0.0;
        if rect_hit(nx, ny, (bx, by, 2, 1)) {
            let (nbx, nby) = (bx + dx, by + dy);
            if nbx >= 1 && nbx + 1 <= w - 2 && nby >= 1 && nby <= h - 2 {
                sx = nx;
                sy = ny;
                bx = nbx;
                by = nby;
                let hit_goal =
                    rect_hit(bx, by, (gx, gy, 1, 2)) || rect_hit(bx + 1, by, (gx, gy, 1, 2));
                if hit_goal {
                    u = 1.0;
                    clears += 1;
                    let ((nbx2, nby2), (ngx2, ngy2)) = spawn_box_goal(&mut rng, sx, sy);
                    bx = nbx2;
                    by = nby2;
                    gx = ngx2;
                    gy = ngy2;
                }
            }
        } else if !rect_hit(nx, ny, (gx, gy, 1, 2)) {
            sx = nx;
            sy = ny;
        }
        pa = Some(a);
    }
    f64::from(clears)
}

pub(super) fn run_rg10_seed(seed: u64, mode: Mode) -> Rg10Seed {
    let (push_clears, tool_auth, wall_tool_val, wall_tool_conf, nail_retracted, nail_end_auth) =
        run_rg10a_arm(seed, mode, true);
    let (ablated_clears, _, _, _, _, _) = run_rg10a_arm(seed, mode, false);
    let rigid_end_auth = run_rg10a_rigid(seed, mode);
    let rigid_rejected = rigid_end_auth <= 0.15;
    let core_pass = push_clears >= 5.0
        && push_clears >= ablated_clears + 3.5
        && tool_auth >= 0.60
        && wall_tool_val <= 0.10
        && nail_retracted
        && rigid_rejected;
    let emb_push_clears = run_rg10b_arm(seed, mode, true);
    let emb_ablated = run_rg10b_arm(seed, mode, false);
    let emb_pass = emb_push_clears >= 4.0 && emb_push_clears >= emb_ablated + 2.5;
    Rg10Seed {
        seed,
        push_clears,
        ablated_clears,
        tool_auth,
        wall_tool_val,
        wall_tool_conf,
        nail_retracted,
        nail_end_auth,
        rigid_end_auth,
        rigid_rejected,
        core_pass,
        emb_push_clears,
        emb_ablated,
        emb_pass,
    }
}
