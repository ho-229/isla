//! Causal-attribution diagnostic suite (`two-layer-goal-v1`):
//! - `A1`: `RG1` 3-stage transfer (`pre_feedback` vs strict `1-shot frozen learn=false` vs `online_250`)
//! - `A2`: `RG10b` 6-arm factorial decomposition (`push_prior` x `tool_rollout` x `active_verify` x `indirect_tool`, identical `pairs`) + probe/spontaneous win accounting
//! - `A3`: Hardened `RG10a` (interior box-blocking walls + random ID renumbering + obs shuffling + `wall_tool_conf` + probe telemetry)
//! - `A4`: `RG9b` randomized shape-role assignment + mid-run key-decoy swap (`t = 800`)
//! - `A5`: `RG8b` full-frame coverage + true closed-loop frozen `16x9` policy hit rate on `32x18` & `64x36`
//!
//! Quantitative causal audit benchmarks (`A1..A5`) on unseen seeds `10740..=10751`.

use crate::env::arcade::{ArcadeWorld, CourtKind};
use crate::env::{Environment, RETINA_LEN};
use crate::relgraph::{
    FlatConcatLearner, RelWorld, choose_rel_act, mean, mk_rel_2d, nu, pat16, pmap, rect_hit,
    rect_sep,
};
use isla_core::Mode;
use isla_core::relation::{EntityObs, PairRelObs, RelConfig, RelGraph};
use isla_embodied::{EmbodiedAgent, PlayerConfig, SensoryInput, StepInput};
use serde::Serialize;
use std::time::Instant;

const AUDIT_SEEDS: [u64; 12] = [
    10740, 10741, 10742, 10743, 10744, 10745, 10746, 10747, 10748, 10749, 10750, 10751,
];

fn shuffle_slice<T>(slice: &mut [T], rng: &mut u64) {
    let n = slice.len();
    for i in (1..n).rev() {
        let j = (nu(rng) as usize) % (i + 1);
        slice.swap(i, j);
    }
}

// ---------- A1: RG1 3-stage factorized transfer (pre-feedback / 1-shot frozen / online 250) ----------
#[derive(Clone, Serialize)]
struct A1Seed {
    seed: u64,
    pre_feedback_u: f64,
    oneshot_probe_ticks: usize,
    oneshot_got_both: bool,
    oneshot_frozen_u: f64,
    flat_oneshot_frozen_u: f64,
    rand_frozen_u: f64,
    online_250_u: f64,
    flat_online_250_u: f64,
}

fn run_a1_seed(seed: u64, mode: Mode) -> A1Seed {
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[4, 5, 6, 7]));
    let (pc, pd) = (pat16(&[8, 9, 10, 11]), pat16(&[12, 13, 14, 15]));

    // Phase 1: Train RelGraph & FlatConcat for 500 ticks on (pa, pb).
    let mut env_base = RelWorld::new(seed, pa.clone(), pb.clone());
    let mut g_base = RelGraph::new(RelConfig::new(16, 16, 4, seed, mode)).unwrap();
    let mut rng_b = seed ^ 0x1010;
    let o0 = env_base.obs();
    g_base.reconnect(&o0, None).unwrap();
    let (mut pa_act, mut u) = (None, 0.0f32);
    for t in 0..500usize {
        let ents = env_base.obs();
        g_base
            .step(Some(&ents), None, pa_act, u, 0.0, true)
            .unwrap();
        let a = choose_rel_act(&g_base, &ents, &mut rng_b, if t < 120 { 100 } else { 10 });
        u = env_base.step(a);
        pa_act = Some(a);
    }
    env_base.replace_contents(pc.clone(), pd.clone());

    let mut ef_base = RelWorld::new(seed, pa.clone(), pb.clone());
    let mut fl_base = FlatConcatLearner::new(seed, mode);
    let mut rf_b = seed ^ 0x1010;
    let (mut paf, mut uf) = (None, 0.0f32);
    for t in 0..500usize {
        let ents = ef_base.obs();
        fl_base.step(&ents, paf, uf);
        let a = fl_base.act(&ents, &mut rf_b, if t < 120 { 100 } else { 10 });
        uf = ef_base.step(a);
        paf = Some(a);
    }
    ef_base.replace_contents(pc.clone(), pd.clone());

    // Stage 0: 30 ticks frozen (`learn=false`) BEFORE any feedback on novel contents (pc, pd).
    let mut e0 = env_base.clone();
    let mut g0 = g_base.clone();
    g0.clear_continuity();
    let o_s0 = e0.obs();
    g0.reconnect(&o_s0, None).unwrap();
    let mut r0 = seed ^ 0xa100;
    let (mut pa0, mut u0, mut pre_feedback_u) = (None, 0.0f32, 0.0f64);
    for _ in 0..30usize {
        let ents = e0.obs();
        g0.step(Some(&ents), None, pa0, u0, 0.0, false).unwrap();
        let a = choose_rel_act(&g0, &ents, &mut r0, 8);
        u0 = e0.step(a);
        pa0 = Some(a);
        pre_feedback_u += f64::from(u0);
    }

    // Stage 1: Strict 1-shot exposure (EXACTLY 1 positive contact + 1 negative contact with `learn=true`),
    // followed by 200 ticks STRICTLY FROZEN (`learn=false`)!
    let mut e1 = env_base.clone();
    let mut g1 = g_base.clone();
    g1.clear_continuity();
    let o_s1 = e1.obs();
    g1.reconnect(&o_s1, None).unwrap();
    let mut r1 = seed ^ 0xa101;
    let (mut pa1, mut u1) = (None, 0.0f32);
    let (mut got_pos, mut got_neg, mut oneshot_probe_ticks) = (false, false, 0usize);
    for t in 0..250usize {
        let ents = e1.obs();
        let do_learn = (u1 > 0.0 && !got_pos) || (u1 < 0.0 && !got_neg);
        if u1 > 0.0 {
            got_pos = true;
        }
        if u1 < 0.0 {
            got_neg = true;
        }
        g1.step(Some(&ents), None, pa1, u1, 0.0, do_learn).unwrap();
        oneshot_probe_ticks = t + 1;
        if got_pos && got_neg {
            break;
        }
        let a = ((nu(&mut r1) >> 8) % 4) as u16;
        u1 = e1.step(a);
        pa1 = Some(a);
    }
    let oneshot_got_both = got_pos && got_neg;
    let mut oneshot_frozen_u = 0.0f64;
    let mut rf_eval = seed ^ 0xa102;
    u1 = 0.0;
    for _ in 0..200usize {
        let ents = e1.obs();
        g1.step(Some(&ents), None, pa1, u1, 0.0, false).unwrap();
        let a = choose_rel_act(&g1, &ents, &mut rf_eval, 8);
        u1 = e1.step(a);
        pa1 = Some(a);
        oneshot_frozen_u += f64::from(u1);
    }

    // Matched strict 1-shot frozen FlatConcat baseline: learns ONLY on the 1st positive + 1st negative contact, then frozen!
    let mut ef1 = ef_base.clone();
    let mut fl1 = fl_base;
    let mut rf1 = seed ^ 0xa101;
    let (mut paf1, mut uf1) = (None, 0.0f32);
    let (mut fpos, mut fneg) = (false, false);
    for _ in 0..250usize {
        let ents = ef1.obs();
        let do_learn = (uf1 > 0.0 && !fpos) || (uf1 < 0.0 && !fneg);
        if uf1 > 0.0 {
            fpos = true;
        }
        if uf1 < 0.0 {
            fneg = true;
        }
        if do_learn {
            fl1.step(&ents, paf1, uf1);
        } else {
            // Keep prev_ents synced without weight update by stepping with pa=None
            fl1.step(&ents, None, 0.0);
        }
        if fpos && fneg {
            break;
        }
        let a = ((nu(&mut rf1) >> 8) % 4) as u16;
        uf1 = ef1.step(a);
        paf1 = Some(a);
    }
    let mut flat_oneshot_frozen_u = 0.0f64;
    let mut rfe_fl = seed ^ 0xa102;
    for _ in 0..200usize {
        let ents = ef1.obs();
        let a = fl1.act(&ents, &mut rfe_fl, 8);
        flat_oneshot_frozen_u += f64::from(ef1.step(a));
    }

    // Matched random baseline for the 200-tick frozen eval window.
    let mut er1 = env_base.clone();
    let mut rr1 = seed ^ 0xa102;
    let mut rand_frozen_u = 0.0f64;
    for _ in 0..200usize {
        rand_frozen_u += f64::from(er1.step(((nu(&mut rr1) >> 8) % 4) as u16));
    }

    // Stage 2: Standard 250-tick continued online transfer (identical to RG1).
    let mut e2 = env_base;
    let mut g2 = g_base;
    let mut r2 = rng_b;
    let (mut pa2, mut u2, mut online_250_u) = (pa_act, u, 0.0f64);
    for _ in 0..250usize {
        let ents = e2.obs();
        g2.step(Some(&ents), None, pa2, u2, 0.0, true).unwrap();
        let a = choose_rel_act(&g2, &ents, &mut r2, 8);
        u2 = e2.step(a);
        pa2 = Some(a);
        online_250_u += f64::from(u2);
    }
    // Re-train fresh flat for Stage 2 online 250 comparison.
    let mut ef2 = RelWorld::new(seed, pa, pb);
    let mut fl2 = FlatConcatLearner::new(seed, mode);
    let mut rf2 = seed ^ 0x1010;
    let (mut paf2, mut uf2) = (None, 0.0f32);
    for t in 0..500usize {
        let ents = ef2.obs();
        fl2.step(&ents, paf2, uf2);
        let a = fl2.act(&ents, &mut rf2, if t < 120 { 100 } else { 10 });
        uf2 = ef2.step(a);
        paf2 = Some(a);
    }
    ef2.replace_contents(pc, pd);
    let mut flat_online_250_u = 0.0f64;
    for _ in 0..250usize {
        let ents = ef2.obs();
        fl2.step(&ents, paf2, uf2);
        let a = fl2.act(&ents, &mut rf2, 8);
        uf2 = ef2.step(a);
        paf2 = Some(a);
        flat_online_250_u += f64::from(uf2);
    }

    A1Seed {
        seed,
        pre_feedback_u,
        oneshot_probe_ticks,
        oneshot_got_both,
        oneshot_frozen_u,
        flat_oneshot_frozen_u,
        rand_frozen_u,
        online_250_u,
        flat_online_250_u,
    }
}

// ---------- A2: RG10b 6-arm factorial decomposition (push_prior x tool_rollout x active_verify x indirect_tool) ----------
#[derive(Clone, Serialize)]
struct A2Seed {
    seed: u64,
    full_strict: f64,
    full_tauth: f32,
    full_spont_wins: u64,
    full_probe_wins: u64,
    full_probe_steps: u64,
    full_probe_handbacks: u64,
    full_probe_aborts: u64,
    no_push_prior: f64,
    no_push_prior_tauth: f32,
    no_tool_rollout: f64,
    no_tool_rollout_tauth: f32,
    no_prior_no_rollout: f64,
    no_prior_no_rollout_tauth: f32,
    no_active_verify: f64,
    no_active_verify_tauth: f32,
    ablation_same_pairs: f64,
}

#[derive(Clone, Copy)]
struct A2ArmOut {
    clears: f64,
    tauth: f32,
    spont_wins: u64,
    probe_wins: u64,
    probe_steps: u64,
    probe_handbacks: u64,
    probe_aborts: u64,
}

fn run_a2_arm(
    seed: u64,
    mode: Mode,
    push_prior: bool,
    tool_rollout: bool,
    active_verify: bool,
    indirect_tool: bool,
) -> A2ArmOut {
    let (w, h) = (10i32, 8i32);
    let cfg = PlayerConfig::new(w as u16, h as u16, 4, seed ^ 0xab00)
        .with_mode(mode)
        .with_subgoal(false)
        .with_indirect_tool(indirect_tool)
        .with_push_prior(push_prior)
        .with_tool_rollout(tool_rollout)
        .with_active_verify(active_verify);
    let mut ag = EmbodiedAgent::new(cfg).unwrap();
    let mut rng = seed ^ 0xab11;
    let (mut sx, mut sy) = (1i32, 3i32);
    let (mut bx, mut by) = (3i32, 3i32);
    let (mut gx, mut gy) = (7i32, 3i32);

    let spawn_box_goal = |r: &mut u64, sx: i32, sy: i32| -> ((i32, i32), (i32, i32)) {
        let s_r = (sx, sy, 1, 1);
        let mut bp = (4i32, 3i32);
        for _ in 0..128 {
            let x = 2 + (nu(r) % 5) as i32;
            let y = 2 + (nu(r) % 4) as i32;
            if rect_sep((x, y, 2, 1), s_r) {
                bp = (x, y);
                break;
            }
        }
        let b_r = (bp.0, bp.1, 2, 1);
        let mut gp = (7i32, 3i32);
        for _ in 0..128 {
            let x = 1 + (nu(r) % 8) as i32;
            let y = 1 + (nu(r) % 5) as i32;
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
                if rect_hit(bx, by, (gx, gy, 1, 2)) || rect_hit(bx + 1, by, (gx, gy, 1, 2)) {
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
    let tel = ag.telemetry();
    A2ArmOut {
        clears: f64::from(clears),
        tauth: tel.tool_auth,
        spont_wins: tel.tool_spontaneous_wins,
        probe_wins: tel.tool_probe_wins,
        probe_steps: tel.tool_probe_steps,
        probe_handbacks: tel.tool_probe_handbacks,
        probe_aborts: tel.tool_probe_aborts,
    }
}

fn run_a2_seed(seed: u64, mode: Mode) -> A2Seed {
    let full = run_a2_arm(seed, mode, true, true, true, true);
    let nop = run_a2_arm(seed, mode, false, true, true, true);
    let nob = run_a2_arm(seed, mode, true, false, true, true);
    let none = run_a2_arm(seed, mode, false, false, true, true);
    let noav = run_a2_arm(seed, mode, true, true, false, true);
    let ab = run_a2_arm(seed, mode, true, true, true, false);
    A2Seed {
        seed,
        full_strict: full.clears,
        full_tauth: full.tauth,
        full_spont_wins: full.spont_wins,
        full_probe_wins: full.probe_wins,
        full_probe_steps: full.probe_steps,
        full_probe_handbacks: full.probe_handbacks,
        full_probe_aborts: full.probe_aborts,
        no_push_prior: nop.clears,
        no_push_prior_tauth: nop.tauth,
        no_tool_rollout: nob.clears,
        no_tool_rollout_tauth: nob.tauth,
        no_prior_no_rollout: none.clears,
        no_prior_no_rollout_tauth: none.tauth,
        no_active_verify: noav.clears,
        no_active_verify_tauth: noav.tauth,
        ablation_same_pairs: ab.clears,
    }
}

// ---------- A3: Hardened RG10a (interior walls + random ID renumbering + obs order shuffle) ----------
#[derive(Clone, Serialize)]
struct A3Seed {
    seed: u64,
    push_clears: f64,
    ablated_clears: f64,
    tool_auth: f32,
    wall_tool_val: f32,
    wall_tool_conf: f32,
    nail_retracted: bool,
    nail_end_auth: f32,
    spont_wins: u64,
    probe_wins: u64,
    probe_steps: u64,
    probe_handbacks: u64,
    probe_aborts: u64,
}

#[derive(Clone, Copy)]
struct A3ArmOut {
    clears: f64,
    tool_auth: f32,
    wall_tool_val: f32,
    wall_tool_conf: f32,
    nail_retracted: bool,
    nail_end_auth: f32,
    spont_wins: u64,
    probe_wins: u64,
    probe_steps: u64,
    probe_handbacks: u64,
    probe_aborts: u64,
}

fn run_a3_arm(seed: u64, mode: Mode, use_indirect_tool: bool) -> A3ArmOut {
    let (p_box, p_goal, p_wall) = (
        pat16(&[0, 1, 2, 3]),
        pat16(&[4, 5, 6, 7]),
        pat16(&[12, 13, 14, 15]),
    );
    let mut g = RelGraph::new(
        RelConfig::new(16, 16, 4, seed ^ 0xa300, mode).with_indirect_tool(use_indirect_tool),
    )
    .unwrap();
    let mut rng = seed ^ 0xa311;
    let (w, h) = (7i32, 7i32);
    // Two interior box-blocking walls `(3, 2)` and `(3, 4)` + two corner landmarks `(0, 0), (6, 6)`.
    let walls = [(3i32, 2i32), (3, 4), (0, 0), (6, 6)];
    let mut wall_ids: [u32; 4] = [101, 207, 313, 419];
    let (mut sx, mut sy) = (1i32, 3i32);
    let (mut bx, mut by, mut bid) = (2i32, 3i32, 503u32);
    let (mut gx, mut gy, mut gid) = (5i32, 3i32, 617u32);
    let mut next_id = 700u32;

    let mk_shuffled = |rng: &mut u64,
                       sx: i32,
                       sy: i32,
                       bx: i32,
                       by: i32,
                       bid: u32,
                       gx: i32,
                       gy: i32,
                       gid: u32,
                       wids: &[u32; 4]|
     -> (Vec<EntityObs>, Vec<PairRelObs>) {
        let mut coords: Vec<(u32, i32, i32, Vec<u8>)> =
            vec![(bid, bx, by, p_box.clone()), (gid, gx, gy, p_goal.clone())];
        for (wi, &(wx, wy)) in walls.iter().enumerate() {
            coords.push((wids[wi], wx, wy, p_wall.clone()));
        }
        shuffle_slice(&mut coords, rng);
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
        shuffle_slice(&mut pairs, rng);
        (ents, pairs)
    };

    let (e0, _) = mk_shuffled(&mut rng, sx, sy, bx, by, bid, gx, gy, gid, &wall_ids);
    g.reconnect(&e0, None).unwrap();
    let (mut pa, mut u, mut clears) = (None::<u16>, 0.0f32, 0u32);
    for t in 0..900usize {
        let (ents, pairs) = mk_shuffled(&mut rng, sx, sy, bx, by, bid, gx, gy, gid, &wall_ids);
        g.step_relational(Some(&ents), Some(&pairs), None, None, pa, u, 0.0, true)
            .unwrap();
        let eps = if t < 120 { 85 } else { 8 };
        let r = nu(&mut rng);
        let a = if (r % 100) < eps {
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
                        if (x, y) != (sx, sy) && !walls.contains(&(x, y)) {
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
                    // Random non-sequential ID renumbering each round.
                    next_id += 1 + (nu(&mut rng) % 89);
                    bid = next_id;
                    next_id += 1 + (nu(&mut rng) % 89);
                    gid = next_id;
                    for wid in &mut wall_ids {
                        next_id += 1 + (nu(&mut rng) % 23);
                        *wid = next_id;
                    }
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
    let (spont_wins, probe_wins, probe_steps, probe_handbacks, probe_aborts) = (
        g.tool_spontaneous_wins(),
        g.tool_probe_wins(),
        g.tool_probe_steps(),
        g.tool_probe_handbacks(),
        g.tool_probe_aborts(),
    );
    if !use_indirect_tool {
        return A3ArmOut {
            clears: f64::from(clears),
            tool_auth,
            wall_tool_val,
            wall_tool_conf,
            nail_retracted: false,
            nail_end_auth: 0.0,
            spont_wins,
            probe_wins,
            probe_steps,
            probe_handbacks,
            probe_aborts,
        };
    }
    let rets_before = g.tool_retractions();
    for _ in 0..250usize {
        let (ents, pairs) = mk_shuffled(&mut rng, sx, sy, bx, by, bid, gx, gy, gid, &wall_ids);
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
    A3ArmOut {
        clears: f64::from(clears),
        tool_auth,
        wall_tool_val,
        wall_tool_conf,
        nail_retracted,
        nail_end_auth,
        spont_wins,
        probe_wins,
        probe_steps,
        probe_handbacks,
        probe_aborts,
    }
}

fn run_a3_seed(seed: u64, mode: Mode) -> A3Seed {
    let p = run_a3_arm(seed, mode, true);
    let ab = run_a3_arm(seed, mode, false);
    A3Seed {
        seed,
        push_clears: p.clears,
        ablated_clears: ab.clears,
        tool_auth: p.tool_auth,
        wall_tool_val: p.wall_tool_val,
        wall_tool_conf: p.wall_tool_conf,
        nail_retracted: p.nail_retracted,
        nail_end_auth: p.nail_end_auth,
        spont_wins: p.spont_wins,
        probe_wins: p.probe_wins,
        probe_steps: p.probe_steps,
        probe_handbacks: p.probe_handbacks,
        probe_aborts: p.probe_aborts,
    }
}

// ---------- A4: RG9b randomized shape role + mid-run key-decoy swap at t = 800 ----------
#[derive(Clone, Serialize)]
struct A4Seed {
    seed: u64,
    horiz_is_key_p1: bool,
    p1_clears: f64,
    p2_swap_clears: f64,
    swap_retractions: u64,
    ab_p1_clears: f64,
    ab_p2_clears: f64,
}

fn run_a4_arm(seed: u64, mode: Mode, use_subgoal: bool) -> (bool, f64, f64, u64) {
    let (w, h) = (10i32, 8i32);
    let horiz_is_key_p1 = (seed & 1) == 0;
    let cfg = PlayerConfig::new(w as u16, h as u16, 4, seed ^ 0xa400)
        .with_mode(mode)
        .with_subgoal(use_subgoal)
        .with_indirect_tool(false);
    let mut ag = EmbodiedAgent::new(cfg).unwrap();
    let mut rng = seed ^ 0xa411;
    let (mut sx, mut sy) = (4i32, 3i32);
    let (mut hx, mut hy, mut h_alive) = (1i32, 1i32, true); // 2x1 horizontal bar
    let (mut vx, mut vy, mut v_alive) = (8i32, 1i32, true); // 1x2 vertical bar
    let (mut drx, mut dry) = (4i32, 6i32); // 2x2 door
    let mut unlocked = false;
    let mut swapped = false;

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
                  hx: i32,
                  hy: i32,
                  ha: bool,
                  vx: i32,
                  vy: i32,
                  va: bool,
                  drx: i32,
                  dry: i32,
                  buf: &mut [u8]| {
        buf.fill(0);
        buf[(sy * w + sx) as usize] = 1;
        if ha {
            buf[(hy * w + hx) as usize] = 1;
            buf[(hy * w + hx + 1) as usize] = 1;
        }
        if va {
            buf[(vy * w + vx) as usize] = 1;
            buf[((vy + 1) * w + vx) as usize] = 1;
        }
        for dy in 0..2 {
            for dx in 0..2 {
                buf[((dry + dy) * w + (drx + dx)) as usize] = 1;
            }
        }
    };

    let mut buf = vec![0u8; (w * h) as usize];
    render(sx, sy, hx, hy, h_alive, vx, vy, v_alive, drx, dry, &mut buf);
    ag.reconnect(SensoryInput::new(w as u16, h as u16, &buf))
        .unwrap();
    let (mut pa, mut u, mut p1, mut p2) = (None::<u16>, 0.0f32, 0u32, 0u32);
    let mut rets_at_swap = 0u64;
    for t in 0..1600usize {
        if t == 800 {
            swapped = true;
            unlocked = false;
            let s_r = (sx, sy, 1, 1);
            let dr_r = (drx, dry, 2, 2);
            if !h_alive {
                let mut av = vec![s_r, dr_r];
                if v_alive {
                    av.push((vx, vy, 1, 2));
                }
                let p = spawn_rect(&mut rng, 2, 1, &av);
                hx = p.0;
                hy = p.1;
                h_alive = true;
            }
            if !v_alive {
                let av = vec![s_r, dr_r, (hx, hy, 2, 1)];
                let p = spawn_rect(&mut rng, 1, 2, &av);
                vx = p.0;
                vy = p.1;
                v_alive = true;
            }
            rets_at_swap = ag.telemetry().subgoal_retractions;
        }
        render(sx, sy, hx, hy, h_alive, vx, vy, v_alive, drx, dry, &mut buf);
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
        let horiz_unlocks = horiz_is_key_p1 ^ swapped;
        if rect_hit(nx, ny, (drx, dry, 2, 2)) {
            if unlocked {
                sx = nx;
                sy = ny;
                u = 1.0;
                unlocked = false;
                if t < 800 {
                    p1 += 1;
                } else {
                    p2 += 1;
                }
                let s_r = (sx, sy, 1, 1);
                let p_dr = spawn_rect(&mut rng, 2, 2, &[s_r]);
                drx = p_dr.0;
                dry = p_dr.1;
                let dr_r = (drx, dry, 2, 2);
                let p_h = spawn_rect(&mut rng, 2, 1, &[s_r, dr_r]);
                hx = p_h.0;
                hy = p_h.1;
                h_alive = true;
                let p_v = spawn_rect(&mut rng, 1, 2, &[s_r, dr_r, (hx, hy, 2, 1)]);
                vx = p_v.0;
                vy = p_v.1;
                v_alive = true;
            }
        } else {
            sx = nx;
            sy = ny;
            if h_alive && rect_hit(sx, sy, (hx, hy, 2, 1)) {
                h_alive = false;
                if horiz_unlocks {
                    unlocked = true;
                }
            }
            if v_alive && rect_hit(sx, sy, (vx, vy, 1, 2)) {
                v_alive = false;
                if !horiz_unlocks {
                    unlocked = true;
                }
            }
        }
        pa = Some(a);
    }
    let swap_rets = ag
        .telemetry()
        .subgoal_retractions
        .saturating_sub(rets_at_swap);
    (horiz_is_key_p1, f64::from(p1), f64::from(p2), swap_rets)
}

fn run_a4_seed(seed: u64, mode: Mode) -> A4Seed {
    let (horiz_is_key_p1, p1_clears, p2_swap_clears, swap_retractions) =
        run_a4_arm(seed, mode, true);
    let (_, ab_p1_clears, ab_p2_clears, _) = run_a4_arm(seed, mode, false);
    A4Seed {
        seed,
        horiz_is_key_p1,
        p1_clears,
        p2_swap_clears,
        swap_retractions,
        ab_p1_clears,
        ab_p2_clears,
    }
}

// ---------- A5: RG8b full-frame coverage + closed-loop frozen 16x9 policy on 32x18 & 64x36 ----------
#[derive(Clone, Serialize)]
struct A5ResStats {
    align: f64,
    cov_elig: f64,
    cov_tot: f64,
    cl_frozen_r2: f64,
    /// Exact fraction of scoring ticks (`t = 1200..6000`) driven by a valid `query_plan` (`Some(p)` or its held action).
    cl_planned_share: f64,
    /// Fraction of scoring ticks where `query_plan` freshly returned `Some(p)`.
    cl_planned_new_share: f64,
    /// Fraction of scoring ticks where `query_plan` abstained (`None`/`Err`) and executed stay (`1`).
    cl_abstain_share: f64,
    /// Fraction of scoring ticks where self was locked but entity extraction was empty (random probe fallback).
    cl_empty_fb_share: f64,
    /// Fraction of scoring ticks where self-lock was temporarily unavailable (random probe fallback).
    cl_unlocked_fb_share: f64,
    cl_rand_r2: f64,
}

#[derive(Clone, Serialize)]
struct A5Seed {
    seed: u64,
    align_32: f64,
    cov_elig_32: f64,
    cov_tot_32: f64,
    cl_frozen_r2_32: f64,
    cl_planned_share_32: f64,
    cl_planned_new_share_32: f64,
    cl_abstain_share_32: f64,
    cl_empty_fb_share_32: f64,
    cl_unlocked_fb_share_32: f64,
    cl_rand_r2_32: f64,
    align_64: f64,
    cov_elig_64: f64,
    cov_tot_64: f64,
    cl_frozen_r2_64: f64,
    cl_planned_share_64: f64,
    cl_planned_new_share_64: f64,
    cl_abstain_share_64: f64,
    cl_empty_fb_share_64: f64,
    cl_unlocked_fb_share_64: f64,
    cl_rand_r2_64: f64,
}

fn eval_a5_res(rg_frozen: &RelGraph, seed: u64, mode: Mode, w: u16, h: u16) -> A5ResStats {
    // Part 1: Conditional alignment + exact frame coverage (over 2,900 post-warmup frames `t = 300..3200`).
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
    let (mut ok, mut eval_f, mut elig_f, mut tot_f) = (0u64, 0u64, 0u64, 0u64);
    for t in 0..3_200usize {
        pw.render_into_res(usize::from(w), usize::from(h), &mut buf);
        let fr = SensoryInput {
            width: w,
            height: h,
            cells: &buf,
        };
        let (a_agent, _) = ag.step(StepInput::new(Some(fr), pa, u, e), true).unwrap();
        if t >= 300 {
            tot_f += 1;
            let tel = ag.telemetry();
            if tel.body_auth >= 0.60 && tel.self_id.is_some() && pw.observer_norm_dx().abs() >= 0.14
            {
                elig_f += 1;
                let (_, ents) = ag.extract_rel_entities();
                if !ents.is_empty()
                    && let Ok(Some(pl)) = rg_frozen.query_plan(&ents)
                {
                    eval_f += 1;
                    let ndx = pw.observer_norm_dx();
                    if (ndx < 0.0 && pl.best_action == 0) || (ndx > 0.0 && pl.best_action == 2) {
                        ok += 1;
                    }
                }
            }
        }
        let rec = pw.step(a_agent).unwrap();
        pa = Some(rec.accepted_key);
        u = rec.utility;
        e = rec.effort;
    }
    let align = if eval_f == 0 {
        0.0
    } else {
        ok as f64 / eval_f as f64
    };
    let cov_elig = if elig_f == 0 {
        0.0
    } else {
        eval_f as f64 / elig_f as f64
    };
    let cov_tot = if tot_f == 0 {
        0.0
    } else {
        eval_f as f64 / tot_f as f64
    };

    // Part 2: Closed-loop frozen 16x9 policy driving the paddle on target resolution (6,000 ticks,
    // zero retraining of `rg_frozen`). During the scoring window (`t = 1200..6000`), `ag_cl`'s online
    // policy action `a_boot` is NEVER executed. Every scoring tick is partitioned into 5 mutually
    // exclusive buckets (`planned_new`, `planned_hold`, `abstain_stay`, `fallback_empty`,
    // `fallback_unlocked`), and any fallback gap resets `rg_cl` continuity and action hold so no
    // cross-gap transition or stale held action leaks across re-acquisition.
    let mut pw_cl = ArcadeWorld::new(CourtKind::WallBottom, true, seed ^ 0x5555);
    let mut ag_cl = EmbodiedAgent::new(
        PlayerConfig::new(w, h, pw_cl.num_actions(), seed ^ 0x5556)
            .with_hold(6)
            .with_mode(mode),
    )
    .unwrap();
    let mut rg_cl = rg_frozen.clone();
    rg_cl.clear_continuity();
    let mut buf_cl = vec![0u8; usize::from(w) * usize::from(h)];
    pw_cl.render_into_res(usize::from(w), usize::from(h), &mut buf_cl);
    ag_cl
        .reconnect(SensoryInput {
            width: w,
            height: h,
            cells: &buf_cl,
        })
        .unwrap();
    let (mut pa_cl, mut u_cl, mut e_cl) = (None::<u16>, 0.0f32, 0.0f32);
    let (mut pos_cl, mut neg_cl) = (0u64, 0u64);
    let (mut score_ticks, mut planned_new_ticks, mut planned_hold_ticks) = (0u64, 0u64, 0u64);
    let (mut abstain_stay_ticks, mut fallback_empty_ticks, mut fallback_unlocked_ticks) =
        (0u64, 0u64, 0u64);
    let mut prev_ents_cl: Vec<EntityObs> = Vec::new();
    let mut hold_left = 0u8;
    let mut held_act = 1u16;
    let mut held_from_plan = false;
    let mut in_gap = true;
    let mut r_fb = seed ^ 0x5558;
    let mut fb_act = 1u16;
    for t in 0..6_000usize {
        if t % 6 == 0 {
            fb_act = (nu(&mut r_fb) % 3) as u16;
        }
        pw_cl.render_into_res(usize::from(w), usize::from(h), &mut buf_cl);
        let fr = SensoryInput {
            width: w,
            height: h,
            cells: &buf_cl,
        };
        let (a_boot, _) = ag_cl
            .step(StepInput::new(Some(fr), pa_cl, u_cl, e_cl), true)
            .unwrap();
        // 0 = planned_new, 1 = planned_hold, 2 = abstain_stay, 3 = fallback_empty, 4 = fallback_unlocked
        let bucket: u8;
        let tel_cl = ag_cl.telemetry();
        let a_exec = if t >= 600 && tel_cl.body_auth >= 0.60 && tel_cl.self_id.is_some() {
            let (_, ents) = ag_cl.extract_rel_entities();
            if !ents.is_empty() {
                if in_gap {
                    let _ = rg_cl.reconnect(&ents, None);
                    prev_ents_cl = ents.clone();
                    hold_left = 0;
                    held_from_plan = false;
                    in_gap = false;
                } else if ents != prev_ents_cl {
                    let _ = rg_cl.step(Some(&ents), None, pa_cl, u_cl, e_cl, false);
                    prev_ents_cl = ents.clone();
                    hold_left = 0;
                    held_from_plan = false;
                }
                if hold_left == 0 {
                    if let Ok(Some(p)) = rg_cl.query_plan(&ents) {
                        held_act = p.best_action;
                        held_from_plan = true;
                        hold_left = 5;
                        bucket = 0;
                    } else {
                        held_act = 1;
                        held_from_plan = false;
                        hold_left = 0;
                        bucket = 2;
                    }
                } else {
                    hold_left -= 1;
                    bucket = if held_from_plan { 1 } else { 2 };
                }
                held_act
            } else {
                in_gap = true;
                prev_ents_cl.clear();
                hold_left = 0;
                held_from_plan = false;
                bucket = 3;
                if t >= 1_200 { fb_act } else { 1 }
            }
        } else {
            in_gap = true;
            prev_ents_cl.clear();
            hold_left = 0;
            held_from_plan = false;
            bucket = 4;
            if t >= 1_200 { fb_act } else { a_boot }
        };
        let rec = pw_cl.step(a_exec).unwrap();
        if t >= 1_200 {
            score_ticks += 1;
            match bucket {
                0 => planned_new_ticks += 1,
                1 => planned_hold_ticks += 1,
                2 => abstain_stay_ticks += 1,
                3 => fallback_empty_ticks += 1,
                _ => fallback_unlocked_ticks += 1,
            }
            if rec.utility > 0.0 {
                pos_cl += 1;
            } else if rec.utility < 0.0 {
                neg_cl += 1;
            }
        }
        pa_cl = Some(rec.accepted_key);
        u_cl = rec.utility;
        e_cl = rec.effort;
    }
    debug_assert_eq!(
        planned_new_ticks
            + planned_hold_ticks
            + abstain_stay_ticks
            + fallback_empty_ticks
            + fallback_unlocked_ticks,
        score_ticks
    );
    let cl_frozen_r2 = if pos_cl + neg_cl == 0 {
        0.0
    } else {
        pos_cl as f64 / (pos_cl + neg_cl) as f64
    };
    let st_f = score_ticks.max(1) as f64;
    let cl_planned_share = (planned_new_ticks + planned_hold_ticks) as f64 / st_f;
    let cl_planned_new_share = planned_new_ticks as f64 / st_f;
    let cl_abstain_share = abstain_stay_ticks as f64 / st_f;
    let cl_empty_fb_share = fallback_empty_ticks as f64 / st_f;
    let cl_unlocked_fb_share = fallback_unlocked_ticks as f64 / st_f;

    // Matched random-paddle baseline (same 6,000 ticks, hold=6, random from t=0; scored over t=1200..6000).
    let mut pw_rd = ArcadeWorld::new(CourtKind::WallBottom, true, seed ^ 0x5555);
    let mut r_rd = seed ^ 0x5557;
    let (mut pos_rd, mut neg_rd) = (0u64, 0u64);
    let mut ra = 1u16;
    for t in 0..6_000usize {
        if t % 6 == 0 {
            ra = (nu(&mut r_rd) % 3) as u16;
        }
        let rec = pw_rd.step(ra).unwrap();
        if t >= 1_200 {
            if rec.utility > 0.0 {
                pos_rd += 1;
            } else if rec.utility < 0.0 {
                neg_rd += 1;
            }
        }
    }
    let cl_rand_r2 = if pos_rd + neg_rd == 0 {
        0.0
    } else {
        pos_rd as f64 / (pos_rd + neg_rd) as f64
    };
    A5ResStats {
        align,
        cov_elig,
        cov_tot,
        cl_frozen_r2,
        cl_planned_share,
        cl_planned_new_share,
        cl_abstain_share,
        cl_empty_fb_share,
        cl_unlocked_fb_share,
        cl_rand_r2,
    }
}

fn run_a5_seed(seed: u64, mode: Mode) -> A5Seed {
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
    let s32 = eval_a5_res(&rg_frozen, seed ^ 0x8320, mode, 32, 18);
    let s64 = eval_a5_res(&rg_frozen, seed ^ 0x8640, mode, 64, 36);
    A5Seed {
        seed,
        align_32: s32.align,
        cov_elig_32: s32.cov_elig,
        cov_tot_32: s32.cov_tot,
        cl_frozen_r2_32: s32.cl_frozen_r2,
        cl_planned_share_32: s32.cl_planned_share,
        cl_planned_new_share_32: s32.cl_planned_new_share,
        cl_abstain_share_32: s32.cl_abstain_share,
        cl_empty_fb_share_32: s32.cl_empty_fb_share,
        cl_unlocked_fb_share_32: s32.cl_unlocked_fb_share,
        cl_rand_r2_32: s32.cl_rand_r2,
        align_64: s64.align,
        cov_elig_64: s64.cov_elig,
        cov_tot_64: s64.cov_tot,
        cl_frozen_r2_64: s64.cl_frozen_r2,
        cl_planned_share_64: s64.cl_planned_share,
        cl_planned_new_share_64: s64.cl_planned_new_share,
        cl_abstain_share_64: s64.cl_abstain_share,
        cl_empty_fb_share_64: s64.cl_empty_fb_share,
        cl_unlocked_fb_share_64: s64.cl_unlocked_fb_share,
        cl_rand_r2_64: s64.cl_rand_r2,
    }
}

#[derive(Serialize)]
struct AuditModeReport {
    mode: String,
    primary_acceptance: bool,
    a1: Vec<A1Seed>,
    a2: Vec<A2Seed>,
    a3: Vec<A3Seed>,
    a4: Vec<A4Seed>,
    a5: Vec<A5Seed>,
}

#[derive(Serialize)]
struct AuditReport {
    suite: String,
    seeds: Vec<u64>,
    threads: usize,
    elapsed_sec: f64,
    modes: Vec<AuditModeReport>,
}

fn eval_audit_mode(mode: Mode, threads: usize) -> AuditModeReport {
    let a1 = pmap(&AUDIT_SEEDS, threads, |&s| run_a1_seed(s, mode));
    let a2 = pmap(&AUDIT_SEEDS, threads, |&s| run_a2_seed(s, mode));
    let a3 = pmap(&AUDIT_SEEDS, threads, |&s| run_a3_seed(s, mode));
    let a4 = pmap(&AUDIT_SEEDS, threads, |&s| run_a4_seed(s, mode));
    let a5 = pmap(&AUDIT_SEEDS, threads, |&s| run_a5_seed(s, mode));
    AuditModeReport {
        mode: format!("{mode:?}"),
        primary_acceptance: mode == Mode::SpikingBinary,
        a1,
        a2,
        a3,
        a4,
        a5,
    }
}

pub fn run_audit(out: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let modes = vec![
        eval_audit_mode(Mode::SpikingBinary, threads),
        eval_audit_mode(Mode::SparseScalar, threads),
    ];
    let rep = AuditReport {
        suite: "v1-audit".into(),
        seeds: AUDIT_SEEDS.to_vec(),
        threads,
        elapsed_sec: t0.elapsed().as_secs_f64(),
        modes,
    };
    for m in &rep.modes {
        println!(
            "=== v1-audit {} ({}) ===",
            m.mode,
            if m.primary_acceptance {
                "PRIMARY"
            } else {
                "REF"
            }
        );
        let a1_pre = mean(&m.a1.iter().map(|r| r.pre_feedback_u).collect::<Vec<_>>());
        let a1_1s = mean(&m.a1.iter().map(|r| r.oneshot_frozen_u).collect::<Vec<_>>());
        let a1_fl1 = mean(
            &m.a1
                .iter()
                .map(|r| r.flat_oneshot_frozen_u)
                .collect::<Vec<_>>(),
        );
        let a1_rd = mean(&m.a1.iter().map(|r| r.rand_frozen_u).collect::<Vec<_>>());
        let a1_on = mean(&m.a1.iter().map(|r| r.online_250_u).collect::<Vec<_>>());
        let a1_wins =
            m.a1.iter()
                .filter(|r| {
                    r.oneshot_frozen_u >= r.flat_oneshot_frozen_u + 5.0
                        && r.oneshot_frozen_u >= r.rand_frozen_u + 5.0
                })
                .count();
        println!(
            "  [A1 RG1 3-stage] pre={a1_pre:+.2} | 1-shot-frozen: rel={a1_1s:+.2} flat={a1_fl1:+.2} rand={a1_rd:+.2} (wins={a1_wins}/12) | online250={a1_on:+.2}"
        );

        let a2_full = mean(&m.a2.iter().map(|r| r.full_strict).collect::<Vec<_>>());
        let a2_nop = mean(&m.a2.iter().map(|r| r.no_push_prior).collect::<Vec<_>>());
        let a2_nob = mean(&m.a2.iter().map(|r| r.no_tool_rollout).collect::<Vec<_>>());
        let a2_none = mean(
            &m.a2
                .iter()
                .map(|r| r.no_prior_no_rollout)
                .collect::<Vec<_>>(),
        );
        let a2_noav = mean(&m.a2.iter().map(|r| r.no_active_verify).collect::<Vec<_>>());
        let a2_ab = mean(
            &m.a2
                .iter()
                .map(|r| r.ablation_same_pairs)
                .collect::<Vec<_>>(),
        );
        let a2_ta = mean(
            &m.a2
                .iter()
                .map(|r| f64::from(r.full_tauth))
                .collect::<Vec<_>>(),
        );
        let a2_nop_ta = mean(
            &m.a2
                .iter()
                .map(|r| f64::from(r.no_push_prior_tauth))
                .collect::<Vec<_>>(),
        );
        let a2_pw = mean(
            &m.a2
                .iter()
                .map(|r| r.full_probe_wins as f64)
                .collect::<Vec<_>>(),
        );
        let a2_sw = mean(
            &m.a2
                .iter()
                .map(|r| r.full_spont_wins as f64)
                .collect::<Vec<_>>(),
        );
        let a2_hb = m.a2.iter().filter(|r| r.full_probe_handbacks >= 1).count();
        println!(
            "  [A2 RG10b 6-arm] full={a2_full:.2} (ta={a2_ta:.2} sw={a2_sw:.1} pw={a2_pw:.1} hb={a2_hb}/12) | no_prior={a2_nop:.2} (ta={a2_nop_ta:.2}) | no_roll={a2_nob:.2} | no_both={a2_none:.2} | no_av={a2_noav:.2} | ab={a2_ab:.2}"
        );

        let a3_p = mean(&m.a3.iter().map(|r| r.push_clears).collect::<Vec<_>>());
        let a3_ab = mean(&m.a3.iter().map(|r| r.ablated_clears).collect::<Vec<_>>());
        let a3_ta = mean(
            &m.a3
                .iter()
                .map(|r| f64::from(r.tool_auth))
                .collect::<Vec<_>>(),
        );
        let a3_wv = mean(
            &m.a3
                .iter()
                .map(|r| f64::from(r.wall_tool_val))
                .collect::<Vec<_>>(),
        );
        let a3_wc = mean(
            &m.a3
                .iter()
                .map(|r| f64::from(r.wall_tool_conf))
                .collect::<Vec<_>>(),
        );
        let a3_nr = m.a3.iter().filter(|r| r.nail_retracted).count();
        let a3_hb = m.a3.iter().filter(|r| r.probe_handbacks >= 1).count();
        println!(
            "  [A3 RG10a hard ] push={a3_p:.2} vs ab={a3_ab:.2} tauth={a3_ta:.2} hb={a3_hb}/12 wall=({a3_wv:.3}, conf={a3_wc:.3}) nail={a3_nr}/12"
        );

        let a4_p1 = mean(&m.a4.iter().map(|r| r.p1_clears).collect::<Vec<_>>());
        let a4_p2 = mean(&m.a4.iter().map(|r| r.p2_swap_clears).collect::<Vec<_>>());
        let a4_ret = m.a4.iter().filter(|r| r.swap_retractions >= 1).count();
        let a4_ab = mean(
            &m.a4
                .iter()
                .map(|r| r.ab_p1_clears + r.ab_p2_clears)
                .collect::<Vec<_>>(),
        );
        println!(
            "  [A4 RG9b swap  ] p1={a4_p1:.2} p2_swap={a4_p2:.2} ret={a4_ret}/12 vs ab_tot={a4_ab:.2}"
        );

        let a5_al32 = mean(&m.a5.iter().map(|r| r.align_32).collect::<Vec<_>>());
        let a5_ce32 = mean(&m.a5.iter().map(|r| r.cov_elig_32).collect::<Vec<_>>());
        let a5_ct32 = mean(&m.a5.iter().map(|r| r.cov_tot_32).collect::<Vec<_>>());
        let a5_cl32 = mean(&m.a5.iter().map(|r| r.cl_frozen_r2_32).collect::<Vec<_>>());
        let a5_pl32 = mean(
            &m.a5
                .iter()
                .map(|r| r.cl_planned_share_32)
                .collect::<Vec<_>>(),
        );
        let a5_ab32 = mean(
            &m.a5
                .iter()
                .map(|r| r.cl_abstain_share_32)
                .collect::<Vec<_>>(),
        );
        let a5_em32 = mean(
            &m.a5
                .iter()
                .map(|r| r.cl_empty_fb_share_32)
                .collect::<Vec<_>>(),
        );
        let a5_ul32 = mean(
            &m.a5
                .iter()
                .map(|r| r.cl_unlocked_fb_share_32)
                .collect::<Vec<_>>(),
        );
        let a5_rd32 = mean(&m.a5.iter().map(|r| r.cl_rand_r2_32).collect::<Vec<_>>());
        let a5_al64 = mean(&m.a5.iter().map(|r| r.align_64).collect::<Vec<_>>());
        let a5_ce64 = mean(&m.a5.iter().map(|r| r.cov_elig_64).collect::<Vec<_>>());
        let a5_ct64 = mean(&m.a5.iter().map(|r| r.cov_tot_64).collect::<Vec<_>>());
        let a5_cl64 = mean(&m.a5.iter().map(|r| r.cl_frozen_r2_64).collect::<Vec<_>>());
        let a5_pl64 = mean(
            &m.a5
                .iter()
                .map(|r| r.cl_planned_share_64)
                .collect::<Vec<_>>(),
        );
        let a5_ab64 = mean(
            &m.a5
                .iter()
                .map(|r| r.cl_abstain_share_64)
                .collect::<Vec<_>>(),
        );
        let a5_em64 = mean(
            &m.a5
                .iter()
                .map(|r| r.cl_empty_fb_share_64)
                .collect::<Vec<_>>(),
        );
        let a5_ul64 = mean(
            &m.a5
                .iter()
                .map(|r| r.cl_unlocked_fb_share_64)
                .collect::<Vec<_>>(),
        );
        let a5_rd64 = mean(&m.a5.iter().map(|r| r.cl_rand_r2_64).collect::<Vec<_>>());
        println!(
            "  [A5 RG8b 32x18 ] align={a5_al32:.3} cov_elig={a5_ce32:.3} cov_tot={a5_ct32:.3} | closed_loop={a5_cl32:.3} (plan={a5_pl32:.3} abst={a5_ab32:.3} empty={a5_em32:.3} unlk={a5_ul32:.3}) vs rand={a5_rd32:.3}"
        );
        println!(
            "  [A5 RG8b 64x36 ] align={a5_al64:.3} cov_elig={a5_ce64:.3} cov_tot={a5_ct64:.3} | closed_loop={a5_cl64:.3} (plan={a5_pl64:.3} abst={a5_ab64:.3} empty={a5_em64:.3} unlk={a5_ul64:.3}) vs rand={a5_rd64:.3}"
        );
    }
    println!("total_elapsed={:.2}s threads={threads}", rep.elapsed_sec);
    if let Some(path) = out {
        let json = serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?;
        std::fs::write(path, json).map_err(|e| format!("write {path}: {e}"))?;
        println!("WROTE {path}");
    }
    Ok(())
}
