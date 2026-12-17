//! Stage 11.1 development probes (strictly on disjoint dev seeds `8500..=8599`,
//! with strict `env_rng` / `policy_rng` / `eval_rng` separation). Confirmatory seeds
//! (`30100..=30123`) are never touched here.

use isla_core::expr::next_u32;
use isla_core::{GeoPredKind, RelationAgent, RelationConfig, StateInput, StateMode, StateTrigger};
use std::collections::VecDeque;

fn unif_f64(rng: &mut u64, lo: f64, hi: f64) -> f64 {
    let u = f64::from(next_u32(rng)) / f64::from(u32::MAX);
    lo + u * (hi - lo)
}

fn sq_err(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        / (n as f64)
}

#[derive(Clone)]
struct ParticleWorld {
    drag: f64,
    thrusts: [[f64; 2]; 5],
    delay: usize,
    fail_pct: u32,
    state: [f64; 4],
    queue: VecDeque<u16>,
    box_wall: Option<f64>,
    mud_zone: Option<([f64; 2], f64)>,
}

impl ParticleWorld {
    fn new(seed: u64, delay: usize, fail_pct: u32) -> Self {
        let mut r = seed ^ 0x1111_a11ce;
        let theta = unif_f64(&mut r, 0.0, std::f64::consts::TAU);
        let mag = 0.35;
        let mut base = [
            [mag * theta.cos(), mag * theta.sin()],
            [-mag * theta.sin(), mag * theta.cos()],
            [-mag * theta.cos(), -mag * theta.sin()],
            [mag * theta.sin(), -mag * theta.cos()],
            [0.0, 0.0],
        ];
        for i in (1..5).rev() {
            let j = (next_u32(&mut r) as usize) % (i + 1);
            base.swap(i, j);
        }
        Self {
            drag: 0.85,
            thrusts: base,
            delay,
            fail_pct,
            state: [0.0; 4],
            queue: VecDeque::new(),
            box_wall: None,
            mud_zone: None,
        }
    }

    fn reset(&mut self, px: f64, py: f64, vx: f64, vy: f64) {
        self.state = [px, py, vx, vy];
        self.queue.clear();
    }

    fn invert_thrusts(&mut self) {
        for t in &mut self.thrusts {
            t[0] = -t[0];
            t[1] = -t[1];
        }
    }

    fn in_mud(&self, px: f64, py: f64) -> bool {
        self.mud_zone
            .is_some_and(|([cx, cy], r)| (px - cx).powi(2) + (py - cy).powi(2) < r * r)
    }

    /// Returns `(next_state, hit_axis)` where `hit_axis`: 0=free, 1=x-wall, 2=y-wall, 3=both/mud.
    fn step(&mut self, act: u16, env_rng: &mut u64) -> ([f64; 4], u8) {
        self.queue.push_back(act);
        let eff_act = if self.queue.len() > self.delay {
            self.queue.pop_front()
        } else {
            None
        };
        let failed = self.fail_pct > 0 && (next_u32(env_rng) % 100) < self.fail_pct;
        let raw = if failed {
            [0.0, 0.0]
        } else {
            eff_act.map_or([0.0, 0.0], |a| self.thrusts[(a as usize) % 5])
        };
        let mud = self.in_mud(self.state[0], self.state[1]);
        let (drag, scale) = if mud { (0.25, 0.25) } else { (self.drag, 1.0) };
        let mut vx = drag * self.state[2] + raw[0] * scale;
        let mut vy = drag * self.state[3] + raw[1] * scale;
        let mut px = self.state[0] + vx;
        let mut py = self.state[1] + vy;
        let mut hit = if mud { 3u8 } else { 0u8 };
        if let Some(lim) = self.box_wall {
            if px > lim {
                px = lim - (px - lim).min(0.5);
                vx = -0.8 * vx.abs();
                hit |= 1;
            } else if px < -lim {
                px = -lim + (-lim - px).min(0.5);
                vx = 0.8 * vx.abs();
                hit |= 1;
            }
            if py > lim {
                py = lim - (py - lim).min(0.5);
                vy = -0.8 * vy.abs();
                hit |= 2;
            } else if py < -lim {
                py = -lim + (-lim - py).min(0.5);
                vy = 0.8 * vy.abs();
                hit |= 2;
            }
        }
        self.state = [px, py, vx, vy];
        (self.state, hit)
    }
}

fn plan_mpc_pos(
    ag: &RelationAgent,
    pos: [f64; 2],
    prev_act: Option<u16>,
    goal: [f64; 2],
    horizon: usize,
) -> u16 {
    fn rec(
        ag: &RelationAgent,
        pos: [f64; 2],
        prev_act: Option<u16>,
        goal: [f64; 2],
        depth_left: usize,
    ) -> (f64, u16) {
        let mut best_cost = f64::INFINITY;
        let mut best_act = 0u16;
        for a in 0..5u16 {
            let mut b = ag.clone();
            let pred = b.step_frozen(&pos, &[], prev_act, Some(a));
            if pred.values.len() < 2 || pred.values.iter().any(|v| !v.is_finite()) {
                continue;
            }
            let nxt = [pred.values[0], pred.values[1]];
            let dx = nxt[0] - goal[0];
            let dy = nxt[1] - goal[1];
            let d2 = dx * dx + dy * dy;
            let vx = nxt[0] - pos[0];
            let vy = nxt[1] - pos[1];
            let v2 = vx * vx + vy * vy;
            let cost = if depth_left <= 1 {
                d2 + 0.6 * v2
            } else {
                let (sub, _) = rec(&b, nxt, Some(a), goal, depth_left - 1);
                0.15 * d2 + sub
            };
            if cost < best_cost {
                best_cost = cost;
                best_act = a;
            }
        }
        (best_cost, best_act)
    }
    rec(ag, pos, prev_act, goal, horizon).1
}

fn eval_pos_mpc(
    ag: &RelationAgent,
    w_tmpl: &ParticleWorld,
    horizon: usize,
    n_tasks: usize,
    eval_rng: &mut u64,
) -> usize {
    let mut solved = 0usize;
    for _ in 0..n_tasks {
        let mut w = w_tmpl.clone();
        w.fail_pct = 0;
        let sx = unif_f64(eval_rng, -2.5, 2.5);
        let sy = unif_f64(eval_rng, -2.5, 2.5);
        let ang = unif_f64(eval_rng, 0.0, std::f64::consts::TAU);
        let dist = unif_f64(eval_rng, 2.0, 3.5);
        let goal = [sx + dist * ang.cos(), sy + dist * ang.sin()];
        w.reset(sx, sy, 0.0, 0.0);

        let mut p = ag.clone();
        p.reset_runtime();
        let mut pa = None;
        let mut settled = 0usize;
        for _ in 0..32usize {
            let pos = [w.state[0], w.state[1]];
            let a = plan_mpc_pos(&p, pos, pa, goal, horizon);
            let _ = p.step_frozen(&pos, &[], pa, Some(a));
            let (nxt, _) = w.step(a, eval_rng);
            pa = Some(a);
            let d = ((nxt[0] - goal[0]).powi(2) + (nxt[1] - goal[1]).powi(2)).sqrt();
            let v = ((nxt[0] - pos[0]).powi(2) + (nxt[1] - pos[1]).powi(2)).sqrt();
            if d < 0.35 && v < 0.25 {
                settled += 1;
                if settled >= 3 {
                    solved += 1;
                    break;
                }
            } else {
                settled = 0;
            }
        }
    }
    solved
}

#[test]
fn stage11_1_prev_raw_and_baseline_healing_dev() {
    let (mut d0_both, mut d0_solved, mut d0_nl_solved) = (0usize, 0usize, 0usize);
    let (mut d1_all3, mut d1_solved, mut d1_nl_solved) = (0usize, 0usize, 0usize);
    let (mut inv_all5_rev, mut inv_zero_bad, mut inv_kept_id) = (0usize, 0usize, 0usize);
    let (mut fail_rev_sum, mut fail_reg_sum) = (0u64, 0usize);

    for seed in 8500..=8505u64 {
        // 1. Position-only [px, py], delay=0 (800 steps)
        let mut w0 = ParticleWorld::new(seed, 0, 0);
        let mut ag0 = RelationAgent::new(RelationConfig::continuous(2, 0, 5, 2, seed));
        let mut ag0_nl = RelationAgent::new(RelationConfig {
            enable_latch: false,
            ..RelationConfig::continuous(2, 0, 5, 2, seed)
        });
        let (mut er0, mut pr0) = (seed ^ 0x101, seed ^ 0x201);
        let mut pa = None;
        for t in 0..800usize {
            if t % 40 == 0 {
                let sx = unif_f64(&mut er0, -3.0, 3.0);
                let sy = unif_f64(&mut er0, -3.0, 3.0);
                w0.reset(sx, sy, 0.0, 0.0);
                ag0.reset_episode();
                ag0_nl.reset_episode();
                pa = None;
            }
            let pos = [w0.state[0], w0.state[1]];
            let a = (next_u32(&mut pr0) % 5) as u16;
            let (nxt, _) = w0.step(a, &mut er0);
            let _ = ag0.observe(&pos, &[], pa, Some(a), Some(&[nxt[0], nxt[1]]), true);
            let _ = ag0_nl.observe(&pos, &[], pa, Some(a), Some(&[nxt[0], nxt[1]]), true);
            pa = Some(a);
        }
        let sp0 = ag0.active_state_specs();
        let has_pr0 = sp0.iter().any(|(_, s)| {
            s.trigger == StateTrigger::EveryStep
                && s.input == StateInput::PrevRaw(0)
                && s.mode == StateMode::Assign
        });
        let has_pr1 = sp0.iter().any(|(_, s)| {
            s.trigger == StateTrigger::EveryStep
                && s.input == StateInput::PrevRaw(1)
                && s.mode == StateMode::Assign
        });
        d0_both += usize::from(has_pr0 && has_pr1);
        let mut ev0 = seed ^ 0x301;
        let mut ev0n = ev0;
        let k0 = eval_pos_mpc(&ag0, &w0, 2, 16, &mut ev0);
        let k0n = eval_pos_mpc(&ag0_nl, &w0, 2, 16, &mut ev0n);
        d0_solved += k0;
        d0_nl_solved += k0n;

        // 2. Position-only [px, py] + delay=1 (1200 steps): needs ALL 3 latches (PrevRaw0, PrevRaw1, PrevAct)!
        let mut w1 = ParticleWorld::new(seed ^ 1, 1, 0);
        let mut ag1 = RelationAgent::new(RelationConfig::continuous(2, 0, 5, 2, seed ^ 1));
        let mut ag1_nl = RelationAgent::new(RelationConfig {
            enable_latch: false,
            ..RelationConfig::continuous(2, 0, 5, 2, seed ^ 1)
        });
        let (mut er1, mut pr1) = (seed ^ 0x102, seed ^ 0x202);
        let mut pa1 = None;
        for t in 0..1200usize {
            if t % 40 == 0 {
                let sx = unif_f64(&mut er1, -3.0, 3.0);
                let sy = unif_f64(&mut er1, -3.0, 3.0);
                w1.reset(sx, sy, 0.0, 0.0);
                ag1.reset_episode();
                ag1_nl.reset_episode();
                pa1 = None;
            }
            let pos = [w1.state[0], w1.state[1]];
            let a = (next_u32(&mut pr1) % 5) as u16;
            let (nxt, _) = w1.step(a, &mut er1);
            let _ = ag1.observe(&pos, &[], pa1, Some(a), Some(&[nxt[0], nxt[1]]), true);
            let _ = ag1_nl.observe(&pos, &[], pa1, Some(a), Some(&[nxt[0], nxt[1]]), true);
            pa1 = Some(a);
        }
        let sp1 = ag1.active_state_specs();
        let h1_0 = sp1
            .iter()
            .any(|(_, s)| s.input == StateInput::PrevRaw(0) && s.mode == StateMode::Assign);
        let h1_1 = sp1
            .iter()
            .any(|(_, s)| s.input == StateInput::PrevRaw(1) && s.mode == StateMode::Assign);
        let h1_a = sp1
            .iter()
            .any(|(_, s)| s.input == StateInput::PrevAct && s.mode == StateMode::Assign);
        d1_all3 += usize::from(h1_0 && h1_1 && h1_a);
        let mut ev1 = seed ^ 0x302;
        let mut ev1n = ev1;
        let k1 = eval_pos_mpc(&ag1, &w1, 2, 16, &mut ev1);
        let k1n = eval_pos_mpc(&ag1_nl, &w1, 2, 16, &mut ev1n);
        d1_solved += k1;
        d1_nl_solved += k1n;

        // 3. S110-3b baseline-healing check: delay=1 180-deg inversion -> ALL 5 actions revoke cleanly
        let mut wr = ParticleWorld::new(seed ^ 2, 1, 0);
        let mut agr = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 2));
        let (mut err, mut prr) = (seed ^ 0x103, seed ^ 0x203);
        let mut train4 = |ag: &mut RelationAgent, w: &mut ParticleWorld, steps: usize| {
            let mut par = None;
            for t in 0..steps {
                if t % 40 == 0 {
                    let sx = unif_f64(&mut err, -3.0, 3.0);
                    let sy = unif_f64(&mut err, -3.0, 3.0);
                    w.reset(sx, sy, 0.0, 0.0);
                    ag.reset_episode();
                    par = None;
                }
                let st = w.state;
                let a = (next_u32(&mut prr) % 5) as u16;
                let (nxt, _) = w.step(a, &mut err);
                let _ = ag.observe(&st, &[], par, Some(a), Some(&nxt), true);
                par = Some(a);
            }
        };
        train4(&mut agr, &mut wr, 600);
        let pid = agr
            .active_state_specs()
            .into_iter()
            .find(|(_, s)| s.input == StateInput::PrevAct)
            .map(|(id, _)| id);
        let rev_pre = agr.stats().revocations;
        wr.invert_thrusts();
        train4(&mut agr, &mut wr, 480);
        let rev_d = agr.stats().revocations.saturating_sub(rev_pre);
        let kept = pid.is_some_and(|id| agr.active_latch_ids().contains(&id));
        let mut mses = [0.0; 5];
        let mut cnts = [0usize; 5];
        let mut evr = seed ^ 0x303;
        for _ in 0..10 {
            let mut wt = wr.clone();
            wt.reset(0.0, 0.0, 0.0, 0.0);
            let mut p = agr.clone();
            p.reset_runtime();
            let mut par = None;
            for t in 0..30 {
                let st = wt.state;
                let a = (next_u32(&mut evr) % 5) as u16;
                let pred = p.step_frozen(&st, &[], par, Some(a));
                let (nxt, _) = wt.step(a, &mut evr);
                if t >= 2 {
                    mses[a as usize] += sq_err(&pred.values, &nxt);
                    cnts[a as usize] += 1;
                }
                par = Some(a);
            }
        }
        let bad = (0..5)
            .filter(|&a| mses[a] / cnts[a].max(1) as f64 > 1e-2)
            .count();
        inv_all5_rev += usize::from(rev_d >= 5);
        inv_zero_bad += usize::from(bad == 0);
        inv_kept_id += usize::from(kept);

        // 4. 15% stochastic action failure (d=0, 600 steps): 0 revocations, 0 spatial regimes
        let mut wf = ParticleWorld::new(seed ^ 3, 0, 15);
        let mut agf = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 3));
        let (mut erf, mut prf) = (seed ^ 0x104, seed ^ 0x204);
        let mut paf = None;
        for t in 0..600usize {
            if t % 40 == 0 {
                let sx = unif_f64(&mut erf, -3.0, 3.0);
                let sy = unif_f64(&mut erf, -3.0, 3.0);
                wf.reset(sx, sy, 0.0, 0.0);
                agf.reset_episode();
                paf = None;
            }
            let st = wf.state;
            let a = (next_u32(&mut prf) % 5) as u16;
            let (nxt, _) = wf.step(a, &mut erf);
            let _ = agf.observe(&st, &[], paf, Some(a), Some(&nxt), true);
            paf = Some(a);
        }
        fail_rev_sum += agf.stats().revocations;
        fail_reg_sum += agf.spatial_regime_count();
        println!(
            "  [dev1 {seed}] d0_pos=({has_pr0},{has_pr1},k={k0}/16,reg={}) | d1_pos=({h1_0},{h1_1},{h1_a},k={k1}/16) | inv_rev={rev_d}(bad={bad},kept={kept}) | fail15(rev={},reg={})",
            ag0.spatial_regime_count(),
            agf.stats().revocations,
            agf.spatial_regime_count(),
        );
    }
    println!(
        "[DEV1 SUMMARY] d0_both={d0_both}/6 solved={d0_solved}/96(nl={d0_nl_solved}) | d1_all3={d1_all3}/6 solved={d1_solved}/96(nl={d1_nl_solved}) | inv_rev5={inv_all5_rev}/6 0bad={inv_zero_bad}/6 kept={inv_kept_id}/6 | fail15_rev={fail_rev_sum} fail15_reg={fail_reg_sum}"
    );
    assert!(d0_both >= 5 && d0_solved >= 70);
    assert!(d1_all3 >= 4 && d1_solved >= 70);
    assert_eq!(inv_zero_bad, 6);
    assert_eq!(inv_kept_id, 6);
    assert!(fail_rev_sum <= 1 && fail_reg_sum == 0);
}

#[test]
fn stage11_1_subspace_quad_and_sparse_utility_dev() {
    let (mut sp_tp, mut sp_in_n, mut sp_tn, mut sp_out_n, mut sp_dist_ok) = (0usize, 0, 0, 0, 0);
    let (mut sp_reloc_ok, mut band_sq, mut band_acc_sum, mut prox_sq, mut prox_acc_sum) =
        (0usize, 0usize, 0.0, 0usize, 0.0);
    let mut noise_concepts = 0usize;

    for seed in 8510..=8515u64 {
        // 1. Sparse ~4% utility disk ||p - g|| < 0.85 in [-3.8, 3.8]^2 + Goal Relocation g -> -g
        let mut er = seed ^ 0x401;
        let mut pr = seed ^ 0x402;
        let gx = unif_f64(&mut er, -1.8, 1.8);
        let gy = unif_f64(&mut er, -1.8, 1.8);
        let goal = [gx, gy];
        let mut w = ParticleWorld::new(seed, 0, 0);
        w.box_wall = Some(3.8);
        let mut ag_val = RelationAgent::new(RelationConfig::binary(4, 0, 0, seed ^ 0x41));
        let mut pos_p1 = 0usize;
        for t in 0..1600usize {
            if t % 40 == 0 {
                let sx = unif_f64(&mut er, -3.0, 3.0);
                let sy = unif_f64(&mut er, -3.0, 3.0);
                w.reset(sx, sy, 0.0, 0.0);
                ag_val.reset_episode();
            }
            let a = (next_u32(&mut pr) % 5) as u16;
            let (nxt, _) = w.step(a, &mut er);
            let u =
                f64::from(((nxt[0] - goal[0]).powi(2) + (nxt[1] - goal[1]).powi(2)).sqrt() < 0.85);
            pos_p1 += usize::from(u >= 0.5);
            let _ = ag_val.observe(&nxt, &[], None, None, Some(&[u]), true);
        }
        println!(
            "  [dev2 p1 {seed}] goal=({:.2},{:.2}) pos_p1={pos_p1} rev={} c={:?} active={:?}",
            goal[0],
            goal[1],
            ag_val.stats().revocations,
            ag_val.concept_infos(),
            ag_val.active_concept_of_mode(0),
        );
        if let Some(cid) = ag_val.active_concept_of_mode(0) {
            let d_in = ag_val.concept_distance(cid, &[goal[0], goal[1], 0.0, 0.0], &[], None);
            let d_out = ag_val.concept_distance(cid, &[-goal[0], -goal[1], 0.0, 0.0], &[], None);
            if let (Some(di), Some(do_)) = (d_in, d_out)
                && di < do_
            {
                sp_dist_ok += 1;
            }
        }
        for _ in 0..100 {
            let px = unif_f64(&mut er, -3.0, 3.0);
            let py = unif_f64(&mut er, -3.0, 3.0);
            let truth = ((px - goal[0]).powi(2) + (py - goal[1]).powi(2)).sqrt() < 0.85;
            let pred = ag_val.query(&[px, py, 0.0, 0.0], &[], None, None).values[0] >= 0.5;
            if truth {
                sp_in_n += 1;
                sp_tp += usize::from(pred);
            } else {
                sp_out_n += 1;
                sp_tn += usize::from(!pred);
            }
        }
        // Relocate target to -goal (same sparse ~4% rate!)
        let new_goal = [-goal[0], -goal[1]];
        for t in 0..1800usize {
            if t % 40 == 0 {
                let sx = unif_f64(&mut er, -3.0, 3.0);
                let sy = unif_f64(&mut er, -3.0, 3.0);
                w.reset(sx, sy, 0.0, 0.0);
                ag_val.reset_episode();
            }
            let a = (next_u32(&mut pr) % 5) as u16;
            let (nxt, _) = w.step(a, &mut er);
            let u = f64::from(
                ((nxt[0] - new_goal[0]).powi(2) + (nxt[1] - new_goal[1]).powi(2)).sqrt() < 0.85,
            );
            let _ = ag_val.observe(&nxt, &[], None, None, Some(&[u]), true);
        }
        let p_new = ag_val
            .query(&[new_goal[0], new_goal[1], 0.0, 0.0], &[], None, None)
            .values[0];
        let p_old = ag_val
            .query(&[goal[0], goal[1], 0.0, 0.0], &[], None, None)
            .values[0];
        println!(
            "  [dev2 reloc {seed}] rev={} c_len={} active={:?} p_new={p_new:.3} p_old={p_old:.3}",
            ag_val.stats().revocations,
            ag_val.concept_infos().len(),
            ag_val.active_concept_of_mode(0),
        );
        sp_reloc_ok += usize::from(p_new >= 0.5 && p_old < 0.5);

        // 2. Relational Proximity Band |by - py| <= 0.14 from raw [by, py] ONLY!
        let mut ag_band = RelationAgent::new(RelationConfig::binary(2, 0, 0, seed ^ 0x42));
        let mut erb = seed ^ 0x403;
        for _ in 0..1200 {
            let py = unif_f64(&mut erb, 0.12, 0.88);
            let want = (next_u32(&mut erb) & 1) == 0;
            let by = if want {
                (py + unif_f64(&mut erb, -0.14, 0.14)).clamp(0.0, 1.0)
            } else {
                let mut v = unif_f64(&mut erb, 0.0, 1.0);
                while (v - py).abs() <= 0.14 {
                    v = unif_f64(&mut erb, 0.0, 1.0);
                }
                v
            };
            let hit = f64::from((by - py).abs() <= 0.14);
            let _ = ag_band.observe(&[by, py], &[], None, None, Some(&[hit]), true);
        }
        band_sq += usize::from(ag_band.active_geo_kind() == Some(GeoPredKind::SubspaceQuad));
        let mut b_ok = 0usize;
        for _ in 0..200 {
            let py = unif_f64(&mut erb, 0.12, 0.88);
            let want = (next_u32(&mut erb) & 1) == 0;
            let by = if want {
                (py + unif_f64(&mut erb, -0.14, 0.14)).clamp(0.0, 1.0)
            } else {
                let mut v = unif_f64(&mut erb, 0.0, 1.0);
                while (v - py).abs() <= 0.14 {
                    v = unif_f64(&mut erb, 0.0, 1.0);
                }
                v
            };
            let hit = (by - py).abs() <= 0.14;
            b_ok +=
                usize::from((ag_band.query(&[by, py], &[], None, None).values[0] >= 0.5) == hit);
        }
        band_acc_sum += b_ok as f64 / 200.0;

        // 3. 2-Entity 2D Euclidean Proximity ||p_A - p_B|| <= 0.35 in raw 4D [ax, ay, bx, by]
        let mut ag_prox = RelationAgent::new(RelationConfig::binary(4, 0, 0, seed ^ 0x43));
        let mut erp = seed ^ 0x404;
        for _ in 0..1600 {
            let bx = unif_f64(&mut erp, -1.5, 1.5);
            let by = unif_f64(&mut erp, -1.5, 1.5);
            let want = (next_u32(&mut erp) & 1) == 0;
            let (ax, ay) = if want {
                let ang = unif_f64(&mut erp, 0.0, std::f64::consts::TAU);
                let r = unif_f64(&mut erp, 0.0, 0.35).sqrt() * 0.35;
                (bx + r * ang.cos(), by + r * ang.sin())
            } else {
                let mut x = unif_f64(&mut erp, -1.8, 1.8);
                let mut y = unif_f64(&mut erp, -1.8, 1.8);
                while ((x - bx).powi(2) + (y - by).powi(2)).sqrt() <= 0.35 {
                    x = unif_f64(&mut erp, -1.8, 1.8);
                    y = unif_f64(&mut erp, -1.8, 1.8);
                }
                (x, y)
            };
            let near = f64::from(((ax - bx).powi(2) + (ay - by).powi(2)).sqrt() <= 0.35);
            let _ = ag_prox.observe(&[ax, ay, bx, by], &[], None, None, Some(&[near]), true);
        }
        prox_sq += usize::from(ag_prox.active_geo_kind() == Some(GeoPredKind::SubspaceQuad));
        let mut p_ok = 0usize;
        for _ in 0..200 {
            let bx = unif_f64(&mut erp, -1.5, 1.5);
            let by = unif_f64(&mut erp, -1.5, 1.5);
            let want = (next_u32(&mut erp) & 1) == 0;
            let (ax, ay) = if want {
                let ang = unif_f64(&mut erp, 0.0, std::f64::consts::TAU);
                let r = unif_f64(&mut erp, 0.0, 0.35).sqrt() * 0.35;
                (bx + r * ang.cos(), by + r * ang.sin())
            } else {
                let mut x = unif_f64(&mut erp, -1.8, 1.8);
                let mut y = unif_f64(&mut erp, -1.8, 1.8);
                while ((x - bx).powi(2) + (y - by).powi(2)).sqrt() <= 0.35 {
                    x = unif_f64(&mut erp, -1.8, 1.8);
                    y = unif_f64(&mut erp, -1.8, 1.8);
                }
                (x, y)
            };
            let near = ((ax - bx).powi(2) + (ay - by).powi(2)).sqrt() <= 0.35;
            p_ok += usize::from(
                (ag_prox.query(&[ax, ay, bx, by], &[], None, None).values[0] >= 0.5) == near,
            );
        }
        prox_acc_sum += p_ok as f64 / 200.0;

        // 4. 5% sparse unsolvable noise control
        let mut ag_sn = RelationAgent::new(RelationConfig::binary(4, 0, 0, seed ^ 0x44));
        let mut ersn = seed ^ 0x405;
        for _ in 0..1200 {
            let x = [
                unif_f64(&mut ersn, -2.0, 2.0),
                unif_f64(&mut ersn, -2.0, 2.0),
                unif_f64(&mut ersn, -2.0, 2.0),
                unif_f64(&mut ersn, -2.0, 2.0),
            ];
            let y = f64::from((next_u32(&mut ersn) % 20) == 0);
            let _ = ag_sn.observe(&x, &[], None, None, Some(&[y]), true);
        }
        noise_concepts += ag_sn.concept_infos().len();
    }
    let rec = 100.0 * sp_tp as f64 / sp_in_n.max(1) as f64;
    let spec = 100.0 * sp_tn as f64 / sp_out_n.max(1) as f64;
    println!(
        "[DEV2 SUMMARY] Sparse4%: recall={rec:.1}% ({sp_tp}/{sp_in_n}) spec={spec:.1}% ({sp_tn}/{sp_out_n}) dist_ok={sp_dist_ok}/6 reloc={sp_reloc_ok}/6 | Band={:.1}% (sq={band_sq}/6) | 2DProx={:.1}% (sq={prox_sq}/6) | SparseNoise_concepts={noise_concepts}",
        100.0 * band_acc_sum / 6.0,
        100.0 * prox_acc_sum / 6.0,
    );
    assert!(rec >= 65.0 && spec >= 95.0);
    assert!(sp_reloc_ok >= 4);
    assert!(band_sq >= 5 && band_acc_sum / 6.0 >= 0.90);
    assert!(prox_sq >= 5 && prox_acc_sum / 6.0 >= 0.85);
    assert_eq!(noise_concepts, 0);
}

#[derive(Clone)]
struct MiniPong {
    bx: f64,
    by: f64,
    bvx: f64,
    bvy: f64,
    py: f64,
    act_dy: [f64; 3],
}

impl MiniPong {
    fn new(seed: u64) -> Self {
        let mut r = seed ^ 0x5000_b011;
        let mut dy = [-0.07, 0.0, 0.07];
        for i in (1..3).rev() {
            let j = (next_u32(&mut r) as usize) % (i + 1);
            dy.swap(i, j);
        }
        let mut p = Self {
            bx: 0.2,
            by: 0.5,
            bvx: 0.045,
            bvy: 0.02,
            py: 0.5,
            act_dy: dy,
        };
        p.serve(&mut r);
        p
    }

    fn serve(&mut self, rng: &mut u64) {
        self.bx = unif_f64(rng, 0.15, 0.45);
        self.by = unif_f64(rng, 0.15, 0.85);
        self.bvx = 0.045;
        let sgn = if (next_u32(rng) & 1) == 0 { 1.0 } else { -1.0 };
        self.bvy = sgn * unif_f64(rng, 0.015, 0.04);
        self.py = unif_f64(rng, 0.2, 0.8);
    }

    fn step(&mut self, act: u16, rng: &mut u64) -> ([f64; 5], u8) {
        self.py = (self.py + self.act_dy[(act as usize) % 3]).clamp(0.12, 0.88);
        let mut tag = 0u8;
        self.bx += self.bvx;
        self.by += self.bvy;
        if self.by <= 0.0 {
            self.by = -self.by;
            self.bvy = self.bvy.abs();
            tag = 1;
        } else if self.by >= 1.0 {
            self.by = 2.0 - self.by;
            self.bvy = -self.bvy.abs();
            tag = 1;
        }
        if self.bx <= 0.0 {
            self.bx = -self.bx;
            self.bvx = self.bvx.abs();
            tag = 1;
        } else if self.bx >= 0.96 {
            if (self.by - self.py).abs() <= 0.14 {
                self.bx = 0.96 - (self.bx - 0.96);
                self.bvx = -self.bvx.abs();
                tag = 2;
            } else {
                self.serve(rng);
                tag = 3;
            }
        }
        ([self.bx, self.by, self.bvx, self.bvy, self.py], tag)
    }
}

#[test]
fn stage11_1_piecewise_contact_dynamics_dev() {
    let (mut mud_out_sq, mut mud_in_sq, mut mud_out_n, mut mud_in_n) = (0.0, 0.0, 0usize, 0usize);
    let (mut mud_ab_out_sq, mut mud_ab_in_sq, mut mud_regs) = (0.0, 0.0, 0usize);
    let (mut wall_free_sq, mut wall_hit_sq, mut wall_free_n, mut wall_hit_n) =
        (0.0, 0.0, 0usize, 0usize);
    let (mut wall_dir_ok, mut wall_ab_dir_ok, mut wall_regs) = (0usize, 0usize, 0usize);
    let (mut pong_hit_left, mut pong_ab_hit_left, mut pong_hit_n) = (0usize, 0usize, 0usize);
    let (mut pong_wall_dir, mut pong_ab_wall_dir, mut pong_wall_n, mut pong_regs) =
        (0usize, 0usize, 0usize, 0usize);
    let mut wn_clean = 0usize;

    for seed in 8520..=8525u64 {
        // 1. Clean Mud Zone (||p - (1.0, 0.5)|| < 1.5, NO outer box wall!)
        let mut wm = ParticleWorld::new(seed, 0, 0);
        wm.mud_zone = Some(([1.0, 0.5], 1.5));
        let mut agm = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed));
        let mut agm_ab = RelationAgent::new(RelationConfig {
            enable_spatial_regimes: false,
            ..RelationConfig::continuous(4, 0, 5, 4, seed)
        });
        let (mut erm, mut prm) = (seed ^ 0x501, seed ^ 0x502);
        let mut pam = None;
        for t in 0..1600usize {
            if t % 40 == 0 {
                let sx = unif_f64(&mut erm, -2.5, 2.5);
                let sy = unif_f64(&mut erm, -2.5, 2.5);
                wm.reset(sx, sy, 0.0, 0.0);
                agm.reset_episode();
                agm_ab.reset_episode();
                pam = None;
            }
            let st = wm.state;
            let a = (next_u32(&mut prm) % 5) as u16;
            let (nxt, _) = wm.step(a, &mut erm);
            let _ = agm.observe(&st, &[], pam, Some(a), Some(&nxt), true);
            let _ = agm_ab.observe(&st, &[], pam, Some(a), Some(&nxt), true);
            pam = Some(a);
        }
        mud_regs += usize::from(agm.spatial_regime_count() >= 1);
        for _ in 0..10 {
            let sx = unif_f64(&mut erm, -2.5, 2.5);
            let sy = unif_f64(&mut erm, -2.5, 2.5);
            wm.reset(sx, sy, 0.0, 0.0);
            let mut p = agm.clone();
            let mut pab = agm_ab.clone();
            p.reset_runtime();
            pab.reset_runtime();
            let mut pa = None;
            for _ in 0..40 {
                let st = wm.state;
                let in_m = wm.in_mud(st[0], st[1]);
                let a = (next_u32(&mut prm) % 5) as u16;
                let pred = p.step_frozen(&st, &[], pa, Some(a));
                let pred_ab = pab.step_frozen(&st, &[], pa, Some(a));
                let (nxt, _) = wm.step(a, &mut erm);
                if in_m {
                    mud_in_sq += sq_err(&pred.values, &nxt);
                    mud_ab_in_sq += sq_err(&pred_ab.values, &nxt);
                    mud_in_n += 1;
                } else {
                    mud_out_sq += sq_err(&pred.values, &nxt);
                    mud_ab_out_sq += sq_err(&pred_ab.values, &nxt);
                    mud_out_n += 1;
                }
                pa = Some(a);
            }
        }

        // 2. Elastic Box Walls [-3, 3]^2 (2000 steps)
        let mut ww = ParticleWorld::new(seed ^ 1, 0, 0);
        ww.box_wall = Some(3.0);
        let mut agw = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 1));
        let mut agw_ab = RelationAgent::new(RelationConfig {
            enable_spatial_regimes: false,
            ..RelationConfig::continuous(4, 0, 5, 4, seed ^ 1)
        });
        let (mut erw, mut prw) = (seed ^ 0x503, seed ^ 0x504);
        let mut paw = None;
        for t in 0..2400usize {
            if t % 40 == 0 {
                let sx = unif_f64(&mut erw, -2.8, 2.8);
                let sy = unif_f64(&mut erw, -2.8, 2.8);
                ww.reset(sx, sy, 0.0, 0.0);
                agw.reset_episode();
                agw_ab.reset_episode();
                paw = None;
            }
            let st = ww.state;
            let a = (next_u32(&mut prw) % 5) as u16;
            let (nxt, _) = ww.step(a, &mut erw);
            let _ = agw.observe(&st, &[], paw, Some(a), Some(&nxt), true);
            let _ = agw_ab.observe(&st, &[], paw, Some(a), Some(&nxt), true);
            paw = Some(a);
        }
        wall_regs += agw.spatial_regime_count();
        for _ in 0..12 {
            let sx = unif_f64(&mut erw, -2.8, 2.8);
            let sy = unif_f64(&mut erw, -2.8, 2.8);
            ww.reset(sx, sy, 0.0, 0.0);
            let mut p = agw.clone();
            let mut pab = agw_ab.clone();
            p.reset_runtime();
            pab.reset_runtime();
            let mut pa = None;
            for _ in 0..40 {
                let st = ww.state;
                let a = (next_u32(&mut prw) % 5) as u16;
                let pred = p.step_frozen(&st, &[], pa, Some(a));
                let pred_ab = pab.step_frozen(&st, &[], pa, Some(a));
                let (nxt, hit) = ww.step(a, &mut erw);
                if hit == 0 {
                    wall_free_sq += sq_err(&pred.values, &nxt);
                    wall_free_n += 1;
                } else {
                    wall_hit_sq += sq_err(&pred.values, &nxt);
                    wall_hit_n += 1;
                    let check_dir = |pv: &[f64]| -> bool {
                        let ok_x = (hit & 1) == 0 || pv[2] * nxt[2] > 0.0;
                        let ok_y = (hit & 2) == 0 || pv[3] * nxt[3] > 0.0;
                        ok_x && ok_y
                    };
                    wall_dir_ok += usize::from(check_dir(&pred.values));
                    wall_ab_dir_ok += usize::from(check_dir(&pred_ab.values));
                }
                pa = Some(a);
            }
        }

        // 3. MiniPong 5D (3600 steps): check wall bounce & paddle-hit velocity reversal!
        let mut mp = MiniPong::new(seed ^ 2);
        let mut agp = RelationAgent::new(RelationConfig::continuous(5, 0, 3, 5, seed ^ 2));
        let mut agp_ab = RelationAgent::new(RelationConfig {
            enable_spatial_regimes: false,
            ..RelationConfig::continuous(5, 0, 3, 5, seed ^ 2)
        });
        let (mut erp, mut prp) = (seed ^ 0x505, seed ^ 0x506);
        let mut pap = None;
        for _ in 0..3600usize {
            let s = [mp.bx, mp.by, mp.bvx, mp.bvy, mp.py];
            let a = (next_u32(&mut prp) % 3) as u16;
            let (nxt, tag) = mp.step(a, &mut erp);
            if tag == 3 {
                agp.reset_episode();
                agp_ab.reset_episode();
                pap = None;
            } else {
                let _ = agp.observe(&s, &[], pap, Some(a), Some(&nxt), true);
                let _ = agp_ab.observe(&s, &[], pap, Some(a), Some(&nxt), true);
                pap = Some(a);
            }
        }
        pong_regs += agp.spatial_regime_count();
        let mut pe = agp.clone();
        let mut pe_ab = agp_ab.clone();
        pe.reset_runtime();
        pe_ab.reset_runtime();
        let mut pae = None;
        for _ in 0..1000usize {
            let s = [mp.bx, mp.by, mp.bvx, mp.bvy, mp.py];
            let a = (next_u32(&mut prp) % 3) as u16;
            let pred = pe.step_frozen(&s, &[], pae, Some(a));
            let pred_ab = pe_ab.step_frozen(&s, &[], pae, Some(a));
            let (nxt, tag) = mp.step(a, &mut erp);
            if tag == 3 {
                pe.reset_runtime();
                pe_ab.reset_runtime();
                pae = None;
                continue;
            }
            if tag == 1 {
                pong_wall_n += 1;
                let ok_m = (s[2] * nxt[2] < 0.0 && pred.values[2] * nxt[2] > 0.0)
                    || (s[3] * nxt[3] < 0.0 && pred.values[3] * nxt[3] > 0.0);
                let ok_a = (s[2] * nxt[2] < 0.0 && pred_ab.values[2] * nxt[2] > 0.0)
                    || (s[3] * nxt[3] < 0.0 && pred_ab.values[3] * nxt[3] > 0.0);
                pong_wall_dir += usize::from(ok_m);
                pong_ab_wall_dir += usize::from(ok_a);
            } else if tag == 2 {
                pong_hit_n += 1;
                pong_hit_left += usize::from(pred.values[2] < 0.0);
                pong_ab_hit_left += usize::from(pred_ab.values[2] < 0.0);
            }
            pae = Some(a);
        }

        // 4. 4D 5-action continuous white noise immunity
        let mut ag_wn = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 3));
        let (mut erwn, mut prwn) = (seed ^ 0x507, seed ^ 0x508);
        let mut pawn = None;
        for _ in 0..600 {
            let x = [
                unif_f64(&mut erwn, -2.0, 2.0),
                unif_f64(&mut erwn, -2.0, 2.0),
                unif_f64(&mut erwn, -2.0, 2.0),
                unif_f64(&mut erwn, -2.0, 2.0),
            ];
            let y = [
                unif_f64(&mut erwn, -2.0, 2.0),
                unif_f64(&mut erwn, -2.0, 2.0),
                unif_f64(&mut erwn, -2.0, 2.0),
                unif_f64(&mut erwn, -2.0, 2.0),
            ];
            let a = (next_u32(&mut prwn) % 5) as u16;
            let _ = ag_wn.observe(&x, &[], pawn, Some(a), Some(&y), true);
            pawn = Some(a);
        }
        wn_clean += usize::from(
            ag_wn.spatial_regime_count() == 0 && ag_wn.latched_slots() == 0 && ag_wn.n_modes() == 1,
        );
        println!(
            "  [dev3 {seed}] mud(reg={},infos={:?}) wall(reg={},infos={:?}) pong(reg={},infos={:?},lat={},rev={}) wn_clean={}",
            agm.spatial_regime_count(),
            agm.spatial_regime_infos(),
            agw.spatial_regime_count(),
            agw.spatial_regime_infos(),
            agp.spatial_regime_count(),
            agp.spatial_regime_infos(),
            agp.latched_slots(),
            agp.stats().revocations,
            ag_wn.spatial_regime_count() == 0 && ag_wn.latched_slots() == 0 && ag_wn.n_modes() == 1,
        );
    }
    println!(
        "[DEV3 SUMMARY]\n  Mud: found={mud_regs}/6 out_RMSE={:.4}(ab={:.4}) in_RMSE={:.4}(ab={:.4})\n  BoxWalls: total_regs={wall_regs} free_RMSE={:.4} hit_RMSE={:.4} dir_flip={wall_dir_ok}/{wall_hit_n} ({:.1}%) vs ab={wall_ab_dir_ok}/{wall_hit_n} ({:.1}%)\n  MiniPong5D: total_regs={pong_regs} wall_flip={pong_wall_dir}/{pong_wall_n} ({:.1}% vs ab {:.1}%) | paddle_hit_left={pong_hit_left}/{pong_hit_n} ({:.1}% vs ab {:.1}%)\n  WN4D5A clean={wn_clean}/6",
        (mud_out_sq / mud_out_n.max(1) as f64).sqrt(),
        (mud_ab_out_sq / mud_out_n.max(1) as f64).sqrt(),
        (mud_in_sq / mud_in_n.max(1) as f64).sqrt(),
        (mud_ab_in_sq / mud_in_n.max(1) as f64).sqrt(),
        (wall_free_sq / wall_free_n.max(1) as f64).sqrt(),
        (wall_hit_sq / wall_hit_n.max(1) as f64).sqrt(),
        100.0 * wall_dir_ok as f64 / wall_hit_n.max(1) as f64,
        100.0 * wall_ab_dir_ok as f64 / wall_hit_n.max(1) as f64,
        100.0 * pong_wall_dir as f64 / pong_wall_n.max(1) as f64,
        100.0 * pong_ab_wall_dir as f64 / pong_wall_n.max(1) as f64,
        100.0 * pong_hit_left as f64 / pong_hit_n.max(1) as f64,
        100.0 * pong_ab_hit_left as f64 / pong_hit_n.max(1) as f64,
    );
    assert_eq!(wn_clean, 6);
}
