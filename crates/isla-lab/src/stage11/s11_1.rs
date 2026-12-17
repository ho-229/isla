//! ISLA v2 Stage 11.1 Confirmatory Suite (`docs/SPEC-STAGE11.1.md`).
//!
//! 24 strictly unseen seeds (`30100..=30123`, disjoint from `20100..=30023` and dev `8500..=8599`)
//! with strict `env_rng` / `policy_rng` / `eval_rng` separation and 100% default
//! `RelationConfig::continuous(...)` / `RelationConfig::binary(...)` on all primary agents.

use isla_core::expr::next_u32;
use isla_core::{GeoPredKind, RelationAgent, RelationConfig, StateInput, StateMode, StateTrigger};
use std::collections::VecDeque;

const SEEDS: std::ops::RangeInclusive<u64> = 30100..=30123;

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

    fn with_box_wall(mut self, lim: f64) -> Self {
        self.box_wall = Some(lim);
        self
    }

    fn with_mud_zone(mut self, center: [f64; 2], radius: f64) -> Self {
        self.mud_zone = Some((center, radius));
        self
    }

    fn clear_failures(&mut self) {
        self.fail_pct = 0;
    }

    fn state(&self) -> [f64; 4] {
        self.state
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

    /// Returns `(next_state, hit_mask)`: 0=free, bit 0=x-wall, bit 1=y-wall, 3=mud.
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

    fn obs(&self) -> [f64; 5] {
        [self.bx, self.by, self.bvx, self.bvy, self.py]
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
        w.clear_failures();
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
            let st = w.state();
            let pos = [st[0], st[1]];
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

fn has_every_assign(ag: &RelationAgent, input: StateInput) -> bool {
    ag.active_state_specs().into_iter().any(|(_, s)| {
        s.trigger == StateTrigger::EveryStep && s.input == input && s.mode == StateMode::Assign
    })
}

fn run_s111_1() -> bool {
    let (mut p1a, mut ab1a, mut sol1a, mut ab_sol1a) = (0usize, 0, 0, 0);
    let (mut p1b, mut ab1b, mut sol1b, mut ab_sol1b) = (0usize, 0, 0, 0);
    let (mut p1c_inv, mut inv_rev_sum, mut inv_kept, mut p1c_fail, mut fail_rev, mut fail_reg) =
        (0usize, 0u64, 0usize, 0usize, 0u64, 0usize);
    let mut misses = Vec::new();

    for seed in SEEDS {
        // S111-1a: Position-only [px, py], delay=0, 800 steps
        let mut w0 = ParticleWorld::new(seed, 0, 0);
        let mut ag0 = RelationAgent::new(RelationConfig::continuous(2, 0, 5, 2, seed));
        let mut ag0_nl = RelationAgent::new(RelationConfig {
            enable_latch: false,
            ..RelationConfig::continuous(2, 0, 5, 2, seed)
        });
        let (mut er0, mut pr0) = (seed ^ 0x1011, seed ^ 0x2011);
        let mut pa0 = None;
        for t in 0..800usize {
            if t % 40 == 0 {
                let sx = unif_f64(&mut er0, -3.0, 3.0);
                let sy = unif_f64(&mut er0, -3.0, 3.0);
                w0.reset(sx, sy, 0.0, 0.0);
                ag0.reset_episode();
                ag0_nl.reset_episode();
                pa0 = None;
            }
            let st = w0.state();
            let pos = [st[0], st[1]];
            let a = (next_u32(&mut pr0) % 5) as u16;
            let (nxt, _) = w0.step(a, &mut er0);
            let _ = ag0.observe(&pos, &[], pa0, Some(a), Some(&[nxt[0], nxt[1]]), true);
            let _ = ag0_nl.observe(&pos, &[], pa0, Some(a), Some(&[nxt[0], nxt[1]]), true);
            pa0 = Some(a);
        }
        let mut ev0 = seed ^ 0x3011;
        let mut ev0_ab = ev0;
        let k0 = eval_pos_mpc(&ag0, &w0, 2, 16, &mut ev0);
        let k0_ab = eval_pos_mpc(&ag0_nl, &w0, 2, 16, &mut ev0_ab);
        sol1a += k0;
        ab_sol1a += k0_ab;
        let ok0 = has_every_assign(&ag0, StateInput::PrevRaw(0))
            && has_every_assign(&ag0, StateInput::PrevRaw(1))
            && ag0.n_modes() == 1
            && ag0.spatial_regime_count() == 0
            && k0 >= 9;
        p1a += usize::from(ok0);
        ab1a += usize::from(k0_ab >= 9);
        if !ok0 {
            misses.push(format!(
                "S111-1a seed={seed}: pr0={} pr1={} modes={} reg={} solved={k0}/16",
                has_every_assign(&ag0, StateInput::PrevRaw(0)),
                has_every_assign(&ag0, StateInput::PrevRaw(1)),
                ag0.n_modes(),
                ag0.spatial_regime_count()
            ));
        }

        // S111-1b: Position-only [px, py], delay=1, 1200 steps
        let mut w1 = ParticleWorld::new(seed ^ 1, 1, 0);
        let mut ag1 = RelationAgent::new(RelationConfig::continuous(2, 0, 5, 2, seed ^ 1));
        let mut ag1_nl = RelationAgent::new(RelationConfig {
            enable_latch: false,
            ..RelationConfig::continuous(2, 0, 5, 2, seed ^ 1)
        });
        let (mut er1, mut pr1) = (seed ^ 0x1012, seed ^ 0x2012);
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
            let st = w1.state();
            let pos = [st[0], st[1]];
            let a = (next_u32(&mut pr1) % 5) as u16;
            let (nxt, _) = w1.step(a, &mut er1);
            let _ = ag1.observe(&pos, &[], pa1, Some(a), Some(&[nxt[0], nxt[1]]), true);
            let _ = ag1_nl.observe(&pos, &[], pa1, Some(a), Some(&[nxt[0], nxt[1]]), true);
            pa1 = Some(a);
        }
        let mut ev1 = seed ^ 0x3012;
        let mut ev1_ab = ev1;
        let k1 = eval_pos_mpc(&ag1, &w1, 2, 16, &mut ev1);
        let k1_ab = eval_pos_mpc(&ag1_nl, &w1, 2, 16, &mut ev1_ab);
        sol1b += k1;
        ab_sol1b += k1_ab;
        let ok1 = has_every_assign(&ag1, StateInput::PrevRaw(0))
            && has_every_assign(&ag1, StateInput::PrevRaw(1))
            && has_every_assign(&ag1, StateInput::PrevAct)
            && ag1.active_state_deps_valid()
            && ag1.n_modes() == 1
            && k1 >= 10;
        p1b += usize::from(ok1);
        ab1b += usize::from(k1_ab >= 10);
        if !ok1 {
            misses.push(format!(
                "S111-1b seed={seed}: pr0={} pr1={} pa={} deps={} modes={} solved={k1}/16",
                has_every_assign(&ag1, StateInput::PrevRaw(0)),
                has_every_assign(&ag1, StateInput::PrevRaw(1)),
                has_every_assign(&ag1, StateInput::PrevAct),
                ag1.active_state_deps_valid(),
                ag1.n_modes()
            ));
        }

        // S111-1c part 1: 4D delay=1 600 -> 180-deg invert -> 480
        let mut wr = ParticleWorld::new(seed ^ 2, 1, 0);
        let mut agr = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 2));
        let (mut err, mut prr) = (seed ^ 0x1013, seed ^ 0x2013);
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
                let st = w.state();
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
        let (mut mses, mut cnts) = ([0.0; 5], [0usize; 5]);
        let (mut evr, mut evpr) = (seed ^ 0x3013, seed ^ 0x4013);
        for _ in 0..10 {
            let mut wt = wr.clone();
            let sx = unif_f64(&mut evr, -2.5, 2.5);
            let sy = unif_f64(&mut evr, -2.5, 2.5);
            wt.reset(sx, sy, 0.0, 0.0);
            let mut p = agr.clone();
            p.reset_runtime();
            let mut par = None;
            for t in 0..30 {
                let st = wt.state();
                let a = (next_u32(&mut evpr) % 5) as u16;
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
            .filter(|&a| cnts[a] == 0 || mses[a] / cnts[a] as f64 >= 1e-2)
            .count();
        inv_rev_sum += rev_d;
        inv_kept += usize::from(kept);
        let ok_inv = rev_d >= 5 && kept && bad == 0;
        p1c_inv += usize::from(ok_inv);
        if !ok_inv {
            misses.push(format!(
                "S111-1c(inv) seed={seed}: rev_d={rev_d} kept={kept} bad={bad}/5"
            ));
        }

        // S111-1c part 2: 4D delay=0 15% silent action failure (600 steps)
        let mut wf = ParticleWorld::new(seed ^ 3, 0, 15);
        let mut agf = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 3));
        let (mut erf, mut prf) = (seed ^ 0x1014, seed ^ 0x2014);
        let mut paf = None;
        for t in 0..600usize {
            if t % 40 == 0 {
                let sx = unif_f64(&mut erf, -3.0, 3.0);
                let sy = unif_f64(&mut erf, -3.0, 3.0);
                wf.reset(sx, sy, 0.0, 0.0);
                agf.reset_episode();
                paf = None;
            }
            let st = wf.state();
            let a = (next_u32(&mut prf) % 5) as u16;
            let (nxt, _) = wf.step(a, &mut erf);
            let _ = agf.observe(&st, &[], paf, Some(a), Some(&nxt), true);
            paf = Some(a);
        }
        let rf = agf.stats().revocations;
        let regf = agf.spatial_regime_count();
        fail_rev += rf;
        fail_reg += regf;
        let ok_fail = rf <= 1 && regf == 0;
        p1c_fail += usize::from(ok_fail);
        if !ok_fail {
            misses.push(format!("S111-1c(fail15) seed={seed}: rev={rf} reg={regf}"));
        }
    }

    let ok = p1a >= 20 && ab1a <= 4 && p1b >= 19 && ab1b <= 2 && p1c_inv >= 22 && p1c_fail >= 22;
    println!(
        "[S111-1] PrevRaw Position-Only Velocity & SurpriseMonitor Healing: {}",
        if ok { "PASS" } else { "FAIL" }
    );
    println!(
        "  1a(d0_pos): {p1a}/24 (need >=20, solved={sol1a}/384) | no_latch={ab1a}/24 (need <=4, solved={ab_sol1a}/384)"
    );
    println!(
        "  1b(d1_pos): {p1b}/24 (need >=19, solved={sol1b}/384) | no_latch={ab1b}/24 (need <=2, solved={ab_sol1b}/384)"
    );
    println!(
        "  1c(heal+fail15): inv={p1c_inv}/24 (need >=22, kept_id={inv_kept}/24, rev_delta_sum={inv_rev_sum}) | fail15={p1c_fail}/24 (need >=22, total_rev={fail_rev}, total_reg={fail_reg})"
    );
    for m in misses {
        println!("  miss: {m}");
    }
    ok
}

fn draw_band(rng: &mut u64, want_in: bool) -> ([f64; 2], bool) {
    let py = unif_f64(rng, 0.12, 0.88);
    let by = if want_in {
        (py + unif_f64(rng, -0.14, 0.14)).clamp(0.0, 1.0)
    } else {
        let mut v = unif_f64(rng, 0.0, 1.0);
        while (v - py).abs() <= 0.14 {
            v = unif_f64(rng, 0.0, 1.0);
        }
        v
    };
    ([by, py], (by - py).abs() <= 0.14)
}

fn draw_prox(rng: &mut u64, want_in: bool) -> ([f64; 4], bool) {
    let bx = unif_f64(rng, -1.5, 1.5);
    let by = unif_f64(rng, -1.5, 1.5);
    let (ax, ay) = if want_in {
        let ang = unif_f64(rng, 0.0, std::f64::consts::TAU);
        let r = unif_f64(rng, 0.0, 1.0).sqrt() * 0.35;
        (bx + r * ang.cos(), by + r * ang.sin())
    } else {
        let mut x = unif_f64(rng, -1.8, 1.8);
        let mut y = unif_f64(rng, -1.8, 1.8);
        while ((x - bx).powi(2) + (y - by).powi(2)).sqrt() <= 0.35 {
            x = unif_f64(rng, -1.8, 1.8);
            y = unif_f64(rng, -1.8, 1.8);
        }
        (x, y)
    };
    let near = ((ax - bx).powi(2) + (ay - by).powi(2)).sqrt() <= 0.35;
    ([ax, ay, bx, by], near)
}

fn run_s111_2() -> bool {
    let (mut p2a, mut sq2a, mut acc2a_sum, mut ord2a_sum) = (0usize, 0usize, 0.0, 0usize);
    let (mut p2b, mut sq2b, mut acc2b_sum, mut ord2b_sum) = (0usize, 0usize, 0.0, 0usize);
    let mut misses = Vec::new();

    for seed in SEEDS {
        // S111-2a: Pong Paddle Alignment Band |by - py| <= 0.14 from raw [by, py]
        let mut ag_a = RelationAgent::new(RelationConfig::binary(2, 0, 0, seed ^ 0x20a));
        let (mut era, mut eva) = (seed ^ 0x21a, seed ^ 0x22a);
        for _ in 0..1200 {
            let want = (next_u32(&mut era) & 1) == 0;
            let (x, hit) = draw_band(&mut era, want);
            let _ = ag_a.observe(&x, &[], None, None, Some(&[f64::from(hit)]), true);
        }
        let is_sq_a = ag_a.active_geo_kind() == Some(GeoPredKind::SubspaceQuad);
        let cid_a = ag_a.active_concept_of_mode(0);
        let (mut tp_a, mut tn_a) = (0usize, 0usize);
        for _ in 0..100 {
            let (xi, _) = draw_band(&mut eva, true);
            tp_a += usize::from(ag_a.query(&xi, &[], None, None).values[0] >= 0.5);
            let (xo, _) = draw_band(&mut eva, false);
            tn_a += usize::from(ag_a.query(&xo, &[], None, None).values[0] < 0.5);
        }
        let bal_a = 0.5 * (tp_a as f64 / 100.0 + tn_a as f64 / 100.0);
        let mut ord_a = 0usize;
        if let Some(cid) = cid_a {
            for _ in 0..100 {
                let (xi, _) = draw_band(&mut eva, true);
                let (xo, _) = draw_band(&mut eva, false);
                if let (Some(di), Some(do_)) = (
                    ag_a.concept_distance(cid, &xi, &[], None),
                    ag_a.concept_distance(cid, &xo, &[], None),
                ) && di < do_
                {
                    ord_a += 1;
                }
            }
        }
        sq2a += usize::from(is_sq_a);
        acc2a_sum += bal_a;
        ord2a_sum += ord_a;
        let ok_a = is_sq_a && bal_a >= 0.90 && ord_a >= 90;
        p2a += usize::from(ok_a);
        if !ok_a {
            misses.push(format!(
                "S111-2a seed={seed}: kind={:?} bal_acc={bal_a:.3} dist_ord={ord_a}/100",
                ag_a.active_geo_kind()
            ));
        }

        // S111-2b: 2-Entity 2D Euclidean Proximity ||p_A - p_B|| <= 0.35 in raw 4D
        let mut ag_b = RelationAgent::new(RelationConfig::binary(4, 0, 0, seed ^ 0x20b));
        let (mut erb, mut evb) = (seed ^ 0x21b, seed ^ 0x22b);
        for _ in 0..1600 {
            let want = (next_u32(&mut erb) & 1) == 0;
            let (x, near) = draw_prox(&mut erb, want);
            let _ = ag_b.observe(&x, &[], None, None, Some(&[f64::from(near)]), true);
        }
        let is_sq_b = ag_b.active_geo_kind() == Some(GeoPredKind::SubspaceQuad);
        let cid_b = ag_b.active_concept_of_mode(0);
        let (mut tp_b, mut tn_b) = (0usize, 0usize);
        for _ in 0..100 {
            let (xi, _) = draw_prox(&mut evb, true);
            tp_b += usize::from(ag_b.query(&xi, &[], None, None).values[0] >= 0.5);
            let (xo, _) = draw_prox(&mut evb, false);
            tn_b += usize::from(ag_b.query(&xo, &[], None, None).values[0] < 0.5);
        }
        let bal_b = 0.5 * (tp_b as f64 / 100.0 + tn_b as f64 / 100.0);
        let mut ord_b = 0usize;
        if let Some(cid) = cid_b {
            for _ in 0..100 {
                let (xi, _) = draw_prox(&mut evb, true);
                let (xo, _) = draw_prox(&mut evb, false);
                if let (Some(di), Some(do_)) = (
                    ag_b.concept_distance(cid, &xi, &[], None),
                    ag_b.concept_distance(cid, &xo, &[], None),
                ) && di < do_
                {
                    ord_b += 1;
                }
            }
        }
        sq2b += usize::from(is_sq_b);
        acc2b_sum += bal_b;
        ord2b_sum += ord_b;
        let ok_b = is_sq_b && bal_b >= 0.88 && ord_b >= 90;
        p2b += usize::from(ok_b);
        if !ok_b {
            misses.push(format!(
                "S111-2b seed={seed}: kind={:?} bal_acc={bal_b:.3} dist_ord={ord_b}/100",
                ag_b.active_geo_kind()
            ));
        }
    }

    let ok = p2a >= 21 && p2b >= 21;
    println!(
        "[S111-2] Unified SubspaceQuad Relational Geometry & distance(): {}",
        if ok { "PASS" } else { "FAIL" }
    );
    println!(
        "  2a(band): {p2a}/24 (need >=21, sq={sq2a}/24, mean_acc={:.1}%, dist_ord={:.1}%)",
        100.0 * acc2a_sum / 24.0,
        100.0 * ord2a_sum as f64 / 2400.0,
    );
    println!(
        "  2b(2d_prox): {p2b}/24 (need >=21, sq={sq2b}/24, mean_acc={:.1}%, dist_ord={:.1}%)",
        100.0 * acc2b_sum / 24.0,
        100.0 * ord2b_sum as f64 / 2400.0,
    );
    for m in misses {
        println!("  miss: {m}");
    }
    ok
}

fn run_s111_3() -> bool {
    let (mut p3a_p1, mut p3a_p2, mut p3b) = (0usize, 0usize, 0usize);
    let (mut rec_sum, mut spec_sum, mut dist_ok, mut pos_rate_sum) = (0.0, 0.0, 0usize, 0usize);
    let (mut reloc_rev_ok, mut noise_c_sum) = (0usize, 0usize);
    let mut misses = Vec::new();

    for seed in SEEDS {
        // S111-3a: Sparse ~4% utility disk ||p - g|| < 0.85 in [-3.8, 3.8]^2 + silent g -> -g
        let (mut er, mut pr, mut ev) = (seed ^ 0x301, seed ^ 0x302, seed ^ 0x303);
        let mut goal = [0.0f64; 2];
        while (goal[0] * goal[0] + goal[1] * goal[1]).sqrt() < 0.90 {
            goal = [unif_f64(&mut er, -1.6, 1.6), unif_f64(&mut er, -1.6, 1.6)];
        }
        let mut w = ParticleWorld::new(seed, 0, 0).with_box_wall(3.8);
        let mut ag = RelationAgent::new(RelationConfig::binary(4, 0, 0, seed ^ 0x3a));
        for t in 0..1800usize {
            if t % 40 == 0 {
                let sx = unif_f64(&mut er, -3.0, 3.0);
                let sy = unif_f64(&mut er, -3.0, 3.0);
                w.reset(sx, sy, 0.0, 0.0);
                ag.reset_episode();
            }
            let a = (next_u32(&mut pr) % 5) as u16;
            let (nxt, _) = w.step(a, &mut er);
            let u =
                f64::from(((nxt[0] - goal[0]).powi(2) + (nxt[1] - goal[1]).powi(2)).sqrt() < 0.85);
            pos_rate_sum += usize::from(u >= 0.5);
            let _ = ag.observe(&nxt, &[], None, None, Some(&[u]), true);
        }
        let cid = ag.active_concept_of_mode(0);
        let d_ok = cid.is_some_and(|c| {
            matches!(
                (
                    ag.concept_distance(c, &[goal[0], goal[1], 0.0, 0.0], &[], None),
                    ag.concept_distance(c, &[-goal[0], -goal[1], 0.0, 0.0], &[], None),
                ),
                (Some(di), Some(do_)) if di < do_
            )
        });
        let (mut tp, mut tn) = (0usize, 0usize);
        for _ in 0..100 {
            let ang = unif_f64(&mut ev, 0.0, std::f64::consts::TAU);
            let r = unif_f64(&mut ev, 0.0, 1.0).sqrt() * 0.84;
            let px = goal[0] + r * ang.cos();
            let py = goal[1] + r * ang.sin();
            tp += usize::from(ag.query(&[px, py, 0.0, 0.0], &[], None, None).values[0] >= 0.5);
        }
        for _ in 0..100 {
            let mut px = unif_f64(&mut ev, -3.4, 3.4);
            let mut py = unif_f64(&mut ev, -3.4, 3.4);
            while ((px - goal[0]).powi(2) + (py - goal[1]).powi(2)).sqrt() < 0.85 {
                px = unif_f64(&mut ev, -3.4, 3.4);
                py = unif_f64(&mut ev, -3.4, 3.4);
            }
            tn += usize::from(ag.query(&[px, py, 0.0, 0.0], &[], None, None).values[0] < 0.5);
        }
        let rec = tp as f64 / 100.0;
        let spec = tn as f64 / 100.0;
        rec_sum += rec;
        spec_sum += spec;
        dist_ok += usize::from(d_ok);
        let ok_p1 = cid.is_some() && rec >= 0.70 && spec >= 0.95 && d_ok;
        p3a_p1 += usize::from(ok_p1);
        if !ok_p1 {
            misses.push(format!(
                "S111-3a(P1) seed={seed}: cid={cid:?} rec={rec:.2} spec={spec:.2} d_ok={d_ok} goal=({:.2},{:.2})",
                goal[0], goal[1]
            ));
        }

        // Phase 2: silent relocation g -> -g (2,000 steps, zero manual reset)
        let rev_p1 = ag.stats().revocations;
        let new_goal = [-goal[0], -goal[1]];
        for t in 0..2000usize {
            if t % 40 == 0 {
                let sx = unif_f64(&mut er, -3.0, 3.0);
                let sy = unif_f64(&mut er, -3.0, 3.0);
                w.reset(sx, sy, 0.0, 0.0);
                ag.reset_episode();
            }
            let a = (next_u32(&mut pr) % 5) as u16;
            let (nxt, _) = w.step(a, &mut er);
            let u = f64::from(
                ((nxt[0] - new_goal[0]).powi(2) + (nxt[1] - new_goal[1]).powi(2)).sqrt() < 0.85,
            );
            let _ = ag.observe(&nxt, &[], None, None, Some(&[u]), true);
        }
        let rev_d = ag.stats().revocations.saturating_sub(rev_p1);
        let p_new = ag
            .query(&[new_goal[0], new_goal[1], 0.0, 0.0], &[], None, None)
            .values[0];
        let p_old = ag
            .query(&[goal[0], goal[1], 0.0, 0.0], &[], None, None)
            .values[0];
        reloc_rev_ok += usize::from(rev_d >= 1);
        let ok_p2 = rev_d >= 1 && p_new >= 0.50 && p_old < 0.50;
        p3a_p2 += usize::from(ok_p2);
        if !ok_p2 {
            misses.push(format!(
                "S111-3a(P2) seed={seed}: rev_d={rev_d} p_new={p_new:.3} p_old={p_old:.3}"
            ));
        }

        // S111-3b: 5% sparse unsolvable noise control (1,200 steps, 4D continuous)
        let mut ag_n = RelationAgent::new(RelationConfig::binary(4, 0, 0, seed ^ 0x3b));
        let mut ern = seed ^ 0x304;
        for _ in 0..1200 {
            let x = [
                unif_f64(&mut ern, -2.0, 2.0),
                unif_f64(&mut ern, -2.0, 2.0),
                unif_f64(&mut ern, -2.0, 2.0),
                unif_f64(&mut ern, -2.0, 2.0),
            ];
            let y = f64::from((next_u32(&mut ern) % 20) == 0);
            let _ = ag_n.observe(&x, &[], None, None, Some(&[y]), true);
        }
        let nc = ag_n.concept_infos().len();
        noise_c_sum += nc;
        let ok_n = nc == 0 && ag_n.active_concept_of_mode(0).is_none();
        p3b += usize::from(ok_n);
        if !ok_n {
            misses.push(format!("S111-3b seed={seed}: concepts={nc}"));
        }
    }

    let ok = p3a_p1 >= 19 && p3a_p2 >= 18 && p3b >= 23;
    println!(
        "[S111-3] Sparse Utility Discovery, distance(), Silent Relocation & 5% Noise: {}",
        if ok { "PASS" } else { "FAIL" }
    );
    println!(
        "  3a_P1(sparse {:.2}%): {p3a_p1}/24 (need >=19, mean_rec={:.1}%, mean_spec={:.1}%, dist_ok={dist_ok}/24)",
        100.0 * pos_rate_sum as f64 / (24.0 * 1800.0),
        100.0 * rec_sum / 24.0,
        100.0 * spec_sum / 24.0,
    );
    println!("  3a_P2(reloc g->-g): {p3a_p2}/24 (need >=18, rev_d>=1={reloc_rev_ok}/24)");
    println!("  3b(5%_sparse_noise): {p3b}/24 (need >=23, total_concepts={noise_c_sum})");
    for m in misses {
        println!("  miss: {m}");
    }
    ok
}

fn run_s111_4() -> bool {
    let (mut w_reg_ok, mut w_regs_sum) = (0usize, 0usize);
    let (mut w_dir, mut w_ab_dir, mut w_hit_n) = (0usize, 0usize, 0usize);
    let (mut w_hit_sq, mut w_ab_hit_sq, mut w_free_sq, mut w_ab_free_sq, mut w_free_n) =
        (0.0, 0.0, 0.0, 0.0, 0usize);

    let (mut p_reg_ok, mut p_regs_sum) = (0usize, 0usize);
    let (mut p_wflip, mut p_ab_wflip, mut p_wn) = (0usize, 0usize, 0usize);
    let (mut p_hleft, mut p_ab_hleft, mut p_hn) = (0usize, 0usize, 0usize);

    let (mut m_reg_ok, mut m_regs_sum) = (0usize, 0usize);
    let (mut m_in_sq, mut m_ab_in_sq, mut m_in_n) = (0.0, 0.0, 0usize);
    let (mut m_out_sq, mut m_ab_out_sq, mut m_out_n) = (0.0, 0.0, 0usize);

    let mut wn_ok = 0usize;
    let mut misses = Vec::new();

    for seed in SEEDS {
        // S111-4a: Elastic Box Walls [-3, 3]^2 (3,200 steps)
        let mut ww = ParticleWorld::new(seed ^ 0x4a, 0, 0).with_box_wall(3.0);
        let mut agw = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 0x4a));
        let mut agw_ab = RelationAgent::new(RelationConfig {
            enable_spatial_regimes: false,
            ..RelationConfig::continuous(4, 0, 5, 4, seed ^ 0x4a)
        });
        let (mut erw, mut prw, mut evw, mut evpw) =
            (seed ^ 0x401, seed ^ 0x402, seed ^ 0x403, seed ^ 0x404);
        let mut paw = None;
        for t in 0..3200usize {
            if t % 40 == 0 {
                let sx = unif_f64(&mut erw, -2.8, 2.8);
                let sy = unif_f64(&mut erw, -2.8, 2.8);
                ww.reset(sx, sy, 0.0, 0.0);
                agw.reset_episode();
                agw_ab.reset_episode();
                paw = None;
            }
            let st = ww.state();
            let a = (next_u32(&mut prw) % 5) as u16;
            let (nxt, _) = ww.step(a, &mut erw);
            let _ = agw.observe(&st, &[], paw, Some(a), Some(&nxt), true);
            let _ = agw_ab.observe(&st, &[], paw, Some(a), Some(&nxt), true);
            paw = Some(a);
        }
        let wr = agw.spatial_regime_count();
        w_reg_ok += usize::from(wr >= 1);
        w_regs_sum += wr;
        if wr == 0 {
            misses.push(format!("S111-4a(BoxWalls) seed={seed}: regs=0"));
        }
        for _ in 0..16 {
            let sx = unif_f64(&mut evw, -2.8, 2.8);
            let sy = unif_f64(&mut evw, -2.8, 2.8);
            ww.reset(sx, sy, 0.0, 0.0);
            let mut p = agw.clone();
            let mut pab = agw_ab.clone();
            p.reset_runtime();
            pab.reset_runtime();
            let mut pa = None;
            for _ in 0..40 {
                let st = ww.state();
                let a = (next_u32(&mut evpw) % 5) as u16;
                let pred = p.step_frozen(&st, &[], pa, Some(a));
                let pred_ab = pab.step_frozen(&st, &[], pa, Some(a));
                let (nxt, hit) = ww.step(a, &mut evw);
                if hit == 0 {
                    w_free_sq += sq_err(&pred.values, &nxt);
                    w_ab_free_sq += sq_err(&pred_ab.values, &nxt);
                    w_free_n += 1;
                } else {
                    w_hit_sq += sq_err(&pred.values, &nxt);
                    w_ab_hit_sq += sq_err(&pred_ab.values, &nxt);
                    w_hit_n += 1;
                    let check_dir = |pv: &[f64]| -> bool {
                        let ok_x = (hit & 1) == 0 || pv[2] * nxt[2] > 0.0;
                        let ok_y = (hit & 2) == 0 || pv[3] * nxt[3] > 0.0;
                        ok_x && ok_y
                    };
                    w_dir += usize::from(check_dir(&pred.values));
                    w_ab_dir += usize::from(check_dir(&pred_ab.values));
                }
                pa = Some(a);
            }
        }

        // S111-4b: 5D MiniPong (4,000 steps)
        let mut mp = MiniPong::new(seed ^ 0x4b);
        let mut agp = RelationAgent::new(RelationConfig::continuous(5, 0, 3, 5, seed ^ 0x4b));
        let mut agp_ab = RelationAgent::new(RelationConfig {
            enable_spatial_regimes: false,
            ..RelationConfig::continuous(5, 0, 3, 5, seed ^ 0x4b)
        });
        let (mut erp, mut prp, mut evp, mut evpp) =
            (seed ^ 0x411, seed ^ 0x412, seed ^ 0x413, seed ^ 0x414);
        let mut pap = None;
        for _ in 0..4000usize {
            let s = mp.obs();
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
        let pr_cnt = agp.spatial_regime_count();
        p_reg_ok += usize::from(pr_cnt >= 1);
        p_regs_sum += pr_cnt;
        if pr_cnt == 0 {
            misses.push(format!("S111-4b(MiniPong5D) seed={seed}: regs=0"));
        }
        let mut mp_ev = MiniPong::new(seed ^ 0x4b);
        mp_ev.serve(&mut evp);
        let mut pe = agp.clone();
        let mut pe_ab = agp_ab.clone();
        pe.reset_runtime();
        pe_ab.reset_runtime();
        let mut pae = None;
        for _ in 0..1200usize {
            let s = mp_ev.obs();
            let a = (next_u32(&mut evpp) % 3) as u16;
            let pred = pe.step_frozen(&s, &[], pae, Some(a));
            let pred_ab = pe_ab.step_frozen(&s, &[], pae, Some(a));
            let (nxt, tag) = mp_ev.step(a, &mut evp);
            if tag == 3 {
                pe.reset_runtime();
                pe_ab.reset_runtime();
                pae = None;
                continue;
            }
            if tag == 1 {
                p_wn += 1;
                let ok_m = (s[2] * nxt[2] < 0.0 && pred.values[2] * nxt[2] > 0.0)
                    || (s[3] * nxt[3] < 0.0 && pred.values[3] * nxt[3] > 0.0);
                let ok_a = (s[2] * nxt[2] < 0.0 && pred_ab.values[2] * nxt[2] > 0.0)
                    || (s[3] * nxt[3] < 0.0 && pred_ab.values[3] * nxt[3] > 0.0);
                p_wflip += usize::from(ok_m);
                p_ab_wflip += usize::from(ok_a);
            } else if tag == 2 {
                p_hn += 1;
                p_hleft += usize::from(pred.values[2] < 0.0);
                p_ab_hleft += usize::from(pred_ab.values[2] < 0.0);
            }
            pae = Some(a);
        }

        // S111-4c: Localized Mud Patch ||p - (1.0, 0.5)|| < 1.5 (2,400 steps)
        let mut wm = ParticleWorld::new(seed ^ 0x4c, 0, 0).with_mud_zone([1.0, 0.5], 1.5);
        let mut agm = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 0x4c));
        let mut agm_ab = RelationAgent::new(RelationConfig {
            enable_spatial_regimes: false,
            ..RelationConfig::continuous(4, 0, 5, 4, seed ^ 0x4c)
        });
        let (mut erm, mut prm, mut evm, mut evpm) =
            (seed ^ 0x421, seed ^ 0x422, seed ^ 0x423, seed ^ 0x424);
        let mut pam = None;
        for t in 0..2400usize {
            if t % 40 == 0 {
                let sx = unif_f64(&mut erm, -2.5, 2.5);
                let sy = unif_f64(&mut erm, -2.5, 2.5);
                wm.reset(sx, sy, 0.0, 0.0);
                agm.reset_episode();
                agm_ab.reset_episode();
                pam = None;
            }
            let st = wm.state();
            let a = (next_u32(&mut prm) % 5) as u16;
            let (nxt, _) = wm.step(a, &mut erm);
            let _ = agm.observe(&st, &[], pam, Some(a), Some(&nxt), true);
            let _ = agm_ab.observe(&st, &[], pam, Some(a), Some(&nxt), true);
            pam = Some(a);
        }
        let mr = agm.spatial_regime_count();
        m_reg_ok += usize::from(mr >= 1);
        m_regs_sum += mr;
        if mr == 0 {
            misses.push(format!("S111-4c(Mud) seed={seed}: regs=0"));
        }
        for _ in 0..12 {
            let sx = unif_f64(&mut evm, -2.5, 2.5);
            let sy = unif_f64(&mut evm, -2.5, 2.5);
            wm.reset(sx, sy, 0.0, 0.0);
            let mut p = agm.clone();
            let mut pab = agm_ab.clone();
            p.reset_runtime();
            pab.reset_runtime();
            let mut pa = None;
            for _ in 0..40 {
                let st = wm.state();
                let in_m = wm.in_mud(st[0], st[1]);
                let a = (next_u32(&mut evpm) % 5) as u16;
                let pred = p.step_frozen(&st, &[], pa, Some(a));
                let pred_ab = pab.step_frozen(&st, &[], pa, Some(a));
                let (nxt, _) = wm.step(a, &mut evm);
                if in_m {
                    m_in_sq += sq_err(&pred.values, &nxt);
                    m_ab_in_sq += sq_err(&pred_ab.values, &nxt);
                    m_in_n += 1;
                } else {
                    m_out_sq += sq_err(&pred.values, &nxt);
                    m_ab_out_sq += sq_err(&pred_ab.values, &nxt);
                    m_out_n += 1;
                }
                pa = Some(a);
            }
        }

        // S111-4d: 4D 5-Action Continuous White-Noise Immunity (600 steps)
        let mut ag_wn = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 0x4d));
        let (mut erwn, mut prwn) = (seed ^ 0x431, seed ^ 0x432);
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
        let clean =
            ag_wn.spatial_regime_count() == 0 && ag_wn.latched_slots() == 0 && ag_wn.n_modes() == 1;
        wn_ok += usize::from(clean);
        if !clean {
            misses.push(format!(
                "S111-4d(WN) seed={seed}: reg={} lat={} modes={}",
                ag_wn.spatial_regime_count(),
                ag_wn.latched_slots(),
                ag_wn.n_modes()
            ));
        }
    }

    let w_dir_rate = w_dir as f64 / w_hit_n.max(1) as f64;
    let w_ab_dir_rate = w_ab_dir as f64 / w_hit_n.max(1) as f64;
    let w_hit_rmse = (w_hit_sq / w_hit_n.max(1) as f64).sqrt();
    let w_ab_hit_rmse = (w_ab_hit_sq / w_hit_n.max(1) as f64).sqrt();
    let w_free_rmse = (w_free_sq / w_free_n.max(1) as f64).sqrt();
    let w_ab_free_rmse = (w_ab_free_sq / w_free_n.max(1) as f64).sqrt();
    let ok_4a = w_reg_ok >= 20
        && w_dir_rate >= 0.35
        && w_dir_rate >= 3.0 * w_ab_dir_rate
        && w_hit_rmse < 0.90 * w_ab_hit_rmse
        && w_free_rmse <= 1.05 * w_ab_free_rmse;

    let p_wf_rate = p_wflip as f64 / p_wn.max(1) as f64;
    let p_ab_wf_rate = p_ab_wflip as f64 / p_wn.max(1) as f64;
    let p_hl_rate = p_hleft as f64 / p_hn.max(1) as f64;
    let p_ab_hl_rate = p_ab_hleft as f64 / p_hn.max(1) as f64;
    let ok_4b = p_reg_ok >= 20
        && p_wf_rate >= 0.25
        && p_ab_wf_rate <= 0.02
        && p_hl_rate >= 0.30
        && p_ab_hl_rate <= 0.02;

    let m_in_rmse = (m_in_sq / m_in_n.max(1) as f64).sqrt();
    let m_ab_in_rmse = (m_ab_in_sq / m_in_n.max(1) as f64).sqrt();
    let m_out_rmse = (m_out_sq / m_out_n.max(1) as f64).sqrt();
    let m_ab_out_rmse = (m_ab_out_sq / m_out_n.max(1) as f64).sqrt();
    let ok_4c = m_reg_ok >= 20 && m_in_rmse < m_ab_in_rmse && m_out_rmse < m_ab_out_rmse;

    let ok_4d = wn_ok >= 23;
    let ok = ok_4a && ok_4b && ok_4c && ok_4d;

    println!(
        "[S111-4] Residual-Driven Piecewise Dynamics & Negative Controls: {}",
        if ok { "PASS" } else { "FAIL" }
    );
    println!(
        "  4a(BoxWalls): {} | reg>=1={w_reg_ok}/24 (need >=20, total_regs={w_regs_sum}) | dir_flip={w_dir}/{w_hit_n} ({:.1}% vs ab {:.1}%) | hit_RMSE={w_hit_rmse:.4} (ab {w_ab_hit_rmse:.4}) | free_RMSE={w_free_rmse:.4} (ab {w_ab_free_rmse:.4})",
        if ok_4a { "PASS" } else { "FAIL" },
        100.0 * w_dir_rate,
        100.0 * w_ab_dir_rate,
    );
    println!(
        "  4b(MiniPong5D): {} | reg>=1={p_reg_ok}/24 (need >=20, total_regs={p_regs_sum}) | wall_flip={p_wflip}/{p_wn} ({:.1}% vs ab {:.1}%) | paddle_hit_left={p_hleft}/{p_hn} ({:.1}% vs ab {:.1}%)",
        if ok_4b { "PASS" } else { "FAIL" },
        100.0 * p_wf_rate,
        100.0 * p_ab_wf_rate,
        100.0 * p_hl_rate,
        100.0 * p_ab_hl_rate,
    );
    println!(
        "  4c(Mud): {} | reg>=1={m_reg_ok}/24 (need >=20, total_regs={m_regs_sum}) | in_RMSE={m_in_rmse:.4} (ab {m_ab_in_rmse:.4}) | out_RMSE={m_out_rmse:.4} (ab {m_ab_out_rmse:.4})",
        if ok_4c { "PASS" } else { "FAIL" },
    );
    println!(
        "  4d(WN4D5A): {} | clean={wn_ok}/24 (need >=23)",
        if ok_4d { "PASS" } else { "FAIL" }
    );
    for m in misses {
        println!("  miss: {m}");
    }
    ok
}

pub fn run_stage11_1() -> bool {
    println!("=== ISLA v2 Stage 11.1 Confirmatory Suite (24 unseen seeds 30100..=30123) ===");
    let s1 = run_s111_1();
    let s2 = run_s111_2();
    let s3 = run_s111_3();
    let s4 = run_s111_4();
    let all = s1 && s2 && s3 && s4;
    let passed = [s1, s2, s3, s4].into_iter().filter(|&b| b).count();
    println!(
        "=== Stage 11.1 Summary: {} ({passed}/4) ===",
        if all { "ALL PASS" } else { "FAIL" }
    );
    all
}
