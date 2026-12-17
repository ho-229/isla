//! Stage 11.0 confirmatory suite on 24 strictly unseen seeds (`30000..=30023`).
//!
//! Evaluates `docs/SPEC-STAGE11.0.md` verbatim against frozen core commit `4b8ab26`:
//! - `S110-1`: 0 / 1 / 2-step hidden action delay discovery (`PrevAct`, `PrevAct -> PrevState`),
//!   frozen MPC closed-loop control, and paired single-factor ablations under 100% default
//!   `RelationConfig::continuous(...)`;
//! - `S110-2`: Stochastic 15% silent action execution failure resilience (`delay = 0` & `delay = 1`);
//! - `S110-3`: Mid-stream 180-degree thrust inversion recovery & `PrevAct` `HypId` preservation;
//! - `S110-4`: Hidden multiplicative polarity mode switch (`q ^= p_t`) in 4D 5-action physics;
//! - `S110-5`: `live_err_norm` scale-shift fix (`[-8, 8]` -> `[-2, 2]`) & 4D 5-action continuous
//!   white-noise immunity.

use isla_core::expr::next_u32;
use isla_core::{RelationAgent, RelationConfig, StateInput, StateMode, StateTrigger};
use std::collections::VecDeque;

const N_SEEDS: usize = 24;
const SEED_BASE: u64 = 30_000;
const EVAL_TASKS: usize = 16;

fn unif_f64(rng: &mut u64, lo: f64, hi: f64) -> f64 {
    let u = f64::from(next_u32(rng)) / f64::from(u32::MAX);
    lo + u * (hi - lo)
}

/// 2D continuous inertial particle with random thrust rotation, anonymous permuted action
/// indices, configurable hidden action delay (`0`, `1`, `2`), stochastic failure, and polarity.
struct ParticleWorld {
    drag: f64,
    thrusts: [[f64; 2]; 5],
    delay: usize,
    fail_pct: u32,
    state: [f64; 4],
    queue: VecDeque<u16>,
    polarity: f64,
}

impl ParticleWorld {
    fn new(seed: u64, delay: usize, fail_pct: u32) -> Self {
        let mut r = seed ^ 0x1100_a11ce;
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
            polarity: 1.0,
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

    fn step(&mut self, act: u16, env_rng: &mut u64) -> [f64; 4] {
        self.queue.push_back(act);
        let eff_act = if self.queue.len() > self.delay {
            self.queue.pop_front()
        } else {
            None
        };
        let failed = self.fail_pct > 0 && (next_u32(env_rng) % 100) < self.fail_pct;
        let u = if failed {
            [0.0, 0.0]
        } else if let Some(a) = eff_act {
            let raw = self.thrusts[(a as usize) % 5];
            [raw[0] * self.polarity, raw[1] * self.polarity]
        } else {
            [0.0, 0.0]
        };
        let vx = self.drag * self.state[2] + u[0];
        let vy = self.drag * self.state[3] + u[1];
        let px = self.state[0] + vx;
        let py = self.state[1] + vy;
        self.state = [px, py, vx, vy];
        self.state
    }
}

fn build_input(st: &[f64; 4], prev_act: Option<u16>, extra_onehot_prev: bool) -> Vec<f64> {
    let mut inp = Vec::with_capacity(if extra_onehot_prev { 9 } else { 4 });
    inp.extend_from_slice(st);
    if extra_onehot_prev {
        for k in 0..5u16 {
            inp.push(f64::from(prev_act == Some(k)));
        }
    }
    inp
}

/// Strictly read-only / frozen finite-horizon MPC planner using `RelationAgent::step_frozen`.
fn plan_action_mpc(
    ag: &RelationAgent,
    state: &[f64; 4],
    disc: &[u8],
    prev_act: Option<u16>,
    goal: [f64; 2],
    horizon: usize,
    extra_onehot_prev: bool,
) -> u16 {
    fn rec(
        ag: &RelationAgent,
        st: &[f64; 4],
        disc: &[u8],
        prev_act: Option<u16>,
        goal: [f64; 2],
        depth_left: usize,
        extra_onehot_prev: bool,
    ) -> (f64, u16) {
        let mut best_cost = f64::INFINITY;
        let mut best_act = 0u16;
        let inp = build_input(st, prev_act, extra_onehot_prev);
        for a in 0..5u16 {
            let mut branch = ag.clone();
            let pred = branch.step_frozen(&inp, disc, prev_act, Some(a));
            if pred.values.len() < 4 || pred.values.iter().any(|v| !v.is_finite()) {
                continue;
            }
            let nxt = [
                pred.values[0],
                pred.values[1],
                pred.values[2],
                pred.values[3],
            ];
            let dx = nxt[0] - goal[0];
            let dy = nxt[1] - goal[1];
            let dist2 = dx * dx + dy * dy;
            let vel2 = nxt[2] * nxt[2] + nxt[3] * nxt[3];
            let cost = if depth_left <= 1 {
                dist2 + 0.6 * vel2
            } else {
                let (sub, _) = rec(
                    &branch,
                    &nxt,
                    disc,
                    Some(a),
                    goal,
                    depth_left - 1,
                    extra_onehot_prev,
                );
                0.15 * dist2 + sub
            };
            if cost < best_cost {
                best_cost = cost;
                best_act = a;
            }
        }
        (best_cost, best_act)
    }
    rec(ag, state, disc, prev_act, goal, horizon, extra_onehot_prev).1
}

/// Evaluate frozen closed-loop navigation on `n_tasks` unseen `(start, goal)` pairs.
fn eval_closed_loop(
    ag: &RelationAgent,
    world_template: &ParticleWorld,
    horizon: usize,
    n_tasks: usize,
    extra_onehot_prev: bool,
    eval_rng: &mut u64,
) -> usize {
    let mut solved = 0usize;
    for _ in 0..n_tasks {
        let mut w = ParticleWorld {
            drag: world_template.drag,
            thrusts: world_template.thrusts,
            delay: world_template.delay,
            fail_pct: 0,
            state: [0.0; 4],
            queue: VecDeque::new(),
            polarity: world_template.polarity,
        };
        let sx = unif_f64(eval_rng, -2.5, 2.5);
        let sy = unif_f64(eval_rng, -2.5, 2.5);
        let ang = unif_f64(eval_rng, 0.0, std::f64::consts::TAU);
        let dist = unif_f64(eval_rng, 2.0, 3.5);
        let goal = [sx + dist * ang.cos(), sy + dist * ang.sin()];
        w.reset(sx, sy, 0.0, 0.0);

        let mut p = ag.clone();
        p.reset_runtime();
        let mut prev_act: Option<u16> = None;
        let mut settled = 0usize;
        for _ in 0..32usize {
            let st = w.state;
            let a = plan_action_mpc(&p, &st, &[], prev_act, goal, horizon, extra_onehot_prev);
            let inp = build_input(&st, prev_act, extra_onehot_prev);
            let _ = p.step_frozen(&inp, &[], prev_act, Some(a));
            let nxt = w.step(a, eval_rng);
            prev_act = Some(a);
            let d = ((nxt[0] - goal[0]).powi(2) + (nxt[1] - goal[1]).powi(2)).sqrt();
            let v = (nxt[2].powi(2) + nxt[3].powi(2)).sqrt();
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

fn train_random_dynamics(
    ag: &mut RelationAgent,
    world: &mut ParticleWorld,
    steps: usize,
    extra_onehot_prev: bool,
    env_rng: &mut u64,
    policy_rng: &mut u64,
) {
    let mut prev_act: Option<u16> = None;
    for t in 0..steps {
        if t % 40 == 0 {
            let sx = unif_f64(env_rng, -3.0, 3.0);
            let sy = unif_f64(env_rng, -3.0, 3.0);
            world.reset(sx, sy, 0.0, 0.0);
            ag.reset_episode();
            prev_act = None;
        }
        let st = world.state;
        let a = (next_u32(policy_rng) % 5) as u16;
        let nxt = world.step(a, env_rng);
        let inp = build_input(&st, prev_act, extra_onehot_prev);
        let _ = ag.observe(&inp, &[], prev_act, Some(a), Some(&nxt), true);
        prev_act = Some(a);
    }
}

fn has_prev_act_assign(ag: &RelationAgent) -> bool {
    ag.active_state_specs().iter().any(|(_, sp)| {
        sp.trigger == StateTrigger::EveryStep
            && sp.input == StateInput::PrevAct
            && sp.mode == StateMode::Assign
    })
}

fn has_prev_act_chain(ag: &RelationAgent) -> bool {
    let specs = ag.active_state_specs();
    specs.iter().any(|(_, sp)| {
        sp.trigger == StateTrigger::EveryStep
            && sp.mode == StateMode::Assign
            && matches!(sp.input, StateInput::PrevState(pid) if specs.iter().any(|(id, psp)| {
                *id == pid
                    && psp.trigger == StateTrigger::EveryStep
                    && psp.input == StateInput::PrevAct
                    && psp.mode == StateMode::Assign
            }))
    })
}

fn run_s110_1() -> bool {
    let (mut p_1a, mut p_1b, mut p_1b_nl, mut p_1c, mut p_1c_nc, mut p_1c_nl) =
        (0usize, 0, 0, 0, 0, 0);
    let (mut s_1a, mut s_1b, mut s_1b_nl, mut s_1b_ora) = (0usize, 0, 0, 0);
    let (mut s_1c, mut s_1c_nc, mut s_1c_nl) = (0usize, 0, 0);
    let (mut lat_1a_sum, mut prev_1b_sum, mut chain_1c_sum) = (0usize, 0, 0);
    let mut misses: Vec<String> = Vec::new();

    for idx in 0..N_SEEDS {
        let seed = SEED_BASE + idx as u64;

        // S110-1a: delay = 0 (480 steps, H = 1), 100% default RelationConfig::continuous
        let mut w0 = ParticleWorld::new(seed, 0, 0);
        let mut ag0 = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed));
        let (mut er0, mut pr0, mut ev0) = (seed ^ 0x101, seed ^ 0x201, seed ^ 0x301);
        train_random_dynamics(&mut ag0, &mut w0, 480, false, &mut er0, &mut pr0);
        let k0 = eval_closed_loop(&ag0, &w0, 1, EVAL_TASKS, false, &mut ev0);
        let ok_1a = k0 >= 10 && ag0.latched_slots() == 0 && ag0.n_modes() == 1;
        p_1a += usize::from(ok_1a);
        s_1a += k0;
        lat_1a_sum += ag0.latched_slots();
        if !ok_1a {
            misses.push(format!(
                "S110-1a seed={seed}: solved={k0}/16 lat={} modes={}",
                ag0.latched_slots(),
                ag0.n_modes()
            ));
        }

        // S110-1b: delay = 1 (600 steps, H = 2) vs paired enable_latch=false & 9D one-hot oracle
        let mut w1 = ParticleWorld::new(seed ^ 1, 1, 0);
        let mut ag1 = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 1));
        let (mut er1, mut pr1, mut ev1) = (seed ^ 0x102, seed ^ 0x202, seed ^ 0x302);
        train_random_dynamics(&mut ag1, &mut w1, 600, false, &mut er1, &mut pr1);
        let k1 = eval_closed_loop(&ag1, &w1, 2, EVAL_TASKS, false, &mut ev1);
        let has_pa = has_prev_act_assign(&ag1);
        let ok_1b = has_pa && ag1.n_modes() == 1 && k1 >= 10;
        p_1b += usize::from(ok_1b);
        s_1b += k1;
        prev_1b_sum += usize::from(has_pa);
        if !ok_1b {
            misses.push(format!(
                "S110-1b seed={seed}: solved={k1}/16 prev={has_pa} lat={} modes={}",
                ag1.latched_slots(),
                ag1.n_modes()
            ));
        }

        let mut w1n = ParticleWorld::new(seed ^ 1, 1, 0);
        let mut ag1_nl = RelationAgent::new(RelationConfig {
            enable_latch: false,
            ..RelationConfig::continuous(4, 0, 5, 4, seed ^ 1)
        });
        let (mut er1n, mut pr1n, mut ev1n) = (seed ^ 0x102, seed ^ 0x202, seed ^ 0x302);
        train_random_dynamics(&mut ag1_nl, &mut w1n, 600, false, &mut er1n, &mut pr1n);
        let k1n = eval_closed_loop(&ag1_nl, &w1n, 2, EVAL_TASKS, false, &mut ev1n);
        p_1b_nl += usize::from(k1n >= 10);
        s_1b_nl += k1n;

        let mut w1o = ParticleWorld::new(seed ^ 1, 1, 0);
        let mut ag1_o = RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_latch: false,
            ..RelationConfig::continuous(9, 0, 5, 4, seed ^ 1)
        });
        let (mut er1o, mut pr1o, mut ev1o) = (seed ^ 0x102, seed ^ 0x202, seed ^ 0x302);
        train_random_dynamics(&mut ag1_o, &mut w1o, 600, true, &mut er1o, &mut pr1o);
        let k1o = eval_closed_loop(&ag1_o, &w1o, 2, EVAL_TASKS, true, &mut ev1o);
        s_1b_ora += k1o;

        // S110-1c: delay = 2 (960 steps, H = 3) vs paired enable_compound_think=false & enable_latch=false
        let mut w2 = ParticleWorld::new(seed ^ 2, 2, 0);
        let mut ag2 = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 2));
        let (mut er2, mut pr2, mut ev2) = (seed ^ 0x103, seed ^ 0x203, seed ^ 0x303);
        train_random_dynamics(&mut ag2, &mut w2, 960, false, &mut er2, &mut pr2);
        let k2 = eval_closed_loop(&ag2, &w2, 3, EVAL_TASKS, false, &mut ev2);
        let has_ch = has_prev_act_chain(&ag2);
        let deps_ok = ag2.active_state_deps_valid();
        let ok_1c = has_ch && deps_ok && ag2.n_modes() == 1 && k2 >= 10;
        p_1c += usize::from(ok_1c);
        s_1c += k2;
        chain_1c_sum += usize::from(has_ch);
        if !ok_1c {
            misses.push(format!(
                "S110-1c seed={seed}: solved={k2}/16 chain={has_ch} deps={deps_ok} lat={} modes={}",
                ag2.latched_slots(),
                ag2.n_modes()
            ));
        }

        let mut w2nc = ParticleWorld::new(seed ^ 2, 2, 0);
        let mut ag2_nc = RelationAgent::new(RelationConfig {
            enable_compound_think: false,
            ..RelationConfig::continuous(4, 0, 5, 4, seed ^ 2)
        });
        let (mut er2nc, mut pr2nc, mut ev2nc) = (seed ^ 0x103, seed ^ 0x203, seed ^ 0x303);
        train_random_dynamics(&mut ag2_nc, &mut w2nc, 960, false, &mut er2nc, &mut pr2nc);
        let k2nc = eval_closed_loop(&ag2_nc, &w2nc, 3, EVAL_TASKS, false, &mut ev2nc);
        p_1c_nc += usize::from(k2nc >= 10);
        s_1c_nc += k2nc;

        let mut w2nl = ParticleWorld::new(seed ^ 2, 2, 0);
        let mut ag2_nl = RelationAgent::new(RelationConfig {
            enable_latch: false,
            ..RelationConfig::continuous(4, 0, 5, 4, seed ^ 2)
        });
        let (mut er2nl, mut pr2nl, mut ev2nl) = (seed ^ 0x103, seed ^ 0x203, seed ^ 0x303);
        train_random_dynamics(&mut ag2_nl, &mut w2nl, 960, false, &mut er2nl, &mut pr2nl);
        let k2nl = eval_closed_loop(&ag2_nl, &w2nl, 3, EVAL_TASKS, false, &mut ev2nl);
        p_1c_nl += usize::from(k2nl >= 10);
        s_1c_nl += k2nl;
    }

    let tot = N_SEEDS * EVAL_TASKS;
    let ok_a = p_1a >= 20;
    let ok_b = p_1b >= 20 && p_1b_nl <= 2;
    let ok_c = p_1c >= 20 && p_1c_nc <= 2 && p_1c_nl <= 2;
    let ok = ok_a && ok_b && ok_c;
    println!(
        "[S110-1] Action Delay 0/1/2 (default cfg): {}\n  1a(d0): {p_1a}/{N_SEEDS} (need >=20, solved={s_1a}/{tot}, lat_sum={lat_1a_sum})\n  1b(d1): {p_1b}/{N_SEEDS} (need >=20, prev={prev_1b_sum}/{N_SEEDS}, solved={s_1b}/{tot}) | no_latch={p_1b_nl}/{N_SEEDS} (need <=2, solved={s_1b_nl}/{tot}) | 9D_oracle solved={s_1b_ora}/{tot}\n  1c(d2): {p_1c}/{N_SEEDS} (need >=20, chain={chain_1c_sum}/{N_SEEDS}, solved={s_1c}/{tot}) | no_comp={p_1c_nc}/{N_SEEDS} (need <=2, solved={s_1c_nc}/{tot}) | no_latch={p_1c_nl}/{N_SEEDS} (need <=2, solved={s_1c_nl}/{tot})",
        if ok { "PASS" } else { "FAIL" }
    );
    for m in misses {
        println!("  miss: {m}");
    }
    ok
}

fn run_s110_2() -> bool {
    let (mut p_2a, mut p_2b) = (0usize, 0usize);
    let (mut s_2a, mut s_2b, mut prev_2b) = (0usize, 0usize, 0usize);
    let (mut rev_2a_sum, mut rev_2b_sum) = (0u64, 0u64);
    let mut misses: Vec<String> = Vec::new();

    for idx in 0..N_SEEDS {
        let seed = SEED_BASE + idx as u64;

        // S110-2a: delay = 0, 600 steps, 15% silent thrust drop, H = 1
        let mut wf0 = ParticleWorld::new(seed ^ 0x10, 0, 15);
        let mut agf0 = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 0x10));
        let (mut er0, mut pr0, mut ev0) = (seed ^ 0x401, seed ^ 0x501, seed ^ 0x601);
        train_random_dynamics(&mut agf0, &mut wf0, 600, false, &mut er0, &mut pr0);
        let k0 = eval_closed_loop(&agf0, &wf0, 1, EVAL_TASKS, false, &mut ev0);
        let r0 = agf0.stats().revocations;
        let ok_2a = k0 >= 9 && r0 <= 1;
        p_2a += usize::from(ok_2a);
        s_2a += k0;
        rev_2a_sum += r0;
        if !ok_2a {
            misses.push(format!("S110-2a seed={seed}: solved={k0}/16 rev={r0}"));
        }

        // S110-2b: delay = 1, 800 steps, 15% silent thrust drop, H = 2
        let mut wf1 = ParticleWorld::new(seed ^ 0x11, 1, 15);
        let mut agf1 = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 0x11));
        let (mut er1, mut pr1, mut ev1) = (seed ^ 0x402, seed ^ 0x502, seed ^ 0x602);
        train_random_dynamics(&mut agf1, &mut wf1, 800, false, &mut er1, &mut pr1);
        let k1 = eval_closed_loop(&agf1, &wf1, 2, EVAL_TASKS, false, &mut ev1);
        let r1 = agf1.stats().revocations;
        let has_pa = has_prev_act_assign(&agf1);
        let ok_2b = has_pa && k1 >= 9 && r1 <= 1;
        p_2b += usize::from(ok_2b);
        s_2b += k1;
        prev_2b += usize::from(has_pa);
        rev_2b_sum += r1;
        if !ok_2b {
            misses.push(format!(
                "S110-2b seed={seed}: solved={k1}/16 prev={has_pa} rev={r1}"
            ));
        }
    }

    let tot = N_SEEDS * EVAL_TASKS;
    let ok = p_2a >= 20 && p_2b >= 19;
    println!(
        "[S110-2] 15% Stochastic Action Failure: {}\n  2a(d0): {p_2a}/{N_SEEDS} (need >=20, solved={s_2a}/{tot}, total_rev={rev_2a_sum})\n  2b(d1): {p_2b}/{N_SEEDS} (need >=19, prev={prev_2b}/{N_SEEDS}, solved={s_2b}/{tot}, total_rev={rev_2b_sum})",
        if ok { "PASS" } else { "FAIL" }
    );
    for m in misses {
        println!("  miss: {m}");
    }
    ok
}

fn run_s110_3() -> bool {
    let (mut p_3a, mut p_3b, mut kept_3b) = (0usize, 0usize, 0usize);
    let (mut rec_3a, mut old_3a, mut rec_3b, mut old_3b) = (0usize, 0, 0, 0);
    let (mut rev_3a_sum, mut rev_3b_sum) = (0u64, 0u64);
    let mut misses: Vec<String> = Vec::new();

    for idx in 0..N_SEEDS {
        let seed = SEED_BASE + idx as u64;

        // S110-3a: delay = 0, 480 train -> 180-deg invert -> 360 recover
        let mut wr0 = ParticleWorld::new(seed ^ 0x20, 0, 0);
        let mut agr0 = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 0x20));
        let (mut er0, mut pr0) = (seed ^ 0x701, seed ^ 0x801);
        train_random_dynamics(&mut agr0, &mut wr0, 480, false, &mut er0, &mut pr0);
        let rev_pre0 = agr0.stats().revocations;
        let old0 = agr0.clone();
        wr0.invert_thrusts();
        train_random_dynamics(&mut agr0, &mut wr0, 360, false, &mut er0, &mut pr0);
        let rev_d0 = agr0.stats().revocations.saturating_sub(rev_pre0);
        let mut ev_rec0 = seed ^ 0x901;
        let mut ev_old0 = ev_rec0;
        let kr0 = eval_closed_loop(&agr0, &wr0, 1, EVAL_TASKS, false, &mut ev_rec0);
        let ko0 = eval_closed_loop(&old0, &wr0, 1, EVAL_TASKS, false, &mut ev_old0);
        let ok_3a = rev_d0 >= 1 && kr0 >= 10 && ko0 <= 2;
        p_3a += usize::from(ok_3a);
        rec_3a += kr0;
        old_3a += ko0;
        rev_3a_sum += rev_d0;
        if !ok_3a {
            misses.push(format!(
                "S110-3a seed={seed}: rec={kr0}/16 old={ko0}/16 rev_delta={rev_d0} (pre={rev_pre0})"
            ));
        }

        // S110-3b: delay = 1, 600 train -> 180-deg invert -> 480 recover, PrevAct HypId kept
        let mut wr1 = ParticleWorld::new(seed ^ 0x21, 1, 0);
        let mut agr1 = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 0x21));
        let (mut er1, mut pr1) = (seed ^ 0x702, seed ^ 0x802);
        train_random_dynamics(&mut agr1, &mut wr1, 600, false, &mut er1, &mut pr1);
        let prev_id = agr1
            .active_state_specs()
            .into_iter()
            .find(|(_, sp)| {
                sp.trigger == StateTrigger::EveryStep
                    && sp.input == StateInput::PrevAct
                    && sp.mode == StateMode::Assign
            })
            .map(|(id, _)| id);
        let rev_pre1 = agr1.stats().revocations;
        let old1 = agr1.clone();
        wr1.invert_thrusts();
        train_random_dynamics(&mut agr1, &mut wr1, 480, false, &mut er1, &mut pr1);
        let rev_d1 = agr1.stats().revocations.saturating_sub(rev_pre1);
        let kept = prev_id.is_some_and(|pid| agr1.active_latch_ids().contains(&pid));
        let mut ev_rec1 = seed ^ 0x902;
        let mut ev_old1 = ev_rec1;
        let kr1 = eval_closed_loop(&agr1, &wr1, 2, EVAL_TASKS, false, &mut ev_rec1);
        let ko1 = eval_closed_loop(&old1, &wr1, 2, EVAL_TASKS, false, &mut ev_old1);
        let ok_3b = rev_d1 >= 1 && kept && kr1 >= 9 && ko1 <= 2;
        p_3b += usize::from(ok_3b);
        kept_3b += usize::from(kept);
        rec_3b += kr1;
        old_3b += ko1;
        rev_3b_sum += rev_d1;
        if !ok_3b {
            misses.push(format!(
                "S110-3b seed={seed}: rec={kr1}/16 old={ko1}/16 kept_id={kept} rev_delta={rev_d1} (pre={rev_pre1})"
            ));
        }
    }

    let tot = N_SEEDS * EVAL_TASKS;
    let ok = p_3a >= 20 && p_3b >= 19;
    println!(
        "[S110-3] Mid-Stream 180-deg Control Inversion: {}\n  3a(d0): {p_3a}/{N_SEEDS} (need >=20, rec={rec_3a}/{tot}, frozen_old={old_3a}/{tot}, rev_delta_sum={rev_3a_sum})\n  3b(d1): {p_3b}/{N_SEEDS} (need >=19, kept_prev_id={kept_3b}/{N_SEEDS}, rec={rec_3b}/{tot}, frozen_old={old_3b}/{tot}, rev_delta_sum={rev_3b_sum})",
        if ok { "PASS" } else { "FAIL" }
    );
    for m in misses {
        println!("  miss: {m}");
    }
    ok
}

fn eval_hidden_mode(ag: &RelationAgent, wm: &ParticleWorld, eval_rng: &mut u64) -> (usize, usize) {
    let mut q_solved = [0usize; 2];
    for target_q in [0usize, 1usize] {
        for _ in 0..8 {
            let mut w = ParticleWorld {
                drag: wm.drag,
                thrusts: wm.thrusts,
                delay: 0,
                fail_pct: 0,
                state: [0.0; 4],
                queue: VecDeque::new(),
                polarity: if target_q == 0 { 1.0 } else { -1.0 },
            };
            let sx = unif_f64(eval_rng, -2.0, 2.0);
            let sy = unif_f64(eval_rng, -2.0, 2.0);
            let ang = unif_f64(eval_rng, 0.0, std::f64::consts::TAU);
            let goal = [sx + 2.5 * ang.cos(), sy + 2.5 * ang.sin()];
            w.reset(sx, sy, 0.0, 0.0);
            let mut p = ag.clone();
            p.reset_runtime();
            let mut pa: Option<u16> = None;
            let mut settled = 0usize;
            for step in 0..32usize {
                let disc = [u8::from(step == 0 && target_q == 1)];
                let st = w.state;
                let a = plan_action_mpc(&p, &st, &disc, pa, goal, 1, false);
                let _ = p.step_frozen(&st, &disc, pa, Some(a));
                let nxt = w.step(a, eval_rng);
                pa = Some(a);
                let d = ((nxt[0] - goal[0]).powi(2) + (nxt[1] - goal[1]).powi(2)).sqrt();
                let v = (nxt[2].powi(2) + nxt[3].powi(2)).sqrt();
                if d < 0.35 && v < 0.25 {
                    settled += 1;
                    if settled >= 3 {
                        q_solved[target_q] += 1;
                        break;
                    }
                } else {
                    settled = 0;
                }
            }
        }
    }
    (q_solved[0], q_solved[1])
}

fn run_s110_4() -> bool {
    let (mut passed, mut exact_modes, mut zero_lat, mut s_q0, mut s_q1) = (0usize, 0, 0, 0, 0);
    let mut misses: Vec<String> = Vec::new();

    for idx in 0..N_SEEDS {
        let seed = SEED_BASE + idx as u64;
        let mut wm = ParticleWorld::new(seed ^ 0x30, 0, 0);
        let mut agm = RelationAgent::new(RelationConfig::continuous(4, 1, 5, 4, seed ^ 0x30));
        let (mut erm, mut prm, mut evm) = (seed ^ 0xa01, seed ^ 0xb01, seed ^ 0xc01);
        let mut q_hid = 0u8;
        let mut pa_m: Option<u16> = None;
        for t in 0..1600usize {
            if t % 40 == 0 {
                let sx = unif_f64(&mut erm, -3.0, 3.0);
                let sy = unif_f64(&mut erm, -3.0, 3.0);
                wm.reset(sx, sy, 0.0, 0.0);
                q_hid = 0;
                wm.polarity = 1.0;
                agm.reset_episode();
                pa_m = None;
            }
            let pulse = u8::from((next_u32(&mut erm) & 1) == 0);
            q_hid ^= pulse;
            wm.polarity = if q_hid == 0 { 1.0 } else { -1.0 };
            let st = wm.state;
            let a = (next_u32(&mut prm) % 5) as u16;
            let nxt = wm.step(a, &mut erm);
            let _ = agm.observe(&st, &[pulse], pa_m, Some(a), Some(&nxt), true);
            pa_m = Some(a);
        }
        let (q0, q1) = eval_hidden_mode(&agm, &wm, &mut evm);
        let m2 = agm.n_modes() == 2;
        let zl = agm.latched_slots() == 0;
        let ok_seed = m2 && zl && (q0 + q1) >= 10 && q0 >= 4 && q1 >= 4;
        passed += usize::from(ok_seed);
        exact_modes += usize::from(m2);
        zero_lat += usize::from(zl);
        s_q0 += q0;
        s_q1 += q1;
        if !ok_seed {
            misses.push(format!(
                "S110-4 seed={seed}: modes={} lat={} q0={q0}/8 q1={q1}/8",
                agm.n_modes(),
                agm.latched_slots()
            ));
        }
    }

    let ok = passed >= 20;
    let half = N_SEEDS * 8;
    let tot = N_SEEDS * EVAL_TASKS;
    println!(
        "[S110-4] Hidden Multiplicative Polarity Mode (default cfg): {}\n  passed={passed}/{N_SEEDS} (need >=20, exact_2modes={exact_modes}/{N_SEEDS}, zero_lat={zero_lat}/{N_SEEDS}, solved={}/{tot} [q0={s_q0}/{half}, q1={s_q1}/{half}])",
        if ok { "PASS" } else { "FAIL" },
        s_q0 + s_q1
    );
    for m in misses {
        println!("  miss: {m}");
    }
    ok
}

fn run_s110_5() -> bool {
    let (mut p_5a, mut p_5b, mut total_false_ok) = (0usize, 0usize, 0usize);
    let mut min_live_err = f64::INFINITY;
    let mut misses: Vec<String> = Vec::new();

    for idx in 0..N_SEEDS {
        let seed = SEED_BASE + idx as u64;

        // S110-5a: Scale shift [-8, 8] -> unsolved [-2, 2] white noise (100% default config)
        let mut ag_sc = RelationAgent::new(RelationConfig::continuous(2, 0, 0, 1, seed ^ 0x40));
        let mut ers = seed ^ 0xd01;
        for _ in 0..300 {
            let x = [unif_f64(&mut ers, -8.0, 8.0), unif_f64(&mut ers, -8.0, 8.0)];
            let _ = ag_sc.observe(&x, &[], None, None, Some(&[x[0]]), true);
        }
        let mut false_ok = 0usize;
        for t in 0..120usize {
            let x = [unif_f64(&mut ers, -2.0, 2.0), unif_f64(&mut ers, -2.0, 2.0)];
            let y = unif_f64(&mut ers, -2.0, 2.0);
            let _ = ag_sc.observe(&x, &[], None, None, Some(&[y]), true);
            if t >= 60 {
                let le = ag_sc.internal_state_features().live_err_norm;
                min_live_err = min_live_err.min(le);
                if le < 0.04 {
                    false_ok += 1;
                }
            }
        }
        total_false_ok += false_ok;
        let ok_5a = false_ok == 0;
        p_5a += usize::from(ok_5a);
        if !ok_5a {
            misses.push(format!("S110-5a seed={seed}: false_ok={false_ok}/60"));
        }

        // S110-5b: 4D 5-action continuous white noise (600 steps, 100% default config)
        let mut ag_wn = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 0x41));
        let (mut erw, mut prw) = (seed ^ 0xe01, seed ^ 0xf01);
        let mut paw = None;
        for _ in 0..600 {
            let x = [
                unif_f64(&mut erw, -2.0, 2.0),
                unif_f64(&mut erw, -2.0, 2.0),
                unif_f64(&mut erw, -2.0, 2.0),
                unif_f64(&mut erw, -2.0, 2.0),
            ];
            let y = [
                unif_f64(&mut erw, -2.0, 2.0),
                unif_f64(&mut erw, -2.0, 2.0),
                unif_f64(&mut erw, -2.0, 2.0),
                unif_f64(&mut erw, -2.0, 2.0),
            ];
            let a = (next_u32(&mut prw) % 5) as u16;
            let _ = ag_wn.observe(&x, &[], paw, Some(a), Some(&y), true);
            paw = Some(a);
        }
        let ok_5b = ag_wn.latched_slots() == 0 && ag_wn.n_modes() == 1;
        p_5b += usize::from(ok_5b);
        if !ok_5b {
            misses.push(format!(
                "S110-5b seed={seed}: lat={} modes={}",
                ag_wn.latched_slots(),
                ag_wn.n_modes()
            ));
        }
    }

    let ok = p_5a == N_SEEDS && p_5b >= 23;
    println!(
        "[S110-5] Scale-Shift & White-Noise Immunity: {}\n  5a(scale): {p_5a}/{N_SEEDS} (need 24/24, false_solved={total_false_ok}/{}, min_live_err={min_live_err:.4})\n  5b(wn_4d5a): {p_5b}/{N_SEEDS} (need >=23/24)",
        if ok { "PASS" } else { "FAIL" },
        N_SEEDS * 60
    );
    for m in misses {
        println!("  miss: {m}");
    }
    ok
}

pub fn run_stage11_0() -> bool {
    println!(
        "=== ISLA v2 Stage 11.0 Confirmatory Suite ({N_SEEDS} unseen seeds {SEED_BASE}..={}) ===",
        SEED_BASE + (N_SEEDS as u64) - 1
    );
    let ok1 = run_s110_1();
    let ok2 = run_s110_2();
    let ok3 = run_s110_3();
    let ok4 = run_s110_4();
    let ok5 = run_s110_5();
    let all = ok1 && ok2 && ok3 && ok4 && ok5;
    println!(
        "=== Stage 11.0 Summary: {} ({}/5) ===",
        if all { "ALL PASS" } else { "FAILED" },
        usize::from(ok1)
            + usize::from(ok2)
            + usize::from(ok3)
            + usize::from(ok4)
            + usize::from(ok5)
    );
    all
}
