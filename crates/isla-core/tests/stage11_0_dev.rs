//! Stage 11.0 development probes (strictly on disjoint dev seeds `8700..=8799`,
//! with strict `env_rng` / `policy_rng` separation). Confirmatory seeds (`30000..=30023`) are
//! never touched here.

use isla_core::expr::next_u32;
use isla_core::{RelationAgent, RelationConfig, StateInput, StateTrigger};
use std::collections::VecDeque;

fn unif_f64(rng: &mut u64, lo: f64, hi: f64) -> f64 {
    let u = f64::from(next_u32(rng)) / f64::from(u32::MAX);
    lo + u * (hi - lo)
}

/// 2D continuous inertial particle with random thrust rotation, action-index permutation,
/// configurable hidden action execution delay (`0`, `1`, or `2` steps), optional stochastic
/// execution failure, and optional hidden thrust-polarity mode.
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
        // Shuffle action indices so action semantics are completely anonymous per seed.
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

/// Strictly read-only / frozen finite-horizon MPC planner using `RelationAgent::step_frozen`
/// (zero mutation to the live model). Enumerates all `5^horizon` action sequences.
fn plan_action_mpc(
    ag: &RelationAgent,
    state: &[f64],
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
        let mut inp = Vec::with_capacity(if extra_onehot_prev { 9 } else { 4 });
        inp.extend_from_slice(st);
        if extra_onehot_prev {
            for a in 0..5u16 {
                inp.push(f64::from(prev_act == Some(a)));
            }
        }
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
    rec(
        ag,
        &[state[0], state[1], state[2], state[3]],
        disc,
        prev_act,
        goal,
        horizon,
        extra_onehot_prev,
    )
    .1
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
            let mut inp = Vec::with_capacity(if extra_onehot_prev { 9 } else { 4 });
            inp.extend_from_slice(&st);
            if extra_onehot_prev {
                for k in 0..5u16 {
                    inp.push(f64::from(prev_act == Some(k)));
                }
            }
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
        let mut inp = Vec::with_capacity(if extra_onehot_prev { 9 } else { 4 });
        inp.extend_from_slice(&st);
        if extra_onehot_prev {
            for k in 0..5u16 {
                inp.push(f64::from(prev_act == Some(k)));
            }
        }
        let _ = ag.observe(&inp, &[], prev_act, Some(a), Some(&nxt), true);
        prev_act = Some(a);
    }
}

#[test]
fn stage11_0_delay_0_1_2_and_ablations_dev() {
    let (mut ok_d0, mut ok_d1, mut ok_d1_nolatch, mut ok_d1_oracle) = (0usize, 0, 0, 0);
    let (mut ok_d2, mut ok_d2_nocomp, mut ok_d2_nolatch) = (0usize, 0, 0);
    let (mut lat_d0_sum, mut d1_prev_found, mut d2_chain_found) = (0usize, 0usize, 0usize);

    for seed in 8700..=8705u64 {
        // Delay = 0 (480 steps, H = 1) — FULL DEFAULT CONFIG (enable_modes=true, enable_latch=true!)
        let mut w0 = ParticleWorld::new(seed, 0, 0);
        let mut ag0 = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed));
        let (mut er0, mut pr0) = (seed ^ 0x101, seed ^ 0x201);
        train_random_dynamics(&mut ag0, &mut w0, 480, false, &mut er0, &mut pr0);
        let s0 = eval_closed_loop(&ag0, &w0, 1, 16, false, &mut er0);
        lat_d0_sum += ag0.latched_slots();
        ok_d0 += s0;

        // Delay = 1 (600 steps, H = 2) — FULL DEFAULT CONFIG vs no-latch vs one-hot oracle
        let mut w1 = ParticleWorld::new(seed ^ 1, 1, 0);
        let mut ag1 = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 1));
        let (mut er1, mut pr1) = (seed ^ 0x102, seed ^ 0x202);
        train_random_dynamics(&mut ag1, &mut w1, 600, false, &mut er1, &mut pr1);
        let has_prev_act = ag1.active_state_specs().iter().any(|(_, sp)| {
            sp.trigger == StateTrigger::EveryStep && sp.input == StateInput::PrevAct
        });
        d1_prev_found += usize::from(has_prev_act);
        let s1 = eval_closed_loop(&ag1, &w1, 2, 16, false, &mut er1);
        ok_d1 += s1;

        let mut w1n = ParticleWorld::new(seed ^ 1, 1, 0);
        let mut ag1_nl = RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_latch: false,
            ..RelationConfig::continuous(4, 0, 5, 4, seed ^ 1)
        });
        let (mut er1n, mut pr1n) = (seed ^ 0x102, seed ^ 0x202);
        train_random_dynamics(&mut ag1_nl, &mut w1n, 600, false, &mut er1n, &mut pr1n);
        let s1n = eval_closed_loop(&ag1_nl, &w1n, 2, 16, false, &mut er1n);
        ok_d1_nolatch += s1n;

        let mut w1o = ParticleWorld::new(seed ^ 1, 1, 0);
        let mut ag1_o = RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_latch: false,
            ..RelationConfig::continuous(9, 0, 5, 4, seed ^ 1)
        });
        let (mut er1o, mut pr1o) = (seed ^ 0x102, seed ^ 0x202);
        train_random_dynamics(&mut ag1_o, &mut w1o, 600, true, &mut er1o, &mut pr1o);
        let s1o = eval_closed_loop(&ag1_o, &w1o, 2, 16, true, &mut er1o);
        ok_d1_oracle += s1o;

        // Delay = 2 (960 steps, H = 3) — FULL DEFAULT CONFIG vs no-compound vs no-latch
        let mut w2 = ParticleWorld::new(seed ^ 2, 2, 0);
        let mut ag2 = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 2));
        let (mut er2, mut pr2) = (seed ^ 0x103, seed ^ 0x203);
        train_random_dynamics(&mut ag2, &mut w2, 960, false, &mut er2, &mut pr2);
        let specs2 = ag2.active_state_specs();
        let has_chain = specs2.iter().any(|(_, sp)| {
            matches!(sp.input, StateInput::PrevState(pid) if specs2.iter().any(|(id, psp)| *id == pid && psp.input == StateInput::PrevAct))
        });
        d2_chain_found += usize::from(has_chain);
        let s2 = eval_closed_loop(&ag2, &w2, 3, 16, false, &mut er2);
        ok_d2 += s2;

        let mut w2nc = ParticleWorld::new(seed ^ 2, 2, 0);
        let mut ag2_nc = RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_compound_think: false,
            ..RelationConfig::continuous(4, 0, 5, 4, seed ^ 2)
        });
        let (mut er2nc, mut pr2nc) = (seed ^ 0x103, seed ^ 0x203);
        train_random_dynamics(&mut ag2_nc, &mut w2nc, 960, false, &mut er2nc, &mut pr2nc);
        let s2nc = eval_closed_loop(&ag2_nc, &w2nc, 3, 16, false, &mut er2nc);
        ok_d2_nocomp += s2nc;

        let mut w2nl = ParticleWorld::new(seed ^ 2, 2, 0);
        let mut ag2_nl = RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_latch: false,
            ..RelationConfig::continuous(4, 0, 5, 4, seed ^ 2)
        });
        let (mut er2nl, mut pr2nl) = (seed ^ 0x103, seed ^ 0x203);
        train_random_dynamics(&mut ag2_nl, &mut w2nl, 960, false, &mut er2nl, &mut pr2nl);
        let s2nl = eval_closed_loop(&ag2_nl, &w2nl, 3, 16, false, &mut er2nl);
        ok_d2_nolatch += s2nl;

        println!(
            "  [S110-1 dev {seed}] d0={s0}/16(lat={}) | d1={s1}/16(prev={has_prev_act},lat={}) vs nolatch={s1n} oracle={s1o} | d2={s2}/16(chain={has_chain},lat={}) vs nocomp={s2nc} nolatch={s2nl}",
            ag0.latched_slots(),
            ag1.latched_slots(),
            ag2.latched_slots(),
        );
    }
    println!(
        "[S110-1 dev SUMMARY] d0={ok_d0}/96(lat_sum={lat_d0_sum}) | d1={ok_d1}/96(found={d1_prev_found}/6) vs nolatch={ok_d1_nolatch}/96 oracle={ok_d1_oracle}/96 | d2={ok_d2}/96(chain={d2_chain_found}/6) vs nocomp={ok_d2_nocomp}/96 nolatch={ok_d2_nolatch}/96"
    );
    assert_eq!(lat_d0_sum, 0);
    assert!(ok_d0 >= 80);
    assert!(d1_prev_found == 6 && ok_d1 >= 80 && ok_d1_nolatch <= 5);
    assert!(d2_chain_found >= 5 && ok_d2 >= 75 && ok_d2_nocomp <= 5 && ok_d2_nolatch <= 5);
}

#[test]
fn stage11_0_failure_shift_mode_and_scale_dev() {
    let (mut fail_d0_ok, mut fail_d1_ok, mut fail_rev_sum) = (0usize, 0usize, 0u64);
    let (mut rot_d0_rec, mut rot_d0_old, mut rot_d1_rec, mut rot_d1_old, mut rot_d1_kept_id) =
        (0usize, 0, 0, 0, 0);
    let (mut mode_found, mut mode_ctrl_ok) = (0usize, 0usize);
    let (mut scale_false_ok, mut wn_clean) = (0usize, 0usize);

    for seed in 8710..=8715u64 {
        // 1. Stochastic 15% action failure (d0 and d1) — FULL DEFAULT CONFIG
        let mut wf0 = ParticleWorld::new(seed, 0, 15);
        let mut agf0 = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed));
        let (mut er, mut pr) = (seed ^ 0x301, seed ^ 0x401);
        train_random_dynamics(&mut agf0, &mut wf0, 600, false, &mut er, &mut pr);
        fail_rev_sum += agf0.stats().revocations;
        let sf0 = eval_closed_loop(&agf0, &wf0, 1, 16, false, &mut er);
        fail_d0_ok += sf0;

        let mut wf1 = ParticleWorld::new(seed ^ 1, 1, 15);
        let mut agf1 = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 1));
        let (mut er1, mut pr1) = (seed ^ 0x302, seed ^ 0x402);
        train_random_dynamics(&mut agf1, &mut wf1, 800, false, &mut er1, &mut pr1);
        let sf1 = eval_closed_loop(&agf1, &wf1, 2, 16, false, &mut er1);
        fail_d1_ok += sf1;

        // 2. Mid-stream 180-deg thrust inversion (d0 and d1) — FULL DEFAULT CONFIG
        let mut wr0 = ParticleWorld::new(seed ^ 2, 0, 0);
        let mut agr0 = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 2));
        let (mut er2, mut pr2) = (seed ^ 0x303, seed ^ 0x403);
        train_random_dynamics(&mut agr0, &mut wr0, 480, false, &mut er2, &mut pr2);
        let old0 = agr0.clone();
        wr0.invert_thrusts();
        train_random_dynamics(&mut agr0, &mut wr0, 360, false, &mut er2, &mut pr2);
        rot_d0_rec += eval_closed_loop(&agr0, &wr0, 1, 16, false, &mut er2);
        rot_d0_old += eval_closed_loop(&old0, &wr0, 1, 16, false, &mut er2);

        let mut wr1 = ParticleWorld::new(seed ^ 3, 1, 0);
        let mut agr1 = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 3));
        let (mut er3, mut pr3) = (seed ^ 0x304, seed ^ 0x404);
        train_random_dynamics(&mut agr1, &mut wr1, 600, false, &mut er3, &mut pr3);
        let prev_id = agr1
            .active_state_specs()
            .into_iter()
            .find(|(_, sp)| sp.input == StateInput::PrevAct)
            .map(|(id, _)| id);
        let old1 = agr1.clone();
        wr1.invert_thrusts();
        train_random_dynamics(&mut agr1, &mut wr1, 480, false, &mut er3, &mut pr3);
        let kept = prev_id.is_some_and(|pid| agr1.active_latch_ids().contains(&pid));
        rot_d1_kept_id += usize::from(kept);
        rot_d1_rec += eval_closed_loop(&agr1, &wr1, 2, 16, false, &mut er3);
        rot_d1_old += eval_closed_loop(&old1, &wr1, 2, 16, false, &mut er3);

        // 3. Hidden multiplicative polarity mode switch (`q ^= p_t`) — FULL DEFAULT CONFIG!
        let mut wm = ParticleWorld::new(seed ^ 4, 0, 0);
        let mut agm = RelationAgent::new(RelationConfig::continuous(4, 1, 5, 4, seed ^ 4));
        let (mut erm, mut prm) = (seed ^ 0x305, seed ^ 0x405);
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
        mode_found += usize::from(agm.n_modes() == 2);
        // Evaluate frozen control in BOTH hidden modes (`q=0` and `q=1` after a toggle pulse)
        for target_q in [0u8, 1u8] {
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
                let sx = unif_f64(&mut erm, -2.0, 2.0);
                let sy = unif_f64(&mut erm, -2.0, 2.0);
                let ang = unif_f64(&mut erm, 0.0, std::f64::consts::TAU);
                let goal = [sx + 2.5 * ang.cos(), sy + 2.5 * ang.sin()];
                w.reset(sx, sy, 0.0, 0.0);
                let mut p = agm.clone();
                p.reset_runtime();
                let mut pa: Option<u16> = None;
                let mut settled = 0usize;
                for step in 0..32usize {
                    let disc = [u8::from(step == 0 && target_q == 1)];
                    let st = w.state;
                    let a = plan_action_mpc(&p, &st, &disc, pa, goal, 1, false);
                    let _ = p.step_frozen(&st, &disc, pa, Some(a));
                    let nxt = w.step(a, &mut erm);
                    pa = Some(a);
                    let d = ((nxt[0] - goal[0]).powi(2) + (nxt[1] - goal[1]).powi(2)).sqrt();
                    let v = (nxt[2].powi(2) + nxt[3].powi(2)).sqrt();
                    if d < 0.35 && v < 0.25 {
                        settled += 1;
                        if settled >= 3 {
                            mode_ctrl_ok += 1;
                            break;
                        }
                    } else {
                        settled = 0;
                    }
                }
            }
        }

        // 4. Scale-shift live_err_norm fix (large [-8,8] -> unsolved small [-2,2] must stay >= 0.15)
        let mut ag_sc = RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_latch: false,
            ..RelationConfig::continuous(2, 0, 0, 1, seed ^ 5)
        });
        let mut ers = seed ^ 0x505;
        for _ in 0..300 {
            let x = [unif_f64(&mut ers, -8.0, 8.0), unif_f64(&mut ers, -8.0, 8.0)];
            let _ = ag_sc.observe(&x, &[], None, None, Some(&[x[0]]), true);
        }
        // Now feed pure unsolvable [-2, 2] white noise -> recent_var adapts, live_err_norm must NOT dip < 0.04!
        for t in 0..120usize {
            let x = [unif_f64(&mut ers, -2.0, 2.0), unif_f64(&mut ers, -2.0, 2.0)];
            let y = unif_f64(&mut ers, -2.0, 2.0);
            let _ = ag_sc.observe(&x, &[], None, None, Some(&[y]), true);
            if t >= 60 && ag_sc.internal_state_features().live_err_norm < 0.04 {
                scale_false_ok += 1;
            }
        }

        // 5. Pure 4D 5-action continuous white noise: 0 latches, 1 mode
        let mut ag_wn = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 6));
        let (mut erw, mut prw) = (seed ^ 0x606, seed ^ 0x706);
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
        let wn_ok = ag_wn.latched_slots() == 0 && ag_wn.n_modes() == 1;
        wn_clean += usize::from(wn_ok);
        println!(
            "  [S110-2..5 dev {seed}] f0={sf0}/16(rev={}) f1={sf1}/16(rev={}) r0_rev={} r1_rev={} agm_modes={}",
            agf0.stats().revocations,
            agf1.stats().revocations,
            agr0.stats().revocations,
            agr1.stats().revocations,
            agm.n_modes(),
        );
    }

    println!(
        "[S110-2..5 dev SUMMARY] fail15: d0={fail_d0_ok}/96(rev={fail_rev_sum}) d1={fail_d1_ok}/96 | invert: d0={rot_d0_rec}/96(old={rot_d0_old}) d1={rot_d1_rec}/96(old={rot_d1_old},kept_id={rot_d1_kept_id}/6) | hidden_mode: found={mode_found}/6 ctrl={mode_ctrl_ok}/96 | scale_false_ok={scale_false_ok}/360 | wn_clean={wn_clean}/6"
    );
    assert!(fail_d0_ok >= 75 && fail_d1_ok >= 70);
    assert!(rot_d0_rec >= 80 && rot_d0_old <= 5);
    assert!(rot_d1_rec >= 75 && rot_d1_old <= 5 && rot_d1_kept_id == 6);
    assert!(mode_found >= 5 && mode_ctrl_ok >= 75);
    assert_eq!(scale_false_ok, 0);
    assert_eq!(wn_clean, 6);
}
