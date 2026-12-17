//! ISLA v2 Stage 11.2 Confirmatory Suite (`docs/SPEC-STAGE11.2.md`).
//! 24 strictly unseen seeds `30200..=30223` with strict `env_rng` / `policy_rng` / `eval_rng`
//! separation, 100% default `PurposeConfig::new(...)` / `RelationConfig::continuous(...)` on all
//! primary agents, and single-flag toggles on paired ablations.

use isla_core::expr::next_u32;
use isla_core::{
    GeoPredKind, Perm, PurposeAgent, PurposeConfig, PurposeDir, PurposeSource, RelationAgent,
    RelationConfig, save_bytes,
};
use std::collections::VecDeque;
use std::hint::black_box;
use std::time::Instant;

const SEEDS: std::ops::RangeInclusive<u64> = 30200..=30223;

fn unif_f64(rng: &mut u64, lo: f64, hi: f64) -> f64 {
    let u = f64::from(next_u32(rng)) / f64::from(u32::MAX);
    lo + u * (hi - lo)
}

fn sq_err(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        / a.len().max(1) as f64
}

#[derive(Clone)]
struct ParticleEnv {
    drag: f64,
    thrusts: [[f64; 2]; 5],
    delay: usize,
    state: [f64; 4],
    queue: VecDeque<u16>,
    box_wall: Option<f64>,
    mud_zone: Option<([f64; 2], f64)>,
}

impl ParticleEnv {
    fn new(seed: u64, delay: usize) -> Self {
        let mut r = seed ^ 0x1122_a11c;
        let theta = unif_f64(&mut r, 0.0, std::f64::consts::TAU);
        let mag = 0.35;
        let mut thrusts = [
            [mag * theta.cos(), mag * theta.sin()],
            [-mag * theta.sin(), mag * theta.cos()],
            [-mag * theta.cos(), -mag * theta.sin()],
            [mag * theta.sin(), -mag * theta.cos()],
            [0.0, 0.0],
        ];
        for i in (1..5).rev() {
            let j = (next_u32(&mut r) as usize) % (i + 1);
            thrusts.swap(i, j);
        }
        Self {
            drag: 0.85,
            thrusts,
            delay,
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

    fn reset(&mut self, px: f64, py: f64) {
        self.state = [px, py, 0.0, 0.0];
        self.queue.clear();
    }

    fn invert_thrusts(&mut self) {
        for t in &mut self.thrusts {
            t[0] = -t[0];
            t[1] = -t[1];
        }
    }

    fn effort_of(&self, act: u16) -> f64 {
        let th = self.thrusts[(act as usize) % 5];
        f64::from(th[0] * th[0] + th[1] * th[1] > 1e-6)
    }

    fn in_mud(&self, px: f64, py: f64) -> bool {
        self.mud_zone
            .is_some_and(|([cx, cy], r)| (px - cx).powi(2) + (py - cy).powi(2) < r * r)
    }

    fn step(&mut self, act: u16) -> ([f64; 4], bool) {
        self.queue.push_back(act);
        let eff_act = if self.queue.len() > self.delay {
            self.queue.pop_front()
        } else {
            None
        };
        let raw = eff_act.map_or([0.0, 0.0], |a| self.thrusts[(a as usize) % 5]);
        let mud = self.in_mud(self.state[0], self.state[1]);
        let (drag, scale) = if mud { (0.25, 0.25) } else { (self.drag, 1.0) };
        let mut vx = drag * self.state[2] + raw[0] * scale;
        let mut vy = drag * self.state[3] + raw[1] * scale;
        let mut px = self.state[0] + vx;
        let mut py = self.state[1] + vy;
        if let Some(lim) = self.box_wall {
            if px > lim {
                px = lim - (px - lim).min(0.5);
                vx = -0.8 * vx.abs();
            } else if px < -lim {
                px = -lim + (-lim - px).min(0.5);
                vx = 0.8 * vx.abs();
            }
            if py > lim {
                py = lim - (py - lim).min(0.5);
                vy = -0.8 * vy.abs();
            } else if py < -lim {
                py = -lim + (-lim - py).min(0.5);
                vy = 0.8 * vy.abs();
            }
        }
        self.state = [px, py, vx, vy];
        (self.state, mud)
    }
}

#[derive(Clone)]
struct PongEnv {
    bx: f64,
    by: f64,
    bvx: f64,
    bvy: f64,
    py: f64,
    speed_x: f64,
    act_dy: [f64; 3],
    act_eff: [f64; 3],
    delay: usize,
    queue: VecDeque<u16>,
    always_bounce: bool,
}

impl PongEnv {
    fn new(seed: u64, speed_x: f64, pad_step: f64, delay: usize, always_bounce: bool) -> Self {
        let mut r = seed ^ 0x5011_b011;
        let mut pairs = [(-pad_step, 1.0), (0.0, 0.0), (pad_step, 1.0)];
        for i in (1..3).rev() {
            let j = (next_u32(&mut r) as usize) % (i + 1);
            pairs.swap(i, j);
        }
        let mut p = Self {
            bx: 0.25,
            by: 0.5,
            bvx: speed_x,
            bvy: 0.02,
            py: 0.5,
            speed_x,
            act_dy: [pairs[0].0, pairs[1].0, pairs[2].0],
            act_eff: [pairs[0].1, pairs[1].1, pairs[2].1],
            delay,
            queue: VecDeque::new(),
            always_bounce,
        };
        p.serve(&mut r);
        p
    }

    fn serve(&mut self, rng: &mut u64) {
        self.bx = unif_f64(rng, 0.15, 0.45);
        self.by = unif_f64(rng, 0.15, 0.85);
        self.bvx = self.speed_x;
        let sgn = if (next_u32(rng) & 1) == 0 { 1.0 } else { -1.0 };
        self.bvy = sgn * unif_f64(rng, 0.015, 0.038);
        self.py = unif_f64(rng, 0.2, 0.8);
        self.queue.clear();
    }

    fn obs(&self) -> [f64; 5] {
        [self.bx, self.by, self.bvx, self.bvy, self.py]
    }

    fn effort_of(&self, act: u16) -> f64 {
        self.act_eff[(act as usize) % 3]
    }

    fn coast_action(&self) -> u16 {
        (0..3u16).find(|&a| self.effort_of(a) == 0.0).unwrap_or(0)
    }

    fn step(&mut self, act: u16, rng: &mut u64) -> (Option<[f64; 5]>, bool, bool) {
        self.queue.push_back(act);
        let eff_act = if self.queue.len() > self.delay {
            self.queue.pop_front()
        } else {
            None
        };
        if let Some(a) = eff_act {
            self.py = (self.py + self.act_dy[(a as usize) % 3]).clamp(0.12, 0.88);
        }
        self.bx += self.bvx;
        self.by += self.bvy;
        if self.by <= 0.0 {
            self.by = -self.by;
            self.bvy = self.bvy.abs();
        } else if self.by >= 1.0 {
            self.by = 2.0 - self.by;
            self.bvy = -self.bvy.abs();
        }
        if self.bx <= 0.0 {
            self.bx = -self.bx;
            self.bvx = self.bvx.abs();
            return (Some(self.obs()), false, false);
        }
        if self.bx >= 0.96 {
            let aligned = (self.by - self.py).abs() <= 0.14;
            if aligned || self.always_bounce {
                self.bx = 0.96 - (self.bx - 0.96);
                self.bvx = -self.bvx.abs();
                return (Some(self.obs()), aligned, true);
            }
            self.serve(rng);
            return (None, false, true);
        }
        (Some(self.obs()), false, false)
    }
}

fn eval_pong_survival(
    agent: &PurposeAgent,
    tmpl: &PongEnv,
    episodes: usize,
    eval_rng: &mut u64,
    pol_rng: &mut u64,
) -> (usize, f64, usize) {
    let mut survived = 0usize;
    let mut effort_sum = 0.0f64;
    let mut total_steps = 0usize;
    let mut coast_cnt = 0usize;
    for _ in 0..episodes {
        let mut env = tmpl.clone();
        env.serve(eval_rng);
        let mut p = agent.clone();
        p.reset_runtime();
        let mut pa = None;
        let mut alive = true;
        for _ in 0..300usize {
            let s = env.obs();
            let a = if let Some(d) = p.select_action_frozen(&s, &[], pa) {
                if d.coasted_by_slack {
                    coast_cnt += 1;
                }
                d.action
            } else {
                (next_u32(pol_rng) % 3) as u16
            };
            effort_sum += env.effort_of(a);
            total_steps += 1;
            let (nxt, _, _) = env.step(a, eval_rng);
            pa = Some(a);
            if nxt.is_none() {
                alive = false;
                break;
            }
        }
        if alive {
            survived += 1;
        }
    }
    (survived, effort_sum / total_steps.max(1) as f64, coast_cnt)
}

fn eval_edge_align(agent: &PurposeAgent, tmpl: &PongEnv, ev_seed: u64) -> (usize, usize) {
    let mut e = tmpl.clone();
    let (mut evr, mut epr) = (ev_seed, ev_seed ^ 0x77);
    e.serve(&mut evr);
    let mut p = agent.clone();
    p.reset_runtime();
    let mut pa = None;
    let (mut hits, mut edges) = (0usize, 0usize);
    for _ in 0..1000usize {
        let s = e.obs();
        let a = p
            .select_action_frozen(&s, &[], pa)
            .map_or((next_u32(&mut epr) % 3) as u16, |d| d.action);
        let (_, aligned, edge) = e.step(a, &mut evr);
        if edge {
            edges += 1;
            hits += usize::from(aligned);
        }
        pa = Some(a);
    }
    (hits, edges)
}

fn eval_goal_reach(agent: &PurposeAgent, tmpl: &ParticleEnv, tgt: [f64; 2], ev_seed: u64) -> usize {
    let (mut evr, mut epr) = (ev_seed, ev_seed ^ 0x55);
    let mut reached = 0usize;
    for _ in 0..16usize {
        let mut e = tmpl.clone();
        e.reset(unif_f64(&mut evr, -2.8, 2.8), unif_f64(&mut evr, -2.8, 2.8));
        let mut p = agent.clone();
        p.reset_runtime();
        let mut pa = None;
        for _ in 0..36usize {
            let s = e.state;
            let a = p
                .select_action_frozen(&s, &[], pa)
                .map_or((next_u32(&mut epr) % 5) as u16, |d| d.action);
            let (nxt, _) = e.step(a);
            pa = Some(a);
            if ((nxt[0] - tgt[0]).powi(2) + (nxt[1] - tgt[1]).powi(2)).sqrt() < 0.85 {
                reached += 1;
                break;
            }
        }
    }
    reached
}

/// S112-1: P0 Compositional Dependency & Permission Integrity + RuntimeCursor Parity & Speedup.
fn run_s112_1() -> bool {
    let (mut mud_reg_ok, mut mud_regs_sum) = (0usize, 0usize);
    let (mut mud_in_sq, mut mud_out_sq, mut mud_in_n, mut mud_out_n) = (0.0, 0.0, 0usize, 0usize);
    let (mut ab_in_sq, mut ab_out_sq) = (0.0, 0.0);

    let (mut p0b_forged, mut p0b_nonvac, mut p0b_think_sum) = (0usize, 0usize, 0usize);
    let (mut cur_parity_ok, mut cur_del_ok) = (0usize, 0usize);
    let (mut fast_ns, mut slow_ns) = (0u128, 0u128);
    let mut misses = Vec::new();

    for seed in SEEDS {
        // 1a: P0-A Mud (2,400 steps, paired enable_spatial_regimes=false ablation)
        let mut wm = ParticleEnv::new(seed ^ 0x1a, 0).with_mud_zone([1.0, 0.5], 1.5);
        let mut agm = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 0x1a));
        let mut agm_ab = RelationAgent::new(RelationConfig {
            enable_spatial_regimes: false,
            ..RelationConfig::continuous(4, 0, 5, 4, seed ^ 0x1a)
        });
        let (mut erm, mut prm, mut evm, mut evpm) =
            (seed ^ 0x101, seed ^ 0x102, seed ^ 0x103, seed ^ 0x104);
        let mut pam = None;
        for t in 0..2400usize {
            if t % 40 == 0 {
                wm.reset(unif_f64(&mut erm, -2.8, 2.8), unif_f64(&mut erm, -2.8, 2.8));
                agm.reset_episode();
                agm_ab.reset_episode();
                pam = None;
            }
            let st = wm.state;
            let a = (next_u32(&mut prm) % 5) as u16;
            let (nxt, _) = wm.step(a);
            let _ = agm.observe(&st, &[], pam, Some(a), Some(&nxt), true);
            let _ = agm_ab.observe(&st, &[], pam, Some(a), Some(&nxt), true);
            pam = Some(a);
        }
        let mr = agm.spatial_regime_count();
        mud_reg_ok += usize::from(mr >= 1);
        mud_regs_sum += mr;
        if mr == 0 {
            misses.push(format!("S112-1a(Mud) seed={seed}: regs=0"));
        }
        for _ in 0..12usize {
            let mut we = wm.clone();
            we.reset(unif_f64(&mut evm, -2.8, 2.8), unif_f64(&mut evm, -2.8, 2.8));
            let (mut pe, mut pe_ab) = (agm.clone(), agm_ab.clone());
            pe.reset_runtime();
            pe_ab.reset_runtime();
            let mut pae = None;
            for _ in 0..40usize {
                let st = we.state;
                let a = (next_u32(&mut evpm) % 5) as u16;
                let p1 = pe.step_frozen(&st, &[], pae, Some(a));
                let p2 = pe_ab.step_frozen(&st, &[], pae, Some(a));
                let (nxt, in_m) = we.step(a);
                if in_m {
                    mud_in_sq += sq_err(&p1.values, &nxt);
                    ab_in_sq += sq_err(&p2.values, &nxt);
                    mud_in_n += 1;
                } else {
                    mud_out_sq += sq_err(&p1.values, &nxt);
                    ab_out_sq += sq_err(&p2.values, &nxt);
                    mud_out_n += 1;
                }
                pae = Some(a);
            }
        }

        // 1b: P0-B Perm::Think monotonicity on Elastic Box Walls + mid-stream 180-deg inversion
        let mut wb = ParticleEnv::new(seed ^ 0x1b, 0).with_box_wall(3.0);
        let mut agb = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 0x1b));
        let (mut erb, mut prb) = (seed ^ 0x111, seed ^ 0x112);
        let mut pab = None;
        let (mut seed_forged, mut seed_think) = (0usize, 0usize);
        for t in 0..2800usize {
            if t == 2400 {
                wb.invert_thrusts();
            }
            if t % 40 == 0 {
                wb.reset(unif_f64(&mut erb, -2.8, 2.8), unif_f64(&mut erb, -2.8, 2.8));
                agb.reset_episode();
                pab = None;
            }
            let st = wb.state;
            let a = (next_u32(&mut prb) % 5) as u16;
            if agb.cont_perm_for(0, Some(a)) == Perm::Think {
                let qp = agb.query(&st, &[], pab, Some(a));
                let reg = agb.active_spatial_regime(&st, &[], pab, Some(a));
                if qp.perm != Perm::Think || reg.is_some() {
                    seed_forged += 1;
                }
                if t >= 2400 && agb.spatial_regime_count() >= 1 {
                    seed_think += 1;
                }
            }
            let (nxt, _) = wb.step(a);
            let _ = agb.observe(&st, &[], pab, Some(a), Some(&nxt), true);
            pab = Some(a);
        }
        p0b_forged += seed_forged;
        p0b_think_sum += seed_think;
        let ok_nv = agb.spatial_regime_count() >= 1 && seed_think >= 1;
        p0b_nonvac += usize::from(ok_nv);
        if seed_forged > 0 || !ok_nv {
            misses.push(format!(
                "S112-1b(P0-B) seed={seed}: forged={seed_forged} regs={} think={seed_think}",
                agb.spatial_regime_count()
            ));
        }

        // 1c: RuntimeCursor bit-exact parity & speedup on 4D delay=1 world
        let mut wc = ParticleEnv::new(seed ^ 0x1c, 1);
        let mut agc = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed ^ 0x1c));
        let (mut erc, mut prc) = (seed ^ 0x121, seed ^ 0x122);
        let mut pac = None;
        for t in 0..900usize {
            if t % 30 == 0 {
                wc.reset(unif_f64(&mut erc, -2.5, 2.5), unif_f64(&mut erc, -2.5, 2.5));
                agc.reset_episode();
                pac = None;
            }
            let st = wc.state;
            let a = (next_u32(&mut prc) % 5) as u16;
            let (nxt, _) = wc.step(a);
            let _ = agc.observe(&st, &[], pac, Some(a), Some(&nxt), true);
            pac = Some(a);
        }
        let m_before = agc.model_bytes().unwrap();
        let st0 = wc.state;
        let seqs: Vec<[u16; 3]> = (0..200usize)
            .map(|i| [(i % 5) as u16, ((i / 5) % 5) as u16, ((i / 25) % 5) as u16])
            .collect();
        let t0 = Instant::now();
        let mut fast_outs = Vec::with_capacity(seqs.len());
        for seq in &seqs {
            fast_outs.push(black_box(agc.rollout_frozen(&st0, &[], pac, seq)));
        }
        fast_ns += t0.elapsed().as_nanos();
        let t1 = Instant::now();
        let mut slow_outs = Vec::with_capacity(seqs.len());
        for seq in &seqs {
            let mut cl = agc.clone();
            let mut out = Vec::with_capacity(3);
            let (mut cs, mut cpa) = (st0.to_vec(), pac);
            for &a in seq {
                let p = cl.step_frozen(&cs, &[], cpa, Some(a));
                cs = p.values.clone();
                cpa = Some(a);
                out.push(p);
            }
            slow_outs.push(black_box(out));
        }
        slow_ns += t1.elapsed().as_nanos();
        let p_ok = fast_outs == slow_outs && agc.model_bytes().unwrap() == m_before;
        let d_ok = agc.inferred_action_delay() == 1;
        cur_parity_ok += usize::from(p_ok);
        cur_del_ok += usize::from(d_ok);
        if !p_ok || !d_ok {
            misses.push(format!(
                "S112-1c(Cursor) seed={seed}: parity={p_ok} del={}",
                agc.inferred_action_delay()
            ));
        }
    }

    let in_rmse = (mud_in_sq / mud_in_n.max(1) as f64).sqrt();
    let out_rmse = (mud_out_sq / mud_out_n.max(1) as f64).sqrt();
    let ab_in_rmse = (ab_in_sq / mud_in_n.max(1) as f64).sqrt();
    let ab_out_rmse = (ab_out_sq / mud_out_n.max(1) as f64).sqrt();
    let speedup = slow_ns as f64 / fast_ns.max(1) as f64;

    let pass_1a = mud_reg_ok >= 19 && in_rmse < ab_in_rmse && out_rmse < 0.65 * ab_out_rmse;
    let pass_1b = p0b_forged == 0 && p0b_nonvac >= 20;
    let pass_1c = cur_parity_ok == 24 && cur_del_ok >= 22 && speedup >= 5.0;
    let ok = pass_1a && pass_1b && pass_1c;
    println!(
        "[S112-1] P0 Regime/Think Integrity & RuntimeCursor: {}",
        if ok { "PASS" } else { "FAIL" }
    );
    println!(
        "  1a(Mud P0-A): {} | reg>=1={mud_reg_ok}/24 (need >=19, total_regs={mud_regs_sum}) | in_RMSE={in_rmse:.4} (ab {ab_in_rmse:.4}) | out_RMSE={out_rmse:.4} (ab {ab_out_rmse:.4}, ratio={:.3}x <=0.65x)",
        if pass_1a { "PASS" } else { "FAIL" },
        out_rmse / ab_out_rmse.max(1e-9),
    );
    println!(
        "  1b(Think P0-B): {} | forged={p0b_forged} (need 0) | nonvac={p0b_nonvac}/24 (need >=20, total_think_steps={p0b_think_sum})",
        if pass_1b { "PASS" } else { "FAIL" },
    );
    println!(
        "  1c(RuntimeCursor): {} | parity={cur_parity_ok}/24 (need 24/24) | del1={cur_del_ok}/24 (need >=22) | speedup={speedup:.1}x (need >=5.0x)",
        if pass_1c { "PASS" } else { "FAIL" },
    );
    for m in misses {
        println!("  miss: {m}");
    }
    ok
}

/// S112-2: Cold-Start Closed-Loop Pong from Raw 5D + Pure One-Sided Survival Feedback.
fn run_s112_2() -> bool {
    let (mut b_act, mut a_act, mut danger_blk) = (0usize, 0usize, 0usize);
    let (mut b_surv, mut a_surv, mut r_surv) = (0usize, 0usize, 0usize);
    let mut misses = Vec::new();

    for seed in SEEDS {
        let mut env_b = PongEnv::new(seed, 0.045, 0.07, 0, false);
        let mut env_a = env_b.clone();
        let cfg_b = PurposeConfig::new(5, 0, 3, seed);
        let mut cfg_a = cfg_b.clone();
        cfg_a.use_predicted_future = false;
        let mut ag_b = PurposeAgent::new(cfg_b);
        let mut ag_a = PurposeAgent::new(cfg_a);

        let (mut erb, mut prb) = (seed ^ 0x201, seed ^ 0x202);
        let (mut era, mut pra) = (erb, prb);
        let (mut pab, mut paa) = (None, None);
        for _ in 0..10000usize {
            let sb = env_b.obs();
            let ab = (next_u32(&mut prb) % 3) as u16;
            let eb = env_b.effort_of(ab);
            let (nb, _, _) = env_b.step(ab, &mut erb);
            let ub = if nb.is_none() { -1.0 } else { 0.0 };
            let _ = ag_b.observe_step(&sb, &[], pab, ab, nb.as_ref().map(|v| &v[..]), ub, eb, true);
            if nb.is_none() {
                ag_b.reset_episode();
                pab = None;
            } else {
                pab = Some(ab);
            }

            let sa = env_a.obs();
            let aa = (next_u32(&mut pra) % 3) as u16;
            let ea = env_a.effort_of(aa);
            let (na, _, _) = env_a.step(aa, &mut era);
            let ua = if na.is_none() { -1.0 } else { 0.0 };
            let _ = ag_a.observe_step(&sa, &[], paa, aa, na.as_ref().map(|v| &v[..]), ua, ea, true);
            if na.is_none() {
                ag_a.reset_episode();
                paa = None;
            } else {
                paa = Some(aa);
            }
        }
        let b_has = ag_b.cond_rel().active_geo_kind() == Some(GeoPredKind::SubspaceQuad)
            && ag_b
                .active_purposes()
                .iter()
                .any(|p| p.source == PurposeSource::Conditional && p.dir == PurposeDir::Approach);
        let a_has = ag_a
            .active_purposes()
            .iter()
            .any(|p| p.source == PurposeSource::Conditional && p.dir == PurposeDir::Approach);
        let d_blk = !ag_b
            .active_purposes()
            .iter()
            .any(|p| p.source == PurposeSource::DangerAvoid);
        b_act += usize::from(b_has);
        a_act += usize::from(a_has);
        danger_blk += usize::from(d_blk);

        let (mut evb, mut epb) = (seed ^ 0x211, seed ^ 0x212);
        let (mut eva, mut epa) = (evb, epb);
        let (mut evr, mut epr) = (evb, epb);
        let (sb, _, _) = eval_pong_survival(&ag_b, &env_b, 16, &mut evb, &mut epb);
        let (sa, _, _) = eval_pong_survival(&ag_a, &env_a, 16, &mut eva, &mut epa);
        let blank = PurposeAgent::new(PurposeConfig::new(5, 0, 3, seed ^ 99));
        let (sr, _, _) = eval_pong_survival(&blank, &env_b, 16, &mut evr, &mut epr);
        b_surv += sb;
        a_surv += sa;
        r_surv += sr;
        if !b_has || sb < 12 || !d_blk {
            misses.push(format!(
                "S112-2 seed={seed}: b_has={b_has} cond={:?} surv_B={sb}/16 surv_A={sa}/16 d_blk={d_blk}",
                ag_b.cond_rel().active_geo_kind(),
            ));
        }
    }

    let ok = b_act >= 20
        && b_surv >= 288
        && b_surv >= a_surv + 30
        && b_surv >= r_surv + 250
        && danger_blk == 24;
    println!(
        "[S112-2] Cold-Start One-Sided Pong (Scheme B vs A vs Rand): {}",
        if ok { "PASS" } else { "FAIL" }
    );
    println!(
        "  SchemeB: act={b_act}/24 (need >=20) surv={b_surv}/384 ({:.1}%, need >=75.0%) danger_blk={danger_blk}/24 (need 24/24)",
        100.0 * b_surv as f64 / 384.0,
    );
    println!(
        "  SchemeA: act={a_act}/24 surv={a_surv}/384 ({:.1}%, delta_B_vs_A={:+}) | Rand: surv={r_surv}/384 ({:.1}%)",
        100.0 * a_surv as f64 / 384.0,
        b_surv as isize - a_surv as isize,
        100.0 * r_surv as f64 / 384.0,
    );
    for m in misses {
        println!("  miss: {m}");
    }
    ok
}

/// S112-3: Keep-Physics-Fixed, Flip-Utility-Only (World / Relation-Definition / Purpose Separation).
fn run_s112_3() -> bool {
    let (mut ok_p1, mut ok_p2, mut world_exact, mut def_same) = (0usize, 0, 0, 0);
    let (mut both_n, mut cold_sum, mut flip_sum) = (0usize, 0usize, 0usize);
    let (mut p1_hits, mut p1_edges, mut p2_avoids, mut p2_edges, mut nf_hits, mut nf_edges) =
        (0usize, 0, 0, 0, 0, 0);
    let mut misses = Vec::new();

    for seed in SEEDS {
        let mut env = PongEnv::new(seed, 0.045, 0.07, 0, true);
        let mut ag = PurposeAgent::new(PurposeConfig::new(5, 0, 3, seed));
        let (mut er, mut pr) = (seed ^ 0x301, seed ^ 0x302);
        let mut pa = None;

        // Phase 1: 15,000 steps (+1 align, -1 miss, always_bounce = true)
        let mut p1_step = 15000usize;
        for step in 0..15000usize {
            let s = env.obs();
            let a = (next_u32(&mut pr) % 3) as u16;
            let eff = env.effort_of(a);
            let (nxt, aligned, edge) = env.step(a, &mut er);
            let u = if edge {
                if aligned { 1.0 } else { -1.0 }
            } else {
                0.0
            };
            let _ = ag.observe_step(&s, &[], pa, a, nxt.as_ref().map(|v| &v[..]), u, eff, true);
            pa = Some(a);
            if p1_step == 15000
                && ag.active_purposes().iter().any(|p| {
                    p.source == PurposeSource::Conditional && p.dir == PurposeDir::Approach
                })
            {
                p1_step = step;
            }
        }
        let cid_p1 = ag.cond_rel().active_concept_of_mode(0);
        let pred_p1_bytes = cid_p1
            .and_then(|c| ag.cond_rel().concept_predicate(c))
            .map(|p| save_bytes(&p).unwrap());
        let (h1, e1) = eval_edge_align(&ag, &env, seed ^ 0x311);
        p1_hits += h1;
        p1_edges += e1;
        let p1_pass = ag.cond_rel().active_geo_kind() == Some(GeoPredKind::SubspaceQuad)
            && ag
                .active_purposes()
                .iter()
                .any(|p| p.source == PurposeSource::Conditional && p.dir == PurposeDir::Approach)
            && e1 > 0
            && h1 * 100 >= e1 * 80;
        ok_p1 += usize::from(p1_pass);

        // Phase 2: Silent utility flip ONLY vs matched unflipped clone on identical trajectory
        let mut ag_nf = ag.clone();
        let rev_pre = ag.stats().purpose_revocations;
        let mut p2_step = 6000usize;
        for step in 0..6000usize {
            let s = env.obs();
            let a = (next_u32(&mut pr) % 3) as u16;
            let eff = env.effort_of(a);
            let (nxt, aligned, edge) = env.step(a, &mut er);
            let u_flip = if edge {
                if aligned { -1.0 } else { 1.0 }
            } else {
                0.0
            };
            let _ = ag.observe_step(
                &s,
                &[],
                pa,
                a,
                nxt.as_ref().map(|v| &v[..]),
                u_flip,
                eff,
                true,
            );
            let _ = ag_nf.observe_step(
                &s,
                &[],
                pa,
                a,
                nxt.as_ref().map(|v| &v[..]),
                -u_flip,
                eff,
                true,
            );
            pa = Some(a);
            if p2_step == 6000
                && ag
                    .active_purposes()
                    .iter()
                    .any(|p| p.source == PurposeSource::Conditional && p.dir == PurposeDir::Avoid)
            {
                p2_step = step;
            }
        }
        let cid_p2 = ag.cond_rel().active_concept_of_mode(0);
        let pred_p2_bytes = cid_p2
            .and_then(|c| ag.cond_rel().concept_predicate(c))
            .map(|p| save_bytes(&p).unwrap());
        let w_eq = ag.world().model_bytes().unwrap() == ag_nf.world().model_bytes().unwrap();
        let d_eq = cid_p1.is_some() && cid_p1 == cid_p2 && pred_p1_bytes == pred_p2_bytes;
        let (h2, e2) = eval_edge_align(&ag, &env, seed ^ 0x312);
        let (hnf, enf) = eval_edge_align(&ag_nf, &env, seed ^ 0x312);
        p2_avoids += e2.saturating_sub(h2);
        p2_edges += e2;
        nf_hits += hnf;
        nf_edges += enf;
        let rev_d = ag.stats().purpose_revocations.saturating_sub(rev_pre);
        let p2_pass = rev_d >= 1
            && ag
                .active_purposes()
                .iter()
                .any(|p| p.source == PurposeSource::Conditional && p.dir == PurposeDir::Avoid)
            && e2 > 0
            && (e2 - h2) * 100 >= e2 * 70
            && enf > 0
            && hnf * 100 >= enf * 80;
        ok_p2 += usize::from(p2_pass);
        world_exact += usize::from(w_eq);
        def_same += usize::from(d_eq);
        if p1_pass && p2_pass {
            both_n += 1;
            cold_sum += p1_step;
            flip_sum += p2_step;
        }
        if !p1_pass || !p2_pass || !w_eq || !d_eq {
            misses.push(format!(
                "S112-3 seed={seed}: p1={p1_pass}(st={p1_step},al={h1}/{e1}) p2={p2_pass}(st={p2_step},av={}/{e2},nf={hnf}/{enf},rev={rev_d}) w_eq={w_eq} d_eq={d_eq}",
                e2.saturating_sub(h2),
            ));
        }
    }

    let mean_cold = if both_n > 0 {
        cold_sum as f64 / both_n as f64
    } else {
        15000.0
    };
    let mean_flip = if both_n > 0 {
        flip_sum as f64 / both_n as f64
    } else {
        6000.0
    };
    let speed_ok = both_n > 0 && mean_flip <= 0.60 * mean_cold;
    let ok = ok_p1 >= 20 && ok_p2 >= 20 && world_exact == 24 && def_same >= 20 && speed_ok;
    println!(
        "[S112-3] Keep-Physics-Fixed, Flip-Utility-Only Separation: {}",
        if ok { "PASS" } else { "FAIL" }
    );
    println!(
        "  P1(Approach): {ok_p1}/24 (need >=20, align={p1_hits}/{p1_edges} [{:.1}%]) | P2(Avoid): {ok_p2}/24 (need >=20, avoid={p2_avoids}/{p2_edges} [{:.1}%] vs nf_align={nf_hits}/{nf_edges} [{:.1}%])",
        100.0 * p1_hits as f64 / p1_edges.max(1) as f64,
        100.0 * p2_avoids as f64 / p2_edges.max(1) as f64,
        100.0 * nf_hits as f64 / nf_edges.max(1) as f64,
    );
    println!(
        "  Invariance: world_exact={world_exact}/24 (need 24/24) def_same={def_same}/24 (need >=20) | steps: cold={mean_cold:.0} vs flip={mean_flip:.0} (ratio={:.3}x <=0.60x)",
        mean_flip / mean_cold.max(1.0),
    );
    for m in misses {
        println!("  miss: {m}");
    }
    ok
}

/// S112-4: Closed-Loop Sparse Goal Navigation, Silent g -> -g Relocation, delay=1 Rollout & WN Silence.
fn run_s112_4() -> bool {
    let (mut p1_ok, mut p2_ok, mut d1_ok, mut wn_ok) = (0usize, 0, 0, 0);
    let (mut p1_reach, mut p2_reach, mut d1_reach) = (0usize, 0, 0);
    let mut misses = Vec::new();

    for seed in SEEDS {
        let (mut er, mut pr) = (seed ^ 0x401, seed ^ 0x402);
        let mut goal = [0.0f64; 2];
        while (goal[0] * goal[0] + goal[1] * goal[1]).sqrt() < 1.0 {
            goal = [unif_f64(&mut er, -1.6, 1.6), unif_f64(&mut er, -1.6, 1.6)];
        }
        // 4a: Sparse goal P1 (3,200 steps) + silent g -> -g P2 (2,800 steps)
        let mut w = ParticleEnv::new(seed, 0).with_box_wall(3.8);
        let mut ag = PurposeAgent::new(PurposeConfig::new(4, 0, 5, seed));
        let mut pa = None;
        for t in 0..3200usize {
            if t % 40 == 0 {
                w.reset(unif_f64(&mut er, -3.0, 3.0), unif_f64(&mut er, -3.0, 3.0));
                ag.reset_episode();
                pa = None;
            }
            let s = w.state;
            let a = (next_u32(&mut pr) % 5) as u16;
            let eff = w.effort_of(a);
            let (nxt, _) = w.step(a);
            let u =
                f64::from(((nxt[0] - goal[0]).powi(2) + (nxt[1] - goal[1]).powi(2)).sqrt() < 0.85);
            let _ = ag.observe_step(&s, &[], pa, a, Some(&nxt), u, eff, true);
            pa = Some(a);
        }
        let r1 = eval_goal_reach(&ag, &w, goal, seed ^ 0x411);
        p1_reach += r1;
        let ok1 = r1 >= 12 && !ag.active_purposes().is_empty();
        p1_ok += usize::from(ok1);

        let new_goal = [-goal[0], -goal[1]];
        for t in 0..2800usize {
            if t % 40 == 0 {
                w.reset(unif_f64(&mut er, -3.0, 3.0), unif_f64(&mut er, -3.0, 3.0));
                ag.reset_episode();
                pa = None;
            }
            let s = w.state;
            let a = (next_u32(&mut pr) % 5) as u16;
            let eff = w.effort_of(a);
            let (nxt, _) = w.step(a);
            let u = f64::from(
                ((nxt[0] - new_goal[0]).powi(2) + (nxt[1] - new_goal[1]).powi(2)).sqrt() < 0.85,
            );
            let _ = ag.observe_step(&s, &[], pa, a, Some(&nxt), u, eff, true);
            pa = Some(a);
        }
        let r2 = eval_goal_reach(&ag, &w, new_goal, seed ^ 0x412);
        p2_reach += r2;
        let ok2 = r2 >= 12;
        p2_ok += usize::from(ok2);

        // 4b: delay=1 sparse goal (3,800 steps) via RuntimeCursor
        let mut wd1 = ParticleEnv::new(seed ^ 1, 1).with_box_wall(3.8);
        let mut ag1 = PurposeAgent::new(PurposeConfig::new(4, 0, 5, seed ^ 1));
        let (mut er1, mut pr1) = (seed ^ 0x421, seed ^ 0x422);
        let mut pa1 = None;
        for t in 0..3800usize {
            if t % 40 == 0 {
                wd1.reset(unif_f64(&mut er1, -3.0, 3.0), unif_f64(&mut er1, -3.0, 3.0));
                ag1.reset_episode();
                pa1 = None;
            }
            let s = wd1.state;
            let a = (next_u32(&mut pr1) % 5) as u16;
            let eff = wd1.effort_of(a);
            let (nxt, _) = wd1.step(a);
            let u =
                f64::from(((nxt[0] - goal[0]).powi(2) + (nxt[1] - goal[1]).powi(2)).sqrt() < 0.85);
            let _ = ag1.observe_step(&s, &[], pa1, a, Some(&nxt), u, eff, true);
            pa1 = Some(a);
        }
        let rd1 = eval_goal_reach(&ag1, &wd1, goal, seed ^ 0x413);
        d1_reach += rd1;
        let okd = rd1 >= 12 && ag1.world().inferred_action_delay() == 1;
        d1_ok += usize::from(okd);

        // 4c: 5% sparse unsolvable noise + 4D continuous white noise
        let mut ag_n = PurposeAgent::new(PurposeConfig::new(4, 0, 5, seed ^ 2));
        let (mut ern, mut prn) = (seed ^ 0x431, seed ^ 0x432);
        let mut pan = None;
        for _ in 0..1000usize {
            let s = [
                unif_f64(&mut ern, -2.0, 2.0),
                unif_f64(&mut ern, -2.0, 2.0),
                unif_f64(&mut ern, -2.0, 2.0),
                unif_f64(&mut ern, -2.0, 2.0),
            ];
            let nxt = [
                unif_f64(&mut ern, -2.0, 2.0),
                unif_f64(&mut ern, -2.0, 2.0),
                unif_f64(&mut ern, -2.0, 2.0),
                unif_f64(&mut ern, -2.0, 2.0),
            ];
            let a = (next_u32(&mut prn) % 5) as u16;
            let u = f64::from((next_u32(&mut ern) % 20) == 0);
            let _ = ag_n.observe_step(&s, &[], pan, a, Some(&nxt), u, 1.0, true);
            pan = Some(a);
        }
        let clean =
            ag_n.active_purposes().is_empty() && ag_n.query_action(&[0.0; 4], &[], pan).is_none();
        wn_ok += usize::from(clean);

        if !ok1 || !ok2 || !okd || !clean {
            misses.push(format!(
                "S112-4 seed={seed}: P1={r1}/16 P2={r2}/16 d1(del={})={rd1}/16 wn={clean}",
                ag1.world().inferred_action_delay(),
            ));
        }
    }

    let ok = p1_ok >= 19 && p2_ok >= 18 && d1_ok >= 18 && wn_ok >= 23;
    println!(
        "[S112-4] Closed-Loop Sparse Goal, Relocation, Delay=1 & WN Silence: {}",
        if ok { "PASS" } else { "FAIL" }
    );
    println!(
        "  4a(SparseGoal): P1={p1_ok}/24 (need >=19, reached={p1_reach}/384) | P2(g->-g)={p2_ok}/24 (need >=18, reached={p2_reach}/384)",
    );
    println!(
        "  4b(Delay=1): {d1_ok}/24 (need >=18, reached={d1_reach}/384) | 4c(5%-WN): {wn_ok}/24 (need >=23)",
    );
    for m in misses {
        println!("  miss: {m}");
    }
    ok
}

/// S112-5: P2 Timing / Lead-Time Boundary under Varied (ball_speed, paddle_speed, delay) + Effort Cost.
fn run_s112_5() -> bool {
    let regimes = [
        ("A_slow_ball_fast_pad_d0", 0.030, 0.090, 0usize),
        ("B_fast_ball_slow_pad_d0", 0.055, 0.045, 0usize),
        ("C_med_ball_med_pad_d1", 0.045, 0.070, 1usize),
    ];
    let mut engage_bx = [0.0f64; 3];
    let mut reg_pass = [false; 3];
    let mut lines = Vec::new();

    for (ri, &(label, bvx, pstep, delay)) in regimes.iter().enumerate() {
        let (mut lt_surv, mut al_surv, mut ls_surv) = (0usize, 0usize, 0usize);
        let (mut lt_eff, mut al_eff, mut ls_eff) = (0.0, 0.0, 0.0);
        let (mut eng_sum, mut eng_n, mut coast_tot) = (0.0, 0usize, 0usize);

        for seed in SEEDS {
            let mut env_lt = PongEnv::new(seed, bvx, pstep, delay, false);
            let mut env_al = env_lt.clone();
            let cfg_lt = PurposeConfig::new(5, 0, 3, seed);
            let mut cfg_al = cfg_lt.clone();
            cfg_al.enable_lead_time = false;
            let mut ag_lt = PurposeAgent::new(cfg_lt);
            let mut ag_al = PurposeAgent::new(cfg_al);
            let (mut er1, mut pr1) = (seed ^ 0x501, seed ^ 0x502);
            let (mut er2, mut pr2) = (er1, pr1);
            let (mut pa1, mut pa2) = (None, None);

            for _ in 0..8000usize {
                let s1 = env_lt.obs();
                let a1 = (next_u32(&mut pr1) % 3) as u16;
                let e1 = env_lt.effort_of(a1);
                let (n1, al1, ed1) = env_lt.step(a1, &mut er1);
                let u1 = if ed1 {
                    if al1 { 1.0 } else { -1.0 }
                } else {
                    0.0
                };
                let _ = ag_lt.observe_step(
                    &s1,
                    &[],
                    pa1,
                    a1,
                    n1.as_ref().map(|v| &v[..]),
                    u1,
                    e1,
                    true,
                );
                if n1.is_none() {
                    ag_lt.reset_episode();
                    pa1 = None;
                } else {
                    pa1 = Some(a1);
                }

                let s2 = env_al.obs();
                let a2 = (next_u32(&mut pr2) % 3) as u16;
                let e2 = env_al.effort_of(a2);
                let (n2, al2, ed2) = env_al.step(a2, &mut er2);
                let u2 = if ed2 {
                    if al2 { 1.0 } else { -1.0 }
                } else {
                    0.0
                };
                let _ = ag_al.observe_step(
                    &s2,
                    &[],
                    pa2,
                    a2,
                    n2.as_ref().map(|v| &v[..]),
                    u2,
                    e2,
                    true,
                );
                if n2.is_none() {
                    ag_al.reset_episode();
                    pa2 = None;
                } else {
                    pa2 = Some(a2);
                }
            }

            let (mut ev1, mut ep1) = (seed ^ 0x511, seed ^ 0x512);
            let (mut ev2, mut ep2) = (ev1, ep1);
            let (mut ev3, mut ep3) = (ev1, ep1);
            let (s_lt, e_lt, c_lt) = eval_pong_survival(&ag_lt, &env_lt, 16, &mut ev1, &mut ep1);
            let (s_al, e_al, _) = eval_pong_survival(&ag_al, &env_lt, 16, &mut ev2, &mut ep2);

            let coast_idx = env_lt.coast_action();
            let (mut s_ls, mut eff_ls_sum, mut steps_ls) = (0usize, 0.0, 0usize);
            for _ in 0..16usize {
                let mut e = env_lt.clone();
                e.serve(&mut ev3);
                let mut p = ag_al.clone();
                p.reset_runtime();
                let mut pa3 = None;
                let mut alive = true;
                for _ in 0..300usize {
                    let s = e.obs();
                    let a = if s[2] > 0.0 && s[0] >= 0.70 {
                        p.select_action_frozen(&s, &[], pa3)
                            .map_or((next_u32(&mut ep3) % 3) as u16, |d| d.action)
                    } else {
                        let _ = p.select_action_frozen(&s, &[], pa3);
                        coast_idx
                    };
                    eff_ls_sum += e.effort_of(a);
                    steps_ls += 1;
                    let (nxt, _, _) = e.step(a, &mut ev3);
                    pa3 = Some(a);
                    if nxt.is_none() {
                        alive = false;
                        break;
                    }
                }
                s_ls += usize::from(alive);
            }
            lt_surv += s_lt;
            al_surv += s_al;
            ls_surv += s_ls;
            lt_eff += e_lt;
            al_eff += e_al;
            ls_eff += eff_ls_sum / steps_ls.max(1) as f64;
            coast_tot += c_lt;

            let mut evm = seed ^ 0x521;
            let mut em = env_lt.clone();
            em.serve(&mut evm);
            let mut pm = ag_lt.clone();
            pm.reset_runtime();
            let mut pam = None;
            let mut engaged = false;
            for _ in 0..400usize {
                let s = em.obs();
                if s[2] < 0.0 {
                    engaged = false;
                }
                let a = if let Some(d) = pm.select_action_frozen(&s, &[], pam) {
                    if s[2] > 0.0 && !d.coasted_by_slack && !engaged {
                        eng_sum += s[0];
                        eng_n += 1;
                        engaged = true;
                    }
                    d.action
                } else {
                    coast_idx
                };
                let (nxt, _, _) = em.step(a, &mut evm);
                pam = Some(a);
                if nxt.is_none() {
                    pm.reset_runtime();
                    pam = None;
                    engaged = false;
                }
            }
        }

        let m_lt_eff = lt_eff / 24.0;
        let m_al_eff = al_eff / 24.0;
        let m_ls_eff = ls_eff / 24.0;
        let m_eng = eng_sum / eng_n.max(1) as f64;
        engage_bx[ri] = m_eng;

        let base_ok = lt_surv + 12 >= al_surv && m_lt_eff <= 0.90 * m_al_eff;
        let extra_ok = match ri {
            0 => m_lt_eff <= 0.75 * m_al_eff && lt_surv >= 288,
            1 => lt_surv >= ls_surv + 150,
            _ => lt_surv >= ls_surv + 150 && lt_surv >= 288,
        };
        reg_pass[ri] = base_ok && extra_ok;
        lines.push(format!(
            "  {label}: {} | LeadTime surv={lt_surv}/384 eff={m_lt_eff:.3} ({:.2}x AL) coast={coast_tot} engage_bx={m_eng:.3} | AlwaysAlign surv={al_surv}/384 eff={m_al_eff:.3} | LastSecond surv={ls_surv}/384 eff={m_ls_eff:.3}",
            if reg_pass[ri] { "PASS" } else { "FAIL" },
            m_lt_eff / m_al_eff.max(1e-9),
        ));
    }

    let shift_ok = engage_bx[0] > engage_bx[1] + 0.03;
    let ok = reg_pass[0] && reg_pass[1] && reg_pass[2] && shift_ok;
    println!(
        "[S112-5] P2 Timing / Lead-Time Boundary under Varied Physics & Effort: {}",
        if ok { "PASS" } else { "FAIL" }
    );
    for l in lines {
        println!("{l}");
    }
    println!(
        "  Adaptive shift: engage_bx_A={:.3} vs engage_bx_B={:.3} (delta={:+.3}, need >+0.030) => {}",
        engage_bx[0],
        engage_bx[1],
        engage_bx[0] - engage_bx[1],
        if shift_ok { "PASS" } else { "FAIL" },
    );
    ok
}

pub fn run_stage11_2() -> bool {
    println!("=== ISLA v2 Stage 11.2 Confirmatory Suite (24 unseen seeds 30200..=30223) ===");
    let s1 = run_s112_1();
    let s2 = run_s112_2();
    let s3 = run_s112_3();
    let s4 = run_s112_4();
    let s5 = run_s112_5();
    let passed =
        usize::from(s1) + usize::from(s2) + usize::from(s3) + usize::from(s4) + usize::from(s5);
    let all = s1 && s2 && s3 && s4 && s5;
    println!(
        "=== Stage 11.2 Summary: {} ({passed}/5) ===",
        if all { "ALL PASS" } else { "FAIL" }
    );
    all
}
