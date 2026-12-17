//! Stage 11.2 development probes (strictly on disjoint dev seeds `8400..=8499`,
//! with strict `env_rng` / `policy_rng` / `eval_rng` separation). Confirmatory seeds
//! (`30200..=30223`) are never touched here.

use isla_core::expr::next_u32;
use isla_core::{
    GeoPredKind, PurposeAgent, PurposeConfig, PurposeDir, PurposeSource, RelationAgent,
    RelationConfig, save_bytes,
};
use std::collections::VecDeque;

fn unif_f64(rng: &mut u64, lo: f64, hi: f64) -> f64 {
    let u = f64::from(next_u32(rng)) / f64::from(u32::MAX);
    lo + u * (hi - lo)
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

    /// Returns `(next_obs_opt, aligned_at_right, right_edge_event)`.
    /// When `!always_bounce` and `!aligned_at_right`, resets and returns `next_obs_opt = None`.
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

#[derive(Clone)]
struct ParticleGoalWorld {
    drag: f64,
    thrusts: [[f64; 2]; 5],
    delay: usize,
    state: [f64; 4],
    queue: VecDeque<u16>,
    box_wall: f64,
}

impl ParticleGoalWorld {
    fn new(seed: u64, delay: usize, box_wall: f64) -> Self {
        let mut r = seed ^ 0x1122_a11c;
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
            state: [0.0; 4],
            queue: VecDeque::new(),
            box_wall,
        }
    }

    fn reset(&mut self, px: f64, py: f64) {
        self.state = [px, py, 0.0, 0.0];
        self.queue.clear();
    }

    fn effort_of(&self, act: u16) -> f64 {
        let t = self.thrusts[(act as usize) % 5];
        f64::from(t[0].abs() + t[1].abs() > 1e-6)
    }

    fn step(&mut self, act: u16) -> [f64; 4] {
        self.queue.push_back(act);
        let eff = if self.queue.len() > self.delay {
            self.queue.pop_front()
        } else {
            None
        };
        let raw = eff.map_or([0.0, 0.0], |a| self.thrusts[(a as usize) % 5]);
        let mut vx = self.drag * self.state[2] + raw[0];
        let mut vy = self.drag * self.state[3] + raw[1];
        let mut px = self.state[0] + vx;
        let mut py = self.state[1] + vy;
        let lim = self.box_wall;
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
        self.state = [px, py, vx, vy];
        self.state
    }
}

fn eval_pong_survival(
    ag: &PurposeAgent,
    tmpl: &PongEnv,
    n_eps: usize,
    eval_rng: &mut u64,
    policy_rng: &mut u64,
) -> (usize, f64, usize) {
    let mut survived = 0usize;
    let mut effort_sum = 0.0;
    let mut steps_sum = 0usize;
    let mut coast_sum = 0usize;
    for _ in 0..n_eps {
        let mut env = tmpl.clone();
        env.serve(eval_rng);
        let mut p = ag.clone();
        p.reset_runtime();
        let mut pa = None;
        let mut ok = true;
        for _ in 0..300 {
            let s = env.obs();
            let dec = p.select_action_frozen(&s, &[], pa);
            let a = if let Some(d) = dec {
                coast_sum += usize::from(d.coasted_by_slack);
                d.action
            } else {
                (next_u32(policy_rng) % 3) as u16
            };
            effort_sum += env.effort_of(a);
            steps_sum += 1;
            let (nxt_opt, _, _) = env.step(a, eval_rng);
            pa = Some(a);
            if nxt_opt.is_none() {
                ok = false;
                break;
            }
        }
        survived += usize::from(ok);
    }
    (survived, effort_sum / steps_sum.max(1) as f64, coast_sum)
}

#[test]
fn stage11_2_dev0_cursor_parity_and_p0_monotonicity() {
    let seed = 8400u64;
    let mut w = ParticleGoalWorld::new(seed, 1, 3.0);
    let mut ag = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, seed));
    let (mut er, mut pr) = (seed ^ 0x11, seed ^ 0x22);
    let mut pa = None;
    for t in 0..700 {
        if t % 40 == 0 {
            w.reset(unif_f64(&mut er, -2.5, 2.5), unif_f64(&mut er, -2.5, 2.5));
            ag.reset_episode();
            pa = None;
        }
        let s = w.state;
        let a = (next_u32(&mut pr) % 5) as u16;
        let nxt = w.step(a);
        let _ = ag.observe(&s, &[], pa, Some(a), Some(&nxt), true);
        pa = Some(a);
    }
    assert_eq!(ag.inferred_action_delay(), 1);
    let m0 = ag.model_bytes().unwrap();
    let base_cur = ag.snapshot_runtime();
    let seq = [2u16, 4, 1, 0, 3];
    let ro = ag.rollout_frozen(&w.state, &[], pa, &seq);
    // Bit-exact comparison against full clone().step_frozen()
    let mut cl = ag.clone();
    let mut st = w.state.to_vec();
    let mut cpa = pa;
    for (k, &a) in seq.iter().enumerate() {
        let p = cl.step_frozen(&st, &[], cpa, Some(a));
        assert_eq!(ro[k].values, p.values);
        assert_eq!(ro[k].mode, p.mode);
        assert_eq!(ro[k].perm, p.perm);
        st = p.values;
        cpa = Some(a);
    }
    // Restore cursor parity + model_bytes invariance
    let mut ag2 = ag.clone();
    let _ = ag2.step_frozen(&w.state, &[], pa, Some(1));
    ag2.restore_runtime(&base_cur);
    assert_eq!(save_bytes(&ag2).unwrap(), save_bytes(&ag).unwrap());
    assert_eq!(ag.model_bytes().unwrap(), m0);
    println!("[DEV0] RuntimeCursor parity & delay=1 check: PASS");
}

#[test]
fn stage11_2_dev1_cold_start_pong_scheme_b_vs_a() {
    let (mut b_act, mut a_act) = (0usize, 0usize);
    let (mut b_surv, mut a_surv, mut r_surv) = (0usize, 0usize, 0usize);
    let mut danger_blocked = 0usize;

    for seed in 8410..=8415u64 {
        let mut env_b = PongEnv::new(seed, 0.045, 0.07, 0, false);
        let mut env_a = env_b.clone();
        let mut cfg_b = PurposeConfig::new(5, 0, 3, seed);
        cfg_b.enable_lead_time = false;
        let mut cfg_a = cfg_b.clone();
        cfg_a.use_predicted_future = false;
        let mut ag_b = PurposeAgent::new(cfg_b);
        let mut ag_a = PurposeAgent::new(cfg_a);

        let (mut erb, mut prb) = (seed ^ 0x101, seed ^ 0x201);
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
        let b_has = ag_b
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
        danger_blocked += usize::from(d_blk);

        let (mut evb, mut epb) = (seed ^ 0x301, seed ^ 0x401);
        let (mut eva, mut epa) = (evb, epb);
        let (sb, _, _) = eval_pong_survival(&ag_b, &env_b, 16, &mut evb, &mut epb);
        let (sa, _, _) = eval_pong_survival(&ag_a, &env_a, 16, &mut eva, &mut epa);
        let blank = PurposeAgent::new(PurposeConfig::new(5, 0, 3, seed ^ 99));
        let (mut evr, mut epr) = (seed ^ 0x301, seed ^ 0x401);
        let (sr, _, _) = eval_pong_survival(&blank, &env_b, 16, &mut evr, &mut epr);
        b_surv += sb;
        a_surv += sa;
        r_surv += sr;
        let cond_pred = ag_b
            .cond_rel()
            .active_concept_of_mode(0)
            .and_then(|c| ag_b.cond_rel().concept_predicate(c));
        let neg_pred = ag_b
            .neg_ctx()
            .active_concept_of_mode(0)
            .and_then(|c| ag_b.neg_ctx().concept_predicate(c));
        println!(
            "  [dev1 {seed}] B(cond_obs={}, neg={:?}, cond_rank={:?}, sign={:?}, dims={:?}, quad={:?}, lin={:?}, infos={:?}, surv={sb}/16) | A(cond_obs={}, cond_kind={:?}, surv={sa}/16) | rand={sr}/16",
            ag_b.stats().cond_observations,
            neg_pred.as_ref().map(|p| (&p.active_dims, &p.lin, p.bias)),
            cond_pred.as_ref().map(|p| p.quad.len()),
            cond_pred.as_ref().map(|p| p.sign),
            cond_pred.as_ref().map(|p| &p.active_dims),
            cond_pred.as_ref().map(|p| &p.quad),
            cond_pred.as_ref().map(|p| &p.lin),
            ag_b.purpose_infos(),
            ag_a.stats().cond_observations,
            ag_a.cond_rel().active_geo_kind(),
        );
    }
    println!(
        "[DEV1 SUMMARY] SchemeB: act={b_act}/6 surv={b_surv}/96 danger_blk={danger_blocked}/6 | SchemeA: act={a_act}/6 surv={a_surv}/96 | Rand: surv={r_surv}/96"
    );
    assert!(b_act >= 4 && danger_blocked == 6);
    assert!(b_surv > a_surv && b_surv > r_surv);
}

#[test]
fn stage11_2_dev2_physics_fixed_utility_flipped() {
    let (mut ok_p1, mut ok_p2, mut world_bit_exact, mut def_unchanged) = (0usize, 0, 0, 0);
    let (mut p1_align_sum, mut p2_avoid_sum) = (0usize, 0usize);
    let (mut flip_steps_sum, mut cold_steps_sum) = (0usize, 0usize);

    for seed in 8420..=8425u64 {
        let mut env = PongEnv::new(seed, 0.045, 0.07, 0, true);
        let mut ag = PurposeAgent::new(PurposeConfig::new(5, 0, 3, seed));
        let (mut er, mut pr) = (seed ^ 0x501, seed ^ 0x601);
        let mut pa = None;

        // Phase 1: reward align (+1), penalize miss (-1); physics always bounces!
        let mut p1_prom_step = 15000usize;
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
            if p1_prom_step == 15000
                && ag.active_purposes().iter().any(|p| {
                    p.source == PurposeSource::Conditional && p.dir == PurposeDir::Approach
                })
            {
                p1_prom_step = step;
            }
        }
        let cid_p1 = ag.cond_rel().active_concept_of_mode(0);
        let pred_p1 = cid_p1.and_then(|c| ag.cond_rel().concept_predicate(c));
        let pred_p1_bytes = pred_p1.as_ref().map(|p| save_bytes(p).unwrap());
        let p1_ok = ag.cond_rel().active_geo_kind() == Some(GeoPredKind::SubspaceQuad)
            && ag
                .active_purposes()
                .iter()
                .any(|p| p.source == PurposeSource::Conditional && p.dir == PurposeDir::Approach);
        ok_p1 += usize::from(p1_ok);

        let eval_edge_align =
            |agent: &PurposeAgent, tmpl: &PongEnv, ev_seed: u64| -> (usize, usize) {
                let mut e = tmpl.clone();
                let (mut evr, mut epr) = (ev_seed, ev_seed ^ 0x77);
                e.serve(&mut evr);
                let mut p = agent.clone();
                p.reset_runtime();
                let mut pa_e = None;
                let (mut hits, mut edges) = (0usize, 0usize);
                for _ in 0..1000 {
                    let s = e.obs();
                    let a = p
                        .select_action_frozen(&s, &[], pa_e)
                        .map_or((next_u32(&mut epr) % 3) as u16, |d| d.action);
                    let (_, aligned, edge) = e.step(a, &mut evr);
                    if edge {
                        edges += 1;
                        hits += usize::from(aligned);
                    }
                    pa_e = Some(a);
                }
                (hits, edges)
            };
        let (h1, e1) = eval_edge_align(&ag, &env, seed ^ 0x701);
        p1_align_sum += usize::from(e1 > 0 && h1 * 100 >= e1 * 80);

        // Phase 2: SILENT UTILITY FLIP ONLY vs matched unflipped clone on the exact same trajectory.
        let mut ag_noflip = ag.clone();
        let mut p2_flip_step = 6000usize;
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
            let u_same = -u_flip;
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
            let _ = ag_noflip.observe_step(
                &s,
                &[],
                pa,
                a,
                nxt.as_ref().map(|v| &v[..]),
                u_same,
                eff,
                true,
            );
            pa = Some(a);
            if p2_flip_step == 6000
                && ag
                    .active_purposes()
                    .iter()
                    .any(|p| p.source == PurposeSource::Conditional && p.dir == PurposeDir::Avoid)
            {
                p2_flip_step = step;
            }
        }
        let cid_p2 = ag.cond_rel().active_concept_of_mode(0);
        let pred_p2_bytes = cid_p2
            .and_then(|c| ag.cond_rel().concept_predicate(c))
            .map(|p| save_bytes(&p).unwrap());
        let w_exact = ag.world().model_bytes().unwrap() == ag_noflip.world().model_bytes().unwrap();
        let d_same = cid_p1.is_some() && cid_p1 == cid_p2 && pred_p1_bytes == pred_p2_bytes;
        let p2_ok = ag
            .active_purposes()
            .iter()
            .any(|p| p.source == PurposeSource::Conditional && p.dir == PurposeDir::Avoid);
        let (h2, e2) = eval_edge_align(&ag, &env, seed ^ 0x702);
        let (h2_nf, e2_nf) = eval_edge_align(&ag_noflip, &env, seed ^ 0x702);
        world_bit_exact += usize::from(w_exact);
        def_unchanged += usize::from(d_same);
        ok_p2 += usize::from(p2_ok);
        p2_avoid_sum += usize::from(e2 > 0 && (e2 - h2) * 100 >= e2 * 70);
        flip_steps_sum += p2_flip_step;
        cold_steps_sum += p1_prom_step;
        println!(
            "  [dev2 {seed}] P1(ok={p1_ok}, step={p1_prom_step}, cid1={cid_p1:?}, align={h1}/{e1}) -> P2(ok={p2_ok}, flip_step={p2_flip_step}, cid2={cid_p2:?}, avoid={}/{e2} vs nf_align={h2_nf}/{e2_nf}, w_exact={w_exact}, def_same={d_same}, rev={})",
            e2 - h2,
            ag.stats().purpose_revocations,
        );
    }
    println!(
        "[DEV2 SUMMARY] P1={ok_p1}/6 align80={p1_align_sum}/6 | P2={ok_p2}/6 avoid70={p2_avoid_sum}/6 | world_exact={world_bit_exact}/6 def_same={def_unchanged}/6 | mean_steps: cold={} vs flip={}",
        cold_steps_sum / 6,
        flip_steps_sum / 6,
    );
    assert!(ok_p1 >= 5 && ok_p2 >= 5 && world_bit_exact == 6 && def_unchanged >= 5);
}

#[test]
fn stage11_2_dev3_sparse_goal_closed_loop_delay_and_noise() {
    let (mut g_p1_ok, mut g_p2_ok, mut g_d1_ok, mut wn_clean) = (0usize, 0, 0, 0);

    for seed in 8430..=8435u64 {
        // 1. Closed-loop sparse goal + silent relocation g -> -g (100% default PurposeConfig!)
        let mut er = seed ^ 0x801;
        let mut pr = seed ^ 0x802;
        let mut goal = [0.0f64; 2];
        while (goal[0] * goal[0] + goal[1] * goal[1]).sqrt() < 1.0 {
            goal = [unif_f64(&mut er, -1.6, 1.6), unif_f64(&mut er, -1.6, 1.6)];
        }
        let mut w = ParticleGoalWorld::new(seed, 0, 3.8);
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
            let nxt = w.step(a);
            let u =
                f64::from(((nxt[0] - goal[0]).powi(2) + (nxt[1] - goal[1]).powi(2)).sqrt() < 0.85);
            let _ = ag.observe_step(&s, &[], pa, a, Some(&nxt), u, eff, true);
            pa = Some(a);
        }
        let eval_goal =
            |agent: &PurposeAgent, wt: &ParticleGoalWorld, tgt: [f64; 2], evs: u64| -> usize {
                let mut evr = evs;
                let mut epr = evs ^ 0x55;
                let mut reached = 0usize;
                for _ in 0..16 {
                    let mut e = wt.clone();
                    e.reset(unif_f64(&mut evr, -2.8, 2.8), unif_f64(&mut evr, -2.8, 2.8));
                    let mut p = agent.clone();
                    p.reset_runtime();
                    let mut pa_e = None;
                    for _ in 0..36 {
                        let s = e.state;
                        let a = p
                            .select_action_frozen(&s, &[], pa_e)
                            .map_or((next_u32(&mut epr) % 5) as u16, |d| d.action);
                        let nxt = e.step(a);
                        pa_e = Some(a);
                        if ((nxt[0] - tgt[0]).powi(2) + (nxt[1] - tgt[1]).powi(2)).sqrt() < 0.85 {
                            reached += 1;
                            break;
                        }
                    }
                }
                reached
            };
        let r1 = eval_goal(&ag, &w, goal, seed ^ 0x901);
        g_p1_ok += usize::from(r1 >= 12 && !ag.active_purposes().is_empty());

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
            let nxt = w.step(a);
            let u = f64::from(
                ((nxt[0] - new_goal[0]).powi(2) + (nxt[1] - new_goal[1]).powi(2)).sqrt() < 0.85,
            );
            let _ = ag.observe_step(&s, &[], pa, a, Some(&nxt), u, eff, true);
            pa = Some(a);
        }
        let r2 = eval_goal(&ag, &w, new_goal, seed ^ 0x902);
        g_p2_ok += usize::from(r2 >= 12);

        // 2. Delay=1 closed-loop sparse goal via RuntimeCursor (100% default PurposeConfig!)
        let mut wd1 = ParticleGoalWorld::new(seed ^ 1, 1, 3.8);
        let mut ag1 = PurposeAgent::new(PurposeConfig::new(4, 0, 5, seed ^ 1));
        let (mut er1, mut pr1) = (seed ^ 0x811, seed ^ 0x812);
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
            let nxt = wd1.step(a);
            let u =
                f64::from(((nxt[0] - goal[0]).powi(2) + (nxt[1] - goal[1]).powi(2)).sqrt() < 0.85);
            let _ = ag1.observe_step(&s, &[], pa1, a, Some(&nxt), u, eff, true);
            pa1 = Some(a);
        }
        let rd1 = eval_goal(&ag1, &wd1, goal, seed ^ 0x903);
        g_d1_ok += usize::from(rd1 >= 12 && ag1.world().inferred_action_delay() == 1);

        // 3. 5% sparse unsolvable noise + 4D continuous white noise -> 0 active purposes
        let mut ag_n = PurposeAgent::new(PurposeConfig::new(4, 0, 5, seed ^ 2));
        let (mut ern, mut prn) = (seed ^ 0x821, seed ^ 0x822);
        let mut pan = None;
        for _ in 0..1000 {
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
        wn_clean += usize::from(clean);
        println!(
            "  [dev3 {seed}] goal_P1={r1}/16 P2={r2}/16 | d1(del={})={rd1}/16 | wn_clean={clean}",
            ag1.world().inferred_action_delay(),
        );
    }
    println!(
        "[DEV3 SUMMARY] SparseGoal P1={g_p1_ok}/6 P2={g_p2_ok}/6 | Delay1={g_d1_ok}/6 | WN_clean={wn_clean}/6"
    );
    assert!(g_p1_ok >= 5 && g_p2_ok >= 5 && g_d1_ok >= 5 && wn_clean == 6);
}

#[test]
fn stage11_2_dev4_lead_time_timing_boundary() {
    // Compare Lead-Time vs Always-Align vs Last-Second across Slow-Ball/Fast-Paddle vs Fast-Ball/Slow-Paddle
    let cases = [
        ("slow_ball_fast_pad_d0", 0.030, 0.09, 0usize),
        ("fast_ball_slow_pad_d0", 0.055, 0.045, 0usize),
        ("med_ball_med_pad_d1", 0.045, 0.07, 1usize),
    ];
    for (label, bvx, pstep, delay) in cases {
        let (mut lt_surv, mut al_surv, mut ls_surv) = (0usize, 0usize, 0usize);
        let (mut lt_eff, mut al_eff, mut ls_eff) = (0.0, 0.0, 0.0);
        let (mut lt_coast, mut lt_engage_bx_sum, mut lt_engage_n) = (0usize, 0.0, 0usize);

        for seed in 8440..=8443u64 {
            let mut env = PongEnv::new(seed, bvx, pstep, delay, false);
            let cfg_lt = PurposeConfig::new(5, 0, 3, seed);
            let mut cfg_al = cfg_lt.clone();
            cfg_al.enable_lead_time = false;
            let mut ag_lt = PurposeAgent::new(cfg_lt);
            let (mut er, mut pr) = (seed ^ 0x911, seed ^ 0x912);
            let mut pa = None;
            for _ in 0..8000usize {
                let s = env.obs();
                let a = (next_u32(&mut pr) % 3) as u16;
                let eff = env.effort_of(a);
                let (nxt, aligned, edge) = env.step(a, &mut er);
                let u = if edge {
                    if aligned { 1.0 } else { -1.0 }
                } else {
                    0.0
                };
                let _ =
                    ag_lt.observe_step(&s, &[], pa, a, nxt.as_ref().map(|v| &v[..]), u, eff, true);
                if nxt.is_none() {
                    ag_lt.reset_episode();
                    pa = None;
                } else {
                    pa = Some(a);
                }
            }
            let mut env2 = PongEnv::new(seed, bvx, pstep, delay, false);
            let mut ag_al = PurposeAgent::new(cfg_al);
            let (mut er2, mut pr2) = (seed ^ 0x911, seed ^ 0x912);
            let mut pa2 = None;
            for _ in 0..8000usize {
                let s = env2.obs();
                let a = (next_u32(&mut pr2) % 3) as u16;
                let eff = env2.effort_of(a);
                let (nxt, aligned, edge) = env2.step(a, &mut er2);
                let u = if edge {
                    if aligned { 1.0 } else { -1.0 }
                } else {
                    0.0
                };
                let _ =
                    ag_al.observe_step(&s, &[], pa2, a, nxt.as_ref().map(|v| &v[..]), u, eff, true);
                if nxt.is_none() {
                    ag_al.reset_episode();
                    pa2 = None;
                } else {
                    pa2 = Some(a);
                }
            }

            let (mut ev1, mut ep1) = (seed ^ 0x931, seed ^ 0x941);
            let (mut ev2, mut ep2) = (ev1, ep1);
            let (mut ev3, mut ep3) = (ev1, ep1);
            let (s_lt, e_lt, c_lt) = eval_pong_survival(&ag_lt, &env, 16, &mut ev1, &mut ep1);
            let (s_al, e_al, _) = eval_pong_survival(&ag_al, &env, 16, &mut ev2, &mut ep2);
            // Fixed late-engagement baseline (`LastSecond`: coast unless ball approaching with bx >= 0.70)
            let coast_idx = (0..3u16).find(|&a| env.effort_of(a) == 0.0).unwrap_or(0);
            let (mut s_ls, mut eff_ls_sum, mut steps_ls) = (0usize, 0.0, 0usize);
            for _ in 0..16 {
                let mut e = env.clone();
                e.serve(&mut ev3);
                let mut p = ag_al.clone();
                p.reset_runtime();
                let mut pa3 = None;
                let mut alive = true;
                for _ in 0..300 {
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
            lt_coast += c_lt;

            let mut evm = seed ^ 0x951;
            let mut em = env.clone();
            em.serve(&mut evm);
            let mut pm = ag_lt.clone();
            pm.reset_runtime();
            let mut pam = None;
            let mut engaged_this_pass = false;
            for _ in 0..400 {
                let s = em.obs();
                if s[2] < 0.0 {
                    engaged_this_pass = false;
                }
                let dec = pm.select_action_frozen(&s, &[], pam);
                let a = if let Some(d) = dec {
                    if s[2] > 0.0 && !d.coasted_by_slack && !engaged_this_pass {
                        lt_engage_bx_sum += s[0];
                        lt_engage_n += 1;
                        engaged_this_pass = true;
                    }
                    d.action
                } else {
                    0
                };
                let (nxt, _, _) = em.step(a, &mut evm);
                pam = Some(a);
                if nxt.is_none() {
                    pm.reset_runtime();
                    pam = None;
                    engaged_this_pass = false;
                }
            }
        }
        println!(
            "[DEV4 {label}] LeadTime: surv={lt_surv}/64 eff={:.3} coast={lt_coast} engage_bx={:.3} | AlwaysAlign: surv={al_surv}/64 eff={:.3} | LastSecond: surv={ls_surv}/64 eff={:.3}",
            lt_eff / 4.0,
            lt_engage_bx_sum / lt_engage_n.max(1) as f64,
            al_eff / 4.0,
            ls_eff / 4.0,
        );
        assert!(lt_surv + 2 >= al_surv && lt_eff < al_eff * 0.92);
        if bvx > 0.04 {
            assert!(lt_surv > ls_surv);
        }
    }
}
