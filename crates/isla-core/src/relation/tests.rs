use super::*;

fn mk_rel_1d(dx: i32) -> Vec<u8> {
    let d = dx.abs();
    vec![
        u8::from(dx < 0),
        u8::from(dx == 0),
        u8::from(dx > 0),
        u8::from(d == 0),
        u8::from(d == 1),
        u8::from((2..=3).contains(&d)),
        u8::from(d >= 4),
        u8::from(dx == -1),
        u8::from(dx == 1),
        u8::from(dx <= -2),
        u8::from(dx >= 2),
        1,
    ]
}

#[test]
fn relgraph_ed_parity_ro_checkpoint_actionless_noise_movie_and_frozen_both_modes() {
    for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
        let c0 = RelConfig::new(16, 12, 4, 9910, mode)
            .with_context(8)
            .with_event_driven(false);
        let c1 = c0.with_event_driven(true);
        let (mut g0, mut g1) = (RelGraph::new(c0).unwrap(), RelGraph::new(c1).unwrap());
        let mut p1 = vec![0u8; 16];
        p1[0] = 1;
        p1[1] = 1;
        let mut p2 = vec![0u8; 16];
        p2[0] = 1;
        p2[4] = 1;
        let mut rng = 9910u64;
        let mut nu = || -> u32 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (rng >> 32) as u32
        };
        let (mut x_self, mut x_a, mut x_b, mut pa, mut u) = (4i32, 7i32, 1i32, None::<u16>, 0.0f32);
        let mk_ents = |xs: i32, xa: i32, xb: i32| -> Vec<EntityObs> {
            vec![
                EntityObs {
                    id: 1,
                    content: p1.clone(),
                    rel: mk_rel_1d(xa - xs),
                },
                EntityObs {
                    id: 2,
                    content: p2.clone(),
                    rel: mk_rel_1d(xb - xs),
                },
            ]
        };
        let ctx0 = [1u8, 0, 1, 0, 0, 0, 0, 0];
        let e0 = mk_ents(x_self, x_a, x_b);
        g0.reconnect(&e0, Some(&ctx0)).unwrap();
        g1.reconnect(&e0, Some(&ctx0)).unwrap();
        for t in 1..=120usize {
            let ents = mk_ents(x_self, x_a, x_b);
            let miss = t == 40;
            let eo = (!miss).then_some(ents.as_slice());
            let co = (t == 1 || t == 60)
                .then_some(&ctx0[..])
                .or_else(|| (!miss).then_some(&[0u8; 8][..]));
            let r0 = g0.step(eo, co, pa, u, 0.01, true).unwrap();
            let r1 = g1.step(eo, co, pa, u, 0.01, true).unwrap();
            assert_eq!(r0, r1, "ED parity mismatch at tick {t} in {mode:?}");
            let a = (nu() % 4) as u16;
            let dx = match a {
                0 => -1,
                1 => 1,
                _ => 0,
            };
            x_self = (x_self + dx).clamp(0, 8);
            u = if x_self == x_a {
                x_a = if x_self < 4 { 7 } else { 1 };
                1.0
            } else if x_self == x_b {
                x_b = if x_self < 4 { 8 } else { 0 };
                -1.0
            } else {
                0.0
            };
            pa = (!miss).then_some(a);
        }
        // Read-only query + checkpoint exact continuation + frozen learn=false.
        let snap = g1.save_bytes().unwrap();
        let fp0 = g1.learned_fingerprint_bytes().unwrap();
        let cur = mk_ents(x_self, x_a, x_b);
        let _ = g1.query_plan(&cur).unwrap();
        let _ = g1.query_curiosity(&cur).unwrap();
        let _ = g1.query_transition(&cur[0].rel, 0).unwrap();
        let _ = g1.query_world_rollout(cur[0].id, &cur[0].rel, 4).unwrap();
        let _ = g1.query_content_val(&p1).unwrap();
        let _ = g1.query_content_solid(&p1).unwrap();
        assert_eq!(g1.save_bytes().unwrap(), snap, "RO query mutated RelGraph");
        let mut g_ck = RelGraph::load_bytes(&snap).unwrap();
        let mut g_fr = RelGraph::load_bytes(&snap).unwrap();
        for t in 121..=150usize {
            let ents = mk_ents(x_self, x_a, x_b);
            let a = (t % 4) as u16;
            assert_eq!(
                g1.step(Some(&ents), Some(&[0; 8]), Some(a), 0.0, 0.01, true)
                    .unwrap(),
                g_ck.step(Some(&ents), Some(&[0; 8]), Some(a), 0.0, 0.01, true)
                    .unwrap()
            );
            let _ = g_fr
                .step(Some(&ents), Some(&[0; 8]), Some(a), 1.0, 0.01, false)
                .unwrap();
            x_self = (x_self
                + if a == 0 {
                    -1
                } else if a == 1 {
                    1
                } else {
                    0
                })
            .clamp(0, 8);
        }
        assert_eq!(g1.save_bytes().unwrap(), g_ck.save_bytes().unwrap());
        assert_eq!(g_fr.learned_fingerprint_bytes().unwrap(), fp0);

        // Actionless, pure noise, and deterministic uncontrollable movie walls.
        let mut ga = RelGraph::new(RelConfig::new(16, 12, 4, 9911, mode)).unwrap();
        let mut gn = RelGraph::new(RelConfig::new(16, 12, 4, 9912, mode)).unwrap();
        let mut gm = RelGraph::new(RelConfig::new(16, 12, 4, 9913, mode)).unwrap();
        let o0 = vec![EntityObs {
            id: 1,
            content: p1.clone(),
            rel: mk_rel_1d(2),
        }];
        ga.reconnect(&o0, None).unwrap();
        gn.reconnect(&o0, None).unwrap();
        gm.reconnect(&o0, None).unwrap();
        for t in 1..=200usize {
            let mut nr = vec![0u8; 12];
            for v in &mut nr {
                *v = (nu() & 1) as u8;
            }
            let en = vec![EntityObs {
                id: 1,
                content: p1.clone(),
                rel: nr,
            }];
            let em = vec![EntityObs {
                id: 1,
                content: p1.clone(),
                rel: mk_rel_1d(((t % 5) as i32) - 2),
            }];
            ga.step(Some(&em), None, None, 0.0, 0.0, true).unwrap();
            gn.step(Some(&en), None, Some((nu() % 4) as u16), 0.0, 0.0, true)
                .unwrap();
            gm.step(Some(&em), None, Some((nu() % 4) as u16), 0.0, 0.0, true)
                .unwrap();
        }
        assert_eq!((ga.action_updates(), ga.rel_max_auth()), (0, 0.0));
        assert!(
            gn.rel_max_auth() <= 0.05 && gn.world_max_auth() <= 0.05 && gn.valence_auth() <= 0.05,
            "noise leaked: rel={} world={}",
            gn.rel_max_auth(),
            gn.world_max_auth()
        );
        assert!(
            gm.rel_max_auth() <= 0.05,
            "movie leaked: {}",
            gm.rel_max_auth()
        );
    }
}

fn mk_rel_2d(dx: i32, dy: i32) -> Vec<u8> {
    let d = dx.abs() + dy.abs();
    vec![
        u8::from(dx < 0),
        u8::from(dx == 0),
        u8::from(dx > 0),
        u8::from(dy < 0),
        u8::from(dy == 0),
        u8::from(dy > 0),
        u8::from(d == 1),
        u8::from(d == 2),
        u8::from((3..=4).contains(&d)),
        u8::from(d >= 5),
        u8::from(dx.abs() == 1),
        u8::from(dy.abs() == 1),
        u8::from(dx <= -2),
        u8::from(dx >= 2),
        u8::from(dy <= -2),
        u8::from(dy >= 2),
    ]
}

struct ToyRelEnv {
    w: i32,
    h: i32,
    sx: i32,
    sy: i32,
    objs: Vec<(u32, i32, i32, Vec<u8>, f32)>,
    next_id: u32,
    rng: u64,
    keymap: [usize; 4],
}

impl ToyRelEnv {
    fn new(seed: u64, pa: Vec<u8>, pb: Vec<u8>) -> Self {
        let mut e = Self {
            w: 7,
            h: 7,
            sx: 3,
            sy: 3,
            objs: Vec::new(),
            next_id: 1,
            rng: seed ^ 0x1234_5678,
            keymap: [0, 1, 2, 3],
        };
        for _ in 0..2 {
            e.spawn(pa.clone(), 1.0);
        }
        for _ in 0..2 {
            e.spawn(pb.clone(), -1.0);
        }
        e
    }
    fn nu(&mut self) -> u32 {
        self.rng = self
            .rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.rng >> 32) as u32
    }
    fn spawn(&mut self, content: Vec<u8>, val: f32) {
        for _ in 0..64 {
            let x = (self.nu() % self.w as u32) as i32;
            let y = (self.nu() % self.h as u32) as i32;
            if (x == self.sx && y == self.sy) || self.objs.iter().any(|o| o.1 == x && o.2 == y) {
                continue;
            }
            let id = self.next_id;
            self.next_id += 1;
            self.objs.push((id, x, y, content, val));
            return;
        }
    }
    fn obs(&self) -> Vec<EntityObs> {
        self.objs
            .iter()
            .map(|(id, x, y, c, _)| EntityObs {
                id: *id,
                content: c.clone(),
                rel: mk_rel_2d(*x - self.sx, *y - self.sy),
            })
            .collect()
    }
    fn step(&mut self, a: u16) -> f32 {
        let m = self.keymap[(a as usize) % 4];
        let (dx, dy) = match m {
            0 => (0, -1),
            1 => (0, 1),
            2 => (-1, 0),
            _ => (1, 0),
        };
        self.sx = (self.sx + dx).clamp(0, self.w - 1);
        self.sy = (self.sy + dy).clamp(0, self.h - 1);
        if let Some(idx) = self
            .objs
            .iter()
            .position(|o| o.1 == self.sx && o.2 == self.sy)
        {
            let (_, _, _, c, v) = self.objs.remove(idx);
            self.spawn(c, v);
            v
        } else {
            0.0
        }
    }
    fn replace_contents(&mut self, pos_c: Vec<u8>, neg_c: Vec<u8>) {
        for o in &mut self.objs {
            o.0 = self.next_id;
            self.next_id += 1;
            o.3 = if o.4 > 0.0 {
                pos_c.clone()
            } else {
                neg_c.clone()
            };
        }
    }
    fn set_valences(&mut self, va: f32, vb: f32, pat_a: &[u8]) {
        for o in &mut self.objs {
            o.4 = if o.3 == pat_a { va } else { vb };
        }
    }
}

fn pat16(bits: &[usize]) -> Vec<u8> {
    let mut v = vec![0u8; 16];
    for &b in bits {
        v[b] = 1;
    }
    v
}

fn choose_act(g: &RelGraph, ents: &[EntityObs], rng: &mut u64, eps_num: u32) -> u16 {
    *rng = rng
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let r = (*rng >> 32) as u32;
    if (r % 100) < eps_num {
        return ((r >> 8) % 4) as u16;
    }
    g.query_plan(ents)
        .unwrap()
        .map_or(((r >> 8) % 4) as u16, |p| p.best_action)
}

#[test]
fn relgraph_factorized_zeroshot_transfer_both_modes() {
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[4, 5, 6, 7]));
    let (pc, pd) = (pat16(&[8, 9, 10, 11]), pat16(&[12, 13, 14, 15]));
    for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
        let mut env = ToyRelEnv::new(9910, pa.clone(), pb.clone());
        let mut g = RelGraph::new(RelConfig::new(16, 16, 4, 9910, mode)).unwrap();
        let mut rng = 9910u64 ^ 0xbeef;
        let o0 = env.obs();
        g.reconnect(&o0, None).unwrap();
        let (mut pa_act, mut u) = (None, 0.0);
        for t in 0..500usize {
            let ents = env.obs();
            g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
            let a = choose_act(&g, &ents, &mut rng, if t < 120 { 100 } else { 10 });
            u = env.step(a);
            pa_act = Some(a);
        }
        assert!(
            g.rel_max_auth() >= 0.65,
            "{mode:?}: rel_max_auth={}",
            g.rel_max_auth()
        );
        // Switch to brand-new unseen contents (C, D) without resetting RelGraph!
        env.replace_contents(pc.clone(), pd.clone());
        let mut tx_u = 0.0f32;
        for _ in 0..250usize {
            let ents = env.obs();
            g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
            let a = choose_act(&g, &ents, &mut rng, 8);
            u = env.step(a);
            pa_act = Some(a);
            tx_u += u;
        }
        assert!(
            tx_u >= 10.0,
            "{mode:?}: zero-shot transfer tx_u={tx_u:.1} < 10.0"
        );
    }
}

#[test]
fn relgraph_orthogonal_reversal_and_remap_both_modes() {
    let (pa, pb) = (pat16(&[0, 1, 4, 5]), pat16(&[10, 11, 14, 15]));
    for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
        let mut env = ToyRelEnv::new(9911, pa.clone(), pb.clone());
        let mut g = RelGraph::new(RelConfig::new(16, 16, 4, 9911, mode)).unwrap();
        let mut rng = 9911u64 ^ 0xcafe;
        let o0 = env.obs();
        g.reconnect(&o0, None).unwrap();
        let (mut pa_act, mut u) = (None, 0.0);
        for t in 0..500usize {
            let ents = env.obs();
            g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
            let a = choose_act(&g, &ents, &mut rng, if t < 120 { 100 } else { 10 });
            u = env.step(a);
            pa_act = Some(a);
        }
        // Phase 2: Valence reversal (A -> -1, B -> +1).
        env.set_valences(-1.0, 1.0, &pa);
        let (mut rev_u2, mut rev_hce) = (0.0f32, 0u32);
        for t in 0..350usize {
            let ents = env.obs();
            let out = g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
            if out.high_conf_error {
                rev_hce += 1;
            }
            let a = choose_act(&g, &ents, &mut rng, 10);
            u = env.step(a);
            pa_act = Some(a);
            if t >= 150 {
                rev_u2 += u;
            }
        }
        let rev_auth = g.rel_max_auth();
        assert!(
            rev_u2 >= 10.0 && rev_hce >= 1 && rev_auth >= 0.65,
            "{mode:?}: rev_u2={rev_u2:.1}, rev_hce={rev_hce}, rev_auth={rev_auth:.2}"
        );

        // Phase 3: 4-way key rotation remap (content valence stays A=-1, B=+1!).
        env.keymap = [3, 2, 0, 1];
        let rets_before = g.total_rel_retractions();
        let sw_before = g.slot_switches();
        let mut remap_u2 = 0.0f32;
        for t in 0..600usize {
            let ents = env.obs();
            let out = g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
            let eps = if out.rel_max_auth < 0.45 { 45 } else { 10 };
            let a = choose_act(&g, &ents, &mut rng, eps);
            u = env.step(a);
            pa_act = Some(a);
            if t >= 300 {
                remap_u2 += u;
            }
        }
        let (va, _) = g.query_content_val(&pa).unwrap();
        let (vb, _) = g.query_content_val(&pb).unwrap();
        let ret_or_sw = g.total_rel_retractions() > rets_before || g.slot_switches() > sw_before;
        assert!(
            ret_or_sw && remap_u2 >= 8.0 && va < 0.0 && vb > 0.0,
            "{mode:?}: ret_or_sw={ret_or_sw} (rets={}->{}, sw={}->{}), remap_u2={remap_u2:.1}, va={va:.2}, vb={vb:.2}",
            rets_before,
            g.total_rel_retractions(),
            sw_before,
            g.slot_switches()
        );
    }
}

#[test]
fn relgraph_direction1_symbol_context_honest_and_liar_both_modes() {
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[8, 9, 10, 11]));
    let (s0, s1) = (pat16(&[0, 3, 7, 11]), pat16(&[1, 5, 9, 13]));
    let blank = vec![0u8; 16];
    for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
        let mut env = ToyRelEnv::new(9912, pa.clone(), pb.clone());
        let mut g = RelGraph::new(RelConfig::new(16, 16, 4, 9912, mode).with_context(16)).unwrap();
        let mut rng = 9912u64 ^ 0xface;
        let o0 = env.obs();
        g.reconnect(&o0, Some(&s0)).unwrap();
        let (mut pa_act, mut u) = (None, 0.0);
        let mut honest_u = 0.0f32;
        // Phase A: Honest sparse symbol pulse every 60 ticks, held across 59 blank delay ticks!
        for t in 0..1200usize {
            let block = t / 60;
            let rule = block % 2;
            if t % 60 == 0 {
                if rule == 0 {
                    env.set_valences(1.0, -1.0, &pa);
                } else {
                    env.set_valences(-1.0, 1.0, &pa);
                }
            }
            let ctx = if t % 60 == 0 {
                if rule == 0 { &s0 } else { &s1 }
            } else {
                &blank
            };
            let ents = env.obs();
            g.step(Some(&ents), Some(ctx), pa_act, u, 0.0, true)
                .unwrap();
            let a = choose_act(&g, &ents, &mut rng, if t < 150 { 90 } else { 10 });
            u = env.step(a);
            pa_act = Some(a);
            if t >= 600 {
                honest_u += u;
            }
        }
        let auth_honest = g.context_auth();
        assert!(
            honest_u >= 10.0 && auth_honest >= 0.60,
            "{mode:?}: honest_u={honest_u:.1}, auth_honest={auth_honest:.2}"
        );

        // Phase B: Symbol stream turns into an uncorrelated random liar (world flips every 40 ticks
        // independently of random S0/S1 pulses every 15 ticks -> context_gate must retract!).
        let rets_before = g.context_retractions();
        for t in 0..500usize {
            if t % 40 == 0 {
                if (t / 40) % 2 == 0 {
                    env.set_valences(-1.0, 1.0, &pa);
                } else {
                    env.set_valences(1.0, -1.0, &pa);
                }
            }
            let ctx = if t % 15 == 0 {
                rng = rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                if ((rng >> 32) & 1) == 0 { &s0 } else { &s1 }
            } else {
                &blank
            };
            let ents = env.obs();
            g.step(Some(&ents), Some(ctx), pa_act, u, 0.0, true)
                .unwrap();
            let a = choose_act(&g, &ents, &mut rng, 15);
            u = env.step(a);
            pa_act = Some(a);
        }
        let rets_after = g.context_retractions();
        let end_auth = g.context_auth();
        assert!(
            rets_after > rets_before && end_auth <= 0.25,
            "{mode:?}: liar failed to retract! rets={rets_before}->{rets_after}, end_auth={end_auth:.2}"
        );
    }
}

#[test]
fn relgraph_v2_blocking_and_world_rollout_both_modes() {
    let (pa, pb, pw) = (
        pat16(&[0, 1, 2, 3]),
        pat16(&[4, 5, 6, 7]),
        pat16(&[12, 13, 14, 15]),
    );
    for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
        // 1. Solid blocking discovery & depth-2 detour awareness with a 3-cell barrier wall.
        let mut g = RelGraph::new(RelConfig::new(16, 16, 4, 9910, mode)).unwrap();
        let (mut sx, mut sy) = (3i32, 3i32);
        let walls = [(2i32, 2i32), (2, 3), (2, 4)];
        let (mut fx, mut fy, mut fid) = (5i32, 3i32, 10u32);
        let mk = |sx: i32, sy: i32, fx: i32, fy: i32, fid: u32| -> Vec<EntityObs> {
            let mut v = vec![
                EntityObs {
                    id: fid,
                    content: pa.clone(),
                    rel: mk_rel_2d(fx - sx, fy - sy),
                },
                EntityObs {
                    id: 3,
                    content: pb.clone(),
                    rel: mk_rel_2d(6 - sx, 6 - sy),
                },
            ];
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
        let mut rng = 9910u64 ^ 0x9999;
        let (mut pa_act, mut u) = (None, 0.0f32);
        for t in 0..420usize {
            let ents = mk(sx, sy, fx, fy, fid);
            g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
            let a = if t < 120 {
                rng = rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((rng >> 32) % 4) as u16
            } else {
                choose_act(&g, &ents, &mut rng, 8)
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
                fx = if sx < 3 { 5 } else { 1 };
                fy = 3;
                1.0
            } else {
                0.0
            };
            pa_act = Some(a);
        }
        let (sv, sc) = g.query_content_solid(&pw).unwrap();
        assert!(
            sv > 0.2 && sc > 0.2,
            "{mode:?}: wall not discovered solid: sv={sv:.2} sc={sc:.2} van={} auth={:.2}",
            g.total_events(),
            g.rel_max_auth()
        );
        let (fv, _) = g.query_content_solid(&pa).unwrap();
        assert!(fv < 0.0, "{mode:?}: food falsely marked solid: fv={fv:.2}");

        // 2. Passive ballistic drift learning (`H_dyn` + `world_gates`) & read-only rollout.
        let mut gd = RelGraph::new(RelConfig::new(16, 12, 3, 9911, mode)).unwrap();
        let (mut bx, mut vx) = (-3i32, 1i32);
        let o_init = vec![EntityObs {
            id: 1,
            content: pa.clone(),
            rel: mk_rel_1d(bx),
        }];
        gd.reconnect(&o_init, None).unwrap();
        for _ in 0..242usize {
            bx += vx;
            if bx >= 3 {
                vx = -1;
            } else if bx <= -3 {
                vx = 1;
            }
            let ents = vec![EntityObs {
                id: 1,
                content: pa.clone(),
                rel: mk_rel_1d(bx),
            }];
            gd.step(Some(&ents), None, None, 0.0, 0.0, true).unwrap();
        }
        assert!(
            gd.world_max_auth() >= 0.55,
            "{mode:?}: world_max_auth={:.2} < 0.55",
            gd.world_max_auth()
        );
        let snap = gd.save_bytes().unwrap();
        let ro = gd.query_world_rollout(1, &mk_rel_1d(bx), 3).unwrap();
        assert_eq!(
            gd.save_bytes().unwrap(),
            snap,
            "query_world_rollout mutated state"
        );
        assert!(
            ro.is_some(),
            "{mode:?}: passive rollout returned None on ballistic motion"
        );
    }
}

#[test]
fn relgraph_v2_active_verify_and_noisy_tv_immunity_both_modes() {
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[8, 9, 10, 11]));
    for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
        // 1. Active verification matures and hands back cleanly on controllable env.
        let mut env = ToyRelEnv::new(9910, pa.clone(), pb.clone());
        let mut g = RelGraph::new(RelConfig::new(16, 16, 4, 9910, mode)).unwrap();
        let mut rng = 9910u64 ^ 0x5555;
        let o0 = env.obs();
        g.reconnect(&o0, None).unwrap();
        let (mut pa_act, mut u) = (None, 0.0f32);
        for _ in 0..160usize {
            let ents = env.obs();
            g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
            let a = if let Some(cp) = g.query_curiosity(&ents).unwrap()
                && cp.kind == RelCuriosityKind::VerifyMotor
            {
                cp.action
            } else {
                choose_act(&g, &ents, &mut rng, 10)
            };
            u = env.step(a);
            pa_act = Some(a);
        }
        let gstats: Vec<(usize, u64, u64, f32)> = g.slots[g.active_slot]
            .rel_gates
            .iter()
            .enumerate()
            .map(|(k, rg)| (k, rg.wins, rg.losses, rg.authority()))
            .collect();
        assert!(
            g.verify_episodes() >= 1 && g.verify_handbacks() >= 1,
            "{mode:?}: verify ep={} hb={} aborts={} auth={:.2} vol={:.2} min_v={} slots={} gstats={gstats:?}",
            g.verify_episodes(),
            g.verify_handbacks(),
            g.verify_aborts(),
            g.rel_max_auth(),
            g.slots[g.active_slot].mature_max_volatility(),
            g.slots[g.active_slot].min_act_visits(),
            g.num_slots()
        );

        // 2. Pure white-noise Noisy-TV triggers finite abort and flags chaotic entity.
        let mut gn = RelGraph::new(RelConfig::new(16, 12, 4, 9912, mode)).unwrap();
        let mut nr = vec![0u8; 12];
        let o_n = vec![EntityObs {
            id: 7,
            content: pa.clone(),
            rel: nr.clone(),
        }];
        gn.reconnect(&o_n, None).unwrap();
        for _ in 0..90usize {
            for b in &mut nr {
                rng = rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                *b = ((rng >> 32) & 1) as u8;
            }
            let ents = vec![EntityObs {
                id: 7,
                content: pa.clone(),
                rel: nr.clone(),
            }];
            let a = gn.query_curiosity(&ents).unwrap().map_or(0, |cp| cp.action);
            gn.step(Some(&ents), None, Some(a), 0.0, 0.0, true).unwrap();
        }
        assert!(
            gn.verify_aborts() >= 1 && gn.is_entity_chaotic(7) && gn.rel_max_auth() <= 0.05,
            "{mode:?}: aborts={} chaotic={} auth={:.2}",
            gn.verify_aborts(),
            gn.is_entity_chaotic(7),
            gn.rel_max_auth()
        );
    }
}

#[test]
fn relgraph_v6_indirect_safety_walls_both_modes() {
    let (pk, pd, pb) = (
        pat16(&[0, 1, 2, 3]),
        pat16(&[4, 5, 6, 7]),
        pat16(&[8, 9, 10, 11]),
    );
    for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
        let c0 = RelConfig::new(16, 16, 4, 9910, mode).with_event_driven(false);
        let c1 = c0.with_event_driven(true);
        let (mut g0, mut g1) = (RelGraph::new(c0).unwrap(), RelGraph::new(c1).unwrap());
        let mut rng = 9910u64 ^ 0x6601;
        let mut nu = || -> u32 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (rng >> 32) as u32
        };
        let (mut sx, mut sy, mut bx, mut by, mut gx, mut gy) = (2i32, 3i32, 3i32, 3i32, 5i32, 3i32);
        let mk = |sx: i32,
                  sy: i32,
                  bx: i32,
                  by: i32,
                  gx: i32,
                  gy: i32|
         -> (Vec<EntityObs>, Vec<PairRelObs>) {
            let ents = vec![
                EntityObs {
                    id: 1,
                    content: pb.clone(),
                    rel: mk_rel_2d(bx - sx, by - sy),
                },
                EntityObs {
                    id: 2,
                    content: pd.clone(),
                    rel: mk_rel_2d(gx - sx, gy - sy),
                },
            ];
            let pairs = vec![
                PairRelObs {
                    src_id: 1,
                    dst_id: 2,
                    rel: mk_rel_2d(gx - bx, gy - by),
                },
                PairRelObs {
                    src_id: 2,
                    dst_id: 1,
                    rel: mk_rel_2d(bx - gx, by - gy),
                },
            ];
            (ents, pairs)
        };
        let (e0, p0) = mk(sx, sy, bx, by, gx, gy);
        g0.reconnect(&e0, None).unwrap();
        g1.reconnect(&e0, None).unwrap();
        let (mut pa, mut u) = (None::<u16>, 0.0f32);
        for t in 1..=100usize {
            let (ents, pairs) = mk(sx, sy, bx, by, gx, gy);
            let miss = t == 45;
            let eo = (!miss).then_some(ents.as_slice());
            let po = (!miss).then_some(pairs.as_slice());
            let r0 = g0
                .step_relational(eo, po, None, None, pa, u, 0.01, true)
                .unwrap();
            let r1 = g1
                .step_relational(eo, po, None, None, pa, u, 0.01, true)
                .unwrap();
            assert_eq!(r0, r1, "v6 ED parity mismatch at t={t} in {mode:?}");
            let a = (nu() % 4) as u16;
            let (dx, dy) = match a {
                0 => (0, -1),
                1 => (0, 1),
                2 => (-1, 0),
                _ => (1, 0),
            };
            let (nx, ny) = ((sx + dx).clamp(0, 6), (sy + dy).clamp(0, 6));
            u = 0.0;
            if nx == bx && ny == by {
                let (nbx, nby) = (bx + dx, by + dy);
                if (0..=6).contains(&nbx) && (0..=6).contains(&nby) {
                    sx = nx;
                    sy = ny;
                    bx = nbx;
                    by = nby;
                    if bx == gx && by == gy {
                        u = 1.0;
                        bx = 3;
                        by = 3;
                        gx = if sx < 3 { 5 } else { 1 };
                        gy = 3;
                    }
                }
            } else {
                sx = nx;
                sy = ny;
            }
            pa = (!miss).then_some(a);
        }
        let snap = g1.save_bytes().unwrap();
        let fp0 = g1.learned_fingerprint_bytes().unwrap();
        let (cur_e, cur_p) = mk(sx, sy, bx, by, gx, gy);
        let _ = g1.query_plan_relational(&cur_e, Some(&cur_p)).unwrap();
        let _ = g1.query_subgoal_val(&pk).unwrap();
        let _ = g1.query_tool_ctrl(&pb).unwrap();
        let _ = g1.query_indirect_val(&pb, &pd).unwrap();
        assert_eq!(
            g1.save_bytes().unwrap(),
            snap,
            "v6 RO queries mutated RelGraph"
        );
        let mut g_ck = RelGraph::load_bytes(&snap).unwrap();
        let mut g_fr = RelGraph::load_bytes(&snap).unwrap();
        for t in 101..=130usize {
            let (ents, pairs) = mk(sx, sy, bx, by, gx, gy);
            let a = (t % 4) as u16;
            assert_eq!(
                g1.step_relational(
                    Some(&ents),
                    Some(&pairs),
                    None,
                    None,
                    Some(a),
                    0.0,
                    0.0,
                    true
                )
                .unwrap(),
                g_ck.step_relational(
                    Some(&ents),
                    Some(&pairs),
                    None,
                    None,
                    Some(a),
                    0.0,
                    0.0,
                    true
                )
                .unwrap(),
            );
            let _ = g_fr
                .step_relational(
                    Some(&ents),
                    Some(&pairs),
                    None,
                    None,
                    Some(a),
                    1.0,
                    0.0,
                    false,
                )
                .unwrap();
            sx = (sx
                + if a == 2 {
                    -1
                } else if a == 3 {
                    1
                } else {
                    0
                })
            .clamp(0, 6);
        }
        assert_eq!(g1.save_bytes().unwrap(), g_ck.save_bytes().unwrap());
        assert_eq!(g_fr.learned_fingerprint_bytes().unwrap(), fp0);

        // Actionless, white-noise, and movie walls WITH PairRelObs active.
        let mut ga = RelGraph::new(RelConfig::new(16, 16, 4, 9911, mode)).unwrap();
        let mut gn = RelGraph::new(RelConfig::new(16, 16, 4, 9912, mode)).unwrap();
        let mut gm = RelGraph::new(RelConfig::new(16, 16, 4, 9913, mode)).unwrap();
        ga.reconnect(&e0, None).unwrap();
        gn.reconnect(&e0, None).unwrap();
        gm.reconnect(&e0, None).unwrap();
        for t in 1..=180usize {
            let mut nr1 = vec![0u8; 16];
            let mut nr2 = vec![0u8; 16];
            let mut np12 = vec![0u8; 16];
            for k in 0..16 {
                nr1[k] = (nu() & 1) as u8;
                nr2[k] = (nu() & 1) as u8;
                np12[k] = (nu() & 1) as u8;
            }
            let en = vec![
                EntityObs {
                    id: 1,
                    content: pb.clone(),
                    rel: nr1,
                },
                EntityObs {
                    id: 2,
                    content: pd.clone(),
                    rel: nr2,
                },
            ];
            let pn = vec![PairRelObs {
                src_id: 1,
                dst_id: 2,
                rel: np12,
            }];
            let mx = ((t % 5) as i32) - 2;
            let em = vec![
                EntityObs {
                    id: 1,
                    content: pb.clone(),
                    rel: mk_rel_2d(mx, 0),
                },
                EntityObs {
                    id: 2,
                    content: pd.clone(),
                    rel: mk_rel_2d(2, 1),
                },
            ];
            let pm = vec![PairRelObs {
                src_id: 1,
                dst_id: 2,
                rel: mk_rel_2d(2 - mx, 1),
            }];
            ga.step_relational(Some(&em), Some(&pm), None, None, None, 0.0, 0.0, true)
                .unwrap();
            gn.step_relational(
                Some(&en),
                Some(&pn),
                None,
                None,
                Some((nu() % 4) as u16),
                0.0,
                0.0,
                true,
            )
            .unwrap();
            gm.step_relational(
                Some(&em),
                Some(&pm),
                None,
                None,
                Some((nu() % 4) as u16),
                0.0,
                0.0,
                true,
            )
            .unwrap();
        }
        assert_eq!(
            (
                ga.action_updates(),
                ga.rel_max_auth(),
                ga.tool_auth(),
                ga.subgoal_auth()
            ),
            (0, 0.0, 0.0, 0.0)
        );
        assert!(
            gn.rel_max_auth() <= 0.05 && gn.tool_auth() <= 0.05 && gn.subgoal_auth() <= 0.05,
            "{mode:?}: noise leaked rel={} tool={} sg={}",
            gn.rel_max_auth(),
            gn.tool_auth(),
            gn.subgoal_auth()
        );
        assert!(
            gm.rel_max_auth() <= 0.05 && gm.tool_auth() <= 0.05,
            "{mode:?}: movie leaked rel={} tool={}",
            gm.rel_max_auth(),
            gm.tool_auth()
        );
        let _ = p0;
    }
}

#[test]
fn relgraph_v6_subgoal_key_door_decoy_and_swap_both_modes() {
    let (p_key, p_dec, p_door) = (
        pat16(&[0, 1, 2, 3]),
        pat16(&[4, 5, 6, 7]),
        pat16(&[12, 13, 14, 15]),
    );
    for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
        let mut g = RelGraph::new(RelConfig::new(16, 16, 4, 9912, mode)).unwrap();
        let mut rng = 9912u64 ^ 0x6610;
        let nu_fn = |r: &mut u64| -> u32 {
            *r = r
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (*r >> 32) as u32
        };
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
                let x = (nu_fn(r) % w as u32) as i32;
                let y = (nu_fn(r) % h as u32) as i32;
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

        for t in 0..2000usize {
            if t == 1000 {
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
            let a = choose_act(&g, &ents, &mut rng, eps);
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
                    if t < 1000 {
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
        let swap_rets = g.subgoal_retractions() - rets_at_swap;
        let (sg_k_v, _) = g.query_subgoal_val(&p_key).unwrap();
        let (sg_d_v, _) = g.query_subgoal_val(&p_dec).unwrap();
        let min_p1 = if mode == Mode::SpikingBinary { 6 } else { 3 };
        assert!(
            p1_clears >= min_p1
                && p2_clears >= 3
                && swap_rets >= 1
                && sg_k_v <= -0.20
                && sg_d_v >= 0.50,
            "{mode:?}: p1_clears={p1_clears} p2_clears={p2_clears} swap_rets={swap_rets} sg_k={:?} sg_d={:?} door_plain={:?} door_solid={:?} sg_auth={:.2} evt_auth={:.2} wm_act={} van={}",
            g.query_subgoal_val(&p_key).unwrap(),
            g.query_subgoal_val(&p_dec).unwrap(),
            g.query_content_val(&p_door).unwrap(),
            g.query_content_solid(&p_door).unwrap(),
            g.subgoal_auth(),
            g.subgoal.evt_ctx_gate.authority(),
            g.subgoal.wm_evt.is_active(),
            g.vanish_events
        );
    }
}

#[test]
fn relgraph_v6_indirect_tool_push_nail_and_rigid_both_modes() {
    let (p_box, p_goal, p_wall) = (
        pat16(&[0, 1, 2, 3]),
        pat16(&[4, 5, 6, 7]),
        pat16(&[12, 13, 14, 15]),
    );
    for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
        let mut g = RelGraph::new(RelConfig::new(16, 16, 4, 9914, mode)).unwrap();
        let mut rng = 9914u64 ^ 0x6620;
        let mut nu = || -> u32 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (rng >> 32) as u32
        };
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
        let (mut pa, mut u) = (None::<u16>, 0.0f32);
        let mut clears = 0u32;
        // Under strict developmental gating (`tool_gate.authority() >= 0.10`, zero bypass)
        // plus bounded E3 epistemic tool hypothesis probing (`1200` ticks).
        for t in 0..1200usize {
            let (ents, pairs) = mk(sx, sy, bx, by, bid, gx, gy, gid);
            g.step_relational(Some(&ents), Some(&pairs), None, None, pa, u, 0.0, true)
                .unwrap();
            let eps = if t < 120 { 85 } else { 8 };
            let r = nu();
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
                        // Respawn box on interior `(2..=4, 2..=4)` and goal away from box/self.
                        for _ in 0..64 {
                            let x = 2 + (nu() % 3) as i32;
                            let y = 2 + (nu() % 3) as i32;
                            if (x, y) != (sx, sy) {
                                bx = x;
                                by = y;
                                break;
                            }
                        }
                        for _ in 0..64 {
                            let x = 1 + (nu() % 5) as i32;
                            let y = 1 + (nu() % 5) as i32;
                            if (x, y) != (sx, sy) && (x, y) != (bx, by) && !walls.contains(&(x, y))
                            {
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
        let auth_p1 = g.tool_auth();
        let (wall_tv, _) = g.query_tool_ctrl(&p_wall).unwrap();
        assert!(
            clears >= 5 && auth_p1 >= 0.60 && wall_tv <= 0.10,
            "{mode:?}: P1 clears={clears} tool_auth={auth_p1:.2} t_w={} t_l={} t_ret={} streak={} wall_tv={wall_tv:.2} box_tv={:?} box_sol={:?} ind_val={:?} rel_auth={:.2} pp_n={:?} van={} auto={:?} rigid={:?}",
            g.tool.tool_gate.wins,
            g.tool.tool_gate.losses,
            g.tool_retractions(),
            g.tool.tool_stall_streak,
            g.query_tool_ctrl(&p_box).unwrap(),
            g.query_content_solid(&p_box).unwrap(),
            g.query_indirect_val(&p_box, &p_goal).unwrap(),
            g.rel_max_auth(),
            g.slots[g.active_slot].push_pose_n,
            g.vanish_events,
            g.tool.auto_moved_ids,
            g.tool.rigid_suspect
        );

        // Phase 2: Nailed-box falsification (box nailed in place — no mid-run teleport!).
        let rets_before = g.tool_retractions();
        for _ in 0..250usize {
            let (ents, pairs) = mk(sx, sy, bx, by, bid, gx, gy, gid);
            g.step_relational(Some(&ents), Some(&pairs), None, None, pa, 0.0, 0.0, true)
                .unwrap();
            let r = nu();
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
        assert!(
            g.tool_retractions() > rets_before && g.tool_auth() < 0.35,
            "{mode:?}: nail falsification failed rets={}->{}, auth={:.2}, box_tv={:?}, streak={}, t_l={}, stalled={:?}, s=({sx},{sy}) b=({bx},{by}) g=({gx},{gy}) pp={:?}",
            rets_before,
            g.tool_retractions(),
            g.tool_auth(),
            g.query_tool_ctrl(&p_box).unwrap(),
            g.tool.tool_stall_streak,
            g.tool.tool_gate.losses,
            g.tool.tool_stall_actions,
            g.slots[g.active_slot].push_pose_n
        );

        // Phase 3: Rigid-follow companion falsification (glued at offset `(+1, 0)` from self!).
        let mut gr = RelGraph::new(RelConfig::new(16, 16, 4, 9915, mode)).unwrap();
        let (mut rsx, mut rsy) = (2i32, 3i32);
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
        let (re0, _) = mk_r(rsx, rsy);
        gr.reconnect(&re0, None).unwrap();
        let mut rpa = None;
        for _ in 0..200usize {
            let (ents, pairs) = mk_r(rsx, rsy);
            gr.step_relational(Some(&ents), Some(&pairs), None, None, rpa, 0.0, 0.0, true)
                .unwrap();
            let a = (nu() % 4) as u16;
            let (dx, dy) = match a {
                0 => (0, -1),
                1 => (0, 1),
                2 => (-1, 0),
                _ => (1, 0),
            };
            rsx = (rsx + dx).clamp(0, 5);
            rsy = (rsy + dy).clamp(0, 6);
            rpa = Some(a);
        }
        assert!(
            gr.tool_auth() <= 0.15,
            "{mode:?}: rigid-follow falsely granted tool authority={:.2}",
            gr.tool_auth()
        );
    }
}

#[test]
fn relgraph_audit_p0_actionless_missing_and_csr_validation() {
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[4, 5, 6, 7]));
    for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
        // 1. Strict `prev_action = None` must NEVER write `tool_mem`, `auto_moved_ids`, `rigid_suspect`, or `tool_gate`.
        let mut ga = RelGraph::new(RelConfig::new(16, 16, 4, 9916, mode)).unwrap();
        let e0 = vec![
            EntityObs {
                id: 1,
                content: pa.clone(),
                rel: mk_rel_2d(1, 0),
            },
            EntityObs {
                id: 2,
                content: pb.clone(),
                rel: mk_rel_2d(3, 1),
            },
        ];
        ga.reconnect(&e0, None).unwrap();
        let tm_before = ga.tool.tool_mem.clone();
        let tg_before = ga.tool.tool_gate.clone();
        for t in 1..=60usize {
            let mx = ((t % 5) as i32) - 2;
            let em = vec![
                EntityObs {
                    id: 1,
                    content: pa.clone(),
                    rel: mk_rel_2d(mx, 0),
                },
                EntityObs {
                    id: 2,
                    content: pb.clone(),
                    rel: mk_rel_2d(3, 1),
                },
            ];
            let pm = vec![PairRelObs {
                src_id: 1,
                dst_id: 2,
                rel: mk_rel_2d(3 - mx, 1),
            }];
            ga.step_relational(Some(&em), Some(&pm), None, None, None, 0.0, 0.0, true)
                .unwrap();
        }
        assert_eq!(
            ga.tool.tool_mem, tm_before,
            "{mode:?}: actionless mutated tool_mem"
        );
        assert_eq!(
            ga.tool.tool_gate, tg_before,
            "{mode:?}: actionless mutated tool_gate"
        );
        assert!(
            ga.tool.auto_moved_ids.is_empty() && ga.tool.rigid_suspect.is_empty(),
            "{mode:?}: actionless mutated counters"
        );
        assert_eq!(
            ga.tool.tool_probe_budget, 0,
            "{mode:?}: actionless mutated tool_probe_budget"
        );
        assert_eq!(
            ga.tool.tool_probe_steps, 0,
            "{mode:?}: actionless mutated tool_probe_steps"
        );
        assert!(
            ga.slots[ga.active_slot]
                .act_last_tick
                .iter()
                .all(|&t| t == 0),
            "{mode:?}: actionless mutated act_last_tick"
        );
        assert!(
            ga.slots[ga.active_slot]
                .act_stall_cd
                .iter()
                .all(|&c| c == 0),
            "{mode:?}: actionless mutated act_stall_cd"
        );

        // 2. Missing frame (`entities = None`) with positive utility must NOT reset `ticks_since_pos`.
        let mut gm = RelGraph::new(RelConfig::new(16, 16, 4, 9917, mode)).unwrap();
        gm.reconnect(&e0, None).unwrap();
        for _ in 0..10 {
            gm.step(Some(&e0), None, Some(0), 0.0, 0.0, true).unwrap();
        }
        let tsp_before = gm.ticks_since_pos;
        assert_eq!(tsp_before, 10);
        gm.step(None, None, Some(0), 1.0, 0.0, true).unwrap();
        assert_eq!(
            gm.ticks_since_pos, tsp_before,
            "{mode:?}: missing frame consumed utility into ticks_since_pos"
        );

        // 3. `validate_state()` must reject corrupted CSR offsets or out-of-range synapse indices.
        let mut bad_csr = gm.clone();
        bad_csr.exit_m_off[1] = bad_csr.exit_synapses.len() + 5;
        assert!(
            bad_csr.validate_state().is_err(),
            "{mode:?}: non-monotonic CSR accepted"
        );
        let mut bad_syn = gm.clone();
        bad_syn.exit_synapses[0] = [99, 1];
        assert!(
            bad_syn.validate_state().is_err(),
            "{mode:?}: OOB exit_synapse accepted"
        );
    }
}
