use super::*;
use crate::relation::{EntityObs, RelConfig, RelGraph};

fn pat16(bits: &[usize]) -> Vec<u8> {
    let mut v = vec![0u8; 16];
    for &b in bits {
        v[b] = 1;
    }
    v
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

fn nu(rng: &mut u64) -> u32 {
    *rng = rng
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*rng >> 32) as u32
}

fn normalize_ed_flag(v: &mut serde_json::Value) {
    match v {
        serde_json::Value::Object(map) => {
            if let Some(f) = map.get_mut("use_event_driven") {
                *f = serde_json::Value::Bool(false);
            }
            for val in map.values_mut() {
                normalize_ed_flag(val);
            }
        }
        serde_json::Value::Array(arr) => {
            for val in arr {
                normalize_ed_flag(val);
            }
        }
        _ => {}
    }
}

struct MiniArena {
    sx: i32,
    sy: i32,
    objs: Vec<(u32, i32, i32, Vec<u8>)>,
    next_id: u32,
    rng: u64,
}

impl MiniArena {
    fn new(seed: u64) -> Self {
        Self {
            sx: 2,
            sy: 2,
            objs: Vec::new(),
            next_id: 1,
            rng: seed ^ 0x7171_2222,
        }
    }
    fn spawn_two(&mut self, c0: Vec<u8>, c1: Vec<u8>) {
        self.sx = 2;
        self.sy = 2;
        self.objs.clear();
        let slots = [(0, 2), (4, 2), (2, 0), (2, 4)];
        let i0 = (nu(&mut self.rng) % 4) as usize;
        let i1 = (i0 + 1 + (nu(&mut self.rng) % 3) as usize) % 4;
        let (x0, y0) = slots[i0];
        let (x1, y1) = slots[i1];
        let id0 = self.next_id;
        self.next_id += 1;
        let id1 = self.next_id;
        self.next_id += 1;
        self.objs.push((id0, x0, y0, c0));
        self.objs.push((id1, x1, y1, c1));
    }
    fn spawn_three(&mut self, c0: Vec<u8>, c1: Vec<u8>, c2: Vec<u8>) {
        self.sx = 2;
        self.sy = 2;
        self.objs.clear();
        let mut slots = [(0, 2), (4, 2), (2, 0), (2, 4)];
        for i in 0..3 {
            let j = i + (nu(&mut self.rng) as usize % (4 - i));
            slots.swap(i, j);
        }
        for (k, c) in [c0, c1, c2].into_iter().enumerate() {
            let id = self.next_id;
            self.next_id += 1;
            self.objs.push((id, slots[k].0, slots[k].1, c));
        }
    }
    fn obs(&self) -> Vec<EntityObs> {
        self.objs
            .iter()
            .map(|(id, x, y, c)| EntityObs {
                id: *id,
                content: c.clone(),
                rel: mk_rel_2d(*x - self.sx, *y - self.sy),
            })
            .collect()
    }
    /// Moves agent; if an object is reached, removes it and respawns it elsewhere with a new ID,
    /// returning `Some(object_index_in_original_order)` or `None`.
    fn step(&mut self, a: u16) -> Option<Vec<u8>> {
        let (dx, dy) = match a % 4 {
            0 => (0, -1),
            1 => (0, 1),
            2 => (-1, 0),
            _ => (1, 0),
        };
        self.sx = (self.sx + dx).clamp(0, 4);
        self.sy = (self.sy + dy).clamp(0, 4);
        if let Some(idx) = self
            .objs
            .iter()
            .position(|o| o.1 == self.sx && o.2 == self.sy)
        {
            let (_, _, _, c) = self.objs.remove(idx);
            let id = self.next_id;
            self.next_id += 1;
            let rx = if self.sx < 2 { 4 } else { 0 };
            let ry = if self.sy < 2 { 4 } else { 0 };
            self.objs.push((id, rx, ry, c.clone()));
            Some(c)
        } else {
            None
        }
    }
}

#[test]
fn symbol_s1_compositional_zeroshot_and_drongo_retraction_both_modes() {
    let pa = pat16(&[0, 1, 2, 3]);
    let pb = pat16(&[4, 5, 6, 7]);
    let pc = pat16(&[8, 9, 10, 11]);
    let pd = pat16(&[12, 13, 14, 15]);
    let (d_pos, d_neg, s_a, s_b, s_c) = (0u16, 1u16, 2u16, 3u16, 4u16);

    for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
        let cfg = RelConfig::new(16, 16, 4, 9910, mode)
            .with_symbol(SymbolConfig::new(8).with_max_speakers(4));
        let mut g = RelGraph::new(cfg).unwrap();
        let mut rng = 9910u64 ^ 0x1111;

        // Phase 1a: Passive zero-utility grounding exposure of S_A<->A, S_B<->B, S_C<->C (NO reward for C!).
        let fixed_r = mk_rel_2d(1, 0);
        let e_init = vec![EntityObs {
            id: 1,
            content: pa.clone(),
            rel: fixed_r.clone(),
        }];
        g.reconnect_with_symbol(&e_init, None, None).unwrap();
        let ground_pairs = [(&pa, s_a), (&pb, s_b), (&pc, s_c)];
        for rep in 0..36usize {
            let (ct, sym) = ground_pairs[rep % 3];
            let e = vec![EntityObs {
                id: 100 + rep as u32,
                content: ct.clone(),
                rel: fixed_r.clone(),
            }];
            g.step_with_symbol(
                Some(&e),
                None,
                None,
                None,
                Some(SymbolCall::single(0, sym)),
                None,
                0.0,
                0.0,
                true,
            )
            .unwrap();
        }
        assert!(
            g.symbol().unwrap().ground_gate.authority() >= 0.70,
            "grounding failed to mature in {mode:?}: {}",
            g.symbol().unwrap().ground_gate.authority()
        );

        // Phase 1b: Compositional directive learning strictly on A and B (C NEVER gets any utility!).
        let mut arena = MiniArena::new(9910);
        for trial in 0..160usize {
            arena.spawn_two(pa.clone(), pb.clone());
            let want_pos = trial % 2 == 0;
            let ref_a = (trial / 2) % 2 == 0;
            let sp = ((trial / 4) % 2) as u16; // Both Speaker 0 and Speaker 1 speak BOTH D+ and D- on A and B!
            let call = SymbolCall::composed(
                sp,
                if want_pos { d_pos } else { d_neg },
                if ref_a { s_a } else { s_b },
            );
            let obs0 = arena.obs();
            g.reconnect_with_symbol(&obs0, None, Some(call)).unwrap();
            for step_i in 0..24usize {
                let obs = arena.obs();
                let a = if trial < 80 || (nu(&mut rng) % 100) < 55 {
                    (nu(&mut rng) % 4) as u16
                } else {
                    g.query_plan(&obs)
                        .unwrap()
                        .map_or((nu(&mut rng) % 4) as u16, |p| p.best_action)
                };
                let hit = arena.step(a);
                let u = if let Some(ref hc) = hit {
                    let is_ref = if ref_a { hc == &pa } else { hc == &pb };
                    if want_pos {
                        if is_ref { 1.0 } else { -1.0 }
                    } else if is_ref {
                        -1.0
                    } else {
                        1.0
                    }
                } else {
                    0.0
                };
                let next_obs = arena.obs();
                g.step_with_symbol(
                    Some(&next_obs),
                    None,
                    None,
                    None,
                    None,
                    Some(a),
                    u,
                    0.01,
                    true,
                )
                .unwrap();
                if hit.is_some() || step_i == 23 {
                    break;
                }
            }
        }
        let sym = g.symbol().unwrap();
        assert!(
            sym.directive_gate.authority() >= 0.50,
            "directive_gate={} wins={} losses={} dist={} uncomp={} rel_auth={} vanish={} sp0={} sp1={} d+={:?} d-={:?} in {mode:?}",
            sym.directive_gate.authority(),
            sym.directive_gate.wins,
            sym.directive_gate.losses,
            sym.directive_gate.distinguishable,
            sym.directive_gate.uncomparable_obs,
            g.rel_max_auth(),
            g.total_events(),
            sym.speaker_trust(0),
            sym.speaker_trust(1),
            sym.query_directive(d_pos),
            sym.query_directive(d_neg)
        );
        assert!(
            sym.speaker_trust(0) >= 0.50 && sym.speaker_trust(1) >= 0.50,
            "speaker trust sp0={} sp1={} in {mode:?}",
            sym.speaker_trust(0),
            sym.speaker_trust(1)
        );

        // Phase 2: STRICTLY FROZEN (`learn = false`) zero-shot compositional test on [C, D]!
        let fp_before = g.learned_fingerprint_bytes().unwrap();
        let (mut ok_cnt, n_eval) = (0usize, 24usize);
        for trial in 0..n_eval {
            arena.spawn_two(pc.clone(), pd.clone());
            let want_c = trial % 2 == 0;
            let call = SymbolCall::composed(0, if want_c { d_pos } else { d_neg }, s_c);
            let obs0 = arena.obs();
            g.reconnect_with_symbol(&obs0, None, Some(call)).unwrap();
            for _ in 0..16 {
                let obs = arena.obs();
                let a = g
                    .query_plan(&obs)
                    .unwrap()
                    .map_or((nu(&mut rng) % 4) as u16, |p| p.best_action);
                let hit = arena.step(a);
                let next_obs = arena.obs();
                g.step_with_symbol(
                    Some(&next_obs),
                    None,
                    None,
                    None,
                    None,
                    Some(a),
                    0.0,
                    0.01,
                    false,
                )
                .unwrap();
                if let Some(hc) = hit {
                    let picked_c = hc == pc;
                    if picked_c == want_c {
                        ok_cnt += 1;
                    }
                    break;
                }
            }
        }
        assert_eq!(
            g.learned_fingerprint_bytes().unwrap(),
            fp_before,
            "frozen Phase 2 drifted weights in {mode:?}"
        );
        let acc = ok_cnt as f32 / n_eval as f32;
        assert!(
            acc >= 0.80,
            "S1 frozen zero-shot compositional acc={acc:.2} ({ok_cnt}/{n_eval}) in {mode:?}"
        );

        // Phase 3: Autonomous Drongo deception — Speaker 1 gives false positive bait while
        // Speaker 0 stays honest; agent acts strictly via `query_plan` (zero coordinate scripts).
        let liar_pre_trust = g.symbol().unwrap().speaker_trust(1);
        let liar_pre_rets = g
            .symbol()
            .unwrap()
            .speaker_gate(1)
            .map_or(0, |gt| gt.retractions);
        for trial in 0..32usize {
            arena.spawn_two(pa.clone(), pb.clone());
            let is_liar = trial % 2 == 0;
            let sp = if is_liar { 1u16 } else { 0u16 };
            let ref_a = (trial / 2) % 2 == 0;
            let call = SymbolCall::composed(sp, d_pos, if ref_a { s_a } else { s_b });
            let obs0 = arena.obs();
            g.reconnect_with_symbol(&obs0, None, Some(call)).unwrap();
            for _ in 0..16 {
                let obs = arena.obs();
                let a = if (nu(&mut rng) % 100) < 15 {
                    (nu(&mut rng) % 4) as u16
                } else {
                    g.query_plan(&obs)
                        .unwrap()
                        .map_or((nu(&mut rng) % 4) as u16, |p| p.best_action)
                };
                let hit = arena.step(a);
                let u = if let Some(ref hc) = hit {
                    let is_ref = if ref_a { hc == &pa } else { hc == &pb };
                    let honest_u = if is_ref { 1.0 } else { -1.0 };
                    if is_liar { -honest_u } else { honest_u }
                } else {
                    0.0
                };
                let next_obs = arena.obs();
                g.step_with_symbol(
                    Some(&next_obs),
                    None,
                    None,
                    None,
                    None,
                    Some(a),
                    u,
                    0.01,
                    true,
                )
                .unwrap();
                if hit.is_some() {
                    break;
                }
            }
        }
        let sym_end = g.symbol().unwrap();
        let liar_rets_delta = sym_end
            .speaker_gate(1)
            .map_or(0, |gt| gt.retractions)
            .saturating_sub(liar_pre_rets);
        assert!(
            liar_pre_trust >= 0.50 && liar_rets_delta >= 1 && sym_end.speaker_trust(1) <= 0.25,
            "Drongo speaker 1 not genuinely retracted: pre={liar_pre_trust:.2} end={:.2} rets_delta={liar_rets_delta} in {mode:?}",
            sym_end.speaker_trust(1)
        );
        assert!(
            sym_end.speaker_trust(0) >= 0.60,
            "Honest speaker 0 damaged: {} in {mode:?}",
            sym_end.speaker_trust(0)
        );
        assert!(
            sym_end.query_directive(d_pos).0 > 0.45 && sym_end.query_directive(d_neg).0 < -0.45,
            "Drongo corrupted shared directives in {mode:?}: d+={:?} d-={:?}",
            sym_end.query_directive(d_pos),
            sym_end.query_directive(d_neg)
        );
    }
}

#[test]
fn symbol_s2_two_relgraph_partial_overlap_coordination_both_modes() {
    let pats = [
        pat16(&[0, 1, 2, 3]),
        pat16(&[4, 5, 6, 7]),
        pat16(&[8, 9, 10, 11]),
    ];
    let fixed_r = mk_rel_2d(1, 0);

    for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
        // Two independent RelGraph brains with different seeds and ZERO shared weights.
        let cfg_a = RelConfig::new(16, 16, 6, 9912, mode)
            .with_symbol(SymbolConfig::new(6).with_comm_actions(0, 6));
        let cfg_b = RelConfig::new(16, 16, 4, 9913, mode).with_symbol(SymbolConfig::new(6));
        let mut brain_a = RelGraph::new(cfg_a).unwrap();
        let mut brain_b = RelGraph::new(cfg_b).unwrap();
        let mut arena = MiniArena::new(9914);
        let mut rng = 9915u64;

        // Pre-mature B's spatial navigation with 18 neutral foraging steps so B can move cleanly.
        for t in 0..18usize {
            arena.spawn_three(pats[0].clone(), pats[1].clone(), pats[2].clone());
            let obs0 = arena.obs();
            brain_b.reconnect_with_symbol(&obs0, None, None).unwrap();
            for _ in 0..12 {
                let obs = arena.obs();
                let a = if t < 10 {
                    (nu(&mut rng) % 4) as u16
                } else {
                    brain_b
                        .query_plan(&obs)
                        .unwrap()
                        .map_or((nu(&mut rng) % 4) as u16, |p| p.best_action)
                };
                let hit = arena.step(a);
                let next_obs = arena.obs();
                brain_b
                    .step_with_symbol(
                        Some(&next_obs),
                        None,
                        None,
                        None,
                        None,
                        Some(a),
                        if hit.is_some() { 0.1 } else { 0.0 },
                        0.01,
                        true,
                    )
                    .unwrap();
                if hit.is_some() {
                    break;
                }
            }
        }

        let e_a0 = vec![EntityObs {
            id: 1,
            content: pats[0].clone(),
            rel: fixed_r.clone(),
        }];
        brain_a.reconnect_with_symbol(&e_a0, None, None).unwrap();
        let mut prev_sym_a: Option<u16> = None;
        let mut prev_u_a = 0.0f32;
        let (mut late_hits, mut late_shared, mut late_n) = (0usize, 0usize, 0usize);

        for trial in 0..260usize {
            let target = (nu(&mut rng) % 3) as usize;
            let e_a = vec![EntityObs {
                id: 1,
                content: pats[target].clone(),
                rel: fixed_r.clone(),
            }];
            brain_a
                .step_with_symbol(
                    Some(&e_a),
                    None,
                    None,
                    None,
                    None,
                    prev_sym_a,
                    prev_u_a,
                    0.01,
                    true,
                )
                .unwrap();
            let sym_a = brain_a
                .query_plan(&e_a)
                .unwrap()
                .map_or((nu(&mut rng) % 6) as u16, |p| p.best_action);
            // Cross-species partial overlap channel: {0, 1, 2} heard by B; {3, 4, 5} muted!
            let call_b = (sym_a < 3).then_some(SymbolCall::single(0, sym_a));
            arena.spawn_three(pats[0].clone(), pats[1].clone(), pats[2].clone());
            let obs0 = arena.obs();
            brain_b.reconnect_with_symbol(&obs0, None, call_b).unwrap();
            let mut trial_u = -1.0f32;
            for _ in 0..18 {
                let obs = arena.obs();
                let eps = if trial < 60 { 6 } else { 0 };
                let a = if (nu(&mut rng) % 100) < eps {
                    (nu(&mut rng) % 4) as u16
                } else {
                    brain_b
                        .query_plan(&obs)
                        .unwrap()
                        .map_or((nu(&mut rng) % 4) as u16, |p| p.best_action)
                };
                let hit = arena.step(a);
                let u = if let Some(ref hc) = hit {
                    if hc == &pats[target] { 1.0 } else { -1.0 }
                } else {
                    0.0
                };
                let next_obs = arena.obs();
                brain_b
                    .step_with_symbol(
                        Some(&next_obs),
                        None,
                        None,
                        None,
                        None,
                        Some(a),
                        u,
                        0.01,
                        true,
                    )
                    .unwrap();
                if hit.is_some() {
                    trial_u = u;
                    break;
                }
            }
            prev_sym_a = Some(sym_a);
            prev_u_a = trial_u;
            if trial >= 200 {
                late_n += 1;
                if trial_u > 0.0 {
                    late_hits += 1;
                }
                if sym_a < 3 {
                    late_shared += 1;
                }
            }
        }
        let hit_rate = late_hits as f32 / late_n as f32;
        let shared_rate = late_shared as f32 / late_n as f32;
        assert!(
            hit_rate >= 0.72 && shared_rate >= 0.75,
            "S2 coordination failed in {mode:?}: hit={hit_rate:.2} shared={shared_rate:.2} b_rel={} b_ctx={} b_ctx_w={} b_ev={} a_comm={} a_upd={}",
            brain_b.rel_max_auth(),
            brain_b.symbol().unwrap().call_ctx_gate.authority(),
            brain_b.symbol().unwrap().call_ctx_gate.wins,
            brain_b.total_events(),
            brain_a.symbol().unwrap().comm_gate.authority(),
            brain_a.symbol().unwrap().comm_action_updates
        );
    }
}

#[test]
fn symbol_s3_bidirectional_ground_transfer_and_reversal_both_modes() {
    let pats = [
        pat16(&[0, 1, 2, 3]),
        pat16(&[4, 5, 6, 7]),
        pat16(&[8, 9, 10, 11]),
        pat16(&[12, 13, 14, 15]),
        pat16(&[0, 4, 8, 12]),
        pat16(&[1, 5, 9, 13]),
    ];
    let fixed_r = mk_rel_2d(1, 0);

    for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
        let run_arm = |use_transfer: bool| -> (f32, f32) {
            let cfg = RelConfig::new(16, 16, 6, 9916, mode).with_symbol(
                SymbolConfig::new(6)
                    .with_comm_actions(0, 6)
                    .with_ground_transfer(use_transfer),
            );
            let mut g = RelGraph::new(cfg).unwrap();
            let e0 = vec![EntityObs {
                id: 1,
                content: pats[0].clone(),
                rel: fixed_r.clone(),
            }];
            g.reconnect_with_symbol(&e0, None, None).unwrap();

            // Phase 1: Pure passive listening (ZERO speaking actions, ZERO utility!).
            for t in 0..48usize {
                let k = t % 6;
                let e = vec![EntityObs {
                    id: 10 + t as u32,
                    content: pats[k].clone(),
                    rel: fixed_r.clone(),
                }];
                g.step_with_symbol(
                    Some(&e),
                    None,
                    None,
                    None,
                    Some(SymbolCall::single(0, k as u16)),
                    None,
                    0.0,
                    0.0,
                    true,
                )
                .unwrap();
            }
            assert_eq!(g.symbol().unwrap().comm_action_updates, 0);
            assert!(g.symbol().unwrap().ground_gate.authority() >= 0.70);

            // Phase 2: Switch to expressive speaking (first 30 trials).
            let mut rng = 9917u64;
            let mut prev_a: Option<u16> = None;
            let mut prev_u = 0.0f32;
            let mut early_hits = 0usize;
            for t in 0..30usize {
                let k = (t + (nu(&mut rng) as usize % 6)) % 6;
                let e = vec![EntityObs {
                    id: 1,
                    content: pats[k].clone(),
                    rel: fixed_r.clone(),
                }];
                g.step_with_symbol(Some(&e), None, None, None, None, prev_a, prev_u, 0.01, true)
                    .unwrap();
                let a = g.query_plan(&e).unwrap().unwrap().best_action;
                let hit = usize::from(a) == k;
                if hit {
                    early_hits += 1;
                }
                prev_a = Some(a);
                prev_u = if hit { 1.0 } else { -1.0 };
            }

            // Phase 3: Convention reversal `S_k -> (k + 1) % 6`.
            let mut rev_tail_hits = 0usize;
            let mut rev_tail_n = 0usize;
            for t in 0..72usize {
                let k = t % 6;
                let tgt = (k + 1) % 6;
                let e = vec![EntityObs {
                    id: 1,
                    content: pats[k].clone(),
                    rel: fixed_r.clone(),
                }];
                g.step_with_symbol(Some(&e), None, None, None, None, prev_a, prev_u, 0.01, true)
                    .unwrap();
                let a = g.query_plan(&e).unwrap().unwrap().best_action;
                let hit = usize::from(a) == tgt;
                if t >= 42 {
                    rev_tail_n += 1;
                    if hit {
                        rev_tail_hits += 1;
                    }
                }
                prev_a = Some(a);
                prev_u = if hit { 1.0 } else { -1.0 };
            }
            (
                early_hits as f32 / 30.0,
                rev_tail_hits as f32 / rev_tail_n as f32,
            )
        };
        let (full_early, full_rev) = run_arm(true);
        let (notr_early, _) = run_arm(false);
        assert!(
            full_early - notr_early >= 0.20 && full_rev >= 0.80,
            "S3 failed in {mode:?}: full_early={full_early:.2} no_transfer={notr_early:.2} rev={full_rev:.2}"
        );
    }
}

#[test]
fn symbol_s5_safety_walls_ed_ro_ckpt_actionless_missing_frozen_noise_both_modes() {
    let pa = pat16(&[0, 1, 2, 3]);
    let pb = pat16(&[4, 5, 6, 7]);
    let fixed_r = mk_rel_2d(1, 0);

    for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
        // 1. ED parity + RO + mid-run checkpoint + frozen + missing.
        let scfg = SymbolConfig::new(6).with_comm_actions(0, 4);
        let c0 = RelConfig::new(16, 16, 4, 9910, mode)
            .with_symbol(scfg)
            .with_event_driven(false);
        let c1 = c0.with_event_driven(true);
        let (mut g0, mut g1) = (RelGraph::new(c0).unwrap(), RelGraph::new(c1).unwrap());
        let e0 = vec![EntityObs {
            id: 1,
            content: pa.clone(),
            rel: fixed_r.clone(),
        }];
        g0.reconnect_with_symbol(&e0, None, Some(SymbolCall::composed(0, 0, 2)))
            .unwrap();
        g1.reconnect_with_symbol(&e0, None, Some(SymbolCall::composed(0, 0, 2)))
            .unwrap();
        let mut pa_act = None;
        let mut u = 0.0f32;
        for t in 1..=60usize {
            let ct = if t % 2 == 0 { &pa } else { &pb };
            let e = vec![EntityObs {
                id: if t % 5 == 0 { 100 + t as u32 } else { 1 },
                content: ct.clone(),
                rel: fixed_r.clone(),
            }];
            let miss = t == 25;
            let call = if miss {
                None
            } else if t % 3 == 0 {
                Some(SymbolCall::composed(0, (t % 2) as u16, 2 + (t % 2) as u16))
            } else {
                Some(SymbolCall::single(1, (t % 4) as u16))
            };
            let r0 = g0
                .step_with_symbol(
                    (!miss).then_some(e.as_slice()),
                    None,
                    None,
                    None,
                    call,
                    pa_act,
                    u,
                    0.01,
                    true,
                )
                .unwrap();
            let r1 = g1
                .step_with_symbol(
                    (!miss).then_some(e.as_slice()),
                    None,
                    None,
                    None,
                    call,
                    pa_act,
                    u,
                    0.01,
                    true,
                )
                .unwrap();
            assert_eq!(
                r0, r1,
                "Symbol ED step receipt mismatch at tick {t} in {mode:?}"
            );
            assert_eq!(
                g0.query_plan(&e).unwrap(),
                g1.query_plan(&e).unwrap(),
                "Symbol ED plan mismatch at tick {t}"
            );
            assert_eq!(
                g0.query_symbol_readout(&e).unwrap(),
                g1.query_symbol_readout(&e).unwrap(),
                "Symbol ED readout mismatch at tick {t}"
            );
            if miss {
                assert_eq!(
                    g1.symbol().unwrap().active_call(),
                    None,
                    "missing did not clear wm_call"
                );
            }
            pa_act = (!miss).then_some((t % 4) as u16);
            u = if t % 4 == 0 {
                1.0
            } else if t % 4 == 2 {
                -1.0
            } else {
                0.0
            };
        }
        let mut j0: serde_json::Value = serde_json::from_slice(&g0.save_bytes().unwrap()).unwrap();
        let mut j1: serde_json::Value = serde_json::from_slice(&g1.save_bytes().unwrap()).unwrap();
        normalize_ed_flag(&mut j0);
        normalize_ed_flag(&mut j1);
        assert_eq!(j0, j1, "Symbol ED full state diverged in {mode:?}");

        // RO + Checkpoint + Frozen
        let snap = g1.save_bytes().unwrap();
        let fp0 = g1.learned_fingerprint_bytes().unwrap();
        let _ = g1.query_symbol_readout(&e0).unwrap();
        let _ = g1.query_plan(&e0).unwrap();
        assert_eq!(
            g1.save_bytes().unwrap(),
            snap,
            "query_symbol_readout/query_plan mutated state"
        );
        let mut g_ck = RelGraph::load_bytes(&snap).unwrap();
        let mut g_fr = RelGraph::load_bytes(&snap).unwrap();
        for t in 61..=85usize {
            let e = vec![EntityObs {
                id: 1,
                content: if t % 2 == 0 { pa.clone() } else { pb.clone() },
                rel: fixed_r.clone(),
            }];
            let call = Some(SymbolCall::composed(0, 0, 2));
            let a = Some((t % 4) as u16);
            assert_eq!(
                g1.step_with_symbol(Some(&e), None, None, None, call, a, 1.0, 0.01, true)
                    .unwrap(),
                g_ck.step_with_symbol(Some(&e), None, None, None, call, a, 1.0, 0.01, true)
                    .unwrap()
            );
            g_fr.step_with_symbol(Some(&e), None, None, None, call, a, 1.0, 0.01, false)
                .unwrap();
        }
        assert_eq!(g1.save_bytes().unwrap(), g_ck.save_bytes().unwrap());
        assert_eq!(
            g_fr.learned_fingerprint_bytes().unwrap(),
            fp0,
            "frozen learn=false drifted SymbolCortex"
        );

        // 2. Actionless wall (`prev_action = None` -> ZERO comm_action_updates & ZERO comm_gate).
        let mut ga =
            RelGraph::new(RelConfig::new(16, 16, 4, 9911, mode).with_symbol(scfg)).unwrap();
        ga.reconnect_with_symbol(&e0, None, None).unwrap();
        for t in 0..40usize {
            let e = vec![EntityObs {
                id: 1,
                content: if t % 2 == 0 { pa.clone() } else { pb.clone() },
                rel: fixed_r.clone(),
            }];
            ga.step_with_symbol(Some(&e), None, None, None, None, None, 1.0, 0.01, true)
                .unwrap();
        }
        assert_eq!(ga.action_updates(), 0);
        assert_eq!(ga.symbol().unwrap().comm_action_updates, 0);
        assert_eq!(ga.symbol().unwrap().comm_gate.authority(), 0.0);

        // 3. Random noise symbol wall (`ground_gate <= 0.05`, `directive_gate <= 0.05`, `call_ctx_gate <= 0.05`).
        let mut gn =
            RelGraph::new(RelConfig::new(16, 16, 4, 9912, mode).with_symbol(SymbolConfig::new(8)))
                .unwrap();
        gn.reconnect_with_symbol(&e0, None, None).unwrap();
        let mut rng = 9913u64;
        for t in 0..240usize {
            let ct = if (nu(&mut rng) & 1) == 0 { &pa } else { &pb };
            let r_sym = (nu(&mut rng) % 8) as u16;
            let e = vec![EntityObs {
                id: 200 + t as u32,
                content: ct.clone(),
                rel: fixed_r.clone(),
            }];
            gn.step_with_symbol(
                Some(&e),
                None,
                None,
                None,
                Some(SymbolCall::single(0, r_sym)),
                None,
                0.0,
                0.0,
                true,
            )
            .unwrap();
        }
        let sn = gn.symbol().unwrap();
        assert!(
            sn.ground_gate.authority() <= 0.05
                && sn.directive_gate.authority() <= 0.05
                && sn.call_ctx_gate.authority() <= 0.05,
            "noise symbol leaked in {mode:?}: g={} d={} c={}",
            sn.ground_gate.authority(),
            sn.directive_gate.authority(),
            sn.call_ctx_gate.authority()
        );
    }
}

#[test]
fn composed_zero_utility_vanish_never_corrupts_grounding() {
    for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
        let mut g =
            RelGraph::new(RelConfig::new(16, 16, 4, 9941, mode).with_symbol(SymbolConfig::new(6)))
                .unwrap();
        let pa = pat16(&[0, 1, 2, 3]);
        let pb = pat16(&[4, 5, 6, 7]);
        let r0 = vec![0u8; 16];
        let e_init = vec![EntityObs {
            id: 1,
            content: pa.clone(),
            rel: r0.clone(),
        }];
        g.reconnect_with_symbol(&e_init, None, None).unwrap();
        // Ground s_a = 2 -> pa, s_b = 3 -> pb cleanly with single-token passive co-occurrence.
        for t in 0..48usize {
            let (ct, sym) = if t % 2 == 0 { (&pa, 2u16) } else { (&pb, 3u16) };
            let e = vec![EntityObs {
                id: 10 + t as u32,
                content: ct.clone(),
                rel: r0.clone(),
            }];
            g.step_with_symbol(
                Some(&e),
                None,
                None,
                None,
                Some(SymbolCall::single(0, sym)),
                None,
                0.0,
                0.0,
                true,
            )
            .unwrap();
        }
        let g_pre = g.symbol().unwrap().ground_gate.authority();
        let hits_pre = g.symbol().unwrap().sym_hits.clone();
        assert!(
            g_pre >= 0.70,
            "pre-grounding failed in {mode:?}: {g_pre:.3}"
        );

        // Issue composed `[AVOID(1), s_b(3)]`, then make `pa` vanish at utility=0 (contact merge / respawn).
        for rep in 0..20u32 {
            let two = vec![
                EntityObs {
                    id: 100 + rep * 2,
                    content: pa.clone(),
                    rel: r0.clone(),
                },
                EntityObs {
                    id: 101 + rep * 2,
                    content: pb.clone(),
                    rel: r0.clone(),
                },
            ];
            g.step_with_symbol(
                Some(&two),
                None,
                None,
                None,
                Some(SymbolCall::composed(0, 1, 3)),
                Some(0),
                0.0,
                0.0,
                true,
            )
            .unwrap();
            let only_b = vec![EntityObs {
                id: 101 + rep * 2,
                content: pb.clone(),
                rel: r0.clone(),
            }];
            g.step_with_symbol(
                Some(&only_b),
                None,
                None,
                None,
                None,
                Some(1),
                0.0,
                0.0,
                true,
            )
            .unwrap();
        }
        let sym = g.symbol().unwrap();
        assert_eq!(
            sym.sym_hits, hits_pre,
            "composed zero-utility vanish mutated sym_hits in {mode:?}"
        );
        assert!(
            (sym.ground_gate.authority() - g_pre).abs() < 1e-6,
            "composed zero-utility vanish degraded ground_auth in {mode:?}: {g_pre:.3} -> {:.3}",
            sym.ground_gate.authority()
        );
    }
}
