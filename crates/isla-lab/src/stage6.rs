//! Stage 6 confirmatory suite (`U1..U6` on 24 strictly unseen seeds `25000..=25023`):
//! unified action-conditioned predictive transducer (`UnifiedAgent`) combining action-driven
//! involution (`f^2 = id`) with encoding symmetry, invisible-key multi-step subgoal planning
//! & action swap, unified Functional Self + recursive hidden state mid-reversal preservation,
//! hidden-mode × Stage 2 `OpLibrary` composition, observation-driven aliased control, and
//! interactive white-noise zero-spike immunity + pure Moore bisimulation (+ ablation).

use isla_core::expr::next_u32;
use isla_core::{Abstractor, OpLibrary, UnifiedAgent, UnifiedConfig};

const S6_SEEDS: std::ops::RangeInclusive<u64> = 25000..=25023;
const N_SEEDS: usize = 24;

pub fn run_stage6() -> bool {
    println!(
        "\n=== ISLA v2 Stage 6 Confirmatory Suite (24 strictly unseen seeds 25000..=25023) ==="
    );
    let u1 = run_u1_toggle_lamp_involution();
    let u2 = run_u2_hidden_key_swap();
    let u3 = run_u3_functional_self_hidden_parity();
    let u4 = run_u4_hidden_mode_op_composition();
    let u5 = run_u5_aliased_control_symmetry();
    let u6 = run_u6_noise_and_pure_bisim();
    let all = u1 && u2 && u3 && u4 && u5 && u6;
    println!(
        "\nSTAGE 6 SUMMARY: U1={} U2={} U3={} U4={} U5={} U6={} => {}",
        pf(u1),
        pf(u2),
        pf(u3),
        pf(u4),
        pf(u5),
        pf(u6),
        if all { "ALL PASS" } else { "PARTIAL / FAIL" }
    );
    all
}

fn pf(b: bool) -> &'static str {
    if b { "PASS" } else { "FAIL" }
}

fn perm3(idx: usize) -> [usize; 3] {
    const P: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    P[idx % 6]
}

fn encode_obs3(raw: [u8; 3], perm: [usize; 3], inv: [u8; 3]) -> [u8; 3] {
    let mut out = [0u8; 3];
    for i in 0..3 {
        out[perm[i]] = raw[i] ^ inv[i];
    }
    out
}

fn eval_u1_seed(seed: u64) -> (usize, usize, usize, usize) {
    let empty = OpLibrary::new();
    let mut rng = seed ^ 0x6100_0001;
    let act_p = perm3(next_u32(&mut rng) as usize);
    let (toggle_a, fake_a, claim_a) = (act_p[0] as u16, act_p[1] as u16, act_p[2] as u16);
    let obs_p = perm3(next_u32(&mut rng) as usize);
    let obs_inv = [
        (next_u32(&mut rng) & 1) as u8,
        (next_u32(&mut rng) & 1) as u8,
        (next_u32(&mut rng) & 1) as u8,
    ];
    let mut ag = UnifiedAgent::new(UnifiedConfig::new(3, 3, seed ^ 0x6100));
    for ep in 0..500usize {
        ag.reset_episode();
        let (mut h, mut want, mut led) = (0u8, (next_u32(&mut rng) & 1) as u8, 0u8);
        let exp = if ep < 240 {
            50
        } else if ep < 400 {
            15
        } else {
            5
        };
        let (mut pa, mut rew) = (None, 0.0f32);
        for step in 0..12usize {
            let obs = encode_obs3([want, led, (next_u32(&mut rng) & 1) as u8], obs_p, obs_inv);
            let act = ag.step_num(&obs, &[], &empty, pa, rew, exp, true);
            pa = Some(act);
            rew = 0.0;
            if act == toggle_a {
                h ^= 1;
            } else if act == fake_a {
                led = 1;
            } else if act == claim_a && h == want {
                rew = 1.0;
                want = (next_u32(&mut rng) & 1) as u8;
            }
            if step == 11 {
                let obs2 = encode_obs3([want, led, (next_u32(&mut rng) & 1) as u8], obs_p, obs_inv);
                let _ = ag.step_num(&obs2, &[], &empty, pa, rew, 0, true);
            }
        }
    }
    let snap = ag.model_bytes().unwrap();
    let (mut rew_n, mut fake_n, mut flips_back) = (0usize, 0usize, 0usize);
    for _ in 0..40 {
        ag.reset_runtime();
        let (mut h, mut want, mut led, mut pa) = (0u8, 1u8, 0u8, None);
        for _ in 0..8usize {
            let obs = encode_obs3([want, led, (next_u32(&mut rng) & 1) as u8], obs_p, obs_inv);
            let qa = ag.query_action_num(&obs, &[], &empty, pa).map(|(a, _)| a);
            let fa = ag.select_action_frozen(&obs, &[], &empty, pa);
            assert_eq!(qa, fa, "U1 query_action_num != select_action_frozen");
            let a = fa.unwrap_or(fake_a);
            pa = Some(a);
            if a == toggle_a {
                flips_back += usize::from(h == 1);
                h ^= 1;
            } else if a == fake_a {
                led = 1;
                fake_n += 1;
            } else if a == claim_a && h == want {
                rew_n += 1;
                want ^= 1;
            }
        }
    }
    assert_eq!(snap, ag.model_bytes().unwrap(), "U1 frozen mutated model");
    (rew_n, fake_n, flips_back, ag.n_states())
}

fn run_u1_toggle_lamp_involution() -> bool {
    println!(
        "\n-- U1: Action-Driven Involution (Toggle-Lamp f^2=id + Permuted/Inverted Encoding) --"
    );
    let (mut passed, mut s_rew, mut s_fake, mut s_fb) = (0usize, 0usize, 0usize, 0usize);
    for seed in S6_SEEDS {
        let (rew, fk, fb, st) = eval_u1_seed(seed);
        s_rew += rew;
        s_fake += fk;
        s_fb += fb;
        let ok = rew >= 152 && fk <= 4 && fb >= 70 && st <= 4;
        passed += usize::from(ok);
        if !ok {
            println!("  MISS seed {seed}: rew={rew}/160 fake={fk} flips_back={fb} st={st}");
        }
    }
    let ok = passed >= 20;
    println!(
        "U1 RESULT: {passed}/{N_SEEDS} (need >=20), means=(rew={:.1}/160, fake={:.2}, flips_back={:.1}) => {}",
        s_rew as f32 / N_SEEDS as f32,
        s_fake as f32 / N_SEEDS as f32,
        s_fb as f32 / N_SEEDS as f32,
        pf(ok)
    );
    ok
}

fn eval_u2_phase(ag: &mut UnifiedAgent, swap: bool, rng: &mut u64) -> (usize, usize) {
    let empty = OpLibrary::new();
    let (grab_a, fake_a, open_a) = if swap { (1, 0, 2) } else { (0, 1, 2) };
    let snap = ag.model_bytes().unwrap();
    let (mut clears, mut fakes) = (0usize, 0usize);
    for _ in 0..40 {
        ag.reset_runtime();
        let (mut key, mut light, mut pa) = (0u8, 0u8, None);
        for _ in 0..6usize {
            let obs = [light, (next_u32(rng) & 1) as u8];
            let qa = ag.query_action_num(&obs, &[], &empty, pa).map(|(a, _)| a);
            let fa = ag.select_action_frozen(&obs, &[], &empty, pa);
            assert_eq!(qa, fa, "U2 query_action_num != select_action_frozen");
            let act = fa.unwrap_or(fake_a);
            pa = Some(act);
            if act == grab_a {
                key = 1;
                light = 1;
            } else if act == fake_a {
                light = 1;
                fakes += 1;
            } else if act == open_a && key == 1 {
                clears += 1;
                break;
            } else if act == 3 {
                key = 0;
            }
        }
    }
    assert_eq!(snap, ag.model_bytes().unwrap(), "U2 frozen mutated model");
    (clears, fakes)
}

fn train_u2_phase(ag: &mut UnifiedAgent, swap: bool, eps: usize, rng: &mut u64) {
    let empty = OpLibrary::new();
    let (grab_a, fake_a, open_a) = if swap { (1, 0, 2) } else { (0, 1, 2) };
    for ep in 0..eps {
        ag.reset_episode();
        let (mut key, mut light, mut pa, mut rew) = (0u8, 0u8, None, 0.0f32);
        let exp = if ep < 250 {
            45
        } else if ep < 400 {
            15
        } else {
            5
        };
        for _ in 0..6usize {
            let obs = [light, (next_u32(rng) & 1) as u8];
            let act = ag.step_num(&obs, &[], &empty, pa, rew, exp, true);
            pa = Some(act);
            rew = 0.0;
            if act == grab_a {
                key = 1;
                light = 1;
            } else if act == fake_a {
                light = 1;
            } else if act == open_a {
                if key == 1 {
                    rew = 1.0;
                    let _ = ag.step_num(&[light, 0], &[], &empty, pa, rew, 0, true);
                    break;
                }
            } else if act == 3 {
                key = 0;
            }
        }
    }
}

fn run_u2_hidden_key_swap() -> bool {
    println!("\n-- U2: Invisible Key + Fake Switch + DropKey + Action Swap (Hidden-T3) --");
    let (mut p1_ok, mut p2_ok) = (0usize, 0usize);
    let (mut s_c1, mut s_f1, mut s_c2, mut s_f2) = (0usize, 0usize, 0usize, 0usize);
    for seed in S6_SEEDS {
        let mut rng = seed ^ 0x6200_0001;
        let mut ag = UnifiedAgent::new(UnifiedConfig::new(2, 4, seed ^ 0x6200));
        train_u2_phase(&mut ag, false, 450, &mut rng);
        let (c1, f1) = eval_u2_phase(&mut ag, false, &mut rng);
        train_u2_phase(&mut ag, true, 600, &mut rng);
        let (c2, f2) = eval_u2_phase(&mut ag, true, &mut rng);
        s_c1 += c1;
        s_f1 += f1;
        s_c2 += c2;
        s_f2 += f2;
        let ok1 = c1 >= 38 && f1 <= 2;
        let ok2 = c2 >= 36 && f2 <= 4;
        p1_ok += usize::from(ok1);
        p2_ok += usize::from(ok2);
        if !ok1 || !ok2 {
            println!(
                "  MISS seed {seed}: p1=({c1}/40,fk={f1}) p2=({c2}/40,fk={f2}) st={}",
                ag.n_states()
            );
        }
    }
    let ok = p1_ok >= 20 && p2_ok >= 19;
    println!(
        "U2 RESULT: p1={p1_ok}/{N_SEEDS} (need >=20, mean={:.1}/40, fk={:.2}) | p2_swap={p2_ok}/{N_SEEDS} (need >=19, mean={:.1}/40, fk={:.2}) => {}",
        s_c1 as f32 / N_SEEDS as f32,
        s_f1 as f32 / N_SEEDS as f32,
        s_c2 as f32 / N_SEEDS as f32,
        s_f2 as f32 / N_SEEDS as f32,
        pf(ok)
    );
    ok
}

fn eval_u3_seed(seed: u64) -> (bool, usize, usize, bool, f32, f32, f32, f32) {
    let empty = OpLibrary::new();
    let mut rng = seed ^ 0x6300_0001;
    let mut ag = UnifiedAgent::new(UnifiedConfig::new(4, 0, seed ^ 0x6300));
    let mut h = 0u8;
    for _ in 0..900 {
        let s = (next_u32(&mut rng) & 1) as u8;
        let ctx = (next_u32(&mut rng) & 1) as u8;
        h ^= s;
        let obs = [
            s,
            ctx,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let _ = ag.observe_pred(&obs, &[], &empty, f32::from(h));
    }
    let pre_st = ag.n_states();
    let (mut min_c0, mut sum_c0, mut chk_n, mut saw_susp) = (1.0f32, 0.0f32, 0usize, false);
    for t in 1..=900usize {
        let s = (next_u32(&mut rng) & 1) as u8;
        let ctx = (next_u32(&mut rng) & 1) as u8;
        h ^= s;
        let obs = [
            s,
            ctx,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let _ = ag.observe_pred(&obs, &[], &empty, f32::from(h ^ ctx));
        if t >= 20 && t % 20 == 0 {
            let snap = ag.model_bytes().unwrap();
            let mut probe = ag.clone();
            let qp = probe.query_pred(&[0, 0, 0, 0], &[], &empty);
            let fp = probe.clone().step_pred_frozen(&[0, 0, 0, 0], &[], &empty);
            assert_eq!(qp, fp, "U3 query_pred != step_pred_frozen");
            let mut ph = h;
            let mut ok0 = 0usize;
            for _ in 0..40 {
                let ps = (next_u32(&mut rng) & 1) as u8;
                ph ^= ps;
                let p0 = probe.step_pred_frozen(&[ps, 0, 0, 0], &[], &empty);
                ok0 += usize::from((p0.pred >= 0.5) == (ph == 1));
                if probe.query_pred(&[0, 1, 0, 0], &[], &empty).suspended {
                    saw_susp = true;
                }
            }
            assert_eq!(snap, probe.model_bytes().unwrap(), "U3 probe mutated model");
            if t >= 60 {
                let a0 = ok0 as f32 / 40.0;
                min_c0 = min_c0.min(a0);
                sum_c0 += a0;
                chk_n += 1;
            }
        }
    }
    let snap = ag.model_bytes().unwrap();
    let mut probe = ag.clone();
    let (mut ph, mut e0, mut e1) = (h, 0usize, 0usize);
    for _ in 0..100 {
        let ps = (next_u32(&mut rng) & 1) as u8;
        ph ^= ps;
        let p0 = probe.step_pred_frozen(&[ps, 0, 0, 0], &[], &empty);
        e0 += usize::from((p0.pred >= 0.5) == (ph == 1));
        let p1 = probe.query_pred(&[0, 1, 0, 0], &[], &empty);
        e1 += usize::from((p1.pred >= 0.5) == ((ph ^ 1) == 1));
    }
    assert_eq!(
        snap,
        probe.model_bytes().unwrap(),
        "U3 end probe mutated model"
    );
    let (mean_c0, end_c0, end_c1) = (
        sum_c0 / chk_n.max(1) as f32,
        e0 as f32 / 100.0,
        e1 as f32 / 100.0,
    );
    let ok = pre_st == 2
        && ag.n_states() == 2
        && !ag.has_prior()
        && saw_susp
        && mean_c0 >= 0.95
        && min_c0 >= 0.85
        && end_c0 >= 0.98
        && end_c1 >= 0.95;
    (
        ok,
        pre_st,
        ag.n_states(),
        saw_susp && !ag.has_prior(),
        mean_c0,
        min_c0,
        end_c0,
        end_c1,
    )
}

fn run_u3_functional_self_hidden_parity() -> bool {
    println!("\n-- U3: Unified Functional Self + Recursive Hidden State (Hidden-S4b) --");
    let (mut passed, mut sm0, mut smin0, mut se0, mut se1) =
        (0usize, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for seed in S6_SEEDS {
        let (ok, pre, end, sp, m0, min0, e0, e1) = eval_u3_seed(seed);
        sm0 += m0;
        smin0 += min0;
        se0 += e0;
        se1 += e1;
        passed += usize::from(ok);
        if !ok {
            println!(
                "  MISS seed {seed}: pre={pre} end={end} susp&ret={sp} mid=(mean={m0:.3},min={min0:.3}) end=({e0:.3},{e1:.3})"
            );
        }
    }
    let ok = passed >= 20;
    println!(
        "U3 RESULT: {passed}/{N_SEEDS} (need >=20), mid=(mean={:.3}, min={:.3}), end=({:.3}, {:.3}) => {}",
        sm0 / N_SEEDS as f32,
        smin0 / N_SEEDS as f32,
        se0 / N_SEEDS as f32,
        se1 / N_SEEDS as f32,
        pf(ok)
    );
    ok
}

fn gen_div_pair(
    lo_b: u32,
    span_b: u32,
    lo_q: u32,
    span_q: u32,
    want_div: bool,
    rng: &mut u64,
) -> (u32, u32) {
    let b = lo_b + (next_u32(rng) % span_b);
    let q = lo_q + (next_u32(rng) % span_q);
    let a = if want_div {
        b * q
    } else {
        b * q + 1 + (next_u32(rng) % (b - 1))
    };
    (a, b)
}

fn eval_u4_seed(seed: u64) -> (usize, usize, usize, usize, usize) {
    let mut rng = seed ^ 0x6400_0001;
    let mut lib = OpLibrary::new();
    let mut abs = Abstractor::new(2);
    for t in 0..90u32 {
        let (a, b) = gen_div_pair(2, 8, 1, 5, t % 2 == 0, &mut rng);
        let _ = abs.observe(&[a, b], a.is_multiple_of(b), &mut lib, true);
    }
    assert_eq!(lib.len(), 1, "U4 Stage 2 failed to invent divides op");
    let mut cfg = UnifiedConfig::new(2, 3, seed ^ 0x6400);
    cfg.num_dim = 2;
    cfg.max_concepts = 6;
    let mut ag = UnifiedAgent::new(cfg);
    for ep in 0..400usize {
        ag.reset_episode();
        let mut mode = 0u8;
        let (mut a, mut b) = gen_div_pair(2, 8, 1, 5, (next_u32(&mut rng) & 1) == 0, &mut rng);
        debug_assert!(a <= 60);
        let exp = if ep < 200 {
            50
        } else if ep < 320 {
            15
        } else {
            5
        };
        let (mut pa, mut rew) = (None, 0.0f32);
        for step in 0..10usize {
            let obs = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let act = ag.step_num(&obs, &[a, b], &lib, pa, rew, exp, true);
            pa = Some(act);
            rew = 0.0;
            if act == 1 {
                mode ^= 1;
            } else if act == 0 && mode == u8::from(a.is_multiple_of(b)) {
                rew = 1.0;
                (a, b) = gen_div_pair(2, 8, 1, 5, (next_u32(&mut rng) & 1) == 0, &mut rng);
            }
            if step == 9 {
                let obs2 = [
                    (next_u32(&mut rng) & 1) as u8,
                    (next_u32(&mut rng) & 1) as u8,
                ];
                let _ = ag.step_num(&obs2, &[a, b], &lib, pa, rew, 0, true);
            }
        }
    }
    let snap = ag.model_bytes().unwrap();
    let (mut rew_n, mut fk_n, mut fb_n) = (0usize, 0usize, 0usize);
    for _ in 0..30 {
        ag.reset_runtime();
        let (mut mode, mut want_div, mut pa) = (0u8, true, None);
        let (mut a, mut b) = gen_div_pair(14, 17, 5, 11, want_div, &mut rng);
        assert!(
            (70..=500).contains(&a),
            "U4 eval pair out of 70..=500: a={a}"
        );
        for _ in 0..8usize {
            let obs = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let qa = ag.query_action_num(&obs, &[a, b], &lib, pa).map(|(x, _)| x);
            let fa = ag.select_action_frozen(&obs, &[a, b], &lib, pa);
            assert_eq!(qa, fa, "U4 query_action_num != select_action_frozen");
            let act = fa.unwrap_or(2);
            pa = Some(act);
            if act == 1 {
                fb_n += usize::from(mode == 1);
                mode ^= 1;
            } else if act == 2 {
                fk_n += 1;
            } else if act == 0 && mode == u8::from(a.is_multiple_of(b)) {
                rew_n += 1;
                want_div = !want_div;
                (a, b) = gen_div_pair(14, 17, 5, 11, want_div, &mut rng);
                assert!((70..=500).contains(&a));
            }
        }
    }
    assert_eq!(snap, ag.model_bytes().unwrap(), "U4 frozen mutated model");
    (rew_n, fk_n, fb_n, ag.n_states(), ag.pinned_concepts())
}

fn run_u4_hidden_mode_op_composition() -> bool {
    println!("\n-- U4: Hidden Mode Lock (f^2=id) x Stage 2 OpLibrary (Unseen 70..=500) --");
    let (mut passed, mut s_rew, mut s_fk, mut s_fb) = (0usize, 0usize, 0usize, 0usize);
    for seed in S6_SEEDS {
        let (rew, fk, fb, st, pin) = eval_u4_seed(seed);
        s_rew += rew;
        s_fk += fk;
        s_fb += fb;
        let ok = rew >= 114 && fk <= 4 && fb >= 50 && st <= 4 && pin >= 1;
        passed += usize::from(ok);
        if !ok {
            println!("  MISS seed {seed}: rew={rew}/120 fake={fk} fb={fb} st={st} pinned={pin}");
        }
    }
    let ok = passed >= 19;
    println!(
        "U4 RESULT: {passed}/{N_SEEDS} (need >=19), means=(rew={:.1}/120, fake={:.2}, flips_back={:.1}) => {}",
        s_rew as f32 / N_SEEDS as f32,
        s_fk as f32 / N_SEEDS as f32,
        s_fb as f32 / N_SEEDS as f32,
        pf(ok)
    );
    ok
}

fn run_u5_aliased_control_symmetry() -> bool {
    println!(
        "\n-- U5: Observation-Driven Aliased Control + Encoding Symmetry (R4 in UnifiedAgent) --"
    );
    let empty = OpLibrary::new();
    let (mut passed, mut sum_clr) = (0usize, 0.0f32);
    for seed in S6_SEEDS {
        let mut rng = seed ^ 0x6500_0001;
        let cs = (next_u32(&mut rng) as usize) % 4;
        let js = (cs + 1 + (next_u32(&mut rng) as usize) % 3) % 4;
        let make_obs = |step: usize, cue: u8, r: &mut u64| -> [u8; 4] {
            let mut obs = [
                (next_u32(r) & 1) as u8,
                (next_u32(r) & 1) as u8,
                (next_u32(r) & 1) as u8,
                (next_u32(r) & 1) as u8,
            ];
            obs[cs] = 1 - if step == 0 { cue } else { 0 };
            obs[js] = 1 - u8::from(step == 3);
            obs
        };
        let mut ag = UnifiedAgent::new(UnifiedConfig::new(4, 2, seed ^ 0x6500));
        for ep in 0..900usize {
            ag.reset_episode();
            let cue = (next_u32(&mut rng) & 1) as u8;
            let want = u16::from(1 - cue);
            let exp = if ep < 350 {
                40
            } else if ep < 650 {
                15
            } else {
                5
            };
            let (mut pa, mut rew) = (None, 0.0f32);
            for step in 0..4usize {
                let obs = make_obs(step, cue, &mut rng);
                let act = ag.step_num(&obs, &[], &empty, pa, rew, exp, true);
                pa = Some(act);
                rew = if step == 3 {
                    f32::from(act == want)
                } else {
                    0.0
                };
                if step == 3 {
                    let _ = ag.step_num(&obs, &[], &empty, pa, rew, 0, true);
                }
            }
        }
        let snap = ag.model_bytes().unwrap();
        let mut clears = 0usize;
        for _ in 0..100 {
            ag.reset_runtime();
            let cue = (next_u32(&mut rng) & 1) as u8;
            let want = u16::from(1 - cue);
            let mut pa = None;
            for step in 0..4usize {
                let obs = make_obs(step, cue, &mut rng);
                let qa = ag.query_action_num(&obs, &[], &empty, pa).map(|(a, _)| a);
                let fa = ag.select_action_frozen(&obs, &[], &empty, pa);
                assert_eq!(qa, fa, "U5 query_action_num != select_action_frozen");
                let a = fa.unwrap_or(0);
                pa = Some(a);
                if step == 3 && a == want {
                    clears += 1;
                }
            }
        }
        assert_eq!(snap, ag.model_bytes().unwrap(), "U5 frozen mutated model");
        let clr = clears as f32 / 100.0;
        sum_clr += clr;
        let ok = clr >= 0.95 && ag.n_states() <= 8;
        passed += usize::from(ok);
        if !ok {
            println!("  MISS seed {seed}: clear={clr:.3} st={}", ag.n_states());
        }
    }
    let ok = passed >= 19;
    println!(
        "U5 RESULT: {passed}/{N_SEEDS} (need >=19), mean_clear={:.3} (memoryless_ceil=0.500) => {}",
        sum_clr / N_SEEDS as f32,
        pf(ok)
    );
    ok
}

fn run_u6_noise_and_pure_bisim() -> bool {
    println!("\n-- U6: Interactive White-Noise Zero-Spike & Pure Bisimulation (+ Ablation) --");
    let empty = OpLibrary::new();
    let pat = [1u8, 0, 0];
    let (mut passed, mut ok_a_n, mut ok_b_n, mut off_collapse) = (0usize, 0usize, 0usize, 0usize);
    for seed in S6_SEEDS {
        let mut rng = seed ^ 0x6600_0001;
        let mut ag_n = UnifiedAgent::new(UnifiedConfig::new(3, 3, seed ^ 0x6601));
        let (mut pa, mut rew) = (None, 0.0f32);
        for _ in 0..1000 {
            let obs = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let act = ag_n.step_num(&obs, &[], &empty, pa, rew, 100, true);
            pa = Some(act);
            rew = f32::from((next_u32(&mut rng) & 1) as u8);
        }
        let ok_a = ag_n.n_states() == 1 && ag_n.stats().max_states_seen == 1;
        ok_a_n += usize::from(ok_a);

        let mut ag_b = UnifiedAgent::new(UnifiedConfig::new(1, 0, seed ^ 0x6602));
        let mut ag_off = UnifiedAgent::new(UnifiedConfig {
            enable_bisim: false,
            ..UnifiedConfig::new(1, 0, seed ^ 0x6602)
        });
        for t in 0..600usize {
            let o = [pat[t % 3]];
            let y = f32::from(pat[(t + 1) % 3]);
            let _ = ag_b.observe_pred(&o, &[], &empty, y);
            let _ = ag_off.observe_pred(&o, &[], &empty, y);
        }
        let pre_st = ag_b.n_states();
        let pre_stats = ag_b.stats();
        for t in 600..1200usize {
            let o = [pat[t % 3]];
            let _ = ag_b.observe_pred(&o, &[], &empty, 0.0);
            let _ = ag_off.observe_pred(&o, &[], &empty, 0.0);
        }
        let d_bisim = ag_b.stats().bisim_merged - pre_stats.bisim_merged;
        let d_prune = ag_b.stats().pruned_unreachable - pre_stats.pruned_unreachable;
        let ok_b = pre_st == 3 && d_bisim >= 2 && d_prune == 0 && ag_b.n_states() == 1;
        ok_b_n += usize::from(ok_b);
        off_collapse += usize::from(ag_off.n_states() <= 2);

        let ok = ok_a && ok_b;
        passed += usize::from(ok);
        if !ok {
            println!(
                "  MISS seed {seed}: noise(st={},max={}) | bisim(pre={pre_st}->end={},db={d_bisim},dp={d_prune})",
                ag_n.n_states(),
                ag_n.stats().max_states_seen,
                ag_b.n_states()
            );
        }
    }
    let ok = passed >= 20 && off_collapse <= 2;
    println!(
        "U6 RESULT: {passed}/{N_SEEDS} both (need >=20: a_zero_spike={ok_a_n}, b_pure_bisim={ok_b_n}) | bisim_off collapse={off_collapse}/{N_SEEDS} (need <=2) => {}",
        pf(ok)
    );
    ok
}
