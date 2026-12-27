//! Fast discriminative Stage 14.1 dev tests (dev seeds `881000..=881999`, strictly disjoint from
//! unseen confirmatory seeds `32400..=32447`).

use isla_core::{MetaPhaseConfig, MetaPhasePoolAgent};

use super::{XorPulse, check_shared_eq_debts_seed, eval_xor_cf, obs_xor, pick_eps, r_sign};
use crate::dynamics::rng_f64;

#[test]
fn dev141_1_shared_eq_debts_and_consistent_terminal() {
    for i in 0..6u64 {
        let seed = 881_000 + i;
        assert!(
            check_shared_eq_debts_seed(seed),
            "dev141_1 shared-equation debts check failed on dev seed {seed}"
        );
    }
}

#[test]
fn dev141_2_skewed_90_10_override_and_spatial_ablation() {
    const G: f64 = 0.46;
    let run_arm = |seed: u64, bus_on: bool| -> (f64, f64, f64, f64) {
        let mut cfg = MetaPhaseConfig::new(11, 2, seed);
        cfg.enable_crystal_bus = bus_on;
        let mut ag = MetaPhasePoolAgent::new(cfg);
        let (mut er, mut pr) = (seed * 73_117 + 19, seed * 31_337 + 7);
        let sample = |er: &mut u64, pulse: XorPulse| -> ([f64; 11], usize) {
            let signs: [f64; 5] = std::array::from_fn(|_| r_sign(er));
            let xb = [r_sign(er), r_sign(er)];
            let want = usize::from(
                if pulse == XorPulse::C {
                    signs[0] * signs[1] * signs[4]
                } else {
                    signs[0] * signs[1]
                } > 0.0,
            );
            (obs_xor(G, 0.0, &signs, &xb, pulse), want)
        };
        let (mut o, mut want) = sample(&mut er, XorPulse::B);
        let mut cur_pulse = XorPulse::B;
        ag.step_observe(&o);
        for _ in 0..4_096 {
            let act = pick_eps(&ag.query_q_values(), 0.15, &mut pr);
            let r = 0.25 + 0.5 * f64::from(act == want);
            let nxt = sample(&mut er, XorPulse::B);
            o = nxt.0;
            want = nxt.1;
            ag.step_transition(act, r, &o, true);
        }
        for _ in 0..12_288 {
            let act = pick_eps(&ag.query_q_values(), 0.15, &mut pr);
            let r = if cur_pulse == XorPulse::C {
                0.25 + 0.75 * f64::from(act == want)
            } else {
                0.25 + 0.5 * f64::from(act == want)
            };
            cur_pulse = if rng_f64(&mut er) < 0.10 {
                XorPulse::C
            } else {
                XorPulse::B
            };
            let nxt = sample(&mut er, cur_pulse);
            o = nxt.0;
            want = nxt.1;
            ag.step_transition(act, r, &o, true);
        }
        eval_xor_cf(&ag, seed)
    };
    let (mut both_on, mut both_off) = (0.0, 0.0);
    for i in 0..4u64 {
        let seed = 881_100 + i;
        let on = run_arm(seed, true);
        let off = run_arm(seed, false);
        both_on += on.2 / 4.0;
        both_off += off.2 / 4.0;
    }
    assert!(
        both_on >= 90.0 && (both_on - both_off) >= 35.0,
        "dev141_2 90/10 B:C failed: full_both={both_on:.1}%, nobus_both={both_off:.1}%"
    );
}
