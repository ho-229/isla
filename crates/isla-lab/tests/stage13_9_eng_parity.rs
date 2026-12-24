//! Stage 13.9 Engineering Consolidation Verification (`867000..=867099`, strictly disjoint from
//! all confirmatory seeds):
//! 1. Verifies ZERO unattributed external membership adds/drops and ZERO duplicate ledger entries
//!    across full canonical `L4 (16,384) -> {F1, F2, F3, F5, F6} (4,096)` lives via shared
//!    `isla_lab::embodied_l4` (`WG=0` and `WG=1`, `Raw / Cal / MpcH3`).
//! 2. Verifies bit-exact score & trajectory equivalence between `MpcH3` (`24` advances) and
//!    `MpcH3PrefixReuse` (`8` advances) under `gamma = 0.0`.
//! 3. Verifies mid-run `save_bytes`/`load_bytes` byte-identical continuation and `learn = false`
//!    invariance across the unified external-membership commit path.

use isla_core::{UnifiedDynAgent, load_bytes, save_bytes};
use isla_lab::embodied_l4::{
    ControllerKind, ExtLedgerStats, L4_FUTURE_STEPS, L4_TRAIN_STEPS, L4Future, L4FutureEnv,
    L4TrainEnv, controller_scores, ext_active_ids, run_l4_future, select_action, train_l4,
};
use isla_lab::par_map_seeds;

#[test]
#[ignore = "Superseded by Stage 13.10: asserts legacy `agg.free_slot_adds > 0`, whereas Stage 13.10 unifies all external G_0 admissions through `OrgShadow` (`free_add == 0`); zero-bypass/zero-duplicate L4 audit moved to `stage13_10_dev::dev1310_4`"]
fn eng139_1_unified_ext_ledger_zero_unattributed_full_l4() {
    // 8 dev seeds x (16,384 train + 5 x 4,096 futures = 36,864 steps/seed = 294,912 steps total)
    const N8: usize = 8;
    const BASE: u64 = 867_000;
    for &(dis_cal, label) in &[(false, "WG=1"), (true, "WG=0")] {
        let rows = par_map_seeds(N8, |s| {
            let seed = BASE + (s as u64);
            let (ckpt, mut tot_ledger) = train_l4(
                seed,
                dis_cal,
                false,
                ControllerKind::MpcH3PrefixReuse,
                L4_TRAIN_STEPS,
            );
            let mut max_cons = ckpt.conservation_error();
            let mut nf3 = 0.0;
            for &fut in &L4Future::ALL {
                let (_, res) = run_l4_future(
                    &ckpt,
                    seed,
                    fut,
                    ControllerKind::MpcH3PrefixReuse,
                    L4_FUTURE_STEPS,
                );
                tot_ledger.merge(&res.ledger);
                max_cons = max_cons.max(res.conservation_err);
                if fut != L4Future::F3PureNoise {
                    nf3 += 0.25 * res.full_return;
                }
            }
            (tot_ledger, nf3, max_cons)
        });
        let mut agg = ExtLedgerStats::default();
        let mut nf3_sum = 0.0;
        let mut max_cons = 0.0f64;
        for (l, nf3, cons) in &rows {
            agg.merge(l);
            nf3_sum += *nf3;
            max_cons = max_cons.max(*cons);
        }
        eprintln!(
            "  eng139_1 [{label}]: nonF3={:.4} | free_add={} org_add={} org_drop={} cone_evict={} | unattr=({},{}) dup={} | seeds(inst/trial/exist/zero)=({}/{}/{}/{}) | cons={max_cons:.2e}",
            nf3_sum / (N8 as f64),
            agg.free_slot_adds,
            agg.org_shadow_adds,
            agg.org_shadow_drops,
            agg.cone_evict_drops,
            agg.unattributed_adds,
            agg.unattributed_drops,
            agg.duplicate_entries,
            agg.seed_installed,
            agg.seed_trial_fallback,
            agg.seed_existing,
            agg.seed_zero
        );
        assert_eq!(agg.unattributed_adds, 0, "unattributed ext adds in {label}");
        assert_eq!(
            agg.unattributed_drops, 0,
            "unattributed ext drops in {label}"
        );
        assert_eq!(
            agg.duplicate_entries, 0,
            "duplicate ledger entries in {label}"
        );
        assert_eq!(agg.cone_evict_drops, 0, "unexpected cone bypass in {label}");
        assert!(agg.free_slot_adds > 0 && agg.org_shadow_adds > 0 && agg.org_shadow_drops > 0);
        assert!(max_cons < 1e-12);
    }
}

#[test]
fn eng139_2_prefix_reuse_mpc_bit_exact_and_checkpoint_roundtrip() {
    // Verify `MpcH3` vs `MpcH3PrefixReuse` bit-exact plan scores & final `save_bytes`,
    // plus mid-run checkpoint continuation and `learn = false` byte-identity.
    let rows = par_map_seeds(4, |s| {
        let seed = 867_100 + (s as u64);
        let (mut ag_full, led_full) = train_l4(seed, false, false, ControllerKind::MpcH3, 2_048);
        let (ag_fast, led_fast) =
            train_l4(seed, false, false, ControllerKind::MpcH3PrefixReuse, 2_048);
        assert_eq!(led_full, led_fast);
        let b_full = save_bytes(&ag_full).expect("save full");
        let b_fast = save_bytes(&ag_fast).expect("save fast");
        assert_eq!(b_full, b_fast, "prefix-reuse MPC diverged on seed {seed}");

        // Check bit-exact plan scores across a 256-step F1 rollout + mid-run save/load parity
        let mut env_a = L4FutureEnv::new(seed, L4Future::F1ShiftInert);
        let mut env_b = env_a.clone();
        let mut pr_a = L4FutureEnv::initial_policy_rng(seed, L4Future::F1ShiftInert);
        let mut pr_b = pr_a;
        let mut ag_reloaded: UnifiedDynAgent = load_bytes(&b_full).expect("reload");

        // Verify `learn = false` leaves `model_bytes()` strictly byte-identical
        let m_full = ag_full.model_bytes();
        let mut frozen = ag_full.clone();
        let mut f_env = env_a.clone();
        let mut f_pr = pr_a;
        for _ in 0..32 {
            let (act, probs) = select_action(&frozen, ControllerKind::MpcH3PrefixReuse, &mut f_pr);
            let (obs, r) = f_env.step(act);
            frozen.step_transition_with_policy(act, Some(&probs), r, &obs, false, false);
        }
        assert_eq!(frozen.model_bytes(), m_full);

        let mut score_checks = 0usize;
        for _ in 0..256 {
            let s_full = controller_scores(&ag_full, ControllerKind::MpcH3);
            let s_fast = controller_scores(&ag_full, ControllerKind::MpcH3PrefixReuse);
            assert_eq!(s_full[0].to_bits(), s_fast[0].to_bits());
            assert_eq!(s_full[1].to_bits(), s_fast[1].to_bits());
            score_checks += 2;

            let (a1, p1) = select_action(&ag_full, ControllerKind::MpcH3, &mut pr_a);
            let (o1, r1) = env_a.step(a1);
            let prev = ext_active_ids(&ag_full);
            ag_full.step_transition_with_policy(a1, Some(&p1), r1, &o1, false, true);
            let cur = ext_active_ids(&ag_full);
            let mut l = ExtLedgerStats::default();
            l.record_step(&prev, &cur, &ag_full.stats().step_ext_transitions);
            assert_eq!(l.unattributed_adds, 0);
            assert_eq!(l.unattributed_drops, 0);
            assert_eq!(l.duplicate_entries, 0);

            let (a2, p2) = select_action(&ag_reloaded, ControllerKind::MpcH3PrefixReuse, &mut pr_b);
            let (o2, r2) = env_b.step(a2);
            ag_reloaded.step_transition_with_policy(a2, Some(&p2), r2, &o2, false, true);
        }
        assert_eq!(
            save_bytes(&ag_full).expect("save a"),
            save_bytes(&ag_reloaded).expect("save b")
        );

        // Also check `Raw` and `Cal` controllers run cleanly on shared L4TrainEnv
        let mut ag_raw = ag_full.clone();
        let mut tenv = L4TrainEnv::new(seed + 77);
        let mut rpr = L4TrainEnv::initial_policy_rng(seed + 77);
        for ctrl in [ControllerKind::Raw, ControllerKind::Cal] {
            let (act, probs) = select_action(&ag_raw, ctrl, &mut rpr);
            let (obs, r) = tenv.step(act);
            ag_raw.step_transition_with_policy(act, Some(&probs), r, &obs, false, true);
        }
        score_checks
    });
    let total_checks: usize = rows.iter().sum();
    eprintln!(
        "  eng139_2 PASS: {total_checks} bit-exact prefix-reuse scores, ckpt & learn=false exact"
    );
}
