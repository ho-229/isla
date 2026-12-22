# ISLA v2 Stage 13.6 Pre-Registration Specification
## Nomination Scaffolding Teardown, Directional External/Latent Credit (`G_0 / L`), Same-Coordinate Swap Deployment, & Dormant Rollout Read-Boundary / Stability Fixes

**Status**: FROZEN PRE-REGISTRATION (Commit 1) — Core (`crates/isla-core/`), `verify 6/6`, development & equivalence suites (`crates/isla-lab/tests/stage13_6_dev.rs`, `crates/isla-lab/tests/equiv_org_probe/`), confirmatory suite (`crates/isla-lab/src/dynamics/s13_6.rs`), and this specification are frozen BEFORE executing strictly unseen confirmatory seeds **`31800..=31847`** (Commit 2).

**Archive & Seed Separation**:
- Frozen historical archives remain strictly read-only: `v1` (`73249d7`), `archive/v2-symbolic` (`496e244`), `archive/v2-stage12` (`16b6d66`), and `archive/probe-stage13-3-schur-shadow` (`e0232fe`).
- Development suite (`crates/isla-lab/tests/stage13_6_dev.rs`): `797000..=797047` (dev seeds, strictly disjoint from all confirmatory seeds).
- Read-only Equivalence Transformation Probe (`crates/isla-lab/tests/equiv_org_probe/`): `810000..=810023`, `820000..=820015`, `830000..=830015`, `9148..=9163` (dev/diagnostic seeds only).
- Hard architectural invariants (`verify 6/6`): `9090..=9099`, `8890..=8899`, `8990..=8999`.
- Strictly unseen confirmatory suite (`crates/isla-lab/src/dynamics/s13_6.rs`): **`31800..=31847`** (48 unseen seeds, NEVER executed before Commit 2).

---

## 1. Scientific Motivation & Core Architectural Scope

Stage 13.6 executes the structural teardown handed off by Stage 13.5 while closing four causal credit and read-boundary defects exposed during Stage 13.6 development and whole-organism life-history auditing:

1. **Task-Agnostic Nomination Teardown (`crates/isla-core/src/dynamics/unified_nom.rs`, `770 -> 340` lines)**:
   - Removes all hardcoded discrete statistical-to-structural translators (channel round-robin, lag-copy / bilateral-antisymmetric product / unilateral-gate translation rules) from `unified_nom.rs`.
   - Replaces them with uniform candidate micro-step replay over the bounded experience ring (`<= 128` frames, 16 candidates + pairwise recombination), keeping `Propose != Validate` strictly intact.
2. **Per-Candidate Independent FWL Projection (`UniUnit::phi_proj`)**:
   - Replaces the single shared `ProjCov` in `UnifiedModel` with per-candidate `UniUnit::phi_proj`, ensuring each candidate's projection coefficients `q_proj` and inverse covariance share the exact same post-birth experience window (eliminating the `A -> B` simultaneous duplicate-A self-cancellation trap, recovering `6/48 -> 48/48` in dev).
3. **Directional External vs. Latent Credit Separation (`G_0` vs. `L`) & Same-Coordinate Swap**:
   - Explicitly separates externally grounded basis `ext_active_ids` (`G_0`: read by `r_core`, `u_core`, `v_state`, `obs_core`, `q_proj`, `phi_proj`, and `dormant`) from full active union `active_ids = G_0 U L` (read by `state_core`).
   - Pure internal `state_promo` units enter `L` ONLY — they NEVER enter `G_0` or mutate `r_core`/`obs_core` weights (closing the cross-target credit leak that produced `105,285` peaks when an internally promoted unit carried unverified observation weights into `obs_core`).
   - External admissions warm-start **only** on targets statistically passed (`r_passed`, per-channel `obs_ch_passed`), leaving unpassed heads at exact `0.0` initial weight (`0.0` unexecuted jump).
   - Full-cap predictive swaps (`best_pred_swap`) evaluate candidates in the exact surviving basis `M - j` (`x_swap = x_perp + q_j * (x_j - mu_j)`, surviving-basis variance guard `surv_perp_var`, scale-covariant RLS denominator floor `1e-4 * x_var`), require the candidate to pass at least one external target over `M - j` (`w_r_opt.is_some() || !obs_list.is_empty()`) so zero-value candidates cannot free-ride on a victim's negative LOO, and skip the uninitialized `age == 1` birth-zero transient in `update_unit_post_stats`, blocking collinear clones of surviving units (`0/16` dev) while preserving genuine novel swaps (`16/16` dev) and zero-reward continuous velocity discovery (`Pair-B` `54/64`, `0/288 Copy(p_t)` dev).
4. **Two P0 Hard Contract Fixes Discovered by the Equivalent Organization Probe (`T5`)**:
   - **P0-1 (Unconditional Dormant Kalman Stability, `dormant.rs`)**: Uses consistent unclamped `x_tilde_sq_raw = x_perp^2 / sigma_x2` in both `denom = 1 + p_aa * x_tilde_sq_raw` and `cov_scale = x_tilde_sq_raw / denom`, guaranteeing `0 <= K H < 1` and PSD `p_fast` unconditionally (eliminates exponential `b_fast -> +-1e6` oscillation on sudden low-variance channel impulses).
   - **P0-2 (Explicit `Latent` Rollout Read Boundary, `rollout.rs` & `mod.rs`)**: `RolloutView` tracks `step_idx`; in `Latent` mode (`state_core` advances only `active_ids`), `step_idx >= 1` disables dormant pool reading (`allow_dormant = false`), preventing `Latent` rollouts from reading stale un-advanced dormant pool states (`k == 0` stays bit-exact with `query_reward(act)`, `ObsFed` continues stepping the whole pool).

---

## 2. Explicit Scientific Boundaries & Known Open Frontiers (Kept Verbatim)

Stage 13.6 is a **clean substrate convergence milestone**, NOT a claim that all open whole-organism credit problems are solved. Four empirically documented boundaries are kept explicitly open and disclosed verbatim in both dev (`equiv_org_probe.rs`) and confirmatory reports:

1. **Per-Slot Incumbent Calibration `G` (`inc_slots`) Representation-Equivalence Trade-Off (CE-3)**:
   - Retaining `inc_slots` preserves `stage13_5_dev` (`6/6`) and `L4 -> F1:ShiftInert` fast adaptation (`0.7950`, `21/24`), whereas `NoG` improves `F5` (`21/24`) and halves `Raw 1-step vs 3-step MPC` disagreement while failing `DEV135-2/5` silent return (`3/6`), and whole-head `ScalarG` achieves exact `GL(d)` invariance (`<= 4.44e-16`) + `DEV135 6/6` while losing `-0.059` on nonzero-mean shifted `F1`.
   - Therefore Stage 13.6 lands with `inc_slots` + P0-1/P0-2 fixes (`Arm 0`, lifting dev `L4 -> F5` `15/24 -> 19/24` and `F6` `0.848 -> 0.900`) and explicitly records `G`'s basis dependence (`equiv_org_probe` T2/T3) as an open research frontier for the next stage.
2. **Duplicate / Cancelling Pair Leave-One-Out Mutual Protection (CE-1)**:
   - `equiv_org_probe` T2B demonstrates two distinct LOO failure modes under white noise: cancelling splits (`+W, -W`) survive indefinitely via positive predictive LOO (`16/16` at 3,072 steps), and even zero-cancellation positive splits (`w/2, w/2`) starve `TwoArmStat` disagreement (`pi_full == pi_minus`), lingering past 1,024 steps before decaying. `F3:PureNoise` active-step fraction is disclosed verbatim in `R136-5`.
3. **Rare Tail Extrapolation Spikes Under Unbounded Multi-Regime Drift (CE-2)**:
   - `G_0/L` separation eliminates cross-target internal-promotion peaks (`105,285`), while rare `ObsFed` Jensen/collinearity tail spikes (e.g. dev `798202`) can still occur under simultaneous `adaptive_alpha` + `adaptive_rls` + full-cap swap. `R136-4` discloses `Pk>1`, `Pk>10`, and `MaxPk` verbatim across all 144 unseen continuous lives.
4. **1-Step Raw Credit (`pi_full`) vs. 3-Step `Auto MPC` Controller Gap (CE-4a)**:
   - `pi_full` evaluates raw 1-step `r_core`, whereas embodied MPC runs 3-step `Auto` rollouts with `G + D`; raw-vs-MPC disagreement rate is disclosed verbatim in `R136-5`.

---

## 3. Hard Architectural Invariants (`verify 6/6` + `isla-core 19/19`)

- All 6 suites in `crates/isla-lab/src/verify/` PASS verbatim, now additionally enforcing `G_0 / L` strict separation (`state_promo` never enters `ext_active_ids`) inside `coord_rollout`.
- `crates/isla-core` (`19/19` unit tests) additionally verifies unconditional dormant Kalman stability under `40,000x` impulse (`x_perp^2 / sigma_x2`) and bit-exact `Latent k >= 1` zero stale dormant reading.
- `crates/isla-lab/tests/equiv_org_probe/` (`T1–T5`) stays in the workspace as a permanent read-only equivalence & read-boundary regression suite.

---

## 4. Pre-Registered 6-Experiment Confirmatory Suite (`R136-1`..`R136-6`, Unseen Seeds `31800..=31847`)

Evaluated ONCE on strictly unseen seeds **`31800..=31847`** in Commit 2 via `par_map_seeds` and recorded verbatim in `README.md`. Every experiment tracks its own independent `max_cons < 1e-12`. Overall Stage 13.6 PASS requires ALL SIX gates (`R136-1..R136-6`) to pass.

### `R136-1`: Directional Credit Isolation (`G_0 / L`) & Full-Cap Swap Integrity (48 Seeds `31800..=31847`)
- **1a (`G_0/L` & Per-Target Warm-Start Isolation)**: On `O_0`-only, `R`-only, and `state_promo` (`L`-only) setups across 48 seeds: `0/48` cross-target weight leaks (`exact 0.0`), `0/48` `state_promo` leaks into `ext_active_ids`.
- **1b (Full-Cap Same-Coordinate Swap)**: Collinear clone swap rate `<= 2/48`, genuine novel swap rate `>= 42/48`.
- **1c**: `max_cons < 1e-12`.

### `R136-2`: 340-Line Task-Agnostic Nomination Teardown & Independent FWL Projection (48 Seeds `31800..=31847`)
- **2a (Empty-Pool Composition & Gated Hold)**:
  - 3-way parity `o0*o1*o2` (`8,192` steps, `substeps=2`, `cap=28/4`, gating ON): frozen return `>= 0.80` on `>= 40/48` seeds;
  - 4-way parity `o0*o1*o2*o3` (`12,288` steps, `substeps=2`, `cap=32/4`, gating ON): frozen return `>= 0.80` on `>= 18/48` seeds;
  - 64-step gated memory hold (Task A, `12,288` steps, `cap=24/4`): 64-step hold accuracy `>= 0.90` on `>= 36/48` seeds.
- **2b (`A -> B` Simultaneous Duplicate-A Stress)**: Injecting an exact clone of `A` + true `B` on the switch tick still activates `B` on `>= 44/48` seeds.
- **2c**: `max_cons < 1e-12`.

### `R136-3`: Position-Only Hidden Velocity (`Pair-B`) & 9-Encoding `Auto` Rollout Stability
- **3a (`Pair-B` Braking & Closed-Loop MPC, 48 Seeds `31800..=31847`)**: Zero-reward position-only inertial world (`8,192` steps, `cap=24/6`): bidirectional `Pair-B` `both_ok >= 36/48`, 256-step frozen closed-loop `MPC MAE <= 0.050`, `Copy(p_t)` active leaks `<= 2/48`.
- **3b (9-Encoding 16-Step `Auto` Inertial Rollout, 24 Seeds `31800..=31823` × 9 = 216 Runs)**: `> 0.1` physical rollout error count `<= 2/216`.
- **3c**: `max_cons < 1e-12`.

### `R136-4`: 144-Life Multi-Regime Continuous Stability Under `DirFrg` (48 Seeds `31800..=31847` × 3 Configs)
- Exact Stage 13.4 randomized multi-regime continuous life (`24,576` steps, step-by-step 3-step rollout monitoring) across `{Default DirFrg, AdaptRLS DirFrg, AdaptBth DirFrg}`.
- **Gates**:
  - `AdaptRLS DirFrg` & `AdaptBth DirFrg` mean life return `>= 0.75`;
  - Total severe peaks (`Peak > 10.0`) across all 144 lives `<= 5/144`, and `Default DirFrg` `Peak > 10.0 <= 1/48`;
  - `max_cons < 1e-12`.
- **Verbatim Non-Gated Disclosure**: `MeanR, MedR, P10, Min, Pk>1, Pk>10, MaxPk` per config.

### `R136-5`: Whole-Organism `L4 -> {F1, F2, F3, F5, F6}` P0 Stability & Capability (24 Seeds `31800..=31823`, 120 Unseen Lives)
- Single ALL-ON whole-organism config (`DormantMode::MetaLearned`, `DirFrg`, `adaptRLS`, `adaptAlpha`, `latent_discovery`, 3-step `Auto MPC` `eps=0.15`), `L4:CompScaff` (`16,384` steps) forked into `{F1, F2, F3, F5, F6}` (`4,096` steps each).
- **Gates**:
  - **P0-1 Unconditional Dormant Kalman Stability**: `max |b_fast| < 100.0` across all 120 lives;
  - **P0-2 `Latent k >= 1` Read Boundary**: `0` stale un-advanced dormant reads (`max |d_dorm(Latent, k>=1)| <= 1e-12`) across all sampled steps;
  - **Whole-Organism Capability**: `F5:Boot4Way` solved (`late1k >= 0.75`) `>= 14/24`, `F6:ChanShift` mean `Full_R >= 0.85`, non-F3 4-future mean `Full_R >= 0.79`;
  - `max_cons < 1e-12`.
- **Verbatim Non-Gated Disclosure**: `F3:PureNoise` active-step `%`, `Raw 1-step vs 3-step Auto MPC` disagreement `%`, and per-future `Full_R, Late1k, Solved, PeakR3m`.

### `R136-6`: Empty-Pool White-Noise Silence & Representation-Permutation Equivalence (48 Seeds `31800..=31847`)
- **6a (Empty-Pool 10-Channel 4-Action WN Silence)**: `48/48` silent (`max_c_seen == 0.0 && active_steps_total == 0`) under BOTH `DormantMode::Off` and `DormantMode::MetaLearned`.
- **6b (Active-Basis Permutation Equivalence, 16 Unseen Trained Continuous Checkpoints `31800..=31815`)**: Reversing `ext_active_ids` & `active_ids` with exact full state transport keeps step-0, 1-step, and 64-step raw/calibrated predictions within `< 1e-10` with `0` greedy action flips.
- **6c**: `max_cons < 1e-12`.

---

## 5. Stop Conditions & Handoff

- Any gate failure in `R136-1..R136-6` is recorded verbatim as `FAIL` in `README.md` without post-hoc threshold edits or Commit 1 modifications; historical Stage 13.0–13.5 confirmatory suites are also re-run and recorded verbatim.
- Upon recording Stage 13.6 Commit 2, next-stage main-line research proceeds cleanly from this unified substrate toward **representation-equivariant credit & calibration convergence (CE-1 / CE-3 / CE-4a)** and **autonomous reachability & yoked-exposure multi-layer bootstrapping**.
