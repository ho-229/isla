# ISLA v2 Stage 13.1 Pre-Registration Specification
## Dimensionless Scale-Invariant Credit, Unbiased Prediction-Swap Sampling, Persistent Behavioral Protection, & Zero-Reward Position-Only Embodied MPC

**Status**: FROZEN PRE-REGISTRATION (Commit 1) — Core (`crates/isla-core/`), `verify 6/6`, development suite (`stage13_1_dev.rs`), confirmatory suite code (`crates/isla-lab/src/dynamics/s13_1.rs`), and this specification are frozen BEFORE running strictly unseen confirmatory seeds `31300..=31323` (Commit 2).

**Archive & Seed Separation**:
- Historical archives remain strictly read-only: `v1` (`73249d7`), `archive/v2-symbolic` (`496e244`), and `archive/v2-stage12` (`16b6d66`).
- Development suite (`crates/isla-lab/tests/stage13_1_dev.rs`): `9100..=9163` (disjoint from Stage 13.0 dev `9000..=9089` and Stage 13.2 exploratory probes `9200..=9295`).
- Hard architectural invariants (`verify 6/6`): `9090..=9098`, `8890..=8899`, `8990..=8999`.
- Strictly unseen confirmatory suite (`crates/isla-lab/src/dynamics/s13_1.rs`): **`31300..=31323`** (24 seeds, NEVER executed before Commit 2).

---

## 1. Core Architectural & Scientific Changes

Building on Stage 13.0's unified 4-pillar substrate (`UnifiedDynAgent`, `RolloutView<'a>`, `TakeoverController`, `CreditCalibrator`), Stage 13.1 closes three concrete implementation bugs, removes sensory unit-scale bias from credit and nomination, eliminates incumbent-loss selection bias from prediction-swap evaluation, and tests zero-reward position-only world-model discovery in real closed-loop MPC:

1. **Structural Bug Fixes (`P0-A`, `P0-B`, `P1`)**:
   - **P0-A (`evict_cone` Intercept Compensation)**: Snapshots `old_active_means` BEFORE removing the evicted dependency cone in `unified/evo.rs`, ensuring exact zero-drift intercept compensation in `rebuild_preserving` when an active child is evicted alongside its root.
   - **P0-B (Ring-Rotation Invariant Sensory Nomination)**: Tracks `max_err_channels` with a ring-rotation-safe scan in `unified_nom.rs` so periodic terminal frames at slot 0 never drop sensory nomination.
   - **P1 (Explicit `RolloutStep::pred_obs: Option<Vec<f64>>`)**: Returns `None` whenever `predict_obs == false` or `act >= act_dim` (eliminating silent zero-vector sentinel ambiguity). `RolloutView<'a>` is split into `unified/rollout.rs` as a one-way DAG leaf holding `&'a UnifiedModel`.
2. **Dimensionless Pre-Observation Credit, Monotonic `obs_scale`, & FWL Orthogonalized Trial Evaluation**:
   - Normalizes reward and observation predictive gains by strictly **pre-observation** target variances $S_{k, t-1}$ (`r_var_ema`, `obs_var_ema`), updated strictly AFTER evaluation and only when `act_n[act] > 0` (preventing step-0 high-offset spikes). Uses pre-observation residual variance `obs_res_ema` for incremental `g_o_pot` while retaining $S_{k, t-1}$ for `pred_swap_stat` and conserved trophic energy.
   - Expands per-channel sensory range monotonically by powers of two (`obs_scale`) with covariant rescaling of linear `Obs(d)` units and immediate post-expansion sync of `states_before` / `phi_before`.
   - Uses shared-$P_\phi$ Frisch–Waugh–Lovell (FWL) orthogonalized trial projection (`ProjCov` in `unified_stats.rs`, $x_\perp = x - q_{\text{proj}}^\top \phi$) with dimensionless condition guard $x_{\perp,\text{var}} \ge 0.01 x_{\text{var}}$ and zero-spike projection compensation on activation.
3. **Unbiased Prediction-Swap Sampling (`P0`) & Persistent Behavioral Protection (`act_proven`)**:
   - **P0 Unbiased `pred_swap_stat` Sampling** (`unified/mod.rs`): Removes filtering by incumbent current-step loss (`l_r_bg_norm > 1e-4 || l_obs_norm > 1e-4`) from both `sw_valid` and inactive `valid`, enforcing `Propose != Validate` over evidence sampling so a 20% challenger cannot displace an 80% incumbent by evaluating only on the incumbent's failures.
   - **Persistent Behavioral Protection (`act_proven`)** & **Low-Exploration Positivity Fix**: Units that earn proven action-value authority retain protection across low-exploration phases where IPW positivity pauses (`eps = 0.01 < IPW_MIN_PROB`), and cleanly revoke protection once positive exploration resumes under null reward. Agreement steps only update `p_disagree` when all arms satisfy `>= IPW_MIN_PROB`.

---

## 2. Explicit Scope Boundaries (Honest Limits Handed Off to Stage 13.2)

To prevent overclaiming, Stage 13.1 explicitly freezes and documents three boundaries verified during independent review:

1. **Self-Fed `ObsFed` Long-Tail Multi-Step Rollout**: Stage 13.1 still performs multi-step imagination by feeding predicted observations back into the graph (`ObsFed`). In linear inertial worlds across 9 sensor encodings, single-step accuracy and median 16-step accuracy are tight, but unconstrained nullspace directions can still cause occasional multi-step self-fed blowups (`> 0.1` in ~3–4% of dev runs; worst dev run `4.013`). `R131-2` gates on 1-step RMSE and 16-step **median** RMSE while reporting mean, max, and `> 0.1` counts verbatim; latent internal-state transition prediction ($P(x_{t+1} \mid x_t, a_t)$) and real multi-step rollout arbitration are explicitly deferred to **Stage 13.2**.
2. **Scope of the P0 Selection-Bias Fix**: The unbiased sampling fix in `unified/mod.rs` specifically resolves `pred_swap_stat` (and inactive `valid`) sample inclusion. Active-unit internal credit and the optional TD branch (`gamma > 0`) are separate paths and are not claimed to be universally free of all selection bias.
3. **Position-Only Closed-Loop MPC Horizon**: On the simple underdamped linear brake task (`R131-4`), inferring hidden velocity from past positions yields a large reduction in error over memoryless `sign(g - p)` and exact same-action exogenous braking discrimination, whereas extending rollout horizon from `H = 1` to `H = 6` provides only a small incremental gain. Both `H = 1` and `H = 6` are reported verbatim.

---

## 3. Hard Architectural Invariants (`verify 6/6`)

All six invariant checks in `crates/isla-lab/src/verify/` must PASS verbatim, including the strengthened P1 `RolloutStep::pred_obs == None` checks in `coord_rollout` (`9090..=9091`) and the Stage 13.0 regression checks.

---

## 4. Pre-Registered Confirmatory Suite (`R131-1`..`R131-4`, 24 Unseen Seeds `31300..=31323`)

Evaluated ONCE on `31300..=31323` in Commit 2 and recorded verbatim in `README.md` without post-hoc threshold edits. Overall Stage 13.1 PASS requires ALL FOUR gates (`R131-1..R131-4`) to pass.

### `R131-1`: Structural Bug Fixes (`P0-A`, `P0-B`, `P1`) & Full-Scale White-Noise Silence
- **`1a` (P0-A `evict_cone` Exact Intercept Compensation)**:
  - `Trophic-OFF Strong` (`trophic_share = 0.0, flip = 0.0`): eviction fires on `>= 12/24` seeds, `max_comp_err < 1e-10`;
  - `Default Weak SNR` (`trophic_share = 0.45, flip = 0.42`): eviction fires on `>= 6/24` seeds, `max_comp_err < 1e-10`;
  - `max_cons < 1e-12`.
- **`1b` (P0-B Periodic-Terminal Sensory Discovery, reset every 16 steps, 4,096 steps)**:
  - Mean 1-step sensory RMSE `<= 0.020`, `max_cons < 1e-12`.
- **`1c` (P1 Explicit `RolloutStep::pred_obs == None`)**:
  - `24/24` seeds return `None` for `predict_obs = false` and out-of-bounds actions with byte-identical `save_bytes`.
- **`1d` (7-Condition Full-Scale + Sparse White-Noise Silence, 4,000 steps each, 168 total runs)**:
  - Continuous 4ch `predict_obs` at `0.01x`, `0.1x`, `1x`, `4x`, `100x`: `silent >= 22/24` on EVERY scale;
  - Discrete `5ch-2act Fair` and `5ch-3act 5%-Sparse` (`adaptive_rls + adaptive_alpha`): `silent >= 22/24` on BOTH;
  - `max_cons < 1e-12` across all 168 runs.

### `R131-2`: Cross-Encoding Continuous Inertial Discovery & Self-Fed Rollout (9 Encodings × 24 Seeds = 216 Runs)
- Empty-pool zero-reward training (8,192 steps, `max_units = 24, max_active_units = 6, substeps = 2`), evaluated on 64 frozen 16-step self-fed rollouts via `RolloutView`, decoded back to physical `(p, v)` units across all 9 encodings (`1x`, `0.5x`, `0.1x`, `4x`, `[0,1]`, `[+4,+5]`, `45° refl det=-1`, `45° rot det=+1`, `1x + 4 distractors`):
  - On EVERY encoding:
    - Mean 1-step physical RMSE `<= 0.025`;
    - **Median** 16-step physical RMSE `<= 0.030`;
    - `isolated = 24/24` (byte-identical `save_bytes` per rollout and `model_bytes()` over frozen evaluation);
    - `max_cons < 1e-12`.
  - Verbatim non-gating boundary reporting: mean, max, sustained step-16 RMSE, and `> 0.1` tail count per encoding, plus **`2b`** mid-life `1x -> 4x` sudden scale-jump diagnostic (`pre16`, `imm32_1s`, `+1k_16s`, `+4k_16s`, `avg_sc`).

### `R131-3`: Finite-Capacity `cap = 1` Dimensionless Competition, Unbiased Swap, & Persistent Behavioral Protection
- **`3a` (Reliability Upgrade, `R^2 36% -> 81%`, Same Amplitude & Marginal, Zero Reward, `cap = 1`)**:
  - Phase 1 (`0..4000`): `s0` active `>= 20/24` AND `p1_mse0 <= 0.72`;
  - Phase 2 (`4000..12000`): `s1` active `>= 20/24` AND `p2_mse1 <= 0.30`.
- **`3a'` (Amplitude Ruler-Swap Invariance, `0.4` vs `1.0`, Both Deterministic `R^2 = 100%`, `cap = 1`)**:
  - Paired arms `(0.4, 1.0)` vs `(1.0, 0.4)`: no ruler-driven preference flip (`|win_s0(A) - win_s0(B)| <= 4`) AND `same_choice >= 16/24`.
- **`3b` (Persistent Behavioral Protection Across Exploration Drop `eps = 0.01` & Clean Revocation, `cap = 1`)**:
  - Phase 1 (`0..5000, eps = 0.20`): action-relevant `D` earns `act_proven` against double-predictive-gain `B` on `>= 18/24` seeds;
  - Phase 2 (`5000..9000, eps = 0.01`): `p2_same_id_4k == p1_prot` (100% continuous same-`UnitId` retention across all 4,000 low-exploration steps), `p2_acc_prot >= 0.95` (and overall `p2_acc >= 0.90`);
  - Phase 3 (`9000..15000, eps = 0.20`, 50/50 WN reward): `p3_prot == 0/24` (100% clean revocation) AND `B` takes over `cap = 1` on `>= 20/24` seeds.
- **`3c` (P0 Unbiased `pred_swap_stat` Sampling, `80%` vs `20%` Disjoint Coverage, Zero Evolution/Action Value)**:
  - `80% Incumbent vs 20% Challenger`: `swapped_to_cand == 0/24` AND `avg_swaps == 0.00`;
  - `20% Incumbent vs 80% Challenger`: `swapped_to_cand == 24/24` AND `avg_swaps <= 1.25`;
  - `max_cons < 1e-12` across `3a..3c`.

### `R131-4`: Zero-Reward Position-Only Embodied Discovery & Frozen Closed-Loop MPC
- Underdamped position-only inertial world (`obs = [p_t]`, hidden velocity `v_t`, zero reward during 8,192-step random exploration with 128-step randomized resets):
- **`4a` (Counterfactual Braking Pairs at Exact `p_t = 0.0, u_{t-1} = +1`, Opposite `v_t = ±0.40`)**:
  - `Pair-A (Action-Generated Momentum)`: `hits >= 44/48` AND `both_ok >= 20/24`;
  - `Pair-B (Same-Action Exogenous Momentum, Identical 8-Step Action Sequence)`: `hits >= 40/48`, `both_ok >= 17/24`, AND `hits(Pair-B) - hits(mem_ablated) >= 14`.
- **`4b` (256-Step Frozen Closed-Loop Goal-Switching `+0.45 -> -0.45`)**:
  - `mae_mpc(H=6) <= 0.048`, `settle_mpc(H=6) <= 0.018`, `mae_sign - mae_mpc(H=6) >= 0.020`;
  - `frozen_exact = 24/24` (byte-identical `model_bytes()`), `max_cons < 1e-12`;
  - Report `rand`, `sign`, `H=1`, `MPC(H=6)`, and `oracle(H=6)` verbatim.

---

## 5. Stop Conditions & Handoff to Stage 13.2

- Any gate failure in `R131-1..R131-4` is recorded verbatim as `FAIL` in `README.md` with zero post-hoc threshold adjustments or Commit 1 edits.
- Upon recording Stage 13.1 Commit 2, proceed to **Stage 13.2**: internal-state transition prediction ($P(x_{t+1} \mid x_t, a_t)$) for unseen-action compositional generalization, decaying-gain weak-relation discovery, confounded-composition falsifiability (reversal trap), real multi-step rollout arbitration, and unified continuous influence dynamics $G(\lambda) = 2\lambda E[eD] - \lambda^2 E[D^2]$.
