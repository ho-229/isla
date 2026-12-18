# ISLA v2 Stage 12.2 Specification (Pre-Registered & Frozen Before Confirmatory Runs)

## 1. Research Question & Scope (Equation-Level Convergence)

Independent audit of Stage 12.1 (`87ab504` / `4853360`) and exploratory equation-level prototypes established four structural limitations in Stage 12's `DynAgent`:
1. **Readout quadratic shortcut (`Prod(a, b)`)**: Stage 12's readout (`SmallRls`) supplied free pairwise products `x_i * x_j` and squares `x_i^2`, hiding whether multiplication and higher-order composition were actually discovered inside the dynamical graph.
2. **No same-`UnitId` reversible memory**: in Stage 12.1 `D121-3`, all `43/43` Phase-1 authoritative units were evicted during 6,000 steps of white noise (`0/43` survived to Phase 3); Phase-3 recovery was pure re-discovery from scratch over another 18,000 steps.
3. **Single-tick blind search bottleneck on strict 4-bit product (`y_t = a_t b_t c_t d_t`)**: Stage 12.1 baseline (`D121-4b`) achieved only `0.5165 [1/24]` from an empty pool because single-tick synchronous propagation delayed multi-hop products and unguided random mutation rarely hit a 2-parent composition chain inside the pool window.
4. **End-of-run-only white-noise check**: verifying `auth == 0` only at the final step cannot rule out transient false-positive activations earlier in the trajectory.

Stage 12.2 introduces a clean, standalone minimal unified dynamical learner — `UnifiedDynAgent` (`crates/isla-core/src/dynamics/unified.rs`) — leaving Stage 12 / 12.1 `DynAgent` (`dynamics/mod.rs`), `relation/`, and all historical frozen modules byte-identical.

## 2. Architecture (`crates/isla-core/src/dynamics/unified.rs`)

1. **Single Universal Bounded Gated Bilinear Equation (`K = 2` Micro-Ticks)**:
   - Every unit $i$ carries scalar state $x_i \in [-1, 1]$ and ports $(j, k, l, \alpha)$ with $\alpha \in \{1.0, 0.5, 0.25, 0.125\}$.
   - On each environment step, all units update synchronously for `substeps = 2` internal micro-ticks:
     $$g_l = \mathrm{clamp}\!\left(\frac{1 + x_l}{2},\, 0,\, 1\right), \qquad x_i^{+} = \mathrm{clamp}\!\left(x_i + \alpha_i g_l (x_j x_k - x_i),\, -1,\, 1\right).$$
   - All multiplication, gating, lag, and 2-step subtraction live inside the graph.
2. **Strictly Linear Active Readout (`LinRls`, ZERO `Prod(a, b)`) + `O(1)` Scalar Inactive Evaluator**:
   - Action values are strictly linear over currently active units ($c_i > 0$, capped at `max_active_units = 8`):
     $$Q(x, a) = \hat{R}(x, a) + \gamma \hat{U}(x, a), \qquad \phi(x) = [1,\, c_{i_1}(x_{i_1}-\bar{x}_{i_1}),\, \dots,\, c_{i_m}(x_{i_m}-\bar{x}_{i_m})].$$
   - **Zero** quadratic `Prod(a, b)` features in `r_core`, `u_core`, or `v_state`; **zero** `TrialProbe` partner matrices; **zero** `DyadProbe`; **zero** global probe wiping when the active set changes.
   - Inactive units ($c_i = 0$) evaluate strictly prospective potential gain $g_i(1)$ via an `O(1)` local 1D scalar predictor (`w_trial[act]`, `u_trial[act]`, `lr = 0.06 / (1 + x_c^2)`) updated strictly post-evaluation; active units evaluate exact linear leave-one-out potential gain $g_i(1)$ and exact pre-update actual contribution $g_i(c_i)$.
3. **Exact Single-Rate Exponential-Forgetting Blocked Welford (`BlockStat`) + Active Hysteresis**:
   - Each unit aggregates prospective gains into time-and-count blocks (`blk_cnt >= 6 && blk_ticks >= 32`) with a single fixed forgetting rate `BLOCK_RHO = 0.92`, exact Kish effective sample size $n_{\text{eff}} = w_1^2 / w_2$, and unbiased weighted variance $m_2 / (w_1 - w_2 / w_1)$.
   - Activation from $c = 0$ requires `x_var >= 1e-4`, `blocks >= 8`, `gain_mean > 0.0015`, and `t_stat >= 4.2`.
   - Staying active ($c > 0$) uses clean hysteresis (`x_var >= 1e-4 && gain_mean > 0.00075 && t_stat >= 1.5`), preventing chattering on slow non-stationary regimes while still deactivating cleanly to $c = 0$ when a law vanishes under white noise.
4. **Conserved Trophic Credit, Zero-Dangling Atomic Cone GC, and Natural Dormant Retention**:
   - Exact pre-update actual contribution $g_i(c_i)$ drives organism-capped external surplus injection and cycle-safe upstream trophic energy transfer (`trophic_share = 0.45`), maintaining closed-system 3-term conservation:
     $$|\text{energy\_gained\_total} + \text{pass\_buf\_total} + \text{evicted\_pass\_buf\_total} - \text{ext\_injected\_total}| < 10^{-11}.$$
   - Transitive dependent-cone eviction (`evict_cone`) enforces `dangling_ref_count() == 0` on every step.
   - Units whose cumulative `direct_gain_total + trophic_in_total > 1.0` are marked `proven`; when `enable_dormant_retention = true`, quiet proven cones ($c = 0$) are naturally retained inside the unit pool up to `dormant_cap = max_units / 6` (8 units) with **no** separate `DormantBank`, enabling same-`UnitId` re-awakening.
5. **Strictly Separated `Propose != Validate` Residual-Guided Nomination & Full-Trajectory WN Tracking**:
   - Evolution (`mutate_interval = 12`, `max_units = 48`) draws `nomination_candidates = 16` canonical mutants and scores them over a local 128-step ring buffer of past observations, substep states, actions, and immediate residuals `err_r` (`pick_by_residual`, with `shuffle_nomination_residual` matched ablation).
   - Nominated units enter at $c = 0$ with fresh zero `BlockStat` and zero `w_trial`; validation uses strictly future post-birth transitions.
   - `UnifiedDynStats` tracks `max_c_seen` and `active_steps_total` over the entire trajectory.

## 3. Seed Disjointness & Freeze Boundary

- **Dev tests (`stage12_2_dev.rs`)**: **`8200..=8279`**.
- **`verify` Check #21 (`stage12_2_unified`)**: **`8280..=8295`**.
- **Confirmatory suite (`stage12_2`, `crates/isla-lab/src/dynamics/s12_2.rs`)**: 24 strictly unseen seeds **`30500..=30523`** (disjoint from all prior dev and confirmatory ranges).
- **Freeze boundary**: `crates/isla-core/src/dynamics/unified.rs`, `crates/isla-core/src/dynamics/mod.rs`, `crates/isla-core/src/lib.rs`, `crates/isla-core/tests/stage12_2_dev.rs`, `crates/isla-lab/src/verify/`, and `docs/SPEC-STAGE12.2.md` are frozen in Commit 1 before implementing or running `stage12_2`. All prior frozen cores and specs (`dynamics/mod.rs` default behavior, `relation/`, `docs/SPEC.md`, `docs/SPEC-STAGE12.md`, `docs/SPEC-STAGE12.1.md`, branch `v1` at `73249d7`) remain unchanged.

## 4. Confirmatory Benchmarks & Pass Criteria (`30500..=30523`)

All multi-arm experiments use strictly separated per-seed `env_rng`, `policy_rng`, and `eval_rng` streams so paired arms see identical environment dynamics and evaluation streams.

1. **`verify` Check #21 (`stage12_2_unified`)**:
   - Boundedness, exact 2-step continuous subtraction `< 1e-14`, active directed 3-cycle 3-term conservation `< 1e-11`, read-only `&self` queries, frozen `model_bytes()` under `learn = false` and `step_observe_with_gate_override`, checkpoint continuation parity, 6,000-step zero-dangling evolution across 3 trophic arms, and full-trajectory white-noise silence (`max_c_seen == 0.0 && active_steps_total == 0`).
   - **Pass**: `PASS` (all 21 verify checks pass).
2. **`D122-1` (Strictly Linear Local Expressivity — ZERO `Prod(a, b)` in Readout)**:
   - **`D122-1a` (`S2-E0` Active Value-of-Information Gate-Pause, `8,000` train episodes / `1,000` frozen eval episodes)**:
     - Fixed 5-unit graph (`u`, `u_lag`, `m = x2 * u_lag` gated by `Act(3)`, `q = Act(3)`, `t1 = q * q`) under strictly linear readout.
     - **Gate**: `mean_ret >= 0.92` AND `>= 22/24` seeds with `ret >= 0.90` (Bayes optimum `0.9500`, passive ceiling `0.5500`).
   - **`D122-1b` (`E3-E0` Unit-to-Unit Gated Plasticity, `6,000` train / `4,000` frozen eval)**:
     - Fixed 3-unit `K = 2` chain (`u1 = a * b -> u2 = lag(u1) -> m = latch(y, gate = u2)`): Real vs Matched-Write-Rate Shuffled Gate vs Ungated (`enable_gating = false`).
     - **Gate**: Real `mean_acc >= 0.85`, Real beats BOTH Shuffled-Gate AND Ungated by `>= +0.25` mean accuracy, and `>= 22/24` seeds satisfy `real >= 0.85 && real > shuf + 0.25 && real > off + 0.25`.
3. **`D122-2` (Empty-Pool Strict 4-Bit Product `y_t = a_t b_t c_t d_t` — ZERO `DyadProbe`, ZERO `Prod` in Readout, `24,000` train / `2,000` frozen eval)**:
   - Mathematically strict `50.0%` 1-unit ceiling (Stage 12.1 baseline `D121-4b`: `0.5165 [1/24]`).
   - 4 paired arms: **Default** (Real Residual Nomination + Trophic ON), **Shuf-Res** (`shuffle_nomination_residual = true`), **Shuf-Trophic** (`shuffle_trophic_recipient = true`), and **Trophic-OFF** (`enable_trophic_credit = false`).
   - **Gate**:
     - Default `mean_acc >= 0.70`, `>= 8/24` seeds solved (`acc >= 0.90`), `>= 12/24` seeds with `>= 1` zero-`c` trophically-fed parent (`c == 0.0 && trophic_in_total > 1.0`);
     - Default beats **Shuf-Res** by `>= +0.10`, beats **Trophic-OFF** by `>= +0.10`, and beats **Shuf-Trophic** by `>= +0.08` mean accuracy;
     - `dangling_ref_count == 0` at every step AND 3-term conservation `< 1e-10` on `24/24` across all 4 arms.
4. **`D122-3` (Same-`UnitId` Dormant Re-Awakening Without `DormantBank`, `enable_gating = false`)**:
   - Phase 1 (`16,000` steps `y_t * c_{t-1}`) -> Phase 2 (`6,000` steps white noise) -> Phase 3 (`2,000` steps `y_t * c_{t-1}`, with intermediate frozen probe at P3 step `600` logged as a non-gating speed diagnostic).
   - 2 paired arms: **Dormant-ON** (`enable_dormant_retention = true`) vs **Dormant-OFF** (`enable_dormant_retention = false`).
   - **Gate**:
     - Under Dormant-ON: `>= 22/24` seeds reach `p2_max_c == 0.0`, and `>= 16/24` seeds satisfy `p1 >= 0.90 && p2_max_c == 0.0 && p3_2k >= 0.90 && reawakened_p1_ids >= 1`;
     - Dormant-ON achieves strictly more `same_id` re-awakening seeds than Dormant-OFF by `>= +12` seeds;
     - `dangling_ref_count == 0` and 3-term conservation `< 1e-10` on `24/24` across both arms.
5. **`D122-4` (Autonomous Gated Plasticity from Empty Pool — `E3a` + `E3b` Diagnostic)**:
   - **`D122-4a` (`E3a` Direct Cue, `24,000` train / `4,000` frozen eval)**: Empty pool, **Gated** (`enable_gating = true`) vs **Ungated** (`enable_gating = false`) vs **Matched-Write-Rate Shuffled Gate** (applied during frozen eval to all active gated units of the learned Gated model).
     - **Gate**: Gated `mean_acc >= 0.78`, `>= 18/24` seeds with `acc >= 0.75`, Gated beats BOTH Ungated AND Shuffled-Gate by `>= +0.20` mean accuracy; `dangling_ref_count == 0` and 3-term conservation `< 1e-10` on `24/24`.
   - **`D122-4b` (Diagnostic non-gating — `E3b` XOR Precursor Empty Pool, `24,000` train / `4,000` frozen eval)**:
     - Records Gated vs Ungated empty-pool accuracy on the 3-step zero-marginal-gain XOR-precursor task as an honest frontier diagnostic.
6. **`D122-5` (Full-Trajectory White-Noise Silence + Linear Frontier Diagnostics)**:
   - **`D122-5a` (Full-Trajectory White-Noise Silence, `6,000` steps)**:
     - **Gate**: `>= 22/24` seeds satisfy `max_c_seen == 0.0 && active_steps_total == 0 && ext_injected_total <= 1e-9` across all 6,000 steps; `dangling_ref_count == 0` and 3-term conservation `< 1e-10` on `24/24`.
   - **`D122-5b` (Diagnostic non-gating — Linear `Food+Check` & World `I`)**:
     - Records strictly linear empty-pool `Food+Check` (`default` vs `fixed_alpha_one = true`, `16,000` train / `3,000` frozen eval) and World `I` retention (`observe_outcome = true`, `4,096` steps, `eps = 0.05`) without gating Stage 12.2 pass/fail.

## 5. Historical Frozen Files Unchanged

All prior frozen specs and cores — including `docs/SPEC.md`, `docs/SPEC-STAGE12.md`, `docs/SPEC-STAGE12.1.md`, `crates/isla-core/src/relation/`, `crates/isla-core/src/{gate,expr,learner,control,abstractor,state,tests,value_probe}.rs`, `crates/isla-core/src/transducer/`, `crates/isla-lab/src/blind.rs`, and branch `v1` (`73249d7`) — remain byte-identical.
