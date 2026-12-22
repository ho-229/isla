# ISLA v2 Stage 13.7 Pre-Registration Specification
## Three-Timescale Convergence: Endogenous State Adaptation (`Src::Outcome`), Unified Fixed-Origin Readout (`disable_incumbent_calibration`), & Prequential Whole-Organization Transitions (`OrgShadow: S -> S'`)

**Status**: FROZEN PRE-REGISTRATION (Commit 1) — Core (`crates/isla-core/`), `verify 6/6`, development suite (`crates/isla-lab/tests/stage13_7_dev.rs`), confirmatory suite (`crates/isla-lab/src/dynamics/s13_7.rs`), and this specification are frozen BEFORE executing strictly unseen confirmatory seeds **`31900..=31947`** (Commit 2).

**Archive & Seed Separation**:
- Frozen archives remain strictly read-only: `v1` (`73249d7`), `archive/v2-symbolic` (`496e244`), `archive/v2-stage12` (`16b6d66`), and `archive/probe-stage13-3-schur-shadow` (`e0232fe`).
- Development suite (`crates/isla-lab/tests/stage13_7_dev.rs`): `850000..=859999` (strictly disjoint from all confirmatory seeds).
- Hard architectural invariants (`verify 6/6`): `9090..=9099`, `8890..=8899`, `8990..=8999`.
- Strictly unseen confirmatory suite (`crates/isla-lab/src/dynamics/s13_7.rs`): **`31900..=31947`** (48 unseen seeds, NEVER executed before Commit 2).

---

## 1. Scientific Motivation & Three-Timescale Convergence

Stage 13.7 tests a foundational hypothesis prompted by Stage 13.6's equivalence audit (`T1–T5`) and frozen-weight state-adaptation experiments:

> **Without adding specialized cognitive modules or new neuron equations, can organizations formed by ordinary gated-bilinear dynamics (`x_i^+ = clamp(x_i + clamp(alpha_i g_i, 0, 1)(x_j x_k - x_i), -1, 1)`) and unified linear readouts take over adaptive roles previously carried by hand-crafted per-slot behavioral calibration — while distinguishing functional cancelling organizations from white-noise duplicates?**

Three clean, strictly opt-in substrate changes are introduced (preserving 100% backward compatibility and zero silent regressions on Stage 13.0–13.6 defaults):

1. **Unified Raw Readout Option (`UnifiedDynConfig::disable_incumbent_calibration: bool`, default `false`)**:
   - Disables per-active-slot reliability shrinkage (`dormant.inc_slots`), unifying credit evaluation (`r_core`) and active execution onto a single raw fixed-origin linear readout (`GL(d)`-equivariant to `<= 4.44e-16` under `Rot45`/`Shear`, preserving cancelling organizations like `Q = s(w_1 - w_2 z)` verbatim).
2. **Task-Agnostic Prequential Whole-Organization Transitions (`crates/isla-core/src/dynamics/unified/org_shadow.rs`, `UnifiedDynConfig::enable_org_shadow: bool`, default `false`)**:
   - Strictly enforces `Propose != Validate`: past history frames (`HistFrame::post_states`) are used ONLY to nominate candidate organization transitions, while EVERY acceptance/rejection decision is evaluated strictly prequentially on **unseen future real transitions BEFORE updating shadow RLS heads**.
   - **Joint Synergistic Pair Admission (`AddPairShadow: S -> S U {u1, u2}`)**:
     - Resolves the zero-marginal single-column saddle where neither `s` nor `s*z` clears `t >= 3.65` alone, yet `{s, s*z}` jointly with cancelling weights (`w_1 s + w_2 (s*z)`) achieves near-Bayes frozen-weight adaptation.
     - Anti-free-rider LOO guard requires **both** units in `{u1, u2}` to carry positive prequential LOO inside `S'`, and hands off their genuine earned prequential LOO stats (`loo_r_stats` / `loo_obs_stats`) to `u.stat` / `u.obs_stat` on commit.
     - Installs shadow weights ONLY on executed actions (`n_act[a] >= 16`) and statistically passed targets — preserving bit-exact fixed-origin cross-action invariance on unexecuted actions and `0/48` white-noise silence.
   - **Joint / Single Redundant-Organization Pruning (`DropShadow: S -> S \ D`)**:
     - Prioritizes high-correlation active pairs (`|r| > 0.70`) and cycles through single active refit-drops, requiring real excitation (`sum (x_i - mu_i)^2 > 1e-4` for `>= 256` steps and `>= 8` blocks, protecting unexcited/absent channels!) and dropping `D` only when keeping `D` shows no statistically supported reward, observation, or action-value advantage (`t < 1.0`, outside mastery silence).
     - Cleanly separates **rank-1 white-noise duplicates (`CancelSplit` / `EvenSplit`)** (dropped to `0%`) from **rank-2 functional cancelling pairs (`{s, s*z}`, `{p_t, EMA(p_t)}`)** (preserved at `100%`).
3. **Zero-Variance Excitation Guard on `Src::Outcome` Mutation Sampling (`evo.rs`)**:
   - When `observe_outcome = true`, `sample_external_src` includes `Src::Outcome` only once real payoff variance is observed (`r_var_n >= 2 && r_var_ema > 1e-12`), eliminating the 50% mutation-budget tax on zero-reward physical discovery worlds (`Pair-B`).

---

## 2. Explicit Scientific Boundaries & Known Open Frontiers (Disclosed Verbatim)

1. **Pre-Wired Pool Admission vs. Empty-Pool Autonomous Discovery (`R137-1a`)**:
   - On the Stay/Flip historical reliability task (`eps = 0.20, p_sw = 1/64`), `AddPairShadow` closes the pool-admission gap from `~57%` (`Arm1`) to `~71%` (`Arm3b`, above 2-step lag `68%`) when the 4 ordinary units exist in the pool (with zero fixed active seats and completely frozen test weights). Empty-pool autonomous discovery (`1A-Empty`) remains around `~65%` and is disclosed verbatim without claiming autonomous 4-hop discovery from an empty pool.
2. **32-Step Unannounced Silent Return Without `inc_slots` (`R137-5`)**:
   - Removing `inc_slots` achieves exact `GL(d)` invariance and improves whole-organism `L4 -> {F1, F2, F3, F5, F6}` when paired with `OrgShadow`, **but** on 32-step unannounced silent return (`A -> B -> A`, 4-action 10-channel, slow `readout_lambda = 0.9992`) where no endogenous consistency unit `z_B` exists for `B`, slow `r_core` cannot silence stale `w_B` within 8 samples/action (`m32` drops vs. `Arm1` `inc_slots`). `R137-5` reports this exact gap verbatim under both `adaptRLS = false` and `adaptRLS = true`.
3. **Raw `Src::Outcome = reward.clamp(-1.0, 1.0)`**:
   - No task-specific reward centering is injected; `observe_outcome = false` vs. `true` is paired explicitly across all three arms to separate information-port gain from architectural gain.

---

## 3. Hard Architectural Invariants (`verify 6/6` + `isla-core 22/22`)

- `verify 6/6` (`core_dyn.rs` 1d) additionally enforces for `enable_org_shadow = true` + `disable_incumbent_calibration = true` + `observe_outcome = true`: bit-exact unexecuted-action fixed-origin invariance across an actual `AddPair` commit, read-only `RolloutView` byte-identity mid-shadow, `learn = false` `model_bytes()` byte-identity, and mid-shadow `save_bytes`/`load_bytes` exact continuation.
- `crates/isla-core` (`22/22` unit tests) adds 3 focused tests covering `AddPairShadow` unexecuted-origin/checkpoint/readonly, `DropShadow` absent-channel preservation, and `disable_incumbent_calibration` raw readout exactness.

---

## 4. Pre-Registered 6-Experiment Confirmatory Suite (`R137-1`..`R137-6`, Unseen Seeds `31900..=31947`)

Evaluated ONCE on strictly unseen seeds **`31900..=31947`** in Commit 2 via `par_map_seeds` and recorded verbatim in `README.md`. Every experiment checks its own independent `max_cons < 1e-12`. Overall Stage 13.7 PASS requires ALL SIX gates (`R137-1..R137-6`) to pass.

### `R137-1`: Historical Reliability (Frozen-Weight State Adaptation) & Zero-Marginal Synergy (`31900..=31947`, 48 Seeds, 3×2 `observe_outcome` Control)
- **1A (`Stay/Flip Markov eps=0.20, p_sw=1/64`, `substeps=2`, 4 ordinary units in pool, ZERO fixed active, 12,288 train -> 2,048 FROZEN test)**:
  - `Arm3b (OrgS, Out=1)` frozen accuracy `>= 69.0%` AND `Arm3b - Arm1b >= +8.0 pp`;
  - `Out=0` controls (`Arm1a, Arm2a, Arm3a`) stay near chance (`<= 52.5%`);
  - Empty-pool `1A-Empty` & `Fix2` / `Bayes` references disclosed verbatim (non-gated).
- **1B (`Q = s*(2z - 1)` zero-marginal cancelling synergy + pure WN control, 48 seeds)**:
  - `Arm3a` & `Arm3b` frozen accuracy `>= 88.0%` AND `Arm3a - Arm1a >= +12.0 pp`;
  - Pure white-noise false admission **`WN_FA == 0/48`** for BOTH `Arm3a` and `Arm3b`.
- `max_cons < 1e-12`.

### `R137-2`: `CE-1` Duplicate Immortality Resolution, Absent-Channel Safety, & `GL(d)` Coordinate Equivariance (`31900..=31947`)
- **2a (48 seeds)**: `Arm3a` & `Arm3b` `CancelSplit WN3k <= 2/48` (vs. `Arm1a >= 44/48`), `EvenSplit WN3k <= 2/48`, `RealKeep >= 99.0%`, empty-pool 10ch-4act WN silence **`48/48`**.
- **2b (48 seeds)**: Absent/unexcited channel (`obs[0] == 0.0` for 1,200 steps): `Arm3a` & `Arm3b` `absent_dropped == 0/48`.
- **2c (24 seeds `31900..=31923`)**: `Rot45` & `Shear` on Reversal + Low-Excitation (`DormantMode::MetaLearned + disable_inc_cal + enable_org_shadow`): `max_calG_diff <= 1e-12`, `0` greedy flips.
- `max_cons < 1e-12`.

### `R137-3`: Hidden Velocity `Pair-B` & Higher-Order Parity Under `observe_outcome` Control (`31900..=31947`, 48 Seeds)
- **3a (Zero-Reward Position-Only `Pair-B`)**: `Arm3a` & `Arm3b` BOTH `Pair-B both_ok >= 36/48`, `MPC MAE <= 0.048`, and bit-exact zero-reward parity (`Arm3b == Arm3a`).
- **3b (3-Way & 4-Way Parity)**: `Arm3a` `3way >= 44/48`, `4way >= 18/48`.
- `max_cons < 1e-12`.

### `R137-4`: Whole-Organism `L4 -> {F1, F2, F3, F5, F6}` 4-Arm Same-Seed Comparison (`31900..=31923`, 24 Seeds × 5 Futures × 4 Arms = 480 Lives)
- Compares `Arm1a (13.6)`, `Arm2a (NoG)`, `Arm3a (NoG+OrgS Out=0)`, `Arm3b (NoG+OrgS Out=1)`:
- **Gates**: `Arm3a` & `Arm3b` BOTH `nonF3 >= 0.805`, `F5 solved >= 16/24`, `F6 >= 0.88`, `Arm3a nonF3 > Arm2a nonF3`, `Arm3a F3_Act% <= Arm1a F3_Act% - 5.0%`, `Max|b_fast| < 100.0`, `StaleLat <= 1e-12`, `max_cons < 1e-12`.
- Verbatim disclosure of `F1, F2, F3_Act%, F5, F6, nonF3, RawDis%` for all 4 arms.

### `R137-5`: Honest Accountability on 32-Step Unannounced Dormant Silent Return `A -> B -> A` (`31900..=31947`, 48 Seeds)
- Evaluates `{Arm1a, Arm2a, Arm3a, Arm3b}` under both `adaptRLS = false` and `adaptRLS = true (DirFrg = true)`.
- **Gates**: `Arm1a (inc_slots ON)` retains `Int m32 >= +0.35`, `Rev m32 >= +0.38`; under `adaptRLS = true`, `Arm3a` beats `Arm2a` on 3-future mean `m128` (`>= +0.03`); `max_cons < 1e-12`.
- Verbatim disclosure of exact `m32` & `m128` across all arms and regimes (honestly recording any remaining `m32` gap without `inc_slots`).

### `R137-6`: Multi-Regime Continuous Stability Under `DirFrg` + Unified `OrgShadow` (`31900..=31947`, 48 Seeds × 2 Adaptive Configs = 96 Lives)
- Evaluates `AdaptRLS DirFrg` & `AdaptBth DirFrg` with `disable_incumbent_calibration = true` + `enable_org_shadow = true`:
- **Gates**: both `MeanR >= 0.82`, `AdaptRLS Pk>10 <= 1/48`, total `Pk>10 <= 3/96`, `max_cons < 1e-12`. Verbatim disclosure of `MeanR, P10, Min, Pk>1, Pk>10, MaxPk`.

---

## 5. Stop Conditions

- Any gate failure in `R137-1..R137-6` is recorded verbatim as `FAIL` in `README.md` without post-hoc threshold edits or Commit 1 modifications; historical Stage 13.0–13.6 confirmatory suites are also re-run and recorded verbatim.
