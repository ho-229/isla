# ISLA v2 Stage 9 Specification (Pre-Registered & Frozen Before Confirmatory Runs)

## 1. Research Question

Building on Stage 8.2's `H = (D, B, E, R)` reversible knowledge lifecycle (`293c67b`), Stage 9 addresses three concrete bottlenecks exposed by independent 72-seed auditing and structural review:

1. **Exact Replacement Validation (`deploy == validate`)**: When finite working memory is at capacity (`MAX_LATCHES = 4`), Stage 8.2 validated *adding* a 5th candidate (`[A, B, C, D, E]` vs `[A, B, C, D]`) and then deployed a 4-slot swap (`[B, C, D, E]`), allowing weaker candidates (`k = 0.75`) to overwrite stronger memories and degrade MSE (`0.191 -> 0.337`). Can validating the **exact deployed replacement** (`[B, C, D, E]` vs `[A, B, C, D]`) restore strict replacement monotonicity (`k = 0.75, 1.00` rejected; `k = 1.25, 2.00` accepted) while fixing two remaining Stage 8.2 implementation defects (binary per-action `bin_cont` isolation and same-step `znorm` column alignment)?
2. **Adaptive Verification Budget Allocation (`VerificationBudget`)**: Under strict per-step evaluation budgets and finite candidate horizons, a fixed uniform scheduler either kills moderately better swaps (`k = 1.25`) prematurely at a short horizon (`H = 128`) or wastes compute on dominated/flat decoys (`k = 0.75`, `k = 1.00`, noise). Can a second-order UCB + sequential evidence-gated horizon controller (`Drop` early when dominated/flat, `Extend` unresolved positive-UCB contenders up to `H_max = 768`, allocate limited per-step evals by UCB priority — with **zero** direct promotion authority outside `PrequentialTest`) beat fixed-budget uniform verification at equal compute?
3. **Replacing Hardcoded Overwrite Slots With Compositional Gated Recurrent State Nodes (`StateSpec`)**: Instead of adding a new handcrafted memory subsystem for each temporal pattern (latch, accumulator, differencer, counter), can a single minimal compositional operator family — `StateMode::{Assign, Accumulate}` over `StateInput::{Raw(usize), PrevState(HypId), Unit}` with synchronous updates and `HypId`-protected dependencies — unify overwrite memory (`b`), variable-length running sums ($\sum_{i=1}^N x_i$, extrapolating to unseen $N$), arbitrary linear combinations ($a - b$, $0.37 a - 1.42 b + 0.6$ via compositional `Assign(PrevState)` shift chains with **zero hardcoded weights**), trigger counting ($N$, extrapolating to unseen $N$), and compositional geometric action control ($a > b$) while preserving white-noise immunity on both episodic and non-episodic streams?

Stage 9 adds **no backpropagation, no task-specific shortcuts, and no hardcoded task coefficients** (such as `0.5` or `-1.0`). Historical frozen modules (Stages 1–6) remain byte-identical.

## 2. Core Mechanisms & Invariants

1. **Binary Per-Action `ContAffineCell` Isolation & Same-Step `znorm` Alignment** (`crates/isla-core/src/relation/use_site.rs`, `mod.rs`):
   - Removes the four mode-wide `bin_cont_*` fields from `ModeSlot` and routes binary continuous linear readouts directly through each action's isolated `ContAffineCell` (`cont_acts[a]` / `cont_no_act`).
   - Revoking action `a` in binary feedback resets **only** `cont_acts[a]`, `base_outcomes[a]` slow track, and `cont_resp[a]` slow track — leaving every untouched sibling action's RLS parameters, update count, and `Perm::Predict` authority intact.
   - `ContAffineCell` tracks `recent_mse` so continuous slots with substantial unexplained variance (`recent_mse > 0.02 * scale_var`) continue proposing state improvements at capacity even after initial validation.
   - `learn_continuous_step` and `learn_binary_step` skip `znorm.update(z)` on any step where a state node promoted/replaced columns, preventing one-step pre-swap/post-swap column misalignment.
   - `learn_binary_step` preserves Stage 8.2's `main_loss` reference in `ConceptLibrary::observe_for_mode` (so sloppy geometric proposals must still beat any validated `bin_cont` linear readout), while `build_halfspace` applies dimension-adjusted marginal screening (`t_crit = 2.2 + 0.30 * ln(d)`) augmented with a 2-fold cross-validated ridge multivariate suppressor check (accepting zero-marginal suppressor dimensions such as `a + b` paired with `b` for `a > b` only when held-out CV MSE drops by `>= 25%` with `n1 >= 8 && n0 >= 8`).

2. **Exact Capacity-Replacement Validation (`deploy == validate`)** (`crates/isla-core/src/relation/latch.rs`, `use_site.rs`, `mod.rs`):
   - When `active.len() >= MAX_LATCHES`, each nominated `StateShadow` binds an explicit `replace_idx = Some(victim_idx)` (chosen from unprotected active slots by lowest `col_importance`, tie-broken by oldest `last_useful_tick`).
   - `StateShadow` builds candidate workspace `z_cand` with `cont_dim + victim_idx` removed and the new node's value appended (exact deployed dimension `in_dim`, **never** `in_dim + 1`) and competes prequentially against matched-age `base` on `z` (`vs_base`) and against live `main_loss` (`vs_main`), recording paired test entries only after per-cell RLS warmup (`cand.n >= z_cand.len() + 3`) to eliminate cold-start handicap while remaining strictly prequential.
   - When a replacement shadow wins, `victim_idx` is moved to `dormant` and `chosen.cand` is installed directly onto the exact matching `in_dim` workspace (`deploy == validate`).
   - Rejected specs enter a bounded `240`-tick cooldown (`recent_rejected`, cleared on local revocation) to avoid futile continuous re-nomination of dominated candidates (e.g. `k = 0.75`).

3. **Second-Order Adaptive Verification Budget Controller (`VerificationBudget`)** (`crates/isla-core/src/relation/budget.rs`, `evidence.rs`, `latch.rs`, `telemetry.rs`):
   - `PrequentialTest` exposes `se()` and scale-invariant `ucb_rel(z, min_base) = (mean_d + z * se) / max(sum_base / n, min_base)`.
   - Under per-step evaluation budget `cfg.state_eval_budget` (default `MAX_STATE_SHADOWS = 24`; configurable down to tight stress budgets such as `4` or `6`):
     - When `cfg.adaptive_verification_budget == true`:
       1. **UCB Priority Allocation**: Warmup candidates (`n < 8`) get initial exploration rounds; post-warmup candidates are prioritized by `ucb_rel(2.0, min_base) + sqrt(0.5 * ln(total_evals + 2) / (n + 1))`.
       2. **Sequential Early-Drop & Horizon Extension**: Base horizon `H_base = 128` (scaled up to `256` for multi-cell `(ns * act_slots)`), hard cap `H_max = 768`. Dominated losers (`n >= fail_n` with `t_stat < -1.0` or `ucb_rel(2.0) < REL_GAIN`) drop immediately (`budget_early_drops += 1`). At horizon checkpoint `n >= cur_horizon`, flat/weak candidates (`mean_d <= 0` or `t_stat < 0.75` at `H_base`, `< 1.25` at `>= 2 * H_base`, or `ucb_rel(2.0) < REL_GAIN`) drop cleanly; genuinely promising unresolved contenders extend by `+H_base` up to `H_max` (`budget_extensions += 1`).
     - When `cfg.adaptive_verification_budget == false` (paired ablation): uniform round-robin selection up to `state_eval_budget` per step and fixed hard horizon `H_base` (zero extensions, zero UCB prioritization).
   - **Strict Epistemic Separation**: `VerificationBudget` controls ONLY compute allocation and shadow lifetime; final promotion remains strictly gated by `PrequentialTest::wins_scaled(MIN_PROSP_N, REL_GAIN, min_base)` on both `vs_base` and `vs_main`.

4. **Compositional Gated Linear Recurrent State Nodes (`StateSpec`)** (`crates/isla-core/src/relation/affine.rs`, `latch.rs`, `mod.rs`):
   - Replaces hardcoded overwrite-only `LatchSpec` with `StateSpec { disc_idx, polarity, input: StateInput, mode: StateMode }`:
     - `StateInput`: `Raw(usize)` | `PrevState(HypId)` | `Unit`;
     - `StateMode`: `Assign` ($s_t = u_t$ when triggered, else $s_{t-1}$) | `Accumulate` ($s_t = s_{t-1} + u_t$ when triggered, else $s_{t-1}$, clamped to `[-1e6, 1e6]`).
   - All active state nodes and shadow candidates update **synchronously** from the same pre-tick active snapshot `prev_active`, guaranteeing bit-exact `query == step_frozen` parity and identical pre/post-promotion dynamics for `PrevState(HypId)` chains.
   - `pick_victim` protects any active node referenced by an active concept OR by another active `PrevState(id)` node (`used_by_concept || used_by_state`).
   - Winner tie-breaking prefers lower MDL (`Assign(Raw)` < `Accumulate(Raw)` < `Accumulate(Unit)` < `Assign(PrevState)`) within `1e-3` relative gain, dormant reactivation before fresh creation, and Occam identifiability canonicalization (an `Accumulate(Raw)` candidate that has never observed `>= 2` triggers in an episode is observationally identical to `Assign(Raw)` and canonicalizes to `Assign(Raw)` upon promotion).
   - Controlled by `cfg.enable_recurrent_states` (default `true`; setting `false` restricts nomination strictly to legacy `Assign(Raw)` overwrite latches for paired ablation).

## 3. Seed Disjointness & Pre-Registration Protocol

- **Dev / unit tests / `verify.rs`**: **`9100..=9199`** (disjoint from all prior dev ranges `9200..=9999`).
- **Confirmatory suite (`stage9.rs`)**: 24 strictly unseen seeds **`29500..=29523`** (disjoint from all prior confirmatory & external audit ranges `20100..=29399`).
- **Freeze boundary**: `crates/isla-core/`, `crates/isla-lab/src/verify.rs`, and `docs/SPEC-STAGE9.md` are frozen in Commit 1 before `crates/isla-lab/src/stage9.rs` is written or executed. Confirmatory results are recorded verbatim in Commit 2 without post-hoc edits to frozen core or thresholds.

## 4. Confirmatory Benchmarks & Pass Criteria (24 Unseen Seeds `29500..=29523`)

1. **`verify` Check #12 (`stage9_budget_and_recurrence`)**:
   - Verifies binary per-action `bin_cont` isolation, same-step `znorm` alignment, exact `deploy == validate` rejection of `k = 0.75` and acceptance of `k = 2.0`, and read-only `query == step_frozen` / `model_bytes()` invariance across compositional `Assign(Raw)` + `Assign(PrevState)` + `Accumulate(Raw)` + `Accumulate(Unit)` state nodes.
   - **Pass**: `PASS` (all 12 checks pass).

2. **`S9-1` (Stage 8.2 Bug Fixes & Exact Capacity-Replacement Monotonicity)**:
   - **`S9-1a` (Binary Per-Action `bin_cont` Isolation)**: Binary feedback (`enable_geo_predicates = false, enable_modes = false`), train `a = 0, 1: 1[x > 0]` (512 balanced steps) -> flip ONLY `a = 0` to `1[x <= 0]` (256 steps, 0 visits to `a = 1`). Per-seed pass: `updates(a = 1)` unchanged, `perm(a = 1) == Perm::Predict`, `p(x = +3, a = 1) >= 0.75 && p(x = -3, a = 1) <= 0.25`, and `p(x = -3, a = 0) >= 0.75`.
   - **`S9-1b` (5-Signal Competition `y = c_0 + c_1 + c_2 + c_3 + k c_4`, `MAX_LATCHES = 4`)**: Train 4 active slots `[c_0, c_1, c_2, c_3]` -> fork 4 branches `k ∈ {0.75, 1.00, 1.25, 2.00}` for 900 episodes each:
     - `k = 0.75`: zero replacement of active 4-slot set and frozen MSE stays `< 0.75 * Var(c)` (vs `~1.0 * Var(c)` if swapped);
     - `k = 1.00`: zero replacement;
     - `k = 1.25`: swaps `c_4` in and achieves frozen MSE `< 1.15 * Var(c)` (vs `1.5625 * Var(c)` without swap);
     - `k = 2.00`: swaps `c_4` in and achieves frozen MSE `< 1.15 * Var(c)` (vs `4.0 * Var(c)` without swap).
   - **Pass**: `S9-1a >= 23/24`, `k075 >= 23/24`, `k100 >= 22/24`, `k125 >= 20/24`, `k200 >= 23/24`.

3. **`S9-2` (Adaptive Verification Budget Allocation vs Fixed-Budget Ablation)**:
   - **`S9-2a` (Horizon Extension on Moderately Stronger Swap `k = 1.18` Under `state_eval_budget = 6`)**: Starting from the exact same 4-slot pre-trained agent (`1,000` eps Phase 1), paired `adaptive = true` vs `adaptive = false` (fixed `H = 128`, uniform round-robin) on `k = 1.18` (900 eps, true `28%` MSE reduction where `E[t(128)] < 3.29 < E[t(384)]`) plus safety check on `k = 0.75`: adaptive achieves `>= 20/24` and beats fixed by `>= 6` seeds with `<= 1/24` false swaps on `k = 0.75`.
   - **`S9-2b` (Equal-Compute Tight Per-Step Cap `state_eval_budget = 4` Over 24 Contenders)**: 6D continuous + 2D discrete delayed memory (`24` exact `Assign(Raw)` contenders active from step 0, `220` eps, isolating UCB compute allocation from nomination lottery) comparing paired `adaptive = true` vs `adaptive = false`: adaptive achieves `>= 20/24` (frozen MSE `< 0.01`), beats fixed by `>= 10` seeds, and uses `<= 1.05x` mean shadow evaluations of fixed.
   - **Pass**: `S9-2a` AND `S9-2b` both pass.

4. **`S9-3` (Unified Compositional Recurrent State Nodes Across 5 Temporal Worlds + Ablation)**:
   - Single identical `RelationConfig` (`cont_dim = 2, disc_dim = 2, num_actions = 0, out_dim = 1`) tested across 5 worlds with 1 signal dim + 1 noise cont dim and 1 trigger bit + 1 noise disc bit (no task-specific hints or coefficients):
     - **World A** ($b$, 2 triggers): frozen MSE `< 0.01`;
     - **World B** ($\sum_{i=1}^N x_i$, trained on $N \in \{2, 3\}$, tested on BOTH in-range and unseen $N \in \{4, 5, 6\}$): in-range AND unseen-$N$ frozen MSE `< 0.01`;
     - **World C** ($a - b$, 2 triggers): frozen MSE `< 0.01`;
     - **World D** (arbitrary unseen weights $0.37 a - 1.42 b + 0.6$, 2 triggers): frozen MSE `< 0.01`;
     - **World E** (trigger count $N$, trained on $N \in \{1..4\}$, tested on BOTH in-range and unseen $N \in \{6..10\}$): in-range AND unseen-$N$ frozen MSE `< 0.01`.
   - Paired `enable_recurrent_states = false` (`Assign(Raw)`-only) ablation on Worlds B, C, D, E.
   - **Pass**: Worlds A, B, C, D, E each `>= 21/24` (including unseen-$N$ extrapolation on B & E), and `Assign(Raw)`-only ablation `<= 1/24` on each of B, C, D, E.

5. **`S9-4` (Compositional Memory × Geometric Action Control & White-Noise Immunity)**:
   - **`S9-4a` (Compositional Order Control $a^* = \mathbf{1}[a > b]$)**: 2 triggers $a, b$ on the same continuous channel with distractors (`cont_dim = 2, disc_dim = 2, num_actions = 2`), pure binary reward -> frozen accuracy `>= 0.90` AND counterfactual `(a, b)` swap flip `>= 0.88`.
   - **`S9-4b` (Episodic & Non-Episodic White-Noise Immunity)**: With all recurrent operators (`Assign`, `Accumulate`, `Unit`, `PrevState`) and adaptive budget extensions active, zero false state/mode promotions (`latched_slots == 0 && n_modes == 1`) on BOTH 600-episode continuous white noise AND 1,000-step **non-episodic** binary white noise.
   - **Pass**: `S9-4a >= 20/24`, `S9-4b_ep >= 23/24`, `S9-4b_stream >= 23/24`.

## 5. Historical Frozen Files Unchanged

Prior frozen artifacts remain byte-identical to their freeze commits:
- `3fa34ca`: `crates/isla-core/src/{gate,expr,learner,control,abstractor}.rs`
- `691af51`: `crates/isla-lab/src/blind.rs`
- `2e828b9`: `crates/isla-core/src/state.rs`, `docs/SPEC-STAGE5.1.md`
- `e443f89`: `crates/isla-core/src/transducer/`, `crates/isla-core/src/tests.rs`, `docs/SPEC-STAGE6.md`
- `a9c2f94`: `docs/SPEC-STAGE7.md`
- `09fdb7e`: `docs/SPEC-STAGE7.1.md`
- `05a54cb`: `docs/SPEC-STAGE8.0.md`
- `8e85f32`: `docs/SPEC-STAGE8.1.md`
- `293c67b`: `docs/SPEC-STAGE8.2.md`
- Branch `v1` at `73249d7` untouched.
