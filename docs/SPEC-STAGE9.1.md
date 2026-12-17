# ISLA v2 Stage 9.1 Specification (Pre-Registered & Frozen Before Confirmatory Runs)

## 1. Research Question

Independent 72-seed auditing of Stage 9 (`f2fabb1`) and boundary probing (`P1..P5`) revealed four concrete gaps and one unifying principle:

1. **Hard Dependency Closure Under Full-Capacity Replacement**: In Stage 9, `LatchBank::nominate` chose one global `replace_idx` before generating `PrevState(lh.id)` candidates, allowing a candidate `E = PrevState(A)` to read live `A` during validation and then evict `A` on deployment (`24/96` broken branches). Enforcing per-candidate hard dependency-safe victim selection (`deploy == validate` across computational dependency graphs) should eliminate dependency breakage (`0/96`) while preserving `k = 0.75` vs `k = 2.00` monotonicity.
2. **True `PrevState` Necessity in Variable-Length Continuous & Binary Tasks**: Stage 9's fixed 2-trigger `a - b` and `a > b` tasks could be solved without `PrevState` via the linear basis `[b, a + b]` (`Assign(Raw) + Accumulate(Raw)`). Testing variable-length continuation ($N = 2 \to N \in \{2..5\}$, unseen $N \in \{6..9\}$) and variable-length binary order control $a^* = \mathbf{1}[x_{N-1} > x_N]$ (keeping near-equal inputs and fixing all distractors across counterfactual swaps) with paired `enable_prev_state = false` ablations directly tests cross-node recurrent composition.
3. **Cooperative `Perm::Think` Compound State Chains & Constructive Dormant Reachability**: Single-node promotion hits two hard walls when intermediate states have zero marginal predictive gain:
   - *Cold strict zero-marginal wall (`P3a`)*: On $y = x_{N-1} - x_{N-2}$ ($N \in \{3..6\}$), **all** depth-1 primitives (`Assign(Raw)`, `Accumulate(Raw)`, `Accumulate(Unit)`) have exact zero covariance with $y$ (`0/24` under single-node nomination).
   - *Constructive reachability wall (`P3c`)*: When a previously learned node `Assign(x_0)` is hibernated into `dormant`, Stage 9 retains **execution reachability** (direct query $y = x_{0, N}$ reactivates its original `HypId`) yet severs **constructive reachability** (`0/23` on $y = x_{0, N-1} - x_{0, N-2}$).
   - *Depth-2 gap above an active root (`P4b`)*: Even with active `Assign(x)`, $y = x_{N-2} - x_{N-3}$ stalls because `PrevState(Assign)` still has zero covariance with $y$.

   Under one unifying `Perm::Think` rule — *an internal structure can prove its worth by participating in the construction of another structure, even without independent predictive gain* — can bounded 2-node cooperative shadows (`ShadowPlan::Compound`, including constructive `dormant` reactivation preserving original `HypId`, with zero independent `Predict`/`Act` authority for unvalidated nodes and full multi-victim `deploy == validate` accounting) solve `P3a`, `P4b`, and `P3c` while keeping depth-3 cold chains (`y = x_{N-2} - x_{N-3}` without active root) at `0/24` and white noise at `0` false promotions?
4. **Simplified `VerificationBudget` & Fair Equal-Horizon Compute Curves**: Auditing showed Stage 9's stepwise horizon extension (`128 -> 256 -> ... -> 768`) did not outperform UCB priority + early-drop at fixed `H_max = 768`, and `S9-2b`'s 220-episode cutoff artificially kept fixed round-robin below `MIN_PROSP_N = 32`. Simplifying `VerificationBudget` to cost-aware UCB priority + pure successive elimination (`ucb_rel(2.0) < REL_GAIN` or `t < -1.0`, hard cap `H_max = 768`) and evaluating against round-robin at the **same `H = 768`** across `220 / 260 / 320 / 600` episodes + cumulative evaluations-to-solve yields an honest compute efficiency curve.

Stage 9.1 adds **no new cognitive modules, no backpropagation, and no task-specific shortcuts**. Historical frozen modules (Stages 1–6) and all prior frozen specs (Stages 1–9) remain byte-identical.

## 2. Core Mechanisms & Invariants

1. **Hard Dependency-Closure Multi-Victim Replacement** (`crates/isla-core/src/relation/latch.rs`, `screen.rs`, `use_site.rs`, `mod.rs`):
   - Every candidate (`Single` needing `1` node or `Compound` needing `2` nodes) independently selects a sorted victim subset `victims` of exact size `need = (active.len() + nodes).saturating_sub(MAX_LATCHES)` via `pick_victims_for`.
   - `victims_valid_for` enforces a **hard** constraint: no evicted node may be referenced by `plan` OR by any surviving active node. If no valid victim subset exists, the candidate is skipped (`dep_protected_skips += 1`).
   - `build_cand_z` removes all `victims` and appends the candidate's `1` or `2` values (`deploy == validate`), and `promote_shadow` archives `victims` descending and installs `cand` directly onto the matching `new_in` workspace (`OnlineZNorm::drop_cols_and_append`, `ModeSlot::install_*_after_latch_replace`).
   - `RelationAgent::active_state_deps_valid()` verifies zero dangling or self-referential `PrevState(HypId)` pointers across all active slots.

2. **Bounded Cooperative `Perm::Think` Compound Shadows (`ShadowPlan::Compound`)** (`crates/isla-core/src/relation/latch.rs`):
   - A `StateShadow` holds either `ShadowPlan::Single(StateSpec)` or `ShadowPlan::Compound { first, dormant_first_id, second_disc, second_pol }`.
   - In `advance_shadows`, `first` updates synchronously from `(cont, disc, prev_active)` while `second` captures `prev_val(first)` synchronously on `(second_disc, second_pol)` (`StateMode::Assign`), matching deployed synchronous `PrevState(first.id)` bit-for-bit.
   - **Constructive Dormant Reachability**: When `enable_dormant_constructive == true`, each `dormant` state node is nominated both as a `Single` (execution reachability) and as a `Compound` with `dormant_first_id = Some(dl.id)` (constructive reachability). On promotion, `first` is reactivated from `dormant` with its **exact original `HypId`** (`version += 1`) and `second` is created referencing `PrevState(first.id)` atomically.
   - **Epistemic & Identifiability Guards**:
     - Unvalidated `first` never obtains `Predict` or `Act` authority on its own.
     - Compound shadows require `saw_second_fired == true` (preventing degenerate 2-slot promotion on single-trigger worlds), elevated complexity margin `Z_COMPOUND = Z_CRIT + 0.25` (`3.54`) on both `vs_base` and `vs_main`, and lose ties within `1e-3` relative gain to any winning `Single` shadow.
     - `LatchBank` owns an isolated deterministic nomination RNG (`nom_rng`, serialized inside graph state) and a rotating `family_cursor` across candidate families so small refills (`avail = 1..4`) never starve downstream families (`q_prev_state`, `q_compound`) and paired feature ablations share identical action-exploration RNG streams.

3. **Simplified Cost-Aware `VerificationBudget`** (`crates/isla-core/src/relation/budget.rs`):
   - `CandidateView` carries explicit `cost` (`1` for `Single`, `2` for `Compound`), charged both against per-step `state_eval_budget` and `shadow_evals_latch` telemetry.
   - Removes stepwise horizon extension; when `adaptive_verification_budget == true`, uses pure UCB priority (`WARMUP_EVALS = 8`) + successive elimination (`DropEarly` once `n >= fail_n` if `t < -1.0 || ucb_rel(2.0) < REL_GAIN`, hard cap `MAX_HORIZON = 768`).
   - When `adaptive_verification_budget == false`, supports explicit `fixed_verification_horizon` (default `0` -> `base_h`, configurable to `768` for equal-horizon UCB+SE vs Round-Robin efficiency curves).

## 3. Seed Disjointness & Pre-Registration Protocol

- **Dev / unit tests / `verify` #13**: **`9000..=9099`** (disjoint from Stage 9 dev `9100..=9199` and all prior dev ranges `9200..=9999`).
- **Confirmatory suite (`stage9_1.rs`)**: 24 strictly unseen seeds **`29600..=29623`** (disjoint from Stage 9 confirmatory `29500..=29523`, diagnostic probe `29800..=29823`, and all prior ranges `20100..=29399`).
- **Freeze boundary**: `crates/isla-core/`, `crates/isla-lab/src/verify.rs`, and `docs/SPEC-STAGE9.1.md` are frozen in Commit 1 before `crates/isla-lab/src/stage9_1.rs` is written or executed. Confirmatory results are recorded verbatim in Commit 2 without post-hoc edits to frozen core or thresholds.

## 4. Confirmatory Benchmarks & Pass Criteria (24 Unseen Seeds `29600..=29623`)

1. **`verify` Check #13 (`stage9_1_compound_deps`)**:
   - Verifies hard `PrevState` dependency closure (`active_state_deps_valid() == true` across all full-capacity replacement steps + immediate `< 0.01` MSE on first `PrevState` promotion), `Perm::Think` isolation & bit-exact `query == step_frozen` / `model_bytes()` parity across compound promotion, dormant constructive reactivation preserving original `HypId`, and `k = 0.75` zero false swap under compound shadows.
   - **Pass**: `PASS` (all 13 checks pass).

2. **`S91-1` (Hard Dependency Protection at Full Capacity & 1,000-Episode Exact Swap Monotonicity)**:
   - **`S91-1a` (96-Branch Full-Capacity `PrevState` Stress Test)**: 24 seeds × 4 active channels `[c_0, c_1, c_2, c_3]` switched to $x_{ch, N-1} - x_{ch, N}$ ($N \in \{2..5\}$, unseen $N \in \{6..9\}$):
     - `active_state_deps_valid()` stays `true` on **every step of all `96/96` branches** (`0` broken dependencies);
     - Immediately upon the first `PrevState` promotion AND at episode 500, unseen-length frozen MSE `< 0.01` on `>= 92/96` branches.
   - **`S91-1b` (5-Signal Exact Swap Monotonicity, 1,000-Episode Frozen Eval)**: Same 5-signal task `y = c_0 + c_1 + c_2 + c_3 + k c_4` (`k ∈ {0.75, 1.00, 1.25, 2.00}`) with 1,000-episode frozen evaluation (cutting oracle `SE` from `0.0211` to `0.0094`):
     - `k075 >= 23/24` (0 swap, MSE `< 0.75 * Var(c)`), `k100 >= 22/24` (0 swap), `k125 >= 21/24` (swap, MSE `< 1.15 * Var(c)`), `k200 >= 23/24` (swap, MSE `< 1.15 * Var(c)`).
   - **Pass**: `S91-1a` (`96/96` dep valid, `>= 92/96` first-prev + end solved) AND all four `S91-1b` thresholds pass.

3. **`S91-2` (True `PrevState` Necessity: Variable-Length Continuation & Strict Binary Order Control)**:
   - **`S91-2a` (Variable-Length Continuation)**: Phase 1 trains $N = 2$ with `[Assign, Accumulate]` (`enable_prev_state = false`, verifying `N = 2` MSE `< 0.01` and unseen `N = 6..9` MSE `> 1.0`), then Phase 2 continues on $N \in \{2..5\}$ (400 eps) unlocking `enable_prev_state = true` vs keeping `false`:
     - Unlocked `>= 22/24` on unseen `N ∈ {6..9}` (MSE `< 0.01`, `active_state_deps_valid() == true`), paired `enable_prev_state = false` `<= 1/24`.
   - **`S91-2b` (Strict Variable-Length Binary Order Control $a^* = \mathbf{1}[x_{N-1} > x_N]$)**: Trained on $N \in \{2..5\}$ (2,200 eps), frozen-evaluated on unseen $N \in \{6..9\}$ **keeping all near-equal inputs** and fixing every distractor across counterfactual swaps of the last two values:
     - Full (`enable_prev_state = true`): `>= 21/24` with `acc >= 0.92`, `flip >= 0.88`, and `uses_prev == true`;
     - Paired `enable_prev_state = false`: `<= 1/24`.
   - **Pass**: `S91-2a` AND `S91-2b` both pass.

4. **`S91-3` (Cooperative `Perm::Think` Compound Chains, Constructive Dormant Reachability, Depth-3 Boundary & White Noise)**:
   - **`S91-3a` (Cold Strict Zero-Marginal `P3a`, $y = x_{N-1} - x_{N-2}$, $N \in \{3..6\}$, unseen $N \in \{7..10\}$)**:
     - Full (`enable_compound_think = true`): `>= 21/24` (unseen MSE `< 0.01`, `active_state_deps_valid()`); paired `enable_compound_think = false`: `<= 1/24`.
   - **`S91-3b` (Active-Root Depth-2 Gap `P4b`, $y = x_{N-2} - x_{N-3}$ with active `Assign(x)`, unseen $N \in \{8..11\}$ + Cold Depth-3 Wall)**:
     - Full: `>= 21/24`; paired `enable_compound_think = false`: `<= 1/24`; cold depth-3 wall (no active root): `<= 1/24`.
   - **`S91-3c` (Constructive Dormant Reachability `P3c`)**: Learn `Assign(x_0)` -> hibernate into `dormant` via 4 competing channels -> switch to $y = x_{0, N-1} - x_{0, N-2}$ ($N \in \{3..6\}$, unseen $N \in \{7..10\}$):
     - Full (`enable_dormant_constructive = true`): `>= 20/24` (hibernated `c_0`, unseen MSE `< 0.01`, **exact original `HypId` of `c_0` reactivated**, `dormant_constructive_reactivations >= 1`, `active_state_deps_valid()`);
     - Paired `enable_dormant_constructive = false`: `<= 1/24` on delayed difference, while direct query $y = x_{0, N}$ (execution reachability) still reactivates original `HypId` on `>= 21/24`.
   - **`S91-3d` (White-Noise Immunity Under Compound `Think`)**: Episodic continuous white noise (`600` eps) `>= 23/24` (`0` states, `1` mode) AND non-episodic 1,000-step binary white noise `>= 23/24` (`0` states, `1` mode).
   - **Pass**: `S91-3a`, `S91-3b`, `S91-3c`, and `S91-3d` all pass.

5. **`S91-4` (Fair Equal-Horizon Compute Efficiency Curve: UCB+SE vs Round-Robin at Same `H = 768`)**:
   - 6D cont × 2D disc (`24` contenders, `state_eval_budget = 4`, BOTH arms given exact same `H_max = 768`), measured at `220 / 260 / 320 / 600` episodes plus cumulative `shadow_evals_latch` at promotion (`evals_to_solve`):
   - **Pass**: Both `UCB+SE` and `RR(H=768)` reach `>= 22/24` by `600` episodes (confirming fair equal-horizon reachability), `UCB+SE` achieves `>= 21/24` by `220` episodes (faster discovery), and `UCB+SE` uses `<= 0.70x` mean evaluations-to-solve of `RR(H=768)`.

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
- `b56503f`: `docs/SPEC-STAGE9.md`
- Branch `v1` at `73249d7` untouched.
