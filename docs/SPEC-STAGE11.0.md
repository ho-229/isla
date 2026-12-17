# ISLA v2 Stage 11.0 Specification (Pre-Registered & Frozen Before Confirmatory Runs)

## 1. Research Question

Independent auditing of Stage 10.1 (`2789e33`) and an external 2D continuous inertial-navigation probe exposed a fundamental structural boundary inside `RelationAgent`:

- When a continuous world has **hidden action execution delay** (`x_{t+1} = A x_t + B(a_{t-d})`, $d \in \{1, 2\}$), the agent receives the exact same information through its native executed-action efference copy `prev_act` as through an explicit one-hot continuous feature — yet native `prev_act` achieved `0/384` while the one-hot feature achieved `318/384`.
- Code inspection traced this to two artificial walls: (a) `LatchBank` was explicitly disabled whenever `act.is_some()` or `disc_dim == 0` and could not read `prev_act`, forcing delayed-action dynamics into `ModeGraph` (where multiplicative state splitting explodes as $O(A^{d+1})$ and `SHADOW_FAIL_AGE = 48` starved 5-action continuous `ModeShadow` cells before RLS warmup); and (b) `ScalarScale` tracked only full-history target variance, causing `live_err_norm` to report false `< 0.04` "solved" readings when shifting from large-amplitude (`[-8, 8]`) to small-amplitude (`[-2, 2]`) tasks.

Stage 11.0 asks a single falsifiable question about **unified continuous action-consequence & temporal-relation discovery**:

> Under **one unmodified default `RelationConfig::continuous(...)`** (zero hardcoded fixed action-history buffers, zero domain-specific switches disabling `enable_modes` or `enable_latch`, and strict `env_rng`/`policy_rng` separation), can `RelationAgent` autonomously decide when to add nothing (`delay = 0`), when to invent compositional temporal efference-copy state in `LatchBank` (`delay = 1` single `PrevAct` node; `delay = 2` zero-marginal 2-node `Compound` chain `PrevAct -> PrevState`), when to split multiplicative hidden polarity modes in `ModeGraph`, and when to stay blank on continuous white noise — while surviving stochastic 15% action failures and recovering from mid-stream 180° thrust inversions?

## 2. Core Mechanisms & Invariants

1. **Unified Multi-Column Compositional State Nodes (`StateTrigger::EveryStep` + `StateInput::PrevAct`)** (`crates/isla-core/src/relation/affine.rs`, `latch.rs`, `evidence.rs`, `concept.rs`, `use_site.rs`, `mod.rs`):
   - Extends `StateSpec` with `StateTrigger::{Disc { idx, polarity }, EveryStep}` and `StateInput::PrevAct` (categorical efference copy of the previous executed action `one_hot(prev_act)` of width `num_actions`, all zeros when `prev_act.is_none()`), preserving exact action-permutation symmetry and `0` extra columns at birth.
   - Multi-column state nodes carry explicit column widths (`LatchHyp.width`, `active_col_count()`, `DimKey::LatchCol(HypId, u16)`); `PrevState(src)` inherits its parent's exact width, enabling 2-step zero-marginal action delay (`PrevAct -> PrevState`) in just 2 hypothesis slots via Stage 9.1's existing cooperative `Perm::Think` `ShadowPlan::Compound`.
   - Lifts the `act.is_none()` and `disc_dim > 0` gate on continuous `LatchBank`, matching `deploy == validate` via per-action `ContAffineCell` promotion (`install_affine_after_latch` / `install_affine_after_latch_replace`), and passes `prev_act` identically through `query`, `step_frozen`, `observe`, and `step_control` (preserving `query == step_frozen` and `model_bytes()` invariance across multi-step frozen rollouts).
2. **`VectorScale` Recent Variance & Continuous `SurpriseMonitor` Noise Resilience** (`crates/isla-core/src/relation/evidence.rs`, `mod.rs`):
   - Replaces single-channel `ScalarScale` with `VectorScale` (matching multi-output `vec_mse`) tracking both cumulative Welford variance (`var()`) and discounted recent variance (`recent_var()`, `GAMMA = 0.95`) used by `internal_state_features().live_err_norm` and `needs_latch_search()`, eliminating stale-variance false-solved illusions after amplitude drops.
   - Bounds continuous `SurpriseMonitor::observe` per-step increment to `[1.0, 4.0]` (matching `observe_binary`), sets healthy decay `-2.5`, streak threshold `cusum >= 16.0`, `floor = 1e-4 * scale_var`, and applies a Winsorized tail update (`err_sq.min(12.0 * ref_mse)`) on isolated spikes (`cusum == 0.0`) while freezing `healthy_mse` once a multi-step contradiction streak begins (`cusum > 0.0`) — resisting 15% random action execution failures (`0` spurious revocations) while revoking in ~4 steps per action on real thrust inversions and task shifts.
   - Sets continuous prequential floor `min_base = 1e-3 * scale_var` (99.9% $R^2$ floor: 10x above early RLS ridge shrinkage on exact `delay = 0` dynamics, >10x below missing delayed-thrust residuals).
3. **Action-Conditioned Continuous `ModeShadow` & `InitModeModel` Alignment** (`crates/isla-core/src/relation/mode_shadow.rs`, `init_cal.rs`, `mod.rs`):
   - Requires `ModeShadow::step_cont` cells to finish `z.len() + 3` RLS warmup before scoring `vs_base`/`vs_main` (matching `LatchBank`), scales continuous `fail_age`/`max_age` with `n_states * num_actions`, and compares continuous `ModeShadow::vs_main` apples-to-apples against `slots[q].predict_shadow_cont(z, act)` so an unpromoted `Perm::Think` fallback mean cannot induce spurious `2 -> 3` splits.
   - Protects the single initial `init_q` calibration probe episode (`init_cal_eps == 0`) immediately after a continuous multi-mode split from overwriting unweighted `RlsAffine` weights with inverted-mode data, allows fast 1-episode continuous `init_q` alignment when `init_loss[best] < 0.25 * init_loss[cur]`, and sets `struct_cooldown = 40` upon mode promotion.

## 3. Seed Disjointness & Pre-Registration Protocol

- **Dev / unit tests / `verify` #16**: **`8700..=8799`** (disjoint from Stage 10.1 `8800..=8899`, Stage 10 `8900..=8999`, and all prior dev ranges `9000..=9999`).
- **Confirmatory suite (`stage11_0.rs`)**: 24 strictly unseen seeds **`30000..=30023`** (disjoint from all prior confirmatory ranges `20100..=29999`), with **strict `env_rng` / `policy_rng` separation** across every paired arm.
- **Freeze boundary**: `crates/isla-core/`, `crates/isla-lab/src/verify/`, and `docs/SPEC-STAGE11.0.md` are frozen in Commit 1 before `crates/isla-lab/src/stage11_0.rs` is written or executed. Confirmatory results are recorded verbatim in Commit 2 without post-hoc edits to frozen core, spec, or thresholds.

## 4. Confirmatory Benchmarks & Pass Criteria (24 Unseen Seeds `30000..=30023`)

All physics benchmarks use the 2D continuous inertial particle (`state = [px, py, vx, vy]`, `drag = 0.85`, 4 randomly rotated orthogonal thrusts of magnitude `0.35` + 1 coast action with randomly permuted anonymous action indices per seed), trained via random exploration (episodic resets every 40 steps) and evaluated strictly frozen via read-only `step_frozen` finite-horizon MPC (`H = delay + 1`) on `16` unseen `(start, goal)` navigation tasks per seed (arrive within radius `0.35` with `||v|| < 0.25` for `3` consecutive steps within `32` steps). All primary agents use **100% default `RelationConfig::continuous(...)`** (`enable_modes = true, enable_latch = true`).

1. **`verify` Check #16 (`stage11_0_action_delay`)**:
   - 2-step `PrevAct -> PrevState` chain triple contract (`query == step_frozen`, `model_bytes()` invariance across multi-step frozen rollouts, byte-exact `save_bytes`/`load_bytes` continuation, `deps_valid()`), `VectorScale::recent_var` scale-shift `live_err_norm` immunity, actionless continuous credit boundary (`0` promotions), and 4D 5-action continuous white-noise immunity (`0` latches, `1` mode).
   - **Pass**: `PASS` (all 16 checks pass).

2. **`S110-1` (0 / 1 / 2-Step Hidden Action Delay Discovery, Closed-Loop Control & Ablations — Full Default Config)**:
   - **`S110-1a` (`delay = 0`, `480` steps, `H = 1`)**: per-seed `>= 10/16` solved AND `latched_slots() == 0 && n_modes() == 1`. **Gate**: `>= 20/24` seeds pass.
   - **`S110-1b` (`delay = 1`, `600` steps, `H = 2`)**: per-seed promotes `StateSpec { EveryStep, PrevAct, Assign }`, `n_modes() == 1`, AND `>= 10/16` solved. **Gate**: `>= 20/24` seeds pass; paired `enable_latch = false` ablation `<= 2/24` (paired 9D one-hot oracle upper bound reported verbatim).
   - **`S110-1c` (`delay = 2`, `960` steps, `H = 3`)**: per-seed promotes 2-node `PrevAct -> PrevState` chain, `active_state_deps_valid()`, `n_modes() == 1`, AND `>= 10/16` solved. **Gate**: `>= 20/24` seeds pass; paired `enable_compound_think = false` ablation `<= 2/24` AND `enable_latch = false` ablation `<= 2/24`.
   - **Pass**: `S110-1a`, `S110-1b`, and `S110-1c` all pass.

3. **`S110-2` (Stochastic 15% Silent Action Execution Failure — Noise Resilience, Full Default Config)**:
   - **`S110-2a` (`delay = 0`, `600` steps, `15%` silent thrust drop, `H = 1`)**: per-seed `>= 9/16` solved AND `revocations <= 1`. **Gate**: `>= 20/24` seeds pass.
   - **`S110-2b` (`delay = 1`, `800` steps, `15%` silent thrust drop, `H = 2`)**: per-seed promotes `PrevAct`, `>= 9/16` solved AND `revocations <= 1`. **Gate**: `>= 19/24` seeds pass.
   - **Pass**: Both `S110-2a` and `S110-2b` pass.

4. **`S110-3` (Mid-Stream 180° Control Inversion Recovery & `PrevAct` Identity Preservation, Full Default Config)**:
   - **`S110-3a` (`delay = 0`, `480` train -> `180°` invert -> `360` recover)**: per-seed `revocations >= 1`, recovered `>= 10/16` solved, AND frozen pre-inversion snapshot `<= 2/16`. **Gate**: `>= 20/24` seeds pass.
   - **`S110-3b` (`delay = 1`, `600` train -> `180°` invert -> `480` recover)**: per-seed `revocations >= 1`, exact pre-inversion `PrevAct` `HypId` preserved in `active_latch_ids()`, recovered `>= 9/16` solved, AND frozen pre-inversion snapshot `<= 2/16`. **Gate**: `>= 19/24` seeds pass.
   - **Pass**: Both `S110-3a` and `S110-3b` pass.

5. **`S110-4` (Hidden Multiplicative Polarity Mode Switch `q ^= p_t` in 4D 5-Action Physics — Full Default Config)**:
   - `disc_dim = 1` random 50/50 toggle pulse flipping thrust polarity (`+1` vs `-1`), `1,600` training steps (`40`-step episodes), evaluated on `8` unseen tasks in `q = 0` + `8` unseen tasks in `q = 1`:
   - Per-seed pass: exact `n_modes() == 2`, `latched_slots() == 0`, AND `>= 10/16` solved (`>= 4/8` in each hidden mode).
   - **Gate**: `>= 20/24` seeds pass.

6. **`S110-5` (`live_err_norm` Scale-Shift Fix & 4D 5-Action Continuous White-Noise Immunity)**:
   - **`S110-5a` (Scale Shift `[-8, 8]` -> Unsolved `[-2, 2]`)**: `0/60` false `< 0.04` `live_err_norm` reports per seed on `24/24` seeds.
   - **`S110-5b` (4D 5-Action Continuous White Noise, `600` steps, Full Default Config)**: `latched_slots() == 0 && n_modes() == 1` on `>= 23/24` seeds.
   - **Pass**: Both `S110-5a` and `S110-5b` pass.

## 5. Honest Scope & Non-Claims

- Stage 11.0 tests autonomous temporal-consequence and hidden-mode dynamics discovery in a clean 4D `[px, py, vx, vy]` state space using an external fixed-horizon MPC evaluator (`H = delay + 1`) with known goal coordinates and cost function. It does **not** yet claim autonomous horizon selection (`H` metacognition), obstacle detour planning, velocity inference from position-only inputs, pixel perception, or intrinsic goal formation — those are explicitly deferred to Stages 11.1 and 11.2.
- `StateInput::PrevAct` supplies the legal previous executed action receipt (`efference copy`) as a discoverable `Perm::Think` candidate; it does not pre-install action history into `z_t` at birth (`delay = 0` uses `0` latches).

## 6. Historical Frozen Files Unchanged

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
- `b58619e`: `docs/SPEC-STAGE9.1.md`
- `de571de`: `docs/SPEC-STAGE10.md`
- `d8fed5f`: `docs/SPEC-STAGE10.1.md`
- Branch `v1` at `73249d7` untouched.
