# ISLA v2 Stage 11.1 Specification (Pre-Registered & Frozen Before Confirmatory Runs)

## 1. Research Question

Frozen-core embodied boundary probes (`EP1..EP5`) on Stage 11.0 (`4b8ab26`) and an independent external audit exposed four structural walls blocking `RelationAgent` from learning rich continuous embodied worlds without hardcoded domain features:

1. **Historical state cost & surprise-baseline poisoning (`EP1`, `EP5`, `S110-3b`)**:
   - Because `LatchBank` updates state nodes *before* prediction, `EveryStep + Assign(Raw(c))` stores $x_t$ (redundant with current input), forcing 1-step lag $x_{t-1}$ to consume 2 slots (`Assign(Raw(c)) -> PrevState`). On position-only `[px, py]` + 1-step action delay, `[px_{t-1}, py_{t-1}, a_{t-1}]` required `5` slots (`> MAX_LATCHES = 4`), making the world structurally unrepresentable.
   - Meanwhile, on `delay = 1` mid-stream 180° thrust inversions (`S110-3b`), an early transient RLS warmup spike (`n < in_dim + 3`) could poison `SurpriseMonitor::healthy_mse` upward with zero downward healing, permanently blinding contradiction detection on 1 of 5 action cells (`19/24` in Stage 11.0).
2. **Axis-aligned geometry ceiling on relational coordinates (`Band`, `2DProx`)**:
   - `GeoPredicate` only offered `Halfspace`, `DiagBall`, and `IsoBall`, leaving coupled two-entity continuous relations like Pong paddle alignment (`|by - py| <= 0.14` from raw `[by, py]`) and 2D Euclidean proximity (`||p_A - p_B|| <= 0.35` from raw `[ax, ay, bx, by]`) completely unlearnable (`50.0%`, `0` concepts), and exported no continuous distance readout for downstream navigation or shaping.
3. **Sparse imbalanced utility discovery & relocation (`EP3`)**:
   - On sparse (`~4%`) positive utility regions (`||p - g|| < 0.85`), balanced-midpoint thresholds and 96%-background-diluted `CUSUM` monitors prevented both sharp sparse discovery and reliable revocation/re-discovery upon silent goal relocation, while naive re-verification allowed zombie reactivation on all-zero background streaks.
4. **Single-global-affine wall on piecewise contact dynamics (`EP2`, `BoxWalls`, `MiniPong5D`, `Mud`)**:
   - Real embodied worlds are piecewise continuous: elastic walls, localized drag/mud patches, paddle clamps, and ball–paddle bounces obey different local dynamics in localized regions of state or free-space-extrapolated contact space, yet `RelationAgent` had no mechanism to split continuous dynamics spatially from prediction residuals without discrete contact sensors.

Stage 11.1 asks a single unified, falsifiable question:

> Under **one unmodified default `RelationConfig::continuous(...)` / `RelationConfig::binary(...)`** (zero hardcoded velocity/difference features, zero discrete contact sensors, zero hardcoded goal/wall/paddle coordinates, and strict `env_rng` / `policy_rng` / `eval_rng` separation), can `RelationAgent` autonomously:
> 1. Infer hidden velocity and delayed action consequences in compact slots (`PrevRaw` + `PrevAct`) while healing transient `SurpriseMonitor` baselines without sacrificing 15% stochastic failure immunity;
> 2. Discover oblique low-rank quadratic continuous relations (`SubspaceQuad`) with continuous `distance()` readouts and learn/relocate sparse `~4%` utility regions while staying blank on 5% sparse noise; and
> 3. Carve continuous-space piecewise dynamics (`SpatialRegimePool` via residual superposition over `CurrentState` fields and `PredNext` free-space contact manifolds) to predict elastic wall bounces, Pong ball–wall and ball–paddle velocity reversals, and localized mud drag — while remaining blank on 4D continuous white noise and 15% random action failures?

## 2. Core Mechanisms & Invariants

1. **1-Slot Lagged Observation State (`StateInput::PrevRaw(usize)`) & Translation-Invariant Episode Start** (`crates/isla-core/src/relation/affine.rs`, `latch.rs`, `mod.rs`):
   - Adds `StateInput::PrevRaw(usize)` backed by runtime `prev_cont: Vec<f64>` (cleared on `reset_runtime()` / `reset_episode()`, updated after `step_frozen`, `select_action_frozen`, `observe`, and `step_control`, preserving bit-exact `query == step_frozen`, `model_bytes()` invariance, and `save_bytes`/`load_bytes` continuation parity).
   - At episode start (`prev_cont.is_empty()`), `PrevRaw(j)` falls back to `cont[j]` (zero artificial velocity spike at $t = 0$, preserving translation invariance across arbitrary spawn coordinates).
   - Nominates `EveryStep + PrevRaw(c)` in place of redundant `EveryStep + Raw(c)` and applies a `2%` MDL parsimony preference for `Single` over redundant `Compound` plans.
2. **Post-Warmup `SurpriseMonitor` Guard & Asymmetric Downward Healing** (`crates/isla-core/src/relation/evidence.rs`, `use_site.rs`):
   - Gates `ContAffineCell::observe_live` surprise updates behind `affine.n >= in_dim + 3` so early rank-deficient RLS spikes never poison `healthy_mse`, and adds gentle asymmetric downward healing (`0.94 * healthy_mse + 0.06 * err_sq` when `err_sq < healthy_mse`) so healed baselines recover sensitivity without breaking `15%` stochastic failure immunity.
3. **Unified Low-Rank Quadratic Relation (`GeoPredKind::SubspaceQuad`), Continuous `distance()`, & Sparse Utility Lifecycle** (`crates/isla-core/src/relation/metric.rs`, `concept.rs`, `use_site.rs`, `mod.rs`):
   - Adds `GeoPredKind::SubspaceQuad` ($D(z) = \sum_{i=1}^{k} \lambda_i (w_i^\top z - c_i)^2 \le r$) packed into existing `GeoPredicate::{lin, quad, bias}` fields (zero schema break), proposed via deterministic cyclic Jacobi eigendecomposition of class-balanced generalized covariance ($\min_w \frac{w^\top \Sigma_{\text{tight}} w}{w^\top \Sigma_{\text{bal}} w}$), calibrated via class-balanced `optimal_threshold`, and exposed through read-only `RelationAgent::concept_distance(...)`.
   - Scales `ConceptLibrary` residual-error trigger threshold `brier_thresh = min(0.08, max(0.01, 0.45 * base_brier))`, extends `GEO_MAX_AGE = 480` for low-prevalence sparse discovery, requires `>= 2` true positives (`reverify_cls_{pos,neg}_tp >= 2`) before dormant pure-classification reactivation (preventing all-zero background zombie reactivations), and gates pure-classification `SurpriseMonitor` updates to active evidence (`pred_c >= 0.5 || y >= 0.5`) with bounded per-step increment `2.0` (`observe_binary_capped`) plus `pos_collapsed` detection.
4. **Residual-Driven Continuous-Space Piecewise Dynamics (`SpatialRegimePool`)** (`crates/isla-core/src/relation/screen.rs`, `metric.rs`, `telemetry.rs`, `coalition.rs`, `use_site.rs`, `mod.rs`):
   - Enabled by default for continuous dynamics (`enable_spatial_regimes: cont_dim > 0` in `RelationConfig::continuous`, `false` in `binary`).
   - Collects strictly pre-update prediction residuals `(z_t, base_pred(z_t, a_t), err_sq, err_vec)` into a stratified `ResidualRing`, peeling up to `6` cosine-coherent directional clusters plus localized isotropic zones, and comparing `RegimeSpace::CurrentState` ($z_t$, e.g. mud/drag fields) against `RegimeSpace::PredNext` (the agent's own free-space extrapolation $\hat{x}^{\text{free}}_{t+1} = \text{base\_pred}(z_t, a_t)$, e.g. walls, clamps, and ball–paddle contacts) via empirical F1 calibration (`optimal_f1_threshold`, `refine_threshold_f1`, interior `sign > 0.0`, `fire_rate <= 0.35`, ranked by F1 descending, with Occam `+0.08` F1 margin for `SubspaceQuad` over `Halfspace`/`DiagBall`).
   - Validates shadows strictly prospectively (`Propose != Validate`) using **residual superposition** ($\hat{y} = \hat{y}_{\text{free}} + \Delta_R(\phi)$ against clean outside `out_cells` once warmed so `deploy == validate` holds identically), requiring `wins_z(MIN_REGIME_VAL_N = 10, REGIME_REL_GAIN = 0.25, Z_CRIT = 2.0, min_base)` and spatial enrichment (`in_base_mean >= 1.8 * out_base_mean || out_vs_active.rel_reduction() >= 0.15`), retaining disjoint sibling shadows and unexplained anomalies on promotion, and preserving semantic `z_keys` invariance across latch promotions.

## 3. Seed Disjointness & Pre-Registration Protocol

- **Dev / unit tests / `verify` #17**: **`8500..=8599`** (disjoint from Stage 11.0 `8700..=8799`, Stage 10.1 `8800..=8899`, Stage 10 `8900..=8999`, and all prior dev ranges `9000..=9999`).
- **Confirmatory suite (`stage11/s11_1.rs`)**: 24 strictly unseen seeds **`30100..=30123`** (disjoint from all prior confirmatory ranges `20100..=30023`), with **strict `env_rng` / `policy_rng` / `eval_rng` separation** across every paired arm.
- **Freeze boundary**: `crates/isla-core/`, `crates/isla-lab/src/verify/`, and `docs/SPEC-STAGE11.1.md` are frozen in Commit 1 before `crates/isla-lab/src/stage11/s11_1.rs` is written or executed. Confirmatory results are recorded verbatim in Commit 2 without post-hoc edits to frozen core, spec, or thresholds.

## 4. Confirmatory Benchmarks & Pass Criteria (24 Unseen Seeds `30100..=30123`)

All primary agents use **100% default `RelationConfig::continuous(...)`** or **`RelationConfig::binary(...)`**; paired ablations toggle only the single specified flag.

1. **`verify` Check #17 (`stage11_1_relations_regimes`)**:
   - `PrevRaw` + `PrevAct` triple contract (`query == step_frozen`, `model_bytes()` invariance across rollouts, byte-exact `save_bytes`/`load_bytes` continuation, episode-start translation invariance), `SubspaceQuad` continuous `distance()` + triple contract + 5% sparse-noise purity (`0` concepts), and `SpatialRegimePool` triple contract + 4D 5-action continuous white-noise & 15%-failure immunity.
   - **Pass**: `PASS` (all 17 checks pass).

2. **`S111-1` (`PrevRaw` Position-Only Velocity Inference & `SurpriseMonitor` Baseline Healing — Full Default Config)**:
   - **`S111-1a` (Position-only `[px, py]`, `delay = 0`, `800` steps, `H = 2` frozen MPC on `16` unseen tasks)**: per-seed discovers both `StateInput::PrevRaw(0)` and `StateInput::PrevRaw(1)` (`EveryStep`, `Assign`), `n_modes() == 1`, `spatial_regime_count() == 0`, AND `>= 9/16` solved. **Gate**: `>= 20/24` seeds pass; paired `enable_latch = false` ablation `<= 4/24`.
   - **`S111-1b` (Position-only `[px, py]`, `delay = 1`, `1,200` steps, `H = 2` frozen MPC on `16` unseen tasks)**: per-seed discovers all three `PrevRaw(0) + PrevRaw(1) + PrevAct`, `active_state_deps_valid()`, `n_modes() == 1`, AND `>= 10/16` solved. **Gate**: `>= 19/24` seeds pass; paired `enable_latch = false` ablation `<= 2/24`.
   - **`S111-1c` (`S110-3b` Baseline-Healing & 15%-Failure Immunity)**:
     - 4D `delay = 1` (`600` train -> `180°` invert -> `480` recover): per-seed `revocations_delta >= 5`, exact pre-inversion `PrevAct` `HypId` preserved, AND `0/5` unrecovered actions (held-out MSE `< 1e-2` on all 5 actions). **Gate**: `>= 22/24` seeds pass.
     - 4D `delay = 0` `15%` silent action failure (`600` steps): per-seed `revocations <= 1 && spatial_regime_count() == 0`. **Gate**: `>= 22/24` seeds pass.
   - **Pass**: `S111-1a`, `S111-1b`, and `S111-1c` all pass.

3. **`S111-2` (Unified `SubspaceQuad` Relational Geometry & Continuous `distance()` — Full Default Config)**:
   - **`S111-2a` (Pong Paddle Alignment Band `|by - py| <= 0.14` from raw `[by, py]` ONLY, `1,200` steps)**: per-seed promotes `GeoPredKind::SubspaceQuad`, frozen balanced accuracy `>= 90%` (`200` unseen queries), AND `concept_distance(in) < concept_distance(out)` on `>= 90%` of `100` unseen `(in, out)` pairs. **Gate**: `>= 21/24` seeds pass.
   - **`S111-2b` (2-Entity 2D Euclidean Proximity `||p_A - p_B|| <= 0.35` from raw 4D `[ax, ay, bx, by]` ONLY, `1,600` steps)**: per-seed promotes `GeoPredKind::SubspaceQuad`, frozen balanced accuracy `>= 88%` (`200` unseen queries), AND `concept_distance(in) < concept_distance(out)` on `>= 90%` of `100` unseen `(in, out)` pairs. **Gate**: `>= 21/24` seeds pass.
   - **Pass**: Both `S111-2a` and `S111-2b` pass.

4. **`S111-3` (Sparse ~4% Utility Discovery, `distance()`, Silent Goal Relocation, & 5% Sparse Noise Immunity — Full Default Config)**:
   - **`S111-3a` (Sparse Utility Disk `||p - g|| < 0.85` in `[-3.8, 3.8]^2` Box World, `g ∈ [-1.6, 1.6]^2`)**:
     - Phase 1 (`1,800` steps random exploration): per-seed has an active concept (`active_concept_of_mode(0).is_some()`), frozen recall `>= 70%` (`100` unseen interior points), frozen specificity `>= 95%` (`100` unseen exterior points), AND `concept_distance(g) < concept_distance(-g)`. **Gate**: `>= 19/24` seeds pass.
     - Phase 2 (`2,000` steps after silent relocation `g -> -g`, zero manual reset): revokes Phase-1 binding (`revocations_delta >= 1`) and predicts `p(-g) >= 0.50 && p(g) < 0.50`. **Gate**: `>= 18/24` seeds pass.
   - **`S111-3b` (5% Sparse Unsolvable Noise Control, `1,200` steps, 4D continuous input)**: `0` concepts promoted (`concept_infos().is_empty() && active_concept_of_mode(0).is_none()`). **Gate**: `>= 23/24` seeds pass.
   - **Pass**: Both `S111-3a` and `S111-3b` pass.

5. **`S111-4` (Residual-Driven Continuous-Space Piecewise Dynamics & Negative Controls — Full Default Config, Zero Contact Sensors)**:
   - **`S111-4a` (Elastic Box Walls `[-3, 3]^2`, `3,200` steps, paired `enable_spatial_regimes = false` ablation)**: evaluated frozen on `16` unseen 40-step trajectories per seed, measuring **event-consequence velocity direction flip** (`pv[2]*nxt[2] > 0` on x-wall, `pv[3]*nxt[3] > 0` on y-wall) plus `hit_RMSE` and `free_RMSE`.
     - **Gate**: `spatial_regime_count() >= 1` on `>= 20/24` seeds, aggregate `dir_flip >= 35%` AND `>= 3.0x` ablation rate, aggregate `hit_RMSE < 0.90 * ablation_hit_RMSE`, AND `free_RMSE <= 1.05 * ablation_free_RMSE`.
   - **`S111-4b` (5D `MiniPong` `[bx, by, bvx, bvy, py]` with anonymous permuted 3-action paddle, `4,000` steps, paired `enable_spatial_regimes = false` ablation)**: evaluated frozen on `1,200` unseen steps per seed, measuring **wall bounce velocity reversal** (`wall_flip`) and **paddle-hit leftward velocity reversal** (`paddle_hit_left`, `pred.bvx < 0`).
     - **Gate**: `spatial_regime_count() >= 1` on `>= 20/24` seeds, aggregate `wall_flip >= 25%` (vs ablation `<= 2%`), AND aggregate `paddle_hit_left >= 30%` (vs ablation `<= 2%`).
   - **`S111-4c` (Localized Mud / High-Drag Patch `||p - (1.0, 0.5)|| < 1.5`, `2,400` steps, paired `enable_spatial_regimes = false` ablation)**: evaluated frozen on `12` unseen 40-step trajectories per seed.
     - **Gate**: `spatial_regime_count() >= 1` on `>= 20/24` seeds, aggregate `in_RMSE < ablation_in_RMSE`, AND aggregate `out_RMSE < ablation_out_RMSE`.
   - **`S111-4d` (4D 5-Action Continuous White-Noise Immunity, `600` steps)**: `spatial_regime_count() == 0 && latched_slots() == 0 && n_modes() == 1` on `>= 23/24` seeds.
   - **Pass**: `S111-4a`, `S111-4b`, `S111-4c`, and `S111-4d` all pass.

## 5. Honest Scope & Non-Claims

- Stage 11.1 verifies **world-model, relational-geometry, sparse-utility, and piecewise-contact discovery** — specifically compact lag inference (`PrevRaw`), baseline healing, oblique quadratic relations (`SubspaceQuad`), sparse `~4%` utility discovery & relocation, and residual-driven continuous spatial regimes (`CurrentState` fields and `PredNext` contact boundaries).
- Stage 11.1 does **not** yet claim autonomous long-horizon obstacle detour planning (`EP2` closed-loop detour navigation), autonomous closed-loop sparse-goal navigation using learned `concept_distance()` without an external MPC planner (`EP3` closed-loop control), autonomous `MiniPong` closed-loop rally play using learned dynamics + learned utility, or pixel perception — those closed-loop planning and active-exploration capabilities are explicitly deferred to **Stage 11.2**.
- `S111-4a/b/c` measure both RMSE and explicit event-consequence direction-flip metrics against paired `enable_spatial_regimes = false` ablations; under finite random exploration (`2,400–4,000` steps), individual seeds may discover a subset of the `4–6` distinct contact manifolds (e.g. `2–4` walls or a subset of Pong walls + paddle), which is why aggregate event-consequence flip rates and per-seed discovery counts are reported verbatim without claiming 100% full-arena coverage from passive random walks.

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
- `293c67b`: `crates/isla-core/src/value_probe.rs`, `docs/SPEC-STAGE8.2.md`
- `b56503f`: `docs/SPEC-STAGE9.md`
- `b58619e`: `docs/SPEC-STAGE9.1.md`
- `de571de`: `docs/SPEC-STAGE10.md`
- `d8fed5f`: `docs/SPEC-STAGE10.1.md`
- `4b8ab26`: `docs/SPEC-STAGE11.0.md`
- Branch `v1` at `73249d7` untouched.
