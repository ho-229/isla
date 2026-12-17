# ISLA v2 Stage 11.2 Specification (Pre-Registered & Frozen Before Confirmatory Runs)

## 1. Research Question

An independent audit and closed-loop exploration of frozen Stage 11.1 (`e3bcba1`) revealed two foundational truths about ISLA's embodied continuous architecture:

1. **Compositional dependency & permission integrity gaps (`P0-A`, `P0-B`, `RuntimeCursor`)**:
   - In `SpatialRegimePool`, `validate` evaluated residuals over clean outside `out_cells`, while `deploy` skipped installing `out_cells` whenever `out_vs_active.mean_d < -min_base` or partial action coverage existed (`deploy != validate`), and `install_clean_cont_out_cells` reset `SurpriseMonitor` completely (discarding its calibrated baseline). On `S111-4c (Mud)`, this left `out_RMSE = 0.4482` — more than twice as bad as the `enable_spatial_regimes = false` ablation (`0.2101`).
   - When a base `ContAffineCell` was revoked to `Perm::Think`, a downstream `SpatialRegime` could still overlay on `mean_base`, return `Perm::Predict` (violating compositional permission monotonicity $\text{perm}(A \circ B) \le \min(\text{perm}(A), \text{perm}(B))$), update `reg.in_cell` against corrupted residuals, and return early — starving the base cell of re-validation samples.
   - Multi-step rollouts over `RelationAgent` previously cloned the entire model (`RelationModel` + `SpatialRegimePool` + `ConceptLibrary`) per branch, making closed-loop lookahead and controllability evaluation unnecessarily heavy.
2. **From world modeling to autonomous relational purpose & timing (`P1`, `P2`)**:
   - Stage 11.1 proved `RelationAgent` can learn oblique quadratic relations (`SubspaceQuad`) and continuous physics separately, and external probes showed that evaluating a learned relation on predicted next frames (`world` + `concept_distance`) can play 300-step Pong — *provided* an external harness supplied labeled pretraining (`S111-2a`) or 20-pair coordinate enumeration.
   - The real cognitive leap is **autonomous purpose discovery inside the core**: discovering *which* continuous relation $R$ on the agent's own predicted future $\hat{s}_{t+1} = F_{\text{base}}(s_t, a_t)$ explains utility contrast ($R(\hat{s}_{t+1}) \to U$), verifying via action-contrast controllability $K_R$ that the agent's actions can actually move $d_R$ (blocking uncontrollable danger cues like ball horizontal position $bx$), prospectively validating a **revocable purpose binding** (`Perm::Think -> Perm::Act`) that can be revoked and flipped without touching `world` physics or `R`'s frozen definition, and gating action effort via an experience-calibrated **lead-time boundary** ($\hat{\tau}_C - \hat{\tau}_R$).

Stage 11.2 asks a single unified, falsifiable question:

> Under **one unmodified default `PurposeConfig::new(...)` / `RelationConfig::continuous(...)`** (zero hardcoded coordinates, zero `S111-2a` labeled pretraining, zero external pair enumeration, zero duplicate-frame re-counting, and strict `env_rng` / `policy_rng` / `eval_rng` separation), can ISLA autonomously:
> 1. Enforce strict `deploy == validate` spatial-regime promotion, compositional `Perm::Think` monotonicity, and lightweight bit-exact `RuntimeCursor` rollouts (`P0`);
> 2. Cold-start closed-loop 300-step Pong from raw 5D observations and **pure one-sided survival feedback** (`-1` on miss, `0` otherwise) via predicted-future relational discovery (`Scheme B` beating paired `Scheme A` current-state ablation and random play) while rejecting uncontrollable danger cues (`bx`) via $K_R$ (`P1`);
> 3. Separate **world dynamics**, **relation definition**, and **purpose binding** under a silent utility-only flip (`Approach -> Avoid` with fixed physics), preserving `world` bit-identically and `R`'s exact `HypId` & frozen `GeoPredicate` while re-binding faster than cold start (`P1`);
> 4. Solve closed-loop sparse-goal navigation, silent goal relocation (`g -> -g`), and `delay = 1` multi-step lookahead via `RuntimeCursor` while staying `100% Unknown` on 5% sparse + 4D continuous white noise (`P1`); and
> 5. Learn an experience-calibrated lead-time boundary ($\hat{\tau}_C - \hat{\tau}_R$) with online effort discovery that matches `AlwaysAlign` survival while strictly cutting action effort and strictly beating fixed `LastSecond` heuristics on fast and delayed physics (`P2`)?

## 2. Core Mechanisms & Invariants

1. **P0-A Strict `deploy == validate` & Baseline-Preserving Clean Install** (`crates/isla-core/src/relation/screen.rs`, `use_site.rs`, `evidence.rs`):
   - `RegimeShadow` maintains dual strictly matched validation paths:
     - *Live-base path*: `in_live_cell` validated against live `active_pred` (deploys regime only, leaving `active` base untouched);
     - *Clean-base path*: `in_cell` validated against clean outside `out_cells`, eligible ONLY when **all** action slots of `out_cells` are warmed (`n >= in_dim + 3`) and `out_vs_active.mean_d >= -min_base`, deploying **atomically across all actions** via `ContAffineCell::install_clean` (preserving calibrated `SurpriseMonitor::healthy_mse` and calling only `reset_cusum()`). Zero partial or skipped `out_cells` installs.
2. **P0-B Strict Compositional Permission Monotonicity** (`crates/isla-core/src/relation/mod.rs`, `coalition.rs`):
   - Whenever the base `ContAffineCell` for `(q, act)` is in `Perm::Think`, `predict_at` and `active_spatial_regime` NEVER overlay any `SpatialRegime` onto `mean_base` and NEVER forge `Perm::Predict`.
   - In `learn_continuous_step`, regime `in_cell` updates, `ResidualRing` pushes, and regime-match early returns are gated on `base_perm != Perm::Think`, ensuring revoked base cells always receive clean re-validation samples.
3. **Lightweight `RuntimeCursor` & Read-Only Query Extensions** (`crates/isla-core/src/relation/mod.rs`, `coalition.rs`, `metric.rs`, `concept.rs`):
   - `snapshot_runtime`, `restore_runtime`, `step_frozen_with_cursor`, `rollout_frozen`, `query_base`, and `rollout_base_frozen` clone only the tiny runtime cursor (`~100 B`) instead of `RelationModel`, guaranteeing bit-exact parity with `clone().step_frozen()` and invariant `model_bytes()`.
   - Adds `GeoPredicate::margin_cols` / `margin_keyed` and `RelationAgent::{concept_margin, is_active_cls_inverted, inferred_action_delay, cont_perm_for, concept_predicate}`.
   - Fixes two linear-algebra bugs in `build_subspace_quad` (`metric.rs`): symmetric isotropic regularization on numerator (`c1`, `c0`) and denominator (`c_bal`) so near-constant dimensions sit at generalized eigenvalue `1.0` instead of `0.0`, scale-invariant standardized contribution pruning (`|u_j| * sd_j`), and parsimonious greedy rank selection on class-balanced separation accuracy (preventing spurious tiny-variance noise ranks from polluting clean lower-rank relations).
   - Adds opt-in `RelationConfig::halfspace_only` (`false` in `continuous` and `binary` defaults; used internally by `PurposeAgent::neg_ctx`) with scale-invariant sharpness in `build_halfspace` and empirical F1 calibration (`calibrate_halfspace_f1`) so sparse danger boundaries stratify without carving out symmetric quadratic survivors.
4. **Autonomous Relational Purpose & Lead-Time Gating (`PurposeAgent`)** (`crates/isla-core/src/relation/plan/purpose.rs`, `lib.rs`):
   - Composes four existing `RelationAgent` substrates (`world`, `pos_ctx`, `neg_ctx` with `halfspace_only = true`, `cond_rel`) with zero domain coordinates and zero duplicate-frame re-counting.
   - Evaluates contexts and conditional outcome contrasts on pre-action free-space extrapolated futures $\hat{s}_{t+1} = \text{world.query\_base}(s_t, a_t)$ (Scheme B default, vs single-flag `use_predicted_future = false` Scheme A ablation), preserving pre-contact and pre-reset geometry even when `next_cont = None` (terminal failure) or discontinuous wall bounces occur.
   - Evaluates **action-contrast controllability** $K_R(s_t) = \max_a d_R(\hat{s}_{t+H}(a)) - \min_a d_R(\hat{s}_{t+H}(a))$ over horizon $H = \hat{\delta} + 1$ (`inferred_action_delay() + 1`) via `rollout_base_frozen`, requiring both relative spread (`> 1%` of scale and `>= 15%` of natural step change) and drift-subtracted empirical confirmation (`>= 58%` sign match when `|pred_delta| >= 0.20 * spread`). Uncontrollable danger cues (`DangerAvoid` on `bx`) remain permanently `controllable = false` (`Perm::Think`).
   - Validates purpose bindings prospectively (`Perm::Think -> Perm::Act`) from post-nomination utility contrast (`aligned_stats.mean > opposed_stats.mean + 0.15`), revoking independently via bounded `SurpriseMonitor` or advantage loss (`PurposeHyp::revoke`) without ever modifying `world` (which never receives `utility`) or `cond_rel`'s frozen `GeoPredicate`.
   - Computes **lead-time slack** ($\hat{\tau}_C - \hat{\tau}_R > \text{lead\_margin} + 2.5 \hat{\delta}$) using `neg_ctx`'s Euclidean `concept_margin` approach rate ($v_C$), relational distance $\sqrt{D_R}$, action control rate net of autonomous drift (`drift_away`), online effort discovery (`effort_ema[a]`), and experience-calibrated `lead_margin` (increasing on coast-preceded negative outcomes, decaying slowly on safe streaks).

## 3. Seed Disjointness & Pre-Registration Protocol

- **Dev / unit tests / `verify` #18**: **`8400..=8499`** (disjoint from Stage 11.1 `8500..=8599`, Stage 11.0 `8700..=8799`, Stage 10.1 `8800..=8899`, Stage 10 `8900..=8999`, and all prior dev ranges `9000..=9999`).
- **Confirmatory suite (`stage11/s11_2.rs`)**: 24 strictly unseen seeds **`30200..=30223`** (disjoint from all prior confirmatory ranges `20100..=30123`), with **strict `env_rng` / `policy_rng` / `eval_rng` separation** across every paired arm.
- **Freeze boundary**: `crates/isla-core/`, `crates/isla-lab/src/verify/`, and `docs/SPEC-STAGE11.2.md` are frozen in Commit 1 before `crates/isla-lab/src/stage11/s11_2.rs` is written or executed. Confirmatory results are recorded verbatim in Commit 2 without post-hoc edits to frozen core, spec, or thresholds.

## 4. Confirmatory Benchmarks & Pass Criteria (24 Unseen Seeds `30200..=30223`)

All primary agents use **100% default `PurposeConfig::new(...)`** or **`RelationConfig::continuous(...)`**; paired ablations toggle only the single specified flag.

1. **`verify` Check #18 (`stage11_2_purpose_cursor`)**:
   - P0-B compositional `Perm::Think` monotonicity, `RuntimeCursor` bit-exact rollout/restore parity + `delay = 1`, `PurposeAgent` read-only `query_action`, `query_action == select_action_frozen`, `model_bytes()` invariance across frozen rollouts and `learn = false`, byte-exact `save_bytes`/`load_bytes` continuation, uncontrollable-cue `DangerAvoid` blocking via $K_R$, and 5% sparse + 4D continuous white-noise silence (`0` active purposes, `100% Unknown`).
   - **Pass**: `PASS` (all 18 checks pass).

2. **`S112-1` (P0 Compositional Dependency & Permission Integrity + `RuntimeCursor` Parity & Speedup)**:
   - **`S112-1a` (P0-A `deploy == validate` Localized Mud Patch, `2,400` steps, paired `enable_spatial_regimes = false` ablation)**: 4D inertial particle in `[-3.8, 3.8]^2` with high-drag patch `||p - (1.0, 0.5)|| < 1.5`, evaluated frozen on `12` unseen 40-step trajectories per seed.
     - **Gate**: `spatial_regime_count() >= 1` on `>= 19/24` seeds, aggregate `in_RMSE < ablation_in_RMSE`, AND aggregate `out_RMSE < 0.65 * ablation_out_RMSE`.
   - **`S112-1b` (P0-B `Perm::Think` Monotonicity under Mid-Stream Thrust Inversion on Elastic Box Walls)**: `2,400` steps on elastic box walls `[-3, 3]^2` followed by `400` steps of silent `180°` thrust inversion; check every step where `cont_perm_for(0, Some(a)) == Perm::Think`.
     - **Gate**: `0` forged `Perm::Predict` predictions AND `0` active regime overlays across all `24/24` seeds (`total_forged == 0`), with `>= 20/24` seeds non-vacuously exercising `spatial_regime_count() >= 1 && think_steps >= 1`.
   - **`S112-1c` (`RuntimeCursor` Parity & Speedup on 4D `delay = 1` World)**: `900` steps training, then `200` 3-step rollouts per seed comparing `rollout_frozen` (`RuntimeCursor`) vs sequential `clone().step_frozen`.
     - **Gate**: `24/24` bit-exact output parity & `model_bytes()` invariance, `>= 22/24` infer `inferred_action_delay() == 1`, AND aggregate wall-clock speedup `>= 5.0x` over `clone()`.
   - **Pass**: `S112-1a`, `S112-1b`, and `S112-1c` all pass.

3. **`S112-2` (Cold-Start Closed-Loop Pong from Raw 5D + Pure One-Sided Survival Feedback — Scheme B vs Scheme A vs Random)**:
   - 5D `PongEnv` `[bx, by, bvx, bvy, py]`, permuted anonymous 3 actions (`speed_x = 0.045, pad_step = 0.07, delay = 0, always_bounce = false`), `10,000` steps random exploration with **pure one-sided survival utility** (`-1.0` on miss with `next_cont = None`, `0.0` everywhere else; zero positive hit reward, zero `S111-2a` labels, zero pair enumeration).
   - Compare 100% default `PurposeConfig::new(5, 0, 3, seed)` (**Scheme B**, `use_predicted_future = true`) against paired single-flag ablation (**Scheme A**, `use_predicted_future = false`) and blank untrained **Random** control on `16` unseen 300-step frozen episodes per seed (`384` episodes total per arm).
   - **Gate**:
     - Scheme B activates controllable `Conditional + Approach` (`SubspaceQuad`) on `>= 20/24` seeds AND achieves aggregate 300-step survival `>= 75%` (`>= 288/384`);
     - Scheme B strictly outperforms paired Scheme A (`surv_B >= surv_A + 30`) AND Random (`surv_B >= surv_Rand + 250`);
     - Uncontrollable cue immunity: `0/24` seeds activate `DangerAvoid` (`danger_blocked == 24/24`).
   - **Pass**: All three gates pass.

4. **`S112-3` (Keep-Physics-Fixed, Flip-Utility-Only — World / Relation-Definition / Purpose Separation)**:
   - 5D `PongEnv` with `always_bounce = true` (physics strictly invariant across phases), 100% default `PurposeConfig::new(5, 0, 3, seed)`.
   - **Phase 1 (`15,000` steps)**: right-edge utility `+1.0` if `|by - py| <= 0.14`, `-1.0` otherwise (`0.0` elsewhere). Frozen eval over `1,000` unseen steps measures edge alignment rate.
   - **Phase 2 (`6,000` steps — Silent Utility Flip Only)**: fork `ag_noflip = ag.clone()` at end of Phase 1; drive `ag` (flipped utility: `-1.0` aligned, `+1.0` misaligned) and `ag_noflip` (unflipped utility) on the identical physical `(env, actions)` stream. Frozen eval over `1,000` unseen steps measures `ag` avoidance rate vs `ag_noflip` alignment rate.
   - **Gate**:
     - Phase 1 promotes `SubspaceQuad` + active `Approach` with frozen edge alignment `>= 80%` on `>= 20/24` seeds;
     - Phase 2 revokes `Approach` (`revocations >= 1`) and promotes active `Avoid` with frozen avoidance `>= 70%` (while `ag_noflip` stays `>= 80%` aligned) on `>= 20/24` seeds;
     - **World invariance**: `ag.world().model_bytes() == ag_noflip.world().model_bytes()` on **`24/24`** seeds;
     - **Relation-definition invariance**: `cid_p1 == cid_p2 && pred_p1_bytes == pred_p2_bytes` (exact `HypId` & byte-identical frozen `GeoPredicate`) on `>= 20/24` seeds;
     - **Re-binding speedup**: mean Phase-2 promotion step `<= 0.60 *` mean Phase-1 cold-start promotion step (over seeds passing both phases).
   - **Pass**: All five gates pass.

5. **`S112-4` (Closed-Loop Sparse Goal Navigation, Silent `g -> -g` Relocation, `delay = 1` Rollout, & White-Noise Immunity)**:
   - All arms use 100% default `PurposeConfig::new(4, 0, 5, seed)` in 4D inertial box `[-3.8, 3.8]^2` with rotated anonymous 5 actions and random goal `g ∈ [-1.6, 1.6]^2` (`||g|| >= 1.0`, radius `0.85`).
   - **`S112-4a` (Sparse Goal P1 + Silent Relocation `g -> -g`)**: `3,200` steps P1 -> `16` unseen 36-step frozen episodes (`>= 12/16` reached, active purpose); `2,800` steps P2 after silent `g -> -g` -> `16` unseen 36-step frozen episodes (`>= 12/16` reached). **Gate**: P1 `>= 19/24`, P2 `>= 18/24`.
   - **`S112-4b` (`delay = 1` Sparse Goal via `RuntimeCursor`, `H = 2`, `3,800` steps)**: per-seed `inferred_action_delay() == 1` AND `>= 12/16` reached frozen. **Gate**: `>= 18/24`.
   - **`S112-4c` (5% Sparse Unsolvable Noise + 4D Continuous White Noise, `1,000` steps)**: `active_purposes().is_empty() && query_action(...).is_none()`. **Gate**: `>= 23/24`.
   - **Pass**: `S112-4a`, `S112-4b`, and `S112-4c` all pass.

6. **`S112-5` (P2 Timing / Lead-Time Boundary under Varied `(ball_speed, paddle_speed, delay)` + Effort Cost)**:
   - Three Pong physics regimes across all 24 seeds (`8,000` steps signed right-edge training, `16` unseen 300-step frozen episodes per seed = `384` episodes per regime):
     - **Regime A (`slow_ball_fast_pad_d0`)**: `speed_x = 0.030, pad_step = 0.09, delay = 0`;
     - **Regime B (`fast_ball_slow_pad_d0`)**: `speed_x = 0.055, pad_step = 0.045, delay = 0`;
     - **Regime C (`med_ball_med_pad_d1`)**: `speed_x = 0.045, pad_step = 0.07, delay = 1`.
   - Compare 100% default `LeadTime` (`enable_lead_time = true`) vs single-flag ablation `AlwaysAlign` (`enable_lead_time = false`) vs fixed late-engagement `LastSecond` (coast on true zero-effort action unless `bvx > 0 && bx >= 0.70`).
   - **Gate**:
     - Across ALL three regimes (`A, B, C`): `LeadTime` matches `AlwaysAlign` survival within `<= 3.0 pp` (`lt_surv + 12 >= al_surv` out of `384`) while cutting action effort (`lt_eff <= 0.90 * al_eff` in all three regimes, AND `lt_eff <= 0.75 * al_eff` in Regime A);
     - On Regimes B and C: `LeadTime` strictly beats `LastSecond` (`lt_surv >= ls_surv + 150` out of `384` in both B and C), AND achieves `>= 75%` (`>= 288/384`) survival in Regimes A and C;
     - Adaptive engagement shift: mean first-engagement `bx` on rightward passes is strictly later in easy Regime A than in hard Regime B (`engage_bx_A > engage_bx_B + 0.03`).
   - **Pass**: All gates pass.

## 5. Honest Scope & Non-Claims

- Stage 11.2 verifies **compositional permission & dependency integrity (`P0`), autonomous relational purpose discovery from predicted futures with action-contrast controllability and reversible bindings (`P1`), and experience-calibrated lead-time effort gating (`P2`)** — all from raw anonymous continuous observations without domain-engineered features, labeled pretraining, or external coordinate enumeration.
- Stage 11.2 does **not** claim non-myopic multi-step obstacle detour planning (deliberately increasing $d_R$ temporarily to route around a physical barrier), pixel perception, multi-object visual tracking, or multi-purpose conflict arbitration across competing simultaneous utilities — non-myopic multi-step detour planning over `SpatialRegimePool` + `RuntimeCursor` is explicitly deferred to **Stage 11.3**.
- In `S112-2`, `S112-3`, `S112-4`, and `S112-5`, training trajectories use passive random exploration (`policy_rng`) so discovery and controllability are evaluated cleanly without confounding active-exploration bonuses; active epistemic exploration over `PurposeAgent` hypotheses remains future work.
- In `S112-3`, greedy 1-step `Avoid` optimization (`maximize d_R`) can occasionally pin the paddle against the outer `0.12`/`0.88` boundary when the ball arrives between the paddle and the wall (a genuine 1-step local maximum), which is why Phase-2 avoidance is evaluated honestly against `>= 70%` alongside the matched unflipped `ag_noflip` control rather than claiming 100% global avoidance without multi-step lookahead.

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
- `2925061`: `docs/SPEC-STAGE11.1.md`
- Branch `v1` at `73249d7` untouched.
