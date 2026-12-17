# ISLA v2 Stage 10 Specification (Pre-Registered & Frozen Before Confirmatory Runs)

## 1. Research Question

Stages 7–9.1 established a unified first-order online learning substrate (`RelationAgent`) whose hypotheses carry explicit identities, prospective validation (`Propose != Validate`), permission tiers (`Perm::{Think, Predict, Act}`), localized surprise-driven revocation, and finite compute budgets (`VerificationBudget`). Yet up to Stage 9.1, every **learning strategy** decision — in particular whether finite `Think`-budget nomination prioritizes `dormant` library reuse (`ReuseFirst`) or fresh exploratory families (`ExploreFirst`) — remained hardcoded by the researcher.

Stage 10 asks a single falsifiable question about **second-order metacognition without a bespoke meta-learning algorithm**:

> Can ISLA treat its own cognitive learning dynamics as another learnable process in the world — using **the exact same first-order `RelationAgent` substrate** (zero handcrafted `if high_error { reuse() }` expert rules, zero separate meta-RL algorithm, zero external task/regime cues) — to learn $P(\text{future learning outcome} \mid \text{internal cognitive state},\, \text{ThinkPolicy})$ over one internal `Think`-budget choice (`ThinkPolicy::ReuseFirst` vs `ThinkPolicy::ExploreFirst`) and pass three progressive tiers?

1. **Tier 1 — Self-Prediction (`S10-1`)**: Before executing an internal policy, predict which `ThinkPolicy` succeeds strictly from observable internal cognitive statistics (`InternalStateFeatures`, zero oracle labels and zero external regime cues) — both from purely internal `dormant_trigger_rate` (`S10-1a`, via paired counterfactual forks) and from purely internal `obs_shift_norm` (`S10-1b`, via single-trajectory online self-error with zero forks) — while refusing to invent spurious context-dependent meta-concepts on unpredictable meta-noise (`S10-1c`).
2. **Tier 2 — Cold-Start Net-Positive Self-Regulation (`S10-2`)**: Starting from a completely blank `MetaRegulator` (`decisions == 0`, zero pretraining, zero forks), regulate `ThinkPolicy` strictly on a **single live online trajectory** (learning solely from internal `live_err_norm`, never from held-out test MSE) and beat **all three fixed baselines** (`Always-ReuseFirst`, `Always-ExploreFirst`, `Fixed-50/50`) on **both** cumulative solve rate (`0..560` and late `400..560`) and net compute per solved task `(fo_evals + meta_evals) / solved` — charging 100% of second-order candidate evaluations from tick 0.
3. **Tier 3 — Autonomous Self-Revision (`S10-3`)**: When the environment's meta-law inverts mid-stream so that previously reuse-favorable internal conditions now cause negative transfer (and previously novel conditions now admit dormant scale extrapolation), the second-order `RelationAgent` must autonomously detect contradiction through its own `SurpriseMonitor` (`meta_revocations >= 1`) and re-learn the inverted `ThinkPolicy` strictly from single-trajectory online self-error (zero manual reset, zero meta-oracle).

Stage 10 adds **no bespoke meta-learning algorithm, no handcrafted metacognitive rules, no backpropagation, and zero bypass of first-order `PrequentialTest`**. `ThinkPolicy` controls **only** `Think`-budget shadow-pool ordering in `LatchBank::nominate` and has zero authority to grant first-order `Predict` or `Act` permissions. Historical frozen modules (Stages 1–6) and all prior frozen specs (Stages 1–9.1) remain byte-identical.

## 2. Core Mechanisms & Invariants

1. **Internal Choice Interface (`ThinkPolicy`) & Epistemic Boundary** (`crates/isla-core/src/relation/telemetry.rs`, `latch.rs`, `mod.rs`):
   - `ThinkPolicy::{ReuseFirst, ExploreFirst}` (default `ReuseFirst`, preserving exact backward compatibility with Stages 7–9.1) controls only whether `LatchBank::nominate` orders `dormant` library plans (`priority_plans`) ahead of or behind fresh exploratory candidate queues.
   - Every nominated first-order shadow still starts at `n = 0` (`Perm::Think`) and must pass the exact same prospective `PrequentialTest` and dependency-closure checks before acquiring `Predict` or `Act`.
   - `RelationAgent::reseed_nom_rng(seed)` reseeds the internal shadow-nomination PRNG so independent task forks launched from a shared checkpoint do not share one frozen shuffle.

2. **Strictly Observable Internal Cognitive State (`InternalStateFeatures`)** (`crates/isla-core/src/relation/telemetry.rs`, `use_site.rs`, `mod.rs`):
   - `RelationAgent::internal_state_features()` extracts 5 continuous and 2 discrete task-agnostic internal signals with zero oracle/world labels:
     - `dormant_fill`: `dormant_latches / MAX_DORMANT_LATCHES` in `[0, 1]`;
     - `active_fill`: `active_latches / MAX_LATCHES` in `[0, 1]`;
     - `live_err_norm`: scale-normalized live prequential error (`recent_cont_mse / scale_var / 4` clamped to `[0, 1]`, or `4 * active_brier`);
     - `dormant_trigger_rate`: unlabeled runtime EMA (`alpha = 0.08`) of steps where at least one `dormant` spec trigger matched the incoming discrete observation;
     - `obs_shift_norm`: unlabeled runtime EMA (`alpha = 0.08`) of standardized L1/L2 input shift relative to `OnlineZNorm` in `[0, 1]`;
     - `has_dormant`, `recent_revoke` (local revocation within the last 64 ticks).
   - Runtime self-monitors live strictly inside `RelationRuntime` (updated on `observe`, `step_action`, `step_frozen`, and `select_action_frozen`, reset by `reset_runtime` / `reset_self_monitors`), preserving byte-exact `model_bytes()` invariance across frozen monitoring and byte-exact `save_bytes()` invariance across `&self` `query`/`query_action`.

3. **Self-Referential Second-Order Regulator (`MetaRegulator`)** (`crates/isla-core/src/relation/budget.rs`):
   - Wraps a standard binary action-conditioned `RelationAgent` (`enable_latch = false`, `enable_geo_predicates = cont_dim > 0`, `num_actions = 2`) with zero custom learning rules:
     - `query_policy(&self, cont, disc)` / `select_policy_frozen(&mut self, cont, disc)`: read-only and parameter-invariant policy queries returning `None` (`Unknown`) without validated `Perm::Act` evidence;
     - `step_policy(&mut self, cont, disc, eps_pct, rng)`: epsilon-greedy exploration falling back to uniform random when `Unknown`;
     - `observe_outcome(&mut self, cont, disc, executed, success, fo_evals, learn)`: single-trajectory online update on the actually executed `ThinkPolicy`, accounting `fo_evals`;
     - `observe_paired_fork(&mut self, cont, disc, reuse_loss, explore_loss, fork_evals, min_rel_margin, learn)`: paired counterfactual fork update crediting neither arm (`None`) when relative loss gap `< min_rel_margin`, alternating `(ReuseFirst, ExploreFirst)` observation order every 16 decisions to avoid tick-parity aliasing with `ConceptLibrary`'s `tick % 32` proposal cadence, and accounting `fork_evals` honestly;
     - `meta_evals()`, `fo_evals()`, `fork_evals()`, `total_evals()`, `meta_revocations()`, `meta_concepts()`, `meta_modes()`, `model_bytes()`.

4. **First-Order `Perm::Predict` vs `Perm::Act` Non-Starvation Fix** (`crates/isla-core/src/relation/mod.rs`):
   - In `RelationAgent::observe_bin`, passes `concept_active_loss` (already computed for `step_dormant_reverify`: `main_loss` when an active concept exists, `base_loss` when `active_concept().is_none()`) to `ConceptLibrary::observe_for_mode` so a `Perm::Predict`-only `ContAffineCell` cannot lower `main_loss` and starve a `Perm::Act`-capable `GeoPredicate` from promotion.

## 3. Seed Disjointness & Pre-Registration Protocol

- **Dev / unit tests / `verify` #14**: **`8900..=8999`** (disjoint from Stage 9.1 `9000..=9099`, Stage 9 `9100..=9199`, and all prior dev ranges `9200..=9999`).
- **Confirmatory suite (`stage10.rs`)**: 24 strictly unseen seeds **`29700..=29723`** (disjoint from Stage 9 `29500..=29523`, Stage 9.1 `29600..=29623`, diagnostic probe `29800..=29823`, and all prior ranges `20100..=29399`).
- **Freeze boundary**: `crates/isla-core/`, `crates/isla-lab/src/verify.rs`, and `docs/SPEC-STAGE10.md` are frozen in Commit 1 before `crates/isla-lab/src/stage10.rs` is written or executed. Confirmatory results are recorded verbatim in Commit 2 without post-hoc edits to frozen core, spec, or thresholds.

## 4. Confirmatory Benchmarks & Pass Criteria (24 Unseen Seeds `29700..=29723`)

All confirmatory tasks use real first-order `RelationAgent` delayed-memory adaptation windows (7 triggers per episode so `Accumulate` has $R^2 = 1/7 < \text{REL\_GAIN}$, full Stage 9.1 recurrent + `PrevState` + compound `Think` + dormant-constructive features enabled at deployment, strictly internal `InternalStateFeatures::as_cont_vec()` input to `MetaRegulator`, and zero external regime cues).

1. **`verify` Check #14 (`stage10_metacognition`)**:
   - First-order white-noise epistemic boundary under both `ReuseFirst` and `ExploreFirst` (`0` latch/concept promotions); `MetaRegulator` read-only `query_policy`, `query_policy == select_policy_frozen`, `model_bytes()` invariance, `learn=false` non-mutation, and byte-exact `save_bytes`/`load_bytes` continuation; unpredictable meta-noise silence (50/50 noise `0` concepts/`0` flips, all-fail noise `100% Unknown`); paired-fork tie neutrality & `fork_evals` accounting; `step_frozen` self-monitor purity with invariant `model_bytes()`.
   - **Pass**: `PASS` (all 14 checks pass).

2. **`S10-1` (Second-Order Self-Prediction & Meta-Noise Immunity)**:
   - **`S10-1a` (Pure Internal `dormant_trigger_rate`, Paired Counterfactual Forks)**: 2-discrete-bit base with `8` dormant nodes strictly on `d0=1` (`dormant_trigger_rate ~ 0.45` on `[1,0]` vs `0.00` on `[0,1]`). `340` paired counterfactual forks (`win = 64, budget = 22`, `min_rel_margin = 0.20`), evaluated on `20` held-out frozen self-prediction queries before executing the policy:
     - Pass per seed: `pred_acc >= 18/20 (0.90)` AND `meta_concepts() >= 1`.
     - **Gate**: `>= 20/24` seeds pass (with `fork_evals` reported verbatim).
   - **`S10-1b` (Pure Internal `obs_shift_norm`, Single-Trajectory Zero-Fork)**: Populated `12`-dormant base trained on `U[-2, 2]` (`in-dist` `obs_shift_norm ~ 0.22` -> dormant `c0..c3` ReuseTask; `shift` `U[-14, 14]` `obs_shift_norm ~ 0.74` -> novel `c4` NovelTask; `win = 60, budget = 32`). Evaluated after the `560`-window cold-start single-trajectory run of `S10-2` on `30` paired frozen `(in-dist, shift)` counterfactual queries (`60` predictions):
     - Pass per seed: `pred_acc >= 54/60 (0.90)` AND `counterfactual_flips >= 27/30 (0.90)` AND `meta_concepts() >= 1`.
     - **Gate**: `>= 22/24` seeds pass.
   - **`S10-1c` (Unpredictable Meta-Noise Negative Controls)**:
     - *50/50 random meta-noise* (`360` single-trajectory windows `> 2 * MIN_PROPOSE_BUF`, identical `in-dist`/`shift` internal feature distribution but independent coin flip for Reuse vs Novel): `meta_concepts() == 0 && meta_modes() == 1 && counterfactual_flips == 0` on `>= 22/24` seeds (constant unconditional `base_outcomes` `wn_known` rate reported verbatim for transparency).
     - *All-fail zero-signal meta-noise* (`160` windows at insufficient `budget = 4`, `0%` solve under both policies): `meta_concepts() == 0 && query_policy == None` (`0/20` answered) on `24/24` seeds.
   - **Pass**: `S10-1a`, `S10-1b`, and both `S10-1c` controls pass.

3. **`S10-2` (Cold-Start Single-Trajectory Net-Compute Self-Regulation)**:
   - Starting from a blank `MetaRegulator` (`decisions == 0`, zero pretraining, zero forks), runs `560` online single-trajectory tasks (`eps = 10%`), where the live first-order agent passively monitors `16` unlabeled trigger/idle steps (`step_frozen`) before `MetaRegulator` selects `ThinkPolicy`, and `MetaRegulator` learns **solely** from internal `live_err_norm < 0.04` (never held-out MSE). Paired on identical task streams against `Always-ReuseFirst`, `Always-ExploreFirst`, and `Fixed-50/50`.
   - Honest compute accounting charges **100%** of cumulative `meta.meta_evals()` from tick 0:
     - `cps_meta_all = (ev_meta_fo_all + meta.meta_evals()) / s_meta_all` vs `best_cps_all = min(cps_reuse, cps_expl, cps_rand)`;
     - `cps_meta_late = (ev_meta_fo_late + meta.meta_evals()) / s_meta_late` vs `best_cps_late` on windows `400..560` (`160` live online tasks).
   - Pass per seed:
     - `s_meta_all >= best_fixed_all + 25` AND `cps_meta_all < 0.90 * best_cps_all`;
     - `s_meta_late >= best_fixed_late + 20` AND `cps_meta_late < 0.80 * best_cps_late`.
   - **Pass**: `>= 21/24` seeds pass.

4. **`S10-3` (Autonomous Self-Revision on Mid-Stream Meta-Law Inversion)**:
   - Continuing directly from the Phase-1 `MetaRegulator` (keeping a frozen `frozen_old` snapshot for counterfactual comparison), the meta-law inverts for `320` live single-trajectory windows (`eps = 15%`): `in-dist` (`[-2, 2]`) now requires novel `c4` (`ReuseFirst` causes negative transfer!) while `shift` (`[-14, 14]`) now requires dormant `c0..c3` (positive dormant scale extrapolation!). No manual reset, no external signal, strictly single-trajectory online self-error (`live_err_norm < 0.04`).
   - Evaluated on `30` paired frozen `(in-dist, shift)` queries (`60` predictions) against the inverted truth:
     - Pass per seed: `meta_revocations_delta >= 1` AND `revised_acc >= 52/60 (0.867)` AND `frozen_old_acc <= 8/60 (0.133)`.
   - **Pass**: `>= 21/24` seeds pass.

## 5. Honest Scope & Non-Claims

- Stage 10 validates second-order self-prediction, cold-start net-positive self-regulation, and autonomous self-revision over **one** binary internal `Think`-budget choice (`ReuseFirst` vs `ExploreFirst`). It does **not** claim general meta-learning over arbitrary hyperparameter spaces, automatic discovery of new internal feature extractors, or multi-level recursive metacognition ($3^\text{rd}$ order and above).
- On 50/50 unpredictable meta-noise (`S10-1c`), `RelationAgent::best_direct_action`'s fixed `p >= 0.55` fast-EMA threshold can occasionally emit a constant unconditional default action despite zero meta-concepts and zero context flips; `S10-1c` reports this rate verbatim alongside the all-fail `100% Unknown` control.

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
- Branch `v1` at `73249d7` untouched.
