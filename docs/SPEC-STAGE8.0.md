# ISLA v2 Stage 8.0 Specification (Pre-Registered & Frozen Before Confirmatory Runs)

## 1. Research Question

Can a finite-resource, backpropagation-free online learner maintain **multiple coexisting, version-immutable relational concepts** with **per-use-site authorization and localized revocation**, such that:

1. Protecting mature knowledge no longer causes catastrophic negative transfer when the active continuous feature channel changes ($x_0 \to x_1$), while preserving old knowledge for fast library re-activation upon return ($x_1 \to x_0$) and preserving short-curriculum knowledge across hidden-mode introduction (`600 ep M4b -> 1400 ep M4c`);
2. Independent contexts can bind distinct coexisting concepts simultaneously without interference;
3. A mature concept can evolve into a derived child version (`v1 -> v2`, `parent = Some(v1.id)`) at an affected use-site while `v1` remains completely intact and uncorrupted at unaffected use-sites;
4. Stored library concepts accelerate subsequent tasks under 10 orthogonal distractor concepts without causing negative transfer on brand-new tasks or false activations on white noise.

Stage 8.0 adds **no new mathematical primitives** (still only `Halfspace`, `DiagBall`/`IsoBall`, `LatchSpec`, `RlsAffine`, and `ModeGraph`). It specifically decouples *structural single-slot bottlenecks* from true second-order meta-cognition (deferred to Stage 9) and continuous-conditioned representation discovery (deferred to Stage 8.1).

## 2. Core Architectural Mechanisms & Invariants

1. **Semantic Stability Invariant (`TransKey`)** (`crates/isla-core/src/relation/mode_graph.rs`):
   - `ModeRule` replaces positional integer feature indices with typed `TransKey::{Disc(u8), PrevAct(u8), Concept(HypId)}`.
   - Adding, evolving, importing, or evicting concepts can never shift or silently alias existing discrete or action transition indices.
2. **Structural-Change Consistency** (`crates/isla-core/src/relation/mod.rs`):
   - Both mode expansion (`finalize_mode_shadows`) and quotient contraction (`try_minimize_quotient`) flush `init_probes`, `latch_shadows`, `mode_shadows`, and per-mode concept proposal rings, eliminating out-of-bounds shrink cursors (seed `27604` regression) and mismatched zombie shadows.
3. **Version-Immutable Multi-Concept Library (`ConceptLibrary`)** (`crates/isla-core/src/relation/concept.rs`):
   - Stores up to `MAX_CONCEPTS = 16` coexisting `GeoPredicate` entries with explicit `(id, family_id, version, parent)` lineage.
   - Mature concepts freeze (`(post_promote_updates >= 60 && brier_ema < 0.055) || (post_promote_updates >= 180 && brier_ema < 0.08)` when `allow_concept_freeze = true`) and are never mutated in-place.
   - Freezing a concept's definition does **not** block proposing coexisting concepts or derived children (`v + 1`) whenever a use-site has elevated residual loss (`active_brier > 0.08`) or no active concept.
   - Contract-matched shadow evaluation: in action-control mode (`source_action.is_some()`), `ConceptShadow` evaluates `vs_base` and `vs_active` via its deployed 1-bit partition outcome table (preventing soft-sigmoid vs 1-bit apples-vs-oranges promotion on mixed contexts).
   - Derived child evolution (`v1 -> v2`) preserves the parent's subspace direction while analytically re-centering the threshold on the mode's past proposal ring strictly before prospective validation begins (`Propose != Validate`).
   - Proposal rings are isolated per `(mode, action)` and only accumulate when that mode requires a new/refined concept; LRU eviction only touches unprotected `Perm::Think` entries.
4. **Per-Use-Site Authority (`ConceptBinding`) & `Perm::Think` Reuse** (`crates/isla-core/src/relation/use_site.rs`):
   - Each `ModeSlot` maintains independent per-concept `(bit, action)` outcome tables, bounded-increment binary `SurpriseMonitor` (`observe_binary`), EMA post-warmup `recent_brier`, and resettable prospective `reverify` probes gated by a Bonferroni-adjusted studentized z-threshold `Z_CRIT + 0.35 * ln(n_concepts.max(1))`.
   - Revoking `(q, c)` demotes `c` to `Perm::Think` strictly at mode `q` (flushing `q`'s proposal rings and resetting `q`'s dormant `reverify` probes) without mutating `c` or affecting any other mode `q' != q`.
   - Dormant `Perm::Think` concepts remain readable inside candidate `ModeShadow` splits (`BinShadowSlot`, evaluated after an explicit 24-step warmup window so cold-started shadows are not distorted by initial mismatch against warm live slots).
   - Imported external concepts (`import_concepts`) strictly enter as frozen `Perm::Think` entries with zero pre-bound action authority.
5. **Concept-Aware Four-State Equivalence** (`classify_pair`):
   - Two modes bound to distinct authorized concepts are immediately `EquivState::Distinguishable` and cannot be merged.
   - Two modes sharing the same active concept (or neither) undergo the Stage 7.1 four-state classifier (`Unknown / Distinguishable / SharedTentative / VerifiedEquivalent`).
6. **Passive Multi-Horizon Telemetry (`LearningTelemetry`)** (`crates/isla-core/src/relation/telemetry.rs`):
   - Read-only accounting of `shadow_evals_{geo,mode,latch}`, `reverify_evals`, proposals, promotions, evolutions, local revocations, library reactivations, and multi-horizon post-action loss events (`[8, 32, 128, 512]`, incomplete horizons strictly `None` = `Unknown`).
   - Zero control authority in Stage 8.0; establishes the fixed-policy baseline for Stage 9.

## 3. Seed Disjointness & Pre-Registration Protocol

- **Dev / unit tests / `verify.rs`**: `9400..=9499` (disjoint from all prior dev ranges `9500..=9999`).
- **Confirmatory suite (`stage8_0.rs`)**: 24 strictly unseen seeds **`28000..=28023`** (disjoint from all prior confirmatory & external audit ranges `20100..=27959`).
- **Freeze boundary**: `crates/isla-core/`, `crates/isla-lab/src/verify.rs`, and `docs/SPEC-STAGE8.0.md` are frozen in Commit 1 before `crates/isla-lab/src/stage8_0.rs` is written or executed. Confirmatory results are reported verbatim in Commit 2 without post-hoc edits to frozen core or thresholds.

## 4. Confirmatory Benchmarks & Pass Criteria (24 Unseen Seeds `28000..=28023`)

1. **`verify` Check #9 (`stage8_0_coexistence`)**:
   - Graph-shrink flush of `init_probes` & `latch_shadows`, `TransKey` stability under concept import, zero pre-bound authority (`Perm::Think`) on imported concepts, multi-concept retention, and frozen `query_action == select_action_frozen` + `model_bytes()` parity.
   - **Pass**: `PASS` (all 9 checks pass).

2. **`S80-A` (Negative Transfer Recovery, Action Swap Without Rediscovery, and Fast Return Reuse)**:
   - 4D continuous input $x \in [-5, 5]^4$, 2 actions, no phase hints, no context bit.
   - Phase 1 (800 steps): $a^* = \mathbf{1}[x_0 > 0]$.
   - Branch 1 (cloned post-Phase-1, 400 steps): Action swap $a^* = \mathbf{1}[x_0 \le 0]$.
   - Branch 2: Phase 2 (1,600 steps): Channel shift $a^* = \mathbf{1}[x_1 > 0]$; Phase 3 (400 steps): Return $a^* = \mathbf{1}[x_0 > 0]$ paired against a cold-start agent on the identical 400-step stream.
   - Per-seed pass: frozen accuracy `>= 0.92` on Phase 1, Action Swap, Phase 2, and Phase 3; Action Swap adds `0` new concepts; Phase 3 triggers `library_reactivations >= 1`, uses strictly fewer `shadow_evals_geo` than cold start, and reaches 85% rolling accuracy in strictly fewer steps than cold start.
   - **Pass**: `>= 20/24` seeds pass.

3. **`S80-B` (Short-Curriculum `600 ep M4b -> 1400 ep M4c` Without Manual Locking + Paired Ablation)**:
   - 3D continuous, 3D discrete (randomized cue/toggle channel & polarity), 2 actions.
   - Phase 1: 600 episodes of `M4b` ($a^* = \mathbf{1}[x > c]$, 10–20 step delay).
   - Phase 2: 1,400 episodes of `M4c` ($a^* = \mathbf{1}[x > c] \oplus q$, no phase hint).
   - Paired ablation: identical seeds with `allow_concept_freeze = false`.
   - Per-seed pass (frozen): `q0_acc >= 0.90`, `q1_acc >= 0.90`, 5× out-of-range `[-25, 25]` `oo_acc >= 0.90`, `(x, c)` swap counterfactual flip `>= 0.85`, mode flip `>= 0.95`.
   - **Pass**: main `>= 19/24` AND `no_freeze <= 6/24`.

4. **`S80-C` (Multi-Relation Coexistence & Interleaved Context Selection)**:
   - 4D continuous, 3D discrete (1 randomized context bit + 2 random distractors), 2 actions: `ctx = 0` -> $a^* = \mathbf{1}[x_0 > 0]$, `ctx = 1` -> $a^* = \mathbf{1}[x_1 > 0]$.
   - **`S80-C1` (Gating)**: 700 steps `ctx = 0` followed by 1,500 steps 50/50 interleaved `ctx ∈ {0, 1}`. Frozen evaluation (200 steps): `ctx0_acc >= 0.92`, `ctx1_acc >= 0.92`, counterfactual `ctx`-flip changes action on disagreement samples (`(x_0 > 0) != (x_1 > 0)`) `>= 0.90`, and `concepts_stored >= 2`.
   - **`S80-C2-cold` (Honest Non-Gating Diagnostic)**: 2,600 steps 50/50 interleaved from step 0 without curriculum (reported verbatim; characterizes the diagonal-hyperplane conditional-invisibility boundary motivating Stage 8.1).
   - **Pass**: `S80-C1 >= 20/24`.

5. **`S80-D` (Version-Immutable Concept Evolution & Per-Use-Site Isolation)**:
   - 4D continuous, 3D discrete (1 randomized context bit + 2 random distractors), 2 actions:
     - Use-Site A (`ctx = 0`): $a^* = \mathbf{1}[x_0 > 0.0]$
     - Use-Site B (`ctx = 1`): $a^* = \mathbf{1}[x_0 > 2.5]$
   - Phase 1 (700 steps `ctx = 0`) -> Phase 2 (2,400 steps 50/50 interleaved `ctx ∈ {0, 1}`).
   - Per-seed pass (frozen): full-range `r0 >= 0.90` & `r1 >= 0.90`; critical disagreement strip `x_0 ∈ (0.4, 2.1)`: `strip0 >= 0.90` (proving `v1` uncorrupted at Use-Site A), `strip1 >= 0.90` (proving `v2` active at Use-Site B), paired counterfactual `ctx`-flip on strip `>= 0.90`; and `ConceptLibrary` contains explicit lineage `(v1, v2)` with `v2.parent == Some(v1.id)`, `v2.family_id == v1.family_id`, `v2.version == v1.version + 1`.
   - **Pass**: `>= 18/24` seeds pass.

6. **`S80-E` (Cross-Task Library Reuse Speedup & Anti-Negative-Transfer Under 10 Distractors)**:
   - 6D continuous input $x \in [-5, 5]^6$, 2 actions; donor agent learns $\phi_{\text{target}} = \mathbf{1}[x_0 - x_1 > 0]$ over 800 steps; 10 orthogonal frozen distractor concepts lie on dims `{2, 3}`.
   - **`S80-E1` (Positive Transfer Speedup)**: Fresh agent imports 10 distractors + $\phi_{\text{target}}$ (all `Perm::Think`) vs cold-start agent on 500 steps of polarity-flipped $a^* = \mathbf{1}[x_0 - x_1 \le 0]$. Per-seed pass: frozen `acc >= 0.92`, `steps_to_85 < cold_steps_to_85`, `library_reactivations >= 1`, and `shadow_evals_geo == 0` (also reporting honest total evals including `reverify_evals`).
   - **`S80-E2` (Anti-Negative-Transfer)**: Fresh agent imports 10 distractors vs cold-start agent on 1,200 steps of unrelated $a^* = \mathbf{1}[x_4 + x_5 > 0]$. Per-seed pass: frozen `acc >= 0.92` and mean `steps_to_85 <= 1.35 * cold_mean_steps_to_85`.
   - **`S80-E3` (White-Noise Guard)**: Fresh agent imports 10 distractors on 600 steps of fair-coin reward. Per-seed pass: `active_concept_of_mode(0) == None` and `library_reactivations == 0`.
   - **Pass**: `E1 >= 20/24`, `E2 >= 20/24` (plus mean ratio `<= 1.35x`), `E3 >= 23/24`.

## 5. Historical Frozen Files Unchanged

Prior frozen artifacts remain byte-identical to their freeze commits:
- `3fa34ca`: `crates/isla-core/src/{gate,expr,learner,control,abstractor}.rs`
- `691af51`: `crates/isla-lab/src/blind.rs`
- `2e828b9`: `crates/isla-core/src/state.rs`, `docs/SPEC-STAGE5.1.md`
- `e443f89`: `crates/isla-core/src/transducer/`, `crates/isla-core/src/tests.rs`, `docs/SPEC-STAGE6.md`
- `a9c2f94`: `docs/SPEC-STAGE7.md`
- `09fdb7e`: `docs/SPEC-STAGE7.1.md`
- Branch `v1` at `73249d7` untouched.
