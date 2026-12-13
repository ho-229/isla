# ISLA v2 Stage 4 (Round 1: P0 + P1) Specification and Pre-Registration

> **Scope**: Built directly on top of frozen Stage 1–3 (`941425a`). `gate.rs`, `abstractor.rs`, and `lib.rs` remain **untouched**. Stage 4 Round 1 addresses the two highest-priority architectural findings from external multi-seed auditing—keeping total `isla-core` production code `< 2,200` `rustfmt --edition 2024` lines:
>
> 1. **P0 — Concept Slot Identity, Transitive Invalidation & OpCall Empty-Slot Quota**: eliminate cross-concept evidence contamination in shadows and residual buffers when `ConceptPool` rotates a slot, and stop `OpCall` from consuming empty slots beyond its initial quota `cap`.
> 2. **P1 — Stable-Reference Functional Self (`PriorSnapshot`) & True Mid-Reversal Preservation**: resolve the *moving-target paradox* (where fast world adaptation strips `self_err` of high-confidence error signals before it can localize a partial reversal) by archiving at most **one** bounded immutable reference snapshot of a mature rule, pinning its feature dependencies, auditing it with a fresh `self_err`, gating unaffected vs. contradicted contexts in closed-loop prediction, and cleanly retiring the snapshot once overtaken or globally invalidated.

---

## 1. Stage 4 Architectural Mechanisms

1. **P0: Feature Epochs, Transitive Invalidation & Joint Valid Windows (`expr.rs`, `learner.rs`, `control.rs`)**:
   - **OpCall empty-slot cap**: `ConceptPool::pick_slot(tick, want_op, allow_empty)` sets `allow_empty = n_op < cap` for `OpCall` slots. Once `OpCall` reaches `cap`, it may only rotate aged (`tick - ts >= 80`) unpinned `OpCall` slots—never taking empty slots reserved for boolean/recursive compositions.
   - **Transitive invalidation**: whenever `ConceptPool::place` writes slot `target`, `rotate` returns **all** affected feature indices (`base + j` for every `j` such that `reaches(base, j, target, 3)`, covering both `target` itself and every direct/indirect dependent `Xor`/`And` slot).
   - **Strict version boundary (`row_tick >= feat_epoch[f]`)**: `HypothesisLearner` increments an internal `tick` on each learning observation and stores `(tick, xs, residual)` in `leaf.recent`. Calling `invalidate_features(feats)` immediately:
     1. Purges every unpromoted `ShadowCandidate` referencing any `f in feats` across all leaves;
     2. Sets `feat_epoch[f] = meta.tick + 1`, strictly excluding the sample observed on the same tick prior to rotation;
     3. Restricts `nominate()` so single-feature gain for `f` uses strictly `row_tick >= feat_epoch[f]` (`n_f >= 12`) and depth-2 pair gain for `(f1, f2)` uses strictly the **jointly valid window** `row_tick >= max(feat_epoch[f1], feat_epoch[f2])` (`n_12 >= 12`), recomputing sample count, residual mean, and variance over that joint window.
   - **Full broadcast**: `CausalAgent` and `FeaturePool` drivers broadcast invalidated feature indices to `world`, `self_err`, and all `effect_learners`.

2. **P1: Bounded Immutable `PriorSnapshot` & Separated Knowledge / Credibility / Authority (`learner.rs`)**:
   - `MetacognitiveLearner` holds at most **one** bounded immutable snapshot `prior: Option<PriorSnapshot>` (`model`, `age`, `world_err_ema`, `prior_err_ema`):
     - **Archive trigger**: when `prior.is_none()`, `world.is_mature()` (`active_splits >= 1`, root gate `authority >= 0.50` and `brier_ema <= 0.15`), and a high-confidence error (`pre_conf >= 0.65 && |pre_pred - y| >= 0.45`) arrives, archive `world.clone()` **before** `world` updates on the contradicting observation, and reset `self_err` fresh (preventing stale pre-archive zeros from diluting `self_err`'s residual buffer).
     - **Dependency protection**: `MetacognitiveLearner::used_features()` includes `prior.model.used_features()`, so `ConceptPool` transitively pins `prior`'s concept dependencies for its lifetime and releases them upon retirement. (Defensively, if any feature used by `prior` is ever invalidated externally, `prior` is retired immediately.)
     - **Stable self-audit**: while `prior.is_some()`, `self_err` predicts `P(high_conf_error(prior) | xs)`, while `world` learns freely unshielded so it can discover the new regime without losing supervision.
     - **Context-gated prediction & authority**:
       - When `self_err` has isolated a split (`self_err.active_splits() >= 1`):
         - **Verified-safe region** (`p_err < 0.25 && support >= 0.50`): if `world` is still rebuilding (`cw < cp - 0.10` or `cw < 0.60`), seamlessly serve `prior`'s `(pp, cp, suspended = false)`—preserving unaffected-context action proposals even while `world` merges and rebuilds!
         - **Verified-broken region** (`p_err >= 0.35 && support >= 0.50`): suspend `prior` (`suspended = true`) unless `world` has already converged to a confident alternative diverging from `prior` (`world.active_splits() >= 1 && cw >= 0.55 && |pw - pp| >= 0.35`).
       - When `prior.is_none()`, behavior matches Stage 1–3 (`world` + `self_err` suspension).
     - **Clean retirement**: retire `prior` (and reset `self_err`) when either:
       1. `world` overtakes `prior` (`age >= 48`, `world.is_mature()`, and `world_err_ema <= prior_err_ema - 0.04` or `(world_err_ema < 0.14 && world_err_ema <= prior_err_ema + 0.02)`), OR
       2. `prior` fails globally with no local split found (`age >= 80 && self_err.active_splits() == 0 && prior_err_ema >= 0.30`).

---

## 2. Hard Invariants & Protocol Alignments

- **Untouched modules**: `gate.rs`, `abstractor.rs`, `lib.rs` remain untouched.
- **Footprint & quality budget**: total `isla-core` production LOC (`lib + gate + expr + learner + control + abstractor`) strictly `< 2,200` `rustfmt --edition 2024` lines; zero `HashSet`/`VecDeque`; zero domain-specific identifiers in `isla-core`; `deslop-please --lang rust` = `ok`; `RUSTFLAGS="-D warnings"`.
- **Read-only & checkpoint parity**: `isla-lab verify` additionally tests P0 transitive invalidation & shadow purge, and P1 active-`prior` read-only `predict` + mid-run `save_bytes`/`load_bytes` byte-exact continuation.
- **Stage 3 protocol alignment**: `sample_pair` strictly enforces `a <= 60` (`b in 2..=12`) in training and `a in 70..=500` (`b in 13..=35`) in frozen unseen evaluation; `T6` and `T8a` explicitly report action proposal coverage (`prop_rate`).

---

## 3. Stage 4 Confirmatory Suite (`S4a..S4c`) & Boundary Probe (`D6`)

**Seed Disjointness**:
- Dev / unit tests: `9900..=9999`
- Stages 1–3 suites & probes: `20100..=20611`
- External audit batches (kept untouched): `20700..=20859`
- **Stage 4 confirmatory (`S4a`, `S4b`, `S4c`)**: 12 unseen seeds `20900..=20911`
- **Stage 4 non-gating boundary probe (`D6`)**: 12 unseen seeds `21000..=21011`

| ID | Task | Frozen Acceptance Criteria (12 unseen seeds `20900..=20911`) |
|---|---|---|
| `S4a` | **P0 Identity Consistency & 24 Non-Constant Distinct Distractor Stress Test** (12 distinct binary ops whose 24 ordered bindings `(op, a0, a1)` are **all non-constant and pairwise distinct** on the `2..=60` training support; tests both `S4a-transfer` with 1 useful op shuffled among the 12 distractors on unseen `70..=500`, and `S4a-parity` with 12 distractors only on 3-bit raw parity) | `>= 10/12` seeds pass `S4a-transfer` (`unseen >= 0.92`) AND `>= 10/12` seeds pass `S4a-parity` (`tail_acc >= 0.85`), with zero shadow contamination and full transitive invalidation |
| `S4b` | **P1 True Mid-Reversal Preservation Trajectory on `T7`** (exact 3-phase `T7` protocol on unseen seeds `20900..=20911`, probing frozen unaffected `ctx == 0` **every 20 training steps** during Phase 2 `t = 20, 40, ..., 1400`, recording expected accuracy, action proposal coverage `prop_rate`, and whether `self_err` triggered suspension on `ctx == 1`) | `>= 10/12` seeds: end-of-phase unseen `70..=500` pass (`p1 >= 0.95, p2_c0 >= 0.90, p2_c1 >= 0.90, p3 >= 0.95`), `self_err` triggered suspension on `ctx == 1`, post-isolation (`t = 60..=1400`) `ctx == 0` mean expected accuracy `>= 0.95`, minimum accuracy `>= 0.85`, and minimum action proposal coverage `>= 0.85` (ticks `20` and `40` reported transparently) |
| `S4c` | **P1 Clean Snapshot Retirement on Global Flip & Local Recovery Merge** (verifies `prior` retires cleanly without permanent retention under both global flip and local reversal + Phase 3 recovery on unseen seeds `20900..=20911`) | `>= 10/12` seeds: global flip reaches `>= 0.95` with `prior_active == false`; local reversal + recovery reaches `>= 0.95`, `prior_active == false`, and `active_splits <= 1` |

### Stage 4 Boundary Probe (`D6`, Non-Gating, Seeds `21000..=21011`)

- **`D6` (Mid-Reversal Trajectory Preservation under 10% Stochastic Reward Noise)**: runs the exact `S4b` every-20-tick trajectory probe with `10%` i.i.d. reward flip noise during all training phases (frozen tests noiseless on unseen `70..=500`), transparently reporting endpoint pass rate, `self_err` suspension rate, and `ctx == 0` trajectory accuracy & action proposal coverage.

---

## 4. Stop Conditions and Rollback Rules

- If Stage 4 Round 1 breaks any existing Stage 1–3 gate (`verify`, `T1..T9`), modifies `gate.rs`/`abstractor.rs`/`lib.rs`, or exceeds `2,200` total `isla-core` production lines, stop and simplify.
- Failing gates on `20900..=20911` or partial results on `D6` (`21000..=21011`) are reported honestly without post-hoc threshold tuning.
