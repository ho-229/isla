# ISLA v2 Stage 3 Specification and Pre-Registration

> **Scope**: Built directly on top of frozen Stage 1 (`docs/SPEC.md`) and frozen Stage 2 (`docs/SPEC-STAGE2.md`). `gate.rs`, `learner.rs`, and `abstractor.rs` remain **untouched**. Stage 3 unifies Stage 2's `OpLibrary` with Stage 1's `ConceptPool` / `FeaturePool` (`expr.rs`) and `CausalAgent` (`control.rs`)—keeping total `isla-core` production code `< 2,050` `rustfmt --edition 2024` lines—to test **knowledge-driven learning transfer, selective local adaptation, recursive concept composition, and negative-transfer immunity**:
>
> **Can predicates invented online in Stage 2 (`OpLibrary`) become first-class features inside Stage 1's probabilistic hypothesis learner and causal control loop—autonomously discovering argument bindings, composing recursively with anonymous context bits and other learned ops, driving derived-concept subgoal planning, adapting locally without erasing unaffected contexts, and resisting large polluted libraries?**

---

## 1. Stage 3 Architectural Pillars & Explicit Priors

1. **Declared Sensory Interface Prior (Honest Boundary)**:
   - Observations provide anonymous binary channels `obs: &[u8]` (`raw_dim`) and optional anonymous numeric channels `nums: &[u32]` (`num_dim`).
   - Grouping scalar values into anonymous `nums[0..num_dim]` is an explicit sensory prior (just like anonymous bit channels in Stage 1).
   - **What is NOT given as a prior**: the agent is never told which `OpLibrary` entry is useful vs. irrelevant, which `nums[i]` binds to which argument slot or argument order `(i, j)` vs. `(j, i)`, or which boolean combinations (`Xor` / `And`) of `OpCall` outputs and anonymous bits matter.
2. **Unified Acyclic `ConceptExpr` & Transitive Pinning (`expr.rs`)**:
   - `ConceptExpr` supports:
     - `Xor(usize, usize)` and `And(usize, usize)` over any raw bit index (`0..raw_dim`) **or** populated concept slot index (`base_dim + slot_i`), with a strict acyclic DAG check (`max_depth <= 3` fixed-point evaluation).
     - `OpCall { op_id, arity, a0, a1 }` invoking `OpLibrary[op_id]` on anonymous numeric slots `nums[a0]` (arity 1) or `(nums[a0], nums[a1])` (arity 2). VM timeout (`None`) maps strictly to `0` (never leaks false truth).
   - **Transitive Dependency Pinning**: whenever `HypothesisLearner` / `MetacognitiveLearner` uses a composite concept slot `C = Xor(A, B)` or `And(A, B)`, `ConceptPool::sync_pins` transitively pins both `C` and any underlying concept slot `A` or `B` it depends on; when `C` is pruned/merged, transitive pins release cleanly.
   - **Balanced Non-Starving Rotation**: when `OpLibrary` is non-empty and `num_dim > 0`, unpinned slots balance deterministic round-robin `OpCall` sweeping (guaranteeing every valid `(op_id, arg_tuple)` binding is visited even when total bindings exceed `max_concepts`) with recursive `Xor`/`And` composition over raw bits and populated concept slots (reserving raw-bit composition budget so irrelevant library ops cannot starve raw-bit discovery).
3. **Concept-Aware Closed-Loop Control & Derived-Concept Subgoals (`control.rs`)**:
   - `CausalAgent::with_concepts(state_dim, num_dim, num_actions, max_concepts, seed)` maintains `prev_nums` alongside `prev_state` so rewards and transitions are strictly credited to the executed `(prev_state, prev_nums, prev_action)` tuple (zero credit on `prev_action = None`).
   - Automatic Tier-1 concept sync/rotation driven by `used_features()`, `needs_concept_rotation()`, and stalled high-error cycles—with zero effect on predictions or actions until prospectively validated by Stage 1's `EvidenceGate`.
   - **Derived-Concept Subgoal Planning**: `query_action_with_nums` inspects missing preconditions across both raw state bits (`< state_dim`) and derived concept slots (`>= state_dim + num_actions`), re-evaluates derived concepts on predicted next states `nbin`, and verifies candidate 2-step plans through the existing Tier-3 `PlanGate`.

---

## 2. Hard Invariants

- **Stage 1 & Stage 2 invariants preserved verbatim**: `gate.rs`, `learner.rs`, `abstractor.rs` untouched; all Stage 1 (`verify`, `T1..T4a`, `D1..D3`) and Stage 2 (`T5a`, `T4b`, `T5b`, `T5c`, `T5d`, `D4`) checks continue passing identically.
- **Footprint & purity budget**: total `isla-core` production LOC (`lib + gate + expr + learner + control + abstractor`) strictly `< 2,050` `rustfmt --edition 2024` lines; zero `HashSet`/`VecDeque`; zero domain-specific identifiers in `isla-core`; `deslop-please --lang rust` = `ok`; `RUSTFLAGS="-D warnings"`.
- **Read-only query & checkpoint byte parity**: extended `isla-lab verify` verifies `CausalAgent::with_concepts` read-only `query_action_with_nums` immutability and mid-run `save_bytes`/`load_bytes` byte-exact continuation.
- **Strict train/test disjointness**: in `T6`, `T7`, `T8a`, `T9a`, training numeric pairs lie strictly in small ranges (`b in 2..=12`, `a <= 60`), while frozen extrapolation tests use strictly unseen larger integers (`b in 13..=35`, `a in 70..=500`, zero learning).

---

## 3. Stage 3 Confirmatory Suite (`T6..T9`) & Boundary Probe (`D5`)

**Seed Disjointness**:
- Dev / unit tests: `9900..=9999`
- Stage 1 confirmatory: `20100..=20111` (probes `D1..D3`: `20200..=20211`)
- Stage 2 confirmatory: `20300..=20311` (probe `D4`: `20400..=20411`)
- **Stage 3 confirmatory (`T6`, `T7`, `T8`, `T9`)**: 12 unseen seeds `20500..=20511`
- **Stage 3 non-gating boundary probe (`D5`)**: 12 unseen seeds `20600..=20611`

| ID | Task | Frozen Acceptance Criteria (12 unseen seeds `20500..=20511`) |
|---|---|---|
| `T6` | **Concept Transfer into Control (`OpLibrary -> CausalAgent`)** (Stage 2 first invents `Op 0` online on Task 0; transferred `OpLibrary` is given to `CausalAgent` facing anonymous `nums = [n0, n1, n2_distractor]`, 2 distractor bits, 2 actions, `r = 1` iff `a == Op0(n0, n1)`; paired baseline receives binary-encoded `(n0, n1)` with empty `OpLibrary`) | `>= 10/12` seeds: transferred agent reaches `>= 0.95` strictly frozen accuracy on unseen larger integers (`70..=500`), while empty-library binary-bit baseline remains near chance (`mean <= 0.60`) |
| `T7` | **Local Reversal, Context Preservation & Recovery** (`CausalAgent` with transferred `Op 0`, anonymous `nums = [n0, n1]`, anonymous context bit `ctx`, 2 distractor bits; Phase 1: normal `a == Op0(n0, n1)`; Phase 2: **reverse ONLY when `ctx == 1`**, `ctx == 0` unchanged; Phase 3: recover normal; frozen unseen larger-integer tests after every phase—zero manually provided XOR features!) | `>= 10/12` seeds: Phase 1 `>= 0.95`, Phase 2 `>= 0.90` on **BOTH** `ctx == 0` (unaffected context preserved) and `ctx == 1` (reversed context adapted), Phase 3 `>= 0.95` on unseen larger integers |
| `T8` | **Recursive Concept Composition & Derived-Concept Subgoals** (`T8a`: anonymous `nums = [n0, n1, n2]` with 3-way parity `a == (Op0(n0, n1) XOR Op0(n0, n2))`—unsolvable by depth-2 tree without autonomous recursive `Xor(OpCall_A, OpCall_B)` + transitive pinning; paired non-recursive control disables concept-over-concept composition. `T8b`: 2-step causal subgoal task with XOR-lock `(s0 XOR s1 == 1)` + fake indicator switch starting from both `(0, 0)` and `(1, 1)`) | `T8a`: `>= 10/12` seeds reach `>= 0.92` strictly frozen unseen larger-integer accuracy with transitive pinning, while non-recursive control stays near chance (`mean <= 0.60`). `T8b`: `>= 10/12` seeds reach `>= 0.85` frozen clear rate across both `(0, 0)` and `(1, 1)` with `<= 0.10` late fake-switch rate |
| `T9` | **Multi-Op Negative-Transfer Immunity (`12` Irrelevant Ops > `max_concepts`)** (`T9a`: `1` useful `Op 0` placed at a seed-shuffled slot among `12` irrelevant binary ops (`13` ops = `26` ordered bindings > `12` concept slots) on the `T6` control task; `T9b`: `12` irrelevant binary ops ONLY in `OpLibrary` while solving 3-bit raw parity + 4 distractor bits) | `T9a`: `>= 10/12` seeds still discover `Op 0` and reach `>= 0.92` frozen unseen larger-integer accuracy. `T9b`: `>= 10/12` seeds still solve 3-bit raw parity (`>= 0.85`) without raw-bit starvation |

### Stage 3 Boundary Probe (`D5`, Non-Gating, Seeds `20600..=20611`)

- **`D5` (Local Reversal under 10% Stochastic Reward Noise)**: runs the exact `T7` 3-phase protocol (`normal -> local ctx==1 reversal -> recovery`) with `10%` i.i.d. reward flip noise during all training phases (frozen tests remain noiseless on unseen larger integers), transparently reporting per-seed adaptation, false-split risk, and recovery under noisy rewards.

---

## 4. Stop Conditions and Rollback Rules

- If Stage 3 requires modifying `gate.rs`, `learner.rs`, or `abstractor.rs`, or pushes total `isla-core` production code over `2,050` `rustfmt` lines, stop and simplify.
- Never supply hand-wired argument bindings or pre-composed XOR features to the learner in `T6–T9` or `D5`.
- Any failing gate on `20500..=20511` or partial result on `D5` (`20600..=20611`) is reported honestly without post-hoc threshold tuning.
