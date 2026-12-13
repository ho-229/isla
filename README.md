# ISLA v2 (Online Hypothesis Discovery & Functional Self-Monitoring)

ISLA v2 is a backpropagation-free online learning prototype investigating how an agent can **discover which experiences to split apart, when to suspend trust in its own predictions, which predictive conditions are causally actionable, and how to compress recurring patterns into reusable concepts**—without hardcoding domain-specific cognitive slots.

> **Archive Note**: ISLA v1 (the 2D binary-retina embodied prototype with `RelGraph`, `VisualFrontend`, `SymbolCortex`, interactive Pong/Sandbox demos, and full v1 evidence) is preserved verbatim on branch `v1`.
>
> **Authorship Disclosure**: The Rust codebase, tests, and technical specifications in this repository were primarily authored by Large Language Models (LLMs) under human direction covering research goals, architectural boundaries, and experimental design.

## Workspace Layout

- **`crates/isla-core`** (`2,049` total production lines `< 2,050`, with `gate.rs`, `learner.rs`, `abstractor.rs` untouched since Stages 1–2):
  - `gate.rs` (`124` L): second-order `EvidenceGate` (discounted Beta-LCB + symmetric dual-sided Page-CUSUM + paired Brier calibration).
  - `expr.rs` (`302` L): unified anonymous `FeaturePool` (observations + action lags) and Tier-1 think-only acyclic `ConceptPool` supporting `Xor`/`And`, Stage 2 `OpCall` bindings, transitive dependency pinning, and 80-tick non-thrashing slot residency.
  - `learner.rs` (`591` L): dual-drive (`surprise + unexplained variance`) signed-residual proposer, bounded depth-2 subtree prospective competition (`Propose != Validate`), parent-baseline pruning/merge, and dual-use **Functional Self** (`P(error_M | phi)`).
  - `control.rs` (`362` L): plausibility-weighted frontier disagreement querying (`FrontierTracker`) and concept-aware closed-loop `CausalAgent` with Tier-3 interventional subgoal planning over both raw bits and derived concepts.
  - `abstractor.rs` (`642` L): step-counted elementary arithmetic/quantifier AST, Tier-1 reusable `OpLibrary`, zero-error idle anti-unification, and diversity-preserving MDL + compute frontier (`Abstractor`).
- **`crates/isla-lab`**:
  - CLI subcommands: `verify`, `stage1` (`T1..T4a` on `20100..=20111`), `probes` (`D1..D3` on `20200..=20211`), `stage2` (`T5a`, `T4b`, `T5b`, `T5c`, `T5d` on `20300..=20311` + `D4` on `20400..=20411`), `stage3` (`T6..T9` on `20500..=20511` + `D5` on `20600..=20611`), and `all`.

## Quick Run

```bash
cargo test --workspace -j 2 -- --test-threads=1
cargo run --release -j 2 -p isla-lab -- all
```

## Stage 1 Status (`docs/SPEC.md`)

- `verify`: **PASS** (read-only query & mid-run checkpoint byte parity, zero credit on `prev_action = None`, zero false splits on white noise, zero disagreement on Noisy-TV).
- `T1` (Condition Split, 2-XOR, White Noise, 4-Variant Deception & Merge): **PASS** (`12/12` core, `11/12` recovery merge).
- `T2` (Unreceipted i.i.d. Lag `d=2 -> d=3` & Context-Gated Action): **PASS** (`12/12`).
- `T3` (Causal Subgoal vs Indicator Trap `Key + Light + Fake Switch + DropKey + Swap`): **PASS** (`12/12`, `0.000` late fake-switch rate, `1.000` pre/post-swap clear).
- `T4a` (Frontier Disagreement Active Query `49` & Noisy-TV Immunity): **PASS** (`12/12`, `0/12` wasted on Noisy-TV).
- Diagnostic Boundary Probes (`20200..=20211`, non-gating):
  - `D1` (3-bit Parity + 5 distractors via Tier-1 `ConceptPool`): `12/12` solved (`mean_acc = 1.000`, `12/12` pinned XOR concept).
  - `D2` (Alternating Deceiver `even_turn@1 == speaker@2` -> Shuffled): `12/12` initially locked onto spurious `even_turn`, `11/12` retracted `even_turn` and switched cleanly to `speaker` (`mean_acc = 1.000`).
  - `D3` (Key + Independently Toggleable Light, autonomous epistemic intervention): `4/12` autonomously chose `(TurnOffLight, OpenDoor)` and `4/4` resolved after 1 test; the remaining `8/12` expose an out-of-distribution action-effect generalization boundary on unobserved `(Key=1, TurnOffLight)` transitions.

## Stage 2 Status (`docs/SPEC-STAGE2.md`)

- `T5a` (Primitive Invention `RepeatSub == 0` -> `OpLibrary` -> Common-Factor Transfer): **PASS** (`12/12`, `1.000` extrapolation, `13.00x` search-evaluation reduction under reuse-first library prioritization vs cold start; see `docs/SPEC-STAGE2.md` for enumeration-order scope note).
- `T4b` (Autonomous Zero-Error Idle Compression & Active Falsification `49`, `121`/`143`, Square Decoy): **PASS** (`12/12`, `0` wasted on Noisy-TV, zero validation bypass on freshly compressed hypotheses).
- `T5b` (Strictly Frozen Wide Extrapolation `50..=500 \ {q2_n}` & Unlabeled `2..=48` Compute Selection): **PASS** (`12/12`, byte-exact frozen state verified; `1.000` on all `450` unseen points including primes, non-square semiprimes, and unseen keys in `121/143/169/221/247`; selects `v*v <= x` over `v < x` with `6.58x` measured VM step speedup using unlabeled `2..=48` compute profiling only).
- `T5c` (Incompressible Random Sequence Negative Control `2..=140`): **PASS** (`12/12`, `0` promoted ops, `0` validated rules).
- `T5d` (Polluted-Library Negative-Transfer Control with 3 irrelevant ops `Eq`, `Lt`, `Add == 0`): **PASS** (`12/12`, `1.000` unseen `50..=500 \ {121}` extrapolation, `6.13x` measured VM speedup, `mean_search_evals = 37,522`).
- Boundary Probe `D4` (`20400..=20411`, strict cold-start without prior `OpLibrary`): `12/12` solved (`mean_extrap = 1.000` on unseen `50..=200 \ {121}`) at `1.84x` higher search evaluation cost (`16,900` vs `9,194` with library transfer).

## Stage 3 Status (`docs/SPEC-STAGE3.md`)

- `T6` (Stage 2 `OpLibrary` Transfer into `CausalAgent` Control, Unseen `78..=500`): **PASS** (`12/12`, `mean_transfer = 1.000` vs empty-library raw binary bits `mean = 0.500`).
- `T7` (Local Context Reversal `ctx == 1`, Unaffected `ctx == 0` Preservation & Recovery — Zero Manual XOR): **PASS** (`12/12`, unseen `78..=500` means `p1 = 1.000`, `ctx0 = 1.000`, `ctx1_rev = 1.000`, `p3_rec = 1.000`).
- `T8` (Recursive Concept Composition `T8a` & Derived-Concept XOR-Lock Subgoal `T8b`): **PASS** (`T8a`: `12/12`, unseen `100..=850` `mean_rec = 1.000` with transitive pinning `>= 3` vs non-recursive control `0.500`; `T8b`: `12/12`, `clear = 1.000`, `fake = 0.000`).
- `T9` (Multi-Op Negative-Transfer Immunity with `12` Irrelevant Ops > `12` Concept Slots): **PASS** (`T9a`: `12/12`, `mean = 1.000` on unseen `78..=500` with useful op at shuffled slot among `13` ops; `T9b`: `11/12`, `mean = 0.961` on 3-bit raw parity despite `12` irrelevant library ops; seed `20503` scored `0.527`).
- Boundary Probe `D5` (`20600..=20611`, `T7` local reversal under `10%` stochastic training reward noise): `12/12` full pass on noiseless unseen `78..=500` (`p1 = 1.000`, `ctx0 = 1.000`, `ctx1_rev = 1.000`, `p3_rec = 1.000`).

## Specifications

See [docs/SPEC.md](docs/SPEC.md) (Stage 1), [docs/SPEC-STAGE2.md](docs/SPEC-STAGE2.md) (Stage 2), and [docs/SPEC-STAGE3.md](docs/SPEC-STAGE3.md) (Stage 3).
