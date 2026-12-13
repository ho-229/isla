# ISLA v2 (Online Hypothesis Discovery & Functional Self-Monitoring)

ISLA v2 is a backpropagation-free online learning prototype investigating how an agent can **discover which experiences to split apart, when to suspend trust in its own predictions, which predictive conditions are causally actionable, and how to compress recurring patterns into reusable concepts**—without hardcoding domain-specific cognitive slots.

> **Archive Note**: ISLA v1 (the 2D binary-retina embodied prototype with `RelGraph`, `VisualFrontend`, `SymbolCortex`, interactive Pong/Sandbox demos, and full v1 evidence) is preserved verbatim on branch `v1`.
>
> **Authorship Disclosure**: The Rust codebase, tests, and technical specifications in this repository were primarily authored by Large Language Models (LLMs) under human direction covering research goals, architectural boundaries, and experimental design.

## Workspace Layout

- **`crates/isla-core`** (`1,198` Stage 1 lines `< 1,200`, plus `642` Stage 2 lines `< 650`):
  - `gate.rs`: second-order `EvidenceGate` (discounted Beta-LCB + symmetric dual-sided Page-CUSUM + paired Brier calibration).
  - `expr.rs`: unified anonymous `FeaturePool` (observations + action lag memory) and Tier-1 think-only `ConceptPool`.
  - `learner.rs`: dual-drive (`surprise + unexplained variance`) signed-residual proposer, bounded depth-2 subtree prospective competition (`Propose != Validate`), parent-baseline pruning/merge, and dual-use **Functional Self** (`P(error_M | phi)`).
  - `control.rs`: plausibility-weighted frontier disagreement querying (`FrontierTracker`) and Tier-3 interventional subgoal verification (`CausalAgent`).
  - `abstractor.rs` (Stage 2): step-counted elementary arithmetic/quantifier AST, Tier-1 reusable `OpLibrary`, zero-error idle anti-unification, and diversity-preserving MDL + compute frontier (`Abstractor`).
- **`crates/isla-lab`**:
  - CLI subcommands: `verify`, `stage1` (`T1..T4a` on seeds `20100..=20111`), `probes` (`D1..D3` on seeds `20200..=20211`), `stage2` (`T5a`, `T4b`, `T5b`, `T5c`, `T5d` on seeds `20300..=20311` + `D4` on seeds `20400..=20411`), and `all`.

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

## Specifications

See [docs/SPEC.md](docs/SPEC.md) (Stage 1) and [docs/SPEC-STAGE2.md](docs/SPEC-STAGE2.md) (Stage 2).
