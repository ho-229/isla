# ISLA v2 (Online Hypothesis Discovery & Functional Self-Monitoring)

ISLA v2 is a backpropagation-free online learning prototype investigating how an agent can **discover which experiences to split apart, when to suspend trust in its own predictions, which predictive conditions are causally actionable, and how to compress recurring patterns into reusable concepts**—without hardcoding domain-specific cognitive slots.

> **Archive Note**: ISLA v1 (the 2D binary-retina embodied prototype with `RelGraph`, `VisualFrontend`, `SymbolCortex`, interactive Pong/Sandbox demos, and full v1 evidence) is preserved verbatim on branch `v1`.
>
> **Authorship Disclosure**: The Rust codebase, tests, and technical specifications in this repository were primarily authored by Large Language Models (LLMs) under human direction covering research goals, architectural boundaries, and experimental design.

## Workspace Layout

- **`crates/isla-core`** (`1,196` `rustfmt`-formatted production lines, `< 1,200` budget):
  - `gate.rs`: second-order `EvidenceGate` (discounted Beta-LCB + symmetric dual-sided Page-CUSUM + paired Brier calibration).
  - `expr.rs`: unified anonymous `FeaturePool` (observations + action lag memory) and Tier-1 think-only `ConceptPool`.
  - `learner.rs`: dual-drive (`surprise + unexplained variance`) signed-residual proposer, bounded depth-2 subtree prospective competition (`Propose != Validate`), parent-baseline pruning/merge, and dual-use **Functional Self** (`P(error_M | phi)`).
  - `control.rs`: plausibility-weighted frontier disagreement querying (`FrontierTracker`) and Tier-3 interventional subgoal verification (`CausalAgent`).
- **`crates/isla-lab`**:
  - CLI subcommands: `verify`, `stage1` (`T1..T4a` on seeds `20100..=20111`), `probes` (`D1..D3` on seeds `20200..=20211`), and `all`.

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

## Specification

See [docs/SPEC.md](docs/SPEC.md) for the frozen Stage 1 specification, acceptance criteria, and diagnostic probe protocols.
