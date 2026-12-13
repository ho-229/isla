# ISLA v2 (Online Hypothesis Discovery & Functional Self-Monitoring)

ISLA v2 is a backpropagation-free online learning prototype investigating how an agent can **discover which experiences to split apart, when to suspend trust in its own predictions, which predictive conditions are causally actionable, and how to compress recurring patterns into reusable concepts**—without hardcoding domain-specific cognitive slots.

> **Archive Note**: ISLA v1 (the 2D binary-retina embodied prototype with `RelGraph`, `VisualFrontend`, `SymbolCortex`, interactive Pong/Sandbox demos, and full v1 evidence) is preserved verbatim on branch `v1`.
>
> **Authorship Disclosure**: The Rust codebase, tests, and technical specifications in this repository were primarily authored by Large Language Models (LLMs) under human direction covering research goals, architectural boundaries, and experimental design.

## Workspace Layout

- **`crates/isla-core`** (`< 1,200` lines Stage 1 production target):
  - `gate.rs`: second-order `EvidenceGate` (discounted Beta-LCB + symmetric dual-sided Page-CUSUM + self-calibration stats).
  - `expr.rs`: unified anonymous `FeaturePool` (current observations + lag/event memory) and Tier-1 think-only `ConceptPool`.
  - `learner.rs`: dual-drive (`surprise + unexplained variance`) signed-residual proposer, bounded depth-2 subtree prospective competition (`Propose != Validate`), parent-baseline pruning/merge, and dual-use **Functional Self** (`P(error_M | phi)`).
  - `control.rs`: diversity hypothesis frontier disagreement querying and Tier-3 interventional subgoal verification.
- **`crates/isla-lab`**:
  - CLI subcommands: `verify`, `stage1` (`T1..T4a` on unseen seeds `20100..=20111`), and `probes` (`D1..D3` boundary probes on unseen seeds `20200..=20211`).

## Specification

See [docs/SPEC.md](docs/SPEC.md) for the frozen Stage 1 specification, acceptance criteria, and diagnostic probe protocols.
