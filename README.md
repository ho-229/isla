# ISLA (Research Prototype v1)

ISLA is a backpropagation-free, sparse 1-bit spiking, event-gated online causal learner implemented in Rust. It separates a domain-agnostic relational world model and proto-language cortex (`isla-core`) from an explicit 2D binary-retina visual/motor adapter (`isla-embodied`), allowing inductive priors, event-gated local plasticity, and online-learned dynamics to be inspected and ablated independently.

> **Authorship Disclosure**: The codebase, unit tests, benchmark harnesses, and technical documentation in this repository were primarily authored by Large Language Models (LLMs) under human direction covering research goals, architectural boundaries, inductive priors, and stage-level decisions.

## Workspace Structure and Inductive Priors

- **`crates/isla-core`** (~13,400 `rustfmt`-formatted lines including 2,375 lines in `relation/tests.rs` and `symbol/tests.rs`, plus inline module tests and comments; production code has zero 2D/pixel/environment dependencies and zero `HashSet`/`VecDeque`)
  - *Structural priors*: forward temporal causality with executed efference copies (`prev_action`); entity-level factorization into anonymous binary `content` and `rel` vectors (plus optional directed `PairRelObs`, `context`, `proprio`, and `SymbolCall`); sparse `top-k` competition (1-bit `Mode::SpikingBinary` primary, paired with a continuous-amplitude `Mode::SparseScalar` reference mode) and DG/CA3 pattern separation; competitive second-order authority gating (`AuthorityGate`); local TD proximity propagation and event-gated working memory (`ContextMemoryZone`); WHAT/HOW two-layer goal-execution separation with bounded `K = 2` rollout; and optional discrete symbol/speaker slots with documented pre-maturity exploration biases (`SymbolCortex`).
  - *Learned online*: action-conditioned relation transitions and multi-slot motor remappings, passive asynchronous CSR exit trajectory models (`H_exit`), entity content valences and solidity, zero-utility precondition subgoals, pairwise tool causality, cross-modal symbol grounding, compositional `[Directive, Referent]` modulation, per-speaker trust retraction, and expressive communicative policies.
- **`crates/isla-embodied`** (~4,600 `rustfmt`-formatted lines including tests and comments; explicit 2D visual/motor frontend)
  - *Physical/visual priors*: 2D grid topology and rigid integer camera-shift compensation (`MotionCompLayer`); local onset/offset reafference-cancellation body discovery (`ReafferenceField`); 4-connected contour tracking with quiet-frame short-circuiting, common-fate healing, Voronoi multi-owner contact propagation (`VecDeque`), and optional `use_push_prior` (`VisualFrontend`); 25-bit ego-centered foveal log-scale spatial encoding (`REL_OBS_DIM = 25`), scale-normalized `4x4` shape patches (`PATCH_DIM = 16`), and 4-bit proprioceptive motion direction (`PROPRIO_DIM = 4`).
- **`crates/isla-bench`** (Verification and benchmark CLI)
  - Subcommands: `info`, `verify`, `relgraph`, `audit`, and `symbol` (evaluates primary 1-bit `Mode::SpikingBinary` alongside the continuous-amplitude `Mode::SparseScalar` reference mode).

## Quick Start

```bash
# Run all 39 unit tests across the workspace
RUSTFLAGS="-D warnings" cargo test --workspace --offline -j 2 -- --test-threads=1

# Build release binary and verify invariants across 16 2D environment configurations + RelGraph + SymbolCortex
RUSTFLAGS="-D warnings" cargo build --release --offline -j 2 -p isla-bench
./target/release/isla-bench verify

# Run interactive 2D binary-retina examples (pass -- --demo for automated showcases)
cargo run --release -p isla-embodied --example interactive_sandbox
cargo run --release -p isla-embodied --example interactive_pong
cargo run --release -p isla-embodied --example interactive_pong -- --demo

# Run benchmark suites (pass --out /tmp/... to save JSON without overwriting docs/evidence/)
./target/release/isla-bench relgraph --threads 6
./target/release/isla-bench audit --threads 6
./target/release/isla-bench symbol --threads 6
```

## Summary of Benchmark Results (`SpikingBinary` Primary and `SparseScalar` Reference)

Raw JSON outputs are stored in `docs/evidence/`. Full protocol definitions, causal ablations (`A1..A5`), mode comparisons, per-seed outliers, and limitations are documented in [docs/benchmarks.md](docs/benchmarks.md).

| Suite | Seed Batch | `SpikingBinary` (1-bit primary) | `SparseScalar` (continuous ref) | Passed (1-bit) | Below Threshold (1-bit) |
|---|---|---|---|---|---|
| `relgraph` (`RG1..RG10`) | `10540..=10551` (existing v1 baseline) | 4 / 10 | 4 / 10 | `RG1, RG2, RG3, RG5` | `RG4, RG6, RG7, RG8, RG9, RG10` |
| `symbol` (`S1..S5`) | `10940..=10951` (fresh unseen) | 3 / 5 | 5 / 5 | `S3, S4, S5` | `S1` (`9/12` vs `10/12`), `S2` (`hit 8/12`, `shared 7/12`) |

Single-core throughput (`SpikingBinary`, release build on Intel Core i5-11320H @ 3.20GHz, `rustc 1.99.0-nightly`, timing includes benchmark step/environment loop on seed `9910`): `relgraph_core` (4,000 ticks) `6,917 ticks/s` (`144.6 us/tick`); `relgraph_embodied_2d` (2,000 ticks) `1,442 ticks/s` (`693.4 us/tick`).

## Documentation

- [docs/architecture.md](docs/architecture.md): Separate breakdown of `isla-core` and `isla-embodied`, event-driven boundaries, explicit prior tables (including pre-maturity biases and branching heuristics), core primitives, and a 5-entry code reading map.
- [docs/benchmarks.md](docs/benchmarks.md): Complete `RG1..RG10`, `A1..A5`, and `S1..S5` tables, exact protocol scopes, ablations, and failure analysis.
- [docs/provenance.md](docs/provenance.md): Authorship disclosure, evidence SHA-256 checksums, reproducibility notes, and archive branch index.
