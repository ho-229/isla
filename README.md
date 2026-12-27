# ISLA

ISLA is an online, backpropagation-free continuous-time learning prototype built in Rust around a homogeneous pool of local predictive-coding assemblies (`MetaPhasePoolAgent`).

## Architecture

- **Continuous-time damped-pole receptors (`ReceptorBank`)**: exact analytical zero-order-hold integration over log-spaced complex poles `(decay_a, freq_w)` for arbitrary physical `dt`, with explicit `Option<f64>` missingness distinct from `Some(0.0)`.
- **Homogeneous assembly pool (`WorldAsm`, `DendUnit`, `MiniRls`)**: local predictive-coding assemblies with a continuous relaxation spectrum `tau in {2.4, 0.85, 0.25, 0.0}`, divisive-normalization mixture-of-experts competition (`sum_m a_m <= 1`), phase-transition consolidation, policy-centered `V_0 + u^T D + J` action-field readouts, within-frame root-masked spatial self-prediction, and posterior exploration.
- **Anonymous multi-hop peer propagation**: crystallized assemblies broadcast over an anonymous lateral bus (`N_LAT_PASSES = 2`) with frame-start snapshot isolation (`0.0` same-frame target reflow), receiver-side local homeostasis, and strictly read-only frozen causal lesion probing (`PeerLesion`).

## Workspace Layout

- `crates/isla-core`: domain-agnostic learner core (`MetaPhasePoolAgent`, `MetaPhaseConfig`, `MetaPhaseStats`, `PeerLesion`). External dependencies are limited to `serde` and `serde_json`.
- `crates/isla-lab`: experimental environments, hard architectural invariant verification (`verify`), and pre-registered confirmatory suites. All per-stage protocols and verbatim PASS/FAIL results live in [`crates/isla-lab/README.md`](crates/isla-lab/README.md) and [`docs/`](docs/).
- `scripts/dev-quick`: fast local dev-test runner.

## Quick Start

```bash
# Unit & dev tests
RUSTFLAGS="-D warnings" cargo test --release --workspace --offline -j 2 -- --test-threads=1

# Hard architectural invariant verification
RUSTFLAGS="-D warnings" cargo build --release --offline -j 2 -p isla-lab
./target/release/isla-lab verify

# Run a confirmatory suite (see crates/isla-lab/README.md)
./target/release/isla-lab stage14_1
```

## Frozen Archive Branches (Read-Only)

- `v1` (`73249d7`): ISLA v1 (`RelGraph`, `VisualFrontend`, `SymbolCortex`).
- `archive/v2-symbolic` (`496e244`): Stage 1–12.1 symbolic/relational/transducer history.
- `archive/v2-stage12` (`16b6d66`): Stage 12.2–12.8 unified-dynamics history.
- `archive/v2-stage13` (`b3e1b29`): Stage 13.0–13.10 `UnifiedDynAgent` history.
- `archive/probe-stage13-3-schur-shadow` (`e0232fe`): exploratory Stage 13.3 probes.

## Authorship Disclosure

The Rust codebase, tests, and technical specifications in this repository were primarily authored by Large Language Models (LLMs) under human direction covering research goals, architectural boundaries, and experimental design.
