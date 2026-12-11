# ISLA (v0.3 — Pure `RelGraph` Sparse Event-Driven Online Causal Learner)

Pure-CPU, GPU-free, backprop-free online causal learner workspace (`serde = "=1.0.229"` + `serde_json = "=1.0.137"` ONLY) organized into 3 clean crates with a single unified `RelGraph` architecture:

- **`crates/isla-core`** (pure domain-agnostic core graph & cognitive primitives; **ZERO** 2D/vision/pixel/window coupling):
  - `ops`: sparse top-k projection, PRNG, validation, and shared math helpers;
  - `authority`: `L3` developmental 2nd-order Page-CUSUM/LCB `AuthorityGate`;
  - `memory`: `EpisodicMemory` (DG/CA3 1-shot pattern separation + graph-native spontaneous neural replay), `PlasticValenceNet` (backprop-free competitive Hebbian + firing-rate homeostasis + 3rd-factor repulsion), and `ContextMemoryZone` (event-gated slow working memory);
  - `relation` (`mod.rs`, `slot.rs`, `world.rs`, `plan.rs`): factorized Entity-Relation Spiking World Model (`RelGraph`) unifying multi-slot motor control, controllable-subspace Rescorla-Wagner LMS, asynchronous `H_exit` world rollout, multi-step obstacle detour imagination, opportunistic epistemic curiosity, and symbol-context modulation.
- **`crates/isla-embodied`** (2D visual/motor frontend + pure-`RelGraph` embodied player, depends on `isla-core`):
  - `motion` (`MotionCompLayer`): 2D global integer camera-shift compensation;
  - `agency` (`ReafferenceField`): zero-object-tracker dual-pathway reafference-cancellation body/ego agency field;
  - `frontend` (`VisualFrontend`): topological anti-shatter 4-connected contour tracker & resolution-invariant foveal log-scale entity-relation encoder;
  - `agent`: unified pure-`RelGraph` closed-loop player (`EmbodiedAgent` and `PlayerConfig`).
- **`crates/isla-bench`** (invariant verification and `RG1..RG8` confirmatory suite):
  - `info`: workspace architecture summary;
  - `verify`: 16-environment × 2-mode read-only query, checkpoint continuation, missingness, and efference invariant check;
  - `relgraph`: 8-gate confirmatory suite (`RG1..RG8`) + single-core throughput across both `Mode::SpikingBinary` (primary) and `Mode::SparseScalar` (reference).

## Quick Start

```bash
RUSTFLAGS="-D warnings" cargo test --workspace --offline -j 2 -- --test-threads=1
cargo run --release --offline -j 2 -p isla-bench -- verify
cargo run --release --offline -j 2 -p isla-bench -- relgraph --threads 6
```

## Governance & Historical Archives

- **Scope boundary**: legacy `R2` (2D indirect tool/key-door entity-to-entity causality, previously handled by `ContactToolTracker` + `Planner2D`) is archived on `archive/unification-v1-dual` and is **not** claimed as verified on `RelGraph`.
- **`unification-v1` dual-track archive** (`Planner2D`, `SparseGraph`, `StreamStack`, `LatentAssemblyZone`, `ContactToolTracker`, `regress 5/5`, `sandbox`, plus `relgraph-v5`): preserved verbatim on branch `archive/unification-v1-dual` (`tag: relgraph-v5`). Retrieve anytime in a separate worktree without touching `master`:
  ```bash
  git worktree add ../isla-legacy archive/unification-v1-dual
  ```
- **Stages 1–9 complete scripts & sealed records**: preserved verbatim on branch `archive/stages-1-to-9` (`tag: stage9-0-v1`) and in `docs/stage*`.
- **Pre-reset 2026-12-07 snapshots**: untouched at `../isla-legacy-20261207` and `../isla-pong2`.
