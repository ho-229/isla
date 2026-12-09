# ISLA (v0.2 — 3-Crate Pure-CPU Sparse Event-Driven Online Causal Learner)

Pure-CPU, GPU-free, backprop-free online causal learner workspace (`serde = "=1.0.229"` + `serde_json = "=1.0.137"` ONLY) organized into 3 clean crates:

- **`crates/isla-core`** (pure domain-agnostic core graph & cognitive primitives; **ZERO** 2D/vision/pixel/window coupling):
  - `ops`: sparse top-k projection, disjoint labeled-line readout, history predictor, PRNG, validation;
  - `authority`: `L3` developmental 2nd-order Page-CUSUM/LCB `AuthorityGate` and `SelfMonitor`;
  - `memory`: `EpisodicMemory` (DG/CA3 1-shot pattern separation + graph-native spontaneous neural replay), `PlasticValenceNet` (backprop-free competitive Hebbian + firing-rate homeostasis + 3rd-factor repulsion), `ContextMemoryZone` (event-gated slow working memory);
  - `graph` & `zone`: `SparseGraph` (action-conditioned predictive graph + slot context switch) and `ZoneGraph` (multi-zone emergent assembly research graph);
  - `stream` / `stream_zones` / `recruit` / `subgoal` / `latent`: domain-agnostic sparse binary-stream causal stack, fixed-budget 3-way recruitment, hierarchical AND/OR subgoal & curiosity planners (via `MotorBridge` trait), and emergent `LatentAssemblyZone`.
- **`crates/isla-embodied`** (2D visual/motor frontend + unified default embodied player, depends on `isla-core`):
  - `events` (`EventLayer`), `motion` (`MotionCompLayer` + passive external rollout), `agency` (`ReafferenceField` + multi-slot body map), `tool` (`ContactToolTracker`), `frontend` (`VisualFrontend`), `planner2d` (`Planner2D`);
  - `agent`: single unified default player `EmbodiedAgent` and streamlined `PlayerConfig`.
- **`crates/isla-bench`** (canonical verification, regression suite, and continuous-life multi-object sandbox):
  - `info`: workspace architecture summary;
  - `verify`: 16-environment × 2-mode read-only query, checkpoint continuation, missingness, and efference invariant check;
  - `regress`: 5-gate canonical regression suite (`R1..R5`) + single-core throughput across both `Mode::SpikingBinary` (primary) and `Mode::SparseScalar` (reference);
  - `sandbox`: 4,800-tick continuous-life `16×12` multi-object interactive sandbox (bootstrap foraging -> valence reversal -> key remap + camera shifts -> distractor storm; zero resets, zero `terminal` flags).

## Quick Start

```bash
RUSTFLAGS="-D warnings" cargo test --workspace --offline -j 2 -- --test-threads=1
cargo run --release --offline -j 2 -p isla-bench -- verify
cargo run --release --offline -j 2 -p isla-bench -- regress --threads 4
cargo run --release --offline -j 2 -p isla-bench -- sandbox --threads 4
```

## Historical Archives

- **Stages 1–9 complete scripts & sealed records**: preserved verbatim on branch `archive/stages-1-to-9` (`tag: stage9-0-v1`) and in `docs/stage*`.
- **Pre-reset 2026-12-07 snapshots**: untouched at `../isla-legacy-20261207` and `../isla-pong2`.
