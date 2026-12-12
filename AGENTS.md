# ISLA Engineering Rules (3-Crate Workspace)

## Architecture Boundaries

- **3-crate separation**:
  - `crates/isla-core`: domain-agnostic online causal learner (`RelGraph`, `AuthorityGate`, `EpisodicMemory`, `PlasticValenceNet`, optional `SymbolCortex`). Only `serde` and `serde_json` are permitted as external dependencies. No 2D coordinates, pixel grids, environment crates, backpropagation, `HashSet`, or `VecDeque` may enter production `isla-core` code (unit tests under `#[cfg(test)]` may construct small synthetic grid fixtures).
  - `crates/isla-embodied`: explicit 2D visual/motor adapter (`MotionCompLayer`, `ReafferenceField`, `VisualFrontend`, `EmbodiedAgent`). Visual geometry and 2D contact segmentation priors belong strictly here, never inside `isla-core`.
  - `crates/isla-bench`: environments, verification checks, and benchmark suites (`info`, `verify`, `relgraph`, `audit`, `symbol`).
- **Implemented guarantees vs. future engineering targets**:
  - *Enforced today*: zero external ML dependencies, both `Mode::SpikingBinary` (primary) and `Mode::SparseScalar` (continuous-amplitude reference) verified on all structural/invariance checks (`RG5`, `S5`), read-only `query_*(&self)` APIs, same-version mid-run `save_bytes`/`load_bytes` byte-identical continuation (cross-version schema additions rely on `serde(default)`), zero action-conditioned credit when `prev_action == None`, and clean continuity reset on `missing` / `reconnect`.
  - *Future optimization targets (not yet implemented)*: zero-allocation per-tick hot paths in `isla-core`, smaller core implementation footprint (currently ~13,400 `rustfmt`-formatted lines including 2,375 lines in `relation/tests.rs` and `symbol/tests.rs`, plus inline module tests and comments), and asynchronous hardware-native event queues.

## Learning and Input Contracts

- Core learners receive only anonymous binary observations (`EntityObs`, optional `PairRelObs`, `context`, `proprio`, `SymbolCall`), the executed action efference copy (`prev_action: Option<u16>`), online `utility`, `effort`, and explicit `missing`/`reconnect` boundaries.
- Never pass simulator ground-truth object labels, collision equations, future outcomes, or oracle targets into `isla-core` or `isla-embodied`.
- Every new pathway, heuristic, or pre-maturity bias must be documented explicitly in `docs/architecture.md` and, where applicable, expose an ablation switch.

## Verification Discipline

- Keep Rust files formatted with `rustfmt --edition 2024` (isolate purely formatting passes into dedicated `style:` commits).
- Run offline checks with `-j 2` and deterministic single-threaded test execution:
  ```bash
  RUSTFLAGS="-D warnings" cargo test --workspace --offline -j 2 -- --test-threads=1
  RUSTFLAGS="-D warnings" cargo build --release --offline -j 2 -p isla-bench
  ./target/release/isla-bench verify
  deslop-please --lang rust
  git diff --check
  ```
- Treat `deslop-please` as an architectural boundary check (acyclic modules, narrow interfaces, encapsulation) rather than a mechanical file-splitting rule: keep cohesive deep modules intact when splitting would harm readability.
- Keep standalone papers or private scratch notes strictly outside this git repository.
- Report failing gates and per-seed outliers as-is without post-hoc threshold edits or seed selection.
