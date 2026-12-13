# ISLA v2 Engineering Rules (2-Crate Workspace)

## Architecture Boundaries

- **Frozen v1 Archive**: ISLA v1 (`RelGraph`, `isla-embodied`, `isla-bench`, `v1-*.json`) is preserved verbatim on branch `v1`.
- **2-crate v2 separation**:
  - `crates/isla-core`: domain-agnostic online hypothesis discovery, functional self-monitoring (`P(error | phi)`), three-tier permissions (`Think / Predict / Act`), interventional subgoal verification, and frontier disagreement querying. Only `serde` and `serde_json` are permitted as external dependencies. Zero hardcoded task/cognitive slots (`speaker`, `context`, `subgoal`, `tool`, `delay`, `2D`), zero backpropagation, zero `HashSet`/`VecDeque` in production code. Keep Stage 1 production source `< 1,200` `rustfmt`-formatted lines (excluding `#[cfg(test)]`).
  - `crates/isla-lab`: discrete experimental environments, invariant verification (`verify`), Stage 1 suite (`T1..T4a`), and boundary diagnostic probes (`D1..D3`).

## Learning and Input Contracts

- Core learners receive only anonymous binary observations, executed action copies (`prev_action: Option<u16>`), scalar/binary outcomes, and explicit `missing` / `reset_episode` boundaries.
- Candidate nomination (`propose`) and prospective validation (`validate`) must stay strictly separated: nominated subtrees start fresh with zero leaf stats and `EvidenceGate = 0.0`, validated strictly on unseen future samples.
- Read-only queries (`&self`) must leave full serialized state byte-identical; mid-run `save_bytes`/`load_bytes` must continue byte-identically.

## Verification Discipline

- Format with `rustfmt --edition 2024` (never `cargo fmt`).
- Run offline with `-j 2` and `--test-threads=1`:
  ```bash
  RUSTFLAGS="-D warnings" cargo test --workspace --offline -j 2 -- --test-threads=1
  RUSTFLAGS="-D warnings" cargo build --release --offline -j 2 -p isla-lab
  ./target/release/isla-lab verify
  deslop-please --lang rust
  git diff --check
  ```
- Freeze specs in `docs/SPEC.md` before implementation; report failures and outliers without post-hoc threshold edits or seed selection.
