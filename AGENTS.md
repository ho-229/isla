# ISLA v2 Dynamics Engineering Rules (2-Crate Workspace)

## Architecture Boundaries

- **Frozen Archives**:
  - `v1` (`73249d7`): ISLA v1 (`RelGraph`, `isla-embodied`, `isla-bench`, `v1-*.json`) preserved verbatim.
  - `archive/v2-symbolic` (`496e244`): Complete ISLA v2 Stage 1–12.7 history, including all symbolic/relational/transducer/`DynAgent` modules (`learner.rs`, `abstractor.rs`, `state.rs`, `transducer/`, `relation/`, Stage 1–12.1 `SPEC` files, and verbatim PASS/FAIL records), preserved verbatim.
- **2-crate dynamics-only `master` separation**:
  - `crates/isla-core`: domain-agnostic single-equation bounded gated bilinear dynamical substrate (`UnifiedDynAgent` in `dynamics/unified.rs`, `unified_stats.rs`, `unified_nom.rs`), contemporaneous takeover credit controller (`TakeoverController` in `dynamics/takeover.rs`), and compositional credit self-calibrator (`CreditCalibrator` in `dynamics/credit_cal.rs`). Only `serde` and `serde_json` are permitted as external dependencies. Zero hardcoded task/cognitive slots (`speaker`, `context`, `subgoal`, `tool`, `delay`, `2D`), zero backpropagation, zero `HashSet`/`VecDeque` in production code.
  - `crates/isla-lab`: experimental environments, hard architectural invariant verification (`verify`), and confirmatory suites (`stage12_2..stage12_8`).

## Learning and Input Contracts

- Core learners receive only anonymous observations, executed action copies, scalar/binary external rewards, and explicit `missing` / `terminal` boundaries.
- Candidate nomination (`propose`) and prospective validation (`validate`) must stay strictly separated; unverified internal predictions must never self-reinforce without real external execution/audit.
- Read-only queries (`&self`) must leave full serialized state byte-identical; frozen execution (`learn = false`) must leave `model_bytes()` byte-identical; mid-run `save_bytes`/`load_bytes` must continue byte-identically.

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
- Strictly follow two-commit pre-registration: freeze core, `verify`, and `docs/SPEC-STAGE*.md` in Commit 1 BEFORE touching unseen confirmatory seeds in Commit 2; report failures and outliers verbatim without post-hoc threshold edits or seed selection.
