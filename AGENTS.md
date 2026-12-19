# ISLA v2 Dynamics Engineering Rules (2-Crate Workspace)

## Architecture Boundaries

- **Frozen Archives (Strictly Read-Only)**:
  - `v1` (`73249d7`): ISLA v1 (`RelGraph`, `isla-embodied`, `isla-bench`, `v1-*.json`) preserved verbatim.
  - `archive/v2-symbolic` (`496e244`): Complete ISLA v2 Stage 1–12.1 symbolic/relational/transducer/early-`DynAgent` history and verbatim PASS/FAIL records.
  - `archive/v2-stage12` (`16b6d66`): Complete ISLA v2 Stage 12.2–12.8 unified-dynamics codebase, `verify 7/7`, `stage12_2..stage12_8` suites, `SPEC-STAGE12.2..12.8.md`, and verbatim PASS/FAIL records.
- **2-crate Stage 13.0+ unified 4-pillar `master` separation**:
  - `crates/isla-core`: domain-agnostic single-equation bounded gated bilinear dynamical substrate (`UnifiedDynAgent` + compile-time read-only `RolloutView<'a>` in `dynamics/unified/{mod.rs, evo.rs}`, fixed-origin `LinRls` & shared `WeightedArmStat` in `dynamics/unified_stats.rs`, multi-channel nomination in `dynamics/unified_nom.rs`), contemporaneous takeover credit controller (`TakeoverController` in `dynamics/takeover.rs`), and compositional credit self-calibrator (`CreditCalibrator` in `dynamics/credit_cal.rs`). Only `serde` and `serde_json` are permitted as external dependencies. Zero hardcoded task/cognitive slots, zero backpropagation, zero `HashSet`/`VecDeque` in production code.
  - `crates/isla-lab`: experimental environments, hard architectural invariant verification (`verify 6/6`), and confirmatory suites (`stage13_0+`).

## Learning and Input Contracts

- Core learners receive only anonymous observations, executed action copies, scalar/binary external rewards, and explicit `missing` / `terminal` boundaries.
- Candidate nomination (`propose`) and prospective validation (`validate`) must stay strictly separated; unverified internal predictions and read-only internal rollouts (`RolloutView`) must never self-reinforce or mutate learned parameters.
- Read-only queries (`&self`) and internal rollouts must leave full serialized state byte-identical; frozen execution (`learn = false`) must leave `model_bytes()` byte-identical; cross-action updates must not drift fixed-origin predictions of unexecuted actions; mid-run `save_bytes`/`load_bytes` must continue byte-identically.

## Verification Discipline

- Format with `rustfmt --edition 2024` (never `cargo fmt`).
- Run offline with `-j 2` and `--test-threads=1`:
  ```bash
  RUSTFLAGS="-D warnings" cargo test --release --workspace --offline -j 2 -- --test-threads=1
  RUSTFLAGS="-D warnings" cargo build --release --offline -j 2 -p isla-lab
  ./target/release/isla-lab verify
  deslop-please --lang rust
  git diff --check
  ```
- Strictly follow two-commit pre-registration: freeze core, `verify`, and `docs/SPEC-STAGE*.md` in Commit 1 BEFORE touching unseen confirmatory seeds in Commit 2; report failures and outliers verbatim without post-hoc threshold edits or seed selection.
