# ISLA v2 Dynamics Engineering Rules (2-Crate Workspace, Stage 14.0+)

## Architecture Boundaries

- **Frozen Archives (Strictly Read-Only)**:
  - `v1` (`73249d7`): ISLA v1 (`RelGraph`, `isla-embodied`, `isla-bench`, `v1-*.json`) preserved verbatim.
  - `archive/v2-symbolic` (`496e244`): Complete ISLA v2 Stage 1–12.1 symbolic/relational/transducer/early-`DynAgent` history and verbatim PASS/FAIL records.
  - `archive/v2-stage12` (`16b6d66`): Complete ISLA v2 Stage 12.2–12.8 unified-dynamics codebase, `verify 7/7`, `stage12_2..stage12_8` suites, `SPEC-STAGE12.2..12.8.md`, and verbatim PASS/FAIL records.
  - `archive/v2-stage13` (`b3e1b29`): Complete ISLA v2 Stage 13.0–13.10 unified 4-pillar `UnifiedDynAgent` + `TakeoverController` + `CreditCalibrator` codebase, `verify 6/6`, `equiv_org_probe`, `stage13_0..stage13_10` suites, `SPEC-STAGE13.0..13.10.md`, and verbatim PASS/FAIL records.
- **2-crate Stage 14.0+ anonymous multi-hop local predictive-coding `master` separation**:
  - `crates/isla-core`: domain-agnostic continuous-time anonymous multi-hop local predictive-coding assembly pool (`MetaPhasePoolAgent`, `MetaPhaseConfig`, `MetaPhaseStats`, `PeerLesion` in `dynamics/meta_phase/{mod.rs, units.rs, query.rs, step.rs, tests.rs}`). Only `serde` and `serde_json` are permitted as external dependencies. Zero hardcoded task/cognitive slots, zero backpropagation, zero `HashSet`/`VecDeque`, zero `#[serde(skip)]` in production code.
  - `crates/isla-lab`: experimental environments, hard architectural invariant verification (`verify`), and confirmatory suites (`stage14_0+`).

## Learning and Input Contracts

- Core learners receive only anonymous observations (with explicit `Option<f64>` missingness distinct from literal `Some(0.0)`), executed action copies, scalar external rewards, continuous physical elapsed time `dt`, and explicit `terminal` boundaries.
- Read-only queries (`&self`, including `PeerLesion` causal probes and internal rollouts) must leave full serialized state byte-identical; frozen execution (`learn = false`) must leave `model_bytes()` byte-identical; deterministic policies executing a subset of previously-seen actions must not drift unexecuted actions' fixed-origin predictions; mid-run `to_bytes`/`from_bytes` must continue byte-identically; within-frame spatial broadcasts must exhibit bit-exact `0.0` same-frame target reflow.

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
- Use Conventional Commits for all commit messages (`feat|fix|refactor|test|docs|chore(<scope>): <summary>`).
