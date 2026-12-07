# ISLA (v0.2 — 2-Crate Pure-CPU Sparse Event-Driven Core)

Pure-CPU, GPU-free online learner research workspace rebuilt from a clean slate with a strict 2-crate boundary:

- **`crates/isla-core`** (`serde` + `serde_json` only; zero environment dependencies):
  - Language-agnostic in-process Rust value API (`step`, `query(&self)`, `reconnect`, `missing`, `save_bytes`, `load_bytes`), ready to be wrapped in a thin IPC daemon later if external sensory processes are needed, with zero IPC overhead during research.
  - `L0` sparse change/edge event layer (`events.rs`): zero hot-path allocations, strict binary `{0, 1}` input validation, gap-safe `reconnect` / `missing` semantics.
  - `L1`–`L3` learning layers will be implemented stage-by-stage after freezing compact preregs (currently a deterministic Stage-0 baseline scaffold with built-in `Ablation` levels).
- **`crates/isla-bench`** (depends on `isla-core`):
  - `env::arcade`: clean port of the physical single-paddle courts (`wall-side`, `wall-bottom`, `bricks-side`, `bricks-bottom`) with native internal actuator `polarity` (`+1` / `-1`) inside `Drive::apply` and `32x18 -> 16x9` retina downsampling.
  - `env::grid`: minimal non-paddle `16x9` 2D grid probe (4 directional actions, target `+1`, hazard `-1`, static wall layout switch, native internal action-map identity / 90° rotation / 180° reversal).
  - Single CLI entry: `isla-bench {info | verify | bench [--ticks N]}`.

## Quick Start (run on build server)

```bash
cargo test --offline -j 32 -- --test-threads=1
cargo run --release --offline -j 32 -p isla-bench -- verify
cargo run --release --offline -j 32 -p isla-bench -- bench --ticks 65536
```

## Legacy Archives

Prior workspace snapshots (pre-reset 2026-12-07) are frozen untouched at:
- Local: `../isla-legacy-20261207` and `../isla-pong2`
- Remote backup: `ho229@192.168.0.102:/media/datapool/ho229/isla-data/isla-pong2/archives/pre-reset-20261207/`
