# ISLA v2 (Online Hypothesis Discovery & Functional Self-Monitoring)

ISLA v2 is a backpropagation-free online learning prototype investigating how an agent can **discover which experiences to split apart, when to suspend trust in its own predictions, which predictive conditions are causally actionable, and how to compress recurring patterns into reusable concepts**—without hardcoding domain-specific cognitive slots.

> **Archive Note**: ISLA v1 (the 2D binary-retina embodied prototype with `RelGraph`, `VisualFrontend`, `SymbolCortex`, interactive Pong/Sandbox demos, and full v1 evidence) is preserved verbatim on branch `v1`.
>
> **Authorship Disclosure**: The Rust codebase, tests, and technical specifications in this repository were primarily authored by Large Language Models (LLMs) under human direction covering research goals, architectural boundaries, and experimental design.

## Workspace Layout

- **`crates/isla-core`** (`2,198` frozen Stage 1–4 lines + `548` additive Stage 5 `state.rs` lines; `gate.rs`, `expr.rs`, `learner.rs`, `control.rs`, and `abstractor.rs` untouched since `3fa34ca`):
  - `gate.rs` (`124` L): second-order `EvidenceGate` (discounted Beta-LCB + symmetric dual-sided Page-CUSUM + paired Brier calibration).
  - `expr.rs` (`311` L): unified anonymous `FeaturePool` (observations + action lags) and Tier-1 think-only acyclic `ConceptPool` supporting `Xor`/`And`, Stage 2 `OpCall` bindings with empty-slot quota (`cap`), full transitive dependency closure (`eval_into`, `sync_pins`, `reaches` invalidation & acyclicity), and 80-tick residency.
  - `learner.rs` (`720` L): dual-drive (`surprise + unexplained variance`) signed-residual proposer with per-feature `feat_epoch` version boundaries (`tick + 1`), shadow purge & joint valid-window variance/gain for depth-2 nomination, bounded depth-2 subtree prospective competition (`Propose != Validate`), parent-baseline pruning/merge, and dual-use **Functional Self** (`P(error_M | phi)`) backed by at most one bounded immutable `PriorSnapshot` for stable partial-reversal localization and clean retirement.
  - `control.rs` (`373` L): plausibility-weighted frontier disagreement querying (`FrontierTracker`) and concept-aware closed-loop `CausalAgent` broadcasting transitive concept invalidations across reward and effect learners, with Tier-3 interventional subgoal planning over both raw bits and derived concepts.
  - `abstractor.rs` (`642` L): step-counted elementary arithmetic/quantifier AST, Tier-1 reusable `OpLibrary`, zero-error idle anti-unification, and diversity-preserving MDL + compute frontier (`Abstractor`).
  - `state.rs` (`548` L): deterministic recursive predictive state discovery (`StateMachineLearner`) starting from 1 equivalence class, refining via whole-shadow automata (`Shift`, `Latch`, `Toggle`, and traversed incoming-edge splits) over bounded multi-horizon futures (`H = 3`) and per-state conditional readouts (`HypothesisLearner`), minimizing via reachability + Moore bisimulation partition refinement, and strictly separating `query`, parameter-invariant `step_frozen`, and online learning.
- **`crates/isla-lab`**:
  - CLI subcommands: `verify`, `stage1` (`T1..T4a` on `20100..=20111`), `probes` (`D1..D3` on `20200..=20211`), `stage2` (`T5a`, `T4b`, `T5b`, `T5c`, `T5d` on `20300..=20311` + `D4` on `20400..=20411`), `stage3` (`T6..T9` on `20500..=20511` + `D5` on `20600..=20611`), `stage4` (`S4a..S4c` on `20900..=20911` + `D6` on `21000..=21011`), `stage5` (`R1..R5` on `23000..=23011`), `blind` (frozen-core `3fa34ca` diagnostic map `B1..B5` on `22000..=22011`), and `all`.

## Quick Run

```bash
cargo test --workspace -j 2 -- --test-threads=1
cargo run --release -j 2 -p isla-lab -- all
```

## Stage 1 Status (`docs/SPEC.md`)

- `verify`: **PASS** (read-only query & mid-run checkpoint byte parity across Stages 1–4 including active `PriorSnapshot`, transitive invalidation, zero credit on `prev_action = None`, zero false splits on white noise, zero disagreement on Noisy-TV).
- `T1` (Condition Split, 2-XOR, White Noise, 4-Variant Deception & Merge): **PASS** (`12/12` core, `12/12` recovery merge).
- `T2` (Unreceipted i.i.d. Lag `d=2 -> d=3` & Context-Gated Action): **PASS** (`12/12`).
- `T3` (Causal Subgoal vs Indicator Trap `Key + Light + Fake Switch + DropKey + Swap`): **PASS** (`12/12`, `0.000` late fake-switch rate, `1.000` pre/post-swap clear).
- `T4a` (Frontier Disagreement Active Query `49` & Noisy-TV Immunity): **PASS** (`12/12`, `0/12` wasted on Noisy-TV).
- Diagnostic Boundary Probes (`20200..=20211`, non-gating):
  - `D1` (3-bit Parity + 5 distractors via Tier-1 `ConceptPool`): `12/12` solved (`mean_acc = 1.000`, `12/12` pinned XOR concept).
  - `D2` (Alternating Deceiver `even_turn@1 == speaker@2` -> Shuffled): `12/12` initially locked onto spurious `even_turn`, `12/12` retracted `even_turn` and switched cleanly to `speaker` (`mean_acc = 1.000`).
  - `D3` (Key + Independently Toggleable Light, autonomous epistemic intervention): `4/12` autonomously chose `(TurnOffLight, OpenDoor)` and `4/4` resolved after 1 test; the remaining `8/12` expose an out-of-distribution action-effect generalization boundary on unobserved `(Key=1, TurnOffLight)` transitions.

## Stage 2 Status (`docs/SPEC-STAGE2.md`)

- `T5a` (Primitive Invention `RepeatSub == 0` -> `OpLibrary` -> Common-Factor Transfer): **PASS** (`12/12`, `1.000` extrapolation, `13.00x` search-evaluation reduction under reuse-first library prioritization vs cold start; see `docs/SPEC-STAGE2.md` for enumeration-order scope note).
- `T4b` (Autonomous Zero-Error Idle Compression & Active Falsification `49`, `121`/`143`, Square Decoy): **PASS** (`12/12`, `0` wasted on Noisy-TV, zero validation bypass on freshly compressed hypotheses).
- `T5b` (Strictly Frozen Wide Extrapolation `50..=500 \ {q2_n}` & Unlabeled `2..=48` Compute Selection): **PASS** (`12/12`, byte-exact frozen state verified; `1.000` on all `450` unseen points including primes, non-square semiprimes, and unseen keys in `121/143/169/221/247`; selects `v*v <= x` over `v < x` with `6.58x` measured VM step speedup using unlabeled `2..=48` compute profiling only).
- `T5c` (Incompressible Random Sequence Negative Control `2..=140`): **PASS** (`12/12`, `0` promoted ops, `0` validated rules).
- `T5d` (Polluted-Library Negative-Transfer Control with 3 irrelevant ops `Eq`, `Lt`, `Add == 0`): **PASS** (`12/12`, `1.000` unseen `50..=500 \ {121}` extrapolation, `6.13x` measured VM speedup, `mean_search_evals = 37,522`).
- Boundary Probe `D4` (`20400..=20411`, strict cold-start without prior `OpLibrary`): `12/12` solved (`mean_extrap = 1.000` on unseen `50..=200 \ {121}`) at `1.84x` higher search evaluation cost (`16,900` vs `9,194` with library transfer).

## Stage 3 Status (`docs/SPEC-STAGE3.md`)

- `T6` (Stage 2 `OpLibrary` Transfer into `CausalAgent` Control, strictly aligned train `a <= 60`, unseen `70..=500`): **PASS** (`12/12`, `mean_transfer = 1.000`, `prop = 0.958` vs empty-library raw binary bits `mean = 0.500`, `prop = 0.000`).
- `T7` (Local Context Reversal `ctx == 1`, Unaffected `ctx == 0` Preservation & Recovery — Zero Manual XOR): **PASS** (`12/12`, unseen `70..=500` means `p1 = 1.000`, `ctx0 = 1.000`, `ctx1_rev = 1.000`, `p3_rec = 1.000`).
- `T8` (Recursive Concept Composition `T8a` & Derived-Concept XOR-Lock Subgoal `T8b`): **PASS** (`T8a`: `12/12`, unseen `100..=850` `mean_rec = 1.000`, `prop = 1.000` with transitive pinning `>= 3` vs non-recursive control `0.500`, `prop = 0.000`; `T8b`: `12/12`, `clear = 1.000`, `fake = 0.000`).
- `T9` (Multi-Op Negative-Transfer Immunity with `12` Irrelevant Ops > `12` Concept Slots): **PASS** (`T9a`: `12/12`, `mean = 1.000` on unseen `70..=500` with useful op at shuffled slot among `13` ops; `T9b`: `10/12`, `mean = 0.925` on 3-bit raw parity despite `12` irrelevant ops — seed `20503` recovered `0.527 -> 1.000` under P0 `OpCall` cap while `20507`/`20511` missed in 2,400 steps under fixed 50/50 rotation).
- Boundary Probe `D5` (`20600..=20611`, `T7` local reversal under `10%` stochastic training reward noise): `10/12` full pass on noiseless unseen `70..=500` (`p1 = 0.917`, `ctx0 = 1.000`, `ctx1_rev = 1.000`, `p3_rec = 1.000`; seeds `20604`/`20610` missed `OpCall` in noisy Phase 1 and recovered to `1.000` in Phases 2 & 3).

## Stage 4 Round 1 Status (`docs/SPEC-STAGE4.md`)

- `S4a` (P0 Identity Consistency & 24 Non-Constant Pairwise-Distinct Distractors on `20900..=20911`): **PASS** (`S4a-transfer`: `12/12`, `mean = 1.000`, `prop = 1.000` on unseen `70..=500`; `S4a-parity`: `12/12`, `mean = 1.000` on 3-bit raw parity).
- `S4b` (P1 Every-20-Step Mid-Reversal `ctx == 0` Preservation Trajectory on `20900..=20911`): **PASS** (`11/12`, `c1_susp = 12/12` all triggered by step `40`; means: `t20 = 0.750`, `t40 = 1.000` with `prop = 1.00` on `12/12`, `t60..=1400 mean = 0.997`, `min = 0.958`, `min_prop = 0.958`; seed `20904` had a transient mid-phase dip `min = 0.500, min_prop = 0.50` while still reaching `mean = 0.967` and `1.00` endpoints).
- `S4c` (P1 Clean `PriorSnapshot` Retirement on Global Flip & Local Recovery Merge on `20900..=20911`): **PASS** (`12/12`, `prior_active = false`, `acc = 1.000`, post-recovery `active_splits = 1`).
- Boundary Probe `D6` (`21000..=21011`, `S4b` trajectory under `10%` stochastic training reward noise): `end_ok = 12/12`, `t60..=1400 mean = 0.912`, yet `c1_susp = 0/12`, `full_ok = 0/12` — exposing a crisp stochastic-noise boundary where single-HCE snapshot capture (`cw >= 0.65`, `brier_ema <= 0.15`) collides with Phase-1 random flips.

## Frozen-Core Blind Probe Map (`docs/BLIND-PROBE.md`, Core Frozen at `3fa34ca`)

Non-gating out-of-distribution capability & epistemic-boundary map across five never-designed-for law families (`22000..=22011`, zero edits to `crates/isla-core/`):

- **Solved OOD**: `B2a` 3-bit majority (`1.000`, `hce = 0.000`), `B4a` binary order `n0 < n1` (`12/12 = 1.000` transfer & control), `B4b` ternary ascending `n0 < n1 < n2` via autonomous `And(Lt, Lt)` composition (`12/12 = 1.000` vs raw binary bits `0.520`), and `B5` asynchronous 2-law drift (`p1 = 1.000`, unaffected `B` `0.976`, `end = 1.000`, `mid_hce = 0.008`, though `B` dipped to `0.782` during overlapping double flip).
- **Partial expressive ceilings**: `B2b` 5-bit majority (`0.819`, calibrated `hce = 0.007`), `B2c` exact count `sum == 2` (`0.747`, `hce = 0.025`, `brier = 0.181`, yet `rot_flag = 0/12` — no persistent representation-insufficiency alarm).
- **Hard architectural walls & epistemic behavior**: `B1a` unobserved `t % 3 == 0` (`0/12` splits, `hce = 0.000`), `B3a` hidden 2-state parity FSM (`0/12` splits, `hce = 0.000`), `B3b` hidden 3-state ring control (`clear = 0.160` vs random `0.176`, `prop = 0.000`), `B4c` direct arity-3 `n0 + n1 == n2` (`abstain = 1.000`, `hce = 0.000`), and `B1b` non-zero remainder `n % 5 == 2` (`abstain = 0.833`, `validated = 1/12`, `hce = 0.063` — exposing that `Abstractor` can validate a correlated partial proxy `Not(n % 5 == 0) && ...` as a deterministic rule).

## Stage 5 Status (`docs/SPEC-STAGE5.md`, Additive `state.rs`, Unseen Seeds `23000..=23011`)

- `verify` (`stage5_state`): **PASS** (read-only `query`, parameter-invariant `step_frozen` via `model_bytes()` while `cur_q` advances, mid-run checkpoint byte parity, zero credit on `prev_act = None`).
- `R1` (Period-3 `100100...` Observed & Autonomous Feedback-Free Self-Rollout): **PASS** (`12/12`, exact `n_states = 3`, `obs = 1.000`, `auto = 1.000`).
- `R2` (3rd-Order de Bruijn `00010111...`, Zero 1-Step & 2-Step Marginal Gain, Unlocked via `H = 3`): **PASS** (`12/12`, exact `n_states = 8`, `obs = 1.000`, `auto = 1.000`).
- `R3` (Hidden 2-State Parity Automaton + 3 Distractors, 300-Step Feedback-Free Rollout): **PASS** (`10/12`, `mean_rollout300 = 0.921`; 10 passing seeds hit `300/300` with `n_states = 2`; 2 failing seeds `23001`/`23006` abstained cleanly at `n_states = 1`).
- `R4` (Aliased Delayed-Cue Control — 2-Step Corridor, Identical Junction Obs, Opposite Actions; Memoryless Ceiling `0.500`): **PASS** (`10/12`, `mean_clear = 1.000` and `prop = 1.00` across `12/12`; seeds `23002`/`23008` cleared `1.000` with `5` and `7` states, exceeding the `<= 4` parsimony cap).
- `R5` (Spurious State Immunity: White Noise + Period-3 Mixed Distractors + Moore Bisimulation Collapse): **PASS** (`11/12`; `12/12` white noise stayed `n_states = 1`, `11/12` mixed stream hit `n_states = 3, acc = 1.000`, `12/12` collapsed `3 -> 1` on constant-0 regime shift).

## Specifications

See [docs/SPEC.md](docs/SPEC.md) (Stage 1), [docs/SPEC-STAGE2.md](docs/SPEC-STAGE2.md) (Stage 2), [docs/SPEC-STAGE3.md](docs/SPEC-STAGE3.md) (Stage 3), [docs/SPEC-STAGE4.md](docs/SPEC-STAGE4.md) (Stage 4 Round 1), [docs/BLIND-PROBE.md](docs/BLIND-PROBE.md) (Frozen-Core Blind Probe Map), and [docs/SPEC-STAGE5.md](docs/SPEC-STAGE5.md) (Stage 5 Recursive State Discovery).
