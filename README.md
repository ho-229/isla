# ISLA v2 (Online Hypothesis Discovery & Functional Self-Monitoring)

ISLA v2 is a backpropagation-free online learning prototype investigating how an agent can **discover which experiences to split apart, when to suspend trust in its own predictions, which predictive conditions are causally actionable, and how to compress recurring patterns into reusable concepts**—without hardcoding domain-specific cognitive slots.

> **Archive Note**: ISLA v1 (the 2D binary-retina embodied prototype with `RelGraph`, `VisualFrontend`, `SymbolCortex`, interactive Pong/Sandbox demos, and full v1 evidence) is preserved verbatim on branch `v1`.
>
> **Authorship Disclosure**: The Rust codebase, tests, and technical specifications in this repository were primarily authored by Large Language Models (LLMs) under human direction covering research goals, architectural boundaries, and experimental design.

## Workspace Layout

- **`crates/isla-core`** (`2,198` frozen Stage 1–4 lines + `1,018` frozen Stage 5.1 `state.rs` lines + `1,597` frozen Stage 6 `transducer/` lines + `5,673` frozen Stage 8.1 `relation/` lines + `112` frozen Stage 8.1 `value_probe.rs` lines; `gate.rs`, `expr.rs`, `learner.rs`, `control.rs`, and `abstractor.rs` untouched since `3fa34ca`; `state.rs` untouched since `2e828b9`; `transducer/` untouched since `e443f89`; `relation/` & `value_probe.rs` untouched since `8e85f32`):
  - `gate.rs` (`124` L): second-order `EvidenceGate` (discounted Beta-LCB + symmetric dual-sided Page-CUSUM + paired Brier calibration).
  - `expr.rs` (`311` L): unified anonymous `FeaturePool` (observations + action lags) and Tier-1 think-only acyclic `ConceptPool` supporting `Xor`/`And`, Stage 2 `OpCall` bindings with empty-slot quota (`cap`), full transitive dependency closure (`eval_into`, `sync_pins`, `reaches` invalidation & acyclicity), and 80-tick residency.
  - `learner.rs` (`720` L): dual-drive (`surprise + unexplained variance`) signed-residual proposer with per-feature `feat_epoch` version boundaries (`tick + 1`), shadow purge & joint valid-window variance/gain for depth-2 nomination, bounded depth-2 subtree prospective competition (`Propose != Validate`), parent-baseline pruning/merge, and dual-use **Functional Self** (`P(error_M | phi)`) backed by at most one bounded immutable `PriorSnapshot` for stable partial-reversal localization and clean retirement.
  - `control.rs` (`373` L): plausibility-weighted frontier disagreement querying (`FrontierTracker`) and concept-aware closed-loop `CausalAgent` broadcasting transitive concept invalidations across reward and effect learners, with Tier-3 interventional subgoal planning over both raw bits and derived concepts.
  - `abstractor.rs` (`642` L): step-counted elementary arithmetic/quantifier AST, Tier-1 reusable `OpLibrary`, zero-error idle anti-unification, and diversity-preserving MDL + compute frontier (`Abstractor`).
  - `state.rs` (`1,018` L, frozen at `2e828b9`): deterministic recursive predictive state discovery (`StateMachineLearner`) starting from 1 equivalence class, refining via a complete bit-symmetric 2-state local refinement basis plus stratified incoming-edge splits and outgoing rewires, validating shadows prospectively with paired Brier-advantage LCB against matched-age baselines (`H <= 3`, issue-time snapshots, lexicographic non-regression `ro > h=0 > h=1 > h=2`), learning episode start `init_q`, minimizing with separated reachability pruning and Moore bisimulation merge, and strictly aligning read-only `query == step_frozen`.
  - `transducer/` (`graph.rs` `433` L + `mod.rs` `1,164` L, frozen at `e443f89`): unified action-conditioned predictive transducer (`UnifiedAgent`) over joint input `u_t = [obs_t, one_hot(prev_act_{t-1})]` uniting a single per-state world model `(graph, heads, readouts)`, one shared `FeaturePool`/`ConceptPool` (`OpLibrary` composition), agent-level Functional Self (`self_err`) + bounded immutable `TransducerPrior` snapshot (`prior_cooldown = 320` on global `dead` retirement), and read-only 2-step subgoal planning through both observable `effect_learners` and learned hidden-state transitions `G(q, u)`.
  - `relation/` (`affine.rs` `181` L, `concept.rs` `571` L, `evidence.rs` `317` L, `metric.rs` `606` L, `mode_graph.rs` `301` L, `screen.rs` `269` L, `telemetry.rs` `192` L, `use_site.rs` `1,299` L, `mod.rs` `1,937` L) & `value_probe.rs` (`112` L, frozen at `8e85f32`): unified revocable relational hypotheses (`RelationAgent`) adding prequential `OnlineZNorm` + $O(d)$ cross-mode residual-input covariance screening (`ModeScreener`, 75% top-screened / 25% random exploration nomination into fresh `n = 0` `ModeShadow`s), continuous linear shadow & live `Perm::Predict`-capped discovery bridge (`BinShadowSlot` / `bin_cont`, never bypassing concept-gated `Perm::Act`), `origin_mode` concept provenance & class-balanced `SampleRing`, continuous-response-aware four-state interventional equivalence (`cont_resp` + post-revocation slow-track reset), calibrated `init_q` warmup, and standalone paired shadow-fork `LearningValueProbe` measuring $V_{\text{learning}}(H, k)$ across `[32, 128, 256, 512]` (incomplete horizons `None`).
- **`crates/isla-lab`**:
  - CLI subcommands: `verify`, `stage1` (`T1..T4a` on `20100..=20111`), `probes` (`D1..D3` on `20200..=20211`), `stage2` (`T5a`, `T4b`, `T5b`, `T5c`, `T5d` on `20300..=20311` + `D4` on `20400..=20411`), `stage3` (`T6..T9` on `20500..=20511` + `D5` on `20600..=20611`), `stage4` (`S4a..S4c` on `20900..=20911` + `D6` on `21000..=21011`), `stage5` (`R1..R8` on 24 unseen seeds `24000..=24023`), `stage6` (`U1..U6` on 24 unseen seeds `25000..=25023`), `stage7` (`M0..M3` on 24 unseen seeds `26000..=26023`), `stage7_1` (`S71-E1`, `S71-E2`, `M4a..M4c` on 24 unseen seeds `27000..=27023`), `stage8_0` (`S80-A..S80-E` + `C2-cold` diagnostic on 24 unseen seeds `28000..=28023`), `stage8_1` (`S81-A..S81-D` on 24 unseen seeds `28500..=28523`), `blind` (frozen-core `3fa34ca` diagnostic map `B1..B5` on `22000..=22011`), and `all`.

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

## Stage 5 Exploratory Record (`docs/SPEC-STAGE5.md`, `0d7912b` / `bd8a870`)

- Original `0d7912b` pre-registration (`PROMOTE_AUTH = 0.35`, `MAX_SHADOWS = 4`) **FAILED** `R2` (`0/12` and `0/60`) because `EvidenceGate`'s `GAMMA = 0.985` forgetting caps a 75% signal near `~0.302–0.323`.
- Commit `bd8a870` (`PROMOTE_AUTH = 0.30`, `MAX_SHADOWS = 6`) achieved `R1..R5` pass on `23000..=23011` (`12/12, 12/12, 10/12, 10/12, 11/12`), but independent audit exposed spec modification, polarity bias (`0/60` on bit-inverted `R3`), missing learned `init_q` (`29/59` inverted post-reset), `R5(c)` reachability-pruning conflation (`12/12` even with bisimulation off), `query`/`step_frozen` timing mismatch, and mutated delayed-horizon reads. Recorded strictly as **exploratory**.

## Stage 5.1 Confirmatory Status (`docs/SPEC-STAGE5.1.md`, Frozen at `2e828b9`, 24 Unseen Seeds `24000..=24023`)

Zero edits to `crates/isla-core/` or `docs/SPEC-STAGE5.1.md` after freeze commit `2e828b9`:

- `verify` (`stage5_state`): **PASS** (`query(obs, act) == clone.step_frozen(obs, act)`, read-only `query`, parameter-invariant `step_frozen`, mid-run checkpoint parity, zero credit on `prev_act = None`).
- `R1` (Period-3 `100100...` Observed & Autonomous Self-Rollout): **PASS** (`24/24`, `obs = 1.000`, `auto = 1.000`, exact `n_states = 3`).
- `R2` (3rd-Order de Bruijn `00010111...` + `H = 1` Necessity Ablation): **FAIL** (`18/24` vs `>= 19/24` gate, `obs = 0.964`, `auto = 0.924`; `H = 1` ablation `0/24`, `auto = 0.750` — misses `24003/24009/24013/24015/24018/24019` stopped in 2/4/5/6-state basins after `Osc2` took an early 1-step `0.75` shortcut; gate kept `FAIL` without post-hoc tuning).
- `R3` (Hidden 2-State Parity, 300-Step Feedback-Free Rollout): **PASS** (`24/24`, `mean_rollout300 = 1.000`, exact `n_states = 2`).
- `R4` (Aliased Delayed-Cue Control, Memoryless Ceiling `0.500`): **PASS** (`23/24`, `mean_clear = 0.981`; only `24021` missed at `0.550`).
- `R5` (White-Noise Zero-Spike Immunity + Mixed Distractors + Pure All-Reachable Moore Bisimulation + Ablation): **PASS** (`24/24` all-3: `24/24` white noise had `max_states_seen == 1`, `24/24` mixed hit `3` states `1.000`, `24/24` collapsed `3 -> 1` with `delta_bisim >= 2, delta_pruned == 0`; paired ablation `enable_bisim = false` collapsed `0/24`).
- `R6` (Encoding Symmetry: Bit Inversion + Feature Permutation + Action Swap): **PASS** (`24/24` inverted+permuted parity `mean = 1.000`; `22/24` inverted+permuted+action-swapped control `mean = 0.960`, misses `24006/24018`).
- `R7` (Multi-Episode State Initialization Reuse via `reset_runtime`, Inverted+Permuted Parity): **PASS** (`24/24`, `mean_post_reset = 1.000`, exact `n_states = 2`).
- `R8a` (Independently Generated Random Minimal Non-Memoryless 2-State DFAs): **PASS** (`24/24`, `mean_acc = 1.000` vs `0.703` memoryless ceiling, exact `n_states = 2`).
- `R8b` (Independently Generated Random Minimal Non-Memoryless 3-State DFAs — Honest Diagnostic): `8/24` exact (`>= 0.99`), `mean_acc = 0.876` (vs `0.759` memoryless ceiling), mapping the greedy 1-move structural valley and `Z_3`-like obstruction boundary.

## Stage 6 Confirmatory Status (`docs/SPEC-STAGE6.md`, Frozen at `e443f89`, 24 Unseen Seeds `25000..=25023`)

Zero edits to `crates/isla-core/` or `docs/SPEC-STAGE6.md` after freeze commit `e443f89`:

- `verify` (`stage6_unified`): **PASS** (`query_pred == step_pred_frozen`, `query_action_num == select_action_frozen`, read-only byte invariance, parameter-invariant `model_bytes()` across frozen rollouts, mid-run checkpoint byte parity, zero credit on `prev_act = None`).
- `U1` (Action-Driven Involution `Toggle-Lamp` $f^2 = \mathrm{id}$ + Fake Button + Action/Obs Permutation & Polarity Inversion): **PASS** (`23/24` vs `>= 20/24` gate, means: `rew = 158.3/160`, `fake = 1.67`, `flips_back = 80.0`; single miss `25006` had `rew = 120/160, fake = 40, flips_back = 80, st = 2`).
- `U2` (Invisible Key + Visible Fake Switch + DropKey + Action Swap): **PASS** (`p1 = 24/24` vs `>= 20/24`, `mean = 40.0/40, fake = 0.00`; `p2_swap = 23/24` vs `>= 19/24`, `mean = 40.0/40, fake = 1.67`; single miss `25017` still achieved `40/40` clears with `40` extra decoy taps in a 3-state model).
- `U3` (Unified Functional Self + Recursive Hidden Parity Mid-Reversal Preservation): **PASS** (`24/24` vs `>= 20/24`, `mid = (mean = 1.000, min = 1.000)`, `end = (1.000, 1.000)`, `24/24` exact `2 -> 2` states, `24/24` suspension on `ctx == 1` and clean `TransducerPrior` retirement).
- `U4` (Hidden Mode Lock $f^2 = \mathrm{id}$ × Stage 2 `OpLibrary` Composition on Unseen `70..=500`): **PASS** (`20/24` vs `>= 19/24`, means: `rew = 104.7/120`, `fake = 29.96`, `flips_back = 51.7`; misses `25000/25003/25013/25015`).
- `U5` (Observation-Driven Aliased Control + Encoding Symmetry in `UnifiedAgent`): **FAIL** (`18/24` vs `>= 19/24` gate, `mean_clear = 0.875` vs `0.500` memoryless ceiling; misses `25006/25008/25012/25015/25017/25018` in `2–4` state basins at `0.46–0.58`, exposing the sample-efficiency cost of expanding the joint transition alphabet `obs_dim + num_actions` when actions do not affect the hidden cue; gate kept `FAIL` without post-hoc tuning).
- `U6` (Interactive White-Noise Zero-Spike Immunity & Pure Bisimulation + Ablation): **FAIL** (`21/24` passed both `a+b` vs `>= 20/24`: `a_zero_spike = 24/24` with `max_states_seen == 1`, `b_pure_bisim = 21/24`; missed only the `enable_bisim = false` ablation cap by 1 seed at `3/24` vs `<= 2/24` because seeds `25012/25014/25020` promoted a transient rewire shadow during the constant-`0` phase and dropped states via reachability pruning `dp = 2..3`; gate kept `FAIL` without post-hoc tuning).

## Stage 7 Confirmatory Status (`docs/SPEC-STAGE7.md`, Frozen at `a9c2f94`, 24 Unseen Seeds `26000..=26023`)

Zero edits to `crates/isla-core/` or `docs/SPEC-STAGE7.md` after freeze commit `a9c2f94`:

- `verify` (`stage7_relation`): **PASS** (`query == step_frozen`, `query_action == select_action_frozen`, read-only byte invariance, parameter-invariant `model_bytes()`, mid-run checkpoint byte parity, zero action credit on `prev_act = None`).
- `M0` (Continuous Variable Binding, `10x` Out-of-Range Extrapolation, Zero-Shot Frozen Composition $F_d(F_c(x)) = x + 2(d - c)$, Local Mode Revocation & Continuous White Noise): **PASS** (`22/24` vs `>= 20/24` gate; paired ablations `no_latch = 0/24`, `no_modes = 0/24`; continuous white noise `24/24` zero false promotions & `max_modes_seen == 1`; only `26004` missed latch and `26023` missed mode split in 600 eps).
- `M1` (Learned Diagonal-Metric Continuous Predicates in 8D with 6 Noise Dims + White-Noise Immunity): **PASS** (`24/24` vs `>= 20/24`; `M1a` 2D disk `mean = 0.986` with `DiagBall` selected `24/24` vs paired isotropic 8D baseline `mean = 0.538` and `0/24 >= 0.90`; `M1b` rotated 2D oblique halfspace `mean = 0.987`; `M1c` 8D continuous white noise `24/24` zero false promotions).
- `M2` (Reward-Free Signed Vector-Residual Hidden Dynamics Discovery + `scalar_surprise_only` Ablation): **FAIL** (main signed vector-residual agent achieved **`24/24`**, `dir_acc = 1.000`, `rmse = 0.0021`, `wn_zero_spike = 24/24`, but the `scalar_surprise_only` ablation promoted `>= 2` modes on **`5/24`** seeds vs `<= 1/24` cap because finite-sample online mean drift around `0` momentarily breaks the exact symmetry of $\|\Delta x_t - \widehat{\Delta x}_t\|$; gate kept `FAIL` verbatim without post-hoc tuning).
- `M3` (Interventional Equivalence Protection, `Unknown` Gate, Action-Permutation Symmetry & Pure Merge Retention): **PASS** (`M3a` Stage 6 P0 closed-loop anti-forgetting **`24/24`**, `acc = 1.000`, **`0` false merges**, **`24/24` validated action-swap symmetries**; `M3b` epistemic `Unknown` gate **`24/24`**, `147` merge blocks, `24/24` exact probe & Branch A/B resolution; `M3c` true redundancy pure bisimulation collapse **`24/24`** with `enable_bisim = false` collapsing **`0/24`**).

## Stage 7.1 Confirmatory Status (`docs/SPEC-STAGE7.1.md`, Frozen at `09fdb7e`, 24 Unseen Seeds `27000..=27023`)

Zero edits to `crates/isla-core/` or `docs/SPEC-STAGE7.1.md` after freeze commit `09fdb7e` (historical Stage 7 `a9c2f94` / `2b06866` record above preserved verbatim):

- `verify` (`stage7_1_lifecycle`): **PASS** (single-update-per-sample on promotion, `1e-3x` & `1e+3x` target-scaling invariance, zero `Think` prediction leakage, counterfactual `PlanGate` zero-credit on wrong preparation action, continuous `query_action == select_action_frozen` & `model_bytes()` invariance).
- `S71-E1` (6-Order-of-Magnitude Scale Invariance `1e-3x / 1e+3x` & Scalar-Surprise Reference Decomposition): **PASS** (`24/24` pass BOTH `1e-3x` and `1e+3x`, `nrmse_lo = 0.0012`, `nrmse_hi = 0.0010`; `zero_center = 0/24` vs `dyn_mean_scalar = 1/24`, `2D_out = 24/24`).
- `S71-E2` (Four-Quadrant Equivalence: Bilateral Missing, Unilateral Missing, 25% Noise Real Diff, Fair Coin Redundancy): **PASS** (`bilateral = 24/24` zero false merges at 0 & 5 visits; `unilateral = 24/24` `Unknown` block + probe + Branch A/B; `worldA_25pct = 24/24`, `acc = 1.000`, `0` false merges; `worldB_coin = 24/24` pure bisimulation recovery with `bisim_off = 0/24`).
- `M4a` (Continuous Relation Directly Drives Action Selection $a^* = \mathbf{1}[x > 0]$, Pure Reward Feedback): **PASS** (`24/24`, `acc = 1.000`, `cov = 1.000`, counterfactual `(x, -x)` flip `= 1.000`).
- `M4b` (Latched Continuous Variable × Continuous Geometry Drives Action $a^* = \mathbf{1}[x > c]$, `10..=20` Step Delay & `5x` Out-of-Range): **PASS** (`24/24`, `in = 0.983`, `oo = 0.985`, `(x, c)` swap flip `= 0.970`; `no_latch = 0/24`).
- `M4c` (Reuse of Learned `Latch(c)` + `GeoPredicate(x > c)` Inside Hidden-Mode Control $a^* = \mathbf{1}[x > c] \oplus q$): **PASS** (`24/24`, `q0 = 0.987`, `q1 = 0.987`, `swap_flip = 0.972`, `mode_flip = 1.000`; honest non-gating zero-curriculum single-stage diagnostic `M4c-cold = 0/24`, documenting the exact triple-XOR zero-marginal-gain boundary).

## Stage 8.0 Confirmatory Status (`docs/SPEC-STAGE8.0.md`, Frozen at `05a54cb`, 24 Unseen Seeds `28000..=28023`)

Zero edits to `crates/isla-core/` or `docs/SPEC-STAGE8.0.md` after freeze commit `05a54cb` (historical Stage 7 & Stage 7.1 records above preserved verbatim):

- `verify` (`stage8_0_coexistence`): **PASS** (`9/9` checks; graph-shrink flush of `init_probes` & `latch_shadows`, `TransKey` stability across concept import, strict `Perm::Think` on imported concepts, multi-concept retention, and frozen `query_action == select_action_frozen` & `model_bytes()` parity).
- `S80-A` (Negative Transfer Recovery, Action Swap Reuse & Fast Return $x_0 \to x_1 \to x_0$): **PASS** (`23/24` vs `>= 20/24` gate; means: `p1 = 0.989`, `swap = 0.992` with `24/24` reusing the existing frozen concept, `p2 = 0.989` vs Stage 7.1's `0.126`, `p3 = 0.988`; return speedup: `23/24` library reactivations, `77.6` vs `327.6` steps-to-85%, `0.0` vs `231.8` geo shadow evals; single miss `28020` still hit `0.980` and `geo = 0` via deduplicated binding instead of `reverify`).
- `S80-B` (Short-Curriculum `600 ep M4b -> 1400 ep M4c` Without Manual Locking + Paired `allow_concept_freeze = false` Ablation): **PASS** (`main = 23/24` vs `>= 19/24`, means: `q0 = 0.960`, `q1 = 0.967`, `oo = 0.971`, `sf = 0.930`, `mf = 0.999`; paired `no_freeze = 1/24` vs `<= 6/24` cap; single miss `28016` reached `q0 = 0.880, q1 = 0.940, oo = 0.960`).
- `S80-C` (Multi-Relation Coexistence & Interleaved Context Selection): **PASS** (`C1 = 23/24` vs `>= 20/24`, means: `ctx0 = 0.988`, `ctx1 = 0.987`, counterfactual `ctx`-flip `= 0.970`; single miss `28008` reached `ctx0 = 0.970, ctx1 = 0.960, cf = 0.880`; honest non-gating zero-curriculum diagnostic `C2-cold DIAG = 2/24`, quantifying the diagonal-hyperplane conditional-invisibility boundary targeted by Stage 8.1).
- `S80-D` (Version-Immutable Concept Evolution `v1 -> v2` & Per-Use-Site Isolation on $x_0 > 0.0$ vs $x_0 > 2.5$): **FAIL** (`16/24` vs `>= 18/24` gate; means: `r0 = 0.971`, `r1 = 0.877`, critical disagreement strip `x_0 ∈ (0.4, 2.1)`: `strip0 = 0.958`, `strip1 = 0.750`, `cf = 0.750`, `evolved_lineage = 17/24`; `5/8` misses stayed at `modes = 1` because the unsplit marginal Brier gap between $x_0 > 0$ and $x_0 > 2.5$ is only `0.031` across all steps, while `28012` achieved `1.000/1.000` via a fresh `DiagBall`, `28008` evolved late near step `3100`, and `28022` stayed on 1 concept; gate kept `FAIL` verbatim without post-hoc tuning).
- `S80-E` (Cross-Task Library Reuse Speedup & Anti-Negative-Transfer Under 10 Orthogonal Distractors): **PASS** (`E1 = 23/24` vs `>= 20/24`, `70.8` vs `326.8` steps-to-85%, `2.5` vs `374.9` geo shadow evals, honest `686.7` dormant `reverify` evals; `E2 = 22/24` vs `>= 20/24`, `acc = 0.955`, `steps_ratio = 1.05x <= 1.35x`; `E3 = 24/24` vs `>= 23/24`, `0/24` false activations on white noise).

## Stage 8.1 Confirmatory Status (`docs/SPEC-STAGE8.1.md`, Frozen at `8e85f32`, 24 Unseen Seeds `28500..=28523`)

Zero edits to `crates/isla-core/`, `crates/isla-lab/src/verify.rs`, or `docs/SPEC-STAGE8.1.md` after freeze commit `8e85f32` (historical Stage 7, Stage 7.1, and Stage 8.0 records above preserved verbatim; non-regression re-runs of `stage7_1` and `stage8_0` on `8e85f32` both pass `5/5`, including `M4c-cold DIAG = 23/24` on `27000..=27023`, `C2-cold DIAG = 24/24` and `S80-D = 20/24` on `28000..=28023`):

- `verify` (`stage8_1_visibility`): **PASS** (`10/10` checks; opposite-slope `Distinguishable` guard + fair-coin `2 -> 1` collapse with `bisim_off = 2`, `ModeScreener` continuous white-noise silence, `bin_cont` strictly `Perm::Predict`-only with `query == step_frozen` / `query_action` invariance / `model_bytes()` parity, and `LearningValueProbe` fork isolation + incomplete-horizon `None`).
- `S81-A` (`M4c-cold` Zero-Curriculum Discovery Ladder + Continuous White-Noise Immunity + Discrete 3-XOR Falsification Boundary): **PASS** (`M4c-cold = 24/24` vs `>= 19/24` gate, means: `q0 = 0.976`, `q1 = 0.979`, `5x OOR = 0.988`, `(x, c)` swap flip `= 0.958`, mode flip `= 1.000`, autonomous ordering `ep_mode < ep_latch < ep_concept` on `24/24`; continuous white noise `= 23/24` vs `>= 23/24` gate; discrete 3-XOR boundary `= 0/24` vs `<= 2/24` cap).
- `S81-B` (Continuous-Response Interventional Equivalence & Fair-Coin Collapse): **PASS** (`opposite_slopes = 24/24` vs `>= 20/24`, `acc = 0.989`, **`0` false merges** across all 24 seeds; fair-coin collapse `collapse_on = 23/24` vs `>= 19/24`, single miss `28510` stayed at 2 modes, vs paired `collapse_off = 0/24` vs `<= 2/24`).
- `S81-C` (Cold Multi-Relation Coexistence `C2-cold` & Version-Immutable Concept Evolution `v1 -> v2`): **FAIL** (`C2-cold = 24/24` vs `>= 19/24`, means: `ctx0 = 0.993`, `ctx1 = 0.991`; `Evol = 18/24` vs `>= 19/24` gate, means: `r0 = 0.993`, `r1 = 0.953`, `strip0 = 1.000`, `strip1 = 0.917`, `cf = 0.917`, `modes = 2` on `24/24` — `3/6` misses (`28501/28505/28515`) achieved full `0.95–1.00` behavioral accuracy & `1.00/1.00` strip separation via a fresh multi-dim `Halfspace` (`evolved = false`) rather than explicit `parent = Some(v1)` lineage, `28504` evolved with `strip = 1.00/1.00` yet `r1 = 0.75`, and `28508/28512` retained `v1` at `ctx = 1`; gate kept `FAIL` verbatim without post-hoc tuning).
- `S81-D` (Paired Shadow-Fork Learning-Value Probe $V_{\text{learning}}(H, k)$ on `M4c-cold`): **PASS** (`CaseB H_true = 19/24` vs `>= 19/24`, showing the exact multi-horizon trajectory `g32 = -0.0333 -> g128 = -0.0053 -> g256 = +0.0160 -> g512 = +0.0757` as downstream latch & concept discovery unlock; `CaseC H_decoy = 24/24` vs `>= 22/24`, `g512 = -0.0010`, zero false positives; incomplete-horizon `Unknown = 24/24`).

## Specifications

See [docs/SPEC.md](docs/SPEC.md) (Stage 1), [docs/SPEC-STAGE2.md](docs/SPEC-STAGE2.md) (Stage 2), [docs/SPEC-STAGE3.md](docs/SPEC-STAGE3.md) (Stage 3), [docs/SPEC-STAGE4.md](docs/SPEC-STAGE4.md) (Stage 4 Round 1), [docs/BLIND-PROBE.md](docs/BLIND-PROBE.md) (Frozen-Core Blind Probe Map), [docs/SPEC-STAGE5.md](docs/SPEC-STAGE5.md) (Stage 5 Exploratory Record), [docs/SPEC-STAGE5.1.md](docs/SPEC-STAGE5.1.md) (Stage 5.1 Frozen Pre-Registration), [docs/SPEC-STAGE6.md](docs/SPEC-STAGE6.md) (Stage 6 Frozen Pre-Registration), [docs/SPEC-STAGE7.md](docs/SPEC-STAGE7.md) (Stage 7 Frozen Pre-Registration), [docs/SPEC-STAGE7.1.md](docs/SPEC-STAGE7.1.md) (Stage 7.1 Frozen Pre-Registration), [docs/SPEC-STAGE8.0.md](docs/SPEC-STAGE8.0.md) (Stage 8.0 Frozen Pre-Registration), and [docs/SPEC-STAGE8.1.md](docs/SPEC-STAGE8.1.md) (Stage 8.1 Frozen Pre-Registration).
