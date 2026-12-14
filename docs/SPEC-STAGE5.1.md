# ISLA v2 Stage 5.1 Specification and Pre-Registration: Symmetry, Initialization, Pure Bisimulation & Random Automata (`R1..R8`)

> **Historical Accounting (Stage 5 Exploratory Record)**:
> - Commit `0d7912b` froze `docs/SPEC-STAGE5.md` with `PROMOTE_AUTH = 0.35` and `MAX_SHADOWS = 4`. Under those original parameters, `R2` (`00010111`) fails `0/12` (and `0/60` on external seeds) because `EvidenceGate`'s discounted forgetting (`GAMMA = 0.985`, `N_max ≈ 66.7`) caps a true 75% Bernoulli signal at steady-state authority `~0.302–0.323`.
> - Commit `bd8a870` modified `SPEC-STAGE5.md` (`PROMOTE_AUTH = 0.30`, `MAX_SHADOWS = 6`, Moore refinement) during dev testing prior to running `23000..=23011`, and independent audit further uncovered: (1) polarity bias (`0/60` on bit-inverted `R3` due to 1-triggered `Shift`/`Latch`/`Toggle` templates), (2) missing learned `init_q` (`29/59` vs `30/59` inverted phase after `reset_runtime()`), (3) `R5(c)` conflating reachability pruning with bisimulation merge (passing `12/12` even with bisimulation disabled), (4) `query` vs `step_frozen` transition timing mismatch, and (5) delayed multi-horizon heads reading mutated rather than issue-time snapshots.
> - **Accordingly, Stage 5 (`bd8a870`) is recorded strictly as an exploratory prototype, and the `0d7912b` `PROMOTE_AUTH = 0.35` failure on `R2` remains on record.**
>
> **Strict Pre-Registration Protocol (Stage 5.1)**:
> - `crates/isla-core/src/state.rs` and this file (`docs/SPEC-STAGE5.1.md`) are **frozen together in Commit 1** after dev-only verification on `9800..=9999`, **before** writing or executing any confirmatory seed in `24000..=24023`.
> - Commit 2 adds the confirmatory suite `R1..R8` on 24 unseen seeds `24000..=24023` and records raw outputs verbatim, with **zero diff** to `crates/isla-core/` or `docs/SPEC-STAGE5.1.md`.
> - Frozen Stages 1–4 core files (`gate.rs`, `expr.rs`, `learner.rs`, `control.rs`, `abstractor.rs` since `3fa34ca`) and historical blind probes (`blind.rs` since `691af51`) remain 100% untouched.

---

## 1. Frozen Architecture (`crates/isla-core/src/state.rs`)

1. **Complete Bit-Symmetric Local Refinement + General Structural Moves (Zero Hand-Picked Templates)**:
   - **Local 2-state basis (`push_local_refinements`)**: enumerates all reachable deterministic 2-state local rules `(a0, a1) ∈ {(0,1), (1,0), (1,1)} × (b0, b1) ∈ {0,1}^2` over `{tgt, new}` (2 bit-independent rules `Osc2`/`Step1` plus all non-degenerate bit-dependent rules, deduplicating only relabeling-isomorphic `(1,0;1,0)` at `n_states == 1`). Strictly invariant under input bit inversion (`x -> 1 - x`), feature permutation, and action relabeling.
   - **Structural multi-state moves (`push_structural_refinements`, stratified into 2 balanced families)**: (a) incoming-edge predecessor splits preserving outgoing transitions; (b) outgoing edge rewires to existing states and symmetric `Branch(f, u, new)` / `Branch(f, new, u)` forks.
   - **Residual backpropagation**: unresolved downstream residual propagates backward (`0.60` decay per hop) along graph edges so upstream states that dropped a delayed causal signal stay eligible for refinement; rejected graph hashes enter a `MAX_REJECTED = 256` cooldown ring cleared on promotion/minimization.
2. **Stationary Paired Brier-Advantage LCB Promotion & Lexicographic Non-Regression**:
   - Decouples shadow promotion from `EvidenceGate`'s `GAMMA = 0.985` forgetting ceiling via strictly prospective `PairedTest` (Welford mean/SE over paired `brier_loss(ref, y) - brier_loss(cand, y)` restricted to pre-outcome distinguishable predictions `|cand - ref| >= 0.05`).
   - Promotion requires `n >= SHADOW_MIN_DIST (36)` and `mean - 3.29 * se >= 0.015` (`p <= 0.0005` one-sided) against **both** live `main` and an identically aged shadow-local baseline `base_heads` (`h_vs_main` AND `h_vs_base`, eliminating freshness artifacts during regime shifts).
   - **Strict issue-time snapshots**: `HorizonEntry` freezes `(q, pred, n_eff)` at issue tick `t - h` for `main`, `base`, and `shadow` so delayed settlement never reads mutated future `LeafStats`.
   - **Lexicographic Lyapunov non-regression (`ro > h=0 > h=1 > h=2`)**: promotion on `ro_test` takes highest priority; promotion on horizon `h` forbids regression (`n >= 8 && mean < -0.015`) on `ro_test` or any lower horizon `h' < h`, preventing cross-horizon promotion cycles.
   - **Feature handoff**: `ShadowAutomaton::new` calls frozen `HypothesisLearner::invalidate_features` on any feature newly absorbed into `TransRule::Branch`, preventing zombie readout splits while preserving orthogonal conditional splits (e.g., junction/action splits).
3. **Learned Episode Start (`init_q`), Separated Minimization Stats, and Aligned Triple Interface**:
   - `reset_episode()` tracks candidate initial-state probes `q0 ∈ 0..n_states` and updates `model.init_q` when current `init_q` exhibits active contradiction (`cur_loss > 0.26` and `best_loss + 0.20 < cur_loss`, non-decreasing reachability) plus fast 8-step dense-feedback phase-inversion correction (`bl/8 + 0.30 < cur_l`); `reset_runtime()` resets `cur_q = model.init_q` without mutating `model_bytes()`.
   - `StateStats` strictly separates `promotions`, `pruned_unreachable`, `bisim_merged`, and `max_states_seen`. `StateConfig` exposes `horizon: usize` (default `3`) and `enable_bisim: bool` (default `true`) for direct necessity ablations.
   - `query(&self, obs, act)` simulates `G(cur_q, obs)` without mutating `cur_q`, guaranteeing `sm.query(obs, act) == sm.clone().step_frozen(obs, act)` identically.

---

## 2. Hard Invariants

- **Untouched frozen files**: `git diff 3fa34ca -- crates/isla-core/src/{gate,expr,learner,control,abstractor}.rs` = empty; `git diff 691af51 -- crates/isla-lab/src/blind.rs` = empty.
- **Zero post-freeze edits**: after freezing this spec and `state.rs` in Commit 1, `git diff <commit1> -- crates/isla-core/ docs/SPEC-STAGE5.1.md` must remain 100% empty.
- **Footprint & quality**: `state.rs <= 1,050` `rustfmt --edition 2024` lines; zero `HashSet`/`VecDeque`; zero domain terms (`parity`, `debruijn`, `period`, `cue`, `maze`, `lamp`) in `state.rs`; `deslop-please --lang rust` = `ok`; `RUSTFLAGS="-D warnings"`.
- **`isla-lab verify`**: asserts `query(obs, act) == clone.step_frozen(obs, act)`, read-only `query` byte invariance, parameter-invariant `step_frozen` (`model_bytes()` unchanged while `cur_q` advances), mid-run checkpoint byte parity, and zero credit when `prev_act = None`.

---

## 3. Confirmatory Suite (`R1..R8`, 24 Unseen Seeds `24000..=24023`)

**Seed Disjointness**:
- Dev / unit tests: `9800..=9999`
- Stages 1–4 & blind probes: `20100..=22011`
- Stage 5 exploratory & Codex audit batches: `23000..=23159`
- **Stage 5.1 confirmatory (`R1..R8`)**: **24 strictly unseen seeds `24000..=24023`**

| ID | Task | Protocol | Frozen Acceptance Criteria (`24000..=24023`) |
|---|---|---|---|
| `R1` | **Period-3 Cycle (`100100...`) & Autonomous Rollout** | Train `600` steps. Freeze (`step_frozen`), assert `query == step_frozen`, evaluate observed (`200` steps) & autonomous self-rollout (`200` steps). | `>= 20/24` seeds: `obs >= 0.99`, `auto >= 0.99`, `n_states == 3`, `model_bytes` invariant. |
| `R2` | **3rd-Order de Bruijn (`00010111...`) + `H=1` Necessity Ablation** | Train `2,400` steps on `horizon = 3` AND paired ablation `horizon = 1`. Frozen observed & autonomous rollout (`200` steps each). | Full (`H=3`): `>= 19/24` seeds `obs >= 0.99`, `auto >= 0.99`, `n_states <= 10`. **Ablation (`H=1`)**: `<= 4/24` pass (necessity of `H > 1`). |
| `R3` | **Hidden 2-State Parity (Continuous 300-Step Rollout)** | `s_t` + 3 random distractors (`1,000` training steps), freeze & remove `y_t`, run `300` consecutive feedback-free `step_frozen` steps. | `>= 20/24` seeds: `rollout300 >= 0.99`, `n_states == 2`, `model_bytes` invariant. |
| `R4` | **Aliased Delayed-Cue Control (2-Step Corridor)** | 4-step episodes (`900` train, `100` frozen); memoryless ceiling `0.500`. | `>= 20/24` seeds: `clear >= 0.95`, `n_states <= 8`, `model_bytes` invariant. |
| `R5` | **White-Noise Zero-Spike Immunity, Mixed Stream & Pure Bisimulation + Ablation** | (a) Pure white noise (`1,000` steps): `n_states == 1` AND `max_states_seen == 1` (zero transient spikes); (b) Period-3 + 4 random distractors (`1,600` steps): `n_states == 3`, `acc >= 0.99`; (c) All-reachable regime collapse (`600` period-3 -> `600` constant `0` with input still cycling): `pre_states == 3`, `delta_bisim_merged >= 2`, `delta_pruned_unreachable == 0`, `n_states == 1`, PLUS paired ablation `enable_bisim = false` on the exact same streams. | Full: `>= 20/24` pass all three `(a)+(b)+(c)`. **Ablation (`enable_bisim = false`)**: `<= 2/24` collapse `(c)` to `n_states <= 2` (necessity of Moore bisimulation). |
| `R6` | **Encoding Symmetry (Bit Inversion + Feature Permutation + Action Swap)** | (a) Inverted + randomly feature-permuted `R3` (`1,000` train, `300` feedback-free rollout, `s_t` at random slot `0..4`, inverted `1 - s_t`); (b) Cue-inverted + junction-inverted + feature-permuted + action-swapped `R4` (`900` train, `100` frozen). | `>= 20/24` pass `(a)` (`rollout300 >= 0.99`, `n_states == 2`) AND `>= 20/24` pass `(b)` (`clear >= 0.95`, `n_states <= 8`). |
| `R7` | **Multi-Episode State Initialization Reuse (`reset_runtime`)** | Multi-episode inverted + permuted hidden parity (`40` episodes × `35` steps with `reset_episode()`, `h = 0` at each episode start). Freeze, clone, call `reset_runtime()`, reset world `h = 0`, and run `300` feedback-free steps immediately with zero warmup. | `>= 20/24` seeds: `post_reset_rollout300 >= 0.99`, `n_states == 2`, `model_bytes` invariant. |
| `R8a` | **Random Minimal Non-Memoryless 2-State DFAs (Confirmatory)** | Per-seed independently generated random strongly connected, Moore-minimal, non-memoryless 2-state DFA embedded in a random feature slot among 3 binary inputs (`2` distractors). Train `2,000` steps, evaluate `300`-step feedback-free rollout + report memoryless 1-step ceiling. | `>= 20/24` seeds: `rollout300 >= 0.99`, `n_states == 2`, `model_bytes` invariant. |
| `R8b` | **Random Minimal Non-Memoryless 3-State DFAs (Honest Diagnostic)** | Same generator for `k = 3` states (`2,400` train steps, `300`-step feedback-free rollout + memoryless ceiling). Tests greedy 1-move structural refinement against arbitrary 3-state DFAs (including 2-move valleys and `Z_3`-like obstructions). | **Diagnostic** (reported verbatim alongside memoryless ceiling; non-blocking to avoid cherry-picking). |

---

## 4. Stop Conditions

- Any failure in `R1..R7`, `R8a`, or the `H=1`/`enable_bisim=false` necessity ablations on `24000..=24023` is reported verbatim without modifying `state.rs` or `SPEC-STAGE5.1.md`.
