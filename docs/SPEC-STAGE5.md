# ISLA v2 Stage 5 Specification and Pre-Registration: Deterministic Recursive State Discovery (`R1..R5`)

> **Scope**: Independent, additive recursive-state substrate (`crates/isla-core/src/state.rs`) layered alongside frozen Stages 1–4 (`3fa34ca`). **`gate.rs`, `expr.rs`, `learner.rs`, `control.rs`, and `abstractor.rs` remain 100% untouched**; existing blind probes (`B1..B5` in `blind.rs`) are preserved untouched as historical baselines.
>
> **Core Hypothesis**: An online learner starting from a single global equivalence class (`n_states = 1`) can autonomously discover minimal deterministic predictive states `(F, G)`—crossing zero local 1-step gain via bounded multi-horizon future experiments (`H = 3`), maintaining internal state indefinitely after external feedback is removed, solving observation-aliased opposite-action control, resisting spurious state growth on random streams, and collapsing redundant states via bisimulation merge—using only prospective `EvidenceGate` competition without soft-belief HMM filtering or domain-specific templates.

---

## 1. Architecture & Operational Contracts (`crates/isla-core/src/state.rs`)

1. **Deterministic Predictive Automaton `(F, G)`**:
   - Up to `MAX_STATES = 16` deterministic states (`0..n_states`, starting at `n_states = 1`).
   - Each state `q` holds:
     - A deterministic transition rule `TransRule`: either `Always(next)` or `Branch { feat, z, o }` branching on a single observable input bit `feat` (never reading target/reward feedback `y_t` into `G`, so state evolution remains autonomous when feedback is removed);
     - Multi-horizon state prediction heads `heads: [LeafStats; 3]` estimating future target `h ∈ {1, 2, 3}` via strict causal delay (zero future leakage, cleared on episode reset);
     - A per-state conditional readout `HypothesisLearner` estimating `F(q_t, x_t, a_t)` over current observations and executed actions.
2. **Whole-Candidate Shadow Automata (`Propose != Validate`)**:
   - Up to `MAX_SHADOWS = 6` shadow automata run alongside the live model, each carrying its own independent running state `cur_q`, causal horizon buffer, fresh `heads: Vec<[LeafStats; 3]>`, cloned per-state `readouts`, and independent `EvidenceGate`s (`horizon_gates: [EvidenceGate; 3]` + `readout_gate`).
   - Nominations are drawn strictly from a minimal complete 2-state local refinement basis on high-residual states (no domain-specific operators):
     - **Feature refinements** on an observable bit `f`: `Shift` (`G(*, 0)=q, G(*, 1)=new`), `Latch` (`G(q, 0)=q, G(q, 1)=new, G(new, *)=new`), `Toggle` (`G(q, 0)=q, G(q, 1)=new, G(new, 0)=new, G(new, 1)=q`).
     - **Incoming-edge predecessor split** (when `n_states >= 2`): redirect a traversed incoming edge `(src, branch)` into a high-residual state `tgt` to a cloned state `new`, enabling cyclic refinement from `h = 3 -> h = 2 -> h = 1`.
   - A shadow promotes only after prospective post-nomination warmup and passing `EvidenceGate` (`authority >= 0.30`, matching `learner.rs`, and `brier_ema + 0.025 < alt_brier_ema`) on either `readout_gate` or any horizon `h ∈ {0, 1, 2}`.
   - **Moore bisimulation minimization**: drops unreachable states and runs partition refinement over well-sampled split-free states whose `h ∈ {1, 2, 3}` predictions match (`< 0.12`) and whose outgoing `TransRule`s map to identical equivalence classes.
3. **Strict Three-Way Interface Separation**:
   - **`query(&self, ...)`**: strictly read-only (mutates neither model parameters nor running state `cur_q`).
   - **`step_frozen(&mut self, ...)`**: frozen rollout (advances running state `cur_q` only; zero mutation of `graph`, `heads`, `readouts`, `shadows`, `rng`, or statistics; verifiable via `model_bytes()` equality).
   - **`observe(&mut self, ...)` / `step_control(&mut self, ...)`**: online learning (advances running state + updates predictors, gates, shadows, promotions, and merges; zero action credit when `prev_action = None`).

---

## 2. Hard Invariants

- **Untouched Stages 1–4 core**: `gate.rs`, `expr.rs`, `learner.rs`, `control.rs`, `abstractor.rs` remain completely unmodified (`git diff 3fa34ca -- crates/isla-core/src/{gate,expr,learner,control,abstractor}.rs` = empty).
- **Footprint & quality**: `state.rs` `<= 550` `rustfmt --edition 2024` lines; zero `HashSet`/`VecDeque`; zero domain terms (`parity`, `debruijn`, `period`, `cue`, `maze`, `lamp`) in `state.rs`; `deslop-please --lang rust` = `ok`; `RUSTFLAGS="-D warnings"`.
- **Verification**: `isla-lab verify` additionally checks `StateMachineLearner` read-only `query`, parameter-invariant `step_frozen` (`model_bytes()` unchanged while `cur_q` advances), mid-run checkpoint byte parity, and zero credit without executed action.

---

## 3. Stage 5 Confirmatory Suite (`R1..R5`, 12 Unseen Seeds `23000..=23011`)

**Seed Disjointness**:
- Dev / unit tests: `9800..=9999`
- Stages 1–4 & blind probes: `20100..=22011`
- **Stage 5 confirmatory (`R1..R5`)**: 12 unseen seeds `23000..=23011`

| ID | Task | Protocol | Frozen Acceptance Criteria (`23000..=23011`) |
|---|---|---|---|
| `R1` | **Period-3 Cycle (`100100...`) & Autonomous Rollout** | Online stream `o_t = (t % 3 == 0)`, target `y_t = o_{t+1}` for `600` steps. Freeze learning (`step_frozen`), then test BOTH observed rollout (`200` steps) AND feedback-free autonomous self-rollout (`200` steps feeding own predicted bit `ŷ_{t-1} >= 0.5`). | `>= 10/12` seeds: observed frozen acc `>= 0.99`, autonomous self-rollout acc `>= 0.99`, `n_states == 3` (`model_bytes` invariant during rollout). |
| `R2` | **3rd-Order de Bruijn Cycle (`00010111...`)** | Online cyclic stream of period-8 binary de Bruijn sequence `00010111` (zero 1-step AND zero 2-step marginal gain; only `h = 3` breaks symmetry first) for `2,400` steps. Frozen observed rollout (`200` steps) and autonomous self-rollout (`200` steps). | `>= 10/12` seeds: observed frozen acc `>= 0.99`, autonomous self-rollout acc `>= 0.99`, `n_states <= 10`. |
| `R3` | **Hidden 2-State Parity Automaton (Feedback-Free 300-Step Rollout)** | Each tick draws i.i.d. `s_t ∈ {0, 1}` + 3 random distractor bits (`4` input bits total); hidden state `h_t = h_{t-1} ^ s_t`; target `y_t = h_t` for `800` training steps. Then freeze learning, **completely remove `y_t`**, and run `step_frozen` for `300` consecutive steps on `x_t` alone. | `>= 10/12` seeds: 300-step feedback-free rollout acc `>= 0.99`, `n_states == 2`, `model_bytes` invariant. |
| `R4` | **Aliased Delayed-Cue Control (Opposite Actions under Identical Observation)** | 4-step episodes (`2` actions `{0, 1}`): Step 0 shows `[cue, 0, d0, d1]`; Steps 1 & 2 are identical aliased corridors `[0, 0, d0, d1]` (exceeding `lag = 1`); Step 3 is aliased junction `[0, 1, d0, d1]` where `act == cue` yields `+1.0`, else `0.0`. Optimal memoryless policy ceiling is strictly `0.500`. Train `900` episodes, then freeze for `100` episodes. | `>= 10/12` seeds: frozen episode clear rate `>= 0.95` (vs. `0.500` memoryless ceiling), `n_states <= 4`, `model_bytes` invariant. |
| `R5` | **Spurious State Immunity (Mixed Random Distractors, White Noise & Recovery Merge)** | (a) Pure white-noise stream (`4` random bits + random `y_t`, `1,000` steps): must remain `n_states == 1`; (b) Mixed stream (period-3 `o_t` + `4` pure random distractor bits, `1,200` steps): must discover exact `n_states == 3` with `>= 0.99` frozen acc; (c) Regime collapse (`100100...` for `600` steps -> constant `0` for `600` steps): bisimulation merge must collapse redundant states (`merges >= 1` and `n_states <= 2`). | `>= 10/12` seeds pass all three sub-checks `(a)`, `(b)`, and `(c)`. |

---

## 4. Stop Conditions and Rollback Rules

- If Stage 5 breaks any existing Stage 1–4 gate (`verify`, `T1..T9`, `S4a..S4c`), modifies any frozen Stage 1–4 core file (`gate.rs`, `expr.rs`, `learner.rs`, `control.rs`, `abstractor.rs`), or exceeds `550` lines in `state.rs`, stop and simplify.
- Failing gates on `23000..=23011` are reported honestly without post-hoc threshold tuning.
