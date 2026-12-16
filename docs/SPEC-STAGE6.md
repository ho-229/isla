# ISLA v2 Stage 6 Specification and Pre-Registration: Unified Action-Conditioned Predictive Transducer (`U1..U6`)

> **Scope**: Additive, unified closed-loop substrate (`crates/isla-core/src/transducer/{mod,graph}.rs`) uniting ISLA v2's previously separate pillars—action-conditioned recursive hidden-state discovery, agent-level Functional Self + immutable `TransducerPrior`, `FeaturePool`/`ConceptPool`/`OpLibrary` composition, and read-only multi-step subgoal planning over self-discovered internal states.
>
> **Strict Freeze Invariants**:
> - Frozen Stages 1–4 (`gate.rs`, `expr.rs`, `learner.rs`, `control.rs`, `abstractor.rs` since `3fa34ca`), historical blind probes (`blind.rs` since `691af51`), and Stage 5.1 (`state.rs`, `stage5.rs`, `SPEC-STAGE5.1.md` since `2e828b9`/`ef2726a`) remain **100% untouched**.
> - `crates/isla-core/src/transducer/{mod,graph}.rs` and this file (`docs/SPEC-STAGE6.md`) are **frozen together in Commit 1** after dev-only verification on `9700..=9999`, **before** writing or executing any confirmatory seed in `25000..=25023`.
> - Commit 2 adds `crates/isla-lab/src/stage6.rs` (`U1..U6` on 24 strictly unseen confirmatory seeds `25000..=25023`) and records raw outputs verbatim, with **zero diff** to `crates/isla-core/` or `docs/SPEC-STAGE6.md`.

---

## 1. Frozen Architecture (`crates/isla-core/src/transducer/{mod,graph}.rs`)

1. **Action-Conditioned Predictive Transducer (`graph.rs`)**:
   - Deterministic transition graph `G(q_{t-1}, u_t) -> q_t` over the anonymous joint transition vector `u_t = [obs_t, one_hot(prev_act_{t-1})]` (width `obs_dim + num_actions`; all action bits strictly `0` when `prev_act = None`).
   - Complete bit-symmetric local 2-state refinement basis over all `obs_dim + num_actions` bits (zero hand-picked templates, strictly invariant under action permutation, feature permutation, and observation polarity inversion) plus stratified incoming-edge predecessor splits and outgoing edge rewires/forks.
   - Strictly prospective `PairedTest` (Welford Brier-advantage LCB: `n >= 32`, `mean - 3.29 * se >= 0.015`, `|cand - ref| >= 0.05`) comparing shadows against **both** live `main` and identically aged `base_heads`/`base_readouts` (`ro_vs_main && ro_vs_base` or `h_vs_main[h] && h_vs_base[h]`), with issue-time `HorizonEntry` snapshots and strict lexicographic non-regression (`ro > h=0 > h=1 > h=2`).
   - Learned episode start alignment (`init_q`) and separated quotient minimization (`pruned_unreachable`, `bisim_merged`, `max_states_seen`, plus `enable_bisim` ablation switch).
2. **Single World Model + Agent-Level Functional Self + Concept Composition (`mod.rs`)**:
   - Single world predictor `(graph, heads, readouts)` sharing ONE `FeaturePool`/`ConceptPool` (`raw_dim = obs_dim`, `lag_steps = 1` when `num_actions > 0`, optional `num_dim` & `max_concepts` for Stage 2 `OpLibrary` composition).
   - Agent-level Functional Self (`self_err: HypothesisLearner`) + bounded immutable `TransducerPrior` snapshot `(graph, heads, readouts, init_q)` archived on first high-confidence contradiction of a mature model, pausing transducer structure edits while Functional Self localizes observable context reversals, retiring cleanly on `overtaken` (all active states mature and better) or `dead` (`age >= 80 && self_splits == 0 && pe >= 0.30` or `age >= 240`, with `prior_cooldown = 320` on `dead` so global dynamics swaps immediately unlock transducer re-learning).
3. **Read-Only Subgoal Planning Over Self-Discovered Hidden States**:
   - Priority 1: direct 1-step trusted action (`!suspended && pred >= 0.60 && conf >= 0.25`, matching frozen `CausalAgent`).
   - Priority 2: read-only 2-step subgoal simulation combining observable `effect_learners` (`obs -> nobs`) AND learned internal state transition `q_next = G(q, [nobs, one_hot(prep)])` to find `(prep -> goal)` reaching `!suspended && pred >= 0.60 && conf >= 0.20`, gated online by interventional `PlanGate`s.
4. **Strict Triple Interface Contract**:
   - `query_pred` / `query_action_num`: strictly read-only (`&self`), guaranteed equal to `clone().step_pred_frozen` / `clone().select_action_frozen`.
   - `step_pred_frozen` / `select_action_frozen`: advances runtime cursors only; `model_bytes()` 100% invariant.
   - `step_num`: strictly zero action, reward, effect, or state-discovery credit when `prev_act = None`.

---

## 2. Hard Invariants

- **Untouched frozen files**:
  - `git diff 3fa34ca -- crates/isla-core/src/{gate,expr,learner,control,abstractor}.rs` = empty;
  - `git diff 691af51 -- crates/isla-lab/src/blind.rs` = empty;
  - `git diff 2e828b9 -- crates/isla-core/src/state.rs docs/SPEC-STAGE5.1.md` = empty;
  - `git diff <commit1> -- crates/isla-core/ docs/SPEC-STAGE6.md` = empty after Commit 1 freeze.
- **Quality**: zero `HashSet`/`VecDeque`; zero domain terms (`parity`, `debruijn`, `period`, `cue`, `maze`, `lamp`, `key`, `door`, `switch`, `toggle`, `divides`) in `transducer/{mod,graph}.rs`; `rustfmt --edition 2024 --check` clean; `deslop-please --lang rust` = `ok`; `RUSTFLAGS="-D warnings"`.
- **`isla-lab verify`**: passes all existing checks plus `stage6_unified` triple contract check.

---

## 3. Confirmatory Suite (`U1..U6`, 24 Unseen Seeds `25000..=25023`)

**Seed Disjointness**:
- Dev / unit tests: `9700..=9999`
- Stages 1–5.1 & blind probes: `20100..=24023`
- **Stage 6 confirmatory (`U1..U6`)**: **24 strictly unseen seeds `25000..=25023`**

| ID | Task | Protocol | Frozen Acceptance Criteria (`25000..=25023`) |
|---|---|---|---|
| `U1` | **Action-Driven Involution (`Toggle-Lamp`: $f^2 = \mathrm{id}$ + Fake Button + Encoding Symmetry)** | Invisible hidden `h ∈ {0, 1}` (starts `0` per episode); persistent `want ∈ {0, 1}` flips after successful `Claim`; `FakeBtn` lights observable fake LED. Per seed, randomly permute all 3 actions `{Toggle, FakeBtn, Claim}` AND randomly permute & invert `obs`. Train `500` 12-step episodes. Freeze (`reset_runtime()`), evaluate `40` 8-step episodes with strictly alternating `want = 1 -> 0 -> 1 -> 0` (requiring both `0 -> 1` and `1 -> 0` flips; max `160` rewards). | `>= 20/24` seeds: `rewards >= 152/160`, `fake_btn <= 4`, `flips_back >= 70`, `n_states <= 4`, `query == frozen`, `model_bytes` invariant. |
| `U2` | **Invisible Key + Visible Fake Switch + DropKey + Action Swap (`Hidden-T3`)** | Hidden `key ∈ {0, 1}` is 100% unobserved; `obs = [light, d0]`. `GrabKey` sets `key = 1, light = 1`; `FakeSwitch` sets `light = 1` only; `OpenDoor` yields `+1` iff `key == 1`; `DropKey` sets `key = 0`. Phase 1 (`450` eps): freeze & eval `40` eps. Phase 2 (`600` eps): swap `GrabKey <-> FakeSwitch`, freeze & eval `40` eps. | `>= 20/24` pass Phase 1 (`clears >= 38/40`, `fakes <= 2`) AND `>= 19/24` pass Phase 2 post-swap (`clears >= 36/40`, `fakes <= 4`). |
| `U3` | **Unified Functional Self + Recursive Hidden State (`Hidden-S4b`)** | Phase 1 (`900` steps): hidden 2-state parity `y_t = h_t` + `ctx` + 2 distractors. Phase 2 (`900` steps): local reversal on `ctx == 1` ONLY (`y_t = h_t ^ ctx`). Probe frozen `ctx == 0` every 20 steps (`t = 60..=900`) and suspension on `ctx == 1` (`t = 20..=900`). | `>= 20/24` seeds: `pre_states == 2`, `end_states == 2`, `!has_prior()` at end, `saw_susp == true`, mid-reversal `ctx == 0 mean >= 0.95` & `min >= 0.85`, end `(ctx0 >= 0.98, ctx1 >= 0.95)`. |
| `U4` | **Hidden Mode Lock ($f^2 = \mathrm{id}$) × Stage 2 `OpLibrary` Composition (`Hidden-T8`)** | Invent binary `divides(a, b)` online in Stage 2 (`90` samples -> `OpLibrary`), then run `UnifiedAgent` (`num_dim = 2, max_concepts = 6`) for `400` 10-step episodes: `Claim` yields `+1` iff `hidden_mode == divides(a, b)`, `FlipMode` toggles invisible `hidden_mode ^= 1`, `FakeBtn` is a decoy; `(a, b)` persists until claimed (train `a <= 60`). Freeze (`reset_runtime()`), evaluate `30` 8-step episodes on strictly unseen larger integers `70..=500` with alternating `divides ∈ {true, false}` (max `120` rewards). | `>= 19/24` seeds: `rewards >= 114/120`, `fake_btn <= 4`, `flips_back >= 50`, `n_states <= 4`, `pinned_concepts >= 1`, `model_bytes` invariant. |
| `U5` | **Observation-Driven Aliased Control + Encoding Symmetry (`R4` inside `UnifiedAgent`)** | Cue-inverted + junction-inverted + feature-permuted + action-swapped 2-step aliased corridor (`900` train eps, `100` frozen eps; memoryless ceiling `0.500`). | `>= 19/24` seeds: `clear >= 0.95`, `n_states <= 8`, `model_bytes` invariant. |
| `U6` | **Interactive White-Noise Zero-Spike Immunity & Pure Bisimulation + Ablation** | (a) `1,000`-step interactive white-noise control (`3` obs, `3` actions, random rewards): `n_states == 1` AND `max_states_seen == 1`; (b) All-reachable period-3 collapse (`600` period-3 -> `600` constant `0`): `pre_states == 3`, `delta_bisim_merged >= 2`, `delta_pruned_unreachable == 0`, `n_states == 1`, PLUS paired ablation `enable_bisim = false`. | `>= 20/24` pass `(a)+(b)` AND ablation (`enable_bisim = false`) collapses `(b)` to `n_states <= 2` on `<= 2/24`. |

---

## 4. Stop Conditions

- Any failure in `U1..U6` or the `enable_bisim = false` necessity ablation on `25000..=25023` is reported verbatim without modifying `crates/isla-core/` or `docs/SPEC-STAGE6.md`.
