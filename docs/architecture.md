# ISLA Architecture and Inductive Priors

ISLA separates a domain-agnostic online causal learner (`isla-core`) from an explicit 2D visual-motor adapter (`isla-embodied`). Keeping these two layers distinct makes it explicit which mechanisms come from domain-general local plasticity versus 2D visual-geometry priors, and where pre-maturity exploration biases differ from mature gate-authorized control.

```mermaid
flowchart LR
    Env["Environment (2D Binary Retina or Discrete Symbolic Stream)"]
    Env -->|"2D frame (optional)"| Emb["isla-embodied (2D Visual/Motor Frontend)"]
    Env -->|"EntityObs, PairRelObs, context, proprio, SymbolCall, prev_action, utility, effort"| Core["isla-core (RelGraph + optional SymbolCortex)"]
    Emb -->|"EntityObs (16-bit content, 25-bit rel), PairRelObs, 4-bit proprio"| Core
    Core -->|"Read-only query_plan"| Arb["Action Selection"]
    Core -.->|"Read-only query_symbol_readout (diagnostics)"| Diag["Observer / Readout"]
    Arb -->|"Action"| Env
```

---

## Part I: Domain-Agnostic Core (`isla-core`)

`isla-core` (~13,400 `rustfmt`-formatted lines including 2,375 lines in `relation/tests.rs` and `symbol/tests.rs`, plus inline module tests and comments) depends only on `serde` and `serde_json`. Its production code contains no 2D coordinates, pixel grids, image processing, object class labels, backpropagation, `HashSet`, or `VecDeque` (unit tests under `#[cfg(test)]` use small synthetic fixtures).

### 1.1 Explicit Inductive Priors and Pre-Maturity Heuristics of `isla-core`

| Category | Realization in `isla-core` | Role and Boundary |
|---|---|---|
| Forward causality & efference copy | Action-conditioned weights update only from executed `prev_action = Some(a)` | Prevents unexecuted proposals from creating spurious causal credit |
| Entity content/relation factorization | Separate anonymous binary `content` and `rel` inputs (+ optional `PairRelObs`, `context`, `proprio`) | Enables shape-invariant transfer and orthogonal motor remap; pure-core benchmarks supply pre-factored observations from the host |
| Sparse competition & pattern separation | Fixed `top-k` competition (`sparse_topk_inner`); `MotorSlot::encode_sep` uses E/I-balanced random projections (`ei_balanced = true`), while `MotorSlot::encode_val` shares `w_in_act` with `ei_balanced = false` for smooth cross-distance TD value propagation | Separates crisp 1-step transition codes from overlapping distance-generalizing value codes |
| Competitive second-order gating | `AuthorityGate` (normal-approximated Beta LCB + symmetric dual-sided Page-CUSUM LLR retraction/recovery against an explicit baseline) | Suppresses non-predictive channels, retracts stale models on shifts, and clears accumulated loss inertia upon sustained recovery; intra-tick entity updates run sequentially per matched entity |
| Local TD proximity & working memory | Action-independent `V(rel)` eligibility traces; event-gated `wm_evt`, `wm_plan`, `wm_inhibit` | Propagates contact proximity across steps; `wm_evt` gating interacts with `epi_plain` updates |
| Event/tool branching priors | `proprio_dim == 0` enables content-flip pickup detection; empty-arena check separates pickup from contact merge; tool discovery excludes strong direct-valence objects and rejects invariant relative-pose companions | Constrains which events count as subgoal pickups or detachable tool pushes |
| Pre-maturity exploration & subgoal/tool biases | (1) Unfamiliar entity curiosity `0.40 * (1 - cf)`, starving stale-negative re-probe (`0.38`), and sole-entity neutrality (`0.0`); (2) under active `wm_evt`, conditional `epi_evt` blends at `min(0.45 * ec, 0.45)` even when `evt_ctx_gate < 0.10` and clears `solids = 0`, while untested/stale barriers get `eff_vals >= 0.55` when `!any_direct_pos`; (3) when `wm_evt` is empty and `!any_direct_pos`, known subgoals bias at `0.88 * sv * (0.45 * sc)` even when `subgoal_gate < 0.10` (starving decoy re-probe `0.48`); (4) indirect-tool probing emits `ExecuteAction` (`0.65`, or `BufferAction` `0.30`) and `ReachPose` (`0.55`) prior to gate maturity, while learned pose readiness uses `pm >= 0.86` and mature execution floors weight at `(1.10 * g_weight).max(0.35)` (note: `A2.no_push_prior` ablates visual contact-segmentation `use_push_prior` in `isla-embodied` and `A2.no_tool_rollout` ablates depth `2..=6` search in `plan.rs`; learned `push_pose` matching is not separately ablated); (5) `SymbolCortex` pre-maturity biases (`comm_gate == 0` pure-comm output, `0.55 * dir_conf` directive bootstrap, `0.55` new-speaker weight, single-call `eff_vals` overrides of `0.38` for untried `(call, entity)` and `0.32` for stalest deadlock escape when `plain_valence_auth < 0.35`, mutual-exclusivity `-0.95`, per-candidate negative staleness `min(q_s + 0.020 * stale, -0.02)` for any `q_s < 0`) | Actively shapes cold-start exploration, subgoal unlock verification, tool probing, and communicative coordination before gates mature |
| WHAT / HOW planning split | Upper modules emit `PlanBeliefs` / `GoalProposal`; `plan.rs` runs bounded `K = 2` beam rollout (`Vec`-based, no shortest-path guarantee) | Decouples goal selection from obstacle-aware pose execution |
| Discrete symbol/source structure (`SymbolCortex`) | Fixed 2-slot `[Directive, Referent]` grammar, per-speaker slots (`<= 8`), low-overlap 4-hot codebooks | Supports cross-modal grounding, single-source quarantine, and dyadic coordination |

### 1.2 Core Primitives

- **Sparse projection, `Mode` branches, and event-driven boundary (`ops.rs`, `world.rs`, `agency.rs`, `frontend.rs`, `agent.rs`)**:
  - For binary input `x` with `m = ||x||_0 > 0`, unit `j` computes `acc_j / sqrt(m)` (or `1 - |acc_j / sqrt(m)|` when `ei_balanced = true`), subtracts optional homeostasis threshold `theta_j`, and selects the top `k` units.
  - `Mode::SpikingBinary` (primary) and `Mode::SparseScalar` (continuous-amplitude reference) diverge at 3 production code sites: `ops.rs:171` emits `1.0` vs. `sigmoid(raw)`; `memory.rs:674` (`ContextMemoryZone::spikes`) emits `1.0` vs. `sigmoid(4m - 1)`; and `relation/mod.rs:448` (`RelGraph::new`) initializes `w_out_world` for `SparseScalar` scaled by `1 / 0.72` (about `+38.9%`) relative to `SpikingBinary`. Identical `top-k` winner sets are guaranteed only for a single projection given identical inputs, weights, and thresholds; once online plasticity modifies weights, thresholds, and actions, closed-loop trajectories diverge.
  - *What is event-gated today*: CSR 2-synapse exit coincidence (`H_exit` traverses only currently extinguished bits in `off_mask`), quiet-frame and unchanged-relation short-circuits in `VisualFrontend` and `EmbodiedAgent` (note: when `base_hold <= 1` and entities are non-empty, `RelGraph` still steps on unchanged relations), pixel onset/offset local reafference in `ReafferenceField` (pixels are still scanned to detect edges), unwritten episodic-table bypass (`writes == 0`; note: zero-utility symbol grounding can write episodic memory) and cortical bypass (`hits == 0 && replay_hits == 0`), and event-latched working memory (`ContextMemoryZone`).
  - *What remains synchronous / full-scan*: top-level execution advances in discrete physical ticks (`step()`), and `sparse_topk_inner` still scans all `h` candidate hidden units and allocates the output `Vec` rather than pushing spikes through a sparse forward adjacency list into an asynchronous continuous-time event queue.
- **Second-order gate (`authority.rs`)**: Given model error `e_m` and baseline error `e_a`, advantage `adv = e_a - e_m` returns early without adding wins/losses (and without incrementing `uncomparable_obs`, which is incremented only by explicit `observe_uncomparable` calls) when `|adv| <= 0.05` or within the constructor-specified `min_gap` ticks (first evidence is exempt). Discounted wins/losses (`gamma`, prior `1.2`, tracked `var_m`) produce a normal-approximated Beta lower confidence bound (`z = 1.96`, span `0.22`), attenuated by Page-CUSUM volatility `r = clamp(cusum / h_vol, 0, 1)` where `h_vol` is clamped to `[1.5, 20.0]`. Crossing `cusum >= h_vol` (downward shift while `win_m > loss_m`) or symmetric `rec_cusum >= h_vol` (upward recovery while `authority < 0.30 && loss_m > 1.5`, default on; legacy one-sided `with_asymmetric_window` is kept strictly for `gate-study` ablations) resets accumulated win/loss mass to `(0, 0)` and halves `err_m`, `var_m`, and `cnt_m`. Reported retraction/recovery counts use `0.50 / 0.30 / 0.65` hysteresis.
- **Memory modules (`memory.rs`)**:
  - `EpisodicMemory` (`H_DG = 512, K_DG = 8` when DG separation is enabled; feature dimension equals key length when disabled): 1-shot normalized residual writes (`write` with norm floor `1.0`; `write_signed` with norm floor `1e-6`), per-unit familiarity `fam`, conflict `conflict` (requiring `|pred| >= 0.25` for sign-flip conflict), write-sequence staleness (`last_write`, updated by both `write` and `write_signed`), and optional spontaneous reactivation via learned reconstruction weights `w_rec` with amplitude/cooldown filtering (conflict sets cooldown to `1000`).
  - `PlasticValenceNet` (`H = 64, K = 8`): Uses pre-update output to determine opposite-valence repulsion, then updates in exact order: (1) homeostatic `rate`/`theta`, (2) receptive-field `w_in` (real/replay rates: homeostasis `0.040/0.024`, alignment `0.24/0.14`, repulsion `0.22/0.10`; real high-confidence sign flips suppress receptive-field learning), and (3) readout `w_out` clamped to `[-1, 1]` and `vis` (scaled by `0.25` on real high-confidence sign flips).
  - `ContextMemoryZone` / `ContextChannel`: Decaying or event-gated binary working memory paired with `EpisodicMemory` and `AuthorityGate`, including a pre-maturity modulation branch.

### 1.3 Factorized World Model (`relation/`)

```mermaid
flowchart TD
    Obs["EntityObs + PairRelObs + proprio"] --> Struct["Structure: MotorSlot (H_act, A_event, A_signed, w_out_block) + H_world / H_exit + V(rel)"]
    Obs --> Cont["Content: epi_plain + PlasticValenceNet + solid_mem + ContextChannel"]
    Obs --> Upper["Upper WHAT: SubgoalState + ToolCausalityState"]
    SymIn["Optional SymbolCall"] --> Sym["SymbolCortex (vocab_size > 0)"]

    Cont --> Beliefs["PlanBeliefs"]
    Upper -->|"Subgoal belief bias"| Beliefs
    Sym -->|"Directive & single-call bias"| Beliefs
    Struct --> Exec["plan.rs Unified HOW Executor (utility + D2/D3 detour + K=2 beam pose rollout)"]
    Beliefs --> Exec
    Upper -->|"GoalProposal (Execute / Buffer / ReachPose)"| Exec
    Sym -->|"Pure comm_policy (only when comm_vocab == num_actions)"| Exec
```

- **Structure pathway (`slot.rs`, `world.rs`, `mod.rs`, `step.rs`)**:
  - Residual action-conditioned transition predictor `H_act` (`H_ACT = 128, K_ACT = 6`) competes per relation bit against passive trajectory baseline `H_world` (`H_WORLD = 128, K_WORLD = 8`) and persistence on `rel_gates`. Within a step, matched entities are processed sequentially in the `matched` loop rather than via simultaneous whole-tick batching.
  - Controllable-subspace weight `ctrl_weight(k)` combines causal dominance `dom = clamp((ratio - 0.32) / 0.12, 0, 1)` (where `ratio = af / (af + pf + 0.001)`) with `base = max(clamp(g_auth / 0.25, 0, 1), clamp(af / (0.18 * max_af), 0, 1))`, returning `dom * base`.
  - CSR-sorted sparse 2-synapse exit predictors `H_exit` (up to `1024` pairs; dual-pathway learning rate `0.44`, decay `0.998`, clamp `[-2, 2]`, falling back to `0.85` without context) and apical context `H_EXIT_CTX = 384` (note: in the 25-bit configuration, `w_in_exit_ctx` alone is `112.5 KiB`) support read-only multi-step passive rollout (`query_world_rollout`) gated by dwell-clock, match, and confidence checks.
  - Sustained collapse of mature `rel_gates` or `proprio_gates` (`slot_err_cusum` / mismatch streak) allocates or resets an LRU `MotorSlot` (default cap `4`, configurable up to `8`) while preserving shared `V(rel)` (`H_VAL = 128, K_VAL = 8`) and content memory.
  - `V(rel)` TD-0 maintenance anchors contact states (`ev_cur >= 0.55`) and skips stationary/stalled self-loops (`!self_stalled && cur_rel != pe_rel`; changes in uncontrollable bits alone still satisfy `cur_rel != pe_rel`), whereas `V_signed(rel)` strictly gates updates on `sg_prev >= 0.20 || (!self_stalled && ctrl_moved)`. Action-value planning takes max positive contribution per action while accumulating negative avoidance terms (`1.8 * v_eff * V^3 * max(prog + 0.35, 0)`).
  - Entities with high residual unpredictability (`chaos_ema`) and content flip rate (`content_flip_ema`) are quarantined from transition learning and planning.
  - A continuous `epistemic_drive` neuromodulator mixes deterministic action information gain into `query_plan` when motor authority is low or volatile, and habituates if uncertainty persists.
- **WHAT / HOW separation (`subgoal.rs`, `tool.rs`, `plan.rs`)**:
  - `SubgoalState` binds zero-utility precondition events in event-gated `wm_evt` (countdown `SUBGOAL_TTL = 96` activates once two positive events and `rel_auth >= 0.30` are established) and modulates `PlanBeliefs`. When `wm_evt` is active, positive outcomes can suppress unconditional `epi_plain` overwrites.
  - `ToolCausalityState` discovers detachable movable entities from `PairRelObs` co-motion, falsifies nailed/rigid/autonomous objects (tracking stalled directions in an unbounded `Vec<u16>` — same-version checkpoints are byte-exact, while pre-v1 snapshots lacking `tool_stall_actions` deserialize it as empty via `serde(default)`), learns `(tool, target)` indirect utility, scores candidate push directions, and emits `GoalProposal::{ExecuteAction, BufferAction, ReachPose}`.
  - `plan.rs` executes contact navigation (with depth-2/3 solid-obstacle detour imagination, `wm_plan`, and `wm_inhibit`) and `ReachPose` navigation via a wall-aware fixed-beam (`K = 2`, horizon `2..=6`) rollout deduplicated by relation state.

### 1.4 Proto-Language / Communication Cortex (`symbol/mod.rs`)

`SymbolCortex` is inactive when `vocab_size == 0` (its configuration struct still serializes as part of `RelConfig`). It functions as an upper proto-language and inter-agent communication cortex rather than an acoustic or visual RX/TX transducer:

1. **Low-overlap 4-hot codebook**: Seed-derived 4-hot binary vectors unique to each `RelGraph` instance (greedy overlap minimization across 24 draws; overlaps are permitted, so codes are sparse rather than strictly orthogonal). No weights or codebooks are shared across agents.
2. **Bidirectional grounding**: Forward bit statistics `sym_to_con` compete against background `bg_content` on `ground_gate`; reverse `con_to_sym` (`EpisodicMemory`) recalls symbols from entity content. Zero-utility passive grounding in `step.rs` strictly requires single-token referential calls (`call.secondary.is_none()`), firing either on fresh single-entity co-occurrence or on single-entity near-contact vanishes without a concurrent incoming call (preventing composed `[Directive, Referent]` scenes, 2D contact merges, or distant resets from corrupting grounding).
3. **Compositional directives & per-speaker trust**: Fixed-order `[Directive, Referent]` calls (`directive_mem`, `directive_gate`) and single-call context (`call_ctx_mem`, `call_ctx_gate`) modulate `PlanBeliefs` weighted by `valence_gate` reliability, with pre-maturity modulation (`0.55 * dir_conf`, new-speaker `0.55` weight). Bounded per-speaker `AuthorityGate` slots (`<= 8`) quarantine a speaker from writing `directive_mem` when `has_other_trusted_speaker(id)` holds (`trust >= 0.25`, `retractions == 0`, `losses <= 1`) AND either `is_speaker_distrusted(id)` or `(wrong_dir && directive_gate.authority() >= 0.50)`.
4. **Expressive policy**: `comm_policy` updates strictly on executed communicative actions (`prev_action = Some(a)` in `comm_action_offset..+comm_vocab`) via symmetric target `0.55 * pred + 0.45 * u`, paired with mutual-exclusivity prototypes (`comm_sym_con`), per-candidate negative-staleness recovery (`min(q_s + 0.020 * stale, -0.02)` for any `q_s < 0`), and optional `use_ground_transfer` prior. In `query_plan`, expressive scoring is invoked only when `comm_vocab == num_actions` (pure communicative effector), and emits candidate actions even while `comm_gate.authority() == 0`.

---

## Part II: 2D Visual-Motor Frontend (`isla-embodied`)

`isla-embodied` (~4,600 `rustfmt`-formatted lines including tests and comments) translates 2D binary frames into the domain-agnostic interface of `isla-core`.

### 2.1 Explicit Inductive Priors of `isla-embodied`

| Prior | Module | Role |
|---|---|---|
| Rigid 2D integer shift | `MotionCompLayer` (`motion.rs`) | Estimates global `[-1, 1]^2` camera shifts and frame-diff statistics (`MotionCompOut`) when `raw >= 10`, residual `<= 40%`, and matched lit pixels `>= 8`; downstream modules read the raw frame directly alongside `shift` |
| Reafference self-localization | `ReafferenceField` (`agency.rs`) | Identifies controllable body pixels by comparing action-conditioned `3x3` displacement against passive persistence across body slots, combining global error gating with discrete local belief updates and transport |
| 4-CC contour & push segmentation | `VisualFrontend` (`frontend.rs`) | Preserves 4-connected tracks across motion, applies common-fate healing, propagates multi-owner contact labels via `VecDeque` Voronoi partitioning, and applies optional `use_push_prior` |
| Ego-centered log-scale foveal code | `VisualFrontend::encode_rel_log_scale` | Encodes normalized `(ux, uy)` displacement and cardinal contact (normalized bbox gap `<= 0.15`, non-diagonal separation; bits 8–10 require `!cardinal_contact`) into a 25-bit code (`REL_OBS_DIM = 25`), plus scale-normalized `4x4` shape patches (`PATCH_DIM = 16`). Pairwise `PairRelObs` extraction is disabled in signed-valence mode |
| Cardinal proprioception & hold masking | `VisualFrontend` + `EmbodiedAgent` (`agent.rs`) | Provides 4-bit self-displacement `[vx<0, vx>0, vy<0, vy>0]` (`PROPRIO_DIM = 4`), masks inertial coasting under `base_hold > 1`, preserves seeded opening `context`/`SymbolCall` cues across `!has_prev`, and gates `action_obs` warmup counters strictly on `learn == true` |

---

## Part III: Five-Entry Code Reading Map

1. **Core interfaces & configs**: `crates/isla-core/src/relation/mod.rs` (`RelConfig`, `EntityObs`, `PairRelObs`, `RelStepOut`, `RelPlan`, lifecycle/checkpoints; unit tests in `relation/tests.rs`) and `crates/isla-core/src/symbol/mod.rs` (`SymbolConfig`, `SymbolCall`, `SymbolReadout`, `SymbolStatus`; unit tests in `symbol/tests.rs`).
2. **Core 1-tick learning loop**: `RelGraph::step_with_symbol` in `crates/isla-core/src/relation/step.rs` (with M1/M2 upper causality cleanly separated in `subgoal.rs` and `tool.rs`).
3. **Read-only planning & beam executor**: `RelGraph::query_plan_with_suffix_pairs` and `execute_goal_proposal` in `crates/isla-core/src/relation/plan.rs` (acyclic downstream of `subgoal.rs` and `tool.rs`).
4. **Proto-language pathways**: `SymbolCortex::observe_grounding_event`, `observe_call_outcome`, `observe_comm_action_outcome`, `modulate_entity_beliefs`, and `query_comm_action_scores` in `crates/isla-core/src/symbol/mod.rs`.
5. **2D embodied closed loop**: `EmbodiedAgent::step`, `arbitrate_action`, and narrow diagnostic facade `telemetry` in `crates/isla-embodied/src/agent.rs`.
