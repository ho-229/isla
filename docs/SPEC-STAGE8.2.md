# ISLA v2 Stage 8.2 Specification (Pre-Registered & Frozen Before Confirmatory Runs)

## 1. Research Question

Before introducing Stage 9 second-order meta-learning over internal learning actions, can ISLA unify the **knowledge lifecycle and reversibility** of its relational core under one shared invariant — **`H = (D, B, E, R)`** (immutable/stable-keyed **Definition**, localized **Binding**, always-live **Evidence** with passive re-entry, and finite-capacity tiered **Resource** `Active <-> Dormant -> Evict`) — so that:

1. Freezing a learned definition **never** freezes the agent's ability to doubt, revoke, or re-bind it;
2. Responsibility granularity **matches** prediction granularity (a failure in one action never wipes out intact knowledge in another action);
3. Finite working-memory slots (continuous latches) **compete, hibernate, and reactivate** with semantically stable coordinate identity (`DimKey`), preventing both permanent slot squatting and silent dimension-index drift;
4. State equivalence is **reversible by default**: modes enter pooled predictive **coalitions** where each origin keeps its own local evidence and **votes with its feet** (including minority exit rights), preventing premature destruction of higher-order/nonlinear distinctions and breaking the discover–mis-merge–forget–rediscover loop while still compressing genuinely redundant fair-coin states;
5. Vetoed or promoted secondary hypotheses (`PlanGate`, `SymmetryHyp`, `init_q`) have explicit **reversible exit and passive-trigger re-verification** pathways instead of permanent epistemic lock-in;
6. Counterfactual learning-value probing (`LearningValueProbe`) cleanly separates **intrinsic structural value** $V_{\text{struct}}(H, k)$ from **net switching value** $V_{\text{net}}(H, k)$ and accounts honestly for candidate and coalition evaluation compute.

Stage 8.2 adds **no backpropagation, no task-specific shortcuts, and no autonomous Stage 9 meta-policy**. Historical frozen modules (Stages 1–6, including `abstractor.rs`) remain untouched.

## 2. Core Architectural Mechanisms & Invariants

1. **Unified Pure-Classification & Control `ConceptBinding` (`R1`, fixes pure-cls lock-in & P0-B)** (`crates/isla-core/src/relation/use_site.rs`, `concept.rs`, `mod.rs`):
   - Pure classification (`num_actions == 0 && cont_dim > 0 && enable_geo_predicates`) routes through the same per-(mode, concept) `ConceptBinding` lifecycle as action-conditioned control instead of bypassing it.
   - `ConceptBinding` tracks per-use-site `cls_inverted: bool` (polarity binding), always-live `recent_brier`, localized `SurpriseMonitor` (treating correctly classified smooth-margin points `err_sq <= 0.25` as non-contradictions in pure classification), chronic-uselessness zombie-binding release (`active_adv.n_eff >= 24.0 && active_adv.mean <= 0.01 && recent_brier >= 0.21`), and dual-polarity (`Normal: p` vs `Inverted: 1 - p`) prospective re-verification (`step_reverify_cls`), preserving smooth calibrated probabilities while keeping `GeoPredicate` parameters (`D`) frozen upon maturity.
   - Concept deduplication returns `ConceptStepOutcome::BindExisting { id, inverted }` (`inverted = agreement < DEDUP_AGREE_LO`) so opposite-polarity predicates bind with `cls_inverted = true` rather than causing negative transfer.
   - Unlocked `D` is never mutated in-place under an inverted binding (`!cls_inverted`), and `GeoPredicate.locked` never blocks `ConceptBinding` error monitoring, revocation, or re-verification.

2. **Per-Action Continuous Affine Responsibility (`R2`)** (`crates/isla-core/src/relation/use_site.rs`, `mod.rs`):
   - `ModeSlot` replaces mode-wide continuous `perm`/`surprise`/`affine_vs_mean`/`reset_continuous` with isolated `ContAffineCell` instances: one `cont_no_act` cell for `act = None` and an independent `cont_acts[a]` cell for each action `a`.
   - Revoking action `a` resets **only** `cont_acts[a]`, leaving every sibling action's weights, covariance, training count, `SurpriseMonitor`, and `Perm::Predict` authority untouched; re-promoting action `a` never grants `Perm::Predict` to an untrained sibling action.

3. **Reversible Finite-Capacity Latch Memory, Per-Dimension `OnlineZNorm` & Semantically Stable `DimKey` (`R3`)** (`crates/isla-core/src/relation/latch.rs`, `evidence.rs`, `affine.rs`, `screen.rs`, `metric.rs`, `concept.rs`, `mod.rs`):
   - Coordinates in continuous workspace `z_t = [raw_0..raw_{d-1}, active_latch_0..active_latch_{k-1}]` carry stable semantic identities `DimKey::Raw(usize) | DimKey::Latch(HypId)` (mirroring `TransKey` for discrete transitions).
   - `ConceptEntry` and `ConceptShadow` store parallel `dim_keys: Vec<DimKey>` (preserving full `GeoPredicate` struct compatibility) and evaluate/update only when all required `DimKey`s are currently active (`predict_prob_keyed`), eliminating silent dimension-index drift when active latch slots rotate.
   - `OnlineZNorm` maintains independent per-dimension counts `counts: Vec<u64>` so newly promoted or rotated latches normalize accurately from their own samples instead of being diluted by global step counts.
   - `LatchBank` separates `active` working memory (`<= MAX_LATCHES = 4`) from `dormant` archive (`<= MAX_DORMANT_LATCHES = 12`, zero active `z` columns and zero per-step `RlsAffine` width cost).
   - When `active.len() == MAX_LATCHES` and unexplained prediction error exists (unvalidated/revoked predictor or high residual error), `LatchBank::nominate` remains active and prioritizes `dormant` specs first so returning tasks reactivate with their **exact original `HypId`**.
   - Upon winning prospective `PrequentialTest` at capacity, the least-recently-useful unprotected active latch moves to `dormant`, and `RlsAffine::drop_col` projects the winning predictor onto the surviving columns via the exact Schur complement ($P' = P_{AA} - P_{Ab} P_{bA} / P_{bb}$, $w' = w_A - (w_b / P_{bb}) P_{Ab}$).

4. **Full-Workspace Equivalence & Reversible Predictive Coalitions (`R4`, fixes P0-A & destructive hard merge)** (`crates/isla-core/src/relation/coalition.rs`, `use_site.rs`, `evidence.rs`, `mod.rs`):
   - `classify_pair` and `nominate_symmetries_for` pass full active continuous dimension `cfg.cont_dim + latches.active_len()` (including active latches, fixing P0-A). `classify_pair_slots` also treats opposing `cls_inverted` polarities on the same active concept as `Distinguishable`.
   - When `classify_pair(q_a, q_b) == VerifiedEquivalent` and the pair is not under post-exit cooldown, `try_minimize_quotient` first forms a **Reversible Coalition (`ModeCoalition`)** rather than immediately deleting `q_b`:
     - Both routing states keep their own `ModeGraph` identity, `ModeSlot`, and `SampleRing` while pooling read-only outcome estimates (`shared_bin_prob`).
     - On each visit to `q_k ∈ {q_a, q_b}`, a strictly pre-observation per-origin vote $v_t = L_{\text{coalition}} - L_{\text{local}}[q_k]$ is recorded into `q_k`'s own `PrequentialTest` (`exit_a` or `exit_b`).
     - **Minority exit right**: either member exits unilaterally if its own `exit_test` passes (`wins_z(24, 0.08, 2.5, 1e-4)`) OR `classify_pair` turns `Distinguishable`, installing a `600`-tick pair cooldown (`coalition_cooldowns`) that blocks both coalition re-join and `SharedTentative` read-only pooling so unilateral exit immediately restores independent local decision-making and prevents discover–mis-merge–rediscover loops.
     - Hard quotient collapse runs only after **both** members independently survive probation (`visits_a >= probation_min && visits_b >= probation_min`, where `probation_min = 24` for pure discrete `cont_dim == 0` and `120` for `cont_dim > 0`) with no meaningful exit pressure (`!(n >= 12 && mean_d > 0.005 && rel_reduction >= 0.04 && t_stat >= 1.5)`) and no promising pending `ConceptShadow` (`n >= 16 && t_stat >= 2.2 && rel_reduction >= 0.06`). When hard collapse executes, surviving slots pool member `ActionOutcomeStats` via Chan's parallel Welford merge (`merge_from`) instead of discarding non-representative data.

5. **Reversible Re-Entry & Revocation for Secondary Hypotheses (`R5`)** (`crates/isla-core/src/relation/plan.rs`, `init_cal.rs`, `mode_shadow.rs`, `use_site.rs`, `evidence.rs`, `mod.rs`):
   - **`PlanGate` fast veto & passive re-entry -> bounded active probe**: A 2-step plan `(prep -> goal)` vetoes (`vetoed = true`) on either low outcome mean (`n_eff >= 6 && mean < 0.45`) or localized `SurpriseMonitor` contradiction on a mature broken plan. While vetoed, real trajectories matching `(q_start --prep--> q_mid, goal)` (`q_mid != q_start`, `goal` valid at `q_mid`) feed `reentry_stats`; reaching `n >= 4 && mean >= 0.70` unlocks a bounded active probe window (`probe_budget = 6`), and controlled probe confirmation (`n >= 4 && mean >= 0.70`) reactivates `Perm::Act`. Counterfactual wrong-prep executions never match `prep` and add zero evidence.
   - **`SymmetryHyp` revocation**: Tracks fast discounted advantage `recent_adv` (`l_id - l_sym`) and `recent_marg_adv` (`l_marg - l_sym`); when sustained advantage turns negative (`n_eff >= 12.0 && mean < -0.05`), revokes `Perm::Predict -> Perm::Think` and resets validation tests.
   - **`init_q` re-calibration**: Tracks active episode-mean prediction loss via `init_ep_surprise` + 2-episode acute mismatch (`ep_avg > 0.30 && ep_avg > 6 * healthy`) guarded by `all_validated` (never firing during local slot revocation); unlocks `init_locked = false` and switches `init_q` only when an alternate start strictly beats the current start (`< 0.35x` during re-calibration, `< 0.70x` during initial calibration, preventing Bernoulli noise-tie flips).
   - Live `bin_cont` resets its `Perm::Think` `bin_cont_vs_base` test upon `clearly_loses(48)` or `n >= 120` so cold-start RLS overfitting losses cannot permanently block a warmed-up linear readout.

6. **Unbiased Dual-Mode `LearningValueProbe` & Compute Accounting (`R6`)** (`crates/isla-core/src/value_probe.rs`, `telemetry.rs`):
   - `LearningValueProbe::structural(&src, candidate)` compares `src.fork_with_mode_graph(candidate)` against `src.fork_with_mode_graph(src.mode_graph().clone())` (exact zero bias for identity graph on mature agents).
   - `LearningValueProbe::net_adoption(&src, candidate)` compares `src.fork_with_mode_graph(candidate)` against `src.clone()` (honest switching + re-init amortization cost).
   - `LearningValueSummary` reports `with_evals` and `without_evals` (delta `total_candidate_evals`, including `coalition_evals`).

## 3. Seed Disjointness & Pre-Registration Protocol

- **Dev / unit tests / `verify.rs`**: `9200..=9299` (disjoint from all prior dev ranges `9300..=9999`).
- **Confirmatory suite (`stage8_2.rs`)**: 24 strictly unseen seeds **`29000..=29023`** (disjoint from all prior confirmatory & external audit ranges `20100..=28859`).
- **Freeze boundary**: `crates/isla-core/`, `crates/isla-lab/src/verify.rs`, and `docs/SPEC-STAGE8.2.md` are frozen in Commit 1 before `crates/isla-lab/src/stage8_2.rs` is written or executed. Confirmatory results are recorded verbatim in Commit 2 without post-hoc edits to frozen core or thresholds.

## 4. Confirmatory Benchmarks & Pass Criteria (24 Unseen Seeds `29000..=29023`)

1. **`verify` Check #11 (`stage8_2_reversibility`)**:
   - Verifies pure-classification reversal + polarity binding, per-action continuous revocation isolation, `RlsAffine::drop_col` Schur precision + `DimKey` latch dormancy without drift, reversible coalition minority exit, `PlanGate` passive re-entry + counterfactual safety, and `LearningValueProbe::structural` exact-zero identity bias on a mature agent + `query == step_frozen` / `model_bytes()` invariance.
   - **Pass**: `PASS` (all 11 checks pass).

2. **`R1` (Unified Pure Classification Reversibility & Opposite-Polarity Positive Transfer)**:
   - **`R1a` (Pure-Cls Regime Reversal & `x0 -> x1 -> x0` Reuse)**: 2D continuous pure classification (`num_actions = 0`). Phase 1 (1,200 steps `x0 > 0`) -> fork three branches:
     - *Flip* (600 steps `x0 <= 0`): frozen acc `>= 0.92`, original frozen `c0` definition byte-identical;
     - *Shift & Return* (1,200 steps `x1 > 0` -> 600 steps `x0 > 0`): Phase 2 frozen acc `>= 0.92`, Phase 3 frozen acc `>= 0.92`, original `c0` ID reactivated with byte-identical definition.
   - **`R1b` (P0-B Opposite-Polarity Concept Import)**: Learn `|x| < 2.5` -> export -> import into fresh agent facing `|x| >= 2.5` (600 steps) vs paired cold-start agent. Per-seed pass: imported frozen acc `>= 0.90` (eliminating negative transfer) and mean imported acc not below cold-start by more than `0.02`.
   - **Pass**: `R1a >= 21/24` AND `R1b >= 21/24`.

3. **`R2` (Per-Action Continuous Affine Responsibility Isolation)**:
   - Single-mode continuous agent (`cont_dim = 1, disc_dim = 0, num_actions = 2, out_dim = 1`): train `a = 0: y = x`, `a = 1: y = 2x` (512 balanced steps) -> flip ONLY `a = 0` to `y = -x` for 256 steps while `a = 1` receives 0 visits -> inspect frozen `a = 1` -> resume `a = 1` for 64 steps.
   - Per-seed pass: after `a = 0` revokes and re-learns (`pred(a=0, x=1)` within `0.15` of `-1.0`), `a = 1` has **zero loss of training count** (`updates_after == updates_before`), keeps `Perm::Predict`, and predicts `y(a=1, x=1)` within `0.05` of `2.0` BEFORE receiving any new `a = 1` visits.
   - **Pass**: `R2 >= 23/24`.

4. **`R3` (Finite Latch Competition, Dormant Archival & Return Reactivation Under `MAX_LATCHES = 4`)**:
   - 5D continuous memory task (`cont_dim = 5, disc_dim = 1, num_actions = 0, out_dim = 1`), cue at step 0, readout after delay 2–4 steps. Sequential Phases 1..5 (640 eps each memorizing dims `0, 1, 2, 3, 4`), followed by Phase 6 (640 eps returning to dim `0`), vs paired cold-start agent on Phase 5.
   - Per-seed pass: `latched_slots <= 4` throughout, Phase 4 frozen MSE `< 0.01`, Phase 5 frozen MSE `< 0.01` with `dormant_latches >= 1`, Phase 6 frozen MSE `< 0.01` with dim-0 latch reactivated (`latch_reactivations >= 1`, original `HypId` preserved).
   - **Pass**: `R3 >= 21/24`.

5. **`R4` (Full-Workspace Equivalence, Reversible Coalitions & Experiences Voting With Their Feet)**:
   - **`R4a` (P0-A Historical Latch Opposite Slopes)**: Fixed 2-state toggle `ModeGraph` (`fork_with_mode_graph`), `P(r = 1 | c, q, a) = 0.5 ± 0.5 * (c / 5.0)` where `c` is latched at step 0 and `x` is independent noise, 1,400 episodes -> `n_modes == 2`, `bisim_merged == 0`, `latched_slots >= 1`.
   - **`R4b` (Nonlinear `|x|` Opposite Responses)**: Fixed 2-state toggle `ModeGraph`, zero first-order linear slope (`x ~ Unif(-5, 5)`, `q = 0: a* = 1[|x| < 2.5]`, `q = 1: a* = 1[|x| >= 2.5]`, identical 0.50 marginal & 0.00 linear covariance), 1,200 steps -> `n_modes == 2`, `bisim_merged == 0`, frozen accuracy `>= 0.88`.
   - **`R4c` (Minority Origin Unilateral Exit vs Fair-Coin Compression)**:
     - *Minority Exit*: Discrete 2-state graph (`cont_dim = 0`) where `q = 0` gets 85% visits and `q = 1` gets 15% visits: Phase 1 identical (`r = 1[a == 0]`, up to 320 steps until active Reversible Coalition joins, `coalition_count() >= 1`), Phase 2 ONLY `q = 1` flips (`P(r = 1 | a = q) = 0.85`, 600 steps) -> `q = 1` exits unilaterally (`n_modes == 2`, `bisim_merged == 0`, `coalition_exits >= 1`, frozen `q = 0` chooses `a = 0` and `q = 1` chooses `a = 1`).
     - *Fair-Coin Compression*: Continuous 2-state agent from `R4b` on 1,600 steps of pure fair-coin noise collapses `2 -> 1` (`bisim_merged >= 1`) with `enable_bisim = true` and stays `2` with `enable_bisim = false`.
   - **Pass**: `R4a >= 22/24`, `R4b >= 20/24`, `R4c_minority >= 20/24`, `R4c_collapse_on >= 19/24`, `R4c_collapse_off <= 2/24`.

6. **`R5` (Reversible Re-Entry & Revocation for Secondary Hypotheses: `PlanGate`, `SymmetryHyp`, `init_q`)**:
   - **`R5a` (`PlanGate` Veto & Passive-Triggered Recovery)**: Fixed 2-state key-door world (`a = 0` prepares, `a = 1` collects reward in `q = 1`): Phase 1 learn (250 eps) -> Phase 2 fail plan 10 times so plan is vetoed -> Phase 3 restore world with exploration (600 eps) -> frozen evaluation picks `(prep = 0 -> goal = 1)` (`plan_reactivations >= 1`, frozen success `>= 0.90`).
   - **`R5b` (`SymmetryHyp` Revocation)**: 2-state opposite-action world learns validated swap symmetry (`validated_symmetries >= 1`), then switches `q = 1` to match `q = 0` (200 steps) -> old swap symmetry revoked (`validated_symmetries == 0`).
   - **`R5c` (`init_q` Re-Calibration After Lock)**: 2-state hidden-parity episodes calibrate and lock `init_q` (60 eps) -> flip true starting hidden state (60 eps) -> agent unlocks, re-calibrates `init_q` to the opposite state, and achieves frozen episode accuracy `>= 0.95`.
   - **Pass**: `R5a >= 20/24`, `R5b >= 21/24`, `R5c >= 20/24`.

7. **`R6` (Unbiased `LearningValueProbe` Decomposition & Compute Accounting)**:
   - On a mature 600-step 2-state agent:
     - **`R6a` (Identity Zero-Bias Contract)**: `LearningValueProbe::structural(&mature, mature.mode_graph().clone())` over 512 steps achieves exact `|horizon_gain[i]| <= 1e-12` for all 4 horizons `[32, 128, 256, 512]` and `significant == false`, while `LearningValueProbe::net_adoption(&mature, mature.mode_graph().clone())` honestly reports negative short-horizon switching cost `horizon_gain[0] < -0.05`.
     - **`R6b` (Structural Advantage & Honest Compute Ledger)**: On `M4c-cold` (`H_true` vs `G_0`, 512 eps), `LearningValueProbe::structural` distinguishes `H_true` (`horizon_gain[3] >= 0.05`, `significant == true`) from `H_decoy` (`significant == false`) AND reports strictly positive non-zero `with_evals > 0` and `without_evals > 0`.
   - **Pass**: `R6a == 24/24`, `R6b_true >= 19/24`, `R6b_decoy >= 22/24`, `R6b_evals == 24/24`.

## 5. Historical Frozen Files Unchanged

Prior frozen artifacts remain byte-identical to their freeze commits:
- `3fa34ca`: `crates/isla-core/src/{gate,expr,learner,control,abstractor}.rs`
- `691af51`: `crates/isla-lab/src/blind.rs`
- `2e828b9`: `crates/isla-core/src/state.rs`, `docs/SPEC-STAGE5.1.md`
- `e443f89`: `crates/isla-core/src/transducer/`, `crates/isla-core/src/tests.rs`, `docs/SPEC-STAGE6.md`
- `a9c2f94`: `docs/SPEC-STAGE7.md`
- `09fdb7e`: `docs/SPEC-STAGE7.1.md`
- `05a54cb`: `docs/SPEC-STAGE8.0.md`
- `8e85f32`: `docs/SPEC-STAGE8.1.md`
- Branch `v1` at `73249d7` untouched.
