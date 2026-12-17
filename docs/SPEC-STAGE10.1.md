# ISLA v2 Stage 10.1 Specification (Pre-Registered & Frozen Before Confirmatory Runs)

## 1. Research Question

Stage 10 proved that ISLA can use its own first-order `RelationAgent` substrate (`MetaRegulator`) with zero bespoke meta-learning algorithm to regulate `ThinkPolicy::{ReuseFirst, ExploreFirst}` from internal cognitive statistics (`dormant_trigger_rate`, `obs_shift_norm`). Independent multi-seed auditing of Stage 10 (`c11fce2`) confirmed all three tiers while uncovering **three real implementation bugs** and **two foundational capability boundaries**:

1. **Three verified defects**:
   - **P0 (`set_think_policy` shadow destruction)**: Unconditionally calling `clear_shadows()` inside `set_think_policy` starved first-order learning whenever the policy was reaffirmed or alternated every 16 episodes.
   - **P1 (Action-conditioned continuous `live_err_norm`)**: `ModeSlot::recent_cont_mse()` hardcoded `cont_no_act.recent_mse`, causing action-conditioned continuous agents (`num_actions > 0`) to misreport `live_err_norm` (`0.0` on large white noise, saturated on small learnable copies).
   - **P2 (Zero-margin tie bias)**: `MetaRegulator::observe_paired_fork(..., min_rel_margin = 0.0)` credited `ExploreFirst` on exact ties (`reuse_loss == explore_loss`).
2. **Same Future World, Different Past (Capability Boundary)**: When first-order pretraining swapped continuous channels `0 <-> 4` while keeping the future task stream, observation distribution, and trigger patterns 100% identical, Stage 10's frozen `MetaRegulator` flipped on `0/1,516` counterfactual pairs because `obs_shift_norm` and `dormant_trigger_rate` are blind to whether existing `dormant` hypotheses actually explain the current unexplained residual.
3. **Unreset Continual Co-Evolution**: Stage 10 cloned a fixed pre-populated first-order checkpoint before each task rather than co-evolving a blank first-order `RelationAgent` and blank `MetaRegulator` continuously from birth (`active = 0, dormant = 0`) without resets.

Stage 10.1 tests three falsifiable hypotheses under the exact same epistemic boundaries (zero oracle labels, zero hardcoded `if t >= threshold` metacognitive rules, zero unbilled compute, zero bypass of first-order `PrequentialTest`):

1. **`S101-1` — Paid Self-Probing & Same-World-Different-Past Self-Knowledge**:
   - Using strictly already-billed `Think`-pool prequential traction (`dormant_probe_traction`, `fresh_probe_traction`) extracted read-only after a paid `ReuseFirst` probe (`26` episodes, 100% charged to total compute), can a blank `MetaRegulator` learn online on a **completely decoupled** task stream (where observation amplitude and trigger pattern have zero correlation with reuse vs novelty) to beat **all four fixed baselines** — including a zero-free-lunch `Probe-then-Always-Explore` control — on both solve rate and net compute per solved task (`(fo_evals + meta_evals) / solved`)?
   - Under frozen counterfactual channel swaps (`0 <-> 4` in first-order pretraining, 100% identical future observations, targets, and noise), does the frozen `MetaRegulator` correctly flip its `ThinkPolicy` choice on both **direct last-value tasks (`S101-1b`)** and **zero-shot constructive zero-marginal `P3c` tasks (`y = c_{N-2}[ch]`, `S101-1c`)** that `MetaRegulator` was never trained on, while staying 100% `Unknown` (`0` concepts, `0` answered) on unsolvable white noise (`S101-1d`)?
2. **`S101-2` — Coupled Unreset Continual Co-Evolution from Blank Birth**:
   - Starting from a completely blank first-order `RelationAgent` (`active = 0, dormant = 0`) and blank `MetaRegulator` (`decisions = 0`) with **zero resets** across `720` continual tasks spanning `24` distinct skills (exceeding `MAX_LATCHES + MAX_DORMANT_LATCHES = 16`), does the coupled pair outperform continual `Always-ReuseFirst`, continual `Always-ExploreFirst`, continual `Probe-then-Always-Explore`, AND `Reset-to-Blank` on late solve rate and net compute per solve while maintaining **zero** dangling `PrevState(HypId)` dormant zombies?
3. **`S101-3` — Honest Side-by-Side Comparison with Forgetting-Ridge (Non-Gating Diagnostic)**:
   - Compare `MetaRegulator` directly against a 2-arm linear RLS with exponential forgetting (`gamma = 0.99, ridge = 1.0`) across three regimes: (a) decoupled `S101-1` (1D linear traction boundary, testing whether Ridge learns faster from cold start), (b) a symmetric non-linear interior (`DiagBall`) meta-law with zero linear separability, and (c) unsolvable sparse noise (`P(y=1)=0.05`, testing `Unknown` abstention).

## 2. Core Mechanisms & Invariants

1. **Non-Destructive `set_think_policy` vs Blind `commit_think_policy`** (`crates/isla-core/src/relation/mod.rs`, `latch.rs`):
   - `RelationAgent::set_think_policy(policy)` updates only `cfg.think_policy` without touching live shadows (fixes P0: repeated or alternating calls every 16 episodes preserve accumulating shadow evidence).
   - `RelationAgent::commit_think_policy(policy)` explicitly commits a policy decision and calls strictly blind, zero-threshold `LatchBank::drop_off_policy_shadows(policy)`, dropping shadows from the opposite family without inspecting their `t_stat` (so wrong pivots pay the full real compute/accuracy consequence; strict no-op when the pool already matches `policy`).
   - Continuous `SurpriseMonitor` revocation clears stale `LatchBank` shadows (`mod.rs`), preventing shadows from a revoked task from contaminating a newly encountered task.
2. **Read-Only Paid-Probe Traction (`as_extended_cont_vec`)** (`crates/isla-core/src/relation/telemetry.rs`, `latch.rs`, `mod.rs`):
   - Adds `dormant_probe_traction` and `fresh_probe_traction` (`#[serde(default)]` for checkpoint compatibility) to `InternalStateFeatures`, exposed via `as_extended_cont_vec() -> [f64; 7]` while keeping Stage 10's `as_cont_vec() -> [f64; 5]` intact.
   - Computed read-only from already-billed prospective shadow evaluations (`vs_base.n >= 4`) as confidence-shrunk relative MSE reduction `clamp(rel_reduction, 0, 1) * (t / (t + 2))` in `[0, 1]` (zero extra candidate evaluations, zero mutation of state).
3. **Action-Conditioned Continuous `live_err_norm` (P1 Fix)** (`crates/isla-core/src/relation/use_site.rs`, `mod.rs`):
   - `ModeSlot::recent_cont_mse(num_actions, fallback_var)` averages `recent_mse` over visited `cont_acts` cells when `num_actions > 0` (falling back to `fallback_var` before any action cell has been updated).
4. **Paired-Fork Exact-Tie Neutrality (P2 Fix)** (`crates/isla-core/src/relation/budget.rs`):
   - `MetaRegulator::observe_paired_fork` enforces `(hi - lo) <= 1e-12` and `min_rel_margin.max(0.0)` before declaring a winner, returning `None` with `0` decisions on exact ties even when `min_rel_margin == 0.0`.
5. **Dormant Library Referential Integrity** (`crates/isla-core/src/relation/latch.rs`):
   - `LatchBank::archive_victim` admits only self-contained definitions (`!matches!(victim.spec.input, StateInput::PrevState(_))`) into finite `dormant` capacity, preventing orphaned `PrevState(HypId)` zombies whose parents have left `active` from clogging `dormant` over lifelong continual streams.

## 3. Seed Disjointness & Pre-Registration Protocol

- **Dev / unit tests / `verify` #15**: **`8800..=8899`** (disjoint from Stage 10 `8900..=8999`, Stage 9.1 `9000..=9099`, and all prior dev ranges `9100..=9999`).
- **Confirmatory suite (`stage10_1.rs`)**: 24 strictly unseen seeds **`29900..=29923`** (disjoint from Stage 10 `29700..=29723`, diagnostic probes `29800..=29823`, and all prior ranges `20100..=29699`).
- **Freeze boundary**: `crates/isla-core/`, `crates/isla-lab/src/verify/`, and `docs/SPEC-STAGE10.1.md` are frozen in Commit 1 before `crates/isla-lab/src/stage10_1.rs` is written or executed. Confirmatory results are recorded verbatim in Commit 2 without post-hoc edits to frozen core, spec, or thresholds.

## 4. Confirmatory Benchmarks & Pass Criteria (24 Unseen Seeds `29900..=29923`)

All tasks use real first-order `RelationAgent` delayed-memory streams (`7` triggers per episode so `Accumulate` has $R^2 = 1/7 < \text{REL\_GAIN}$, full Stage 9.1 recurrent + `PrevState` + compound `Think` + dormant-constructive features enabled, `budget = 36`, `probe_eps = 26`, `rem_eps = 56`, `total_eps = 82`, strictly internal `as_extended_cont_vec()` features, and 100% honest compute accounting charging probe + post-probe + `meta_evals`).

1. **`verify` Check #15 (`stage10_1_self_knowledge`)**:
   - P0 (`set_think_policy` repeated & alternating every 16 eps solves delayed memory), P1 (action-conditioned `live_err_norm` on large white noise & small learnable copy), P2 (`observe_paired_fork` exact tie at `min_rel_margin = 0.0`), dormant referential integrity (`0` `PrevState` zombies), read-only `probe_traction` `save_bytes()` invariance, and `commit_think_policy` white-noise promotion purity (`0` promotions).
   - **Pass**: `PASS` (all 15 checks pass).

2. **`S101-1` (Paid Self-Probing & Same-World-Different-Past Self-Knowledge)**:
   - **`S101-1a` (Decoupled Cold-Start Net-Compute Regulation)**: `600` online tasks (`base_a` with dormant channels `[0,1,2,3]` vs novel channel `4`, independent random amplitude `[-2, 2]` vs `[-14, 14]`, identical trigger `[1, 0]`, `eps = 10%`, learning strictly from `live_err_norm < 0.04`). Compared on identical task streams against **four** baselines: `Always-ReuseFirst`, `Always-ExploreFirst`, `Fixed-50/50`, and `Probe-then-Always-Explore` (zero-free-lunch control):
     - Per-seed pass: `s_meta_all >= best_fixed_all + 40`, `cps_meta_all < 0.95 * best_cps_all`, `s_meta_late >= best_fixed_late + 25` (`w in 440..600`), AND `cps_meta_late < 0.80 * best_cps_late` (where `cps_meta` charges 100% of `ev_probe + ev_rem + meta.meta_evals()`).
     - **Gate**: `>= 20/24` seeds pass.
   - **`S101-1b` (Codex Experiment A — Direct Channel Swap `0 <-> 4`)**: Freeze the `S101-1a` `MetaRegulator`. Present `20` paired queries (`ch in {0, 4}`, independent amplitudes) to `base_a` (dormant `{0,1,2,3}`) and `base_b` (dormant `{4,1,2,3}`) on **bit-identical future observations, targets, and nomination seeds**:
     - Per-seed pass: `cf_direct_ok >= 16/20 (0.80)` (both agents simultaneously query their opposite true winning policy).
     - **Gate**: `>= 20/24` seeds pass.
   - **`S101-1c` (Codex Experiment A — Zero-Shot Constructive `P3c` Transfer)**: Using the **exact same frozen `MetaRegulator`** (zero retraining on delayed lag!), run `20` paired `0 <-> 4` swaps on the strict zero-marginal constructive 2-node lag task `y = c_{N-2}[ch]` (`Corr(c_N, y) == 0`, `30`-ep paid probe):
     - Per-seed pass: `cf_p3c_ok >= 16/20 (0.80)`.
     - **Gate**: `>= 20/24` seeds pass.
   - **`S101-1d` (Unsolvable White-Noise `Unknown` Control)**: `160` windows of unsolvable white noise with identical paid probing (`eps = 20%`):
     - Per-seed pass: `meta_wn.meta_concepts() == 0 && wn_ans == 0/10`.
     - **Gate**: `24/24` seeds pass.
   - **Pass**: `S101-1a`, `S101-1b`, `S101-1c`, and `S101-1d` all pass.

3. **`S101-2` (Coupled Unreset Continual Co-Evolution from Blank Birth)**:
   - Starting from a blank `cont_dim = 6, disc_dim = 2` first-order `RelationAgent` (`active = 0, dormant = 0`) and blank `MetaRegulator` (`decisions = 0`), run `720` continual tasks spanning `24` skills (`12` core recurring skills on 50% of tasks + `8` non-core skills on 50% of tasks, independent amplitudes `[-2, 2]` vs `[-8, 8]`), with **zero resets** of either agent. Compared on identical streams against continual `Always-ReuseFirst`, continual `Always-ExploreFirst`, continual `Probe-then-Always-Explore`, and `Reset-to-Blank`:
     - Per-seed pass:
       - `sc_m_late > max(sc_r_late, sc_e_late, sc_pe_late, sc_rst_late)` (`w in 520..720`),
       - `cps_m_all < 0.90 * best_cps_all` AND `cps_m_late < 0.90 * best_cps_late` (charging 100% of `meta_c.meta_evals()`),
       - `dorm_end >= 6 && react_end >= 20`,
       - `0` `PrevState` entries in `ag_live.dormant_state_specs()`.
     - **Gate**: `>= 20/24` seeds pass, AND `0` dormant `PrevState` zombies across all `24/24` seeds.

4. **`S101-3` (Forgetting-Ridge Diagnostic — Non-Gating, Reported Verbatim)**:
   - Side-by-side comparison of `MetaRegulator` vs `ForgettingRidge2(gamma=0.99, ridge=1.0)` on:
     - (a) `S101-1a` decoupled paid-probing stream (overall & late solves, net compute);
     - (b) Non-linear interior `DiagBall` meta-law (`x in [-2, 2]^4`, `ReuseFirst` iff `x[0]^2 + x[1]^2 < 2.25`, `800` online steps, `200` frozen test queries);
     - (c) Unsolvable sparse noise (`P(y=1) = 0.05`, `240` steps, `40` frozen test queries: answered fraction).

## 5. Honest Scope & Non-Claims

- Stage 10.1 uses an explicit fixed-length paid probe window (`26` episodes under `ReuseFirst`) before consulting `MetaRegulator`. Learning *when to stop probing* (adaptive stopping time) remains an open problem for future work.
- `dormant_probe_traction` reports empirical prequential evidence gathered *during* paid execution of existing dormant candidates; it is **not** zero-cost passive introspection before observing task residuals.
- On 1D linearly separable meta-laws from cold start, unvalidated linear regression (`ForgettingRidge2`) is expected to converge faster than prequentially gated `MetaRegulator`; `S101-3` reports this trade-off transparently alongside non-linear (`DiagBall`) and `Unknown`-abstention regimes where prequential geometric concepts excel.

## 6. Historical Frozen Files Unchanged

Prior frozen artifacts remain byte-identical to their freeze commits:
- `3fa34ca`: `crates/isla-core/src/{gate,expr,learner,control,abstractor}.rs`
- `691af51`: `crates/isla-lab/src/blind.rs`
- `2e828b9`: `crates/isla-core/src/state.rs`, `docs/SPEC-STAGE5.1.md`
- `e443f89`: `crates/isla-core/src/transducer/`, `crates/isla-core/src/tests.rs`, `docs/SPEC-STAGE6.md`
- `a9c2f94`: `docs/SPEC-STAGE7.md`
- `09fdb7e`: `docs/SPEC-STAGE7.1.md`
- `05a54cb`: `docs/SPEC-STAGE8.0.md`
- `8e85f32`: `docs/SPEC-STAGE8.1.md`
- `293c67b`: `docs/SPEC-STAGE8.2.md`
- `b56503f`: `docs/SPEC-STAGE9.md`
- `b58619e`: `docs/SPEC-STAGE9.1.md`
- `de571de`: `docs/SPEC-STAGE10.md`
- Branch `v1` at `73249d7` untouched.
