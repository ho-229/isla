# ISLA v2 Stage 7.1 Specification and Pre-Registration: Evidence Lifecycle, Four-Quadrant Equivalence & Continuous-to-Action Unification (`S71-E1..E3`, `M4a..M4c`)

> **Scope**: Focused architectural consolidation of `crates/isla-core/src/relation/` resolving the core defects exposed by independent audit of Stage 7 (`a9c2f94` / `2b06866`):
> 1. **Evidence & Permission Lifecycle**: strict single-update-per-sample invariant across promotion boundaries, true scale invariance (`1e-3x` to `1e+3x`), strict `Think / Predict / Act` enforcement (zero `Think` leakage into outputs), verified 2-step `active_plan` credit regression, and `scalar_surprise_only` output-dimension separation (with dynamic-mean vs. fixed-zero-center controls).
> 2. **Four-Quadrant Equivalence & Knowledge Sharing vs. State Destruction**: bilateral AND unilateral coverage protection (`Unknown`), fast/slow two-track equivalence testing (unbounded stationary TOST alongside discounted surprise) separating read-only knowledge sharing (`SharedTentative`) from irreversible state destruction (`VerifiedEquivalent`).
> 3. **Continuous-to-Action Unification (`M4a -> M4b -> M4c`)**: removes Stage 7's split pipeline so gated continuous latches `r`, learned geometric predicates `phi(z)` (over unified workspace `z = [cont, latches]`), recursive hidden modes `G(q, [disc, geo_bits, prev_act])`, and action-value selection (`query_action` / `step_control`) operate inside ONE closed loop driven purely by action rewards.
>
> **Strict Freeze Invariants**:
> - Stages 1–4 (`3fa34ca`), blind probes (`691af51`), Stage 5.1 (`2e828b9`), Stage 6 (`e443f89`), historical `docs/SPEC-STAGE7.md` (`a9c2f94`), and branch `v1` (`73249d7`) remain **100% untouched**.
> - `crates/isla-core/src/relation/`, `tests_stage7.rs`, `verify.rs`, and this file (`docs/SPEC-STAGE7.1.md`) are **frozen together in Commit 1** after dev-only verification on `9500..=9599`, strictly before writing or executing any confirmatory seed in `27000..=27023`.
> - Commit 2 adds `crates/isla-lab/src/stage7_1.rs` on 24 strictly unseen confirmatory seeds `27000..=27023` and records raw outputs verbatim in `README.md` with **zero diff** to `crates/isla-core/` or `docs/SPEC-STAGE7.1.md`.

---

## 1. Architectural Invariants & Upgrades (`crates/isla-core/src/relation/`)

1. **Single-Update-Per-Sample Invariant**:
   - No hypothesis (`RlsAffine`, `GeoPredicate`, `ActionOutcomeStats`, `MeanVecBaseline`) may update its parameters more than once on any single real observation.
   - Shadow promotion transfers an already-updated shadow and its permission into the live slot and skips secondary parameter updates on that tick (preserving nomination scheduling).
2. **True Scale-Invariant Prequential Gate (`PrequentialTest`)**:
   - Drops Stage 7's hardcoded `mean_d > 1e-4` floor and `1e-6` variance clamp.
   - Uses strictly scale-relative thresholds (`mean_d > 0.0`, `sum_base > min_base_per_step * n` where continuous `min_base_per_step = 0.005 * scale.var().max(1e-24)`, `t_stat() >= 3.29`, `rel_reduction() >= 0.15`), invariant across `1e-3x .. 1e+3x` target scaling.
3. **Strict `Think / Predict / Act` & Verified 2-Step Plan Credit**:
   - `Perm::Think` predictors never govern external `query`/`step_frozen` predictions (fallback to baseline mean).
   - `Perm::Act` requires validated action coverage (`n_eff >= N_ACT_MIN`) and positive advantage over baseline/alternatives.
   - Multi-step 2-step subgoal planning (`PlanGate`) verifies `prev_prev_act == Some(prep) && prev_act == Some(goal)` before updating any plan gate, tested directly via counterfactual wrong-action injection in `verify`.
   - `scalar_surprise_only` transfers only the discovered `ModeGraph` topology without overwriting `out_dim` continuous predictors, and adds `scalar_surprise_zero_center` to isolate reference-model drift ($\|v - m\|^2 - \|-v - m\|^2 = -4\langle v, m\rangle$) from zero-centered magnitude.
4. **Four-State Interventional Equivalence (`Unknown / Distinguishable / SharedTentative / VerifiedEquivalent`)**:
   - Each `(mode, ctx, action)` outcome tracker maintains BOTH:
     - **Fast discounted track** (`GAMMA = 0.97`): detects rapid regime shifts and `Distinguishable` gaps;
     - **Slow unbounded stationary track** (`n_long`, `mean_long`, `m2_long`, reset on persistent local CUSUM shift detection `shift_cusum >= 10.0` from standardized `|mean_fast - mean_long| / (se_fast + 0.02)`): enables tight equivalence confidence bounds even in high-noise worlds.
   - Pairwise `classify_pair(q_i, q_j)` enforces:
     - **Bilateral & unilateral coverage guard**: if ANY `(ctx, action)` has `n_eff_i < N_COV || n_eff_j < N_COV` (`N_COV = 8.0`), return `Distinguishable` if both sides already have `n_total >= 4` with sharp disagreement (`|mean_i - mean_j| >= 0.60`), otherwise **`Unknown { probe_state, probe_action }`** (strictly forbids both sharing and merging!).
     - **`Distinguishable`**: any `(ctx, action)` has significant gap on fast OR slow track (`diff - 3.0 * se >= 0.15`).
     - **`VerifiedEquivalent`**: all `(ctx, action)` cells are covered on both sides, none distinguishable, AND every cell satisfies the slow-track TOST equivalence bound `|mean_long_i - mean_long_j| + 3.0 * se_long <= 0.20` AND fast agreement `|mean_fast_i - mean_fast_j| <= 0.15` -> authorized for pure Moore bisimulation state destruction.
     - **`SharedTentative`**: all cells covered and currently indistinguishable, but slow-track equivalence CI not yet tight enough for destruction -> **retains distinct historical state identities** in `ModeGraph` while permitting read-only pooled readout sharing to reduce variance (instantly unshared if future evidence distinguishes them).
5. **Single Unified Continuous-to-Action Pipeline**:
   - Workspace `z_t = [cont_t, latch_vals]` feeds BOTH `RlsAffine` and `GeoPredicatePool`.
   - Action-conditioned binary reward residuals directly drive `Latch` discovery (via prequential clipped-linear Brier gain per executed action) and `GeoPredicatePool` (`Halfspace` / `DiagBall`) nomination.
   - Promoted `GeoPredicate`s lock their learned parameters once mature (`n_post >= 400 && brier_ema < 0.08`, replaceable only by a higher-evidence shadow with `version += 1`), preventing downstream mode shifts from corrupting reusable concepts.
   - Evaluated `geo_bits = [phi_k(z_t)]` feed directly into `ModeGraph` transitions `u_t = [disc_t, geo_bits, one_hot(prev_act)]` AND index per-mode `(ctx, action)` outcome tables, consumed natively by `query_action(cont, disc, prev_act)` and `select_action_frozen(cont, disc, prev_act)`.

---

## 2. Hard Invariants (`isla-lab verify`)

- All existing Stage 1–7 `verify` checks PASS, plus new `stage7_1_lifecycle` check asserting:
  1. Single-update-per-sample on latch, mode, and geometric-predicate promotion ticks;
  2. `1e-3x` and `1e+3x` target-scaling invariance on continuous mode discovery;
  3. Zero `Think` prediction leakage before promotion;
  4. Counterfactual wrong-action injection (`plan 0->1`, actual `2->1`) writes **zero** credit to `PlanGate(0, 1)`;
  5. `query_action == select_action_frozen` with continuous inputs and `model_bytes()` invariance.

---

## 3. Confirmatory Suite (`24` Strictly Unseen Seeds `27000..=27023`)

**Seed Disjointness**:
- Stage 7.1 dev / unit tests: `9500..=9599`
- Stages 1–7 & prior independent audits: `20100..=26999`
- **Stage 7.1 confirmatory**: **24 strictly unseen seeds `27000..=27023`**

| ID | Task | Protocol | Frozen Acceptance (`27000..=27023`) |
|---|---|---|---|
| `S71-E1` | **Scale Invariance & Scalar-Surprise Reference Decomposition** | `M2` rotated 2D hidden dynamics at **`1e-3x` target scale** (`sigma = 2e-5`) AND **`1e+3x` target scale** (`sigma = 20.0`), plus paired `scalar_surprise_zero_center = true` vs. `scalar_surprise_only = true` (dynamic mean, preserving 2D output dimension). | `>= 20/24` pass BOTH `1e-3x` and `1e+3x` (`n_modes == 2`, `dir_acc >= 0.99`, normalized `RMSE / scale < 0.10`) AND `zero_center` splits `<= 1/24`. |
| `S71-E2` | **Four-Quadrant Equivalence (Bilateral Missing, Unilateral Missing, 25% Noise Real Diff, Fair Coin Redundancy)** | (a) Bilateral missing (`0` and `5` visits on action 1: `q0` fails vs `q1` wins): `0` false merges; (b) Unilateral missing (`Unknown` gate + Branch A merge / Branch B stay split); (c) World A (`25%` reward flip noise on hidden parity, `1,200` noisy steps): `0` false merges & frozen greedy acc `>= 0.98`; (d) World B (same pre-trained 2-state parity -> `2,000` steps fair `50/50` coin under random actions): recovers `n_modes == 1` via pure bisimulation (`delta_pruned == 0`) AND paired `enable_bisim = false` stays `n_modes == 2` (`<= 2/24` collapse). | `24/24` pass `(a)` & `(b)`, `>= 21/24` pass `(c)` (zero false merges), `>= 20/24` pass `(d)` AND `bisim_off <= 2/24`. |
| `M4a` | **Continuous Relation Drives Action Selection ($a^* = \mathbf{1}[x > 0]$)** | `3` continuous dims (`1` active $x \sim \mathcal{N}(0, 1)$ + `2` Gaussian distractors, randomly permuted per seed), `2` actions (`a* = 1[x > 0]`, randomly permuted per seed). Pure reward-only training (`1,200` steps random exploration). Frozen eval (`200` pairs `(x, -x)`): accuracy, proposal coverage, AND paired counterfactual flip rate (`query_action(x) != query_action(-x)`). | `>= 22/24` seeds: `acc >= 0.95`, `coverage >= 0.95`, `counterfactual_flip >= 0.92`, `model_bytes` invariant, `query_action == select_action_frozen`. |
| `M4b` | **Latched Continuous Variable × Continuous Geometry Drives Action ($a^* = \mathbf{1}[x > c]$)** | `3` continuous dims + `3` discrete dims (`1` cue pulse + `2` distractors, permuted & polarity-inverted), `2` actions (permuted). Episode: random $c \sim \mathcal{U}[-5, 5]$ on cue step, disappears for `1..=5` distractor steps, then $x \sim \mathcal{U}[-5, 5]$ arrives; agent picks action `a` and gets ONLY binary reward `1[a == (x > c)]`. Train `1,000` episodes. Frozen eval (`100` in-range + `100` unseen `[-25, 25]` pairs with `10..=20` step delays AND counterfactual `(x, c)` swap test). Paired `no_latch` ablation. | `>= 20/24` seeds: `latched_slots >= 1`, `in_acc >= 0.92`, `oo_acc >= 0.92`, `swap_flip >= 0.88`, `model_bytes` invariant; `no_latch` passes `<= 1/24`. |
| `M4c` | **Reuse of Learned Continuous Relation Inside Hidden-Mode Control ($a^* = \mathbf{1}[x > c] \oplus q$)** | Seamless continuation from trained `M4b`: an unobserved binary mode $q$ now flips on an anonymous permuted/inverted discrete pulse (`1,000` episodes, pure binary reward `1[a == ((x > c) ^ q)]`). Frozen eval (`120` unseen `[-25, 25]` episodes across both $q \in \{0, 1\}$, `10..=20` step delays, verifying BOTH `x <-> c` swap flip AND `q` toggle flip). Plus non-gating `M4c-cold` (single-stage zero-curriculum cold start) reported honestly as diagnostic. | `>= 20/24` seeds: `n_modes == 2`, `acc_q0 >= 0.90`, `acc_q1 >= 0.90`, `swap_flip >= 0.85`, `mode_flip >= 0.90`, `model_bytes` invariant. |

---

## 4. Stop Conditions

- Once frozen in Commit 1, any failure across `S71-E1`, `S71-E2`, `M4a`, `M4b`, `M4c`, or ablations on `27000..=27023` is reported verbatim in `README.md` with **zero edits** to `crates/isla-core/` or `docs/SPEC-STAGE7.1.md`.
