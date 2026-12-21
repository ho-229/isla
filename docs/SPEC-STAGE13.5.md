# ISLA v2 Stage 13.5 Pre-Registration Specification
## Dormant Memory Learning Geometry (`M_u = (mu_0, P_0)`), Experience-Shaped Meta-Geometry, & Exact Compensated Energy Conservation

**Status**: FROZEN PRE-REGISTRATION (Commit 1) — Core (`crates/isla-core/`), `verify 6/6`, development suite (`crates/isla-lab/tests/stage13_5_dev.rs`), confirmatory suite (`crates/isla-lab/src/dynamics/s13_5.rs`), and this specification are frozen BEFORE executing strictly unseen confirmatory seeds **`31700..=31747`** (Commit 2).

**Archive & Seed Separation**:
- Frozen historical archives remain strictly read-only: `v1` (`73249d7`), `archive/v2-symbolic` (`496e244`), `archive/v2-stage12` (`16b6d66`), and `archive/probe-stage13-3-schur-shadow` (`e0232fe`).
- Development suite (`crates/isla-lab/tests/stage13_5_dev.rs`): `795000..=795047` (48 dev seeds, strictly disjoint from all confirmatory seeds).
- Hard architectural invariants (`verify 6/6`): `9090..=9099`, `8890..=8899`, `8990..=8999`.
- Strictly unseen confirmatory suite (`crates/isla-lab/src/dynamics/s13_5.rs`): **`31700..=31747`** (48 unseen seeds, NEVER executed before Commit 2).

---

## 1. Scientific Question & Core Architectural Scope

Stage 13.5 answers the handoff question left open by Stage 13.4:

> **When a previously proven structure becomes dormant (`c == 0 && proven`) while its inputs remain continuously excited, how should its past consolidated usage shape future re-learning when old or modified laws return unannounced — and can multiple silent returns shape that learning geometry itself?**

All Stage 13.5 dormant-memory mechanisms live inside a pure acyclic leaf module `crates/isla-core/src/dynamics/unified/dormant.rs` (`DormantQueryRef<'_>`, `DormantMemoryState`), strictly opt-in via `UnifiedDynConfig::dormant_mode` (`#[default] DormantMode::Off` preserves Stage 13.4 behavior, while Stage 13.5 additionally fixes the Stage 13.4 Kahan/TwoSum energy-conservation ledger globally):

1. **Consolidated Long-Term Usage Template (`UniUnit::w_mem`)**:
   - Slowly consolidated ONLY while a unit is active (`c > 0`), statistically valid, and earning positive fast reward gain (`g_r_fast_ema > 0.08 && g_r_act > 0.04`).
   - Locks immediately upon unannounced task switches and stays **strictly read-only while dormant (`c == 0`)**, preventing both always-excited washout (`w_trial -> 0`) and white-noise template corruption.
   - Consolidated dormant ancestor cones are protected up to `dormant_cap` during finite-capacity eviction.
2. **Trace-Conserved Dormant Learning Geometry `M_u = (mu_0, P_0(eta))` (`DormantMode`: `Off`, `Rank1G`, `Isotropic`, `Anisotropic`, `MetaLearned`)**:
   - Prior mean $\mu_0 = \gamma_0 c_{\text{struct}} w_{\text{mem}}$ and prior covariance
     $$P_0(\eta) = c_{\text{struct}} c_0 \big[(1 - \eta) I_A + \eta A \hat v \hat v^\top\big], \qquad \operatorname{Tr}(P_0) = A c_{\text{struct}} c_0$$
     (with deterministic trace-preserving orthogonal negative control `ProbeOverrides::shuffle_dormant_prior`).
   - **Zero-Origin Dormant Feature (`unit_x_zero_origin`, P0 Fix)**: Removes ONLY linear projection onto non-constant active states `phi[1..]` (ZERO `q_proj[0]` / `u.x_mean` intercept term), guaranteeing exact `0.0` dormant contribution at fixed origin `states == 0` and bit-exact cross-action origin invariance even during awake dormant returns.
   - **Strictly Pre-Update Prequential Credit (`P1` Fix)**: Per-action incumbent reliability `gamma[act]` and dormant Kalman-OU / Page CUSUM scoring BOTH evaluate against the pre-update residual `e_inc = reward - r_cal_pre` BEFORE updating `gamma[act]` or `b_fast`.
3. **Permission Separation & Interface-Independent Meta-Learning (`P1` + `P0-2` Fixes)**:
   - While dormant (`u.c == 0.0`), fast `b_fast` may modulate present action values once Page's CUSUM opens, while `u.w_mem` and `MetaLearned` (`gamma0, eta, aperture, certified_returns`) stay **strictly read-only**.
   - Return certification and `MetaLearned` updates commit **ONLY** upon full multi-block prospective `Propose != Validate` promotion into the final effective `active_ids` (`peek_promoted_warm_weights` -> `sync_active_core_with_old_means` -> `commit_effective_promotion`), completely independent of call interface (`step_transition` vs. `step_transition_with_policy`), `enable_action_value`, or `predict_obs`.
   - `transplant_dormant_meta_from` (`copy_meta_from`) is a **strict parameter-only** causal intervention copying only `(meta_gamma0, meta_eta, meta_aperture, dir_consist_ema)` without touching any dormant runtime entry.
4. **Exact Compensated Energy Conservation (`KahanSum` + Knuth `TwoSum` Split Remainder)**:
   - Eliminates both Stage 13.4's `1.819e-12` cumulative rounding exceedance and multi-hop `(1 - beta) * f_i + beta * f_i` sub-ULP trophic split drift (`conservation_error < 1e-15` across 30k+ steps).
5. **Strict Attribution Separation from Stage 13.6**:
   - `crates/isla-core/src/dynamics/unified_nom.rs` is kept verbatim at Stage 13.4 (`b901ce6`); structural-translator teardown is deliberately deferred to **Stage 13.6** so Stage 13.5 behavior and never-return baseline (`Off = +0.6894`) remain cleanly isolated.

---

## 2. Explicit Scientific & Scope Boundaries

1. **Directional Bias Carries Mismatch Cost**: Experience-shaped meta-geometry (`MetaLearned`) accelerates adaptation when future returns match past history (`Intact`, `Reversed`, `Permuted`), while degrading early returns when the future contradicts past history. No claim is made of universal net improvement over arbitrary mismatched future distributions; matched, mismatched, and 9-cell equal-weight means are ALL reported verbatim.
2. **Epistemic Silence vs. Behavioral Probing in White Noise**: Experienced agents (`A -> B`) entering 4,096 steps of independent continuous-excitation white noise keep epistemic certification and long-term templates silent (`0` template rewrites, `<= 2/48` false return certifications), while transient CUSUM fluctuations still induce bounded **behavioral probing** (`~3%–5%` of steps where removing the dormant term changes the greedy action). Both metrics are reported separately and verbatim.
3. **Baseline Role for Stage 13.6 Scaffolding Teardown**: `dormant.rs` (~1,000 lines of explicit equations) establishes a quantitative behavioral-transplant benchmark (*"does past experience shape future learning direction, and can future real experience correct it?"*) that Stage 13.6 must preserve as explicit scaffolding is torn down.

---

## 3. Hard Architectural Invariants (`verify 6/6`)

All six suites in `crates/isla-lab/src/verify/` must PASS verbatim, including the strengthened `coord_rollout` invariant:
- Step-by-step zero cross-action drift across 160 updates under `DormantMode::{Off, Anisotropic, MetaLearned}`;
- **Non-zero-mean (`{0, 1}`) real awake dormant-return fixed-origin invariance**: zero drift (`to_bits()` exact) on unexecuted actions at `states == 0` across every comparable step while `active_dormant_gate > 0.0`.

---

## 4. Pre-Registered 6-Experiment Confirmatory Suite (`R135-1`..`R135-6`, 48 Unseen Seeds `31700..=31747`)

Evaluated ONCE on **`31700..=31747`** in Commit 2 using deterministic pure-stdlib `std::thread::scope` seed parallelism (`par_map_seeds`, bit-identical to sequential order) and recorded verbatim in `README.md`. **Every experiment tracks its own independent `max_cons < 1e-12`**. Overall Stage 13.5 PASS requires ALL SIX gates (`R135-1..R135-6`) to pass.

### `R135-1`: Consolidated Template Retention Under 8,192 Steps Always-Excited (`±1`)
- 10-channel `±1` continuous excitation: Phase A (`6,144` steps, `o[0]*o[1]`) -> Phase B (`8,192` steps, `o[2]*o[3]`), `cap = 1`, `DormantMode::Anisotropic`.
- **Gates**: `discovered_A >= 42/48`, `survived_B == discovered_A`, `w_trial med|w| < 0.10`, `w_mem med|w| >= 0.80`, `sign_ok + 1 >= survived_B`, `max_cons < 1e-12`.

### `R135-2`: 4-Action 10-Channel Closed-Loop Learning Geometry (`Intact / Reversed / Permuted`)
- 5 arms (`Off`, `Rank1G`, `Isotropic`, `Anisotropic`, `ShufPrior`) across exact norm-matched orthogonal 4-action returns (`eps = 0.25`, exploration cost included).
- **Gates**:
  - `Anisotropic` 32-step `Intact`: beats `Off` by `>= +0.25`, beats `Isotropic` by `>= +0.020`, beats `ShufPrior` by `>= +0.040`;
  - `Anisotropic` 32-step `Reversed`: beats `Off` by `>= +0.25`, beats `Isotropic` by `>= +0.020`, beats `ShufPrior` by `>= +0.030`;
  - `Anisotropic` 128-step `Permuted`: beats `Rank1G` by `>= +0.35` and beats `Off` by `>= +0.40`;
  - `max_cons < 1e-12`.

### `R135-3`: Varying-Price + 20% Noise 10-Channel 4-World Fork (`512` Steps)
- 4 worlds (`Intact o0*o1`, `Reversed -o0*o1`, `1-Input o0*o4`, `2-Input o4*o5`), `Off / Rank1G / Isotropic / Anisotropic`, reporting full `Aniso - Off` distributions (`mean, median, p10, p95, min, max`).
- **Gates**:
  - `Aniso - Off` 128-step `Intact >= +0.080`, 128-step `Reversed >= +0.080`;
  - No negative transfer on 512-step `1-Input` and `2-Input` (`>= -0.020` on both);
  - `max_cons < 1e-12`.

### `R135-4`: Tight-Capacity Never-Return (`24/4`, `L1->L2->L3->L4`) & Empty-Pool White-Noise Silence
- **Gates**:
  - `Anisotropic` and `MetaLearned` full-life return `>= Off - 0.020`;
  - Empty-pool 10-channel 4-action white-noise silence: `48/48` on BOTH `Anisotropic` and `MetaLearned` (`max_c_seen == 0.0 && active_steps_total == 0 && dormant_evals_total == 0`);
  - `max_cons < 1e-12`.

### `R135-5`: Multi-Episode Unannounced Silent Returns & Strict Parameter-Only Behavioral Transplant
- 4 unannounced 6-episode histories (`M_intact`, `M_flip`, `M_perm`, `M_drift`) under `DormantMode::MetaLearned` + strict parameter-only transplant onto a common `A -> B` checkpoint compared against the untransplanted baseline across `Intact (+v)`, `Reversed (-v)`, and `Permuted (Pv)`.
- **Gates**:
  - Parameter differentiation: `M_intact mean(gamma0) > +0.30`, `M_flip mean(gamma0) < -0.30`, `M_intact` and `M_flip mean(eta) > M_perm mean(eta) + 0.20`, `M_intact mean(aperture) > M_drift mean(aperture) + 0.30`;
  - Causal cleanliness: `first_step_greedy_changed == 0/576`;
  - **Actual 32-step behavioral transplant gain & diagonal donor dominance**:
    - `Future Intact (+v)`: matched (`M_intact`) beats untransplanted by `>= +0.030` AND dominates all 3 other donors by `>= +0.015`;
    - `Future Reversed (-v)`: matched (`M_flip`) beats untransplanted by `>= +0.030` AND dominates all 3 other donors by `>= +0.015`;
    - `Future Permuted (Pv)`: matched (`M_perm`) beats untransplanted (`> 0.0`) AND dominates `M_intact`, `M_flip`, and `M_drift` by `>= +0.040`;
    - Overall 3-future matched mean gain over untransplanted `>= +0.035` AND matched exceeds mismatched by `>= +0.050`;
  - Mismatched mean & 9-cell equal-weight mean reported verbatim (non-gated disclosure);
  - `max_cons < 1e-12`.

### `R135-6`: Experienced Agent (`A -> B`) Entering 4,096 Steps of Continuous-Excitation White Noise
- Evaluated on BOTH `Anisotropic` and `MetaLearned`, separating epistemic certification from same-state behavioral probing (`query_q_values_without_dormant()`).
- **Gates (both modes)**:
  - Epistemic silence: `false_cert_seeds <= 2/48`, `template_rewritten == 0`, `template_sign_flipped == 0`;
  - Post-noise Intact 32-step recovery `mean >= +0.32`;
  - `max_cons < 1e-12`;
- **Verbatim Non-Gated Disclosure**: `seeds_changed / 48` and `steps_changed %` (same-state behavioral probing rate during white noise).

---

## 5. Stop Conditions & Handoff to Stage 13.6

- Any gate failure in `R135-1..R135-6` is recorded verbatim as `FAIL` in `README.md` without post-hoc threshold edits or Commit 1 modifications; historical Stage 13.0–13.4 confirmatory suites are also re-run and recorded verbatim.
- Upon recording Stage 13.5 Commit 2, proceed to **Stage 13.6** (scaffolding teardown in `unified_nom.rs` and `dormant.rs`), retaining `R135-5`'s strict parameter-only behavioral-transplant benchmark as an explicit non-regression criterion alongside 3/4/5-way composition, 64-step gated memory, and never-return capacity performance.
