# ISLA v2 Stage 13.9 Pre-Registration Specification
## Full-Lifecycle Pinned-Origin Deployment Consistency, Actual Deployed Functional Perturbation (`D_deploy_old` vs. `D_deploy_full`), & Unified External Exit (SUB-2)

**Status**: FROZEN PRE-REGISTRATION (Commit 1) — Core (`crates/isla-core/`, with `dormant.rs` strictly unchanged), `verify 6/6`, development suite (`crates/isla-lab/tests/stage13_9_dev.rs`), confirmatory suite (`crates/isla-lab/src/dynamics/s13_9/`), and this specification are frozen BEFORE executing strictly unseen confirmatory seeds **`32100..=32147`** (Commit 2).

**Archive & Seed Separation**:
- Frozen archives remain strictly read-only: `v1` (`73249d7`), `archive/v2-symbolic` (`496e244`), `archive/v2-stage12` (`16b6d66`), and `archive/probe-stage13-3-schur-shadow` (`e0232fe`).
- Development suite (`crates/isla-lab/tests/stage13_9_dev.rs`): `861000..=866999` (strictly disjoint from all confirmatory seeds).
- Hard architectural invariants (`verify 6/6`): `9090..=9122`, `8890..=8899`, `8990..=8999`.
- Strictly unseen confirmatory suite (`crates/isla-lab/src/dynamics/s13_9/`): **`32100..=32147`** (48 unseen seeds, NEVER executed before Commit 2).

---

## 1. Scientific Motivation & Converged Architecture

Independent adversarial audits of Stage 13.8 (`252429a`) exposed one unified structural root cause across five concrete failure modes: **a candidate organization was validated under one set of readout/coverage assumptions, then deployed under a different fixed-origin / cross-action reality**, while legacy single-unit exit paths bypassed unified organization credit:

1. **Cross-Action Origin Leakage Through Global Means & Partial Coverage**:
   - `LinRls::contract_schur` and `evo.rs` (`r_core`, `u_core` for `gamma > 0`, `obs_core`, `state_core`) used global action-pooled `old_means` when contracting columns, allowing mean shifts on executed Action 1 to drift unexecuted Action 0's origin (`0.5000 -> 0.2389 / 0.7589` on reward; `0.4936 -> 0.3335 / 0.6526` on `gamma = 0.8` Q-values).
   - Shadow evaluation heads learned independent intercepts `w_prop[0]`, so whenever Action 0 accumulated `>= SHADOW_WARMUP = 16` steps inside an active proposal and then stopped executing, committing the proposal on Action 1 overwrote Action 0's origin `w[0]` (`24/24` drift).
   - Post-hoc clamping of `w_prop[0]` at commit time broke validation-deployment consistency because slopes, covariance, and block statistics had been learned under a different (free-intercept) constraint.
2. **Unpriced Actual Deployment Cost & Unidentified Risk Holes**:
   - Schur-optimal drop energy $D_{\mathrm{opt}}$ underestimated actual fixed-origin deployed perturbation $D_{\mathrm{deploy,old}}$ on non-zero-mean features (`0.2025` vs. `0.4050` on `{0, 1}`), while 3-action `act_pass` swaps priced risk using `[0, 1]`-clamped dimensionless units instead of raw reward-unit RMS.
   - Missing `next_obs` (`terminal = true`), low-probability actions (`p = 0%..5%`), and sheared/mixed absent directions (`S_1 = [x, (x+z)/2]` with `z = 0`) could erase historical credit or trigger unverified drops.
   - Four hidden absolute tolerances (`r_var_ema.max(1e-4)` in swap/expand nomination, `TwoArmStat::eff_df_with_prior` $c^4$ denominator `den > 1e-18`, `greedy_argmax` `1e-9`, `drop_functional_exposure` `1e-18`) broke exact `1e-3..1e+3` reward scale invariance.
3. **Dual Exit Engine & Inverted Join-Drop Hysteresis**:
   - Legacy `stay_ext / obs_ch_stay / act_stay` in `mod.rs` and descendant-cone eviction in `evo.rs` could evict externally active units outside `OrgProposal`, while Stage 13.8's `EPS_DIM = 2 * ACTIVATE_MIN_GAIN` created inverted join-drop hysteresis against `ACTIVATE_MIN_GAIN` (`0.9% R^2` weak signals could join and immediately be dropped).

Stage 13.9 resolves these with a single converged contract (while keeping `dormant.rs` **strictly unchanged**, deferring SUB-3 `meta_eta` freezing):

1. **Single Action-Local Fixed-Origin Contraction (`unified_rls.rs::LinRls::contract_preserving_origin`)**:
   - Deletes `contract_schur` and eliminates global `old_ext_means` across ALL action-indexed heads (`r_core`, `u_core`, `v_state`, `obs_core` in `evo.rs`, and `state_core` in `latent.rs`).
   - Uses strictly Action `a`'s own PSD empirical second-moment matrix `self.cov` via rank-revealing Cholesky to project dropped columns $D$ onto kept feature columns $K$, keeping `(w[0], h[0])` **bit-exact** and preserving the principal submatrix `P[keep, keep]`.
   - Restricts non-dormant free-slot join warm-start strictly to executed action `act` (`Vec<Option<f64>>`), leaving unexecuted actions bit-exact at both origin and arbitrary points.
2. **Full-Lifecycle Pinned-Origin Shadow Organizations (`unified_rls.rs` + `org_shadow/` + `mod.rs`)**:
   - Every shadow head is born (`build_proposal`), updated (`update_pinned_origin_with_mode_ex` strictly on slope subspace `1..d`), synced (`sync_origin_from` ONLY on executed action `act` AFTER `update_readouts_and_variances`), validated, and committed under the **exact same incumbent fixed-origin constraint** (`prop.w[0].to_bits() == inc.w[0].to_bits()` at every step for every action, ZERO post-hoc intercept clamping).
3. **Single-Source-of-Truth Deployment & Explicit `D_deploy_old` vs. `D_deploy_full` Separation (`org_shadow/mod.rs`)**:
   - `planned_deploy_r_head` and `planned_deploy_obs_head` are shared identically by directional exposure, unidentified risk, read-only `preview_org_drop_perturbation`, and commit (`UnifiedDynStats::last_org_commit`).
   - Explicitly separates Schur-optimal loss $D_{\mathrm{opt}}$, old-basis deployed perturbation $D_{\mathrm{deploy,old}} = (w_{\mathrm{deploy}}|_S - w_{\mathrm{old}})^\top \hat\Sigma_{S,a} (w_{\mathrm{deploy}}|_S - w_{\mathrm{old}})$ (equals full perturbation on pure contractions and unexecuted actions where $w_A = 0$), and full-function perturbation $D_{\mathrm{deploy,full}}$ over the joint union basis $S \cup S'$ including newly added columns $A$.
   - Prices unidentified risk on untested actions/directions using $D_{\mathrm{deploy,old}}$ (with `GL(d)`-invariant target-separated conditional exposure `I_t(a, k)` using historical variance `s_obs_res_hist` on `terminal = true` steps, and unclamped raw reward-unit RMS $\sqrt{\text{r\_unid\_raw\_mse}}$ on `act_pass` swaps).
   - Audits every commit honestly into `OrgCommitKind::{Expansion, CapacityDisplacement, EpistemicContraction, RiskOvercomeContraction}` plus `by_reward_pred / by_obs_pred / by_action_value` and cumulative counters.
4. **SUB-2 Unified External Exit + Option B (`1*lambda`) Baseline & Option A (`2*lambda`) Control**:
   - Deletes legacy `stay_ext / obs_ch_stay / act_stay` in `mod.rs`, enforces incumbent-preservation over free-slot joins in `evo.rs`, and protects live externally active descendants from pool eviction when trophic flow is active so **ALL external active exits go strictly through `OrgProposal` (`Bypass = 0`)**.
   - Guards `action_protected()` units in Contraction against absent IPW positivity (`ipw_valid_steps < 8 * 32`), preventing predictive parsimony from dropping protected policy drivers during low-exploration exploitation (`eps = 0.01`) while still allowing joint IPW evaluation when positivity holds.
   - Sets **Option B (`EPS_DIM = 1 * ACTIVATE_MIN_GAIN`)** as the architectural baseline and keeps **Option A (`2 * ACTIVATE_MIN_GAIN`)** permanently available as paired control via `ProbeOverrides::double_contract_eps`.
   - Splits `unified_stats.rs` (`LinRls` -> `unified_rls.rs`) and `org_shadow.rs` (`org_shadow/{mod.rs, spawn.rs, tests.rs}`) cleanly under 2,000 lines per file (`deslop-please --lang rust` 0 errors).

---

## 2. Explicit Scientific Boundaries & Preserved Negative Findings (Disclosed Verbatim)

1. **`DEV135-6` White-Noise Recovery Trade-Off (`R139-4a`)**:
   - Under full-lifecycle pinned-origin deployment with `dormant.rs` frozen, 48/48 seeds cleanly clear Task B during 4,096 white-noise steps (`EndAct = 0.00`, `0` false certifications, `0` rewrites, `0` sign flips), **but** 32-step post-noise recovery `Intact m32` falls from the pre-13.9 `+0.35..+0.45` range to `~+0.26..+0.29`. Independent diagnosis confirmed that part of the prior `+0.45` came from shadow contraction resetting all 4 actions' `w[0]` and `P[0,0]` (erasing Task B's policy-selected residual on `r_core`). Per strict non-gaming discipline, this negative result is preserved verbatim without adding rules around the `0.35` threshold.
2. **Option B (`1*lambda`) vs. Option A (`2*lambda`) Clearance-Speed & Resource Trade-Off (`R139-5`, `R139-6`)**:
   - Option B eliminates inverted join-drop hysteresis and retains `0.9% R^2` weak signals without premature eviction, **but** under adaptive forgetting (`AdaptRLS` / `AdaptRLS + DirFrg`), B clears dead units in white noise roughly `2.4x` slower than A in median steps (`~2,260` vs. `~940`, max `~9.8k` vs. `~2.6k`) and leaves higher `L4 F3 EndAct` (`~3.9..4.5` vs. `~2.2..2.4`). There is currently **no claim** that B universally outperforms A in full-life return (`95%` paired CI crosses zero on development L4 seeds); both B and A are reported side by side verbatim.
3. **Dead Non-Zero-Mean Cleanup Under Fixed `lambda = 1.0` (`L3a`)**:
   - Under pinned-origin shadow heads and non-forgetting fixed RLS (`readout_lambda = 1.0`), dropping a dead `{0, 1}` unit before `r_core`'s own `w[0]` catches up does not yield an instantaneous MSE reduction (`3/24` in 4k steps vs. `14/24` under adaptive RLS). This is honest deployment consistency rather than a defect.
4. **Historical Dev Tests Superseded by Stage 13.9 (`#[ignore]`, Assertions Untouched)**:
   - Historical confirmatory suites `s13_0..s13_8` remain **100% unchanged** and are re-run verbatim in Commit 2.
   - Ten historical dev tests in `crates/isla-lab/tests/` whose assertions explicitly test pre-13.9 global-mean intercept drift (`dev131_1`), pre-SUB-2 legacy exit (`dev137_1`, `dev138_1`, `dev138_2`), pre-13.9 `2*lambda` 3k-step WN / `Pair-B` / MPC / short-horizon meta thresholds (`dev132_1`, `dev135_5`, `dev136_3`, `dev137_2`, `dev137_3`), or pre-pinned-origin `DEV135-6 >= 0.35` (`dev135_6`) are annotated with `#[ignore = "Superseded by Stage 13.9 ..."]` **without altering a single assertion line inside them** so `cargo test -- --ignored` reproduces them verbatim.

---

## 3. Hard Architectural Invariants (`verify 6/6` + `isla-core 28/28`)

- `verify 6/6` (`core_dyn.rs` `1g`, seed `9122`) permanently enforces:
  1. `gamma = 0.8` TD head + `predict_obs = true` + `enable_adaptive_rls = true` + `enable_directional_forgetting = true` + partial coverage `k_a0 = 16` inside an active swap proposal preserves bit-exact `R`, `Q`, and `Obs` fixed origins on Action 0 across every subsequent Action 1 step through commit;
  2. `stats().last_org_commit` separates `deployed_pert_old` vs. `deployed_pert_full` (`action_pert_r[1].2 > action_pert_r[1].1 + 0.4`);
  3. All prior Stage 13.0–13.8 invariants remain active (`1e-3..1e+3` scale invariance `< 1e-12`, whole-org `inc_gamma` `GL(2)` equivariance, `Kahan < 1e-12`, zero-dangling, read-only `RolloutView`, `learn = false`, checkpoint exactness).
- `crates/isla-core` (`28/28` unit tests) adds `pinned_origin_shadow_preserves_partial_cov_and_gamma_td_origin`.

---

## 4. Pre-Registered 6-Experiment Confirmatory Suite (`R139-1`..`R139-6`, Unseen Seeds `32100..=32147`)

Evaluated ONCE on strictly unseen seeds **`32100..=32147`** in Commit 2 via `./target/release/isla-lab stage13_9` and recorded verbatim in `README.md`. Every experiment checks independent `max_cons < 1e-12`. Overall Stage 13.9 PASS requires ALL SIX gates (`R139-1..R139-6`) to pass.

### `R139-1`: Zero Coverage, Partial Coverage (`k = 0/15/16/32`), Free-Slot Join, & Non-Zero `gamma = 0.8` Origin Invariance (`32100..=32147`)
- **1a** (6 opposite-mean-shift arms × 48 seeds = 288 swaps, `gamma ∈ {0.0, 0.8}`, `±1` & `{0,1}`): `swaps == 48/48`, `CapDisp == 48/48`, `drift(R/Q/Obs) == (0/0/0)` on every arm;
- **1b** (16 partial-coverage combos × 24 unseen seeds `32100..=32123` = 384 branches, `k_a0 ∈ {0, 15, 16, 32}`, `gamma ∈ {0.0, 0.8}`, `adapt_dirf ∈ {F, T}`): `min_swaps >= 22/24`, `total_drift(R/Q/Obs) == 0/384`;
- **1c** (Shifted free-slot join, 48 seeds): `joined == 48/48`, `A0_orig_drift == 0/48`, `A0_pt_drift == 0/48`;
- `max_cons < 1e-12`.

### `R139-2`: Validation == Deployment Pinned-Origin Lock & `D_deploy_old` vs. `D_deploy_full` (`32100..=32147`, 48 Unseen Seeds)
- **2a** (Live swap origin lock & old-vs-full black-box audit, 48 seeds): live `prop.w[0] == inc.w[0]` mismatches `== 0`, `A0_commit_orig_drift == 0/48`, `max |audit_old_0 - pw0_old| < 1e-12`, `mean(audit_full_1) > mean(audit_old_1) + 0.50`, `|mean(audit_full_1) - mean(pw1_full)| < 5e-3`;
- **2b** (Geometric decomposition, 48 seeds):
  - `{0,1}` (`0.2025 / 0.4050`) & `{0.2,1}` (`0.1024 / 0.3328`): `swaps == 48/48`, `|m_opt - th_opt| < 5e-3`, `|m_dep_old - th_dep| < 5e-3`, `max |pred - emp_pw| < 1e-11`;
  - Correlated Shear `S1 vs S2`: `both >= 44/48`, `max |pred - emp_pw| < 1e-11`, `max |S1 - S2| < 5e-3`;
  - Collinear Twins `x1 == x2`: `swaps == 48/48`, `max(d_opt, d_dep_old, post_pw) < 1e-11`;
- `max_cons < 1e-12`.

### `R139-3`: Actual-Cost Swap Frontier, 3-Act `act_pass` Risk, Uncovered/Terminal Protection, & Behavioral Protection (`32100..=32147`, 48 Unseen Seeds)
- **3a** (`{0,1}` frontier): Weak (`0.35`) `== 0/48`, Mid (`0.42`) `<= 1/48`, Strong (`0.95`) `>= 46/48`, `A0_orig_drift == 0/48`;
- **3b** (3-action `act_pass` risk): Weak (`0.15`) `== 0/48`, Strong (`0.95`) `>= 44/48` (`by_act >= 40/48`), `A0_orig_drift == 0/48`;
- **3c** (Low-prob, Terminal, Absent, Sparse): `low_prob_drops == 0/240`, `term_obs_drops == 0/96`, `mixed_absent_drops == 0/48`, `sparse_1/8_dead_drops >= 40/48`;
- **3d** (Low-exploration behavioral protection `eps = 0.01`): `p1_prot >= 24/48`, `p2_same_id == p1_prot`, `p2_acc >= 0.88`, `p3_prot == 0/48`;
- `max_cons < 1e-12`.

### `R139-4`: `DEV135-6` Four-Arm Honest Accountability & Non-WN Silent Return Parity (`32100..=32147`, 48 Unseen Seeds)
- **4a** (`DEV135-6` `B/A × Aniso/Meta`): ALL 4 arms `false_certs == 0/48`, `reactivated_A == 0/48`, `rewritten == 0`, `sign_flipped == 0`, `WN_clr >= 44/48`, `m32 >= +0.20` (with verbatim disclosure of `m32` mean/median/p10, `endAct`, `|w0|`, `P00` vs. pre-13.9 `+0.35`);
- **4b** (Non-WN 32-step silent return `B`, `adapt = false` & `true`): `Int >= +0.35`, `Rev >= +0.35`, `Prm >= +0.20`;
- `max_cons < 1e-12`.

### `R139-5`: Paired `B (1*lambda)` vs. `A (2*lambda)` Weak Signal, 4-Regime WN Clearance, & 4-Act Unbalanced (`32100..=32147`, 48 Unseen Seeds)
- **5a** (`0.9% R^2` weak signal): `B drops@1k <= 1`, `B alive_end >= A alive_end` (both disclosed verbatim);
- **5b** (4-regime WN first-clearance distribution, 24,576-step budget): ALL 8 arms `cleared >= 46/48` (exact `cleared/48`, `median`, `p90`, `max` disclosed verbatim);
- **5c** (4-action unbalanced `[85%, 5%, 5%, 5%]`): True law at A3 drops `== 0/48` across all 4 arms; Dead 8k cleanup `B_fix >= 34/48`, `B_adapt >= 44/48`, `A_fix >= 44/48`, `A_adapt >= 44/48`;
- `max_cons < 1e-12`.

### `R139-6`: Paired `B (1*lambda)` vs. `A (2*lambda)` Whole-Organism `L4 -> {F1, F2, F3, F5, F6}` Zero-Bypass Audit (`32100..=32123`, 24 Unseen Seeds × 5 Futures × 4 Arms = 480 Lives)
- Evaluates `B WG=0`, `A WG=0`, `B WG=1`, `A WG=1` (F5 first-frame aligned):
- **Gates**: `BypassExtDrops == 0` in ALL training & future lives (`0/0` across all 4 arms); `WG=0` `nonF3 >= 0.800`; `WG=1` `nonF3 >= 0.785`; `max_cons < 1e-12`;
- Verbatim disclosure of `F1, F2, F5 (mean & solved/24), F6, nonF3`, paired `B − A` ± 95% CI & win count, `F3Act%`, `EndAct`, and `CapD / Epi / RiskOv` (`tr/fut`).

---

## 5. Stop Conditions & Rollback Line

- Any gate failure in `R139-1..R139-6` is recorded verbatim as `FAIL` in `README.md` (Commit 2) without post-hoc threshold edits or Commit 1 modifications; all eight historical Stage 13.0–13.8 confirmatory suites are also re-run post-Stage 13.9 and recorded verbatim.
- Rollback line: `252429a` on `master` (clean Stage 13.8 `PASS 6/6` baseline).
