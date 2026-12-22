# ISLA v2 Stage 13.8 Pre-Registration Specification
## True Architectural Subtraction: Basis-Invariant Whole-Organization Reliability (`gamma_{S, a}`) & Symmetric Whole-Organization Transitions (`OrgProposal: S -> S'`)

**Status**: FROZEN PRE-REGISTRATION (Commit 1) — Core (`crates/isla-core/`), `verify 6/6`, development suite (`crates/isla-lab/tests/stage13_8_dev.rs`), confirmatory suite (`crates/isla-lab/src/dynamics/s13_8.rs`), and this specification are frozen BEFORE executing strictly unseen confirmatory seeds **`32000..=32047`** (Commit 2).

**Archive & Seed Separation**:
- Frozen archives remain strictly read-only: `v1` (`73249d7`), `archive/v2-symbolic` (`496e244`), `archive/v2-stage12` (`16b6d66`), and `archive/probe-stage13-3-schur-shadow` (`e0232fe`).
- Development suite (`crates/isla-lab/tests/stage13_8_dev.rs`): `860000..=869999` (strictly disjoint from all confirmatory seeds).
- Hard architectural invariants (`verify 6/6`): `9090..=9121`, `8890..=8899`, `8990..=8999`.
- Strictly unseen confirmatory suite (`crates/isla-lab/src/dynamics/s13_8.rs`): **`32000..=32047`** (48 unseen seeds, NEVER executed before Commit 2).

---

## 1. Scientific Motivation & True Architectural Subtraction

Stage 13.7 proved that ordinary gated-bilinear dynamics can execute frozen-weight historical reliability adaptation (`71.00%`) and that prequential whole-organization pruning resolves `CE-1` cancelling duplicates (`48/48 -> 0/48`), **but** Stage 13.7 was additive (`+1,227` core lines), suffered from three architectural fractures exposed by independent audits:

1. **Asymmetric Add/Drop Self-Cancellation**: Stage 13.7's `AddPairShadow` required strict statistical proof (`t >= 3.65`), whereas `DropShadow` dropped on `t < 1.0` ("not proven useful = drop"). Consequently, turning on `DropShadow` dropped newly admitted functional structures (`-6.80 pp` on 4-unit `1A` and `-3.54 pp` on empty-pool `1A`).
2. **Basis-Breaking Per-Slot Calibration (`IncSlotCal`) vs. 32-Step Silent Return**: Stage 13.6's per-slot `inc_slots` broke `GL(d)` coordinate equivariance (`Rot45`/`Shear`) and fractured cancelling pairs `w_1 s + w_2 (s*z)`, whereas disabling calibration entirely (`disable_incumbent_calibration = true`) lost Stage 13.5's fast 32-step unannounced silent return (`+0.50 -> +0.12`).
3. **Duplicated Membership Machinery**: Stage 13.7 left the ~490-line per-unit 1D `w_swap` machinery (`swap_target`, `w_swap`, `w_swap_sxx`, `w_obs_swap`, `w_swap_n`, `swap_stat`, `pred_swap_stat`) running alongside `AddPairShadow` and `DropShadow` as three separate membership evaluators.

Stage 13.8 resolves all three by **true architectural subtraction** (net negative lines in `crates/isla-core/src/`, even after adding new regression unit tests; ~`-280` net production lines):

1. **Delete `IncSlotCal` (`inc_slots`) -> Whole-Organization Scalar Reliability `gamma_{S, a} in [0, 1]` (`dormant.rs`)**:
   - Replaces per-unit active shrinkage slots with a single per-action scalar reliability `gamma_{S, a}` over the entire active organization's non-intercept deviation `d_{S, a} = y_raw(phi) - w_{0, a}`:
     $$\hat y_{\mathrm{cal}, a} = w_{0, a} + \gamma_{S, a}\,(\hat y_{S, a} - w_{0, a}).$$
   - **Exact invariants**: bit-identical to `IncSlotCal` when `|S| == 1`, strictly `0.0` invariant to duplicate splits and merges, **exact `GL(d)`-equivariant (`<= 1e-12`, `0` greedy flips) under `Rot45` and `Shear` even WITH calibration enabled (`disable_incumbent_calibration = false`)**, and preserves cancelling pairs `w_1 s + w_2 (s*z)` verbatim.
   - Resets `inc_s_ed`, `inc_s_dd`, `inc_gamma` cleanly on external basis membership change (`evo.rs::sync_active_core_with_old_means`), and gates `w_mem` template consolidation on `incumbent_gamma_for(act) >= 0.5` (`mod.rs`) so regime switches do not erode consolidated templates before eviction.
2. **Delete Per-Unit 1D `w_swap` (~490 lines removed across `unified_stats.rs`, `mod.rs`, `evo.rs`, `rollout.rs`, `dormant.rs`)**:
   - Removes all 9 per-unit swap fields (`swap_target`, `w_swap`, `w_swap_sxx`, `w_obs_swap`, `w_swap_n`, `swap_stat`, `pred_swap_stat`, `swap_r_gain_ema`, `swap_obs_gain_ema`) and all 1D swap trial updates/promotion code.
3. **Unify `Expand` (`|S'| > |S|`), `Contract` (`|S'| < |S|`), and Full-Basis `Swap` (`|S'| == |S|`) into ONE `OrgProposal(S -> S')` (`org_shadow.rs`)**:
   - **Parsimony-adjusted prequential net utility**:
     $$\Delta U_k(S \to S') = \Delta \ell_k(S \to S') - \epsilon_{\mathrm{dim}}\,(|S'| - |S|), \qquad \epsilon_{\mathrm{dim}} = 2\,\text{ACTIVATE\_MIN\_GAIN} = 0.003.$$
   - **Strict 3-state symmetric verdict (`Support S'` / `Oppose S'` / `Unknown`)**:
     - Contractions (`|S'| < |S|`) now require **positive statistical proof** (`Delta_U > 0`, `t >= DROP_T_STAT = 2.8`, plus non-degradation veto across all active reward, observation, and action-value targets). **`Unknown` NEVER drops**, eliminating asymmetric add/drop self-cancellation!
     - Early `Oppose` (`>= 4` blocks, `t <= -2.0`) retires refuted proposals quickly without holding the shadow slot until `SHADOW_MAX_AGE = 1024`.
   - **Exact Schur-Complement Contraction (`LinRls::contract_schur` + `copy_intercept_cov_from`, `unified_stats.rs`)**:
     - Constructs shadow competitor heads `S'` without resetting intercept covariance `P[0,0]` to `1/ridge = 25.0`, eliminating artificial intercept jitter while preserving strictly prequential future-step validation and bit-exact unexecuted-action fixed-origin isolation (`n_act[a] >= SHADOW_WARMUP = 16`).
   - **Full-Basis `OrgProposal(Swap)` (always active at `|S| >= cap`, even when `enable_org_shadow = false`)**:
     - Filters collinear clones (`x_perp_var >= 1e-3 * x_var`), honors behavioral protection (`victim.action_protected()` requires `act_pass`), enforces a strict Lyapunov total-gain guard across active channels (`r_mean_all + obs_mean_all > ACTIVATE_MIN_GAIN`, preventing multi-channel `s0 <-> s1` ping-pong), allows awake dormant returnees to bypass swap cooldown (`SWAP_COOLDOWN = 96`), and hands off earned `loo_r_stats` / `loo_obs_stats` into the promoted unit.
   - **Preserves Stage 13.7 Phase 1 P0 Hygiene (`08418f9`)**: strictly pre-expansion `eval_org_shadow_pre_update` before `maybe_expand_obs_scale(next_obs)`, exact covariant shadow column rescaling, and terminal-safe retention of historical observation/action evidence.

---

## 2. Explicit Scientific Boundaries & Known Open Frontiers (Disclosed Verbatim)

1. **Empty-Pool 4-Hop Autonomous Discovery (`R138-1`)**:
   - Eliminating add/drop self-cancellation restores `1A` 4-unit frozen accuracy to `~74%` (with near-zero drops) and removes Stage 13.7's `-3.5 pp` empty-pool regression (`SymOrg >= NoOrg`), **but** autonomous 4-hop synthesis from an empty pool remains around `~65%` and is disclosed verbatim without claiming solved empty-pool multi-hop synthesis.
2. **`adaptive_alpha` Non-Equivariance**:
   - Whole-organization `inc_gamma` restores exact `GL(d)` equivariance for fixed-origin linear readouts and active calibration; however, per-unit leaky time-constant adaptation (`enable_adaptive_alpha`) acts in unit coordinates and is not `GL(d)`-invariant.
3. **1-Step Credit vs. 3-Step Rollout Alignment (`R138-5`)**:
   - `RawDis%` between 1-step credit readouts and 3-step `Auto` MPC rollouts is disclosed verbatim across all 4 arms of `R138-5` and remains an open frontier for future multi-step credit unification.
4. **`WholeGamma` vs. `NoGamma` Trade-off on `L4 -> F5` vs. `F1` (`R138-5`)**:
   - `WholeGamma` restores fast 32-step silent return (`R138-3`) and `F1` adaptation while preserving `GL(d)` invariance, whereas raw `NoGamma` can remain slightly higher on `F5` 4-way bootstrapping on some seeds; all four arms (`WholeG NoOrg Out=0`, `NoG SymOrg Out=1`, `WholeG SymOrg Out=0`, `WholeG SymOrg Out=1`) are reported side by side verbatim.

---

## 3. Hard Architectural Invariants (`verify 6/6` + `isla-core 26/26`)

- `verify 6/6` (`core_dyn.rs` `1f`) permanently enforces:
  1. Dynamic `Rot45` and `Shear` `GL(2)` equivariance (`<= 1e-12`, `0` greedy flips) WITH whole-organization calibration ON (`disable_incumbent_calibration = false`, `DormantMode::MetaLearned`), verified non-vacuous (`min_gamma < 0.75`);
  2. Unified `OrgProposal(Swap)` bit-exact unexecuted-action fixed-origin preservation on genuine cap-1 upgrades (`swaps_total >= 1`);
  3. All prior Stage 13.0–13.7 invariants including Phase 1 P0 `obs_scale` isolation (`0.25 -> 8.0/32.0`) and `terminal = true` historical obs-credit retention across 16 seeds.
- `crates/isla-core` (`26/26` unit tests) adds focused unit tests for `whole_org_inc_gamma_is_gl2_equivariant_under_reversal` and `unified_org_proposal_swap_preserves_unexecuted_action_origin_and_rejects_clones`.
- `equiv_org_probe` (`5/5`): Row `5. + Dormant(G)` passes with `<= 1e-12` and `Gflp = 0` under both `Rot45` and `Shear` reversal stress.

---

## 4. Pre-Registered 6-Experiment Confirmatory Suite (`R138-1`..`R138-6`, Unseen Seeds `32000..=32047`)

Evaluated ONCE on strictly unseen seeds **`32000..=32047`** in Commit 2 via `par_map_seeds` and recorded verbatim in `README.md`. Every experiment checks its own independent `max_cons < 1e-12`. Overall Stage 13.8 PASS requires ALL SIX gates (`R138-1..R138-6`) to pass.

### `R138-1`: Elimination of Add/Drop Self-Cancellation (`1A` 4u & Empty, `1B` Synergy & WN, 48 Unseen Seeds `32000..=32047`)
- Evaluates `NoOrg (Out=1)`, `SymOrg (Out=0)`, and `SymOrg (Out=1)` (with whole-org `inc_gamma` active when dormant enabled, `DormantMode::Off` on `1A`/`1B`):
- **Gates**:
  - `1A 4u`: `SymOrg (Out=1)` frozen accuracy `>= 71.0%`, `SymOrg (Out=1) - NoOrg (Out=1) >= +10.0 pp`, total `org_drop_commits <= 6` across 48 seeds, and `SymOrg (Out=0) <= 52.5%`;
  - `1A Empty`: `SymOrg (Out=1) >= NoOrg (Out=1) - 1.5 pp` (reversing Stage 13.7's empty-pool regression; exact `adds`/`drops` disclosed verbatim);
  - `1B Synergy`: `SymOrg (Out=0)` & `SymOrg (Out=1)` BOTH `>= 90.0%` AND `SymOrg (Out=0) - NoOrg (Out=1) >= +10.0 pp`;
  - Pure white-noise false admission **`WN_FA == 0/48`** for BOTH `SymOrg (Out=0)` and `SymOrg (Out=1)`;
  - `max_cons < 1e-12`.

### `R138-2`: `CE-1` Duplicate Resolution, Absent-Channel Safety, & `GL(2)` Equivariance WITH Whole-Org Calibration ON (`32000..=32047`, 48 Unseen Seeds)
- **2a (48 seeds, `DormantMode::MetaLearned`, `disable_incumbent_calibration = false`, `enable_org_shadow = true`)**:
  - `Evn3k <= 1/48`, `Can3k <= 2/48` (with `NoOrg` `Can3k >= 44/48` baseline disclosed alongside), `RealKeep >= 99.0%`, empty-pool 10ch-4act WN silence **`EmpWN == 48/48`**, `AbsDrop == 0/48`;
- **2b (48 seeds, `GL(2)` `Rot45` dynamic reversal + `Shear` WITH `disable_incumbent_calibration = false`)**:
  - `max_q_diff <= 1e-12`, `flips == 0`, AND `min_gamma < 0.85` (proving whole-org `inc_gamma` actively shrinks during reversal while preserving exact `GL(2)` equivariance);
- `max_cons < 1e-12`.

### `R138-3`: Restoration of 32-Step Unannounced Silent Return `A -> B -> A` WITHOUT `IncSlotCal` (`32000..=32047`, 48 Unseen Seeds)
- Compares `NoGamma + SymOrg` (`disable_incumbent_calibration = true`) vs. `WholeGamma + SymOrg` (`disable_incumbent_calibration = false`) on 10-channel 4-action always-excited `A -> B -> A` (`Intact`, `Reversed`, `Permuted`) under BOTH `adaptRLS = false` and `adaptRLS = true (DirFrg = true)`:
- **Gates**:
  - Under BOTH `adaptRLS = false` AND `adaptRLS = true (DirFrg)`:
    - `WholeGamma + SymOrg`: `Int m32 >= +0.35`, `Rev m32 >= +0.38`, `Prm m32 >= +0.18`;
    - `WholeGamma + SymOrg - NoGamma + SymOrg`: `Int m32 >= +0.20`, `Rev m32 >= +0.20`, `Prm m32 >= +0.12`;
  - `max_cons < 1e-12`.

### `R138-4`: Full-Basis `OrgProposal(Swap)` Integrity (Replacing Deleted 1D `w_swap`) & Hidden-Velocity `Pair-B` (`32000..=32047`, 48 Unseen Seeds)
- **4a (Asymmetric Swap Selection Bias, 48 seeds)**: 80%-incumbent vs. 20%-candidate weak mis-swap `<= 1/48`; 20%-incumbent vs. 80%-candidate strong upgrade `>= 46/48`;
- **4b (Collinear Clone vs. Novel Swap, 48 seeds)**: `clone_swaps == 0/48`, `novel_swaps >= 46/48`;
- **4c (Multi-Channel `36% -> 81%` Lyapunov Non-Ping-Pong, 48 seeds)**: Phase-2 strong channel takeover `>= 40/48` AND mean `swaps_total <= 3.0`;
- **4d (Zero-Reward Position-Only Hidden Velocity `Pair-B`, 48 seeds)**: `SymOrg (Out=0)` & `SymOrg (Out=1)` bit-exact (`Out=0 == Out=1`), `both_ok >= 32/48`, `MPC MAE <= 0.048` (with `NoOrg` baseline disclosed alongside);
- `max_cons < 1e-12`.

### `R138-5`: Whole-Organism `L4 -> {F1, F2, F3, F5, F6}` 4-Arm Same-Seed Comparison (`32000..=32023`, 24 Seeds × 5 Futures × 4 Arms = 480 Unseen Lives)
- Compares 4 explicitly separated arms:
  - `Arm A`: `WholeG + NoOrg  (Out=0)`
  - `Arm B`: `NoG    + SymOrg (Out=1)`
  - `Arm C`: `WholeG + SymOrg (Out=0)`
  - `Arm D`: `WholeG + SymOrg (Out=1)`
- **Gates**:
  - `Arm B`, `Arm C`, and `Arm D` ALL achieve `nonF3 >= 0.805`;
  - `Arm C` & `Arm D` BOTH achieve `F3Act% <= Arm A F3Act% - 10.0 pp` AND `F6 >= 0.88`;
  - All 4 arms: `Max|b_fast| < 100.0`, `StaleLat <= 1e-12`, `max_cons < 1e-12`.
- Verbatim disclosure of `F1, F2, F3Act%, F5 (score & solved/24), F6, nonF3, RawDis%` for all 4 arms.

### `R138-6`: Multi-Regime Continuous Stability Under `DirFrg + WholeGamma + SymOrg` (`32000..=32047`, 48 Unseen Seeds × 2 Adaptive Configs = 96 Lives)
- Evaluates `AdaptRLS` & `AdaptBth` with `DirFrg = true`, `DormantMode::MetaLearned`, `disable_incumbent_calibration = false` (Whole-Org `inc_gamma` ON), and `enable_org_shadow = true`:
- **Gates**: both `MeanR >= 0.82`, `AdaptRLS Pk>10 <= 1/48`, total `Pk>10 <= 3/96`, `max_cons < 1e-12`. Verbatim disclosure of `MeanR, P10, Min, Pk>1, Pk>10, MaxPk`.

---

## 5. Stop Conditions & Rollback Line

- Any gate failure in `R138-1..R138-6` is recorded verbatim as `FAIL` in `README.md` (Commit 2) without post-hoc threshold edits or Commit 1 modifications; all seven historical Stage 13.0–13.7 confirmatory suites are also re-run post-subtraction and recorded verbatim.
- Rollback line: `08418f9` on `master` (clean Stage 13.7 + Phase 1 P0 hygiene baseline).
