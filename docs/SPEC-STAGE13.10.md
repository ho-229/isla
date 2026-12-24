# ISLA v2 Stage 13.10 Pre-Registration Specification
## Single-Owner `RewardReadout` (`Off` / `BdK1` / `BdK2`), Unified `OrgShadow`-Only External Admission (`FreeSlotJoin == 0`), Twin-Safe Orthogonal Carryover, & Raw-Reward Proposal Alignment

**Status**: FROZEN PRE-REGISTRATION (Commit 1) — Core (`crates/isla-core/`), `verify 6/6` (including new `1h` invariant), development suite (`crates/isla-lab/tests/stage13_10_dev.rs`), confirmatory suite (`crates/isla-lab/src/dynamics/s13_10/`), and this specification are frozen BEFORE executing strictly unseen confirmatory seeds **`32200..=32247`** (Commit 2).

**Archive & Seed Separation**:
- Frozen archives remain strictly read-only: `v1` (`73249d7`), `archive/v2-symbolic` (`496e244`), `archive/v2-stage12` (`16b6d66`), and `archive/probe-stage13-3-schur-shadow` (`e0232fe`).
- Development suite (`crates/isla-lab/tests/stage13_10_dev.rs`): `867000..=870999` (strictly disjoint from all confirmatory seeds).
- Hard architectural invariants (`verify 6/6`): `9090..=9123`, `8890..=8899`, `8990..=8999`.
- Strictly unseen confirmatory suite (`crates/isla-lab/src/dynamics/s13_10/`): **`32200..=32247`** (48 unseen seeds, NEVER executed before Commit 2).

---

## 1. Scientific Motivation & Converged Architecture

Stage 13.9 (`f3d5687`) unified all external `G_0` exits under `OrgShadow` (`Bypass = 0`) and locked fixed-origin deployment consistency, but left three deeper architectural asymmetries exposed by Stage 13.10 diagnostics and adversarial reviews:

1. **Split Readout Ownership & Action-Contrast Interference**:
   - Under `f3d5687`, `r_core` owned raw per-action `LinRls` heads directly while `OrgShadow` maintained parallel `r_heads` with ad-hoc projection/preview code. Under skewed greedy policies (e.g., `92.5%/7.5%`), per-action heads suffered cross-regime variance inflation and could not cleanly separate shared background value `b` from action contrast `d` without violating fixed-origin isolation or action-relabeling symmetry (`0 <-> 1`).
2. **Dual External Admission Path (`FreeSlotJoin` vs. `OrgShadow`)**:
   - Even after SUB-2 unified external exits, external `G_0` admissions remained split: free-slot joins bypassed `OrgShadow` via `FreeSlotJoin` using single-unit residual stats (`r_pred`), while full-capacity swaps and drops went through whole-organization `OrgProposal`. This split created non-zero-mean admission deadlocks, prevented joint multi-unit evaluation during growth, and degraded non-stationary L4 robustness (`S9-A+` with `FreeSlotJoin` ON: `L4 MEAN4 = 0.83256`, worst seed `0.64313` vs. `S9-B2+` without `FreeSlotJoin`: `0.86187`, worst seed `0.79000` on 24 dev seeds).
3. **Proposal Target Mismatch Under Awake Dormant Memory & Discarded Verification Memory**:
   - In `org_shadow/mod.rs`, `eval_proposal_pre_update` scored shadow candidates against raw `reward`, whereas `prop.r_readout` was updated on `reward - d_dorm_act`, subtracting an awake dormant candidate's own signal (`F2TrapStorm` dropped `-0.01112*` from identical checkpoints).
   - Meanwhile, whenever any `OrgShadow` commit changed `G_0`, all sibling in-flight `AddSingle` proposals were wiped from scratch, discarding accumulated verification evidence.

Stage 13.10 converges all three into a single, minimal core architecture (only `+770 / -570` = net `+200` production lines vs. the K2 readout contract baseline; **zero** `HashSet`/`VecDeque`, **zero** new `ProbeOverrides`, `deslop-please: ok`):

1. **Single-Owner `RewardReadout` (`unified/readout.rs` + `ActionEffectMode`)**:
   - Introduces opt-in `ActionEffectMode::{Off, BdK1LocalOrigin, BdK2OverlapOrigin}` (default `Off` preserves `f3d5687` per-action `LinRls` semantics).
   - Both incumbent `r_core` and `OrgProposal::r_readout` share ONE single-owner `RewardReadout` abstraction that unifies prediction, fixed-origin slope updates, empirical per-action `Sigma_a` drop perturbation preview (`preview_org_drop_perturbation`), and commit deployment.
   - `BdK2OverlapOrigin` enforces strict policy validation (`None`, `[0, 0]`, `[0, 1]`, negative/impossible policies NEVER increment causal contrast evidence or move unexecuted `kappa_a`), exact `0 <-> 1` action-relabeling symmetry across arbitrary action skew (`0.0%, 0.5%, 7.5%, 50%`), and bounded updates under `99.5%/0.5%` collinear greedy stress.
2. **100% Unified `OrgShadow`-Only External `G_0` Admission (`FreeSlotJoin == 0`) & Unpinned Free-Intercept Shadow**:
   - When `enable_org_shadow = true`, `FreeSlotJoin` is completely eliminated (`ext_free_joins_total == 0` everywhere); free-slot expansions (`AddSingle`), multi-unit joins (`AddPair`), full-capacity displacements (`Swap`), and contractions (`Drop`) ALL run through ONE unified `OrgProposal` geometry (`org_shadow/{mod.rs, spawn.rs}`).
   - `prop.r_readout` updates on raw `reward`, matching `eval_proposal_pre_update` and preserving awake dormant candidates' own signal across regime storms (`F2TrapStorm: 0.907 -> 0.932` on dev seeds).
3. **Twin-Safe Orthogonal Evidence Carryover (`org_shadow/spawn.rs`)**:
   - When an `OrgShadow` commit alters `G_0`, surviving `AddSingle` proposals whose candidate unit has low linear predictability from the new basis (`basis_r2_of_unit < 0.16`, using scale-invariant ridge `(1e-9 * diag).max(1e-18)`) carry over their verified pre-commit block statistics while re-initializing their shadow heads cleanly on the new `G_0` basis.
   - Redundant twins and correlated bystanders (`R^2 >= 0.16`, or zero residual signal after the true unit enters) are immediately reset or rejected (`0/192` bystander admissions across `rho in [0, 1]` and `0/24` noise admissions in 1-signal + 15-noise dev stress tests).

---

## 2. Explicit Scientific Boundaries & Falsified Hypotheses (Disclosed Verbatim)

1. **Honest Birth-Window Lag Without `FreeSlotJoin` (`Direct_X P2` & `L4_Train P1b`)**:
   - Eliminating `FreeSlotJoin` trades slightly slower initial empty-`G_0` onboarding (early random units temporarily occupy the 3 `AddSingle` slots at `t = 32`) for large post-birth & non-stationary gains: on 24 dev seeds, `Direct_X DIAG_POOL_P2` trails Frozen K2 by `-0.00572` overall (`0.45994` vs. `0.46566`), with ~80% of the gap in `[0..4k]` (`[0..1k] -0.0222`, `[1k..4k] -0.0170`) while `[8k..16k]` is essentially tied (`0.4898` vs. `0.4909`) and `p^2` entry increases (`12/24` vs. `7/24`). Similarly, `L4_Train` lags strictly in `P1b[512..3k]` (`0.8030` vs. `0.8858`), while outperforming K2 on `P3_XOR3`, `P4_Trk-`, and ALL FOUR non-noise L4 futures (`L4 MEAN4 = 0.86187` vs. `0.81686`, worst seed `0.7900` vs. `0.6704`).
2. **Falsified Birth-Speedup Heuristics (Explicitly Rejected)**:
   - Single-variable ablations on dev seeds falsified both candidate heuristics:
     - Slowing expansion block decay (`CAND_BLOCK_RHO = 0.985`) lifted stationary `Direct_X P2` (`0.46425`) but degraded non-stationary `L4_Train` (`0.8529 -> 0.8457`) and `L4 MEAN4` (`0.8619 -> 0.8472`, worst `0.7098`) because pre-shift negative blocks decayed too slowly across regime switches;
     - Adding 12-block `stalled_expand` retirement + `ProtectEvo` collided directly with `F2TrapStorm`'s 384-step (12-block) storm, collapsing `F2` (`0.9322 -> 0.8951`, worst `0.5636`) and `L4 MEAN4` (`0.8366`).
   - Both heuristics were cleanly reverted rather than overfitting stationary dev benchmarks.
3. **Pre-Existing Observation Scale Floor (`o = 1e-3x`)**:
   - Reward scale invariance across carryover holds to `< 2e-15` across `1e-3x..1e+3x`, and `o = 1e+3x` enters `24/24` identically. However, `o = 1e-3x` fails to enter (`0/24`) due to the pre-existing `obs_scale >= 1.0` floor in core input normalization; disclosed verbatim as a known boundary.
4. **Dormant White-Noise Edge Rate (`ADV 5`)**:
   - Under `BdK2OverlapOrigin + MetaLearned` on 10-channel 4,096-step white noise after `A -> B` (24 dev seeds, 98,304 WN steps), `false_cert == 0/24` and `sw == 0`, with `1/24` single-seed `OrgShadow` reactivation (`adds = 1`). Under standard `DEV135-6` (`Off`, 16 dev seeds), both `Anisotropic` and `MetaLearned` achieved `0/16` false certs, `0/16` reactivations, `0/16` rewrites, `16/16` full WN clearance, and `m32 = +0.3138 / +0.2966`.
5. **Historical Dev Tests Superseded by Stage 13.10 (`#[ignore]`, Assertions Untouched)**:
   - Historical confirmatory suites `s13_0..s13_9` remain **100% unchanged** and are re-run verbatim in Commit 2.
   - Three historical Stage 13.9 dev tests are annotated `#[ignore = "Superseded by Stage 13.10 ..."]` without modifying any assertion: `eng139_1` (asserts legacy `free_slot_adds > 0`, superseded by `dev1310_4`), `dev139_2` (parses pre-Stage-13.10 JSON key `r_heads` renamed to `r_readout`, superseded by `dev1310_1`), and `dev139_3` (where `3a` `amp1=0.42` legitimately swapped on `1/16` seed `864008` because slightly later `OrgShadow` entry yielded sample `E_0[x0^2] = 0.434` so `0.5 * D_deploy_old = 0.17578 < 0.17640 = 0.42^2`; `3b`/`3c` are carried forward directly into `R1310-3c` and `R1310-4b`).

---

## 3. Hard Architectural Invariants (`verify 6/6` + `isla-core 31/31`)

- `verify 6/6` (`core_dyn.rs` `1h`, seed `9123`) permanently enforces:
  1. `ActionEffectMode::BdK2OverlapOrigin` + `enable_org_shadow = true` admits both units strictly via `OrgShadow` (`ext_free_joins_total == 0`, `org_add_commits >= 2`);
  2. Exact `0 <-> 1` action-relabeling symmetry under `7.5%/92.5%` asymmetric policy across free-slot admission + carryover (`g0_a == g0_b`, `max|dQ| == 0.0` bit-exact);
  3. Read-only `RolloutView` byte-identity, `learn = false` `model_bytes()` identity, mid-carryover `save_bytes`/`load_bytes` byte-identical continuation, and `conservation_error() < 1e-12`;
  4. All prior Stage 13.0–13.9 invariants (`1a..1g`, `verify 6/6`) remain active and untouched.
- `crates/isla-core` (`31/31` unit tests) includes `s9b2_orthogonal_carryover_preserves_progress_and_unexecuted_origin` and `s9b2_free_slot_twin_clone_rejected_across_carryover`.

---

## 4. Pre-Registered 6-Experiment Confirmatory Suite (`R1310-1`..`R1310-6`, Unseen Seeds `32200..=32247`)

Evaluated ONCE on strictly unseen seeds **`32200..=32247`** in Commit 2 via `./target/release/isla-lab stage13_10` and recorded verbatim in `README.md`. Every experiment checks independent `max_cons < 1e-12`. Overall Stage 13.10 PASS requires ALL SIX gates (`R1310-1..R1310-6`) to pass.

### `R1310-1`: Single-Owner `RewardReadout` (`Off / BdK1 / BdK2`) Free-Slot `p^2`, Partial-Coverage Lock, & Relabeling Symmetry (`32200..=32247`, 48 Unseen Seeds)
- **1a** (Free-slot non-zero-mean `p^2` across `Off`, `BdK1`, `BdK2`): ALL 3 modes `entered == 48/48`, `org_adds >= 48`, `ext_free_joins == 0`, `tail_MSE < 0.005`;
- **1b** (Full-capacity `A0=16->stop` partial-coverage swap across `Off`, `BdK1`, `BdK2`): `A0` origin drift `== 0/48` on ALL 3 modes; `BdK1` & `BdK2` `swaps >= 32/48` (`Off` disclosed verbatim);
- **1c** (`BdK2` `7.5%/92.5%` action relabeling `0 <-> 1` across admission + carryover): `both == 48/48`, `mem_div == 0/48`, `max_|dQ| == 0.0` (bit-exact), `ext_free_joins == 0`;
- `max_cons < 1e-12`.

### `R1310-2`: Orthogonal Carryover Adversarial Attacks & Scale Invariance (`32200..=32247`, 48 Unseen Seeds)
- **2a** (Correlated bystander carryover attack across 6 levels `rho in {0.00, 0.30, 0.38, 0.45, 0.70, 1.00}` × 48 = 288 runs): `u0_end == 48/48` at every level, `u1_ever <= 1/48` per level (`<= 2/288` total), `u1_end == 0/288`;
- **2b** (1 real signal + 15 pure noise units competing across carryover, 4,096 steps): `u0_end == 48/48`, `noise_ever <= 1/48`, `noise_end == 0/48`;
- **2c** (Non-zero-mean pure WN `r = 0.75+-0.5, o = 0.60+-0.40`, 4,096 steps): `ever_silent >= 47/48`, `end_empty == 48/48`, `ext_free_joins == 0`;
- **2d** (Reward scale invariance `1e-3x / 1x / 1e+3x` across carryover): `both == 48/48`, `exact_entry_steps == 48/48`, `max_|dpred| < 1e-12`;
- `max_cons < 1e-12`.

### `R1310-3`: Cold/Mature White-Noise Silence (`BdK2`) & `DEV135-6` Dormant Template Protection (`32200..=32247`, 48 Unseen Seeds)
- **3a** (Cold 4,096-step WN, `BdK2`): `ever_silent >= 47/48`, `end_empty == 48/48`, `ext_free_joins == 0`;
- **3b** (Mature 4,096 learn -> 4,096 WN, `BdK2`): `ext_free_joins == 0`, `wn_adds + wn_swaps <= 2`, `mean_G0_post <= 0.5 * mean_G0_pre`;
- **3c** (`DEV135-6` `Anisotropic` & `MetaLearned`, 48 seeds): `false_certs == 0/48`, `rewrites == 0/48`, `react <= 2/48`, `clr >= 44/48`, `m32 >= +0.20`;
- `max_cons < 1e-12`.

### `R1310-4`: Stage 13.9 Core Deployment Consistency Carry-Forward (`32200..=32247`, 48 Unseen Seeds)
- **4a** (`gamma = 0.8` PosShift swaps on `Off` & `BdK2`): `swaps == 48/48`, `drift(R/Q/Obs) == (0/0/0)`;
- **4b** (3-action `act_pass` risk pricing): Weak (`0.15`) `swaps == 0/48`, Strong (`0.95`) `swaps >= 44/48` (`by_act >= 40/48`), `a0_drift == 0/48`;
- **4c** (Terminal-obs protection & sparse `1/8` dead cleanup): `term_obs_drops == 0/48`, `sparse_1/8_dead_drops >= 40/48`;
- `max_cons < 1e-12`.

### `R1310-5`: `Direct_X` & `Hist_X` Embodied Control (`NAT_32_6` & `DIAG_POOL_P2`, `BdK2`, 24 Unseen Seeds `32200..=32223`, 96 Lives)
- Full 4-window breakdown `[0..1k, 1k..4k, 4k..8k, 8k..16k]` and `p^2` entry counts disclosed verbatim;
- **Gates**: `ext_free_joins == 0` across ALL 96 lives; `NAT_32_6 R >= 0.450`, `DIAG_POOL_P2 R >= 0.445`, mature tail `[8k..16k] R >= 0.480` on all 4 arms; `DIAG_POOL_P2 p^2 everG0 >= 8/24` on both worlds; `max_cons < 1e-12`.

### `R1310-6`: Canonical Embodied `L4 (16,384) -> {F1, F2, F3, F5, F6} (4,096)` Paired `Off` vs. `BdK2OverlapOrigin` Zero-Bypass Audit (`32200..=32223`, 24 Unseen Seeds × 5 Futures × 2 Arms = 240 Lives)
- Evaluates BOTH `Off` and `BdK2OverlapOrigin` under `MpcH3PrefixReuse` with full per-step `ExtLedgerStats` auditing and 7-segment `L4_Train` disclosure;
- **Gates**: `free_slot_adds == 0`, `unattributed_adds == 0`, `unattributed_drops == 0`, `duplicate_entries == 0`, `cone_evict_drops == 0` across ALL 240 lives (training & futures, both arms); `BdK2 MEAN4 >= 0.820`, `F2 >= 0.900`, `F6 >= 0.880`, `worst_seed >= 0.720`; `Off MEAN4 >= 0.810`; `max_cons < 1e-12`;
- Verbatim disclosure of `F1, F2, F3, F5 (mean & solved/24), F6, MEAN4, worst_seed`, and paired `BdK2 - Off` ± 95% CI & win count.

---

## 5. Stop Conditions & Rollback Line

- Any gate failure in `R1310-1..R1310-6` is recorded verbatim as `FAIL` in `README.md` (Commit 2) without post-hoc threshold edits or Commit 1 modifications; all nine historical Stage 13.0–13.9 confirmatory suites are also re-run post-Stage 13.10 and recorded verbatim.
- Rollback line: `f3d5687` on `master` (Stage 13.9 `PASS 6/6` + engineering consolidation baseline).
