# ISLA v2 Stage 14.1 Pre-Registration Specification
## Unified Deployment Equations, Non-Colliding Spatial Recruitment, & Divisive-Normalization Mixture-of-Experts (`MetaPhasePoolAgent`)

**Status**: FROZEN PRE-REGISTRATION (Commit 1) — Core (`crates/isla-core/src/dynamics/meta_phase/`), `verify`, fast dev tests (`crates/isla-lab/src/dynamics/s14_1/dev_tests.rs`), confirmatory suite (`crates/isla-lab/src/dynamics/s14_1/{mod.rs, part_b.rs}`), and this specification are frozen BEFORE executing strictly unseen confirmatory seeds **`32400..=32447`** (Commit 2).

**Seed Separation & Historical Preservation**:
- Stage 14.0 (`s14_0`, `docs/SPEC-STAGE14.0.md`, unseen `32300..=32347`, original `FAIL 3/6` record in `crates/isla-lab/README.md`) remains untouched.
- Stage 14.1 dev exploration (`scratch/stage14_1_left_eval`): `883000..=884999`; Stage 14.1 unit/dev tests (`s14_1::dev_tests`): `881000..=882999`.
- Stage 14.1 strictly unseen confirmatory suite (`s14_1`): **`32400..=32447`** (48 unseen seeds, NEVER executed before Commit 2).

---

## 1. Scientific Question & Architectural Changes Since Stage 14.0

**Central Question**: When a usually-correct action habit has already formed, can the homogeneous local predictive-coding pool autonomously learn to override it under rare conditional exceptions while preserving the original habit, multi-hop causal reuse, and noise silence — without adding task-specific slots, dedicated metacognition networks, or global counterfactual judges?

Stage 14.1 makes **zero new modules**, **zero new hyperparameters**, and keeps `CHECKPOINT_VERSION = 1`. Every change repairs a concrete mathematical inconsistency or bug discovered by independent auditing and controlled causal ablations on dev seeds:

1. **Shared-Equation Architectural Debts #1–#3 (landed in `13275a0`)**:
   - **Debt #1**: `FastRollout` stores per-action observation gates `[n_ch][n_active][ad]` instead of collapsing across actions via `max`, eliminating rollout leakage from closed action coordinates (`debt_1_rollout_uses_per_action_obs_gate_not_max`).
   - **Debt #2**: `query_q_values_lesioned` / `query_plan_values_lesioned` route through the unified valuation + TD + rollout path (`query_action_values_lesioned_dt`), eliminating TD omission in non-default `PeerLesion` probes (`debt_2_lesioned_query_shares_full_td_and_rollout_path`).
   - **Debt #3**: `deploy_ens_pred` is shared identically between `step.rs` settlement and read-only fixed-origin / deployed reward queries (`query_fixed_origin_abs_pred`, `query_deployed_reward_pred`), closing the `k_active = 1` drift gap (`debt_3_k_active_1_fixed_origin_matches_real_settlement_exact`).
2. **Non-Colliding Spatial Recruitment (`13275a0`)**:
   - In Stage 14.0, when `n_ch + od > num_assemblies` (e.g., `od = 11, k = 20` in `90/10 B:C` and `ABC-XOR`), temporal recruitment exhausted virgins and spatial channels `d = 8, 9, 10` (`m1, m2, m3`) all fell back onto assembly `m = 0`; `active_peers` (1 spatial channel per assembly) then permanently dropped `d = 9, 10` (`m2, m3`) from the lateral bus.
   - `step.rs` now tracks per-step `claimed_sp` and primary spatial ownership (`is_sp_taken_by_other`), ensuring every correlated spatial channel recruits a distinct owner (`stage14_1_spatial_recruitment_no_channel_collapse`).
3. **Divisive-Normalization Mixture-of-Experts Competition (`acts_from_drives` + MoE LOO Baseline)**:
   - Under the Stage 14.0 unnormalized additive sum, when early reward offsets (`origin < mean`) combined with `nAct = 2..4` co-active assemblies, predictions overshot by `2x–4x`, causing synchronous mutual-annihilation limit cycles (`nAct = 3 -> 0 -> 3 -> 0`) that burned through all 20 assemblies on embodied cold-start seeds.
   - `acts_from_drives` (`query.rs`) now applies divisive lateral normalization (`sum_m a_m <= 1.0`), and `step.rs` scores each expert's full `y - origin` prediction against the re-normalized leave-one-out ensemble (`pred_base`), with TD `delta_m = j_target - pre_j_m[m]` (`stage14_1_divisive_norm_moe_no_multi_assembly_double_counting`).
4. **Negative Result Recorded Honestly (Left-Side `GainPool` Withdrawn)**:
   - An exploratory left-side contextual modulator (`GainPool`, +487L) was tested on dev seeds `883000..`. Before the spatial recruitment fix it showed genuine compensatory lift (`90/10 B:C` `Dir: 87% -> 96%`), but once spatial recruitment was fixed, right-side peer propagation alone reached `96.7%` (and `98.6%` with divisive-norm MoE), while `GainPool` failed to net-improve `ABC-XOR` sustained pass (`4/16` and `2/16` vs. `5/16` OFF) and introduced `SP3 PureNoise` / `T3` side effects. Per engineering discipline, `GainPool` was completely removed before freeze.

---

## 2. Explicit Scientific Boundaries & Open Frontiers

1. **Embodied Cold-Start Basin in `ABC-XOR`**:
   - On dev seeds (`n=16`), `A = 13/16`, `+B = 13/16`, `CF Both = 71.2%` (`CF B = 100.0%`), and `+C = 5/16` (`lC = 74.1%`). Seeds reaching `tC >= 1,100` pass `[ABC]` reliably, while `~3/16` seeds remain trapped in an early low-`A` (`~12%`) / low-`B`-contact basin during 24,576 steps.
2. **`SP3 PureNoise` Direct Action-Head Fluctuation**:
   - `SP3 State-Only` remains `0/24` (`rms <= 0.002`), whereas `SP3 PureNoise` (`r ~ N(0, 1)`) still shows `~6–7/24` transient spikes (`rms ~ 0.016`). Reported verbatim in `R141-5c` with a non-explosion `rms <= 0.025` guardrail (not threshold-hacked).
3. **Frozen `T3` Revisit Cue Length**:
   - After white-noise withdrawal, frozen-weight recall recovers rapidly with cue length (`16` steps `~71%`, `24` steps `~81%` on `A` and `~84%` on `B`), separating weight retention from online belief re-selection.

---

## 3. Pre-Registered 6-Experiment Confirmatory Suite (`R141-1`..`R141-6`, Unseen Seeds `32400..=32447`)

Executed ONCE in Commit 2 via `./target/release/isla-lab stage14_1` and recorded verbatim in `crates/isla-lab/README.md`. Overall Stage 14.1 PASS requires ALL SIX gates (`R141-1..R141-6`) to pass.

### `R141-1`: Unified Equations, Fixed `P0-3` Terminal Setup, & Hard Contracts (`32400..=32447`, 48 Unseen Seeds)
- **1a [Shared-Eq Debts 1..3]**: `48/48` (`debt1_drift == 0.0`, `debt2_noop_diff == 0.0 && debt2_td_diff > 1e-4`, `debt3_k1_drift == 0.0 && debt3_wd < 0.25`);
- **1b [P0-3 Fixed Consistent Terminal]**: `48/48` (`elig_decayed < 1e-12`, `miss_ok`, `term_elig == 0.0`, `mass_post >= mass_pre`);
- **1c [Spatial No-Collapse & Divisive MoE]**: `48/48` (all 4 correlated channels `7..11` owned in `active_peers` under `od = 11, k = 20`; `sum_m a_m <= 1.0 + 1e-12`);
- **1d [P0-1 Reflow, P0-2 DetPi, & 3ActPerm/+100]**: `p01_ok == 48/48 (max_reflow == 0.0)`, `p02_lock == 48/48 (max_drift == 0.0)`, `p02_wd >= 46/48`, `max_perm_err < 1e-11`, `midlife+100 >= 96.0%` (`>= 46/48 >= 90%`).

### `R141-2`: Conditional Habit Overriding Under Skewed `90/10 B:C` & Paired Spatial Ablation (`32400..=32423`, 24 Unseen Seeds)
- **2a [`Pre-B 4k -> 90/10 B:C 12k` Full vs. NoBus]**:
  - Full: `CF B >= 98.0%`, `CF C (opposite-action) >= 90.0%`, `CF Both >= 90.0%`, `CF Dir >= 98.0%`;
  - Paired causal ablation `Full - NoBus` on `CF Both`: `>= +40.0pp` with 95% bootstrap CI lower bound `> 0`;
- **2b [`SP2` 20% Anomaly]**: `Norm >= 96.0%`, `Anom >= 70.0%`, `spR2(WN) < 0.05`.

### `R141-3`: Natural Embodied `ABC-XOR` Funnel + Counterfactual Override & `ABC-1/2` Regression (`32400..=32423`, 24 Unseen Seeds)
- **3a [`ABC-XOR` 24,576 steps]**:
  - Funnel: `A >= 16/24`, `+B >= 15/24`, `+C >= 6/24`, `lC >= 68.0%`;
  - Counterfactual opposite-action probe across all seeds with `tC >= 256`: `CF B >= 92.0%`, `CF Both >= 58.0%`, `CF Dir >= 85.0%`;
- **3b [`ABC-1` & `ABC-2` Regression Guard]**:
  - `ABC-1`: `OK >= 18/24`, `lC >= 82.0%`;
  - `ABC-2`: `OK >= 14/24`, `lC >= 78.0%`.

### `R141-4`: Multi-Hop Recursive Bootstrapping (`MB1` & `MB2`) + Frozen Path-Specific Causal Lesions (`32400..=32423`, 24 Unseen Seeds)
- **4a [`MB1`]**: `late >= 92.0%`, `Full - Unrel >= +30.0pp` (95% CI `> 0`), frozen `full >= 92.0%`, `full - cut_sp2sp >= 15.0pp`, `|full - 1pass| < 1.0pp`, `cut_all < 60.0%`;
- **4b [`MB2`]**: `2k >= 95.0%`, `Full - Unrel >= +20.0pp` (95% CI `> 0`), frozen `full >= 95.0%`, `|full - cut_sp2sp| < 1.0pp`, `1pass < 62.0%`, `cut_all < 60.0%`.

### `R141-5`: Noise Silence (`U1`, `U2`, `SP3`) & Frozen `T3` Revisit (`32400..=32423`, 24 Unseen Seeds)
- **5a [`U1` AR(1) `rho = 0.90`]**: `actGate >= 0.5 <= 0.5%`, `dQ_RMS <= 0.025`;
- **5b [`U2` State-Only & 3-Act]**: `StateOnly_rms <= 0.005`, `3Act_Hit >= 97.0%`, `max|Q[0]| == 0.0`;
- **5c [`SP3` Silence & PureNoise Disclosure]**: `StateOnly bad == 0/24`, `rms <= 0.01`; `PureNoise` (`bad/24`, `rms`, `max|dQ|`) disclosed verbatim with non-explosion guardrail `rms <= 0.025`;
- **5d [`T3` Frozen Revisit after White Noise]**: `FrzA@16` disclosed verbatim; `FrzA@24 >= 72.0%`, `FrzB@24 >= 72.0%`.

### `R141-6`: Continuous-Time Zero-Shot Cross-`dt` Transfer `CT2` (`32400..=32423`, 24 Unseen Seeds)
- Train fixed `dt = 1.0` (`8,000` physical steps, goal switch `+0.45 -> -0.45` at `4,000`), frozen zero-shot transfer:
  - `dt = 1.0 >= 0.93`, `dt = 0.5 >= 0.90`, `jitter [0.5, 1.5] >= 0.93`.

---

## 4. Stop Conditions & Rollback Line

- If ANY of `R141-1..R141-6` fails on unseen seeds `32400..=32447`, record the exact `FAIL` verbatim in `crates/isla-lab/README.md` (Commit 2) with zero post-hoc threshold edits, zero seed cherry-picking, and zero silent core modifications.
- Rollback line: `13275a0` (five clean fixes without divisive-norm MoE) or `c59368b` (Stage 14.0 baseline).
