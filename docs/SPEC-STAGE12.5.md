# ISLA v2 Stage 12.5 Specification (Pre-Registered & Frozen Before Confirmatory Runs)

## 1. Research Question & Scope (Bilateral Experience Coverage, Predictive Control Variate, Active Disagreement Probing, & Five Stage 12.4 Integrity Fixes)

Independent audit of Stage 12.4 (`b6446c2` / `e0809a5`, `3/5 FAIL`) verified both the causal value of zero-authority predictive survival (`D124-3` frozen intervention: `96.00% -> 49.77%` when masking cited Phase-1 inactive `B` vs. `96.00%` when masking unrelated units) and **six concrete mathematical/code defects**:

1. **One-Sided IPW Replacement Hallucination (`689318`)**: under low closed-loop exploration (`eps = 5%`), naked IPW against a `B`-blind state baseline turned 109 executions of the correct incumbent (`0` executions of the challenger) into `t = 18.11` false takeover evidence because the rare `2.5%` `-18.0` tail atom never landed in the window.
2. **Vacuous Harvest/Famine Negative Control**: `D124-1b` fixed the sole active incumbent (`fixed_seed = true`), leaving `active_nonfixed` empty so `u_cand` evaluated `0` swap blocks.
3. **Biased Multi-Action Propensity Filter**: filtering on the drawn action's scalar probability `exec_prob ∈ [0.02, 0.98]` dropped rare negative-weight arms while keeping the dominant arm in 3-action `(0.97, 0.015, 0.015)`, leaking `+0.56` fake behavioral surplus.
4. **Over-Broad `mastery_silence` Tax Pause**: pausing decay for all `u.proven` units froze energy even on unrelated dormant `c == 0` units with zero direct gain or trophic inflow.
5. **9-Channel `obs_cursor` Modular Blind Spot**: advancing `obs_cursor` by `+6 (mod obs_dim)` on every mutation while Mode B runs every 3rd mutation phase-locked `3 * 6 ≡ 0 (mod 9)`, starving channels `3, 4, 5`.
6. **Long-Horizon `f64` Energy Conservation Drift**: plain `f64` accumulation drifted to `2.90e-10` over 24,000 steps (confirmed `4.55e-13` under compensated summation).

Stage 12.5 fixes all six cleanly **within the exact same single bounded gated bilinear unit equation**, **exact same strictly linear active readout (`LinRls`, ZERO `Prod`)**, and **zero separate metacognition module**, while introducing:
- **Bilateral Experience Coverage (`TwoArmStat`)** for action-value and replacement decisions,
- **Action-Independent Predictive Control Variate (`bg_ids`/`v_bg`)** so living zero-`c` predictive units reduce state variance and constrain new combinations without violating `max_active_units`,
- **Read-Only Coverage-Driven Active Probing (`query_action_policy`)** decoupling temporary reversible probing from permanent replacement across Codex's E2 three worlds (Stable World A, Silent Local Flip World B, Unmodeled Global Background Drop World C),
- Plus an honest non-gating **E3 Second-Order Baseline Diagnostic** mapping the fixed-`LIN_LAMBDA` plasticity gap targeting Stage 12.6.

## 2. Minimal Core Changes (`crates/isla-core/src/dynamics/{unified.rs,unified_stats.rs,unified_nom.rs}`)

1. **Neumaier Compensated Conservation (`KahanSum` in `unified_stats.rs`)**:
   - `ext_injected_total`, `energy_gained_total`, and `evicted_pass_buf_total` use Neumaier compensated summation (`< 1e-12` over 24,000+ steps).
2. **Pre-Execution Full-Policy Positivity (`step_transition_with_policy`)**:
   - Full behavior distribution `action_probs: Option<&[f64]>` checked strictly pre-execution (`sum == 1 ± 1e-4`, all finite `>= 0`).
   - Organism-level IPW requires `min_a probs[a] >= 0.02`; pairwise policy comparison `(pi_cand, pi_inc)` requires `probs[a] >= 0.02` over the exact support of the two compared policies — never conditioned on which `act` was drawn.
   - `step_transition_with_prob` reconstructs exact `[p0, p1]` for `act_dim == 2` and conservatively yields `Unknown` for `act_dim >= 3`.
3. **Self-Normalized Propensity-Weighted Bilateral Disagreement Evidence (`TwoArmStat`)**:
   - Separately tracks `cand` (`a_t = pi_cand`) and `inc` (`a_t = pi_inc`) over 32-tick decorrelated blocks with exponential forgetting (`ARM_RHO = 0.90`), weighting each disagreement observation `y_t = R_t - b_state_bg` by `1 / mu_t(a_t)`.
   - Shift-invariant on the disagreement region (cancels additive unmodeled shifts!) and returns `Unknown` (`t = 0.0`) whenever either arm lacks coverage (`min_arm_blocks < 4` or Kish `min_arm_eff < 3.5`), with bottleneck-capped Welch-Satterthwaite Cornish-Fisher calibration.
   - Active-unit retention `act_stay` uses `active_contrib && TwoArmStat` (preventing intercept-lag false demotion during global background drops like World C while allowing zero-weight obsolete units to vacate promptly).
4. **Action-Independent Predictive Control Variate (`enable_predictive_baseline`, default `true`)**:
   - Up to `MAX_BG_UNITS = 4` validated inactive (`c == 0`) predictive units form `bg_ids` with linear head `v_bg` trained on `reward - r_pred`; `bg_delta = sum_{k>=1} w_bg[k] * xc_k` is strictly action-independent (zero effect on `argmax_a Q(x, a)` and zero violation of `max_active_units`), entering `b_state_bg`, `err_r_bg`, and leave-self-out `e_mj` for `w_swap`. Units in `bg_ids` evaluate their own `G^pred` via leave-one-bg-out.
5. **Read-Only Coverage-Driven Active Probing (`query_action_policy(&self, base_eps)`, `enable_active_probe`, default `false`)**:
   - Strictly `&self` (zero mutation); when `active_ids` is non-empty and an inactive plausible challenger (`t_pred >= 2.0`, `l_full_bg_ema > 0.02`, or `u.proven`) predicts margin `>= 0.08` on a disagreeing action while `needs_probe()` (`cand_eff < 6.0 && !is_refuted()`), raises that action's pre-execution probability up to `0.25` (taking mass from greedy action, keeping exact `probs` sum `= 1.0`).
6. **Tight Active-Cone `mastery_silence` & Coprime Mode-B `obs_cursor`**:
   - `mastery_silence` fires only when `max_a probs[a] > 0.99 && l_full_bg <= 0.01`, pausing decay/maintenance ONLY on actively contributing mastery units plus their upstream computational `ancestor_cone` (unrelated dormant `c == 0` units always pay normal decay/maintenance).
   - `obs_cursor` advances ONLY when Mode B executes by `coprime_obs_step(obs_dim)` (largest `k in 1..=6` with `gcd(k, obs_dim) == 1`), guaranteeing exact uniform `6 / obs_dim` channel coverage for every `obs_dim >= 7` (including `9, 12, ...`).

## 3. Seed Disjointness & Freeze Boundary

- **Dev probes (`crates/isla-core/tests/stage12_5_dev.rs`)**: **`8600..=8689`**.
- **`verify` Check #24 (`stage12_5_coverage_fixes`)**: **`8690..=8699`**.
- **Confirmatory suite (`stage12_5`, `crates/isla-lab/src/dynamics/s12_5.rs`)**: 24 strictly unseen seeds **`30800..=30823`** (disjoint from all prior dev and confirmatory ranges).
- **Freeze boundary**: `crates/isla-core/src/dynamics/`, `crates/isla-core/tests/stage12_5_dev.rs`, `crates/isla-lab/src/verify/`, and `docs/SPEC-STAGE12.5.md` are frozen in Commit 1 before implementing or running `stage12_5`. All prior frozen cores and specs (`dynamics/mod.rs` `DynAgent`, `relation/`, `docs/SPEC.md` through `docs/SPEC-STAGE12.4.md`, `docs/BEHAVIOR-PROBE.md`, branch `v1` at `73249d7`) remain unchanged.

## 4. Confirmatory Benchmarks & Pass Criteria (`30800..=30823`)

All multi-arm experiments use strictly separated per-seed `env_rng`, `policy_rng`, and `eval_rng` streams.

1. **`verify` Check #24 (`stage12_5_coverage_fixes`)**:
   - Non-vacuous Harvest/Famine (non-fixed incumbent + orthogonal candidate: `0` swaps under true probs with `min_blocks >= 8`, positive fake gain `>= 0.05` under corrupted `[0.5, 0.5]`), 3-action `(0.97, 0.015, 0.015)` exact `0.0` fake surplus, tight active-cone `mastery_silence`, 9-channel + `TwoArmStat` + `bg_ids` + `query_action_policy` read-only / frozen `model_bytes()` / checkpoint continuation parity + Kahan `< 1e-12`, and 5-channel 3-action active-probe white-noise silence.
   - **Pass**: `PASS` (all 24 verify checks pass).
2. **`D125-1` (Five Verified Stage 12.4 Defect Fixes Across 24 Unseen Seeds)**:
   - **`D125-1a` (Propensity & Counterexample Integrity)**:
     - Non-vacuous Harvest/Famine (non-fixed incumbent + orthogonal candidate, 5,000 steps): `0/24` false swaps under true probs (BOTH `bg_ON` and `bg_OFF`, `min_arm_blocks >= 8` on `24/24`) vs. corrupted `[0.5, 0.5]` (`bg_OFF`) showing `swap_gain_mean >= 0.05` on `>= 20/24` seeds;
     - 60%/40% deployable replacement trap (12,000 steps): `0/24` bad swaps, `mean_acc >= 0.58`;
     - 3-action `(0.97, 0.015, 0.015)` constant reward: exact `ext_act_surplus_ema == 0.0` and `0` swaps on `24/24`.
   - **`D125-1b` (Tight Active-Cone Mastery & 9-Channel `obs_cursor` Symmetry)**:
     - Tight `mastery_silence` at `eps = 0%` (6,000 steps): `24/24` preserve active + upstream ancestor flat (`|e_end - e_mid| < 1e-6`) while unrelated dormant `B` decays `< 0.05`;
     - 9-channel `E3b` live `eps = 0.15` cumulative online return across `y@ch2`, `y@ch4` (former blind spot), `y@ch8`: ALL THREE `>= 0.68` and `max_gap <= 0.06`;
     - `active_set_consistent()`, `dang0 = 24/24`, Kahan conservation `< 1e-12` on `24/24`.
3. **`D125-2` (`689318` Closed-Loop `eps = 5%` Stability & `cap = 1` Conflict Under Low Exploration)**:
   - 24 unseen seeds, 4 shuffled channels + action perm, `cap = 1`, `r = 0.5 + 0.30 B + 0.15 a D`, live closed-loop `eps = 0.05` for `24,000` steps with frozen snapshots every `500` steps.
   - 3 paired arms: **Full 12.5** (`bg_baseline = true`), **`bg_OFF`** (`bg_baseline = false`), and **`act_val_OFF`** (`enable_action_value = false`).
   - **Gate**:
     - Full 12.5: `reached95 >= 22/24`, `dropped_after_95 <= 1/24`, `final95 >= 22/24`, `mean_acc >= 0.95`, `bg_units > 0` on `>= 22/24`, beats `act_val_OFF` by `>= +0.40`;
     - `bg_OFF`: `dropped_after_95 <= 1/24`, `mean_acc >= 0.95` (confirming `TwoArmStat` alone prevents zero-execution takeovers);
     - `active_set_consistent()`, `dang0 = 24/24`, Kahan conservation `< 1e-12` on `24/24` across all 3 arms.
4. **`D125-3` (E1: Delayed Composition Value `3k B * D`, Same-`UnitId` Lineage, & Codex's Frozen Causal Intervention)**:
   - 4 shuffled channels + action perm, `cap = 1`, Phase 1 (`20,000` steps `0.15 B + 0.30 a D`) -> Phase 2 (`3,000` steps `0.15 a (B * D)`).
   - Paired `pred_surv_ON` vs. `pred_surv_OFF`, PLUS frozen intervention on `pred_surv_ON`: normal eval vs. masking cited Phase-1 inactive `B` (`gate_override = 0.0`) vs. masking equal count of unrelated non-ancestor units.
   - **Gate**:
     - `pred_surv_ON`: `mean_acc >= 0.88`, `solved >= 18/24`, `reused_P1_B >= 16/24`, beats `pred_surv_OFF` by `>= +0.06` mean acc AND `reused_P1_B_ON >= reused_P1_B_OFF + 6`;
     - Frozen intervention on `pred_surv_ON`: `normal - mask_old_B >= 0.35` (`mask_old_B <= 0.56`) AND `|normal - mask_unrelated| <= 0.02`;
     - `active_set_consistent()`, `dang0 = 24/24`, Kahan conservation `< 1e-12` on `24/24`.
5. **`D125-4` (E2: Three Worlds — Stable A, Silent Flip B, & Global Drop C — Passive vs. Coverage-Driven Active Probe)**:
   - 4 shuffled channels + action perm, `cap = 1`, Phase 1 (`16,000` steps at `eps = 0.15` on `0.30 B + 0.15 a D`) -> Phase 2 (`8,000` steps at `base_eps = 0.05`, frozen check every `400` steps) across:
     - **World A** (Stable),
     - **World B** (Silent local flip at `B = -1`: ONLY `-D` changes `0.05 -> 0.65`, optimal = `B * D`),
     - **World C** (Unmodeled global `-0.30` drop on ALL states/actions, action law `D` unchanged).
   - Paired arms: **Passive (`enable_active_probe = false`)** vs. **Active Probe (`enable_active_probe = true`)**.
   - **Gate**:
     - **World A** (both arms): `min_mid_acc >= 0.95` on `>= 22/24`, `final_acc >= 0.98`, total `swaps <= 2`, Active probe net cost `ret_passive - ret_active <= 0.010`;
     - **World C** (both arms): `min_mid_acc >= 0.95` on `>= 22/24`, `final_acc >= 0.98`, total `swaps <= 2`;
     - **World B**: Active Probe `mean_ret >= Passive_ret + 0.010` (strictly positive net return AFTER paying all probe costs!), `Active_final_acc >= 0.88`, AND faster mean recovery (`Active_rec_steps < Passive_rec_steps`);
     - `active_set_consistent()`, `dang0 = 24/24`, Kahan conservation `< 1e-12` on `24/24`.
6. **`D125-5` (5-Channel 3-Action Policy-IPW + Active-Probe White-Noise Silence & Honest E3 Second-Order Diagnostic Baseline)**:
   - **`D125-5a`** (5-channel, `act_dim = 3`, `enable_active_probe = true`, `query_action_policy(0.20)` + `step_transition_with_policy`, 6,000 steps):
     - **Gate**: `>= 22/24` silent (`max_c_seen == 0.0 && active_steps_total == 0 && swaps_total == 0 && ext_injected <= 1e-9`) AND `mean_probe_rate <= 0.005`; `active_set_consistent()`, `dang0 = 24/24`, Kahan `< 1e-12`.
   - **`D125-5b`** (Diagnostic, non-gating — E3 Second-Order Baseline Table):
     - Logs `W0-Static`, `W1-Flip400`, `W2-Noisy20%`, `W3-Period40` across 40-tick blip & 400-tick flip to establish the honest pre-Stage-12.6 fixed-`LIN_LAMBDA` plasticity baseline.

## 5. Historical Frozen Files Unchanged

All prior frozen specs and cores — including `docs/SPEC.md` through `docs/SPEC-STAGE12.4.md`, `docs/BEHAVIOR-PROBE.md`, `crates/isla-core/src/dynamics/mod.rs` (`DynAgent` logic unchanged, single `mod unified_stats;` line added), `crates/isla-core/src/relation/`, `crates/isla-core/src/{gate,expr,learner,control,abstractor,state,tests,value_probe}.rs`, `crates/isla-core/src/transducer/`, `crates/isla-lab/src/blind.rs`, and branch `v1` (`73249d7`) — remain unchanged.
