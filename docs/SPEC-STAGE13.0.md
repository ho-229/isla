# ISLA v2 Stage 13.0 Pre-Registration Specification
## Unified 4-Pillar Dynamics Core, Fixed-Origin Coordinate Invariance, & Read-Only Internal Rollout

**Status**: FROZEN PRE-REGISTRATION (Commit 1) — Core (`crates/isla-core/`), `verify 6/6`, development suite (`stage13_0_dev.rs`), and this specification are frozen BEFORE running strictly unseen confirmatory seeds `31200..=31223` (Commit 2).

**Archive & Seed Separation**:
- Historical Stage 12.2–12.8 code, specs, `verify 7/7`, and verbatim records are preserved read-only on branch `archive/v2-stage12` (`16b6d66`); Stage 1–12.1 on `archive/v2-symbolic` (`496e244`); ISLA v1 on `v1` (`73249d7`).
- Development probes (`crates/isla-lab/tests/stage13_0_dev.rs`): `9000..=9089`
- Hard architectural verification (`verify 6/6`): `9090..=9098` (core), `8890..=8899` (takeover), `8990..=8999` (credit_cal)
- Strictly unseen confirmatory suite (`crates/isla-lab/src/dynamics/s13_0.rs`): `31200..=31223` (24 seeds, NEVER touched before Commit 2).

---

## 1. Core Scientific & Architectural Goal

Before scaling into continuous embodied worlds (Stage 13.1–13.4), unify the dynamical substrate around **four clean, non-redundant pillars** while eliminating silent cross-action coordinate drift, dead/redundant heuristics, and duplicated statistical engines—and confirm that **all six core Stage 12 capabilities are retained** alongside single-agent continuous vector rollout:

1. **State Evolution**: Single bounded gated bilinear equation (`x_i^{t+1} = clamp(x_i^t + clamp(alpha_i * g_i^t, 0, 1) * (x_j^t * x_k^t - x_i^t), -1, 1)`) plus simultaneous same-equation sensitivity state `v_i`.
2. **Unified Fixed-Origin Future Prediction (`LinRls`)**:
   - **P0 Coordinate-Drift Fix**: All `LinRls` heads evaluate and update in **fixed raw coordinates** $\phi = [1, c_1 x_1, \dots, c_m x_m]$ rather than subtracting drifting `u.x_mean`, guaranteeing that training Action 1 at $x = 1$ alters Action 0's prediction at $x = 0$ by strictly `0.0` (bit-exact `to_bits()`).
   - Exact one-time intercept shift (`+w_old * mu_old` on unit exit, `-w_warm * mu_new` on warm-started join/swap) maintains continuity at membership changes; marginal credit attribution continues to use zero-mean fluctuation `w_i * (x_i - mu_i)` so constant units cannot steal intercept credit.
   - Supports unified multi-target prediction over the shared active graph: immediate reward (`r_core`), strictly opt-in TD continuation (`u_core` + `v_state` only when `gamma > 0.0`, defaulting to `0.0`), and unified next-observation vector prediction (`obs_core[act][dim]` when `predict_obs = true`, driving evolution and nomination from multi-channel `err_vec` even when `reward == 0.0`).
3. **Finite-Resource Structural Evolution & Subtraction Hygiene**:
   - Removes dead `graded_conductance`, unvalidated 100-line `enable_active_probe` heuristic, redundant `fixed_alpha_one` / `ALPHAS` / `set_unit_v_state`, and duplicate `TakeoverController::ArmStat` (now sharing `WeightedArmStat` directly from `unified_stats.rs`).
   - Isolates experimental causal-intervention shuffles into `ProbeOverrides` (default all `false`), reducing `UnifiedDynConfig` from 39 to 24 clean fields while keeping `trophic_share = 0.0` as the single trophic-disable control.
   - Splits `UnifiedDynAgent` cleanly into `unified/mod.rs` (evolution dynamics, prediction heads, rollout) and `unified/evo.rs` (conserved trophic economy, dependency cones, atomic cone eviction).
4. **Real Experience vs. Compile-Time Read-Only Internal Rollout (`RolloutView<'a>`)**:
   - `agent.start_rollout()` borrows `&self` (immutable shared reference) and clones only lightweight `DynRuntime` (excluding history), advancing private imagined state via the exact same `advance_runtime()` function and prediction heads—making learning, crediting, or live-state mutation during imagination **structurally impossible at compile time**.

---

## 2. Hard Architectural Invariants (`verify 6/6`)

All six invariant modules in `crates/isla-lab/src/verify/` must PASS:
1. `coord_rollout` (`9090..=9091`): bit-exact cross-action fixed-origin invariance + 16-step self-fed `RolloutView` continuous inertial RMSE `< 1e-3` with byte-identical `save_bytes` and `model_bytes()`.
2. `eq_cons_triple` (`9092..=9093`): exact 2-step continuous subtraction `< 1e-14`, active-cap consistency, zero dangling refs, Kahan conservation `< 1e-12`, and read-only / frozen `model_bytes()` / 64-step mid-run checkpoint continuation with `predict_obs + adaptive_rls + adaptive_alpha`.
3. `epistemic_wn` (`9094..=9097`): 3-action `(0.97, 0.015, 0.015)` positivity safety + triple 6,000-step full-trajectory white-noise silence (fair 5ch 2act, 5%-sparse 5ch 3act, continuous 4ch `predict_obs`).
4. `plasticity` (`9098`): bit-exact step-1 plasticity swap + `1e-3..1e+3` reward-scale invariance `< 1e-12`.
5. `takeover` (`8890..=8899`): Stage 12.7 revocable retention, mid-verify triple+ckpt, drift+periodic256, `fb_step` clock + non-escalating `Incomplete`, dual WN silence.
6. `credit_cal` (`8990..=8999`): Stage 12.8 readonly/unaudited/ckpt, twin invariance, split-half null silence, frozen `7×` price-jump reuse.

---

## 3. Pre-Registered Confirmatory Suite (`R130-1`..`R130-6`, 24 Unseen Seeds `31200..=31223`)

Evaluated ONCE on `31200..=31223` and recorded verbatim without post-hoc threshold edits. Overall Stage 13.0 PASS requires ALL SIX gates (`R130-1..R130-6`) to pass.

### `R130-1`: Coordinate-Drift Immunity & Single-Agent Continuous Inertial 16-Step Rollout
- **1a Cross-Action Fixed-Origin Invariance** (`y = 0.5 + 0.4x`, balanced -> 160 steps action 1 only at `x = 1`): `24/24` bit-exact `q0_before.to_bits() == q0_after.to_bits()` and `|q0 - 0.5| < 1e-3`.
- **1b Single Unified Agent Continuous Inertial Rollout** (`v_{t+1} = 0.8 v_t + 0.2 u_t`, `p_{t+1} = 0.7 p_t + 0.3 v_{t+1}`, `obs_dim = 2, act_dim = 2, predict_obs = true`, 8,192 train steps, 64 frozen 16-step self-fed rollouts via `RolloutView`):
  - Pre-seeded identity (`Obs(0), Obs(1)`): `rmse_1step <= 1e-4`, `rmse_16step <= 5e-4`, `rollout_isolated = 24/24`;
  - Empty-pool autonomous evolution (`[-1, 1]` obs): `rmse_1step <= 0.030`, `rmse_16step <= 0.045`, `rollout_isolated = 24/24`;
  - Empty-pool autonomous evolution (`[0, 1]` positive-shifted obs): `rmse_1step <= 0.040`, `rmse_16step <= 0.060`, `rollout_isolated = 24/24`;
  - `max_cons < 1e-12` across all runs.

### `R130-2`: Zero-Marginal Composition & Conserved Trophic Credit Backflow
- Empty-pool strict 4-bit product `y = a*b*c*d` (12,000 steps, 3 paired arms: `Default`, `Shuf-Res`, `Trophic-OFF (trophic_share = 0.0)`):
  - `Default`: `acc >= 0.80`, `sol (>= 0.90) >= 14/24`, `zero_c_fed >= 18/24`;
  - `Default - Shuf-Res >= +0.25` AND `Default - Trophic-OFF >= +0.12`;
  - `dang0 = 24/24`, `cap_ok = 24/24`, `max_cons < 1e-12` across all 3 arms.

### `R130-3`: Triple White-Noise Silence & Dormant Same-`UnitId` Recovery
- **3a Full-Trajectory White-Noise Silence (4,000 steps)**:
  - `5ch-2act Fair`: `silent >= 23/24`; `5ch-3act 5%-Sparse`: `silent >= 23/24`; `4ch Continuous PredObs`: `silent >= 21/24`; `max_cons < 1e-12`.
- **3b Same-`UnitId` Dormant Re-Awakening** (`a*b` 3k -> noise 6k -> `a*b` 600, `Dormant-ON` vs `Dormant-OFF`):
  - `Dormant-ON`: `p2_zero >= 23/24`, `p3_600 >= 0.90`, `same_id >= 12/24`, AND `same_id(ON) - same_id(OFF) >= 10`; `max_cons < 1e-12`.

### `R130-4`: Experience-Shaped Plasticity (Readout `beta` & Unit `alpha`)
- **4a Bidirectional 4-Unit Readout Plasticity** (`Flip200 <-> Noisy40%`, 16k steps): `Adaptive` beats best of 7 fixed `lambda in {0.92, 0.94, 0.96, 0.975, 0.99, 0.997, 0.9992}` by `>= +0.008` AND wins `>= 20/24` seeds.
- **4b Continuous-Stream Unit `alpha` 2×2 Swap** (`F` vs `M31` -> `M31`, zero stream reset): `aF - aM >= 0.70`, `bit_exact = 24/24`, `aM > aF >= 44/48`.

### `R130-5`: Legal Action Memory vs. Parasitic Echo & Intermittent Takeover Return
- **5a Controlled Archetype Discrimination** (12,000 steps `PureStruct`): `FastEcho(Act, a=1.0)` on `M127` `kept <= 3/24`, `Legit(Act, a=1.0)` on `Anti-Action` `kept >= 22/24` & `fz >= 0.98`, `Distractor(Obs1)` `kept == 0/24`, `misattr == 0`.
- **5b Intermittent Feedback Net Return** (`M127 Fixed-Int 256/256` & `Xor-M63 Fixed-Int 256/256`, 24,576 steps): `FullTk(prot=ON)` beats `Both` (`>= +0.015`) AND `FullTk(prot=OFF)` (`>= +0.015`) on BOTH worlds, `misattr == 0`, `max_cons < 1e-12`.

### `R130-6`: Credit Self-Calibration, Null Silence, & Frozen Zero-Shot `7×` Price Jump
- **6a Split-Half Null Silence** (1,024 steps): `SelfModel` `false_struct <= 1/24`, `ver>30% <= 1/24`, `mean |bias| <= 0.04`, `mean vov <= 0.02`.
- **6b Frozen Zero-Shot `7×` Price Jump (`0.08 -> 0.55 -> 0.08`, `eps = 0`)**: `SelfModel` beats `Action-ISLA` at `c = 0.55` by `>= +0.080`, drops `trap_ver <= 0.05` while keeping `vov(trap) - vov(clean) >= 0.20`, retains `trap_ver >= 0.90` & `ret >= 0.740` at both `0.08` phases, and preserves `24/24` byte-identical frozen `model_bytes()`.

---

## 4. Stop Conditions & Next Stage

- Any failure in `R130-1..R130-6` is recorded verbatim as `FAIL` in `README.md` with zero post-hoc threshold tuning or silent Commit 1 edits.
- Archive branches `v1` (`73249d7`), `archive/v2-symbolic` (`496e244`), and `archive/v2-stage12` (`16b6d66`) remain strictly untouched.
- Upon closing Stage 13.0, proceed directly to Stage 13.1 (continuous vector prediction, multi-step rollout stability, and sensor scale / coordinate transforms).
