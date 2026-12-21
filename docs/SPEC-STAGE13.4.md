# ISLA v2 Stage 13.4 Pre-Registration Specification
## Prior-Capped Directional Forgetting (`LinRls`), Zero-Evidence Non-Chattering (`P0`), & 5-Axis Distributional Lifetime Risk Evaluation

**Status**: FROZEN PRE-REGISTRATION (Commit 1) — Core (`crates/isla-core/`), `verify 6/6`, development suites (`stage13_3_life.rs`, `stage13_3_diag.rs`, `stage13_4_dir_probe.rs`), confirmatory suite code (`crates/isla-lab/src/dynamics/s13_4.rs`), and this specification are frozen BEFORE executing strictly unseen confirmatory seeds **`31600..=31647`** (Commit 2).

**Archive & Seed Separation**:
- Frozen historical archives remain strictly read-only: `v1` (`73249d7`), `archive/v2-symbolic` (`496e244`), `archive/v2-stage12` (`16b6d66`), plus exploratory Stage 13.3 probe snapshot `archive/probe-stage13-3-schur-shadow` (`e0232fe`).
- Development suites (strictly disjoint from all confirmatory seeds):
  - `stage13_3_life.rs` & `stage13_3_diag.rs`: `793000..=793507`;
  - `stage13_4_dir_probe.rs`: `793050..=793097` and `794000..=794247`.
- Hard architectural invariants (`verify 6/6`): `9090..=9099`, `8890..=8899`, `8990..=8999`.
- Strictly unseen confirmatory suite (`crates/isla-lab/src/dynamics/s13_4.rs`): **`31600..=31647`** (48 unseen seeds, NEVER executed before Commit 2).

---

## 1. Core Architectural Scope (Deliberately Minimal & Surgical)

Stage 13.4 closes out **Principle 2 (Directional Plasticity)** and a verified **P0 hysteresis bug** discovered during Stage 13.3 long-life observation, while keeping all Stage 13.5 memory-reactivation policy questions strictly out of scope:

1. **Opt-In Prior-Capped Kulhavý Directional Forgetting (`UnifiedDynConfig::enable_directional_forgetting`, default `false`)**:
   - Replaces scalar global covariance inflation `P_t = (P - ...) / lambda` inside `LinRls::update_with_mode_ex` with exact rank-1 directional forgetting strictly along the excited direction $x_t$ ($r_t = x_t^\top P_{t-1} x_t$):
     $$R_t = R_\perp + \tilde\lambda_t R_\parallel + x_t x_t^\top, \qquad P_t = P_{t-1} - \frac{r_t - (1 - \tilde\lambda_t)}{r_t (\tilde\lambda_t + r_t)} (P_{t-1} x_t)(P_{t-1} x_t)^\top$$
     with matching Kalman gain $P_t x_t = \frac{1}{\tilde\lambda_t + r_t} P_{t-1} x_t$ for both `w` and meta-plasticity sensitivity `h`.
   - Enforces a fixed-coordinate prior ceiling $\operatorname{diag}(P_t) \le 1/\mathrm{ridge}$ and directional variance ceiling $r_{\text{new}}/\|x_t\|^2 \le 1/\mathrm{ridge}$ by choosing $\tilde\lambda_t \in [\lambda_{\text{eff}}, 1]$ whenever $r_t < 1 - \lambda_{\text{eff}}$ (no new modules, no new hyperparameters).
   - Remains opt-in (`enable_directional_forgetting = false` by default) so existing scalar RLS paths remain directly comparable.
2. **P0 Fix — Eliminating Zero-Evidence `c = 0 ↔ 1` Chattering (`unified/mod.rs`)**:
   - Previously, during prolonged absence of a sensory channel (`x_raw == 0`), `act_stay` failed (`active_contrib == false`) while `act_join` re-activated the unit on the very next step using stale historical `u.act_stat` without checking current trial contribution, causing median >100 zero-evidence `0 -> 1 -> 0` oscillations per seed.
   - Stage 13.4 enforces symmetric contribution gating on `act_join` (`rel_zr_trial > 0.04 || |zu_trial| > 0.02`, matching `act_stay`'s `active_contrib`) and resets `u.act_stat = TwoArmStat::new()` on `c: 1 -> 0` deactivation while preserving `u.proven`, `u.w_trial`, and the dormant unit in the pool.
   - Intentionally does **NOT** introduce any Stage 13.5 dormant-memory reactivation rule.

---

## 2. Explicit Mathematical & Scientific Scope Boundaries

1. **$P$-Orthogonal Invariance (Not Arbitrary Coordinate Isolation)**: Directional forgetting guarantees exact zero forgetting and zero weight drift on the **$P$-orthogonal subspace** ($P x_t$ orthogonal). When $P$ has nonzero off-diagonal cross-terms from correlated historical features, a weight on a currently zero input coordinate $x_i = 0$ can still shift along $(P x_t)_i$.
2. **Coordinate-Relative Prior Ceiling Under `obs_scale` Expansion**: $\operatorname{diag}(P_t) \le 1/\mathrm{ridge}$ holds strictly in fixed coordinates. When monotonic `obs_scale` expansion rescales a column covariantly (e.g., $1 \to 4$ scaling $P_{ii}$ by $16\times$), `diag_i > p_cap` selects $\tilde\lambda_t = 1.0$ so standard RLS smoothly contracts $P_{ii}$ back toward the prior ceiling without discontinuity or NaN.
3. **Recovery-Speed vs. Tail-Stability Trade-Off**: Eliminating unexcited-direction covariance windup dramatically suppresses severe rollout tail explosions and exogenous-noise degradation, at the modest cost of slightly slower immediate recovery (`~40–100` steps) after sudden regime flips relative to unconstrained scalar adaptive RLS (still `2×–3×` faster than fixed slow `Default`).
4. **Open Problems Explicitly Handed Off to Stage 13.5+**:
   - **Aging active-slot ossification (`P6:CueWake`)**: Predictable-but-reward-irrelevant sensory channels (`predict_obs`) still fill finite active slots; directional forgetting does NOT solve structural slot contention.
   - **Dormant-memory reactivation (`R134-3` blind-read audit)**: Absent-channel information remains physically present inside dormant units (`proven && c == 0`), but blindly restoring it recovers both intact laws and secretly reversed biases. Deciding *with what initial influence past memory should re-enter behavior* is the sole focus of **Stage 13.5**.

---

## 3. Hard Architectural Invariants (`verify 6/6`)

All six invariant suites in `crates/isla-lab/src/verify/` must PASS verbatim, including:
- `epistemic_wn`: adds **zero-evidence absent-channel non-chattering** (`0` reactivations across 2,048 absent steps on `Obs(1)` under both Scalar and DirFrg);
- `plasticity`: verifies `1e-3..1e+3` reward-scale invariance (`< 1e-12`), bit-exact step-1 Q plasticity swap, read-only `RolloutView`, mid-run `save_bytes`/`load_bytes` continuation, and covariant `obs_scale` (`1 -> 4`) stability under `enable_directional_forgetting = true`.

---

## 4. Pre-Registered 5-Axis Confirmatory Suite (`R134-1`..`R134-4`, 48 Unseen Seeds `31600..=31647`)

Evaluated ONCE on **`31600..=31647`** in Commit 2 and recorded verbatim in `README.md` with full distributions (mean, median, p10, p95, max, worst-seed share) and **step-by-step peak monitoring** (every physical step, zero subsampling). Overall Stage 13.4 PASS requires ALL FOUR gates (`R134-1..R134-4`) to pass.

### `R134-1`: 48 Randomized Continuous Lives — Lifetime Return (Axis 1) & Step-by-Step Tail Risk (Axes 2–3)
- 5 arms reported verbatim: `Default Scalar`, `AdaptRLS Scalar`, `AdaptRLS DirFrg`, `AdaptBoth Scalar`, `AdaptBoth DirFrg`.
- **Gates**:
  - `AdaptRLS DirFrg`: severe tail (`Peak Roll3M > 10.0`) `<= 2/48`, moderate tail (`Peak Roll3M > 1.0`) `<= 18/48`, `Mean Roll3M <= 0.005`, `Med Roll3M <= 0.002`;
  - `AdaptBoth DirFrg`: severe tail (`Peak Roll3M > 10.0`) `<= 2/48`, moderate tail (`Peak Roll3M > 1.0`) `<= 20/48`, `Mean Roll3M <= 0.005`, `Med Roll3M <= 0.002`;
  - Net lifetime return preservation: both `AdaptRLS DirFrg` and `AdaptBoth DirFrg` satisfy `MeanR >= Default_MeanR + 0.030`, `MedR >= Default_MedR + 0.030`, and `MeanR >= corresponding_Scalar_MeanR - 0.020`;
  - `max_cons < 1e-12` across all 240 randomized lives.

### `R134-2`: 48 Fixed 6-Root-Cause Continuous Lives — Exogenous-Noise Stability & Recovery Time (Axis 4)
- 9-phase continuous life (`27,648` steps, zero resets/notifications): `BaseA -> GoalShift -> TempFlip(512) -> TempRecov -> PermFlip -> SensShift -> ExogNoise -> CueWake -> ReturnA`, with step-by-step aligned `Peak Roll3M` and trailing-128 recovery step (`>= 0.85`).
- 3 arms reported verbatim per phase: `Default Scalar`, `AdaptBoth Scalar`, `AdaptBoth DirFrg`.
- **Gates**:
  - `P5:ExogNoise`: `AdaptBoth DirFrg` achieves `MedLR >= 0.85`, `MeanLR >= AdaptBoth_Scalar_MeanLR + 0.040`, and `P95 Roll3M <= 0.020`;
  - Step-by-step peak safety: `AdaptBoth DirFrg` has `Peak > 10.0 <= 2/48` and `MaxPk <= 25.0`;
  - Lifetime return & recovery: `AdaptBoth DirFrg` achieves `Life MeanR >= Default_MeanR + 0.060`, `P1:GoalShift` median recovery `<= 450` steps, and `P3:PermFlip` median recovery `<= 300` steps;
  - `P6:CueWake` reported verbatim as a non-gated open boundary.

### `R134-3`: Zero-Evidence Absent-Channel Non-Chattering & Dormant Memory Audit (48 Unseen Seeds)
- 4 arms (`Fixed0.96 Scalar`, `Fixed0.96 DirFrg`, `AdaptRLS Scalar`, `AdaptRLS DirFrg`): 4,096 steps balanced `C0`/`C1` followed by 2,048 steps `C0`-only reversed (`s1 == 0.0` identically).
- **Gates**:
  - `chatter_seeds == 0/48` (`max_reactivations == 0`) on ALL FOUR arms (`0/192` total);
  - Phase-3 frozen `C0` reversal accuracy `>= 95.0%` on ALL FOUR arms;
  - `max_cons < 1e-12` and `active_set_consistent == 48/48` on all arms.
- **Verbatim Stage 13.5 Handoff Diagnostic (Read-Only, Non-Gated)**: reports native frozen `C1` accuracy alongside read-only blind dormant-unit recovery (intact `C1` vs. secretly reversed `C1`, zero mutation to `model_bytes()`).

### `R134-4`: Axis 5 — Zero-Deletion Symmetric Cross-Transfer Frontier Preservation (48 Unseen Seeds)
- 10 anonymous `±1` channels (`substeps = 3`, `4,096` steps/stage): Phase 1 `x0*x1` → symmetric Phase-2 branches (`x0*x1*x2` vs `x0*x1*x3`) → zero-deletion Phase-3 forks (`Shared-3`, `Shared-2`, `Disjoint x6*x7*x8*x9`).
- 4 arms reported verbatim: `Default Scalar`, `Default DirFrg`, `AdaptRLS Scalar`, `AdaptRLS DirFrg`.
- **Gates**:
  - On BOTH `Default DirFrg` AND `AdaptRLS DirFrg`:
    - `Shared-3 > Shared-2` net-return wins `>= 40/48`;
    - `Shared-3 - Shared-2` mean net-return delta (including exploration cost) `>= +0.20`;
    - `Shared-3` late-1k accuracy `>= 95.0%`;
    - `Disjoint` full accuracy `<= 65.0%`;
    - No frontier regression vs. Scalar: `DirFrg_Shared3_NetR >= Scalar_Shared3_NetR - 0.040`.

---

## 5. Stop Conditions & Handoff to Stage 13.5

- Any gate failure in `R134-1..R134-4` is recorded verbatim as `FAIL` in `README.md` without post-hoc threshold edits or Commit 1 modifications; historical Stage 13.0–13.2 confirmatory suites are also re-run and recorded verbatim.
- Upon recording Stage 13.4 Commit 2, proceed to **Stage 13.5**: *"With what initial influence should past dormant memory re-enter present behavior?"* evaluated across the 4-world absence/return benchmark (intact return, reversed return, partial change, and permanent disappearance under finite capacity).
