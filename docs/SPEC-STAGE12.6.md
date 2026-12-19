# ISLA v2 Stage 12.6 Pre-Registration Specification
## Experience-Shaped Learning Plasticity, Swap Interventions, & Plasticity-vs-Structure Competition

**Status**: FROZEN PRE-REGISTRATION (Commit 1) — Core, `verify #25`, and this specification are frozen BEFORE running unseen confirmatory seeds `30900..=30923` (Commit 2).
**Seed Separation**:
- Development probes (`crates/isla-core/tests/stage12_6_dev.rs`): `8700..=8789`
- Hard architectural verification (`verify #25`): `8790..=8799`
- Strictly unseen confirmatory suite (`crates/isla-lab/src/dynamics/s12_6.rs`): `30900..=30923` (24 seeds, NEVER touched before Commit 2).

---

## 1. Core Scientific Question

Can experience-shaped local plasticity inside `UnifiedDynAgent`—without adding a separate metacognitive controller or changing the single bounded gated bilinear unit equation—produce **independent, full-lifetime behavioral value above strong fixed-parameter baselines of comparable expressive range**, while clarifying where fast plasticity helps versus where it competes with structural memory formation?

---

## 2. Frozen Core Mechanisms & Exact Mathematical Scope

All changes reside strictly inside `crates/isla-core/src/dynamics/unified_stats.rs` and `crates/isla-core/src/dynamics/unified.rs` (zero new unit equation, zero separate metacognition module, `enable_adaptive_rls: false` and `enable_adaptive_alpha: false` by default to preserve legacy Stage 12.2–12.5 behavior bit-for-bit):

1. **P0 White-Noise Regularization (`TwoArmStat`)**:
   - `WeightedArmStat::se_sq(var_prior)` applies an **empirical, reward-scale-invariant null-variance floor regularizer** `var = (m2 / denom).max(var_prior / mean_blk_n)` where `var_prior = l_full_bg_ema.max(1e-6)` and `mean_blk_n = (raw_n / blocks).max(1.0)`, paired with `MIN_JOIN_BLOCKS = 8, MIN_JOIN_EFF = 6.0` for free-slot `act_join` and `MIN_SWAP_BLOCKS = 6, MIN_SWAP_EFF = 5.0` for full-core `swap`.
   - **Scope clarification**: This is an empirical regularizer (not a universal distribution-free Cauchy-Schwarz bound, since `l_full_bg_ema` is an EMA over organism residuals and `raw_n / blocks` is a lifetime ratio). Very weak signals near the forgetting-window boundary (e.g., `60/40` Bernoulli) are jointly affected by both `ARM_RHO = 0.90` and this variance floor.
2. **Local Readout Meta-Plasticity (`enable_adaptive_rls`, opt-in, default `false`)**:
   - `LinRls` maintains a local $O(d)$ trace $h_{t+1} = h_t + K_t(e_t - x_t^\top h_t)$ using the existing Kalman gain $K_t = P_t x_t / (\lambda_t + x_t^\top P_t x_t)$, and updates $\beta = \ln(1 - \lambda_{\text{eff}}) \in [-6.2, -2.5]$ ($\lambda_{\text{eff}} \in [0.92, 0.998]$) via normalized directional error autocorrelation `align = (err * (x^T h) / e2_ema).clamp(-3.0, 3.0)`, `beta += 0.25 * align` (for `n >= 8`, `e2_ema > 1e-18`), with weight/trace clamp `[-1e6, 1e6]`.
   - **Scope clarification**: `h` is an $O(d)$ steady-state-gain local heuristic approximating $\partial w / \partial \beta$ in the $P \propto (1-\lambda) C^{-1}$ limit—NOT exact transient $\partial P / \partial \beta$ differentiation.
   - Configurable fixed baseline `readout_lambda: f64` (default `0.9992`) allows clean comparisons against arbitrary fixed $\lambda$ controls.
   - Public component-level swap helpers (`swap_readout_beta_only_from`, `swap_readout_p_only_from`, `swap_readout_p_and_beta_from`, `swap_readout_plasticity_from`) preserve weights `w` bit-for-bit. Because `P` and `beta` interact strongly, marginal and conditional swap deltas are reported separately rather than as independent additive percentages.
3. **Local Unit Timescale Meta-Plasticity (`enable_adaptive_alpha`, opt-in, default `false`)**:
   - Inside `advance()`, every unit synchronously advances an auxiliary trace using the exact same bounded gated bilinear equation with simultaneous input $x_{\text{old}}$:
     $$v_i^{t+1} = v_i^t + r_i^t (x_i^t - v_i^t), \qquad r_i^t = \text{clamp}(\alpha_i g_i^t, 0, 1)$$
     so $x_i - v_i$ tracks the exact direct sensitivity $\partial x_i / \partial \ln \alpha_i$ for direct inputs.
   - For active units (`active_pos = Some(ap)`, `!fixed_alpha_one`, `l_full_bg_ema > 1e-18`), post-evaluation local update:
     `grad = (err_r_bg * c_before * w_r * (x_raw - v_raw) / l_full_bg_ema).clamp(-2.0, 2.0)`,
     `log_a = (u.alpha.max(0.002).ln() + 0.005 * grad).clamp(0.002f64.ln(), 0.0)`, `u.alpha = log_a.exp()`.
   - Inactive `c == 0` pool units retain their sampled timescales from `alpha_pool: Vec<f64>` (default `[1.0, 0.5, 0.25, 0.125]`), providing a silent multi-timescale reserve with zero steady-state behavioral interference.
   - **Scope clarifications**:
     - Under `substeps = 2`, the $\alpha = 1$ zero-gradient saddle point ($\partial x^{(2)} / \partial \ln \alpha |_{\alpha=1} = 0$) holds specifically for constant external (non-recurrent), ungated inputs across both micro-ticks—not universally for recurrent or dynamically gated units.
     - Exact `1e-3 / 1.0 / 1e+3` reward-scale invariance holds for pre-seeded local readout and $\alpha$ meta-updates; empty-pool structural activation thresholds (`activate_min_gain = 0.0015`, `surplus_deadzone = 0.002`) remain absolute constants in reward units.

---

## 3. Hard Architectural Invariants (`verify #25`, dev seeds `8790..=8799`)

`check_stage12_6_plasticity_memory` in `crates/isla-lab/src/verify/dynamics.rs` must PASS alongside all 24 prior checks (`verify 25/25`):
1. Read-only byte-exactness, frozen `model_bytes` immutability, and mid-run `save_bytes`/`load_bytes` byte-exact continuation with BOTH `enable_adaptive_rls = true` and `enable_adaptive_alpha = true` (`conservation_error < 1e-12`).
2. Bit-exact step-1 `query_q_values()` and `query_action()` identity across all four readout swap components (`beta`-only, `P`-only, `(P, beta)`, full) and unit `alpha` swap.
3. Pre-seeded local reward-scale invariance across `1e-3 / 1.0 / 1e+3` (`spread < 1e-12` on both `eff_lambda` and `alpha`).
4. Fair 50/50 AND 5%-sparse skewed 5-ch 3-action full-policy (`eps = 0.20`) + `enable_active_probe = true` 6,000-step white-noise silence (`max_c_seen == 0`, `active_steps_total == 0`, `swaps_total == 0`, `probes == 0`, `ext_injected_total <= 1e-12`).

---

## 4. Pre-Registered Confirmatory Suite (`D126-1`..`D126-5`, 24 Unseen Seeds `30900..=30923`)

All five gates are evaluated ONCE on `30900..=30923` and recorded verbatim without post-hoc edits. Overall Stage 12.6 PASS requires ALL FIVE gates (`D126-1..D126-5`) to pass.

### `D126-1`: White-Noise Silence, Weak-Signal Detection, & Pre-Seeded Local Scale Invariance
- **`D126-1a` (WN Silence, 6,000 steps, 5-ch 3-act `eps=0.20` + `active_probe=true`)**:
  - Three arms: `fair50 base`, `fair50 adapt`, `sparse5% adapt`.
  - **Pass Gate**: each arm achieves `silent >= 22/24`, `probe_rate <= 0.005`, `inv == 24/24`, `max_cons < 1e-12`.
- **`D126-1b` (Weak-Signal Detection & Pre-Seeded Scale Invariance)**:
  - 5-ch (1 signal + 4 distractors), 2-act, 12,000 steps:
    - `70/30 @ eps=0.20`: both `base` and `adapt` achieve `active >= 22/24`, `frozen_acc >= 0.92`, `inv == 24/24`.
    - `65/35 @ eps=0.25`: `base` achieves `active >= 20/24, frozen_acc >= 0.90`; `adapt` achieves `active >= 18/24, frozen_acc >= 0.85`; `inv == 24/24`.
  - Pre-seeded local reward-scale invariance (`1e-3 / 1.0 / 1e+3`): `lam_spread < 1e-12` and `alpha_spread < 1e-12` on `24/24` seeds.
  - **Non-gating `DIAG`**: `60/40 @ eps=0.50` logged transparently as boundary diagnostic.

### `D126-2`: Plasticity State Swap & Component Causal Decomposition
- **`D126-2a` (Readout Component Swap on `400-Flip`, fixed `w = W2`)**:
  - Train `W1-Flip200` and `W2-Noisy20%` (4,000 steps, `enable_adaptive_rls = true`, 1 active unit `x0 * x1`). Holding `w = W2` fixed, compare `W2-own`, `+beta_only`, `+P_only`, `+(P,beta)`, `+full(P,h,b,e2)` on 400-step sustained reversal.
  - **Pass Gate**: step-1 `Q` & greedy action `bit_exact == 24/24` across all 4 swap variants; mean `delta(+full) >= +0.15`, `delta(+beta_only) >= +0.08`, `delta(+P_only) >= +0.15`; `full > W2-own` on `>= 23/24` seeds. Report marginal and conditional (`+(P,beta) - +P_only`) deltas explicitly.
- **`D126-2b` (Truly Continuous-Stream Unit `alpha` 2×2 Swap into `M31`, `substeps = 1`)**:
  - Train single adaptive-`alpha` unit for 16,384 steps on identical continuous white-noise stream in `F` vs `M31`; at step 16,384, form 2×2 `(mem ∈ {F, M31}) × (alpha ∈ {F, M31})` WITHOUT resetting the environment stream, verify step-1 `Q` & greedy action bit-exactness, then continue the SAME stream for 16,384 steps in `M31`.
  - **Pass Gate**: `bit_exact == 24/24`, `alpha_F - alpha_M >= 0.75`, `rate=M > rate=F` on `>= 44/48` paired cells, and both `mem=F` and `mem=M` lifts `>= +0.03` (overall mean lift `>= +0.04`).

### `D126-3`: Adaptive Readout vs Strong Fixed-$\lambda$ Spectrum Over Full Lifetimes
- Compare `Adaptive-RLS` against **7 fixed-$\lambda$ controls** `{0.92, 0.94, 0.96, 0.975, 0.99, 0.997, 0.9992}` over FULL 16,000-step bidirectional lifetimes (`F→N`: `Flip200 (4k) → Noisy 60/40 (12k)` and `N→F`: `Noisy 60/40 (12k) → Flip200 (4k)`, ZERO skipped ticks) plus pure endpoints (`Flip200`, `Noisy 60/40`), for both `n_units = 1` and `n_units = 4` (1 signal + 3 distractors).
- **Pass Gate**:
  - `n_units = 4`: `Adaptive-RLS` beats EVERY fixed $\lambda$ on `MeanBi` by `>= +0.008`, beats the single best fixed $\lambda$ on `>= 20/24` seeds, AND beats EVERY fixed $\lambda$ on BOTH `F→N` and `N→F` individually.
  - `n_units = 1`: `Adaptive-RLS` beats EVERY fixed $\lambda$ on `MeanBi` by `>= +0.003` and beats the single best fixed $\lambda$ on `>= 18/24` seeds.
- **Non-gating `DIAG` Boundary**: Matched-noise 80/20 (`Flip200-80/20 ↔ Stationary-80/20`, identical per-step reward noise, differing only in temporal flip structure) logged verbatim for both `n_units = 1` and `n_units = 4` to document the current volatility-discrimination boundary honestly.

### `D126-4`: Local $\alpha$ Adaptation vs Equal-Range `Wide-4` & `Wide-7` Fixed Pools
- Full 32,768-step lifetime net return (`substeps = 2`, `enable_adaptive_rls = false`, `cap = 1`, `max_units = 16`, ZERO skipped ticks), comparing `Fixed` (`enable_adaptive_alpha = false`) vs `Adapt` (`enable_adaptive_alpha = true`) under equal-range **`Wide-4 [1, 1/4, 1/16, 1/64]`** and **`Wide-7 [1, 1/2, 1/4, 1/8, 1/16, 1/32, 1/64]`**:
  - **In-range `1ch F↔M31`**:
    - `Wide-4`: non-degradation (`delta >= -0.003` on both `F→M31` and `M31→F`);
    - `Wide-7`: combined bidirectional mean `delta >= +0.004`.
  - **Beyond-grid `1ch M127`**:
    - `Wide-4 Stable-M127 (32k)`: `delta >= +0.020`, `adp > fix` on `>= 18/24` seeds;
    - `Wide-4 M127→F`: `delta >= +0.005`, `adp > fix` on `>= 16/24` seeds;
    - `Wide-7 F→M127`: `delta >= +0.010`, `adp > fix` on `>= 17/24` seeds.
  - **Non-gating `DIAG` Reference**: `Orig-4 [1, 1/2, 1/4, 1/8]` `F↔M31` and `4ch F→M31` (`Wide-4`/`Wide-7`) logged verbatim.

### `D126-5`: Stable Non-Degradation & Plasticity-vs-Structure Forked Frozen Control
- **`D126-5a` (Stable Non-Switching Control)**:
  - `Wide-4 Stable-M31` (32,768 steps, `substeps = 2`, `enable_adaptive_rls = false`): `Adapt >= Fixed - 0.003`, `inv == 24/24`, `max_cons < 1e-12`.
- **`D126-5b` (Forked Continue-Learning vs Frozen-State Dissociation on `Wide-4 Stable-M127`)**:
  - Train 32,768 steps on `Stable-M127` (`substeps = 2`, `Wide-4 [1, 1/4, 1/16, 1/64]`), then fork from the EXACT SAME checkpoint for 8,192 continuous steps along two branches:
    1. **Continue-Learning** (`learn = true`);
    2. **Frozen-State** (`learn = false`, observations still advancing unit states & memory, weights/plasticity frozen!).
  - Five arms: `All-Fixed` (`alpha=F, rls=F`), `Alpha-Only` (`alpha=T, rls=F`), `RLS-Only` (`alpha=F, rls=T`), `Both` (`alpha=T, rls=T`), and `Zero-Unit-RLS` (`max_units=0, evolution=F, rls=T`).
  - **Pass Gate**:
    - `Alpha-Only` frozen return beats `All-Fixed` frozen return by `>= +0.040` (`>= 18/24` seeds) AND beats `Zero-Unit-RLS` frozen return by `>= +0.080` (`>= 22/24` seeds);
    - `Zero-Unit-RLS` exhibits online-vs-frozen dissociation: `online >= 0.72` AND `frozen <= 0.54`;
    - `inv == 24/24`, `max_cons < 1e-12` across all 5 arms.
  - **Verbatim Research Measurement (`DIAG`)**: `Both` and `RLS-Only` online vs frozen returns (plus active-unit rate on `Both`) are recorded verbatim as the quantitative testbed for Stage 12.7's world-model vs meta-plasticity competition hypothesis.

---

## 5. Stop Conditions & Rollback Policy

- Any failure in `D126-1..D126-5` is recorded verbatim as `FAIL` in `README.md` with zero post-hoc threshold tuning, seed filtering, or silent core edits after Commit 1.
- Branch `v1` (`73249d7`) and all prior frozen specifications (`docs/SPEC.md`..`docs/SPEC-STAGE12.5.md`, `docs/BEHAVIOR-PROBE.md`) remain strictly untouched.
