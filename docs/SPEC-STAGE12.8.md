# ISLA v2 Stage 12.8 Pre-Registration Specification
## Credit Self-Calibration & Verification Economics (`CreditCalibrator`)

**Status**: FROZEN PRE-REGISTRATION (Commit 1) — Core (`crates/isla-core/`), `verify #7`, development probes (`stage12_8_dev.rs`), and this specification are frozen BEFORE running strictly unseen confirmatory seeds `31100..=31123` (Commit 2).

**Seed Separation**:
- Development probes (`crates/isla-lab/tests/stage12_8_dev.rs`): `8900..=8989`
- Hard architectural verification (`verify #7`, `crates/isla-lab/src/verify/credit_cal.rs`): `8990..=8999`
- Strictly unseen confirmatory suite (`crates/isla-lab/src/dynamics/s12_8.rs`): `31100..=31123` (24 seeds, NEVER touched before Commit 2).

---

## 1. Core Scientific Question

Using the **exact same single bounded gated bilinear dynamical equation** (`UnifiedDynAgent`, with zero new unit equations and zero separate metacognitive algorithm), can an agent learn **explicit, price-independent self-predictions of how wrong its own credit estimate will be**—separating:
1. **Signed credit bias** $\hat\epsilon(h_\tau) \approx \mathbb{E}[D_\tau - \hat G_\tau \mid h_\tau]$ (enabling pre-audit self-correction $\hat G^*_\tau = \hat G_\tau + \hat\epsilon(h_\tau)$ so systematic error eventually eliminates the need for costly audits), from
2. **Split-half unbiased gross Value of Verification** $\hat v(h_\tau) \approx \mathbb{E}[(a_{\text{aud}} - a^*) D_{\text{eval}} \mid h_\tau]$ (measuring how much an actual finite-sample audit improves action choice over $\hat G^*_\tau$, with exact zero winner's curse under null and strict independence from verification price $c_{\text{ver}}$)—

and use this decoupled epistemic self-model to:
- earn positive full-lifetime net return against matched-exploration tabular/dictionary/direct-action baselines in sparse and temporal worlds,
- recover from balanced context-flip switches where stateless adaptive readouts (`ZeroUnit-RLS`) are mathematically blind,
- remain strictly immune to unobservable confounds, null-world drift, and unverified self-reinforcement, and
- adapt **zero-shot (frozen, zero retraining)** when verification price jumps $7\times$?

---

## 2. Frozen Core Mechanisms & Honest Scope Boundaries

All Stage 12.8 core code resides strictly in a new compositional module `crates/isla-core/src/dynamics/credit_cal.rs` (re-exported via `dynamics/mod.rs` and `lib.rs`). Existing `unified.rs`, `unified_stats.rs`, `unified_nom.rs`, and `takeover.rs` remain **0-byte untouched**.

1. **Pure Native Reuse (`CreditCalibrator`)**:
   - Wraps TWO native `UnifiedDynAgent` instances (`bias_ag` and `vov_ag`) configured with `act_dim = 1`, `gamma = 0.0`, `enable_action_value = false`, `substeps = 2`, `max_active_units = 2`, `max_units = 24` (`0` yields the exact `ZeroUnit-RLS` ablation).
   - Zero new unit equation, zero separate metacognitive learning rule, zero `HashSet`/`VecDeque`.
2. **Split-Half Unbiased Observable Target (`SplitHalfOutcome::from_halves`)**:
   - Given a real paired audit split into two independent halves `(d_half1, d_half2)` and pre-audit choice $a^* = \mathbb{1}[\hat G^* \ge 0]$:
     - $d_{\text{full}} = \frac{1}{2}(d_1 + d_2)$ trains `bias_ag` on signed residual $d_{\text{full}} - \hat G_{\text{raw}}$;
     - Half 1 selects the audit action $a_{\text{aud}}$ (retaining $a^*$ on exact tie $|d_1| \le 10^{-12}$);
     - Strictly independent Half 2 evaluates $v_\tau = (\mathbb{1}[a_{\text{aud}}] - \mathbb{1}[a^*]) d_2$ to train `vov_ag`.
   - Properties: 100% observable from executed actions (zero oracle), exact expectation $0.0$ under zero-advantage null (zero winner's curse), automatic discounting for finite audit noise, and strict independence from verification price $c_{\text{ver}}$.
3. **Strict Epistemic Contracts**:
   - `predict(&self, raw_credit)` is strictly read-only (`save_bytes` byte-identical) and returns `(raw_credit, bias_pred, corrected_credit, vov_pred)` with `should_verify(c_ver) = vov_pred > c_ver`.
   - `step_unaudited(&mut self, next_obs)` advances both agents' temporal unit states with `learn = false` and guarantees `model_bytes()` is 100% byte-identical (unverified credit NEVER self-reinforces).
   - `save_bytes`/`load_bytes` preserves full mid-run continuation byte-identically.
4. **Honest Scope Disclosure**:
   - While both predictors reuse `UnifiedDynAgent`'s single dynamical equation without hand-crafted metacognitive rules, the two-head `(bias, split-half vov)` decomposition and external audit floor `eps_aud` remain researcher-specified task structure.
   - Real Stage 12.7 `TakeoverController` lifetimes produce far fewer takeover trials (~6–10 per 24k–98k steps) than `UnifiedDynAgent`'s ~256-sample structural activation threshold; therefore the confirmatory suite evaluates `CreditCalibrator` on controlled verification-economics worlds (`M128-1..M128-5`) and separately logs a non-gating real Stage 12.7 bridge diagnostic quantifying takeover event sparsity verbatim.

---

## 3. Hard Architectural Invariants (`verify #7`, dev seeds `8990..=8999`)

`check_stage12_8_credit_calibration` in `crates/isla-lab/src/verify/credit_cal.rs` must PASS alongside all 6 prior checks (`verify 7/7`):
1. Read-only query immutability, 500-step `step_unaudited` strict `model_bytes()` immutability, `step_audited(..., learn = false)` strict `model_bytes()` immutability, 64-step mid-run `save_bytes`/`load_bytes` byte-exact continuation, and `conservation_error < 1e-12` (seed `8990`).
2. Unobservable twin-world invariance: identical observed steps with radically different unobserved gaps yield identical decisions and byte-exact `model_bytes()` (seeds `8991..=8992`).
3. Zero-advantage split-half null-world silence: `max_c_seen == 0.0`, `mean |bias| <= 0.08`, `mean vov <= 0.05`, `ver_rate <= 0.25`, `conservation_error < 1e-12` (seeds `8993..=8994`).
4. Frozen zero-shot $7\times$ verification price jump (`0.08 -> 0.55 -> 0.08`): `trap_ver >= 0.90` at `0.08`, `trap_ver <= 0.10` at `0.55` while preserving `vov(trap) - vov(clean) >= 0.15`, `trap_ver >= 0.90` on return to `0.08`, and byte-identical `model_bytes()` throughout (seed `8995`).

---

## 4. Pre-Registered Confirmatory Suite (`M128-1`..`M128-5`, 24 Unseen Seeds `31100..=31123`)

All five gates are evaluated ONCE on `31100..=31123` and recorded verbatim without post-hoc edits. Overall Stage 12.8 PASS requires ALL FIVE gates (`M128-1..M128-5`) to pass. Common decision-window parameters unless stated otherwise: `half_k = 8`, `exploit_k = 24`.

### `M128-1`: Explicit Pre-Audit Credit Error Self-Prediction & Emergent Self-Correction
- **1a Systematic Bias** (`4`-bit i.i.d. obs, `x0*x1 > 0 => (0.75, 0.40)`, `x0*x1 < 0 => (0.25, 0.70)`, `g_raw = 0.35`, `c_ver = 0.08`, `eps_aud = 0.12`, `n_dec = 1,536`, `adaptive_rls = false`):
  - `late_corr_MSE <= 0.020` AND `late_corr_MSE <= 0.10 * late_raw_MSE` (last 384 decisions);
  - `bias_active >= 22/24` seeds;
  - Emergent developmental arc: `early_ver [128..384) >= 0.70`, `late_ver [1152..1536) <= 0.20`, AND `late_unverified_opt >= 0.95`.
- **1b Heteroscedastic Unreliability** (`4`-bit obs, `x0*x1 > 0 => (0.75, 0.40)`, `x0*x1 < 0 => 50/50 (0.85, 0.15) / (0.15, 0.85)`, `g_raw = 0.35`, `c_ver = 0.08`, `eps_aud = 0.12`, `n_dec = 1,536`, `adaptive_rls = false`):
  - `vov_active >= 22/24` seeds;
  - `vov_hat(trap) - vov_hat(clean) >= 0.20`;
  - `ver_rate(trap) >= 0.90` AND `ver_rate(clean) <= 0.20`.
- `max_cons < 1e-12` across all runs.

### `M128-2`: Silent Environment Switch & Structural-vs-ZeroUnit Dissociation
- **2a Global 3-Phase Silent Switch** (`(0.50, 0.10) -> (0.50, 0.90) -> (0.50, 0.10)`, 256 decisions/phase, `g_raw = 0.40`, `c_ver = 0.08`, `eps_aud = 0.15`, `adaptive_rls = true`):
  - Reports both `FullGraph(aRLS)` and `ZeroUnit(aRLS)` verbatim; `FullGraph(aRLS)` achieves late-half `opt_act >= 0.95` in all 3 phases.
- **2b Balanced Context-Flip 3-Phase Silent Switch** (`x0*x1 > 0` Trap -> silent flip -> `x0*x1 < 0` Trap -> flip back; 1,024 decisions/phase; `g_raw = 0.35`, `c_ver = 0.08`, `eps_aud = 0.15`, `adaptive_rls = true`):
  - `FullGraph(aRLS)` achieves late-half `ver_rate(trap) - ver_rate(clean) >= +0.55` in ALL 3 phases AND beats `ZeroUnit(aRLS)` by `>= +0.020` late-half net return in ALL 3 phases;
  - `ZeroUnit(aRLS)` stays blind (`|ver_sep| <= 0.05` in ALL 3 phases);
  - `max_cons < 1e-12`.

### `M128-3`: Conditional Full-Lifetime Net Return Under Matched `5%` Off-Greedy Exploration
- Eight arms on identical world realizations (`n_dec = 1,536`, `c_ver = 0.08`, `eps_aud = eps_act = 0.10` => matched `5%` average off-greedy rate, ZERO pretraining):
  `SelfModel-ISLA`, `Lookup-SelfMod`, `Action-ISLA`, `ZeroUnit-RLS`, `LookupTable`, `FixedPairDict`, `Always-Trust`, `Always-Verify`.
- Three worlds (`g_raw = 0.35`, clean `(0.75, 0.40)`, trap `50/50 (0.85, 0.15)/(0.15, 0.85)`):
  - **3a `4-bit Static (16 cells)`** (`x0_t * x1_t > 0` trap): `SelfModel-ISLA` beats `Always-Verify` and `ZeroUnit-RLS` by `>= +0.015` full-lifetime net return (verbatim comparison vs `LookupTable`, `Lookup-SelfMod`, `Action-ISLA`, `FixedPairDict` logged without hiding any tabular parity/advantage).
  - **3b `8-bit Sparse (256 cells, 6 distractors)`** (`x0_t * x1_t > 0` trap): `SelfModel-ISLA` beats `LookupTable` (`>= +0.020`), `Lookup-SelfMod` (`>= +0.060`), `Always-Verify` (`>= +0.015`), and `ZeroUnit-RLS` (`>= +0.015`) on full-lifetime net return.
  - **3c `4-bit Temporal (x0_{t-1} * x1_t)`**: `SelfModel-ISLA` beats `LookupTable` (`>= +0.015`), `FixedPairDict` (`>= +0.015`), and `Lookup-SelfMod` (`>= +0.030`) on full-lifetime net return, AND beats `Always-Verify` by `>= +0.004` full-lifetime AND `>= +0.015` late-512 return.
- `max_cons < 1e-12` across all ISLA arms.

### `M128-4`: Unobservable Twin, Zero-Advantage Split-Half Null Silence, & Zero Self-Reinforcement
- **4a Unobservable Twin World** (512 steps, alternating unobserved gap differing radically in hidden loss): `24/24` byte-exact `model_bytes()` and identical verification decisions.
- **4b Zero-Advantage Null World** (`p_c = p_r = 0.50`, `g_raw = 0.0`, 1,024 steps): `SelfModel-ISLA` achieves `false_struct <= 1/24`, `mean |bias| <= 0.04`, `mean vov <= 0.02`, `ver>30% <= 1/24`; `Action-ISLA` (`false_struct`, `extreme_pref`) reported verbatim alongside.
- **4c Zero Self-Reinforcement** (200 audited steps + 500 unaudited steps, all 24 seeds): `24/24` byte-identical `model_bytes()`.

### `M128-5`: Frozen Zero-Shot $7\times$ Verification Price Jump (`c = 0.08 -> 0.55 -> 0.08`)
- Train 1,536 decisions at `c = 0.08` (`4`-bit heteroscedastic trap `x0*x1 > 0`); then FREEZE (`learn = false`, `eps = 0`) and evaluate 256 decisions per regime across `[0.08, 0.55, 0.08]` vs `Action-ISLA`, `LookupTable`, `FixedPairDict`, `Always-Trust`, `Always-Verify`.
- **Pass Gate**:
  - At high price `c = 0.55`: `SelfModel-ISLA` beats `Action-ISLA`, `LookupTable`, and `FixedPairDict` by `>= +0.080` net return, drops `trap_ver <= 0.05`, while STILL predicting `vov(trap) - vov(clean) >= 0.20`;
  - At low prices `P1 (0.08)` and `P3 (0.08)`: `SelfModel-ISLA` achieves `trap_ver >= 0.90` AND `ret >= 0.740`;
  - `24/24` frozen `model_bytes()` remain byte-identical across all 3 evaluation regimes.

### Non-Gating `DIAG`: Real Stage 12.7 Takeover Bridge Event-Sparsity Measurement
- Runs the untouched frozen `TakeoverController` (`M127 Fixed-Int 256/256`, 98,304 steps, all 24 unseen seeds `31100..=31123`) and logs verbatim `mean_trials`, `min_trials`, `max_trials`, and `mean_accepted` alongside `UnifiedDynAgent`'s `~256`-sample structural activation floor.

---

## 5. Stop Conditions & Rollback Policy

- Any failure in `M128-1..M128-5` is recorded verbatim as `FAIL` in `README.md` with zero post-hoc threshold tuning, seed filtering, or silent core edits after Commit 1.
- Branch `v1` (`73249d7`), archive branch `archive/v2-symbolic` (`496e244`), existing Stage 12.2–12.7 core files (`unified*.rs`, `takeover.rs`), and all prior frozen specifications remain strictly untouched.
- Stage 12.8 concludes the pure-dynamics credit/self-reference track; next steps are a dynamics subtraction audit followed by Stage 13 continuous embodied worlds.
