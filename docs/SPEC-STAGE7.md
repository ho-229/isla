# ISLA v2 Stage 7 Specification and Pre-Registration: Unified Revocable Relational Hypotheses (`M0..M3`)

> **Research Question**: Can a backpropagation-free, finite-resource online learner discover, validate, compose, and locally revoke **typed relational hypotheses** spanning continuous variables, learned continuous metrics, signed vector dynamics, and discrete hidden modes—protecting **hypothesis identity, causal responsibility, and epistemic `Unknown` boundaries** without conflating continuous content with coupled distributed optimization?
>
> **Status**: **FROZEN IN COMMIT 1** after dev-only verification on `9600..=9699`, strictly before writing or executing any confirmatory seed in `26000..=26023` (**Commit 2**).
>
> **Strict Freeze Invariants**:
> - Frozen Stages 1–4 (`gate.rs`, `expr.rs`, `learner.rs`, `control.rs`, `abstractor.rs` since `3fa34ca`), blind probes (`blind.rs` since `691af51`), Stage 5.1 (`state.rs`, `stage5.rs`, `SPEC-STAGE5.1.md` since `2e828b9`/`ef2726a`), and Stage 6 (`transducer/`, `stage6.rs`, `SPEC-STAGE6.md` since `e443f89`/`8e079c0`) remain **100% untouched**.
> - Branch `v1` (`73249d7`) remains untouched.

---

## 1. Core Architectural Principle: Three Orthogonal Axes

Stage 7 separates three axes that prior work often conflates:

1. **Content Type**: discrete/boolean values vs. continuous scalars/vectors (`f64` / `Vec<f64>`).
2. **Knowledge Organization**: independent, stably addressed hypotheses with explicit dependency versions vs. globally entangled distributed weights.
3. **Learning & Credit Discipline**: local one-step-ahead (prequential) updates + prospective validation + localized revocation vs. globally coupled backpropagation.

ISLA protects **Axes 2 and 3**—stable hypothesis identity, explicit applicability, scale-invariant prequential evidence, `Think / Predict / Act` permissions, and localized revocation—while allowing **Axis 1** to represent both discrete and continuous relations natively.

---

## 2. Proposed Core Module (`crates/isla-core/src/relation/`)

Every learned unit is an addressable **Relational Hypothesis**:

$$H = (\mathrm{id},\ \mathrm{version},\ \mathrm{deps},\ \phi,\ f_\theta,\ E,\ P)$$

- **`id` / `version` / `deps`**: Monotonic `HypId`, semantic `version`, and explicit `(HypId, version)` dependency list. Whenever a dependency changes semantics or retires, all shadows referencing stale versions are **immediately purged** (preventing concept/shadow drift by construction).
- **Applicability ($\phi$)**: Discrete hidden mode $q \in \{0..K-1\}$ and/or discrete/geometric predicate guard.
- **Supported Relation Bodies ($f_\theta$)**:
  1. **Gated Continuous Working-Memory Latch (`Latch`)**:
     - Copies continuous input channel $x_t[j]$ into a bounded working-memory register $r_m \in \mathbb{R}$ when a **learned boolean trigger** $\tau(b_t, x_t)$ fires, holding $r_m$ across arbitrary silent/distractor steps until the next trigger or episode boundary.
     - **Anti-cheat constraint**: Trigger conditions are never hardcoded to `step == 0` or a fixed channel index; candidates are nominated symmetrically across anonymous discrete bits/polarities (and continuous change events) and selected strictly via prequential loss improvement.
  2. **Isolated Parameterized Continuous Affine Relation (`Affine`)**:
     - Online ridge-regularized Recursive Least Squares (RLS) over a selected subset of continuous inputs (current channels and/or latched registers): $\hat{y}_t = W z_t + b$.
     - Each hypothesis owns **private** parameters $(W, b, P_{\text{rls}})$ updated strictly **after** producing its prequential prediction $\hat{y}_t$ on step $t$.
     - **Frozen Composition Interface**: Any validated `Predict`-tier continuous hypothesis can be invoked read-only on arbitrary bound inputs—including feeding its own continuous output back as input, $H(d, H(c, x))$—with zero mutation of parameters or evidence.
  3. **Learned Diagonal-Metric Continuous Predicates (`Halfspace`, `DiagBall`)**:
     - `Halfspace`: $\phi_{\text{dir}}(x) = \mathbf{1}[w^\top x > \theta]$, proposed from prequential residual centroids / regularized linear separation.
     - `DiagBall`: $\phi_{\text{ball}}(x) = \mathbf{1}[(x - c)^\top M (x - c) < \rho^2]$ with diagonal weights $M = \mathrm{diag}(m_1, \dots, m_d),\ m_j \ge 0$, where dimension weights $m_j$ are proposed from per-dimension positive-vs-negative separation (suppressing uninformative noise dimensions) and validated prospectively against both constant and isotropic baselines.
  4. **Signed Vector-Residual Mode Transducer (`ModeGraph`)**:
     - Complete bit-symmetric 2-state local refinement over anonymous `[discrete_obs, learned_predicates, one_hot(prev_act)]` (invariant to channel permutation, polarity inversion, and action permutation).
     - Shadow mode graphs are validated directly by **prequential squared prediction error on signed continuous vectors** $\|y_t - \hat{y}_t(q_t)\|^2$ (enabling reward-free dynamics mode discovery) as well as binary Brier loss.
- **Scale-Invariant Prequential Evidence Gate ($E$, `PrequentialTest`)**:
  - For every step $t$, predict $\hat{y}_t^{\text{cand}}$ and $\hat{y}_t^{\text{base}}$ **before** updating on $y_t$, then record paired loss gain $d_t = L(\hat{y}_t^{\text{base}}, y_t) - L(\hat{y}_t^{\text{cand}}, y_t)$.
  - Promotion requires all three scale-invariant conditions:
    1. $n \ge N_{\min}$ (prospective steps after nomination, $N_{\min} = 32$);
    2. Studentized paired LCB $\bar{d} / \mathrm{se}(d) \ge z_{\text{crit}}$ ($z_{\text{crit}} = 3.29$);
    3. Relative cumulative loss reduction $\sum L_{\text{cand}} / (\sum L_{\text{base}} + \epsilon) \le 1 - \delta_{\text{rel}}$ ($\delta_{\text{rel}} = 0.15$).
  - **Localized Revocation**: Each active mode/hypothesis tracks a scale-normalized prequential residual CUSUM (`e_t^2 / (var_ema + eps)`). Contradiction in mode $q_1$ suspends and re-learns **only** $q_1$'s relation while preserving $q_0$'s parameters and permissions untouched.
- **Interventional Equivalence Classifier (`EquivState`) & Symmetry Hypothesis (`Symmetry`)**:
  - Replaces Stage 6's on-policy marginal merge check (`heads[q][0].brier_ema < 0.01`) with a strict 3-state interventional relation over pairs $(q_i, q_j)$:
    - **`Distinguishable`**: $\exists a$ with coverage $n(q_i, a) \ge N_{\text{cov}}$ and $n(q_j, a) \ge N_{\text{cov}}$ whose conditional outcome distributions significantly disagree (Welch/paired LCB gap $\ge \Delta_{\text{dist}}$).
    - **`Unknown`**: not distinguishable, AND $\exists a$ covered in one state ($n \ge N_{\text{cov}}$) but under-covered in the other ($n < N_{\text{cov}}$). **Merging is strictly forbidden**; $(q_i, q_j, a)$ is exported to the active distinguishing-probe queue.
    - **`TentativelyEquivalent`**: all actions (or unconditional outputs when `num_actions == 0`) have matched coverage, zero statistically significant conditional disagreement, AND matching quotient transitions. Only `TentativelyEquivalent` pairs may merge via pure Moore bisimulation; merges are strictly suppressed while transient rewire shadows are unverified so `enable_bisim = false` does not spuriously drop reachable states.
  - **Action-Permutation Equivariance Detection**: For `Distinguishable` pairs $(q_i, q_j)$ with full action coverage, compare action-response vectors $v_i, v_j \in \mathbb{R}^{|A|}$ across non-identity permutations $\pi \in S_{|A|}$. When $\|v_j - \Pi_\pi v_i\|_\infty < \epsilon_{\text{sym}}$, nominate a revocable **Symmetry Hypothesis** $S_{i \to j}(\pi)$ validated prospectively on future steps.
- **Permissions ($P$: `Think | Predict | Act`) & Strict Action Credit**:
  - Shadows start in `Think` (zero effect on outputs or actions); passing `PrequentialTest` grants `Predict`; any `Act`-level policy or multi-step plan gate updates **strictly** on verified executed `prev_act` receipts (eliminating Stage 6's `active_plan` mis-attribution bug).

---

## 3. Hard Architectural Invariants (`isla-lab verify`)

- **Frozen files**: `git diff` against `3fa34ca` (Stages 1–4), `691af51` (`blind.rs`), `2e828b9` (Stage 5.1), and `e443f89` (Stage 6) strictly empty; after Stage 7 Commit 1 freeze, `git diff <c1> -- crates/isla-core/ docs/SPEC-STAGE7.md` strictly empty.
- **Triple interface contract**:
  - `query_*` (`&self`) is strictly read-only (serialized full state byte-identical before/after) and strictly equals `clone().step_*_frozen(...)`;
  - `step_*_frozen` / `compose_frozen` keep `model_bytes()` 100% invariant;
  - Mid-run checkpoint save/load reproduces byte-identical future trajectories;
  - `prev_act = None` produces strictly zero action, mode-transition, or plan-gate credit.
- **Quality**: zero `HashSet`/`VecDeque`; zero domain-specific identifiers (`mirror`, `reflect`, `disk`, `circle`, `parity`, `key`, `door`, `lamp`, `toggle`, `divides`, `halfspace_2d`) in `crates/isla-core/src/relation/`; `rustfmt --edition 2024 --check` clean; `deslop-please --lang rust` = `ok`; `RUSTFLAGS="-D warnings"`.

---

## 4. Confirmatory Suite (`M0..M3`, 24 Unseen Seeds `26000..=26023`)

**Seed Disjointness**:
- Stage 7 dev / unit tests: `9600..=9699`
- Stages 1–6 & prior external audits: `20100..=25999`
- **Stage 7 confirmatory (`M0..M3`)**: **24 strictly unseen seeds `26000..=26023`**

### `M0`: Continuous Variable Binding, Parameterized Relations, Hidden Modes, Zero-Shot Composition & Local Revocation
- **Protocol**:
  - `3` continuous channels (`1` active + `2` Gaussian distractors, randomly permuted per seed) and `3` discrete channels (`1` cue-present pulse + `2` random binary distractors, randomly permuted & polarity-inverted per seed); `2` anonymous actions (`NoOp`, `ToggleMode`, randomly permuted per seed).
  - Each episode: random $c \sim \mathcal{U}[-5, 5]$ appears on the active channel for 1 step alongside the cue pulse, disappears for a random delay of `1..=5` distractor steps (during which `ToggleMode` may flip unobserved $q \in \{0, 1\}$, starting at $q = 0$), then query $x \sim \mathcal{U}[-5, 5]$ arrives with true target $y = x$ ($q = 0$) or $y = 2c - x$ ($q = 1$).
  - Train Phase 1 (`600` episodes, uniform action exploration). Freeze (`model_bytes()` invariant) and evaluate:
    - `M0a–c`: `100` unseen in-range episodes ($[-5, 5]^2$, random delays `1..=5`, both modes) — `RMSE_q0 < 0.05`, `RMSE_q1 < 0.05`, `n_modes == 2`, `latched_slots >= 1`.
    - `M0d`: `100` strictly out-of-range episodes ($c, x \in [-50, -15] \cup [15, 50]$, `10x` outside training support) — `RMSE < 0.15`, `R^2 >= 0.999`.
    - `M0e` (**Zero-Shot Frozen Composition**, never trained on two centers!): on `100` unseen triples $(c, d, x) \in [-25, 25]^3$, apply the frozen $q = 1$ relation twice via its read-only composition interface $\hat{x}_1 = \hat{F}(c, x),\ \hat{x}_2 = \hat{F}(d, \hat{x}_1)$ and evaluate against $x + 2(d - c)$ — `RMSE < 0.25`, `R^2 >= 0.999`.
  - Phase 2 (`M0f`, Local Revocation): continue online for `400` episodes where **only** $q = 1$ switches to $y = c + x$ while $q = 0$ remains $y = x$. Probe frozen $q = 0$ every `20` episodes (`mean RMSE < 0.05`, `max RMSE < 0.15`) and frozen end-of-Phase-2 $q = 1$ on unseen `[-50, -15] U [15, 50]` (`RMSE < 0.15`).
  - **Paired Controls**:
    1. `no_latch` ablation (continuous registers disabled): must pass `<= 1/24`.
    2. `no_modes` ablation (hidden mode discovery disabled): must pass `<= 1/24`.
    3. Pure continuous white noise (`1,000` steps, $y \sim \mathcal{N}(0, 1)$): `0` promoted relations and `(n_modes, max_modes_seen) == (1, 1)`.
- **Acceptance**: `>= 20/24` pass ALL of `M0a–f` + white-noise silence, AND both ablations pass `<= 1/24`.

### `M1`: Learned Diagonal-Metric Continuous Predicates in 8D (6 Noise Dimensions) + White-Noise Immunity
- **Protocol**:
  - Input $x \sim \mathcal{N}(0, I_8)$; `2` active coordinates randomly chosen per seed among `{0..7}` (`6` pure noise dims).
  - `M1a` (**2D Disk in 8D**): $y = \mathbf{1}[(x_{i_1} - \mu_1)^2 + (x_{i_2} - \mu_2)^2 < r^2]$ with random $\mu \in [-0.5, 0.5]^2$ and balanced `~50%` threshold $r^2$; train `1,500` steps, frozen eval on `400` unseen samples.
  - `M1b` (**Rotated 2D Oblique Halfspace in 8D**): random unit $w$ on 2 active dims, balanced $y = \mathbf{1}[w^\top x > \theta]$; train `1,000` steps, frozen eval on `400` unseen samples.
  - `M1c` (**8D Continuous White Noise**): independent random $y \in \{0, 1\}$ for `1,500` steps $\implies$ `0` promoted predicates.
  - **Paired Baseline**: equal-weight 8D isotropic ball ($M = I_8$, oracle analytic ceiling `65.43%` when centered) evaluated on identical `M1a` data.
- **Acceptance**: `>= 20/24` pass ALL of (`M1a acc >= 0.90`, `M1b acc >= 0.93`, `M1c promoted == 0`) AND isotropic baseline achieves `>= 0.90` on `0/24`.

### `M2`: Reward-Free Signed Vector-Residual Discovery of Hidden Continuous Dynamics
- **Protocol**:
  - 2D state $x_t \in \mathbb{R}^2$, 2 actions $a_t \in \{0, 1\}$ mapped to $\pm v$ with a **random per-seed rotation $\theta \in [0, 2\pi)$**; unobserved binary mode $q_t$ flips on an anonymous toggle bit embedded in `3` permuted/inverted discrete channels.
  - True dynamics: $\Delta x_t = (-1)^{q_t} (2 a_t - 1) v + \epsilon_t$ ($\sigma = 0.02$). **Zero reward signal**; learner predicts $\widehat{\Delta x}_t \in \mathbb{R}^2$.
  - Train `1,200` steps online; freeze (`model_bytes()` invariant); evaluate `300` feedback-free rollout steps (`dir_acc >= 0.99`, `RMSE < 0.10`, `n_modes == 2`).
  - **Paired Controls**:
    1. `scalar_surprise_only` ablation (mode discovery fed scalar magnitude $\|\Delta x_t - \widehat{\Delta x}_t\|$ instead of signed vector residual loss): must pass `<= 1/24`.
    2. Random Gaussian displacement noise (`1,200` steps): `(n_modes, max_modes_seen) == (1, 1)`.
- **Acceptance**: `>= 20/24` pass (`dir_acc >= 0.99`, `RMSE < 0.10`, `n_modes == 2`, zero-spike noise) AND `scalar_surprise_only` passes `<= 1/24`.

### `M3`: Interventional Equivalence Protection (`Unknown` Gate), Action-Permutation Symmetry & Pure Merge Retention
- **Protocol**:
  - `M3a` (**Closed-Loop Anti-Forgetting Counterexample — Stage 6 P0**): permuted/inverted hidden parity toggle (`3` obs bits) + 2 actions (`rew = 1` iff `act == h_t`). Phase 1 (`1,200` steps, `100%` random actions); Phase 2 (`2,400` steps, autonomous closed-loop policy with `5%` exploration, online learning ON). Require: **zero false merges** (`delta_bisim == 0`), `n_modes == 2`, closed-loop greedy/eval accuracy `>= 0.98` over final `1,200` steps, AND prospective validation of the non-identity action-swap symmetry hypothesis $S_{q_0 \to q_1}(\text{swap})$.
  - `M3b` (**Epistemic `Unknown` Gate & Active Resolution**): two states with identical reward `1.0` on action `0`, while action `1` is covered only in $q_0$ (`0.0`) and uncovered in $q_1$. Verify:
    1. `(q_0, q_1)` is classified **`Unknown`**, merging is strictly blocked (`n_modes == 2`), and `(q_1, a=1)` is returned as the distinguishing probe;
    2. Branch A (probe reveals `(q_1, 1) -> 0.0`): transitions to `TentativelyEquivalent` and collapses `2 -> 1`;
    3. Branch B (probe reveals `(q_1, 1) -> 1.0`): transitions to `Distinguishable` and remains `n_modes == 2`.
  - `M3c` (**True Redundancy Collapse + `enable_bisim = false` Ablation**): all-reachable period-3 (`600` steps -> `600` constant `0.0`) AND 2-state interactive full-coverage constant collapse (`600` parity -> `600` constant `0.0` under full action coverage). Require `delta_bisim >= 1`, `delta_pruned == 0`, `n_modes == 1`, AND paired `enable_bisim = false` collapses `<= 2/24`.
- **Acceptance**: `>= 21/24` pass `M3a`, `24/24` pass `M3b`, `>= 20/24` pass `M3c` AND `enable_bisim = false` collapses `<= 2/24`.

---

## 5. Required Diagnostic Telemetry (Reported Verbatim Alongside Pass/Fail)

For every suite `M0..M3`, `isla-lab stage7` reports:
1. Active hypothesis count & continuous memory slots used;
2. Online sample count to threshold and out-of-range extrapolation `RMSE` / `R^2`;
3. False-merge rate (`M3a`), missed-merge rate (`M3c`), `Unknown` protection & resolution rate (`M3b`), and active distinguishing-probe count;
4. White-noise false-positive rate across `M0` (continuous regression), `M1c` (8D predicates), and `M2` (2D vector dynamics).

## 6. Stop Conditions

- Once frozen in Commit 1, any failure on `M0..M3` or paired ablations across `26000..=26023` is recorded verbatim in `README.md` with **zero edits** to `crates/isla-core/` or `docs/SPEC-STAGE7.md`.
