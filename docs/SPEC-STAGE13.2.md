# ISLA v2 Stage 13.2 Pre-Registration Specification
## Latent State Transitions, Origin-Frozen Rollout Arbitration, Interval Compositional Credit `G(lambda) = 2*lambda*A - lambda^2*B`, & Epistemic vs. Rational Action Separation

**Status**: FROZEN PRE-REGISTRATION (Commit 1) — Core (`crates/isla-core/`), `verify 6/6`, development suites (`stage13_2_dev.rs`, `stage13_2_credit_dev.rs`), confirmatory suite code (`crates/isla-lab/src/dynamics/s13_2.rs`), and this specification are frozen BEFORE executing strictly unseen confirmatory seeds **`31400..=31423`** (Commit 2).

**Archive & Seed Separation**:
- Historical archives remain strictly read-only: `v1` (`73249d7`), `archive/v2-symbolic` (`496e244`), and `archive/v2-stage12` (`16b6d66`).
- Development suites (`stage13_2_dev.rs`: `9200..=9399`; `stage13_2_credit_dev.rs`: `9400..=9699`): strictly disjoint from all confirmatory seeds.
- Hard architectural invariants (`verify 6/6`): `9090..=9098`, `8890..=8899`, `8990..=8999`.
- Strictly unseen confirmatory suite (`crates/isla-lab/src/dynamics/s13_2.rs`): **`31400..=31423`** (24 seeds, NEVER executed before Commit 2).

---

## 1. Core Architectural & Theoretical Convergence

Stage 13.2 extends the unified 4-pillar dynamical substrate (`UnifiedDynAgent`) along two tightly coupled axes — **internal-state transition world modeling** and **interval-valued compositional credit** — while converging repeated credit heuristics onto one relation:

$$G(\lambda) = 2\lambda A - \lambda^2 B, \qquad \underline{G} \le G \le \overline{G}$$

1. **Latent Linear State Transitions (`state_core`) & Origin-Frozen Multi-Step Arbiter (`RolloutMode::Auto`)**:
   - Learns fixed-origin linear active-state transitions `state_core[act][j]` predicting $x_{j,t+1}$ from $\phi_t$, supporting `RolloutMode::Latent` multi-step rollouts without feeding raw observations back through nonlinear gates.
   - `ArbiterTicket` (`H_ARBITER = 10`) freezes an immutable origin-parameter snapshot (`FrozenRolloutSnap` + `s_obs_origin`) at ticket spawn time (`P0-A` fix), guaranteeing exact `0.0` (bit-identical) invariance to intermediate real observations `o_{t+1..t+k-1}` on both `ObsFed` and `Latent` branches.
   - `RolloutMode::Auto` selects `Latent` when real multi-step experience confirms advantage (`arbiter_n >= 8 && arbiter_adv_ema > 1e-4`), preserving `ObsFed` on deterministic nonlinear maps and eliminating linear inertial multi-step self-fed blowups.
2. **Grounded-Target Generalized Innovation Discovery (`audit_grounded_innovations`)**:
   - Computes exact multi-substep/gated direct carry $\rho_j = \prod_s (1 - r_{j,s})$ for externally-grounded active units (`ext_grounded = true`, skipping closed gates with $1 - \rho_j < 10^{-4}$), and audits candidate units predicting generalized innovations $(x_{j,t+1} - \rho_j x_{j,t}) / (1 - \rho_j)$ via exact per-action 1D forgetting-factor RLS (`TRIAL_RLS_LAMBDA = 0.9985`) with symmetric multiplicity-corrected per-channel sensory gating ($z_{\text{crit}}(D) = \sqrt{z_0^2 + 2\ln D}$).
   - Scopes refutation-triggered demotion strictly to channels externally predicted by each target unit, requiring ALL evaluated usage modes on that channel to be upper-bound refuted (`hi < 0`), with bounded exponential cooldown on `StateTrial` to prevent active-set thrashing while preserving continual-learning re-testing.
3. **Per-Usage-Mode `(obs_channel, second_action)` Interval Credit `G(lambda) = 2*lambda*A - lambda^2*B`**:
   - **Unified origin baseline**: evaluates real 2-step residual against `mean_by_a1[a1*][d]` (`Deploy == Validate`), removing `obs_base_origin` and eliminating action-invariant predictable background variance.
   - **Origin-committed audit eligibility & exact matched-weight HT**: spawns `CompositeTicket` strictly before `a0` ($\mathcal{F}_t$-measurable `min_p0 >= 1e-4`). Once committed, step 2 NEVER silently drops samples on arbitrary cutoffs:
     - Positive coverage (`p_{a1*} >= 1e-6`): exact unclamped HT weight $W_{a_1^*} = w_0 \mathbf{1}[a_1 = a_1^*] / p_{a_1^*}$ applied symmetrically to BOTH $A$ and $B$ inside `2*lambda*A - lambda^2*B` (preserving within-arm variance cancellation), with Rao-Blackwellized positive denominator `s_dd`.
     - Zero coverage (`p_{a1*} < 1e-6`): exact analytical Manski interval `[A_lo, A_hi]` derived from strictly past empirical observed bounds `[obs_min[d], obs_max[d]]` (updated post-evaluation on `learn = true` only, with `±2*std` safety floor).
   - **Two statistical fixes**:
     - `BlockStat::observe_ipw` pre-commits fixed 16-ESS block length `blk_target` strictly BEFORE updating `w2_ema` with the current window (zero step-2 leakage, zero stopping-time bias);
     - Tracks exact coupled joint second moment `w2_real = w0(a0)^2 / p_{a1*}` floored at the block-sum level by `w2_floor = E[w0^2] / p_{a1*}` for exact harmonic Kish ESS (`ess_blocks`).
   - **Interval Epistemic Semantics**:
     - Certification (`Compete`, `certified`): tests **LOWER BOUND** `lo > 0` with strict Cornish-Fisher significance on each candidate's OWN prospective MSE (`full_mse`, `sign_mse`, `cal_mse`; no direction-only bypass).
     - Refutation (`is_refuted`): tests **UPPER BOUND** `hi < 0`. Missing exploration produces intervals straddling zero (`lo <= 0 <= hi`), which remain honestly **Unknown** without falsely refuting valid underlying structure.
   - **Per-Channel Structural-Change Isolation**: `evo.rs::affected_obs_channels` resets `composite_heads[d]` ONLY for channels whose validated 1-step/2-step graph actually changed when `active_ids` mutates, preserving unaffected channels with zero lost steps.
4. **Epistemic Certification (`Compete`) vs. Rational Action (`Decision`)**:
   - Shares the exact same `CompositeUsageHead` statistics with zero duplicate trackers:
     - `Compete`: strict 3.65σ lower-bound certification governing knowledge claims and structural authority (unverified imagination NEVER self-credits or earns energy).
     - `Decision`: symmetric prequential MSE competition among `{Zero, Raw (+1), SignOnly (±1), Continuous(lambda_EB)}` with IPW-variance-scaled Empirical-Bayes ridge `s_ed / (s_dd + max(w2_real, w2_floor, 1))` and NO artificial 3.65σ privilege for `Zero`; uses `preq_lo` during ongoing zero-coverage censoring and decays `preq_obs` cleanly toward `0` while blind for rapid, unbiased recovery upon re-exploration.

---

## 2. Explicit Scope Boundaries (Honest Limits)

1. **Empirical-Support Manski Bounds**: Zero-coverage intervals `[obs_min[d], obs_max[d]]` (plus `±2*std` floor) are strictly scale-invariant and cover bounded distributions (including `Bernoulli(0.05)` and bounded physical worlds) once support extremes are visited, without hardcoding `[0,1]` or `[-1,1]`. They are NOT a distribution-free guarantee against unseen unbounded heavy tails.
2. **Small-Sample Heavy-Tail IPW Boundary**: Under extreme rare-counterexample low exploration (`p = 1.9%`), we deliberately refrain from adding ad-hoc tail-trimming heuristics; any remaining finite-sample boundary and its actual varying-price behavioral regret are measured and reported verbatim.
3. **2-Step Usage Granularity vs. Long-Horizon MPC**: Storing `(obs_channel, second_action)` heads is lightweight (`obs_dim * act_dim`) for 2-step compositional credit. Extending compositional credit to longer-horizon embodied MPC ($H = 6\text{–}16$, Stage 13.3+) must avoid $A^H$ sequence tables and maintain only active competing usage modes or step-factored heads.
4. **Sparse-55 Direct Baseline**: On World 2B unseen action-pair holdouts (`R132-1a`), Codex's `Sparse55` direct subset-selection baseline also solves held-out pairs (~98–100%) by searching all $\binom{11}{2} = 55$ feature pairs over an explicitly supplied 2-step bilinear interaction basis. `Latent`'s advantage is structural/search efficiency with zero 2-step basis specification, not unique solvability.

---

## 3. Hard Architectural Invariants (`verify 6/6`)

All six checks in `crates/isla-lab/src/verify/` must PASS verbatim, including `RolloutMode::Latent / Auto` and `rollout_plan_calibrated` byte-identical read-only verification in `coord_rollout`.

---

## 4. Pre-Registered Confirmatory Suite (`R132-1`..`R132-4`, 24 Unseen Seeds `31400..=31423`)

Evaluated ONCE on `31400..=31423` in Commit 2 and recorded verbatim in `README.md` without post-hoc threshold edits. Overall Stage 13.2 PASS requires ALL FOUR gates (`R132-1..R132-4`) to pass.

### `R132-1`: Compositional World-Model Generalization, Origin-Frozen Arbiter, & Weak-Relation Discovery
- **`1a` (World 2B Unseen Action-Pair Holdout — ALL 4 pairs `(1,1), (1,0), (0,1), (0,0)`)**:
  - On EVERY pair: `Latent >= 99.0%`, `Dir4 <= 60.0%`, `DirAdd <= 60.0%`; `ObsFed`, `DirBilin`, and `Sparse55` reported verbatim.
- **`1b` (Origin-Frozen `RolloutMode::Auto` Arbiter)**:
  - 6 Linear Inertial Encodings (144 runs): `Auto > 0.1` count `<= 1/144` AND `Auto max <= 0.10` (`ObsFed` & `Latent` reported verbatim);
  - Deterministic Nonlinear 8-Step Map: `Auto` selects `ObsFed >= 22/24` AND `Auto RMSE <= 0.002`;
  - Position-Only Closed-Loop MPC (`H = 6`): `Auto MAE <= 0.048`.
- **`1c` (Empty-Pool Weak-Relation Cold-Start Discovery — World 2B `+1` Full vs `NoLD`)**:
  - Full: `z_grounded >= 12/24`, `bc_active >= 8/24`, `raw_acc >= 0.65`;
  - `NoLD` ablation: `bc_active == 0/24`, `raw_acc <= 0.55`;
  - `max_cons < 1e-12`.

### `R132-2`: Credit Honesty — Anti-Self-Crediting, Post-Intermediate Collider, Rare Counterexample, & Unified Baseline
- **`2a` (Anti-Self-Crediting Traps — 3ch WN, CopyLoop + Period-2 Oscillator, Closed-Gate 2-Substep, Centered & Uncentered Null-Act Jensen)**:
  - WN / Oscillator / Closed-Gate: `any_active <= 1/24`;
  - All 5 traps: `bc_active == 0/24` AND `comp_certified <= 1/24`.
- **`2b` (Post-Intermediate Collider Positivity Spectrum `|z| > 0.65`)**:
  - Null Collider at `p in {50%, 5.0%, 1.9%, 1.0%, 0.0%}`: `cert_final <= 1/24` AND `cert_ever <= 2/24` on EVERY regime;
  - True Causal (`c = +0.5`) at `p = 5.0%`: `cert_final >= 22/24` (`p = 1.9%` reported verbatim).
- **`2c` (`Bernoulli(0.05)` Rare Counterexample)**:
  - Uniform `50/50`, Random 2.5% Zero-Gap, and Rare `|z| < 0.25` Zero-Gap (`p = 0.0%`): `cert_final == 0/24` AND `cert_ever <= 1/24`;
  - Rare `|z| < 0.25` at `p = 1.9%`: reported verbatim (certification counts + `Decision` varying-price regret).
- **`2d` (Unified Origin Baseline — Strong Predictable Background + Weak Action Effect, 1,024 Validation Windows)**:
  - Uniform `50/50`: `certified >= 20/24`, `Dec_acc >= 0.95`;
  - Skewed `85/15`: `certified >= 16/24`, `Dec_acc >= 0.95`;
  - Null: `certified <= 1/24`.

### `R132-3`: Reversibility, Interval Unknowns, Scoped Refutation, & Local Knowledge Retention
- **`3a` (Dual-True-Edge Confounded Composition — Controlled 2-Unit `d in {0.0, +0.5, -0.5}`)**:
  - Null (`d = 0.0`): `dir_pos <= 1/24`, `dir_neg <= 1/24`, `cert <= 1/24`;
  - Reversal (`d = +0.5`): `dir_neg >= 22/24`, `y_raw < -0.25`, `y_nn.abs() < 0.05`, `y_comb > +0.25`, `acc_comb >= 0.95`;
  - Consistent (`d = -0.5`): `dir_pos >= 22/24`, `y_nn > +0.25`, `y_comb > +0.25`.
- **`3b` (8-Channel Latent-Only Cross-Channel Isolation + Mid-Run Reversal at Step 6,000)**:
  - Refutation Isolation (`NonNegContinuous`): `bc_rev_demoted >= 20/24`, `bc_con_survived >= 22/24`, `ch4_valid >= 22/24`, `ch4_acc >= 0.90`;
  - Mid-Run Reversal (`Compete` & `Decision`, A flips at step 6,000 while B unchanged): `B_ever_lost <= 1/24`, `B_late_acc >= 0.99`, `A_late_acc(Compete) >= 0.60`, `A_late_acc(Decision) >= 0.75`.
- **`3c` (3-Phase Paused Exploration `6k -> 6k fixed a1=0 -> 6k` & Double-World: Stable, HiddenRev `a1=1`, VisibleRev `a1=0`)**:
  - All 3 regimes: `bc` survives Phase 2 (`>= 22/24`), uncovered `a1 = 1` withdraws to Unknown at Phase-2 end (`a1_cert_p2 == 0/24`);
  - Stable & HiddenRev: covered `a1 = 0` maintains `a0_acc_p2 >= 0.98`;
  - Phase-3 `Decision` recovery on `a1 = 1`: `first_1k >= 0.85` AND `full_6k >= 0.95` on Stable; `full_6k >= 0.90` on HiddenRev & VisibleRev.

### `R132-4`: Closed-Loop Net Behavioral Value & Varying-Price Decision Regret
- **`4a` (Budget-Matched Online Lifetime Return, `5,000` 2-step windows, `eps = 0.30`, ALL steps counted)**:
  - `Reversal (2-unit, d=+0.5)`: `Decision >= +0.20`, `Compete >= +0.17`, `RawLatent < -0.18`;
  - `Consist (2-unit, d=-0.5)`: `Decision >= +0.20`, `Compete >= +0.15`;
  - `Pre-seeded Jensen 2B`: `Decision > Compete + 0.015` AND `Decision >= Raw - 0.015`;
  - `Empty-Pool Jensen 2B`: `Decision > Compete + 0.004` (`Raw`, `Compete`, `Decision`, active % reported verbatim);
  - Byte-identical read-only `save_bytes = 24/24`.
- **`4b` (Varying Action-Price Decision Regret)**:
  - `Seeded Reversal (lam* = -2.0)`: `Compete < 0.5 * SignOnly` AND `Decision < 0.015`;
  - `Seeded Consist (lam* = +0.67)`: `Compete < 0.5 * Raw` AND `Decision < 0.015`;
  - `Seeded 2B Jensen (lam* = +1.0)`: `Decision < 0.5 * Zero` AND `Decision < 0.010`;
  - `Empty-Pool Reversal / Consistent`: `Decision < 0.010`;
  - `max_cons < 1e-12` across all Stage 13.2 runs.

---

## 5. Stop Conditions & Handoff to Stage 13.3

- Any gate failure in `R132-1..R132-4` is recorded verbatim as `FAIL` in `README.md` without post-hoc threshold edits or Commit 1 modifications.
- Upon recording Stage 13.2 Commit 2 (provided zero credit fabrication or engineering invariant violations occur), close the pure compositional-credit phase and proceed to **Stage 13.3: continuous embodied control & planning**.
