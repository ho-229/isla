# ISLA v2 Stage 12.4 Specification (Pre-Registered & Frozen Before Confirmatory Runs)

## 1. Research Question & Scope (Unified Selection Pressure, Deployable Replacement, & Mastery Maintenance)

Independent audit of Stage 12.3 (`cae43a0` / `981a617`, `5/5 PASS`) surfaced two structural limitations in the selection dynamics of `UnifiedDynAgent`, plus one input-symmetry flaw in `unified_nom.rs`:

1. **Input-Order Bias Above 6 Channels**: in Stage 12.3's `unified_nom.rs`, Mode B sliced raw observations with `.min(6)`, systematically starving `obs[6..]` on 7+ channel worlds.
2. **Prediction Value vs. Action Value Under Finite Execution Capacity**: Stage 12.3 admitted units into the active execution core (`max_active_units`) solely by squared-error reduction $G^{\text{pred}}$. When a strong action-independent background law $B$ competes with a weaker action-relevant law $D$ under tight execution capacity (`max_active_units = 1`), $B$ monopolizes the execution slot even though $B$ has zero behavioral effect, leaving control at chance (`50%`). Conversely, simply discarding $B$ loses predictive knowledge that can later become action-relevant or serve as a building block for composite laws ($B \cdot D$).
3. **Mastery Starvation & Superstition Boundary**: because Stage 12.3 injected energy solely from residual squared-error reduction $L_{\text{base}} - L_{\text{full}}$, once an active structure reached mastery under low or zero exploration ($\varepsilon \in \{5\%, 0\%\}$), reward became nearly constant (`0.65`), driving $L_{\text{base}} \to 0$ and starving the very structure causing mastery. Yet blindly freezing decay under zero error cannot distinguish mastery from a constant-reward paradise unless counterfactually probed ($\varepsilon > 0$) or refuted by prediction error.

Stage 12.4 addresses all three **within the single unified dynamical population** — keeping the **exact same single bounded gated bilinear unit equation**, **exact same strictly linear readout (`LinRls`, ZERO `Prod(a, b)`)**, **exact same `Propose != Validate` prospective boundary**, **exact same `S^{(2)}` rule set**, and **zero separate `PredictionBank` or metacognition module**.

## 2. Minimal Core Changes (`crates/isla-core/src/dynamics/{unified.rs,unified_nom.rs}`)

1. **7+ Channel Round-Robin Fairness (`unified_nom.rs`)**:
   - Added persistent `obs_cursor: usize` to `UnifiedModel` (covered by `save_bytes`/`load_bytes` and `model_bytes()`), rotating the bounded 6-channel raw-observation window across all `obs_dim` channels on every Mode B second-order nomination cycle.
2. **Exact Propensity-Corrected IPW Behavioral Action-Value Estimation (`unified.rs`)**:
   - Added `UnifiedDynAgent::step_transition_with_prob(act, exec_prob, reward, next_obs, terminal, learn)` (`step_transition` delegates with `exec_prob = None`, preserving 100% backward compatibility with Stages 12.2–12.3).
   - Valid symmetric propensity coverage window: $\mu_t \in [0.02, 0.98]$ with `act_dim >= 2`; outside this window, IPW returns `Unknown` (no update to `act_stat` or `swap_stat`).
   - Strictly realized reward $R_t - b_{\text{state}}$ (where $b_{\text{state}} = \frac{1}{|A|}\sum_a \hat R(x_t, a)$ is the pre-execution state baseline; ZERO imagined $\gamma V_{\text{next}}$ in behavioral validation):
     $$g_{i,t}^{\text{act}} = \frac{\pi_{\text{with}}(a_t \mid x_t) - \pi_{\text{without}}(a_t \mid x_t)}{\mu_t(a_t \mid h_t)}\,(R_t - b_{\text{state}}).$$
   - Eliminates state-dependent propensity confounding (exact zero expectation on Harvest/Famine) and is invariant in expectation across all $\varepsilon > 0$ within $[0.02, 0.98]$.
3. **`deploy == validate` Deployable Replacement (`M - j + i` vs. `M`)**:
   - When `active_ids.len() >= max_active_units` under IPW mode, inactive candidates do **not** enter via raw `G^pred` or additive `M + i` evaluation. Instead, each inactive unit evaluates deployable replacement `M - j + i` against the weakest non-fixed incumbent $j$ using standalone leave-$j$-out linear weights `w_swap` (trained strictly post-evaluation on $R_t - \hat R_{M \setminus \{j\}}$) and blocked Cornish-Fisher validation (`swap_stat`).
   - Upon validated replacement (`swaps_total += 1`) or free-slot join, `LinRls::rebuild_preserving` warm-starts the entering unit's weight in `r_core` directly from the validated `w_swap` (or `w_trial`) weights, matching deployment to validation.
   - Rejects synergistic traps where $M \cup \{i\}$ helps but $M \setminus \{j\} \cup \{i\}$ is worse (60%/40% trap).
4. **Unified Conserved 3-Channel Energy Economy & Evidence-Gated Maintenance**:
   - Single energy ledger (`3-term conservation < 1e-10`, zero-dangling atomic cone GC) fed by three bounded, non-overlapping external channels:
     1. Active predictive surplus `ext_surplus_ema` (deadzone-gated, capped at organism level);
     2. Active IPW behavioral surplus `0.25 * (ext_act_surplus_ema - dz)_+` (scaled at organism level, invariant to $\varepsilon > 0$);
     3. Validated inactive predictive survival (`enable_predictive_survival = true`, default): inactive units (`c == 0`) that pass Cornish-Fisher `G^pred` receive bounded predictive survival energy capped at `0.25 * (l_full_ema - dz)_+`, keeping them alive at `c = 0` inside the single population and feeding their upstream parents via conserved trophic credit (`trophic_share`).
   - **Evidence-Gated Maintenance**: under deterministic zero-counterfactual mastery silence (`exec_prob > 0.98 && l_full <= 0.01`), blind metabolic decay/maintenance is paused on proven units (`u.proven && harm == 0.0`) while actively contributing (`|w_r x_c| > 0.02 || |w_u x_c| > 0.02`). Any prediction-error spike (`l_full > 0.01`) immediately lifts the pause and allows refutation/revocation; any counterfactual probing ($\varepsilon > 0$, $\mu \le 0.98$) activates IPW so constant-reward superstitions decay to zero energy.
   - Added config flags `enable_action_value: bool` (default `true`) and `enable_predictive_survival: bool` (default `true`), plus read-only diagnostics `UnifiedDynStats::{ext_act_surplus_ema, swaps_total}` and `UnifiedUnitInfo::{act_gain_mean, pred_gain_mean}`.

## 3. Seed Disjointness & Freeze Boundary

- **Dev probes (`crates/isla-core/tests/stage12_4_dev.rs`)**: **`8500..=8589`**.
- **`verify` Check #23 (`stage12_4_selection_pressure`)**: **`8590..=8599`**.
- **Confirmatory suite (`stage12_4`, `crates/isla-lab/src/dynamics/s12_4.rs`)**: 24 strictly unseen seeds **`30700..=30723`** (disjoint from all prior dev and confirmatory ranges).
- **Freeze boundary**: `crates/isla-core/src/dynamics/`, `crates/isla-core/tests/stage12_4_dev.rs`, `crates/isla-lab/src/verify/`, and `docs/SPEC-STAGE12.4.md` are frozen in Commit 1 before implementing or running `stage12_4`. All prior frozen cores and specs (`dynamics/mod.rs`, `relation/`, `docs/SPEC.md` through `docs/SPEC-STAGE12.3.md`, `docs/BEHAVIOR-PROBE.md`, branch `v1` at `73249d7`) remain unchanged.

## 4. Confirmatory Benchmarks & Pass Criteria (`30700..=30723`)

All multi-arm experiments use strictly separated per-seed `env_rng`, `policy_rng`, and `eval_rng` streams.

1. **`verify` Check #23 (`stage12_4_selection_pressure`)**:
   - Harvest/Famine IPW zero bias (`|act_gain| < 0.05 && swaps == 0`), 60%/40% deployable replacement trap (`j` kept, `i` rejected), 7-channel + IPW triple contract (read-only `&self`, frozen `model_bytes()`, byte-exact checkpoint continuation across `act_stat`/`swap_stat`/`w_swap`/`obs_cursor`), and full-trajectory 5-channel IPW white-noise silence (`max_c_seen == 0.0 && swaps_total == 0`).
   - **Pass**: `PASS` (all 23 verify checks pass).
2. **`D124-1` (Selection-Pressure Conflict Under Slot Scarcity & Exact Mathematical Counterexamples)**:
   - **`D124-1a` (Background $B$ vs. Action $D$ Under `cap = 1`, `b = 0.30, d = 0.15`, `24,000` train / `4,000` frozen eval)**:
     - World: 4 shuffled input channels (`[x0, x1, x2, x3]`) + action permutation per seed; $r_t = 0.5 + 0.30\, x_0 x_1 + 0.15\, a_t\, x_2 x_3$ (`a_t ∈ {-1, +1}`).
     - Paired arms: **`act_val_ON`** (`enable_action_value = true`) vs. **`act_val_OFF`** (`enable_action_value = false`).
     - **Gate**:
       - `act_val_ON` `mean_acc >= 0.90`, `>= 20/24` solved (`acc >= 0.95`), `>= 18/24` retain a living inactive `B` unit (`c == 0.0`, `|corr(u, B)| >= 0.90`), and `act_val_ON` beats `act_val_OFF` by `>= +0.35` mean accuracy;
       - `active_set_consistent()`, `dangling_ref_count == 0`, conservation `< 1e-10` on `24/24` across both arms.
   - **`D124-1b` (Counterexample Controls across 24 Seeds)**:
     - **Harvest/Famine IPW Control** (`10,000` steps, `cap = 1`, zero action effect, `P(a=0 | Harvest)=0.9`, `P(a=0 | Famine)=0.1`): `0/24` false swaps AND `max_seed |act_gain_mean| < 0.05`.
     - **60%/40% Replacement Trap** (`12,000` steps, `cap = 1`, non-fixed `j` vs. `i`): `0/24` bad swaps (`i` never replaces `j`) AND `mean_acc >= 0.58`.
     - `active_set_consistent()` and conservation `< 1e-10` on `24/24`.
3. **`D124-2` (Value Reversal Under `cap = 1` & Same-`UnitId` Reuse of Never-Active Predictive Knowledge)**:
   - World: 4 shuffled input channels + action permutation per seed, `max_active_units = 1`.
   - Phase 1 (`20,000` steps): $r_t = 0.5 + 0.15\, B + 0.30\, a_t\, D$ ($D$ takes the sole execution slot while $B$ stays at `c = 0.0`). Record living inactive Phase-1 `B` unit IDs (`c == 0.0`, `|corr(u, B)| >= 0.90`).
   - Phase 2 (`4,000` steps): $r_t = 0.5 + 0.30\, D + 0.15\, a_t\, B$ (also record diagnostic `p2_1200` frozen accuracy after `1,200` Phase-2 steps).
   - Paired arms: **`pred_surv_ON`** (`enable_predictive_survival = true`) vs. **`pred_surv_OFF`** (`enable_predictive_survival = false`).
   - **Gate**:
     - `pred_surv_ON`: `p1_mean_acc >= 0.95`, `p2_mean_acc >= 0.90`, `B_alive_p1 >= 20/24`, `same_B_id >= 14/24` (a Phase-1 inactive `B` unit itself attains `c > 0` and achieves `p2_acc >= 0.95`), AND `same_B_id_ON >= same_B_id_OFF + 6`;
     - `active_set_consistent()`, `dangling_ref_count == 0`, conservation `< 1e-10` on `24/24` across both arms.
4. **`D124-3` (Delayed Value Under `cap = 1`: Zero-Authority Predictive Unit Becoming Parent of Future Action Structure)**:
   - World: 4 shuffled input channels + action permutation per seed, `max_active_units = 1`.
   - Phase 1 (`20,000` steps): $r_t = 0.5 + 0.15\, B + 0.30\, a_t\, D$. Record living inactive Phase-1 `B` unit IDs (`c == 0.0`, `|corr(u, B)| >= 0.90`).
   - Phase 2 (`3,000` steps): $r_t = 0.5 + 0.15\, a_t\, (B \cdot D)$.
   - Paired arms: **`pred_surv_ON`** vs. **`pred_surv_OFF`**.
   - **Gate**:
     - `pred_surv_ON`: `mean_acc >= 0.88`, `solved >= 18/24` (`acc >= 0.90`), `reused_p1_B >= 14/24` (active unit solving Phase 2 directly cites a Phase-1 inactive `B` unit as parent), AND `pred_surv_ON` beats `pred_surv_OFF` by `>= +0.06` mean accuracy and `reused_p1_B_ON >= reused_p1_B_OFF + 6`;
     - `active_set_consistent()`, `dangling_ref_count == 0`, conservation `< 1e-10` on `24/24` across both arms.
5. **`D124-4` (Mastery Maintenance, Error Refutation, & Superstition Boundary — Both Sides of the Coin)**:
   - **`D124-4a` (Mastery Across `eps = 15% / 5% / 0%`, `2,000` warmup at `eps = 0.50` + `18,000` steps at target `eps`, `r = 0.5 + 0.15 a D`)**:
     - Paired arms: **`act_val_ON`** vs. **`act_val_OFF`**.
     - **Gate**: `act_val_ON` has `0/24` starved (`energy > 0.01` and frozen `acc >= 0.98`) at ALL THREE `eps` levels (`15%`, `5%`, `0%`), whereas `act_val_OFF` starves (`energy <= 0.01`) on `>= 20/24` at `eps = 0%`; conservation `< 1e-10` on `24/24`.
   - **`D124-4b` (Error Refutation & Constant-Paradise Superstition Boundary)**:
     - **Non-fixed `D` world flip at `eps = 0%`** (`2,500` warmup -> `2,000` mastery -> `3,500` inverted law): revokes (`c == 0`) on `>= 20/24` seeds (also log diagnostic `eps = 0%` self-recovery count).
     - **Fixed `D` world flip at `eps = 5%`**: recovers inverted law (`acc >= 0.95`) on `>= 22/24` seeds.
     - **Constant Paradise at `eps = 5%`** (`2,000` warmup -> `10,000` steps of constant `r = 0.65` independent of action): energy decays (`energy <= 0.05`) on `>= 22/24` seeds.
     - Conservation `< 1e-10` on `24/24`.
6. **`D124-5` (7-Channel `obs_cursor` Input Symmetry & Full-Trajectory 5-Channel IPW White-Noise Silence)**:
   - **`D124-5a` (7-Channel `E3b` Input-Order Symmetry, `y@ch5` vs. `y@ch6`, live `eps = 0.15`, `24,000` steps, IPW enabled)**:
     - **Gate**: BOTH `y@ch5` and `y@ch6` achieve mean cumulative online return `>= 0.68`, AND `|mean(ch5) - mean(ch6)| <= 0.05`; `active_set_consistent()`, `dangling_ref_count == 0`, conservation `< 1e-10` on `24/24`.
   - **`D124-5b` (Full-Trajectory 5-Channel IPW White-Noise Silence, `obs_dim = 5, act_dim = 3, eps = 0.20`, `6,000` steps)**:
     - **Gate**: `>= 22/24` seeds satisfy `max_c_seen == 0.0 && active_steps_total == 0 && swaps_total == 0 && ext_injected_total <= 1e-9`; `active_set_consistent()`, `dangling_ref_count == 0`, conservation `< 1e-10` on `24/24`.

## 5. Historical Frozen Files Unchanged

All prior frozen specs and cores — including `docs/SPEC.md` through `docs/SPEC-STAGE12.3.md`, `docs/BEHAVIOR-PROBE.md`, `crates/isla-core/src/dynamics/mod.rs` (`DynAgent` default behavior), `crates/isla-core/src/relation/`, `crates/isla-core/src/{gate,expr,learner,control,abstractor,state,tests,value_probe}.rs`, `crates/isla-core/src/transducer/`, `crates/isla-lab/src/blind.rs`, and branch `v1` (`73249d7`) — remain unchanged.
