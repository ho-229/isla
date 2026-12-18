# ISLA v2 Stage 12.3 Specification (Pre-Registered & Frozen Before Confirmatory Runs)

## 1. Research Question & Scope (P0–P3: Second-Order Conditional Validity Without Fixed Chain Templates)

Independent audit of Stage 12.2 (`8b889af` / `e96bf71`, `5/5 PASS`) established four concrete priorities:
1. **P0 (Active-Set Consistency Bug)**: in Stage 12.2's `sync_active_core`, an early return when `new_ids == self.model.active_ids` skipped zeroing `u.c` on newly qualified units exceeding `max_active_units`, allowing `active_unit_count` to exceed the cap even though `LinRls` only read `active_ids`.
2. **P1 (Discovering When Another Signal Is Valid)**: Stage 12.2's first-order residual nomination (`S^{(1)}`) could only score signals correlated directly with immediate reward residuals `err_r`, leaving 3-hop zero-marginal regulatory chains (`E3b`: `z_t = a_t b_t` predicts whether `y_{t+1}` is trustworthy) at only `5/24` on 3 channels and near chance on 5 shuffled channels with identical distractors.
3. **P2 (Template-Free Single-Unit Composition Under Bounded Compute)**: rather than injecting a pre-specified 3-unit chain shape (`product -> lag -> gated write`), can local time-alignment on `substep_states[1]` allow the learner to invent the topology **one ordinary unit at a time** — unifying multiplicative composition (`abcd`, `E2`) and one-sided gated plasticity (`E3a`, `E3b`, reversed-polarity `E3b`) under one rule, with strict equal-compute controls and zero negative transfer?
4. **P3 (Cumulative Online Behavioral Return & Clean Attribution)**: evaluate live closed-loop cumulative online return from tick `0` (including all exploration and adaptation errors, not only frozen final accuracy), and remove RNG-consumption coupling in `Food+Check` while separating multi-timescale leaky memory lift from active checking.

Stage 12.3 keeps the **exact same single bounded gated bilinear unit equation**, **exact same strictly linear readout (ZERO `Prod(a, b)`)**, **exact same `Propose != Validate` prospective boundary**, and **zero separate metacognition module**.

## 2. Minimal Core Changes (`crates/isla-core/src/dynamics/{unified.rs,unified_nom.rs}`)

1. **P0 Active-Set Cap Fix & Hard Invariant**:
   - `sync_active_core` clears `u.c = 0.0` on all units outside `new_ids` **before** checking `if new_ids == self.model.active_ids { return; }`.
   - Added `UnifiedDynAgent::active_set_consistent(&self) -> bool`, asserting `active_ids.len() <= max_active_units` and `{u.id | u.c > 0.0} == active_ids`.
2. **Cornish-Fisher Finite-`df` Student-t Calibration (`BlockStat`)**:
   - Activation threshold uses the exact 1st-order Cornish-Fisher finite-`df` critical value $t_{\text{crit}}(\nu) = z \left(1 + \frac{z^2 + 1}{4 \nu}\right)$ with $z = 3.65$ and $\nu = \max(1, n_{\text{eff}} - 1)$ (`~5.69` at `eval_n = 8` eliminating small-`df` 32-tick white-noise blips, converging to `~4.22` at maturity `n_eff = 24`).
3. **Acyclic Template-Free Second-Order Conditional-Validity Nomination (`unified_nom.rs`)**:
   - Local experience ring buffer widened to `HIST_LEN = 256` frames.
   - For any candidate or living source $i$ evaluated on `substep_states[1]` (the exact state downstream units read on substep 2) and target $j$ with signed agreement $m_{j}(t) = x_{j,t}\, e_{r,t}$, compute scale-invariant action-conditioned second-order score at $\Delta \in \{0, 1\}$:
     $$\chi^2(i, j, \Delta) = \sum_a n_a \frac{\operatorname{Cov}^2\!\left(x_{i,t},\, m_{j,t+\Delta} \mid a\right)}{(\operatorname{Var}(x_{i,t} \mid a) + 10^{-4})(\operatorname{Var}(m_{j,t+\Delta} \mid a) + 0.02)}.$$
   - **Mode A** (mutant scoring): scores all `nomination_candidates` on first-order $\chi^2_1$ and up to `4` non-constant candidates on Bonferroni-adjusted second-order $\chi^2_2$ against raw observation targets.
   - **Mode B** (every 3rd mutation, bounded round-robin slice of up to `6` living units + raw observations against raw observations + `2` living unit targets): if the strongest novel pair `(i, j, Δ)` clears Bonferroni-adjusted $\chi^2 - 2\ln(N_{\text{tests}}) \ge 8.0$, proposes **at most ONE ordinary single unit** at `c = 0.0`:
     - If `Δ == 1`: single 1-step delay copy `(i, +1, +1, 1.0)` (bringing it to `Δ == 0` on `substep_states[1]`);
     - If `Δ == 0` and opposite-sign ($\mu_+ \mu_- < 0$): single multiplicative unit `(i, j, +1, 1.0)`;
     - If `Δ == 0` and one-sided validity: single gated unit `(j, +1, ±i, 1.0)` matching the valid polarity (`+i` if $|\mu_+| \ge |\mu_-|$, else `-i`).
   - Every nominated unit enters at `c = 0.0` with zero `BlockStat` and zero `w_trial` (`Propose != Validate` strictly preserved; zero eviction immunity).
   - Added `enable_second_order_nomination: bool` (default `true`), `shuffle_second_order_time: bool` (default `false`, equal-compute time-alignment ablation), and `UnifiedDynStats::nomination_ops_total: u64`.

## 3. Seed Disjointness & Freeze Boundary

- **Dev probes (`stage12_3_dev.rs`)**: **`8400..=8489`**.
- **`verify` Check #22 (`stage12_3_second_order`)**: **`8490..=8499`**.
- **Confirmatory suite (`stage12_3`, `crates/isla-lab/src/dynamics/s12_3.rs`)**: 24 strictly unseen seeds **`30600..=30623`** (disjoint from all prior dev and confirmatory ranges).
- **Freeze boundary**: `crates/isla-core/src/dynamics/`, `crates/isla-core/tests/stage12_3_dev.rs`, `crates/isla-lab/src/verify/`, and `docs/SPEC-STAGE12.3.md` are frozen in Commit 1 before implementing or running `stage12_3`. All prior frozen cores and specs (`dynamics/mod.rs` `DynAgent`, `relation/`, `docs/SPEC.md` through `docs/SPEC-STAGE12.2.md`, `docs/BEHAVIOR-PROBE.md`, branch `v1` at `73249d7`) remain unchanged.

## 4. Confirmatory Benchmarks & Pass Criteria (`30600..=30623`)

All multi-arm experiments use strictly separated per-seed `env_rng`, `policy_rng`, and `eval_rng` streams.

1. **`verify` Check #22 (`stage12_3_second_order`)**:
   - P0 active-set cap stress (`max_active_units = 2` on 3-signal additive world, `active_set_consistent()` every tick), template-free `S^{(2)}` triple contract (read-only / frozen `model_bytes()` / checkpoint parity / `nomination_ops_total > 0`), and 5-channel full-trajectory white-noise silence (`max_c_seen == 0.0`).
   - **Pass**: `PASS` (all 22 verify checks pass).
2. **`D123-1` (P1 + P2: Template-Free 5-Channel Shuffled `E3b` With 2 Identical Distractors & Equal-Compute Ablations, `24,000` train / `4,000` frozen eval)**:
   - Empty pool, 5 shuffled inputs `[a, b, d1, d2, y]` (random channel + action permutations per seed), zero chain template, zero `Prod` in readout.
   - 4 paired arms: **Default** (`S^{(2)}` ON, `nom_cands = 16`), **Shuf-Time** (`shuffle_second_order_time = true`, `nom_cands = 16`, equal-compute control), **S1-Def** (`S^{(2)}` OFF, `nom_cands = 16`), and **S1-High** (`S^{(2)}` OFF, `nom_cands = 96`).
   - **Gate**:
     - Default `mean_acc >= 0.72` AND `>= 14/24` seeds with `acc >= 0.75`;
     - Default beats **Shuf-Time** by `>= +0.15`, beats **S1-Def** by `>= +0.18`, and beats **S1-High** by `>= +0.18` mean accuracy;
     - Equal-compute ratio `0.85 <= mean_ops(Shuf-Time) / mean_ops(Default) <= 1.15`;
     - `active_set_consistent() == true`, `dangling_ref_count() == 0` at every step, and 3-term conservation `< 1e-10` on `24/24` across all 4 arms.
3. **`D123-2` (Autonomous Polarity Discovery & Gate Causality on Reversed-Polarity 5-Channel `E3b`, `24,000` train / `4,000` frozen eval)**:
   - Reversed polarity (`y_{t+1} = truth` iff `a_t b_t == -1`), 5 shuffled channels + action permutation per seed, empty pool.
   - 3 paired arms: **Default** vs **Shuf-Time** vs **Matched-Write-Rate Shuffled Gate** (applied during frozen eval to all active gated units of the learned Default model).
   - **Gate**:
     - Default `mean_acc >= 0.72` AND `>= 14/24` seeds with `acc >= 0.75`;
     - Default beats BOTH **Shuf-Time** AND **Shuf-Gate** by `>= +0.15` mean accuracy;
     - `active_set_consistent()`, `dangling_ref_count == 0`, conservation `< 1e-10` on `24/24`.
4. **`D123-3` (P3: Closed-Loop Cumulative Online Behavioral Return From Tick 0 — Including Exploration & Adaptation Cost, `eps = 0.15`, `24,000` steps)**:
   - 5-channel shuffled `E3b` under live `eps = 0.15` online exploitation; measures exact cumulative online return averaged over all `24,000` live steps plus final frozen accuracy (`4,000` steps).
   - 3 paired arms: **Default** vs **Shuf-Time** vs **S1-Only**.
   - **Gate**:
     - Default mean cumulative online return `>= 0.68`, beats BOTH **Shuf-Time** AND **S1-Only** by `>= +0.08`, and beats **Shuf-Time** on `>= 16/24` seeds;
     - Default final frozen accuracy `>= 0.72`;
     - `active_set_consistent()`, `dangling_ref_count == 0`, conservation `< 1e-10` on `24/24` across all 3 arms.
5. **`D123-4` (Cross-Task Generalization & Zero Negative Transfer)**:
   - **`D123-4a` (Empty-Pool 4-Bit `abcd`, `24,000` train / `2,000` frozen eval)**: **Default** vs **Shuf-Res** vs **Trophic-OFF**.
     - **Gate**: Default `mean_acc >= 0.85`, `>= 16/24` solved (`>= 0.90`), `>= 18/24` zero-`c` trophically-fed parents, Default beats **Shuf-Res** by `>= +0.20` and beats **Trophic-OFF** by `>= +0.10`; `active_set_consistent()`, `dang0 == 24/24`, `cons_ok == 24/24`.
   - **`D123-4b` (Same-`UnitId` Dormant Re-Awakening, `enable_gating = false`)**: **Dormant-ON** vs **Dormant-OFF** (`16k P1 -> 6k noise -> 2k P3`, plus `p3_600` diagnostic).
     - **Gate**: Dormant-ON `p2_zero >= 22/24`, `same_id >= 15/24`, `same_id_ON >= same_id_OFF + 10`, `active_set_consistent()`, `dang0 == 24/24`, `cons_ok == 24/24`.
6. **`D123-5` (P0 Stress + Full-Trajectory 5-Channel White-Noise Silence + RNG-Aligned `Food+Check` Attribution)**:
   - **`D123-5a` (Full-Trajectory 5-Channel White-Noise Silence, `6,000` steps, `obs_dim = 5, act_dim = 3`)**:
     - **Gate**: `>= 22/24` seeds satisfy `max_c_seen == 0.0 && active_steps_total == 0 && ext_injected_total <= 1e-9`; `active_set_consistent()`, `dang0 == 24/24`, `cons_ok == 24/24`.
   - **`D123-5b` (P0 Active-Set Cap Stress across 24 Seeds, `max_active_units = 2` on 3-signal additive world, `4,000` steps)**:
     - **Gate**: `24/24` seeds maintain `active_set_consistent() == true` and `active_unit_count <= 2` on every step, saturate `active_unit_count == 2`, `dang0 == 24/24`, `cons_ok == 24/24`.
   - **`D123-5c` (Diagnostic non-gating — Strictly RNG-Aligned `Food+Check` Attribution)**:
     - Consumes identical external RNG draws regardless of `Check`, separating `default` (`chk_rate`), `forced_no_check`, and `fixed_alpha_one` cleanly.

## 5. Historical Frozen Files Unchanged

All prior frozen specs and cores — including `docs/SPEC.md` through `docs/SPEC-STAGE12.2.md`, `docs/BEHAVIOR-PROBE.md`, `crates/isla-core/src/dynamics/mod.rs` (`DynAgent` default behavior), `crates/isla-core/src/relation/`, `crates/isla-core/src/{gate,expr,learner,control,abstractor,state,tests,value_probe}.rs`, `crates/isla-core/src/transducer/`, `crates/isla-lab/src/blind.rs`, and branch `v1` (`73249d7`) — remain unchanged.
