# ISLA v2 Dynamics (Single-Equation Dynamical Substrate & Credit Self-Calibration)

ISLA v2 Dynamics is a backpropagation-free online learning prototype investigating how far a **single bounded gated bilinear unit equation** ($x_i^{t+1} = \mathrm{clamp}(x_i^t + \mathrm{clamp}(\alpha_i g_i^t, 0, 1)(x_j^t x_k^t - x_i^t), -1, 1)$) with local online readouts, conserved energy/trophic credit, experience-shaped plasticity, and contemporaneous takeover verification can go without hardcoding domain-specific cognitive slots.

> **Archive Note**:
> - **ISLA v1** (`RelGraph`, `VisualFrontend`, `SymbolCortex`, embodied Pong/Sandbox demos) is preserved verbatim on branch `v1` (`73249d7`).
> - **ISLA v2 Stage 1–12.1 Symbolic / Relational / Early `DynAgent` Archive** (including all Stage 1–11.2 symbolic/AST/state-machine/transducer/`relation/` code, Stage 12.0–12.1 `DynAgent`, `behavior`/`blind`/`probes`, all frozen `SPEC` documents, and verbatim historical PASS/FAIL records) is preserved verbatim on branch `archive/v2-symbolic` (`496e244`).
>
> **Authorship Disclosure**: The Rust codebase, tests, and technical specifications in this repository were primarily authored by Large Language Models (LLMs) under human direction covering research goals, architectural boundaries, and experimental design.

## Workspace Layout

- **`crates/isla-core`** (~5,170 lines of unified dynamics; only `serde` + `serde_json` dependencies):
  - `src/dynamics/mod.rs`: anonymous signed ports (`Src`, `SignedSrc`) and public re-exports.
  - `src/dynamics/unified.rs` (`1,990` L), `unified_stats.rs` (`917` L), `unified_nom.rs` (`584` L): `UnifiedDynAgent` (`K = 2` micro-ticks, strictly linear `LinRls`, `O(1)` blocked Welford & `TwoArmStat` Kish/Cornish-Fisher evidence, template-free 1st/2nd-order `Propose != Validate` nomination, Kahan conserved trophic energy flow, dormant retention, opt-in local readout/timescale meta-plasticity, and revocable capacity-paying retention hook `set_retained_roots`).
  - `src/dynamics/takeover.rs` (`1,299` L): `TakeoverController` (explicit `PolicyRole` attribution ledger, strictly contemporaneous randomized AB/BA paired trials & long-horizon probation, effective rewarded-step clock `fb_step`, non-escalating `Incomplete` exit, and explicit verification vs. normal cost accounting).
  - `src/dynamics/credit_cal.rs` (`303` L, incl. unit tests): `CreditCalibrator` (pure compositional reuse of two native `UnifiedDynAgent(act_dim = 1)` instances learning signed credit bias $\hat\epsilon$ and price-independent split-half unbiased gross Value of Verification $\hat v$ with strict `step_unaudited` `model_bytes()` immutability).
- **`crates/isla-lab`**:
  - CLI subcommands: `verify` (7 unified-dynamics hard architectural checks), `stage12_2` (`30500..=30523`), `stage12_3` (`30600..=30623`), `stage12_4` (`30700..=30723`), `stage12_5` (`30800..=30823`), `stage12_6` (`30900..=30923`), `stage12_7` (`31000..=31023`), `stage12_8` (`31100..=31123`), and `all`.

## Quick Run

```bash
RUSTFLAGS="-D warnings" cargo test --release --workspace --offline -j 2 -- --test-threads=1
RUSTFLAGS="-D warnings" cargo build --release --offline -j 2 -p isla-lab
./target/release/isla-lab verify
./target/release/isla-lab stage12_8
```

## Stage 12.2 Confirmatory Status (`docs/SPEC-STAGE12.2.md`, Frozen at `8b889af`, 24 Unseen Seeds `30500..=30523`)

Zero edits to `crates/isla-core/`, `crates/isla-lab/src/verify/`, or `docs/SPEC-STAGE12.2.md` after freeze commit `8b889af` (standalone `UnifiedDynAgent` in `dynamics/unified.rs` with `K = 2` internal micro-ticks, strictly linear active readout `LinRls` with **zero** `Prod(a, b)`, `O(1)` local scalar trial evaluation with **zero** `TrialProbe` / `DyadProbe`, exact single-rate exponential-forgetting `BlockStat` + active hysteresis, `Propose != Validate` 128-step residual nomination, natural dormant retention without `DormantBank`, and full-trajectory white-noise tracking; Stage 12 / 12.1 `DynAgent`, `relation/`, and all historical frozen specs remain unchanged; `verify` **`21/21` PASS**; Stage 12.2 confirmatory summary: **`PASS (5/5)`** on the single confirmatory run):

- `verify` (`stage12_2_unified`): **PASS** (`21/21` checks; boundedness `[-1, 1]`, exact 2-step continuous subtraction `< 1e-14`, active directed 3-cycle 3-term conservation `< 1e-11`, read-only `&self` queries + frozen `model_bytes()` + checkpoint continuation parity, 6,000-step zero-dangling evolution across 3 trophic arms, and full-trajectory white-noise silence `max_c_seen == 0.0`).
- `D122-1` (Strictly Linear Local Expressivity — ZERO `Prod(a, b)` in Readout): **PASS (`2/2` sub-gates, `24/24` on both)**
  - `D122-1a` (`S2-E0` Active Value-of-Information Gate-Pause): **`mean_ret = 0.9500`** (`min = 0.9500`, **`24/24 >= 0.90`**, exact Bayes optimum `1.0 - 0.05` using ordinary graph unit `t1 = q * q`);
  - `D122-1b` (`E3-E0` Unit-to-Unit Gating): **`real = 0.9447`** vs matched-write-rate `shuf_gate = 0.5703` (`+37.4 pp`) vs `ungated = 0.5563` (`+38.8 pp`), **`seed_pass = 24/24`**.
- `D122-2` (Empty-Pool Strict 4-Bit Product `y_t = a_t b_t c_t d_t`, ZERO `DyadProbe`, ZERO `Prod` in Readout — 4 Paired Arms; Stage 12.1 baseline `0.5165 [1/24]`): **PASS**
  - `Default`: **`0.8572`** (**`sol = 13/24 >= 0.90`**, **`zero_c_fed = 22/24`** seeds with zero-`c` trophically-fed parents);
  - `Shuf-Res` (`shuffle_nomination_residual = true`): `0.5469` (`sol = 1/24`, **`delta = +31.0 pp`**);
  - `Shuf-Trophic` (`shuffle_trophic_recipient = true`): `0.6001` (`sol = 3/24`, **`delta = +25.7 pp`**);
  - `Trophic-OFF` (`enable_trophic_credit = false`): `0.5873` (`sol = 2/24`, **`delta = +27.0 pp`**);
  - Invariants: **`dang0 = 24/24`**, **`cons_ok = 24/24`** across all 4 arms (`max_err = 3.37e-11`).
- `D122-3` (Same-`UnitId` Dormant Re-Awakening Without `DormantBank`, `enable_gating = false`, Paired ON vs OFF): **PASS**
  - `Dormant-ON`: `p1 = 0.9959`, **`p2_zero = 24/24`**, `surv = 73` P1 active units surviving 6,000 noise steps at `c = 0.0`, **`p3_600 = 0.9377`** (speed diagnostic), `p3_2k = 0.9921`, **`same_id = 18/24`**;
  - `Dormant-OFF`: `p1 = 0.9992`, `p2_zero = 24/24`, `surv = 3`, `p3_600 = 0.8222` (`-11.6 pp` slower functional re-adaptation at step 600), `p3_2k = 0.9762`, **`same_id = 1/24`** (`+17` seeds gap vs Stage 12.1's `0/43`);
  - Invariants: **`dang0 = 24/24`**, **`cons_ok = 24/24`** across both arms (`max_err = 4.12e-11`).
- `D122-4` (Autonomous Gated Plasticity from Empty Pool): **PASS**
  - `D122-4a` (`E3a` Direct Cue): **`gated = 0.8294`** (**`>= 0.75: 20/24`**) vs matched-write-rate `shuf_gate = 0.5887` (`+24.1 pp`) vs `ungated = 0.4876` (`+34.2 pp`), **`dang0 = 24/24`**, **`cons_ok = 24/24`** (`max_err = 3.43e-11`);
  - `D122-4b` (`E3b` XOR Precursor Empty Pool — non-gating frontier diagnostic): `gated = 0.5730` (**`>= 0.75: 5/24`** solved a 3-hop zero-marginal gated chain from scratch) vs `ungated = 0.5374`, `dang0 = 24/24`, `cons_ok = 24/24`.
- `D122-5` (Full-Trajectory White-Noise Silence & Linear Frontier Diagnostics): **PASS**
  - `D122-5a` (Full-Trajectory White-Noise Silence across 6,000 steps): **`silent = 23/24`** (`max_c_seen == 0.0 && active_steps_total == 0 && ext_injected <= 1e-9`; single seed had one 32-tick blip across 144,000 white-noise steps), **`dang0 = 24/24`**, **`cons_ok = 24/24`** (`max_err = 0.00e0`);
  - `D122-5b` (Non-gating linear frontier diagnostics): strictly linear `Food+Check` **`default = 0.7149` vs `fixed_alpha_one = 0.4482`** (`+0.2667` causal lift from multi-timescale leaky units `alpha < 1`); Codex `World I` (`observe_outcome = true`, `eps = 0.05`) `retain = 24/192` (`12.5%`).

## Stage 12.3 Confirmatory Status (`docs/SPEC-STAGE12.3.md`, Frozen at `cae43a0`, 24 Unseen Seeds `30600..=30623`)

Zero edits to `crates/isla-core/`, `crates/isla-lab/src/verify/`, or `docs/SPEC-STAGE12.3.md` after freeze commit `cae43a0` (P0 active-set cap consistency fix + `active_set_consistent()` invariant, Cornish-Fisher finite-`df` Student-t calibration `z = 3.65`, and acyclic template-free second-order conditional-validity nomination `S^{(2)}` over `substep_states[1]` in `dynamics/unified_nom.rs` spawning at most one ordinary single unit per mutation at `c = 0.0` with **zero** fixed chain templates, **zero** `Prod(a, b)` in readout, and **zero** separate metacognition module; Stage 12.2 non-regression on `30500..=30523` stays **`5/5 PASS`** while lifting 4-bit `abcd` `13/24 -> 22/24 (0.9663)`, `E3a` `20/24 -> 22/24 (0.8622)`, 3-channel `E3b` `5/24 -> 22/24 (0.8962)`, and full-trajectory WN silence `23/24 -> 24/24`; `verify` **`22/22` PASS**; Stage 12.3 confirmatory summary: **`PASS (5/5)`** on the single confirmatory run):

- `verify` (`stage12_3_second_order`): **PASS** (`22/22` checks; P0 active-set cap stress `cap = 2` on 3-signal additive world, template-free `S^{(2)}` read-only / frozen `model_bytes()` / checkpoint continuation parity / `nomination_ops_total > 0`, zero dangling references, 3-term conservation `< 1e-11`, and 5-channel full-trajectory white-noise silence `max_c_seen == 0.0`).
- `D123-1` (P1 + P2: Template-Free 5-Channel Shuffled `E3b` With 2 Identical Distractors & Equal-Compute Ablations, Empty Pool): **PASS**
  - `Default` (`S^{(2)}` ON, `nom_cands = 16`): **`0.9042`** (**`sol = 22/24 >= 0.75`**, `ops = 33.5M`);
  - `Shuf-Time` (equal-compute shuffled time, `ops = 32.7M`, **`ratio = 0.975x`**): `0.5704` (`sol = 3/24`, **`delta = +33.4 pp`**);
  - `S1-Def` (`S^{(2)}` OFF, `nom_cands = 16`, `ops = 5.5M`): `0.5908` (`sol = 3/24`, **`delta = +31.3 pp`**);
  - `S1-High` (`S^{(2)}` OFF, `nom_cands = 96`, `ops = 25.1M`): `0.5657` (`sol = 1/24`, **`delta = +33.9 pp`**);
  - Invariants: **`cap_ok = 24/24`**, **`dang0 = 24/24`**, **`cons_ok = 24/24`** across all 4 arms (`max_err = 3.82e-11`).
- `D123-2` (Autonomous Polarity Discovery & Gate Causality on Reversed-Polarity 5-Channel `E3b`, `y = truth` iff `a*b == -1`): **PASS**
  - `Default`: **`0.8748`** (**`sol = 19/24 >= 0.75`**) vs equal-compute `Shuf-Time = 0.5695` (`+30.5 pp`) vs matched-write-rate `Shuf-Gate = 0.7117` (`+16.3 pp`; note `Shuf-Gate` shuffled only active gated units `c > 0 && l != 1`, leaving any inactive upstream gated parents feeding active linear copies unshuffled);
  - Invariants: **`cap_ok = 24/24`**, **`dang0 = 24/24`**, **`cons_ok = 24/24`** (`max_err = 5.09e-11`).
- `D123-3` (P3: Closed-Loop Cumulative Online Behavioral Return From Tick `0..24,000`, `eps = 0.15`, Including All Exploration & Adaptation Cost): **PASS**
  - `Default`: **`cum_ret = 0.7773`** (`frozen = 0.8183`);
  - `Shuf-Time`: `cum_ret = 0.6215` (`frozen = 0.5615`, **`delta = +15.6 pp`**, **`beat_shuf = 23/24`** seeds);
  - `S1-Only`: `cum_ret = 0.6105` (`frozen = 0.5324`, **`delta = +16.7 pp`**);
  - Invariants: **`cap_ok = 24/24`**, **`dang0 = 24/24`**, **`cons_ok = 24/24`** across all 3 arms (`max_err = 8.19e-12`).
- `D123-4` (Cross-Task Generalization & Zero Negative Transfer): **PASS (`2/2` sub-gates)**
  - `D123-4a` (Empty-Pool 4-Bit `abcd`): **`Default = 0.9580`** (**`sol = 21/24 >= 0.90`**, **`zero_c_fed = 23/24`**) vs `Shuf-Res = 0.5117` (`0/24`, `+44.6 pp`) vs `Trophic-OFF = 0.7456` (`9/24`, `+21.2 pp`), **`cap = 24/24`**, **`dang0 = 24/24`**, **`cons = 24/24`** (`max_err = 3.75e-11`);
  - `D123-4b` (Same-`UnitId` Dormant Re-Awakening): **ON** (`p2_zero = 24/24`, **`p3_600 = 0.9950`**, `p3_2k = 0.9996`, **`same_id = 16/24`**) vs **OFF** (`p2_zero = 24/24`, `p3_600 = 0.8859`, `p3_2k = 0.9996`, **`same_id = 3/24`**), **`cap = 24/24`**, **`dang0 = 24/24`**, **`cons = 24/24`** (`max_err = 5.93e-11`).
- `D123-5` (P0 Stress + Full-Trajectory 5-Channel WN Silence + RNG-Aligned `Food+Check` Attribution): **PASS (`2/2` gates + `DIAG`)**
  - `D123-5a` (5-Channel Full-Trajectory WN Silence, `6,000` steps): **`silent = 24/24`** (**`max_c_peak = 0.000`**, **`act_steps = 0`** across all `144,000` white-noise steps), `cap = 24/24`, `dang0 = 24/24`, `cons = 24/24` (`max_err = 0.00e0`);
  - `D123-5b` (P0 Active-Set Cap Stress `cap = 2` on 3-signal additive world): **`cap_ok = 24/24`**, **`hit_cap = 24/24`**, `dang0 = 24/24`, `cons = 24/24` (`max_err = 6.25e-13`);
  - `D123-5c` (Diagnostic — Strictly RNG-Aligned `Food+Check` Attribution): `default = 0.6631` (`chk_rate = 0.0284`), `no_check = 0.6714`, `fixed_alpha_one = 0.4448` (`+0.22` pure multi-timescale leaky memory lift, cleanly confirming no active-checking claim).

## Stage 12.4 Confirmatory Status (`docs/SPEC-STAGE12.4.md`, Frozen at `b6446c2`, 24 Unseen Seeds `30700..=30723`)

Zero edits to `crates/isla-core/`, `crates/isla-lab/src/verify/`, or `docs/SPEC-STAGE12.4.md` after freeze commit `b6446c2` (7+ channel `obs_cursor` round-robin fairness in `unified_nom.rs`, exact propensity-corrected IPW behavioral action-value estimation via `step_transition_with_prob` over strictly realized `R_t - b_state` within `[0.02, 0.98]`, `deploy == validate` deployable replacement `M - j + i` vs. `M` with leave-`j`-out `w_swap` warm-start transfer, unified 3-channel conserved energy ledger with bounded inactive predictive survival `enable_predictive_survival`, and evidence-gated maintenance pausing blind tax only on actively contributing proven units under zero-error zero-counterfactual mastery silence — keeping the exact same single unit equation, strictly linear `LinRls` readout with zero `Prod`, and zero separate `PredictionBank` or metacognition module; Stage 12.2 & Stage 12.3 non-regression suites remain **`5/5 PASS`**; `verify` **`23/23` PASS**; Stage 12.4 confirmatory summary: **`FAIL (3/5)`**, recorded verbatim without post-hoc threshold tuning):

- `verify` (`stage12_4_selection_pressure`): **PASS** (`23/23` checks; Harvest/Famine IPW `|act_gain| < 0.05` & `0` swaps, 60%/40% deployable replacement trap `j` kept / `i` rejected, 7-channel + IPW read-only / frozen `model_bytes()` / checkpoint continuation parity, and full-trajectory 5-channel IPW white-noise silence).
- `D124-1` (Selection-Pressure Conflict Under Slot Scarcity `cap = 1` & Exact Mathematical Counterexamples): **PASS (`2/2` sub-gates)**
  - `D124-1a` (`b = 0.30` background $B$ vs. `d = 0.15` action $D$, `cap = 1`, 4 shuffled channels + action perm): **`act_val_ON = 1.0000`** (**`sol = 24/24 >= 0.95`**, **`B_c0 = 24/24`** kept alive at `c = 0`, `swaps = 23`) vs. **`act_val_OFF = 0.5005`** (**`+49.95 pp`**), **`inv = 24/24`**;
  - `D124-1b` (Counterexamples across 24 seeds): Harvest/Famine **`swaps = 0`**, **`max|act_gain| = 0.0000`** (`inv = 24/24`); 60%/40% replacement trap **`bad_swaps = 0/24`**, **`acc = 0.5979`** (`inv = 24/24`).
- `D124-2` (Value Reversal Under `cap = 1` & Same-`UnitId` Reuse of Never-Active Predictive Knowledge): **FAIL**
  - `pred_surv_ON`: `p1 = 1.0000`, `B_p1 = 24/24`, `p2_1200 = 1.0000`, `p2 = 0.9999`, **`same_B = 22/24`**;
  - `pred_surv_OFF`: `B_p1 = 24/24`, `p2_1200 = 0.9707`, `p2 = 0.9904`, **`same_B = 17/24`**;
  - Invariants: **`cap = 24/24`**, **`dang0 = 24/24`**, `cons = 18/24` (`max_cons = 2.90e-10`).
  - **Honest root causes (gate kept `FAIL`)**: (1) absolute `1e-10` f64 summation rounding drift (`max_cons = 2.90e-10` over 24,000 steps of ~3,000 cumulative energy, relative error `~1e-13`; zero structural cap/dangling violations); (2) `same_B` margin `+5` (`22/24` vs. `17/24`) fell 1 seed short of `+6` because `enable_dormant_retention = true` plus continuous residual re-nomination kept `B` alive in `pred_surv_OFF` whenever `B` briefly took slot 1 before `D` replaced it.
- `D124-3` (Delayed Value Under `cap = 1`: Zero-Authority Predictive Unit Becoming Parent of 3k `B * D`): **FAIL**
  - `pred_surv_ON`: **`0.9600`** (**`sol = 21/24`**, **`reused_P1_B = 21/24`**);
  - `pred_surv_OFF`: `0.8284` (`sol = 13/24`, **`reused_P1_B = 10/24`**, **`+13.16 pp`** accuracy & **`+11/24`** Phase-1 parent reuse);
  - Invariants: **`cap = 24/24`**, **`dang0 = 24/24`**, `cons = 19/24` (`max_cons = 1.50e-10`).
  - **Honest root cause (gate kept `FAIL`)**: every behavioral and lineage gate passed by a wide margin (`+13.16 pp`, `+11/24` lineage reuse); the sole failure was the absolute `1e-10` IEEE-754 f64 summation drift (`max_cons = 1.50e-10` over 23,000 steps; `cap = 24/24, dang0 = 24/24`).
- `D124-4` (Mastery Maintenance, Error Refutation, & Superstition Boundary): **PASS (`2/2` sub-gates)**
  - `D124-4a` (`eps = 15% / 5% / 0%`): **`act_val_ON` starved `0/24` at ALL THREE levels** (`E = 10.00 / 9.97 / 10.00`, `acc = 1.0000` on all three) vs. `act_val_OFF` starving **`0/24` (`15%`) / `16/24` (`5%`, `E = 0.04`) / `24/24` (`0%`, `E = 0.00`)**, `cons = 24/24`;
  - `D124-4b` (Refutation & Superstition): `eps = 0%` non-fixed flip **`revoked = 24/24`** (diagnostic `self_rec = 4/24`); `eps = 5%` fixed flip **`flip_rec = 24/24`**; `eps = 5%` constant paradise (`r = 0.65`) **`paradise_dec = 24/24`**, `cons = 24/24`.
- `D124-5` (7-Channel `obs_cursor` Input Symmetry & 5-Channel IPW White-Noise Silence): **PASS (`2/2` sub-gates)**
  - `D124-5a` (7-channel `E3b` live `eps = 0.15` online return): **`y@ch5 = 0.7718`** vs. **`y@ch6 = 0.7562`** (**`gap = 0.0156 <= 0.05`**), **`inv = 24/24`**;
  - `D124-5b` (5-channel IPW full-trajectory 6,000-step WN silence): **`silent = 24/24`** (`max_c_seen == 0.0`, `active_steps_total == 0`, `swaps_total == 0`, `ext_injected <= 1e-9`), **`inv = 24/24`**.

## Stage 12.5 Confirmatory Status (`docs/SPEC-STAGE12.5.md`, Frozen at `7ea68f1`, 24 Unseen Seeds `30800..=30823`)

Zero edits to `crates/isla-core/`, `crates/isla-lab/src/verify/`, or `docs/SPEC-STAGE12.5.md` after freeze commit `7ea68f1` (Neumaier `KahanSum` energy ledger `< 1e-12`, pre-execution full-policy positivity via `step_transition_with_policy`, self-normalized propensity-weighted bilateral disagreement evidence `TwoArmStat` with Kish effective sample size and bottleneck-capped Welch-Satterthwaite Cornish-Fisher calibration, action-independent predictive control variate `bg_ids`/`v_bg`, read-only coverage-driven active probing `query_action_policy`, tight active-cone `mastery_silence`, and Mode-B coprime `obs_cursor` fixing 9+ channel blind spots; `verify` **`24/24` PASS**, Stage 12.2 & Stage 12.3 non-regression **`5/5 PASS`** with `max_err <= 4.55e-13`; Stage 12.5 confirmatory summary: **`FAIL (3/5)`**, recorded verbatim without post-hoc tuning):

- `verify` (`stage12_5_coverage_fixes`): **PASS** (`24/24` checks; non-vacuous Harvest/Famine with non-fixed incumbent, 3-action `(0.97, 0.015, 0.015)` exact zero fake surplus, tight active-cone `mastery_silence`, 9-channel + `TwoArmStat` + `bg_ids` + `query_action_policy` read-only / frozen `model_bytes()` / checkpoint parity + Kahan `< 1e-12`, and 5-channel 3-action active-probe white-noise check on seed `8699`).
- `D125-1` (Five Verified Stage 12.4 Defect Fixes Across 24 Unseen Seeds): **PASS (`2/2` sub-gates)**
  - `D125-1a`: non-vacuous Harvest/Famine **`HF_true = (0, 0)`** (`blk_ok = 24/24`, corrupted `[0.5, 0.5]` positive control **`corrupt_pos = 24/24`**); 60%/40% trap **`0/24` bad swaps**, `acc = 0.5983`; 3-action `(0.97, 0.015, 0.015)` exact `0.0` fake surplus **`24/24`**; `inv = 24/24`, **`max_cons = 0.00e0`**;
  - `D125-1b`: tight active-cone `mastery_silence` **`cone_ok = 24/24`**; 9-channel `obs_cursor` `E3b` **`ch2 = 0.7273`, `ch4 (former blind spot) = 0.7362`, `ch8 = 0.7218`** (**`gap = 0.0144 <= 0.06`**); `inv = 24/24`, **`max_cons = 4.55e-13`**.
- `D125-2` (`689318` Closed-Loop `eps = 5%` Stability & `cap = 1` Conflict Under Low Exploration): **PASS**
  - **Full 12.5 (`bg_baseline = true`)**: **`reach = 24/24`**, **`drop = 0/24`**, **`fin = 24/24`**, **`acc = 0.9994`**, **`bg > 0 = 24/24`**;
  - **`bgOFF` (`TwoArmStat` alone)**: `drop = 1/24`, `acc = 1.0000`; **`actOFF`**: `acc = 0.5010` (`+49.84 pp`);
  - Invariants: `inv = 24/24`, **`max_cons = 2.27e-13`**.
- `D125-3` (E1: Delayed Composition Value `3k B * D`, Same-`UnitId` Lineage, & Codex's Frozen Causal Intervention): **PASS**
  - `pred_surv_ON`: **`0.9510`** (**`sol = 22/24`**, **`reused_P1_B = 22/24`**) vs. `OFF = 0.8033` (`sol = 11/24`, `reused = 11/24`, **`+14.77 pp` / `+11/24`**);
  - Frozen causal intervention: normal **`0.9510`** -> **`mask_old_B = 0.4989`** -> **`mask_unrel = 0.9510`**;
  - Invariants: `inv = 24/24`, **`max_cons = 4.55e-13`**.
- `D125-4` (E2: Three Worlds — Stable A, Silent Flip B, Global Drop C — Passive vs. Active Probe): **FAIL**
  - **World A (Stable)**: Passive (`ret = 0.6424, min95 = 24/24, acc = 1.0000, sw = 0`) vs. Active (`ret = 0.6419, min95 = 24/24, acc = 1.0000, pr = 0.008, sw = 0`) -> World A sub-gate PASS;
  - **World C (Global `-0.30` drop)**: Passive (`ret = 0.3421, min95 = 24/24, acc = 1.0000, sw = 0`) vs. Active (`ret = 0.3403, min95 = 24/24, acc = 1.0000, pr = 0.027, sw = 0`) -> World C sub-gate PASS;
  - **World B (Silent Flip at `B = -1`)**: Passive (`ret = 0.7251, acc = 0.9356, rec = 20/24 @ 4217`) vs. Active (`ret = 0.7271, acc = 0.9229, rec = 20/24 @ 3917, pr = 0.044`), `inv = 24/24`, `max_cons = 2.27e-13`.
  - **Honest root cause (gate kept `FAIL`)**: Active probing stayed safe on World A & C (`24/24`, `0` swaps) and recovered faster with positive net return on World B (`+0.0020`, `300` steps faster), but the net lift `+0.0020` fell well below the pre-registered `+0.010` threshold because passive `base_eps = 0.05` already samples the flipped arm ~100 times over 8,000 steps.
- `D125-5` (5-Channel 3-Action Policy-IPW + Active-Probe White-Noise Silence & E3 Diagnostic): **FAIL**
  - `D125-5a`: **`silent = 2/24`**, `probe_rate = 0.00213`, `inv = 24/24`, `max_cons = 1.11e-16` -> **FAIL**;
  - **Honest root cause (real P0 statistical bug exposed by 24 unseen seeds!)**: `TwoArmStat`'s `WeightedArmStat` flushes on `blk_n >= 1` with tiny variance floor `1e-6` and `MIN_ARM_BLOCKS = 4`. On pure `{0, 1}` Bernoulli white noise with free slots (`!core_full`), 4 identical `1.0` draws on `cand` vs. 4 identical `0.0` draws on `inc` (`p = 2^-8`) yield `var = 1e-6, t > 1000`, triggering false `act_join` across `48` evolving units over `6,000` steps (`22/24` seeds). Requires empirical-Bayes prior variance regularization / larger `blk_n` & `min_arm_blocks` (P0 fix in Stage 12.6).
  - `D125-5b` (Diagnostic — Honest Pre-Stage-12.6 E3 Baseline across 24 seeds): `W0-Static` (`0.6441 / 1.0000` blip, `0.2638 / 0.0000` flip), `W1-Flip400` (`0.6375 / 1.0000`, `0.5662 / 1.0000`), `W2-Noisy20%` (`0.6441 / 1.0000`, `0.2638 / 0.0000`), `W3-Period40` (`0.5804 / 0.9546`, `0.6849 / 0.9793`) — documenting the fixed-`LIN_LAMBDA` plasticity gap.

## Stage 12.6 Confirmatory Status (`docs/SPEC-STAGE12.6.md`, Frozen at `9e51608`, 24 Unseen Seeds `30900..=30923`)

Zero edits to `crates/isla-core/`, `crates/isla-lab/src/verify/`, or `docs/SPEC-STAGE12.6.md` after freeze commit `9e51608` (empirical reward-scale-invariant null-variance floor regularizer in `TwoArmStat` fixing Stage 12.5 `D125-5a`, opt-in steady-state-gain local readout meta-plasticity `enable_adaptive_rls` with `beta in [-6.2, -2.5]` and component-level swap APIs, opt-in local unit timescale meta-plasticity `enable_adaptive_alpha` via simultaneous auxiliary state `v` updated by the exact same bounded gated bilinear equation with `eta_alpha = 0.005` and lower bound `0.002`, and configurable `readout_lambda` / `alpha_pool` with both adaptive flags defaulting to `false`; `verify` **`25/25` PASS**, Stage 12.2 & Stage 12.3 non-regression **`5/5 PASS`**; Stage 12.6 confirmatory summary: **`FAIL (3/5)`**, recorded verbatim without post-hoc threshold edits):

- `verify` (`stage12_6_plasticity_memory`): **PASS** (`25/25` checks; adaptive read-only / frozen `model_bytes()` / checkpoint continuation parity with `KahanSum < 1e-12`, bit-exact step-1 Q & greedy action identity across `beta`-only / `P`-only / `(P, beta)` / full / unit `alpha` swaps, pre-seeded local `1e-3 / 1 / 1e+3` reward-scale invariance `< 1e-12`, and fair + 5%-sparse 3-action `active_probe` white-noise silence).
- `D126-1` (White-Noise Silence, Weak-Signal Detection, & Pre-Seeded Local Scale Invariance): **PASS (`2/2` sub-gates)**
  - `D126-1a` (5-ch 3-action `eps = 0.20` + `active_probe = true`, 6,000 steps): **`fair50 base = 24/24`**, **`fair50 adapt = 24/24`**, **`sparse5% adapt = 24/24`** (all three `probe_rate = 0.00000`, `inv = 24/24`, `max_cons = 0.00e0`; fixes Stage 12.5's `2/24`);
  - `D126-1b` (5-ch 4-distractor weak-signal detection, 12,000 steps): `70/30 @ eps=0.20` **`base = 24/24 (0.9927)`**, **`adapt = 24/24 (1.0000)`**; `65/35 @ eps=0.25` **`base = 22/24 (0.9547)`**, **`adapt = 24/24 (0.9985)`**; pre-seeded local scale invariance `1e-3 / 1 / 1e+3` **`24/24`** (`max_lam_spread = 3.33e-16`, `max_alpha_spread = 1.87e-16`); boundary `DIAG` `60/40 @ eps=0.50`: `base = 7/24 (0.6446)`, `adapt = 10/24 (0.6987)`.
- `D126-2` (Plasticity State Swap & Component Causal Decomposition): **PASS (`2/2` sub-gates)**
  - `D126-2a` (Readout component swap on `400-Flip`, fixed `w = W2`): `base = 0.50833`, **`+beta = +0.14182`**, **`+P = +0.20365`**, **`+(P,beta) = +0.20469`**, **`+full = +0.20432`** (conditional `beta|P = +0.00104`, confirming strong `P`/`beta` interaction), **`bit_exact = 24/24`**, **`full > own = 24/24`**;
  - `D126-2b` (Truly continuous-stream unit `alpha` 2×2 swap into `M31`, NO stream reset, `substeps = 1`): `aF = 0.9863, aM = 0.0355`, `(mF: 0.7301 -> 0.7925, +0.0624)`, `(mM: 0.6056 -> 0.8031, +0.1975)`, **`bit_exact = 24/24`**, **`aM > aF = 48/48`**.
- `D126-3` (Adaptive Readout vs. 7 Strong Fixed-$\lambda$ Controls `{0.92, 0.94, 0.96, 0.975, 0.99, 0.997, 0.9992}` Over Full 16k Bidirectional Lifetimes): **PASS (`24/24` wins on BOTH `n_units = 1` and `n_units = 4`)**
  - `n_units = 1`: **`Adaptive`** (`Flip = 0.63480, Noisy = 0.59038, F->N = 0.60765, N->F = 0.60057, MeanBi = 0.60411`) vs. best fixed `0.96` (`0.59786`, `max F->N = 0.59983`, `max N->F = 0.59589`) -> **`gap = +0.00624`, `wins = 24/24`**;
  - `n_units = 4` (1 signal + 3 distractors): **`Adaptive`** (`Flip = 0.65449, Noisy = 0.59038, F->N = 0.60901, N->F = 0.60274, MeanBi = 0.60587`) vs. best fixed `0.975` (`0.59428`, `max F->N = 0.59524`, `max N->F = 0.59333`) -> **`gap = +0.01159`, `wins = 24/24`**;
  - Boundary `DIAG` (matched-noise 80/20 `Flip200-80/20 <-> Stationary-80/20`): `n_units = 1: 0.62089 vs 0.62139 (-0.00051)`, `n_units = 4: 0.62179 vs 0.62333 (-0.00154)` — confirming independent temporal volatility discrimination without SNR contrast remains open.
- `D126-4` (Local $\alpha$ Adaptation vs. Equal-Range `Wide-4 [1, 1/4, 1/16, 1/64]` & `Wide-7` Fixed Pools, Full 32,768-Step Return, `enable_adaptive_rls = false`): **FAIL (`D126-4a PASS`, `D126-4b FAIL` on `Wide-7 F->M127`)**
  - `D126-4a` (In-range `F<->M31`): `Wide-4` (`F->M: 0.86363 -> 0.86485 [+0.00122, 9/24]`, `M->F: 0.86037 -> 0.86258 [+0.00220, 10/24]`), `Wide-7` (`F->M: 0.85681 -> 0.86364 [15/24]`, `M->F: 0.86132 -> 0.86559 [14/24]`, `mean_d = +0.00555`) -> **PASS**;
  - `D126-4b` (Beyond-grid `M127`, `max_cons = 9.09e-13`): **`Wide-4 Stable-M127 = 0.65757 -> 0.68144 (+0.02386, 20/24)`** (PASS), **`Wide-4 M127->F = 0.79616 -> 0.80523 (+0.00906, 16/24)`** (PASS), `Wide-4 F->M127 = 0.80175 -> 0.81500 (+0.01325, 17/24)`, **`Wide-7 F->M127 = 0.79729 -> 0.80372 (+0.00643, 13/24)`** (FAIL vs `+0.010 / 17/24` gate);
  - `D126-4c` (`DIAG`): `Orig-4` (`F->M: 0.81057 -> 0.84262 [22/24]`, `M->F: 0.80197 -> 0.83588 [19/24]`), `4ch F->M31` (`Wide-4: 0.86135 -> 0.86279 [10/24]`, `Wide-7: 0.84997 -> 0.86182 [21/24]`).
- `D126-5` (Stable Non-Degradation & Forked Continue-Learning vs. Frozen-State Dissociation on `Wide-4 Stable-M127`): **FAIL (`D126-5a PASS`, `D126-5b FAIL`)**
  - `D126-5a` (`Wide-4 Stable-M31`, 32,768 steps): `Fixed = 0.79658` vs. `Adapt = 0.79729` (`delta = +0.00071`, `inv = 24/24`, `max_cons = 4.55e-13`) -> **PASS**;
  - `D126-5b` (32,768 train -> fork 8,192 continuous steps online vs. frozen `learn = false`, `inv = 24/24`, `max_cons = 2.27e-13`):
    - `All-Fixed`: `online = 0.66587`, `frozen = 0.60331`, `active = 12/24`;
    - `Alpha-Only`: `online = 0.69524`, `frozen = 0.57729`, `active = 15/24`;
    - `RLS-Only`: `online = 0.84587`, `frozen = 0.53689`, `active = 22/24`;
    - `Both`: `online = 0.84194`, `frozen = 0.51377`, `active = 22/24`;
    - `Zero-Unit-RLS`: **`online = 0.79493`**, **`frozen = 0.48677`**, `active = 0/24`.
  - **Honest scientific finding (gate kept `FAIL`)**: `Zero-Unit-RLS` cleanly confirms the online-vs-frozen dissociation (`0.79493` online vs. `0.48677` frozen), and `RLS-Only` / `Both` achieve `~0.84` online while collapsing to `0.514–0.537` when frozen despite `22/24` active units (confirming fast readout meta-plasticity competes with frozen structural representation!). Meanwhile `Alpha-Only` beat `All-Fixed` online (`+0.02937`) and beat `Zero-Unit-RLS` frozen (`+0.09052`), yet lost to `All-Fixed` frozen (`-0.02602`, `6/24`) — exposing active-unit churn (`12–15/24` active on highly autocorrelated 127-step majority) and slow-`alpha` feature variance shrinkage relative to frozen readout intercept `w[0]` as key open problems for Stage 12.7.

## Stage 12.7 Confirmatory Status (`docs/SPEC-STAGE12.7.md`, Frozen at `beef000`, 24 Unseen Seeds `31000..=31023`)

Zero edits to `crates/isla-core/`, `crates/isla-lab/src/verify/`, `crates/isla-lab/tests/stage12_7_dev.rs`, or `docs/SPEC-STAGE12.7.md` after freeze commit `beef000` (revocable finite-resource structural retention hook `UnifiedDynAgent::set_retained_roots` with zero free energy/conductance/authority, explicit `PolicyRole` credit-attribution ledger with immediate eviction & gap cancellation, strictly contemporaneous paired contrast with per-pair randomized AB/BA order, effective rewarded-step clock `fb_step` with non-escalating `Incomplete` exit restoring `prev_inc` or substrate without false refutation, and explicit verification vs. normal cost accounting in `dynamics/takeover.rs`; `verify` **`26/26` PASS**, Stage 12.7 confirmatory summary: **`PASS (5/5)`** on the single confirmatory run):

- `verify` (`stage12_7_takeover_credit`): **PASS** (`26/26` checks; revocable finite-resource retention with zero free `c`/energy + hard `max_units` cap + revocable eviction, mid-verification read-only / `step_frozen` `model_bytes()` / 64-step checkpoint continuation parity with `misattributed_steps == 0` & `conservation_error < 1e-12`, background-drift & 16-phase 256-step periodic negative controls, anti-phase `64miss->64fb` clock immunity & non-escalating `Incomplete` probation exit for both `prev_inc = None` and `prev_inc = Some(old)`, and dual fair/5%-sparse white-noise silence).
- `D127-1` (P0 Integrity, Confound/Schedule Counterexamples, & White-Noise Silence): **PASS** (`misattr = 0`, `max_cons = 0.00e0`)
  - Background-drift & periodic negative controls: `LowBg->Const0.5 = 0/24` (`13` trials), `HighBg->Const0.5 = 0/24` (`9` trials), `LowBg->Indep90% = 0/24` accepted / `0/24` retained; `Periodic256` (`16 phases × 24 unseen seeds = 384 runs`): **`nominated = 384/384`**, **`false_kept = 3/384`**, **`worst_phase = 1/24`**;
  - Feedback-clock & non-escalating `Incomplete` lifecycle: `64fb->64miss` & `64miss->64fb` **`24/24`** started & completed probation in BOTH phases; `PostNom 8/8` & `32/32` **`0/24` stuck, `24/24` `Incomplete` freed (`refuted = 0`), `24/24` resumed**; `PostNom 64/64` **`24/24` completed**; `PostProb(None) 8/8` & `32/32` **`0/24` leaked, `24/24` freed, `24/24` resumed**; `PostProb(Old) 1/1`, `8/8`, & `32/32` **`24/24` restored `old`, `0/24` leaked `new`, `24/24` upgraded on resume**;
  - Four white-noise suites (`fair50 5ch 2act Full/1Step`, `sparse5% 5ch 3act Full/1Step`, 6,000 steps): **`0/24` false takeovers (`0` total trials) across all four**.
- `D127-2` (Controlled Archetype Discrimination + Preserved Autocorrelation `DIAG`, 12,000 steps `PureStruct`): **PASS** (`misattr = 0`)
  - Gated: `FastEcho(Act, α=1.0)` on M127 **`kept = 0/24`** (`fz = 0.4700`); `Legit(Act, α=1.0)` on Anti-Action **`kept = 24/24`** (`fz = 1.0000`); `Distractor(Obs1)` on Anti-Action **`kept = 0/24`** (`tr = 0.0`);
  - Preserved-baseline `DIAG`: `SlowEcho(Act, α=0.0625)` on M127 = **`1/24`** (`fz = 0.4629`, orig ref `<= 5/24`); `Genuine(Obs0, α=0.0156)` on M127 (`substeps = 2`, effective `2α = 0.031`) = **`14/24`** (`fz = 0.6977`, 1 seed below orig ref `>= 15/24`, recorded verbatim).
- `D127-3` (Explicit Verification Cost Accounting Over Full 24,576-Step Intermittent Lifetimes — 4 Schedules × 7 Arms): **PASS** (`all_beat_both = true`, `misattr = 0`, `max_cons = 1.14e-13`)
  - `M127 Fixed-Int`: `FullTk(prot=ON) = 0.72487` (`fb = 0.78705, gap = 0.66269, vsteps = 1593`) vs. `1Step = 0.72338` (`+0.00149`, `fb = -0.04366, gap = +0.04664, 14/24`), `FullTk(prot=OFF) = 0.69161` (`+0.03326`), `Both = 0.71411` (`+0.01076, 14/24`), `FixedFullDict = 0.73357` (`-0.00870`);
  - `M127 Rand-Int`: `FullTk(prot=ON) = 0.73121` (`fb = 0.78832, gap = 0.67382, vsteps = 1441`) vs. `1Step = 0.71855` (`+0.01266`, `fb = -0.04141, gap = +0.06622, 10/24`), `FullTk(prot=OFF) = 0.69800` (`+0.03321`), `Both = 0.71265` (`+0.01856, 14/24`), `FixedFullDict = 0.73161` (`-0.00040`);
  - `Xor-M63 Fixed-Int`: `FullTk(prot=ON) = 0.77990` (`fb = 0.81652, gap = 0.74327, vsteps = 576`) vs. `1Step = 0.75766` (`+0.02223`, `fb = -0.00330, gap = +0.04777, 12/24`), `FullTk(prot=OFF) = 0.76387` (`+0.01602`), `Both = 0.74986` (`+0.03004, 20/24`), `FixedFullDict = 0.77598` (`+0.00391`);
  - `Xor-M63 Rand-Int`: `FullTk(prot=ON) = 0.77535` (`fb = 0.81091, gap = 0.73952, vsteps = 743`) vs. `1Step = 0.77116` (`+0.00419`, `fb = -0.01788, gap = +0.02669, 8/24`), `FullTk(prot=OFF) = 0.74614` (`+0.02921`), `Both = 0.73777` (`+0.03758, 20/24`), `FixedFullDict = 0.77588` (`-0.00053`);
  - **4-Schedule Equal-Weight Mean**: **`FullTk(prot=ON) = 0.75283`** | **`vs Both = +0.02423`** | **`vs 1Step = +0.01014`** | **`vs protOFF = +0.02793`** | `vs FixedDict = -0.00143` (note `FullTk` beat `1Step`, `protOFF`, and `Both` on all four individual schedules, while trailing the oracle-basis `FixedFullDict` by `0.87 pp` on `M127 Fixed-Int`).
- `D127-4` (Strict Post-`None` Real-`eps = 0.10` Causal Fork Handoff Value & Mid/Long-Horizon Advantage): **PASS**
  - **`M127`** (`800/1152` cond forks, `24/24` seeds, `19/24` wins): **`Cond = 0.72688 vs 0.67011 (+0.05678)`**, **`AllGaps = 0.69446 vs 0.65504 (+0.03943)`** | Horizons `[1..16] = -0.08406`, `[17..64] = +0.02284`, **`[65..128] = +0.11744`**;
  - **`Xor-M63`** (`988/1152` cond forks, `24/24` seeds, `22/24` wins): **`Cond = 0.79802 vs 0.73047 (+0.06755)`**, **`AllGaps = 0.77143 vs 0.71349 (+0.05794)`** | Horizons `[1..16] = +0.01158`, **`[17..64] = +0.08106`**, **`[65..128] = +0.07142`**.
- `D127-5` (Continuous Feedback Non-Collapse & Frozen Retention vs. Zero-Delay `1Step`): **PASS** (`misattr = 0`, `max_cons = 2.27e-13`)
  - `M127 Cont (24k)`: `FullTk(on = 0.69658, fz = 0.74808, inc = 24/24, vsteps = 2416)` vs. `1Step(0.70893, 0.76347)` (`d_on = -0.01235, d_fz = -0.01539`, honestly documenting verification-delay cost under continuous feedback);
  - `Anti-Action Cont (12k)`: `FullTk(on = 0.92272, fz = 1.00000, inc = 24/24, vsteps = 384)` vs. `1Step(0.93023, 1.00000)` (`d_on = -0.00751, d_fz = +0.00000`);
  - `Xor-M63 Cont (24k)`: `FullTk(on = 0.76992, fz = 0.76311, inc = 24/24, vsteps = 684)` vs. `1Step(0.76553, 0.74482)` (`d_on = +0.00439, d_fz = +0.01829`).

## Stage 12.8 Confirmatory Status (`docs/SPEC-STAGE12.8.md`, Frozen at `de37ac4`, 24 Unseen Seeds `31100..=31123`)

Zero edits to `crates/isla-core/`, `crates/isla-lab/src/verify/`, `crates/isla-lab/tests/stage12_8_dev.rs`, or `docs/SPEC-STAGE12.8.md` after freeze commit `de37ac4` (compositional `CreditCalibrator` in `dynamics/credit_cal.rs` reusing two native `UnifiedDynAgent(act_dim = 1)` instances with zero new unit equations, zero separate metacognitive algorithm, zero edits to `unified*.rs`/`takeover.rs`, price-independent split-half unbiased gross Value of Verification `SplitHalfOutcome::from_halves`, and strict `step_unaudited` `model_bytes()` immutability; `verify` **`7/7` PASS**; Stage 12.8 confirmatory summary: **`PASS (5/5)`** on the single confirmatory run):

- `verify` (`stage12_8_credit_calibration`): **PASS** (`7/7` unified-dynamics checks; read-only / 500-step `step_unaudited` / `learn = false` `model_bytes()` immutability + 64-step mid-run checkpoint continuation parity + `< 1e-12` conservation, unobservable twin-world invariance, split-half null-world silence, and frozen zero-shot $7\times$ price-jump reuse).
- `M128-1` (Explicit Pre-Audit Credit Error Self-Prediction & Emergent Self-Correction): **PASS** (`max_cons = 3.55e-15`)
  - `1a [Systematic Bias x0*x1]`: **`raw_MSE = 0.3173 -> corr_MSE = 0.0070`** (`-97.8%`), **`active = 24/24`**, emergent developmental arc **`early_ver = 0.963 -> late_ver = 0.126`** (at `12%` audit floor) with **`late_unver_opt = 0.9929`**;
  - `1b [Hetero Unrel x0*x1]`: **`vov_act = 24/24`**, **`vov_hat(clean = 0.006, trap = 0.310)`**, **`ver_rate(clean = 0.130, trap = 1.000)`**.
- `M128-2` (Silent Switch & Structural-vs-ZeroUnit Dissociation): **PASS** (`max_cons = 3.55e-15`)
  - `2a [Global 3-Phase Switch]`: `FullGraph(aRLS)` and `ZeroUnit(aRLS)` both `ver = (0.15, 0.15, 0.14)`, **`opt_act = (0.998, 0.998, 0.996)`** (honest ZeroUnit parity on stateless global shift);
  - `2b [Balanced Context-Flip Switch]`: **`FullGraph(aRLS)`** recovers all 3 phases **`ver_sep = (+0.780, +0.756, +0.776)`**, **`late_ret = (0.7421, 0.7405, 0.7438)`** while **`ZeroUnit(aRLS)`** stays strictly blind **`(+0.000, +0.000, +0.000)`**, `late_ret = (0.7120, 0.7139, 0.7115)` (**`+3.01 / +2.66 / +3.23 pp`**).
- `M128-3` (Conditional Full-Lifetime Net Return Under Matched `5%` Off-Greedy Exploration, ZERO Pretraining): **PASS** (`max_cons = 3.55e-15`)
  - `3a 4-bit Static (16 cells)`: **`SelfModel-ISLA = 0.7375 (late 0.7518)`** vs. `Always-Verify = 0.7129 (+2.46 pp)`, `ZeroUnit-RLS = 0.7097 (+2.78 pp)`, `Lookup-SelfMod = 0.7278 (+0.97 pp)`, `Action-ISLA = 0.7317 (+0.58 pp)`, `FixedPairDict = 0.7241 (+1.34 pp)`, `Always-Trust = 0.6232`, while tabular 16-cell `LookupTable = 0.7422 (late 0.7520)` leads full-lifetime by `+0.47 pp`;
  - `3b 8-bit Sparse (256 cells, 6 distractors)`: **`SelfModel-ISLA = 0.7341 (late 0.7531)`** beats `LookupTable = 0.7045 (+2.96 pp)`, `Lookup-SelfMod = 0.6499 (+8.42 pp)`, `FixedPairDict = 0.7257 (+0.84 pp)`, `Always-Verify = 0.7124 (+2.17 pp)`, `ZeroUnit-RLS = 0.7090 (+2.51 pp)`, `Action-ISLA = 0.7340 (late 0.7487)`, `Always-Trust = 0.6248`;
  - `3c 4-bit Temporal (x0_{t-1}*x1_t)`: **`SelfModel-ISLA = 0.7248 (late 0.7437)`** beats every baseline — `Action-ISLA = 0.7141 (0.7219)`, `Always-Verify = 0.7129 (0.7139)`, `ZeroUnit-RLS = 0.7103 (0.7134)`, `LookupTable = 0.6991 (0.7058)`, `FixedPairDict = 0.6913 (0.7042)`, `Lookup-SelfMod = 0.6754 (0.6858)`, `Always-Trust = 0.6271 (0.6220)`.
- `M128-4` (Unobservable Twin, Split-Half Null Silence, & No Self-Reinforcement): **PASS** (`max_cons = 0.00e0`)
  - `4a [Unobservable Twin World]`: **`byte_exact = 24/24`**;
  - `4b [Zero-Adv Null World]`: **`SelfModel(false_struct = 0/24, |bias| = 0.0117, vov = 0.0036, ver_rate = 0.124, ver>30% = 0/24)`** vs. **`Action-ISLA(false_struct = 0/24, extreme_pref = 21/24)`**;
  - `4c [No Self-Reinforcement]`: 500 unaudited steps **`byte_exact = 24/24`**.
- `M128-5` (Frozen Zero-Shot $7\times$ Verification Price Jump `0.08 -> 0.55 -> 0.08`, `eps = 0`): **PASS** (`max_cons = 8.88e-16`)
  - **`SelfModel-ISLA`**: **`ret = (0.7638, 0.6439, 0.7632)`**, **`trap_ver = (1.00, 0.00, 1.00)`**, **`frozen_bytes_exact = 24/24`**, while at `c = 0.55` STILL predicting **`vov(trap) = 0.313` vs. `vov(clean) = 0.013`**;
  - Direct-action baselines all stay locked at `trap_ver = 1.00` and collapse at `c = 0.55`: `Action-ISLA = 0.5107 (-13.32 pp)`, `LookupTable = 0.5313 (-11.26 pp)`, `FixedPairDict = 0.5262 (-11.77 pp)` (`Always-Trust = 0.6441`, `Always-Verify = 0.2450`).
- **Non-Gating `DIAG` (Real Stage 12.7 Bridge Event Sparsity, 98,304 steps, 24 seeds)**: `mean_trials = 10.29 [min = 2, max = 35]`, `mean_accepted = 1.75` vs. `~256`-sample `UnifiedDynAgent` activation threshold — explicitly quantifying why real Stage 12.7 takeover events alone do not yet generate enough online meta-samples within a single 24k–98k lifetime.

## Specifications

Active dynamics specifications on `master`:
- [docs/SPEC-STAGE12.2.md](docs/SPEC-STAGE12.2.md) (Stage 12.2 Frozen Pre-Registration)
- [docs/SPEC-STAGE12.3.md](docs/SPEC-STAGE12.3.md) (Stage 12.3 Frozen Pre-Registration)
- [docs/SPEC-STAGE12.4.md](docs/SPEC-STAGE12.4.md) (Stage 12.4 Frozen Pre-Registration)
- [docs/SPEC-STAGE12.5.md](docs/SPEC-STAGE12.5.md) (Stage 12.5 Frozen Pre-Registration)
- [docs/SPEC-STAGE12.6.md](docs/SPEC-STAGE12.6.md) (Stage 12.6 Frozen Pre-Registration)
- [docs/SPEC-STAGE12.7.md](docs/SPEC-STAGE12.7.md) (Stage 12.7 Frozen Pre-Registration)
- [docs/SPEC-STAGE12.8.md](docs/SPEC-STAGE12.8.md) (Stage 12.8 Frozen Pre-Registration)

Archived Stage 1–12.1 specifications (`SPEC.md`..`SPEC-STAGE12.1.md`, `BLIND-PROBE.md`, `BEHAVIOR-PROBE.md`) and verbatim historical records are preserved on branch `archive/v2-symbolic` (`496e244`).
