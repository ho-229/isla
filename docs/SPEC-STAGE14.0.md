# ISLA v2 Stage 14.0 Pre-Registration Specification
## Anonymous Multi-Hop Local Predictive-Coding Core (`MetaPhasePoolAgent`), P0-1..P0-4 Hard Contracts, & Frozen Path-Specific Causal Lesion Proof

**Status**: FROZEN PRE-REGISTRATION (Commit 1) — Core (`crates/isla-core/src/dynamics/meta_phase/`), `verify 7/7` (including new 7th pillar `verify/meta_phase.rs`), fast discriminative dev suite (`crates/isla-lab/src/dynamics/s14_0/dev_tests.rs`), confirmatory suite (`crates/isla-lab/src/dynamics/s14_0/{mod.rs, part_b.rs}`), and this specification are frozen BEFORE executing strictly unseen confirmatory seeds **`32300..=32347`** (Commit 2).

**Archive, Baseline Preservation, & Seed Separation**:
- Frozen archives remain strictly read-only: `v1` (`73249d7`), `archive/v2-symbolic` (`496e244`), `archive/v2-stage12` (`16b6d66`), and `archive/probe-stage13-3-schur-shadow` (`e0232fe`).
- **Existing `UnifiedDynAgent` (`crates/isla-core/src/dynamics/unified*`, `takeover.rs`, `credit_cal.rs`) and ALL Stage 13.0–13.10 confirmatory suites (`s13_0..s13_10`) remain 100% untouched** as the frozen reference baseline.
- Development suite (`crates/isla-lab/src/dynamics/s14_0/dev_tests.rs`): `871000..=874999` (strictly disjoint from all confirmatory seeds).
- Hard architectural invariants (`verify 7/7`): existing `9090..=9123`, `8890..=8899`, `8990..=8999`, plus new Stage 14.0 `meta_phase` pillar `9130..=9138`.
- Strictly unseen confirmatory suite (`crates/isla-lab/src/dynamics/s14_0/`): **`32300..=32347`** (48 unseen seeds, NEVER executed before Commit 2).

---

## 1. Scientific Motivation & Converged Architecture

Stage 13.0–13.10 (`UnifiedDynAgent`) converged on a clean explicit structural-evolution substrate (`OrgShadow` + `RewardReadout` + dormant memory), but still relied on discrete structural management (nomination, trial, promotion, eviction, separate dormant bank) to discover and reuse features. Across an isolated continuous-dynamics exploration line (external prototypes archived prior to migration), a much simpler **homogeneous assembly-pool local predictive-coding core** (`MetaPhasePoolAgent`) emerged:

1. **Continuous-Time Complex Damped-Pole Receptors (`ReceptorBank`)**:
   - Exact analytical zero-order-hold (ZOH) integration over a log-spaced complex damped-pole spectrum `(decay_a, freq_w)` supporting arbitrary continuous physical `dt` and explicit `Option<f64>` missingness (strictly distinct from literal `Some(0.0)`).
2. **One Unified Input Vector & Continuous-Time Bilinear Dendritic Pool (`DendUnit` + `WorldAsm`)**:
   - Homogeneous fixed pool of assemblies with a continuous relaxation time-constant spectrum `tau in {2.4, 0.85, 0.25, 0.0}` (`tau = 0` instantaneous limit), sharing ONE unified input vector `[1, norm_obs, delayed, prev_u, peer_bus]`.
   - Each assembly maintains phase-transition consolidation (`ch_mass`, `sp_mass`, `phase_rho`), unified `V_0 + u^T D` action-field readouts (`MiniRls`) + action-blind continuation `J` (`enable_td`), and within-frame root-masked spatial self-prediction (`rls_sp`).
   - Zero dedicated metacognition network, zero `BusAuth` global counterfactual judge, zero `LatSender` species enum, zero hardcoded 2-stage DAG, and zero `f_auto` autoregressive channel shortcut.
3. **Anonymous Synchronous Multi-Hop Peer Relaxation & Receiver-Side Local Plasticity**:
   - Any crystallized assembly (`ch_mass[uc] >= 64` and/or greedy-assigned dominant `sp_mass[d] >= 64`) owns its anonymous contiguous block on the lateral peer bus and participates in `N_LAT_PASSES = 2` synchronous Jacobi passes (`L0 -> L1 -> L2 -> L3`, `U1 -> U2 -> U3`, and mixed spatial-utility chains).
   - Within-frame spatial broadcasts use root-level masking (`obs_m[mask_d] = 0`) + pre-update causal hold-out invariance (`val_dep = exp(-6 * dep^2)` strictly under `theta_{t-1}`), eliminating peer echo-chambers with bit-exact `0.0` same-frame target leakage.
   - Receivers select peers purely locally via 1:1 initial receptivity (`sc_lat == sc_obs`), presynaptic-energy-gated homeostasis (`LAT_HOME_DEC = 0.025`, strictly `1.0` on silent peers or crystallized receivers), and mature-only unborn-spine pruning (`LAT_UNBORN_DEC = 0.020` at `tot_mass >= 64`).
   - Zero-knob posterior exploration (`choose_action_vec_dt`) samples directly from `MiniRls` posterior quadratic forms across both discrete and continuous action candidate sets.

### Four Hard P0 Contracts Resolved Prior to Migration
Independent pre-migration auditing exposed four concrete bugs in the raw prototype; all four are fixed natively inside `crates/isla-core/src/dynamics/meta_phase/` and permanently gated in both `isla-core` unit tests (`38/38`) and `isla-lab verify` (`7/7`):

1. **`P0-1` (Zero Same-Frame `sp_bus_x2` Reflow)**:
   - `propagate_peers_lesioned` snapshots `let sp_x2_pre = sp_x2.to_vec();` once at frame start; all spatial peers read strictly `&sp_x2_pre` via read-only `spatial_broadcast_pair_ro`, and `sp_x2` is updated only after every peer finishes (`max_reflow == 0.0` bit-exact across correlated multi-peer frames).
2. **`P0-2` (Deterministic-Policy Unexecuted-Action Fixed-Origin Lock + Intact Executed Withdrawal)**:
   - `rt.h_act` is stored per action coordinate `[n_ch][k][ad]`. When a deterministic policy (`z_act == 0, u != 0`) executes only a subset of previously-seen actions (`isolate_det`), shared `V`, `h_reflex`, `ch_stats.origin` snap, and unexecuted `rls_d[a]` / `h_act[a]` stay **bit-exact untouched** (`0.0` drift on `D[0]` intercept, fixed-origin `Q[0]`, `query_fixed_origin_abs_pred(0)`, and `query_action_gate(0)`), while executed `rls_d[1]` and `h_act[1]` update and genuinely withdraw under white noise (`query_action_gate(1) < 0.25`).
   - `query_action_values_dt` requires `ch_stats[d].r2() > 0.05` inside `has_sens_ctrl`, eliminating spurious TD rollout leakage into unexecuted actions on IID bandits; origin snaps adjust existing assemblies' `rls_v[c].w[0] -= delta_o` so absolute origin predictions stay invariant.
3. **`P0-3` (Physical-Time TD Eligibility Decay, Explicit Missingness, & Explicit `terminal`)**:
   - `elig_j *= (td_gamma * td_lambda).powf(dt)` runs unconditionally on every `learn = true` step (including `reward = None`), decaying 128 reward-missing steps from `3.0` to `< 1e-12`.
   - `step_observe_masked_dt` and `step_transition_masked_dt` accept `&[Option<f64>]` and `terminal: bool`: missing channels (`None`) skip receptor/channel statistics updates and evolve complex poles via homogeneous autonomous decay; `terminal = true` sets `next_j_tot = 0.0`, settles the final transition, and resets transient traces via `reset_episode()` without wiping learned weights or consolidation masses.
4. **`P0-4` (Config Bounds & Versioned Integrity-Validated Checkpoints)**:
   - `CHECKPOINT_VERSION = 1`; `MetaPhaseConfig::{validate, clamped}` and `MetaPhasePoolAgent::try_new` reject out-of-range dimensions (`units_per_asm` outside `2..=15`, `obs_dim == 0`, `act_dim == 0`, `num_assemblies < 2`), `MetaPhasePoolAgent::new` safely clamps without panicking, and `from_bytes` runs full `validate_integrity()` (cleanly rejecting wrong versions or truncated diagonal `p` vectors).

---

## 2. Explicit Scientific Boundaries & Known Open Frontiers (Disclosed Verbatim)

1. **`SP3 PureNoise` Direct Action-Head Fluctuation**:
   - While `SP3 State-Only` achieves `0/24` false action alarms, `SP3 PureNoise` (`r ~ N(0, 1)`) still exhibits `~9–12/24` seeds crossing `val_rms > 0.02` even with the lateral bus turned off, due to finite-sample variance in direct action-contrast RLS readouts. Disclosed verbatim in `R140-3c` rather than hidden or threshold-hacked.
2. **`C3` 11-Step Occluded Timed-Intercept (`~47–55%`)**:
   - Continuous-time complex poles preserve cue identity across the 11-step blind interval, but closed-loop delayed-credit intercept remains at `~47–55%` (vs. `>= 70%` target). Disclosed verbatim in `R140-6d`.
3. **Why Dual-Moment Spatial Broadcast `(surprise_energy, signed_resid)` Is Retained**:
   - Controlled 24-seed ablation (`37-Energy` vs. `37-Pure` signed residual only) showed `37-Pure` collapses `ABC-XOR` from `8/24 (lC = 70.6%)` to `0/24 (lC = 53.6%)` because conjoining two random-sign residual pairs with 3-way XOR forms a degree-7 polynomial unsolvable in one bilinear dendritic hop without the local second-moment surprise energy already computed inside `h_reflex_sp`.
4. **Remaining Non-Local / Fixed Structural Choices**:
   - Global top-`k_active` ranking, greedy spatial-channel ownership assignment, fixed crystallization threshold (`64.0`), fixed `N_LAT_PASSES = 2`, and `O(d^2)` `MiniRls` per head remain. An `O(d)` centered diagonal-precision readout (`Stage 38` candidate) is intentionally deferred to a separate future stage pending diagnosis of its `C3` trade-off.
5. **Continuous-Time Subdivision Equivalence**:
   - Individual damped poles integrate analytically (`~3.3e-16` error across `1 x 1.0` vs. `4 x 0.25`), but the full coupled nonlinear network re-evaluates drives and gates at intermediate steps, so strict step-subdivision equivalence of the whole coupled system remains an open research dimension.
6. **Frozen Causal Evidence Scope**:
   - Targeted frozen `PeerLesion` ablations (`R140-2`) establish genuine reuse of previously crystallized assemblies across 2-hop spatial (`L0 -> L1 -> L2 -> L3`) and 2-hop utility (`U1 -> U2 -> U3`) chains, with double dissociation across paths, but remain bounded to finite depth and structured curricula rather than open-ended unbounded hierarchy formation.

---

## 3. Hard Architectural Invariants (`verify 7/7` + `isla-core 38/38`)

- `crates/isla-core` (`38/38` unit tests, zero `HashSet`/`VecDeque`, only `serde` + `serde_json` dependencies):
  - All `31/31` existing `UnifiedDynAgent` / `TakeoverController` / `CreditCalibrator` tests remain untouched and passing;
  - `7` new `meta_phase` tests enforce all 6 core invariants, `P0-1`, `P0-2`, `P0-3`, `P0-4`, 3-action permutation & mid-life `+100` shift recovery, and local homeostasis peer selection.
- `isla-lab verify` (**`7/7` PASS**):
  - Pillars `1..6` (`UnifiedDynAgent`, `TakeoverController`, `CreditCalibrator`) remain 100% untouched;
  - Pillar `7` (`verify/meta_phase.rs`, seeds `9130..=9138`) enforces read-only query & `PeerLesion` byte-identity, `learn = false` `model_bytes()` immutability, mid-run `to_bytes`/`from_bytes` byte-exact continuation, affine reward invariance (`< 1e-6`), 3-action crystal-bus permutation invariance (`< 1e-11`), `P0-1` bit-exact `0.0` same-frame reflow, `P0-2` bit-exact `0.0` deterministic-policy fixed-origin lock + executed withdrawal (`< 0.25`), `P0-3` 128-step `reward = None` eligibility decay (`< 1e-12`) + missingness (`None != Some(0.0)`) + `terminal` settling/reset, and `P0-4` config/checkpoint validation.

---

## 4. Pre-Registered 6-Experiment Confirmatory Suite (`R140-1`..`R140-6`, Unseen Seeds `32300..=32347`)

Evaluated ONCE on strictly unseen seeds **`32300..=32347`** in Commit 2 via `./target/release/isla-lab stage14_0` and recorded verbatim in `README.md`. Overall Stage 14.0 PASS requires ALL SIX gates (`R140-1..R140-6`) to pass.

### `R140-1`: P0-1..P0-4 Hard Contracts, 3-Action Bus Permutation, & Mid-Life `+100` Shift Recovery (`32300..=32347`, 48 Unseen Seeds)
- **1a [P0-1 Reflow]**: `ok == 48/48`, `max_reflow == 0.0` (bit-exact);
- **1b [P0-2 Deterministic `pi=[0,1]`]**: `lock_ok == 48/48`, `max_drift == 0.0` (bit-exact on `D[0]`, `Q[0]`, `abs_pred(0)`, `gate(0)`), `wd_ok >= 46/48` (`gate(1) < 0.25`);
- **1c [P0-3 Elig Decay / Missingness / Terminal]**: `ok == 48/48`;
- **1d [3-Action Permutation & Mid-Life `+100` Shift]**: `max_perm_err < 1e-11`, `midlife+100 >= 96.0%`, `>= 46/48` seeds `>= 90%`.

### `R140-2`: Multi-Hop Recursive Bootstrapping (`MB1` & `MB2`) + Frozen Path-Specific Causal Lesions (`32300..=32323`, 24 Unseen Seeds)
- **2a [`MB1` `L0 -> L1 -> L2(4-XOR) -> L3(5-XOR)`]**:
  - Online: `Full P3 late 5-XOR >= 85.0%`, paired `Full - UnrelL2 >= +25.0pp` with 95% bootstrap CI lower bound `> 0`;
  - Frozen `PeerLesion` double dissociation (256 held-out frames): `frozen_full >= 85.0%`, `frozen_full - cut_sp2sp >= 10.0pp`, `|frozen_full - 1pass| < 1.0pp`, `cut_all < 60.0%`;
- **2b [`MB2` `U1 -> U2 -> U3(4-XOR)`]**:
  - Online: `Full P3 2k 4-XOR >= 95.0%`, paired `Full - UnrelU2 >= +20.0pp` with 95% bootstrap CI lower bound `> 0`;
  - Frozen `PeerLesion` double dissociation (256 held-out frames): `frozen_full >= 95.0%`, `|frozen_full - cut_sp2sp| < 1.0pp`, `1pass < 60.0%`, `cut_all < 60.0%`.

### `R140-3`: Unsupervised Spatio-Temporal Predictive Coding (`SP1`..`SP4`, 24 Unseen Seeds `32300..=32323`)
- **3a [`SP1`]**: `ON Occ late >= 98.0%`, `Corrupted late >= 94.0%`, `ON Occ early - OFF Occ early >= +10.0pp`;
- **3b [`SP2` 20% Anomaly]**: `Norm >= 96.0%`, `Anom >= 70.0%`, `spR2(WN) < 0.05`;
- **3c [`SP3` Silence]**: `StateOnly bad == 0/24`, `val_rms <= 0.01`, `mean_gate <= 0.02`; `PureNoise` disclosed verbatim (not gated);
- **3d [`SP4` Continuous Offset]**: `early >= 62.0%`, `late >= 98.0%`.

### `R140-4`: High-Load Interference, Selective Routing, & Poison Recovery (`MB3`, `BA1`, `BA2`, 24 Unseen Seeds `32300..=32323`)
- **4a [`MB3` Interleaved Routing Amid 6 Distractors]**: `Bus=ON late1k >= 94.0%`, paired `ON - OFF >= +20.0pp` with 95% CI lower bound `> 0`;
- **4b [`BA1` 20+ Distractor Flood]**: `Indep 2k >= 84.0%`, `Needle 2k >= 58.0%`;
- **4c [`BA2` Mid-Life Poison + Revisit]**: `Ph2(C) >= 95.0%`, `Ph3-Poison late >= 98.0%`, `Ph4-Revisit late >= 98.0%`.

### `R140-5`: Continuous-Time Invariance, Drift Silence, & Unified Action Field (`CT1`, `CT2`, `CT4`, `U1`, `U2`, `U3`, 24 Unseen Seeds `32300..=32323`)
- **5a [`CT1`]**: `mean_R2(p, v, wave) >= 0.90` across all 4 clock regimes (`dt = 1.0, 0.5, 0.25`, jitter `[0.4, 1.6]`);
- **5b [`CT2` Zero-Shot Cross-`dt`]**: Single-clock (`dt = 1.0`) trained frozen transfer `>= 0.92` on `dt = 1.0`, unseen `dt = 0.5`, and unseen `jitter [0.5, 1.5]`;
- **5c [`U1` Exogenous AR(1) `rho = 0.90`]**: `actGate >= 0.5 <= 1.0%`, `dQ_RMS <= 0.03`;
- **5d [`U2` State-Only & 3-Act Biased Origin]**: `StateOnly_rms <= 0.01`, `3Act_Hit >= 97.0%`, `max|Q[0]| == 0.0` (bit-exact);
- **5e [`U3a` Continuous 1D Thrust & `CT4` Posterior Exploration]**: `U3a Ph1 >= 0.92`, `Ph2 >= 0.90`; `CT4 MeanR >= 0.68`, `spont(WN) > spont(calm) + 0.30`.

### `R140-6`: Unscheduled Embodied Recursive Bootstrapping (`ABC-1`, `ABC-2`, `ABC-XOR`) & `C3` Disclosure (24 Unseen Seeds `32300..=32323`)
- **6a [`ABC-1` Natural]**: `sustained OK >= 16/24`, `lC >= 80.0%`;
- **6b [`ABC-2` EqNorm]**: `sustained OK >= 16/24`, `lC >= 80.0%`;
- **6c [`ABC-XOR` Hidden Dual-Pair XOR]**: `sustained OK >= 4/24`, `lC >= 62.0%`;
- **6d [`C3` 11-Step Curtain Intercept]**: disclosed verbatim (not gated).

---

## 5. Stop Conditions & Rollback Line

- Any gate failure in `R140-1..R140-6` is recorded verbatim as `FAIL` in `README.md` (Commit 2) without post-hoc threshold edits, seed selection, or Commit 1 modifications.
- Rollback line: `b3e1b29` on `master` (Stage 13.10 frozen baseline; all `UnifiedDynAgent` code and `s13_0..s13_10` suites remain untouched).
