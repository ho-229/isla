# ISLA v2 Dynamics (Stage 13.0+: Unified 4-Pillar Dynamical Substrate)

ISLA v2 Dynamics is a backpropagation-free online learning prototype built around **four unified pillars** over a **single bounded gated bilinear unit equation** ($x_i^{t+1} = \mathrm{clamp}(x_i^t + \mathrm{clamp}(\alpha_i g_i^t, 0, 1)(x_j^t x_k^t - x_i^t), -1, 1)$):
1. **State Evolution**: single bounded gated bilinear equation (`K` micro-ticks) + simultaneous sensitivity `v_i`.
2. **Unified Fixed-Origin Future Prediction**: strictly linear `LinRls` heads in fixed raw coordinates $\phi = [1, c_1 x_1, \dots, c_m x_m]$ (zero cross-action coordinate drift) predicting immediate reward `r_core`, opt-in TD continuation `u_core` (`gamma > 0.0`), and shared next-observation vectors `obs_core[act][dim]` (`predict_obs = true`).
3. **Finite-Resource Structural Evolution**: `Propose != Validate` multi-channel nomination, conserved Kahan trophic credit backflow, dormant retention, and atomic cone GC.
4. **Real Experience vs. Compile-Time Read-Only Internal Rollout (`RolloutView<'a>`)**: shares the exact same state evolution equation and prediction heads while structurally forbidding self-crediting or mutation during imagination.

> **Frozen Archives (Strictly Read-Only)**:
> - **`v1` (`73249d7`)**: ISLA v1 (`RelGraph`, `VisualFrontend`, `SymbolCortex`, embodied demos).
> - **`archive/v2-symbolic` (`496e244`)**: Complete Stage 1–12.1 symbolic/relational/transducer/early-`DynAgent` codebase, `SPEC` files, and verbatim PASS/FAIL records.
> - **`archive/v2-stage12` (`16b6d66`)**: Complete Stage 12.2–12.8 unified-dynamics codebase, `verify 7/7`, `stage12_2..stage12_8` suites, `SPEC-STAGE12.2..12.8.md`, and verbatim PASS/FAIL records.
> - **`archive/probe-stage13-3-schur-shadow` (`e0232fe`)**: Archived exploratory Stage 13.3 Schur/Shadow probes (`P1`/`P2`/`P3`).
>
> **Authorship Disclosure**: The Rust codebase, tests, and technical specifications in this repository were primarily authored by Large Language Models (LLMs) under human direction covering research goals, architectural boundaries, and experimental design.

## Workspace Layout

- **`crates/isla-core`** (only `serde` + `serde_json` dependencies; zero `HashSet`/`VecDeque`):
  - `src/dynamics/mod.rs`: anonymous signed ports (`Src`, `SignedSrc`) and public re-exports.
  - `src/dynamics/unified/mod.rs`, `unified/readout.rs`, `unified/evo.rs`, `unified/rollout.rs`, `unified/latent.rs`, `unified/dormant.rs`, & `unified/org_shadow/{mod.rs, spawn.rs, tests.rs}`: `UnifiedDynAgent`, single-owner `RewardReadout` (`readout.rs`, opt-in `ActionEffectMode::{Off, BdK1LocalOrigin, BdK2OverlapOrigin}`, default `Off`), `RolloutView<'a>` (explicit `step_idx` read-boundary disabling un-advanced dormant reads in `Latent k >= 1`), `RolloutMode` (`ObsFed`, `Latent`, origin-frozen `Auto`), `RolloutStep` (`pred_obs: Option<Vec<f64>>`), directional external (`ext_active_ids = G_0`) vs. full latent (`active_ids = G_0 U L`) basis separation with per-target warm-start isolation, single compile-time-enforced external membership commit (`evo.rs::commit_ext_membership_transition` with per-step `ExtMembershipCommit` audit and zero unattributed deltas or duplicate entries), basis-invariant whole-organization scalar incumbent reliability `gamma_{S, a} in [0, 1]` (`y_cal = w_0 + gamma_{S, a}(y_raw - w_0)`, exact `GL(d)`-equivariant with calibration ON, replacing deleted per-slot `IncSlotCal`; opt-in raw readout `disable_incumbent_calibration`), unified symmetric prequential whole-organization transitions (`org_shadow/`: 100% unified external `G_0` admission/swap/contraction eliminating `FreeSlotJoin` when `enable_org_shadow = true`, twin-safe orthogonal evidence carryover `basis_r2_of_unit < 0.16` with scale-invariant ridge, raw-reward `prop.r_readout` alignment matching `eval_proposal_pre_update`, single `OrgProposal(S -> S')` over parsimony-adjusted net utility `Delta_U = Delta_ell - EPS_DIM * (|S'| - |S|)` with 3-state `Support`/`Oppose`/`Unknown` verdict, single-source-of-truth `planned_deploy_*_head` separation of `D_deploy_old` vs. `D_deploy_full`, `GL(d)`-invariant conditional exposure & raw reward-unit `act_pass` risk, SUB-2 unified external exit deleting legacy `stay_ext`/`obs_ch_stay`/`act_stay` with `Bypass = 0`, and Option B `1*lambda` baseline paired with Option A `2*lambda` control via `ProbeOverrides::double_contract_eps`), zero-variance guard on `Src::Outcome` sampling, fixed-origin dimensionless multi-target prediction (`r_core`, opt-in `u_core`, `obs_core`, `state_core`), opt-in consolidated dormant-memory learning geometry `M_u = (mu_0, P_0(eta))` (`dormant.rs`), grounded-target innovation discovery, per-usage-mode `(obs_channel, second_action)` interval compositional credit $G(\lambda) = 2\lambda A - \lambda^2 B$ ($\underline{G} \le G \le \overline{G}$) separating epistemic certification (`Compete`) from rational action (`Decision`), monotonic power-of-two `obs_scale`, per-candidate independent FWL projection (`UniUnit::phi_proj`), persistent behavioral protection (`act_proven`), Knuth `TwoSum` + Kahan exact-conserved trophic economy, and action-local origin-preserving contraction.
  - `src/dynamics/unified_rls.rs` & `src/dynamics/unified_stats.rs`: `UnifiedDynConfig` (including opt-in `enable_directional_forgetting`, `dormant_mode`, `disable_incumbent_calibration`, `enable_org_shadow`, `action_effect_mode`, and `ProbeOverrides::double_contract_eps`), `UnifiedDynStats` (including `last_org_commit: Option<OrgCommitAudit>`, `step_ext_transitions: Vec<ExtMembershipCommit>`, `ext_free_joins_total`, `ext_cone_evicts_total`), fixed-origin `LinRls` with covariant column rescaling, action-local rank-revealing Cholesky origin-preserving contraction (`contract_preserving_origin`, replacing deleted global-mean `contract_schur`), pinned-origin slope-subspace updates (`update_pinned_origin_with_mode_ex`), exact `(d_opt, d_deploy_old)` perturbation decomposition (`drop_perturbation_decomp`), and opt-in prior-capped Kulhavý directional forgetting, `KahanSum` (with exact `split_residual`), per-candidate `ProjCov`, `BlockStat` (pre-committed fixed-ESS block target + exact coupled joint second moment), `IntervalStat`, `CompositePolicy`, `CompositeCreditSnap`, shared `WeightedArmStat`, and `TwoArmStat`.
  - `src/dynamics/unified_nom.rs`: 340-line task-agnostic micro-step replay `Propose != Validate` nominator (ring-rotation-invariant, zero hardcoded discrete structural translators, `HistFrame::post_states`).
  - `src/dynamics/meta_phase/{mod.rs, units.rs, query.rs, step.rs, tests.rs}`: Stage 14.0 anonymous multi-hop local predictive-coding core (`MetaPhasePoolAgent`, `MetaPhaseConfig`, `MetaPhaseStats`, `PeerLesion`) with exact analytical ZOH continuous-time complex damped-pole receptors (`ReceptorBank`, explicit `Option<f64>` missingness), continuous-time `tau`-spectrum bilinear dendritic assemblies (`DendUnit` + `WorldAsm`), unified `V_0 + u^T D` + action-blind `J` readouts (`MiniRls`), zero-knob posterior exploration (`choose_action_vec_dt`), root-masked multi-hop spatial self-prediction (`val_dep`), anonymous synchronous Jacobi peer relaxation (`N_LAT_PASSES = 2`, zero `BusAuth` / `LatSender` / hardcoded 2-stage DAG / `f_auto`), receiver-side presynaptic-energy-gated homeostasis (`LAT_HOME_DEC`) & mature-only unborn-spine pruning (`LAT_UNBORN_DEC`), and all four P0 audit contracts (`P0-1` frame-start `sp_bus_x2` snapshot zero reflow, `P0-2` deterministic-policy unexecuted fixed-origin lock with intact executed withdrawal, `P0-3` unconditional physical-time TD eligibility decay + explicit `Option<f64>` missingness + explicit `terminal`, `P0-4` strict config bounds & versioned integrity-validated checkpoints).
  - `src/dynamics/takeover.rs`: `TakeoverController` reusing shared `WeightedArmStat` (contemporaneous randomized AB/BA paired trials/probation, `fb_step` clock, non-escalating `Incomplete` exit).
  - `src/dynamics/credit_cal.rs`: `CreditCalibrator` composing two native `UnifiedDynAgent(act_dim = 1)` instances over split-half unbiased gross Value of Verification.
- **`crates/isla-lab`**:
  - `src/lib.rs` & `src/embodied_l4.rs`: pure-stdlib deterministic parallel seed mapper `par_map_seeds` (`std::thread::scope`, `ISLA_THREADS` override, exact `0..N` bit-identical aggregation) and shared canonical embodied L4 world & controller harness (`L4TrainEnv`, `L4FutureEnv`, `L4Future`, `ControllerKind::{Raw, Cal, MpcH3, MpcH3PrefixReuse}`, `ExtLedgerStats`) used across development parity suites and Stage 13.10+ audits while leaving frozen historical `s13_0..s13_9` suites untouched.
  - `scripts/dev-quick`: fast isolated local dev-test runner (`target/isla-dev-fast`, `LTO=off`, incremental, `-D warnings`) for rapid iteration without altering `Cargo.toml` or formal release verification commands.
  - `tests/equiv_org_probe/`: permanent read-only equivalent-organization transformation probe (`T1–T5`) guarding basis permutation, duplicate split/merge diagnostics, `GL(d)` coordinate ladder (including `5. + Dormant(G)` at `<= 1e-12` under whole-org `gamma_{S, a}`), positive controls, and `P0-1`/`P0-2` dormant/latent boundaries.
  - CLI subcommands: `verify` (7 hard architectural invariant suites, including Stage 14.0 `meta_phase`), `stage13_0` (`31200..=31223`), `stage13_1` (`31300..=31323`), `stage13_2` (`31400..=31423`), `stage13_4` (`31600..=31647`), `stage13_5` (`31700..=31747`), `stage13_6` (`31800..=31847`), `stage13_7` (`31900..=31947`), `stage13_8` (`32000..=32047`), `stage13_9` (`32100..=32147`), `stage13_10` (`32200..=32247`), `stage14_0` (`32300..=32347`), and `all`.

## Quick Run

```bash
RUSTFLAGS="-D warnings" cargo test --release --workspace --offline -j 2 -- --test-threads=1
RUSTFLAGS="-D warnings" cargo build --release --offline -j 2 -p isla-lab
./target/release/isla-lab verify
./target/release/isla-lab stage13_0
./target/release/isla-lab stage13_1
./target/release/isla-lab stage13_2
./target/release/isla-lab stage13_4
./target/release/isla-lab stage13_5
./target/release/isla-lab stage13_6
./target/release/isla-lab stage13_7
./target/release/isla-lab stage13_8
./target/release/isla-lab stage13_9
./target/release/isla-lab stage13_10
./target/release/isla-lab stage14_0
```

## Stage 14.0 Confirmatory Status (`docs/SPEC-STAGE14.0.md`, Frozen at `6c5f351`, 48 Unseen Seeds `32300..=32347`)

Zero edits to `crates/isla-core/`, `crates/isla-lab/`, or `docs/SPEC-STAGE14.0.md` after freeze commit `6c5f351` (`94 passed; 0 failed; 13 ignored` release workspace tests including `isla-core 38/38`, `s14_0::dev_tests 4/4`, `equiv_org_probe 5/5`, and all existing Stage 13.0–13.10 dev tests with zero modifications to `UnifiedDynAgent` or historical `s13_0..s13_10`; `verify` **`7/7` PASS** including new 7th pillar `meta_phase` enforcing `P0-1..P0-4`, 3-action bus permutation, read-only `PeerLesion`, and checkpoint/affine contracts; `deslop-please: ok`; Stage 14.0 confirmatory summary: **`FAIL (3/6)`**, recorded verbatim without post-hoc threshold edits):

- `R140-1` (P0-1..P0-4 Hard Contracts, 3-Action Bus Permutation, & Mid-Life `+100` Shift Recovery, 48 Unseen Seeds `32300..=32347`): **FAIL**
  - `1a [P0-1 Reflow]`: **`ok = 48/48, max_reflow = 0.000e0`** (PASS — bit-exact zero same-frame reflow);
  - `1b [P0-2 DetPi]`: **`lock_ok = 48/48 (max_drift = 0.000e0), wd_ok = 48/48`** (PASS — bit-exact unexecuted origin lock + 48/48 executed withdrawal);
  - `1c [P0-3 Elig/Miss/Term]`: **`ok = 24/48` (FAIL)** — verbatim audit of frozen `s14_0/mod.rs` confirms a test-setup defect: after training `a_term` on `rw = (a == 1) == (o3[0] > 0)`, `1c` hardcoded a terminal step `u = [0, 1], r = +1.0` regardless of `o3[0]`, so on the ~50% (`24/48`) of seeds with `o3[0] == -1.0` the contradictory terminal reward triggered one legitimate `0.992x` consolidation-mass decay step before `reset_episode()`, failing `mass_post >= mass_pre` (whereas `elig_decayed < 1e-12`, `miss_ok`, and `term_elig == 0.0` held cleanly and are independently verified in `verify 7/7` and `isla-core 38/38`); preserved verbatim as `FAIL` without modifying Commit 1;
  - `1d [3ActPerm/+100]`: **`max_perm_err = 2.220e-16, midlife+100 = 100.00% (>=90%: 48/48)`** (PASS).
- `R140-2` (Multi-Hop Recursive Bootstrapping `MB1` & `MB2` + Frozen Path-Specific Causal Lesions, 24 Unseen Seeds `32300..=32323`): **PASS**
  - `2a [MB1 Full]`: `spR2(L1 = 0.999, L2 = 0.764)` | `P3 early = 57.6%, late = 90.8%` | `Unrel = 55.5%, NoBus = 52.1%` | **`Full - Unrel = +35.24pp [+27.88, +41.94] (24/0)`**;
  - `2a [MB1 FrozenLes]`: **`full = 92.19% | cut_sp2sp = 74.46% | 1pass = 92.19% | cut_all = 51.20%`** (exact path-specific double dissociation);
  - `2b [MB2 Full]`: `P3 1k = 80.5%, 2k = 99.9%` | `Unrel2k = 65.7%` | **`Full - Unrel = +34.21pp [+27.61, +40.34] (24/0)`**;
  - `2b [MB2 FrozenLes]`: **`full = 99.45% | cut_sp2sp = 99.45% | 1pass = 50.52% | cut_all = 49.51%`**.
- `R140-3` (Unsupervised Spatio-Temporal Predictive Coding `SP1`..`SP4`, 24 Unseen Seeds `32300..=32323`): **PASS**
  - `3a [SP1]`: **`ON Occ = 68.7%/99.9%, Corr = 52.5%/96.5%`** | `OFF Occ = 49.0%/65.8%`;
  - `3b [SP2 Anomaly]`: **`Norm = 99.4%, Anom = 70.6%, spR2(WN) = 0.0000`**;
  - `3c [SP3 Silence]`: **`StateOnly rms = 0.0012, gate = 0.0188, bad = 0/24`** | `PureNoise (disclosed) rms = 0.0152, bad = 7/24`;
  - `3d [SP4 Offset]`: **`early = 75.3%, late = 100.0%`**.
- `R140-4` (High-Load Interference, Selective Routing, & Poison Recovery `MB3`, `BA1`, `BA2`, 24 Unseen Seeds `32300..=32323`): **PASS**
  - `4a [MB3 Routing]`: **`ON = 52.1%/95.9%`** | `OFF = 50.0%/61.2%` | **`ON - OFF = +34.75pp [+26.41, +41.57] (23/1)`**;
  - `4b [BA1 20+ Flood]`: `latSnd = 20.0` | **`Indep = 57.4%/89.5% | Needle = 50.4%/58.5%`**;
  - `4c [BA2 Poison]`: **`Ph2(C) = 100.0% | Ph3-Poison = 100.0% | Ph4-Revisit = 100.0%`**.
- `R140-5` (Continuous-Time Invariance, Drift Silence, & Unified Action Field `CT1`, `CT2`, `U1`, `U2`, `U3`, `CT4`, 24 Unseen Seeds `32300..=32323`): **FAIL**
  - `5a [CT1]`: `dt=1.0: 0.953`, `dt=0.5: 0.955`, `dt=0.25: 0.957`, `jitter: 0.943` (PASS);
  - `5b [CT2 ZeroShot]`: `dt=1.0: 0.943` (PASS), **`dt=0.5: 0.915 < 0.92` (FAIL by `-0.005`)**, `jitter: 0.986` (PASS);
  - `5c [U1 AR(1) Drift]`: **`actGate >= 0.5 = 0.04%, dQ_RMS = 0.0147`** (PASS);
  - `5d [U2 State/3Act]`: **`StateOnly_rms = 0.0009 | 3Act_Hit = 99.94%, max|Q[0]| = 0.000e0`** (PASS);
  - `5e [U3/CT4 Cont]`: **`U3a Ph1 = 0.990, Ph2 = 0.982 | CT4 MeanR = 0.6918, spont(calm = 0.157, WN = 0.893)`** (PASS).
- `R140-6` (Unscheduled Embodied Bootstrapping `ABC-1`, `ABC-2`, `ABC-XOR` + `C3` Disclosure, 24 Unseen Seeds `32300..=32323`): **FAIL**
  - `6a [ABC-1 Natural]`: **`A = 60.3%, C = 2074.6, lC = 89.5%, OK = 22/24`** (PASS);
  - `6b [ABC-2 EqNorm]`: **`A = 53.0%, C = 1656.8, lC = 89.0%, OK = 21/24`** (PASS);
  - `6c [ABC-XOR Hidden]`: `A = 27.5%, C = 460.5, lC = 63.2%` (`>= 62.0%` PASS), **`OK = 2/24 < 4/24` (FAIL)**;
  - `6d [C3 Disclosed]`: **`Catch = 45.0% (>=70%: 0/24), ArrMAE = 0.320`**.
- **Key Scientific Conclusions & Honest Open Frontiers**:
  1. **Unseen-seed causal proof of recursive multi-hop bootstrapping**: `R140-2`, `R140-3`, and `R140-4` all passed cleanly on strictly unseen seeds `32300..=32323`, establishing `24/0` paired gains on both `MB1` (`+35.24pp`) and `MB2` (`+34.21pp`) with exact frozen `PeerLesion` double dissociation (`MB1: 92.19% -> 74.46% / 92.19% / 51.20%`; `MB2: 99.45% -> 99.45% / 50.52% / 49.51%`), zero same-frame reflow (`0.000e0`, `48/48`), bit-exact deterministic-policy unexecuted-origin protection (`0.000e0`, `48/48` + `48/48` withdrawal), machine-precision 3-action bus permutation (`2.220e-16`), and `100.00%` mid-life `+100` shift recovery (`48/48`);
  2. **Honest unseen-seed falsification of `ABC-XOR` robustness**: while `ABC-1` (`22/24`, `lC = 89.5%`) and `ABC-2` (`21/24`, `lC = 89.0%`) generalized cleanly to unseen seeds, hidden dual-pair XOR mode-cue bootstrapping (`ABC-XOR`, without `BusAuth`) dropped from `8/24` on dev seeds to **`2/24`** (`lC = 63.2%`) on unseen seeds, confirming high seed variance in unscheduled hidden-mode discovery;
  3. **Narrow `CT2` cross-clock miss (`0.915` vs. `0.920`), `R140-1c` test-setup defect, & open frontiers**: `CT2` zero-shot `dt = 0.5` transfer landed `0.005` shy of `0.92` (`dt = 1.0: 0.943`, `jitter: 0.986`), `R140-1c` remains `FAIL` verbatim due to the contradictory hardcoded terminal reward in frozen `s14_0/mod.rs`, and `SP3 PureNoise` (`7/24 bad`) & `C3` (`45.0%`) remain open frontiers alongside future `O(d)` local diagonal readouts (`Stage 38` candidate).

## Stage 13.10 Confirmatory Status (`docs/SPEC-STAGE13.10.md`, Frozen at `2a5fd04`, 48 Unseen Seeds `32200..=32247`)

Zero edits to `crates/isla-core/`, `crates/isla-lab/`, or `docs/SPEC-STAGE13.10.md` after freeze commit `2a5fd04` (`83 passed; 0 failed; 13 ignored` release workspace tests including `isla-core 31/31`, `equiv_org_probe 5/5`, `stage13_10_dev 4/4`, `stage13_3_diag 4/4`, `stage13_3_life 4/4`, `stage13_4_dir_probe 4/4`, with 3 additional superseded Stage 13.9 dev tests marked `#[ignore]` without altering assertions; `verify` **`6/6` PASS** including Stage 13.10 `1h` zero-`FreeSlotJoin`, bit-exact `BdK2OverlapOrigin` action-relabeling symmetry, and mid-carryover checkpoint/read-only isolation; `deslop-please: ok`; Stage 13.10 confirmatory summary: **`FAIL (4/6)`**, recorded verbatim):

- `R1310-1` (Single-Owner `RewardReadout` `Off / BdK1 / BdK2` Free-Slot `p^2`, Partial-Coverage Lock, & Action-Relabeling Symmetry, 48 Unseen Seeds `32200..=32247`): **PASS** (`max_cons = 0.00e0`)
  - `1a [Free-Slot Non-Zero-Mean p^2]`:
    - `Off`: `entered = 48/48, org_adds = 48, fj = 0, tail_MSE = 0.000079`;
    - `BdK1LocalOrigin`: `entered = 48/48, org_adds = 48, fj = 0, tail_MSE = 0.000034`;
    - `BdK2OverlapOrigin`: `entered = 48/48, org_adds = 48, fj = 0, tail_MSE = 0.000034`;
  - `1b [Full-Cap A0=16->stop]`: `Off`: `un_act = 48/48, swaps = 0/48, a0_drift = 0/48`; `BdK1LocalOrigin`: `un_act = 48/48, swaps = 41/48, a0_drift = 0/48`; `BdK2OverlapOrigin`: `un_act = 48/48, swaps = 39/48, a0_drift = 0/48`;
  - `1c [BdK2 Relabel 7.5%/92.5% Across Carryover]`: **`both = 48/48, mem_div = 0/48, max_|dQ| = 0.000e0, fj = 0`**.
- `R1310-2` (Orthogonal Carryover Adversarial Attacks & Scale Invariance, 48 Unseen Seeds `32200..=32247`): **PASS** (`max_cons = 0.00e0`)
  - `2a [Correlated Bystander rho in {0.00, 0.30, 0.38, 0.45, 0.70, 1.00}]`: ALL SIX levels **`u0_end = 48/48`**, **`u1_ever = 0/288`, `u1_end = 0/288`**;
  - `2b [1 Real Signal + 15 Pure Noise]`: **`u0_end = 48/48, noise_ever = 0/48, noise_end = 0/48`**;
  - `2c [Non-Zero-Mean Pure WN]`: **`ever_silent = 48/48, end_empty = 48/48, fj = 0, adds+sw = 0`**;
  - `2d [Reward Scale Invariance Across Carryover]`: `r = 1e-3x`: **`48/48` exact entry steps**, `max_|dpred| = 1.818e-15`; `r = 1e+3x`: **`48/48` exact entry steps**, `max_|dpred| = 1.720e-15`.
- `R1310-3` (Cold/Mature White-Noise Silence & `DEV135-6` Dormant Template Protection, 48 Unseen Seeds `32200..=32247`): **PASS** (`max_cons = 1.21e-16`)
  - `3a [Cold WN 4k, BdK2]`: **`ever_silent = 48/48, end_empty = 48/48, fj = 0, adds+sw = 0`**;
  - `3b [Mature WN 4k->4k, BdK2]`: `mean_G0 = 1.21 -> 0.25, fj = 0, wn_adds+sw = 1, wn_drops = 40`;
  - `3c [DEV135-6 Dormant WN Protection]`:
    - `Anisotropic`: **`fc = 0/48, react = 0/48, rw = 0/48, clr = 48/48, m32 = +0.2553`**;
    - `MetaLearned`: **`fc = 0/48, react = 0/48, rw = 0/48, clr = 47/48, m32 = +0.2374`**.
- `R1310-4` (Stage 13.9 Core Deployment Consistency Carry-Forward, 48 Unseen Seeds `32200..=32247`): **FAIL** (`max_cons = 0.00e0`)
  - `4a [gamma=0.8 PosShift Off & BdK2]`: BOTH **`swaps = 48/48, drift(R/Q/Obs) = (0/0/0)`** (PASS);
  - `4b [3-Act act_pass Risk]`: `amp = 0.15`: **`swaps = 0/48, a0_drift = 0/48`**; `amp = 0.95`: **`swaps = 48/48, by_act = 48/48, a0_drift = 0/48`** (PASS);
  - `4c [Terminal/Sparse]`: `term_obs_drops = 0/48` (PASS), **`sparse_1/8_dead_drops = 0/48` (FAIL)** — verbatim audit of frozen `s13_10/mod.rs:935` confirmed a test-setup error passing `fixed_seed = true` on `u2` (structurally immune from contraction); preserved verbatim as `FAIL` without modifying Commit 1.
- `R1310-5` (`Direct_X` & `Hist_X` Embodied Control, `BdK2`, 24 Unseen Seeds `32200..=32223`, 96 Lives): **PASS** (`max_cons = 2.16e-16`)
  - `[Direct_X | NAT_32_6    ]`: `R = 0.46089, A = 22.30%, win = [0.1906, 0.4559, 0.4811, 0.4864], p2(ever=0/24, end=0/24), fj = 0, add = 3.0, sw = 3.1, dr = 0.3`;
  - `[Direct_X | DIAG_POOL_P2]`: `R = 0.46345, A = 25.23%, win = [0.1779, 0.4598, 0.4840, 0.4903], p2(ever=12/24, end=12/24), fj = 0, add = 3.2, sw = 2.6, dr = 0.4`;
  - `[Hist_X   | NAT_32_6    ]`: `R = 0.46016, A = 21.75%, win = [0.1904, 0.4566, 0.4786, 0.4860], p2(ever=2/24, end=2/24), fj = 0, add = 2.9, sw = 2.7, dr = 0.2`;
  - `[Hist_X   | DIAG_POOL_P2]`: `R = 0.46423, A = 25.07%, win = [0.1804, 0.4601, 0.4838, 0.4915], p2(ever=11/24, end=11/24), fj = 0, add = 3.3, sw = 1.9, dr = 0.4`.
- `R1310-6` (Canonical Embodied `L4 -> {F1, F2, F3, F5, F6}` Paired `Off` vs. `BdK2` Zero-Bypass Audit, 24 Unseen Seeds `32200..=32223`, 240 Lives): **FAIL** (`max_cons = 4.63e-15`)
  - **`[Off]` (Default per-action `LinRls` + Unified `OrgShadow`-only + Carryover)**:
    - `Train = 0.87235` (`P1a = 0.563, P1b = 0.906, P2a = 0.524, P2b = 0.905, P3 = 0.827, P4 = 0.900, P5 = 0.934`);
    - `F1 = 0.81642 (w = 0.4314), F2 = 0.91386 (w = 0.7602), F3 = 0.50215, F5 = 0.70839 [20/24], F6 = 0.91055 (w = 0.8291)`;
    - **`MEAN4 = 0.83731, worst_seed = 0.73621`**;
    - **`Ledger`**: **`free_add = 0, org_add = 599, org_drop = 525, cone = 0, unattr = (0, 0), dup = 0`**;
  - **`[BdK2]` (`ActionEffectMode::BdK2OverlapOrigin` + Unified `OrgShadow`-only + Carryover)**:
    - `Train = 0.84101` (`P1a = 0.396, P1b = 0.758, P2a = 0.537, P2b = 0.908, P3 = 0.812, P4 = 0.904, P5 = 0.923`);
    - `F1 = 0.79137 (w = 0.4061), F2 = 0.91556 (w = 0.8463), F3 = 0.50215, F5 = 0.68420 [20/24], F6 = 0.89628 (w = 0.6985)`;
    - **`MEAN4 = 0.82185` (PASS `>= 0.820`), `F2 = 0.91556` (PASS), `F6 = 0.89628` (PASS), `worst_seed = 0.63712 < 0.720` (FAIL)**;
    - **`Ledger`**: **`free_add = 0, org_add = 574, org_drop = 436, cone = 0, unattr = (0, 0), dup = 0`**;
  - **Paired `(BdK2 - Off) MEAN4` on 24 unseen seeds**: **`-0.01545 +- 0.03208` (95% CI crosses zero, `BdK2` wins `12/24`)**.
- **Key Scientific Conclusion & Preserved Negative Findings**:
  1. **Unified `OrgShadow`-only admission (`free_add = 0`) + twin-safe orthogonal carryover + raw-reward proposal alignment generalizes cleanly across ALL three independent unseen L4 seed batches under default `ActionEffectMode::Off`**: `32200..=32223` (`R1310-6 Off`: `Train = 0.87235, MEAN4 = 0.83731, worst = 0.73621`), `32000..=32023` (`R138-5 ArmD`: lifted `0.7929 -> 0.8455`), and `31900..=31923` (`R137-4 Arm3b`: lifted `0.8321 -> 0.8453`), with zero bypasses, zero unattributed ledger deltas, and `0/96 Pk>10` on both `R138-6` and `R137-6`;
  2. **Unseen-seed falsification of `BdK2` L4 dominance**: Contrary to the 24-seed dev batch (`BdK2 MEAN4 = 0.8619`), on 24 strictly unseen L4 seeds `BdK2` did NOT beat default `Off` (`-0.01545 +- 0.03208`, `12/24` wins) and accounted for the entire `L4_Train` `P1a/P1b` lag (`0.396 / 0.758` vs. `Off`'s `0.563 / 0.906`) and lower worst-seed floor (`0.6371` vs. `0.7362`). `ActionEffectMode::Off` therefore stays the default while `BdK1LocalOrigin` / `BdK2OverlapOrigin` remain strictly opt-in (delivering clear quadratic non-zero-mean `p^2` swap gains in `R1310-1b`: `41/48` and `39/48` vs. `Off` `0/48`, and `R1310-5` `DIAG_POOL_P2 > NAT_32_6` on both worlds);
  3. **Preserved `R1310-4c` test-setup defect & pre-existing `o = 1e-3x` floor**: `R1310-4c` remains `FAIL` verbatim due to `fixed_seed = true` in `s13_10/mod.rs:935`; `o = 1e-3x` remains blocked by the pre-existing `obs_scale >= 1.0` floor.
- **Post-Stage 13.10 Historical Confirmatory Regression Checks on `2a5fd04` (All 9 Suites Verbatim)**:
  - `stage13_9` (`32100..=32147`): **`FAIL / PANIC`** — `R139-1a` (`6/6` arms `48/48` swaps, `0/0/0` drift) and `R139-1b` (`min_swaps = 24/24, 0/384` drift) PASS; `R139-1c` FAIL (`joined = 48/48, A0_orig_drift = 0/48`, `A0_pt_drift = 48/48` because `OrgShadow(AddSingle)` legitimately deploys Phase-1-learned `a=0` slopes rather than zero-initializing `a=0` as legacy `FreeSlotJoin` did); `R139-2` panicked at frozen `s13_9/mod.rs:459` on the pre-13.10 JSON key `r_heads` (unified into `r_readout`);
  - `stage13_8` (`32000..=32047`): **`FAIL (2/6)`** — `R138-3` PASS, **`R138-6` PASS improved to `0/96 Pk>10` (`MaxPk = 2.94 / 4.21`)**; **`R138-5 ArmD` jumped `0.7929 -> 0.8455`** (`F1=0.8466, F2=0.9112, F5=0.7027, F6=0.9216`, still FAIL on `F3Act=95.6%`); `R138-1/2/4` FAIL for the same Stage 13.9 baseline-lift / `Pair-B = 29/48` reasons;
  - `stage13_7` (`31900..=31947`): **`FAIL (2/6)`** — **`R137-5` FLIPPED TO PASS** (`Arm1_m32 = (+0.4876, +0.4762)`, `Arm3a_adp_m128 = +0.4387 vs +0.3936`), **`R137-6` PASS `0/96 Pk>10` (`MaxPk = 2.23`)**; **`R137-4 Arm3b` lifted `0.8321 -> 0.8453`** (`F1=0.8304, F2=0.9128, F5=0.7234, F6=0.9146`, FAIL on `F3Act`); `R137-1/2/3` FAIL (`Arm1a Pair-B = 37/48`, `Arm3a/3b Pair-B = 25/48`);
  - `stage13_6` (`31800..=31847`): **`FAIL (4/6)`** — `R136-1/2/4/6` PASS (`R136-2 4way = 30/48`, `R136-4 2/144 Pk>10`, `R136-6 WN = 48/48, Perm64 = 6.66e-16`); `R136-3` FAIL (`Pair-B = 25/48, 9EncAuto = 3/216`) and `R136-5` FAIL (`nonF3 = 0.8112, F5 = 18/24, F6 = 0.9080`);
  - `stage13_5` (`31700..=31747`): **`FAIL (5/6)`** — `R135-1..R135-5` ALL PASS verbatim; `R135-6` FAIL solely on disclosed pinned-origin `Intact m32 = +0.2090 / +0.2606 < +0.35`;
  - `stage13_4` (`31600..=31647`): **`FAIL (0/4)`** (`max_cons = 1.425e-15`, `S3 > S2 = 43..46/48`);
  - `stage13_2` (`31400..=31423`): **`FAIL (3/4)`** (`max_cons = 2.399e-16`) — `R132-2/3/4` ALL PASS verbatim; `R132-1` FAIL (`1c EmptyPool z = 10/24, bc = 9/24, raw = 68.65%, dec = 64.40%`);
  - `stage13_1` (`31300..=31323`): **`FAIL (1/4)`** — `R131-2` PASS; `R131-4` `Pair-B = 36/48, both_ok = 13/24, MPC = 0.0394`;
  - `stage13_0` (`31200..=31223`): **`FAIL (3/6)`** — `R130-1/4/6` PASS verbatim (`R130-6 6b` `SelfModel = (0.7611, 0.6237, 0.7613)` vs `ActionISLA = (0.7611, 0.5259, 0.7613)`).

## Stage 13.9 Confirmatory Status (`docs/SPEC-STAGE13.9.md`, Frozen at `eebb698`, 48 Unseen Seeds `32100..=32147`)

Zero edits to `crates/isla-core/`, `crates/isla-lab/`, or `docs/SPEC-STAGE13.9.md` after freeze commit `eebb698` (`77 passed; 0 failed; 10 ignored` release workspace tests including `isla-core 28/28`, `equiv_org_probe 5/5`, `stage13_9_dev 4/4`, `stage13_3_diag 4/4`, `stage13_3_life 4/4`, `stage13_4_dir_probe 4/4`, with 10 superseded pre-13.9 historical dev tests marked `#[ignore]` without altering assertions; `verify` **`6/6` PASS** including Stage 13.9 `1g` `gamma = 0.8` + partial-coverage `k_a0 = 16` bit-exact `R/Q/Obs` origin invariance & `D_deploy_old/D_deploy_full` audit; `deslop-please: ok`; `dormant.rs` strictly unchanged; Stage 13.9 confirmatory summary: **`PASS (6/6)`**, recorded verbatim):

- `R139-1` (Zero Coverage, Partial Coverage `k = 0/15/16/32`, Free-Slot Join, & Non-Zero `gamma = 0.8` Origin Invariance, 48 Unseen Seeds `32100..=32147`): **PASS** (`max_cons = 0.00e0`)
  - `1a [6 Opposite-Mean-Shift Arms × 48 = 288 Swaps]`: ALL SIX arms (`g=0.0 ±1 Neg/Pos`, `g=0.8 ±1 Neg/Pos`, `g=0.8 {0,1} Neg/Pos`): **`swaps = 48/48 (CapD = 48)`**, **`drift(R/Q/Obs) = (0/0/0)`**, bit-exact `q0: 0.5000->0.5000`, `0.4895->0.4895`, `-0.0058->-0.0058`;
  - `1b [16 Partial-Coverage Combos × 24 = 384 Branches]`: **`min_swaps = 24/24`**, **`total_drift(R/Q/Obs) = 0/384`**;
  - `1c [Shifted Free-Slot Join]`: **`joined = 48/48`**, **`A0_orig_drift = 0/48`**, **`A0_pt_drift = 0/48`**.
- `R139-2` (Validation == Deployment Pinned-Origin Lock & `D_deploy_old` vs. `D_deploy_full`, 48 Unseen Seeds `32100..=32147`): **PASS** (`max_cons = 0.00e0`)
  - `2a [Live Pinned-Origin Lock & Black-Box Audit]`: **`mm = 0/12,768`**, **`A0_dr = 0/48`**, **`A0_old_err = 0.00e0`**, `A1_old = 0.01276 (pw = 0.01294) << A1_full = 0.90538 (pw = 0.90545)`;
  - `2b [Geometric Decomposition]`:
    - `{0,1} y=0.9*x`: `sw = 48/48`, `opt = 0.2025 (th = 0.2025)`, `dep = 0.4061 (th = 0.4050)`, `max|err| = 0.00e0`;
    - `{0.2,1} y=-0.3+0.8*x`: `sw = 48/48`, `opt = 0.1024 (th = 0.1024)`, `dep = 0.3336 (th = 0.3328)`, `max|err| = 7.22e-16`;
    - `Shear S1 vs S2`: `both = 48/48`, `max|err| = 5.55e-17`, `max|S1-S2| = 8.48e-4`;
    - `Twins`: `sw = 48/48`, `max(opt, dep, pw) = 4.01e-16`.
- `R139-3` (Actual-Cost Swap Frontier, 3-Act `act_pass` Risk, Uncovered/Terminal Protection, & Behavioral Protection, 48 Unseen Seeds `32100..=32147`): **PASS** (`max_cons = 9.44e-16`)
  - `3a [{0,1} Frontier]`: Weak (`0.35`) `= 0/48`, Mid (`0.42`) `= 0/48`, Strong (`0.95`) `= 48/48` (`A0_orig_drift = 0/48` across all three);
  - `3b [3-Act act_pass Risk]`: Weak (`0.15`) `= 0/48 (by_act = 0)`, Strong (`0.95`) `= 48/48 (by_act = 48)` (`A0_orig_drift = 0/48`);
  - `3c [Protection]`: **`low_prob_drops = 0/240`**, **`term_obs_drops = 0/96`**, **`mixed_absent_drops = 0/48`**, **`sparse_1/8_dead_drops = 46/48`**;
  - `3d [Low-Exploration Behavioral Protection eps=0.01]`: `p1_prot = 35/48`, **`p2_same_id = 35/35`**, **`p2_acc = 0.9815`**, **`p3_prot = 0/48`**, `p3_B = 28/48`.
- `R139-4` (`DEV135-6` Four-Arm Honest Accountability & Non-WN Silent Return Parity, 48 Unseen Seeds `32100..=32147`): **PASS** (`max_cons = 5.38e-16`)
  - `4a [DEV135-6 4 Arms — Preserved Honest Trade-Off]`:
    - `B(1*lam) Aniso`: `m32 = +0.2403 (med = +0.2109, p10 = -0.0172) | fc = 0, react = 0, rw = 0/46, flip = 0/46 | clr = 44/48, endAct = 0.17, |w0| = 0.0449, P00 = 0.0015`;
    - `B(1*lam) Meta `: `m32 = +0.2614 (med = +0.2313, p10 = -0.0016) | fc = 0, react = 0, rw = 0/46, flip = 0/46 | clr = 44/48, endAct = 0.17, |w0| = 0.0417, P00 = 0.0015`;
    - `A(2*lam) Aniso`: `m32 = +0.2666 (med = +0.2547, p10 = -0.0016) | fc = 0, react = 0, rw = 0/45, flip = 0/45 | clr = 46/48, endAct = 0.08, |w0| = 0.0455, P00 = 0.0015`;
    - `A(2*lam) Meta `: `m32 = +0.2621 (med = +0.2313, p10 = +0.0000) | fc = 0, react = 0, rw = 0/46, flip = 0/46 | clr = 48/48, endAct = 0.00, |w0| = 0.0422, P00 = 0.0015`;
  - `4b [Non-WN 32-Step Silent Return, B Baseline]`: `adapt = false`: `Int = +0.3857, Rev = +0.3564, Prm = +0.3727`; `adapt = true`: `Int = +0.4401, Rev = +0.4191, Prm = +0.3698`.
- `R139-5` (Paired `B (1*lam)` vs. `A (2*lam)` Weak-Signal Retention, 4-Regime WN Clearance, & 4-Act Unbalanced, 48 Unseen Seeds `32100..=32147`): **PASS** (`max_cons = 0.00e0`)
  - `5a [0.9% R^2 Weak Signal]`: **`B` `ever_joined = 16/48, alive_end = 16/48, drops@1k = 0`** vs. `A` `ever_joined = 16/48, alive_end = 13/48, drops@1k = 1`;
  - `5b [4-Regime WN First-Clearance Distribution, 24,576-Step Budget]`: ALL 8 arms **`48/48` cleared**:
    - `Fixed RLS         `: `A med = 595 (p90 = 759, max = 983)` | `B med = 595 (p90 = 789, max = 983)`;
    - `Fixed RLS + DirFrg`: `A med = 567 (p90 = 724, max = 887)` | `B med = 567 (p90 = 724, max = 887)`;
    - `AdaptRLS          `: `A med = 855 (p90 = 2231, max = 2678)` | `B med = 1204 (p90 = 3735, max = 5831)`;
    - `AdaptRLS + DirFrg `: `A med = 855 (p90 = 2151, max = 2678)` | `B med = 1047 (p90 = 4263, max = 5767)`;
  - `5c [4-Act Unbalanced 85/5/5/5%]`: True law at A3 **`dropped = 0/48`** on ALL 4 arms (`B/A × fix/adapt`); Dead 8k: `B(fix) = 45/48, B(adapt) = 48/48, A(fix) = 48/48, A(adapt) = 48/48`.
- `R139-6` (Paired `B (1*lam)` vs. `A (2*lam)` Whole-Organism `L4 -> {F1, F2, F3, F5, F6}` Zero-Bypass Audit, F5 Aligned, 24 Unseen Seeds `32100..=32123`, 480 Lives): **PASS** (`max_cons = 1.31e-15`)
  - **`Bypass = 0/0`** across ALL 480 unseen lives (training and futures);
  - `WG = 0`:
    - `B(1*lam)`: `nonF3 = 0.8267 (F1=0.779, F2=0.894, F5=0.711[19/24], F6=0.923) | F3Act=100.0%, EndAct=4.54 | CapD=120/145, Epi=27/47, RiskOv=55/50 | Bypass=0/0`;
    - `A(2*lam)`: `nonF3 = 0.8343 (F1=0.785, F2=0.910, F5=0.729[20/24], F6=0.913) | F3Act=99.0%, EndAct=3.00 | CapD=112/100, Epi=36/75, RiskOv=85/97 | Bypass=0/0`;
    - **Paired `WG = 0 (B − A)`**: **`-0.0076 ± 0.0299` (95% CI, B wins `10/24`)**;
  - `WG = 1`:
    - `B(1*lam)`: `nonF3 = 0.8280 (F1=0.807, F2=0.895, F5=0.710[19/24], F6=0.901) | F3Act=100.0%, EndAct=4.75 | CapD=113/113, Epi=29/38, RiskOv=70/62 | Bypass=0/0`;
    - `A(2*lam)`: `nonF3 = 0.8208 (F1=0.770, F2=0.896, F5=0.693[19/24], F6=0.925) | F3Act=99.1%, EndAct=3.62 | CapD=96/142, Epi=20/62, RiskOv=91/98 | Bypass=0/0`;
    - **Paired `WG = 1 (B − A)`**: **`+0.0071 ± 0.0218` (95% CI, B wins `13/24`)**.
- **Explicit Scientific Boundaries & Preserved Negative Findings**:
  1. `DEV135-6` post-noise recovery `Intact m32` sits at `+0.2403..+0.2666` under full-lifecycle pinned-origin deployment with `dormant.rs` frozen (vs. pre-13.9 `+0.35..+0.45`, which partly benefited from cross-action `w[0]`/`P[0,0]` reset during contraction), while maintaining `0/48` false certs, `0/48` reactivations, `0` rewrites, and `0` sign flips;
  2. Option B (`1*lambda`) and Option A (`2*lambda`) represent a genuine trade-off rather than universal dominance: both `L4` paired CIs cross zero (`-0.0076 ± 0.0299` at `WG=0`, `+0.0071 ± 0.0218` at `WG=1`); B eliminates join-drop hysteresis (`16/16` vs. `13/16` on `0.9% R^2`), whereas A clears dead units faster under adaptive RLS (`med 855` vs. `1,047..1,204`, `max 2,678` vs. `5,767..5,831`) and keeps `L4 F3 EndAct` lower (`3.00..3.62` vs. `4.54..4.75`);
  3. Zero-reward hidden-velocity `Pair-B` sensitivity (`R138-4 29/48`, `R136-3 27/48`, `R131-4 37/48` vs. `R137-3 37/48 PASS`) and fixed-`lambda = 1.0` dead non-zero-mean clearance lag remain open frontiers.
- **Post-Stage 13.9 Historical Confirmatory Regression Checks on `eebb698` (All 8 Suites Verbatim)**:
  - `stage13_8` (`32000..=32047`): **`FAIL (2/6)`** — `R138-3` PASS (`WholeG Int=+0.4365/+0.4665`), `R138-6` PASS (`1/96 Pk>10`, `AdaptBth 0/48 MaxPk=2.94`); `R138-1` FAIL solely because SUB-2 lifted baseline `NoOrg Out=1` from `56.62% -> 74.54%` (matching `SymOrg Out=1 74.56%`); `R138-2` FAIL because SUB-2 clears `NoOrg_Can` (`48/48 -> 9/48`) and Option B clears `Evn3k/Can3k` slower at 3k steps (`10/48, 9/48`; `RealKeep=100%`, `GL(2) WholeG = 9.44e-16, flips = 0`); `R138-4` FAIL on `Pair-B = 29/48` (`4a/4b/4c` all PASS); `R138-5` FAIL (`F3Act = 99.8%` under Option B, `ArmD nonF3 = 0.7929`, `ArmB = 0.8276`).
  - `stage13_7` (`31900..=31947`): **`FAIL (2/6)`** — `R137-3` PASS (`Pair-B = 37/48 MAE=0.03909`, `3way=48/48, 4way=27/48`), `R137-6` PASS (**`0/96 Pk>10`**, `MaxPk = 5.08 / 2.64`); `R137-1/2/4/5` FAIL for the same SUB-2 baseline-lift (`Arm1b 1A = 73.60%` vs `Arm3b 74.27%`) and Option B 3k-step/`F3Act` reasons (`Arm3b nonF3 = 0.8321, F5 = 22/24`).
  - `stage13_6` (`31800..=31847`): **`FAIL (5/6)`** — `R136-1/2/4/5/6` ALL PASS (**`R136-4 0/144 Pk>10`** across all 3 regimes: `Default MaxPk = 5.26`, `AdaptRLS MaxPk = 3.16`, `AdaptBth MaxPk = 4.90`; `R136-5 nonF3 = 0.8038, F5 = 21/24`); `R136-3` FAIL (`Pair-B = 27/48`, `9EncAuto >0.1 = 3/216`).
  - `stage13_5` (`31700..=31747`): **`FAIL (5/6)`** — `R135-1..R135-5` ALL PASS verbatim (`R135-5` Matched `m32 = +0.0397`, `9-Cell Eq = +0.0044`, `0/576` first-step changed); `R135-6` FAIL solely on the disclosed pinned-origin `Intact m32 = +0.2550 / +0.2600 < +0.35` (`0/48` false certs/react/rewrites/sign flips).
  - `stage13_4` (`31600..=31647`): **`FAIL (0/4)`** (`max_cons = 1.604e-15`) — `DirFrg` preserved **`0/48 Pk>10`** (`AdaptRLS MaxPk = 2.58`, `AdaptBth MaxPk = 2.41 / 6.53`) and **`0/48` chatter** on `R134-3` (`100% P3_C1Nat`), while `AdaptRLS DirFrg MeanR = 0.8180`, `R134-3` Scalar chatter (`3/48, 5/48`), and `R134-4` elevated `S2` (`86.0%`, `S3>S2 = 44-46/48`) failed legacy gates.
  - `stage13_2` (`31400..=31423`): **`FAIL (3/4)`** (`max_cons = 1.149e-16`) — `R132-2/3/4` ALL PASS verbatim (`0/120` collider, `0/96` Bernoulli, `0/24` `B_ever_lost`, `24/24` paused); `R132-1` FAIL solely on `1/144` linear `Auto > 0.1` (`1x [-1,1]`), while `1c EmptyPool` recovered to **`z = 15/24, bc = 13/24, raw = 77.15%, dec = 70.82%`**.
  - `stage13_1` (`31300..=31323`): **`FAIL (1/4)`** — `R131-2` PASS (`>0.1 = 2/216, worst = 0.26177`); `R131-1` FAIL solely on superseded `1a` pre-13.9 global-mean intercept drift (`5.771e-2`, while `168/168` WN PASS); `R131-3` FAIL (`p2_s1 = 18/24, p3_B = 17/24`; `3a'` `diff = 0`, `3c` `0/24 & 24/24` PASS); `R131-4` FAIL (`Pair-B = 37/48, both_ok = 14/24`, `MPC = 0.0393`).
  - `stage13_0` (`31200..=31223`): **`FAIL (3/6)`** — `R130-1/4/6` PASS (`24/24` fixed-origin, `+0.01182 24/24`, `0/24` null); `R130-2` FAIL because both `Default` (`24/24`) and `Trophic-OFF` (`24/24`) solved 4-bit `abcd`; `R130-3` FAIL (`72/72` WN PASS, `p2_zero = 14/24` under slower Option B clearance, `same_id = 23/24`); `R130-5` FAIL (`5a 0/24 & 24/24`, `5b M127 +0.00508/+0.01298, Xor-M63 +0.05232/+0.01307`).

## Stage 13.8 Confirmatory Status (`docs/SPEC-STAGE13.8.md`, Frozen at `c241cea`, 48 Unseen Seeds `32000..=32047`)

Zero edits to `crates/isla-core/`, `crates/isla-lab/`, or `docs/SPEC-STAGE13.8.md` after freeze commit `c241cea` (`81/81` release workspace tests PASS including `isla-core 26/26`, `equiv_org_probe 5/5`, `stage13_0..8_dev`, `stage13_3_diag`, `stage13_3_life`, `stage13_4_dir_probe`; `verify` **`6/6` PASS** including Stage 13.8 dynamic `Rot45`/`Shear` `GL(2)` equivariance with whole-org `inc_gamma` ON and unified `OrgProposal(Swap)` fixed-origin isolation; `deslop-please: ok`; **true architectural subtraction** in `crates/isla-core/src/`: `1,319 insertions(+), 1,430 deletions(-)` = net **`-111` total lines** including `+171` new unit test lines / **`-282` net production lines**, deleting per-slot `IncSlotCal` and the ~490-line per-unit 1D `w_swap` system; Stage 13.8 confirmatory summary: **`PASS (6/6)`**, recorded verbatim):

- `R138-1` (Elimination of Stage 13.7 Add/Drop Self-Cancellation: `1A` 4u/Empty, `1B` Synergy/WN, 48 Unseen Seeds `32000..=32047`): **PASS** (`max_cons = 1.83e-16`)
  - `NoOrg  Out=1`: `1A_4u = 56.62% (add=0, drop=0)` | `1A_Emp = 66.40% (add=0, drop=0)` | `1B_Syn = 79.24%` | `WN_FA = 0/48`;
  - `SymOrg Out=0`: `1A_4u = 49.95% (add=0, drop=0)` | `1A_Emp = 49.95% (add=0, drop=0)` | `1B_Syn = 95.66%` | `WN_FA = 0/48`;
  - **`SymOrg Out=1`**: **`1A_4u = 74.56% (add=49, drop=2)`** (`+17.94 pp` vs. `NoOrg`, eliminating Stage 13.7's `-6.8 pp` add/drop self-cancellation) | `1A_Emp = 66.09% (add=4, drop=16)` *(reversing Stage 13.7's empty-pool regression; autonomous 4-hop synthesis from empty pool honestly remains open)* | **`1B_Syn = 95.66%`** | **`WN_FA = 0/48`**.
- `R138-2` (`CE-1` Duplicate Immortality Resolution, Absent-Channel Safety, & `GL(2)` Equivariance WITH Whole-Org `inc_gamma` Calibration ON, 48 Unseen Seeds `32000..=32047`): **PASS** (`max_cons = 0.00e0`)
  - `2a`: `NoOrg_Can = 48/48` -> **`SymOrg+WholeG`**: `Evn3k = 0/48`, **`Can3k = 1/48`**, **`RealKeep = 100.00%`**, **`EmpWN = 48/48`**, **`AbsDrop = 0/48`**;
  - `2b [GL(2) Rot45 + Shear WITH Whole-Org Gamma ON]`: **`max_q_diff = 9.44e-16`, `flips = 0`, `min_gamma = 0.000`**.
- `R138-3` (Restoration of 32-Step Unannounced Silent Return `A -> B -> A` WITHOUT `IncSlotCal`, 48 Unseen Seeds `32000..=32047`): **PASS** (`max_cons = 9.14e-16`)
  - `adaptRLS = false, DirFrg = false`:
    - `NoGamma+SymOrg`: `Int = +0.1445/+0.2062`, `Rev = +0.1951/+0.2181`, `Prm = +0.0407/+0.0678`;
    - **`WholeGamma+SymOrg`**: **`Int = +0.5203/+0.6692`**, **`Rev = +0.5153/+0.6675`**, **`Prm = +0.3260/+0.5992`**;
  - `adaptRLS = true, DirFrg = true`:
    - `NoGamma+SymOrg`: `Int = +0.1978/+0.3751`, `Rev = +0.2386/+0.3901`, `Prm = +0.1128/+0.4489`;
    - **`WholeGamma+SymOrg`**: **`Int = +0.5106/+0.6766`**, **`Rev = +0.5151/+0.6611`**, **`Prm = +0.3944/+0.6490`**.
- `R138-4` (Full-Basis `OrgProposal(Swap)` Integrity Replacing Deleted 1D `w_swap` & Hidden-Velocity `Pair-B`, 48 Unseen Seeds `32000..=32047`): **PASS** (`max_cons = 3.57e-17`)
  - `4a [80/20 Swap Bias]`: **`weak_mis_swap = 0/48`**, **`strong_upgrade = 48/48`**;
  - `4b [Clone vs Novel Swap]`: **`clone_swaps = 0/48`**, **`novel_swaps = 48/48`**;
  - `4c [Lyapunov 36% -> 81% Swap]`: **`p2_s1 = 42/48`**, **`mean_swaps = 1.33`**;
  - `4d [Zero-Reward Pair-B]`: `NoOrg Out=0 = 33/48 (MAE 0.04023)` | **`SymOrg Out=0 = 35/48 (MAE 0.03948)`** | **`SymOrg Out=1 = 35/48 (MAE 0.03948, bit-exact Out=0 == Out=1)`**.
- `R138-5` (Whole-Organism `L4 -> {F1, F2, F3, F5, F6}` 4-Arm Same-Seed Comparison, 24 Unseen Seeds `32000..=32023`, 480 Lives): **PASS** (`max|bf| = 21.669`, `Stale = 3.6e-15`, `max_cons = 2.06e-15`)
  - `ArmA (WholeG NoOrg  0)`: `F1 = 0.7697, F2 = 0.8922, F5 = 0.6938 (16/24), F6 = 0.8883 | nonF3 = 0.8110, F3Act = 96.1%, RawDis = 13.28% | |bf| = 21.67, Stale = 1.2e-15`;
  - `ArmB (NoG    SymOrg 1)`: `F1 = 0.7955, F2 = 0.9140, F5 = 0.7208 (17/24), F6 = 0.9269 | nonF3 = 0.8393, F3Act = 64.5%, RawDis = 14.19% | |bf| = 18.99, Stale = 0.0e0`;
  - **`ArmC (WholeG SymOrg 0)`**: `F1 = 0.7690, F2 = 0.9100, F5 = 0.7086 (18/24), F6 = 0.9031 | nonF3 = 0.8227, F3Act = 62.3% (-33.8 pp vs. ArmA), RawDis = 14.20% | |bf| = 9.21, Stale = 6.7e-16`;
  - **`ArmD (WholeG SymOrg 1)`**: **`F1 = 0.8046, F2 = 0.8813, F5 = 0.7344 (20/24), F6 = 0.9316 | nonF3 = 0.8380, F3Act = 65.6% (-30.5 pp vs. ArmA), RawDis = 13.77% | |bf| = 5.85, Stale = 3.6e-15`**.
- `R138-6` (Multi-Regime Continuous Stability Under `DirFrg + WholeGamma + SymOrg`, 48 Unseen Seeds `32000..=32047` × 2 = 96 Lives): **PASS** (`total_pk10 = 1/96`, `rls_pk10 = 0/48`, `max_cons = 1.49e-15`)
  - **`AdaptRLS DirFrg+WholeG+SymOrg`**: **`MeanR = 0.8567, P10 = 0.8206, Min = 0.7760 | Pk>1 = 16/48, Pk>10 = 0/48, MaxPk = 4.27`**;
  - **`AdaptBth DirFrg+WholeG+SymOrg`**: **`MeanR = 0.8602, P10 = 0.8179, Min = 0.7954 | Pk>1 = 18/48, Pk>10 = 1/48, MaxPk = 75.00`**.
- **Post-Subtraction Historical Confirmatory Regression Checks on `c241cea` (Verbatim)**:
  - `stage13_7` (`31900..=31947`): `5/6` — **`R137-4` flipped `FAIL -> PASS`** (`Arm3a nonF3 0.8014 -> 0.8256, F3Act 85.1% -> 66.9%`; `Arm3b nonF3 0.8271 -> 0.8453, F3Act 80.3% -> 61.7%`), `R137-1 1A_4u` rose `71.00% -> 74.27%`, `R137-3 Pair-B` rose `41/48 -> 42/48 (MAE 0.03911)`, `R137-6` dropped `1/96 -> 0/96 Pk>10 (MaxPk 9.42)`; `R137-5` flipped to `FAIL` solely because the disabled-calibration `NoG` `Arm3a - Arm2a` `m128` delta narrowed to `+0.0179 < +0.03` under symmetric positive-proof contraction (while `WholeG Arm1a` passed cleanly at `+0.4987/+0.4937`).
  - `stage13_6` (`31800..=31847`): **improved `4/6 -> 5/6`** — **`R136-4` flipped `FAIL -> PASS`** (`total_pk10 = 1/144`, `Default 1/48`, `AdaptRLS 0/48`, `AdaptBth 0/48`), `R136-5 F5` rose `14/24 -> 20/24 (0.7348)`, `R136-3` remained `FAIL` (`Pair-B = 32/48`).
  - `stage13_5` (`31700..=31747`): **`PASS (6/6)`** preserved verbatim (`R135-1 w_mem med = 0.9503`, `R135-2..R135-6` all PASS even without `IncSlotCal` or 1D `w_swap`).
  - `stage13_4` (`31600..=31647`): `2/4` (`R134-1=PASS [0/48 Pk>10 on AdaptRLS & AdaptBth DirFrg]`, `R134-3=PASS`, `R134-2=FAIL`, `R134-4=FAIL`; unchanged from Stage 13.6 post-teardown baseline).
  - `stage13_2` (`31400..=31423`): `3/4` (`R132-2/3/4=PASS`, `R132-1=FAIL [1b Auto>0.1=1/144, 1c z=10/24 bc=8/24]`; unchanged from Stage 13.6 baseline).
  - `stage13_1` (`31300..=31323`): `3/4` (`R131-1=PASS`, `R131-2=PASS [>0.1=1/216]`, `R131-4=PASS [Pair-B=20/24, MPC=0.0394]`; `R131-3` flipped to `FAIL` under unified `OrgProposal(Swap)` vs. deleted 1D `w_swap`: `3a=22/24 swaps=1.50`, `3a'=24/24`, `3c=0/24 & 24/24`, `3b p1_prot=14/24, p2_same_id=14/14, p3_prot=0/24, p3_B=18/24`).
  - `stage13_0` (`31200..=31223`): `4/6` (`R130-1/3/4/6=PASS`, `R130-2/5=FAIL`; unchanged from Stage 13.6 baseline).

## Stage 13.7 Confirmatory Status (`docs/SPEC-STAGE13.7.md`, Frozen at `92396bb`, 48 Unseen Seeds `31900..=31947`)

Zero edits to `crates/isla-core/`, `crates/isla-lab/`, or `docs/SPEC-STAGE13.7.md` after freeze commit `92396bb` (`73/73` release workspace tests PASS including `isla-core 22/22`, `equiv_org_probe 5/5`, `stage13_0..7_dev`; `verify` **`6/6` PASS** including Stage 13.7 `OrgShadow` unexecuted-origin, read-only `RolloutView`, `learn=false`, & mid-shadow checkpoint invariants; `deslop-please: ok`; Stage 13.7 confirmatory summary: **`FAIL (5/6)`**, recorded verbatim without post-hoc threshold edits):

> **Exact Root Cause of `R137-4` `FAIL` (Kept Verbatim)**: `Arm3b (NoG + OrgShadow, Out=1)` passed EVERY sub-gate and led ALL FOUR arms (`nonF3 = 0.8271` vs. `Arm1a = 0.8083` and `Arm2a = 0.7955`; `F1 = 0.7519`, `F2 = 0.8928`, `F5 = 0.7411 [20/24]`, `F6 = 0.9225`, `F3Act = 80.3%` [`-8.3 pp` vs. `Arm1a 88.6%`], `Max|bf| = 19.59`, `Stale = 0.0e0`). **However**, `Arm3a (NoG + OrgShadow, Out=0)` — without `inc_slots` AND without `Src::Outcome` — fell `0.0036` shy of `nonF3 >= 0.805` (`0.8014`, dragged by `F1 = 0.6941` despite `F5 = 0.7564 [23/24]`) and achieved `F3Act = 85.1%` (`-3.5 pp` vs. `Arm1a 88.6%`, short of the `-5.0 pp` gate). Note that on `F1:ShiftInert` alone, `Arm3b` (`0.7519`) remained below Stage 13.6 `Arm1a` (`0.7840`) while recovering `+0.0578` over `Arm3a` (`0.6941`); `Arm3b`'s 4-world mean lead (`0.8271` vs. `0.8083`) was driven primarily by `F5` (`0.7411` vs. `0.6602`) and `F6` (`0.9225` vs. `0.8986`), and `R137-4` did not include a standalone `Arm2b (NoG, Out=1)` arm to isolate `OrgShadow` from `Src::Outcome`. Per strict pre-registration discipline, Commit 1 and all thresholds remain untouched and **`FAIL (5/6)`** is recorded verbatim.

- `R137-1` (Historical Reliability Frozen-Weight State Adaptation & Zero-Marginal Synergy, 48 Seeds `31900..=31947`): **PASS** (`max_cons = 1.98e-16`)
  - `1A (Stay/Flip Markov eps=0.20, p_sw=1/64, 4 ordinary units in pool, ZERO fixed active, FROZEN test; Fix2 = 74.27%, Bayes = 75.25%)`:
    - `Arm1a / Arm2a / Arm3a (Out=0)`: `4u = 49.88%`, `Emp = 49.88%`;
    - `Arm1b / Arm2b (13.6/NoG, Out=1)`: `4u = 57.03%`, `Emp = 65.82%`;
    - **`Arm3b (OrgS, Out=1)`**: **`4u = 71.00%`** (`+13.97 pp` vs. `Arm1b`, exceeding 2-step lag `68.0%`), `Emp = 64.93%` *(empty-pool 4-hop autonomous discovery honestly remains open)*.
  - `1B (Zero-marginal cancelling synergy Q = s*(2z - 1) + pure WN control)`:
    - `Arm1a/1b/2a/2b`: `Syn = 80.28%`, `WN_FA = 0/48`;
    - **`Arm3a / Arm3b`**: **`Syn = 92.46%`** (`+12.18 pp`), **`WN_FA = 0/48`**.
- `R137-2` (`CE-1` Duplicate Immortality Resolution, Absent-Channel Safety, & `GL(d)` `Rot45`/`Shear`, 48 Seeds `31900..=31947`): **PASS** (`max_cons = 0.00e0`)
  - `Arm1a (13.6)`: `Evn3k = 0/48`, **`Can3k = 48/48`**, `RealKeep = 100.00%`, `EmpWN = 48/48`, `AbsDrop = 0/48`;
  - **`Arm3a / Arm3b (OrgS)`**: `Evn3k = 0/48`, **`Can3k = 0/48`** (`48/48 -> 0/48`), **`RealKeep = 100.00%`**, **`EmpWN = 48/48`**, **`AbsDrop = 0/48`**;
  - `2c [GL(d) Rot45 + Shear Reversal Stress, 24 unseen seeds]`: **`max_calG_diff = 4.44e-16`, `flips = 0`**.
- `R137-3` (Hidden Velocity `Pair-B` & 3/4-Way Parity Under Outcome Control, 48 Seeds `31900..=31947`): **PASS** (`max_cons = 8.50e-16`)
  - `3a`: `Arm1a = 40/48 (MAE 0.03915)` | **`Arm3a = 41/48 (MAE 0.04083)`** | **`Arm3b = 41/48 (MAE 0.04083, bit-exact Out=0 == Out=1)`**;
  - `3b (Arm3a)`: **`3way = 48/48`**, **`4way = 31/48`**.
- `R137-4` (Whole-Organism `L4 -> {F1, F2, F3, F5, F6}` 4-Arm Same-Seed Comparison, 24 Seeds `31900..=31923`, 480 Lives): **FAIL** (`max|bf| = 29.929`, `Stale = 0.0e0`, `max_cons = 1.58e-15`)
  - `Arm1a (13.6 Out=0)`: `F1 = 0.7840, F2 = 0.8904, F5 = 0.6602 (16/24), F6 = 0.8986 | nonF3 = 0.8083, F3Act = 88.6%, RawDis = 15.70% | |bf| = 13.66`;
  - `Arm2a (NoG  Out=0)`: `F1 = 0.7063, F2 = 0.8776, F5 = 0.7141 (20/24), F6 = 0.8840 | nonF3 = 0.7955, F3Act = 90.3%, RawDis = 14.02% | |bf| = 18.67`;
  - `Arm3a (OrgS Out=0)`: `F1 = 0.6941, F2 = 0.8747, F5 = 0.7564 (23/24), F6 = 0.8805 | nonF3 = 0.8014` *(failed `>= 0.805`)*, `F3Act = 85.1%` *(failed `<= 83.6%`)*, `RawDis = 15.22% | |bf| = 29.93`;
  - **`Arm3b (OrgS Out=1)`**: **`F1 = 0.7519, F2 = 0.8928, F5 = 0.7411 (20/24), F6 = 0.9225 | nonF3 = 0.8271, F3Act = 80.3%, RawDis = 15.30% | |bf| = 19.59`**.
- `R137-5` (Honest Accountability on 32-Step Unannounced Dormant Silent Return `A -> B -> A`, 48 Seeds `31900..=31947`): **PASS** (`max_cons = 3.62e-16`)
  - `adaptRLS = false`: `Arm1a` `Int = +0.5070/+0.6729, Rev = +0.4961/+0.6794, Prm = +0.2757/+0.5862` vs. `Arm2a` `+0.1221/+0.2146, +0.1727/+0.2424, +0.0137/+0.0938` vs. `Arm3a` `+0.1087/+0.2087, +0.1626/+0.2164, +0.0129/+0.0641` vs. `Arm3b` `+0.1146/+0.2226, +0.1558/+0.2198, +0.0135/+0.0845`;
  - `adaptRLS = true, DirFrg = true`: `Arm1a` `Int = +0.5020/+0.6589, Rev = +0.5011/+0.6663, Prm = +0.3403/+0.6313` vs. `Arm2a` `m128 mean = +0.3837` (`+0.1838/+0.3675, +0.1955/+0.3666, +0.0654/+0.4170`) vs. **`Arm3a` `m128 mean = +0.4154 (+0.0317 vs. Arm2a)`** (`+0.2085/+0.3867, +0.2118/+0.3985, +0.0693/+0.4611`) vs. `Arm3b` (`+0.2002/+0.3741, +0.2174/+0.3871, +0.0627/+0.4323`).
- `R137-6` (Multi-Regime Continuous Stability Under `DirFrg + Unified OrgShadow`, 48 Seeds `31900..=31947` × 2 = 96 Lives): **PASS** (`total_pk10 = 1/96`, `rls_pk10 = 0/48`, `max_cons = 1.67e-15`)
  - **`AdaptRLS DirFrg+OrgS`**: **`MeanR = 0.8724, P10 = 0.7938, Min = 0.7370 | Pk>1 = 11/48, Pk>10 = 0/48, MaxPk = 3.53`**;
  - **`AdaptBth DirFrg+OrgS`**: **`MeanR = 0.8833, P10 = 0.8129, Min = 0.7518 | Pk>1 = 15/48, Pk>10 = 1/48, MaxPk = 19.26`**.
- **Historical Confirmatory Regression Checks on `92396bb`**:
  - **ALL SIX historical confirmatory suites (`stage13_6`, `stage13_5 [6/6 PASS]`, `stage13_4`, `stage13_2`, `stage13_1`, `stage13_0`) are 100% BIT-EXACT vs. `99ec952`** (zero silent regressions).

## Stage 13.6 Confirmatory Status (`docs/SPEC-STAGE13.6.md`, Frozen at `99ec952`, 48 Unseen Seeds `31800..=31847`)

Zero edits to `crates/isla-core/`, `crates/isla-lab/`, or `docs/SPEC-STAGE13.6.md` after freeze commit `99ec952` (`67/67` release workspace tests PASS including `isla-core 19/19`, `equiv_org_probe 5/5`, `stage13_0..6_dev`; `verify` **`6/6` PASS** including Stage 13.6 `G_0/L` separation invariant; `deslop-please: ok`; Stage 13.6 confirmatory summary: **`FAIL (4/6)`**, recorded verbatim without post-hoc threshold edits):

> **Exact Root Causes of `R136-3` and `R136-4` `FAIL` (Kept Verbatim)**:
> - `R136-3`: 9-encoding `Auto` rollout (`>0.1 = 2/216 <= 2/216`, `maxErr = 0.1095`), closed-loop MPC (`MAE = 0.04035 <= 0.050`), and `Copy(p_t)` leak immunity (`0/48 <= 2/48`) all passed, **but** zero-reward hidden-velocity `Pair-B both_ok = 31/48` fell short of the pre-registered `>= 36/48` gate (while `R131-4` on `31300..=31323` recovered to `19/24` / `43/48` hits).
> - `R136-4`: `AdaptRLS DirFrg` (`MeanR = 0.8768, Pk>10 = 0/48, MaxPk = 3.75`), `AdaptBth DirFrg` (`MeanR = 0.8672, Pk>10 = 1/48, MaxPk = 321.08`), and total severe peaks (`4/144 <= 5/144`) passed, **but** `Default DirFrg` recorded `Pk>10 = 3/48` (`MaxPk = 31.64`), exceeding the pre-registered `def_pk10 <= 1/48` gate.
> - Per strict pre-registration discipline, Commit 1 and all thresholds remain untouched and **`FAIL (4/6)`** is recorded verbatim.

- `R136-1` (Directional Credit Isolation `G_0/L` & Full-Cap Swap Integrity, 48 Seeds `31800..=31847`): **PASS** (`max_cons = 0.00e0`)
  - `ext_iso = 48/48`, `lat_iso = 48/48` (exact `0.0` cross-target warm-start weights, zero `state_promo` leaks into `G_0`);
  - `clone_swaps = 0/48`, `novel_swaps = 48/48`.
- `R136-2` (340-Line Task-Agnostic Nomination Teardown & Independent FWL Projection, 48 Seeds `31800..=31847`): **PASS** (`max_cons = 1.07e-15`)
  - Empty-pool `3way = 48/48`, `4way = 32/48`, `hold64 = 48/48`;
  - `A -> B` simultaneous duplicate-`A` stress: `B_active = 48/48`.
- `R136-3` (Zero-Reward Position-Only Hidden Velocity `Pair-B` & 9-Encoding `Auto` Rollout): **FAIL** (`max_cons = 1.08e-16`)
  - `3a (48 seeds)`: `Pair-B both_ok = 31/48` *(failed `>= 36/48`)*, `MAE = 0.04035`, `CopyLeaks = 0/48`;
  - `3b (24 seeds x 9 = 216 runs)`: `9EncAuto (>0.1) = 2/216`, `maxErr = 0.1095`.
- `R136-4` (144-Life Multi-Regime Continuous Stability Under `DirFrg`, 48 Seeds `31800..=31847`): **FAIL** (`max_cons = 7.84e-16`, `total_pk10 = 4/144`, `def_pk10 = 3/48 > 1/48`)
  - `Default  DirFrg`: `MeanR = 0.8134, P10 = 0.7053, Min = 0.6281 | Pk>1 = 31/48, Pk>10 = 3/48, MaxPk = 31.64 | cons = 6.32e-16`;
  - `AdaptRLS DirFrg`: **`MeanR = 0.8768, P10 = 0.8069, Min = 0.7629 | Pk>1 = 12/48, Pk>10 = 0/48, MaxPk = 3.75 | cons = 7.28e-16`**;
  - `AdaptBth DirFrg`: `MeanR = 0.8672, P10 = 0.8154, Min = 0.6290 | Pk>1 = 19/48, Pk>10 = 1/48, MaxPk = 321.08 | cons = 7.84e-16`.
- `R136-5` (Whole-Organism `L4 -> {F1, F2, F3, F5, F6}` P0 Stability & Capability, 24 Seeds `31800..=31823`, 120 Unseen Lives): **PASS** (`max_cons = 9.76e-16`)
  - **P0-1 (`Max|b_fast|`)**: **`19.104 < 100.0`** across all 120 lives (eliminating pre-fix `±1e6` dormant Kalman blow-ups);
  - **P0-2 (`StaleLat`)**: **`0.00e0`** across all 120 lives (zero stale un-advanced dormant reads at `Latent k >= 1`);
  - **Capability**: **`nonF3 = 0.8170`**, `F5 = 14/24`, `F6 = 0.9124`;
  - Per-future & verbatim non-gated disclosures (`Act%`, `RawDis%`):
    - `F1:ShiftInert`: `Full = 0.8076, Late1k = 0.8208, Solved = 20/24 | Act = 100.0%, RawDis = 30.60% | Max|b_f| = 6.029, StaleLat = 0.00e0`;
    - `F2:Trap+Storm`: `Full = 0.8898, Late1k = 0.9417, Solved = 24/24 | Act = 100.0%, RawDis = 34.70% | Max|b_f| = 9.833, StaleLat = 0.00e0`;
    - `F3:PureNoise `: `Full = 0.4990, Late1k = 0.4996, Solved =  0/24 | Act =  90.6%, RawDis = 25.85% | Max|b_f| = 7.835, StaleLat = 0.00e0`;
    - `F5:Boot4Way  `: `Full = 0.6581, Late1k = 0.7573, Solved = 14/24 | Act = 100.0%, RawDis = 22.66% | Max|b_f| = 19.104, StaleLat = 0.00e0`;
    - `F6:ChanShift `: `Full = 0.9124, Late1k = 0.9250, Solved = 24/24 | Act = 100.0%, RawDis = 33.40% | Max|b_f| = 4.956, StaleLat = 0.00e0`.
- `R136-6` (Empty-Pool 10-Channel 4-Action WN Silence & Active-Basis Permutation Equivalence, 48 Seeds `31800..=31847`): **PASS** (`max_cons = 4.75e-16`)
  - `WN(Off) = 48/48`, `WN(Meta) = 48/48`;
  - 64-step continuous active-basis permutation (`16` unseen checkpoints): `maxDiff = 6.94e-16`, `flips = 0`.
- **Honest Open Frontiers Recorded Verbatim**:
  1. `F3:PureNoise` active-step persistence (`90.6%`) and `equiv_org_probe` T2B duplicate/cancelling LOO survival + `EvenSplit` `TwoArmStat` disagreement starvation (CE-1);
  2. Rare `ObsFed` extrapolation peaks under multi-regime drift (`Default DirFrg 3/48 MaxPk = 31.64`, `AdaptBth DirFrg 1/48 MaxPk = 321.08`, vs. `AdaptRLS DirFrg 0/48 MaxPk = 3.75`) (CE-2);
  3. Per-slot incumbent calibration `G` basis dependence (`equiv_org_probe` T2/T3) and `Raw 1-step vs 3-step Auto MPC` disagreement (`22.66%–34.70%`) (CE-3 / CE-4a);
  4. Teardown trade-off: removing the hardcoded 2nd-order discrete translator reduced `R132-1c` empty-pool weak-relation 2B discovery (`16/24 -> 10/24`, `bc 13/24 -> 8/24`).
- **Historical Confirmatory Regression Checks on `99ec952` (Recorded Verbatim, All via `par_map_seeds`)**:
  - **Stage 13.5 (`31700..=31747`)**: **`PASS (6/6)`** *(upgraded from `5/6 FAIL` at `1aa474b`; `max_cons <= 4.766e-16`; `R135-5` now PASS: `M_perm` on `Permuted (Pv) = +0.3885 (+0.0159)` > Untransplanted `+0.3727`, `Matched m32 = +0.0543 >= +0.035`, `first_step_greedy_changed = 0/576`, `R135-6` `0/48` false certs / `0/48` rewrites)*;
  - **Stage 13.4 (`31600..=31647`)**: **`FAIL (2/4)`** *(regressed from `4/4 PASS` at `1aa474b`; `max_cons = 1.693e-15`; `R134-1` PASS — `AdaptRLS DirFrg MeanR = 0.8597 Pk>10 = 0/48 MaxPk = 6.84`, `AdaptBth DirFrg MeanR = 0.8601 Pk>10 = 0/48 MaxPk = 2.62` — `R134-3` PASS `0/48` chatter; `R134-2` FAIL solely on `AdaptBth DirFrg Pk>10 = 2/48 max = 25.13` despite higher `LifeR = 0.8686` and `P6:CueWake = 0.7304`; `R134-4` FAIL solely because the stronger 340-line nominator lifted `S2` from `70.7% -> 86.8%` (`NetR +0.277 -> +0.552`) while `S3` also rose to `94.2% / 100% late`, narrowing the `S3 - S2` margin to `+0.1103` with `S3>S2 = 46/48`)*;
  - **Stage 13.2 (`31400..=31423`)**: **`FAIL (3/4)`** *(regressed from `4/4 PASS` at `1aa474b`; `max_cons = 1.864e-16`; `R132-2/3/4` ALL PASS verbatim — `0/120` collider, `0/96` Bernoulli, `0/24` `B_ever_lost`, `24/24` paused — `R132-1` FAIL solely on `1c EmptyPool [Full]` `z = 10/24, bc = 8/24, raw = 66.24%, dec = 61.65%` after removing the hardcoded 2nd-order translator, while `1a Holdouts` stayed `100%` and `1b ALL 144 LINEAR Auto >0.1` stayed `0/144, max = 0.0307`)*;
  - **Stage 13.1 (`31300..=31323`)**: **`FAIL (3/4)`** *(improved from `2/4 FAIL` at `1aa474b`; `max_cons <= 4.09e-16`; `R131-1` PASS `168/168` WN, `R131-2` PASS `>0.1 = 2/216`, **`R131-4` recovered to PASS** with `Pair-B = 43/48, both_ok = 19/24, MPC = 0.0394`; `R131-3` FAIL `p2_s1 = 20/24, p3_B = 15/24`)*;
  - **Stage 13.0 (`31200..=31223`)**: **`FAIL (4/6)`** *(`max_cons <= 3.48e-16`; **`R130-3` recovered to PASS** with `Dormant-ON p2_zero = 24/24, same_id = 19/24` vs `OFF 2/24`; `R130-1/4/6` PASS; `R130-5` unchanged FAIL `M127 +0.01306/+0.02025, Xor-M63 +0.04957/+0.00996`; `R130-2` FAIL because the 340-line nominator solved `4-bit abcd` on both `Default = 1.0000 (24/24)` and `Trophic-OFF = 0.9931 (23/24)` vs `Shuf-Res = 0.5393 (2/24)`, narrowing the `Default - Trophic-OFF` gap below the old gate)*.

## Stage 13.5 Confirmatory Status (`docs/SPEC-STAGE13.5.md`, Frozen at `1aa474b`, 48 Unseen Seeds `31700..=31747`)

Zero edits to `crates/isla-core/`, `crates/isla-lab/`, or `docs/SPEC-STAGE13.5.md` after freeze commit `1aa474b` (`57/57` release workspace tests PASS in `8m26s` wall / `59m52s` user via `par_map_seeds`, `ISLA_THREADS=1` bit-exact verified; `verify` **`6/6` PASS** including real non-zero-mean awake dormant-return fixed-origin invariance; Stage 13.5 confirmatory summary: **`FAIL (5/6)`**, recorded verbatim without post-hoc threshold edits):

> **Exact Root Cause of `R135-5` `FAIL` (Kept Verbatim)**: All 4 history parameter-differentiation gates (`M_intact`, `M_flip`, `M_perm`, `M_drift`), causal cleanliness (`first_step_greedy_changed = 0/576`), diagonal donor dominance across all 3 futures (`M_intact` `+0.025..+0.077`, `M_flip` `+0.050..+0.083`, `M_perm` `+0.080..+0.082` vs. every other donor), and `matched - mismatched = +0.0630 >= +0.050` passed. **However**, on `Future Permuted (Pv)`, `M_perm` (`m32 = +0.3951`, having converged to `gamma0 = +0.116, eta = 0.481`) came in **`-0.0021` below the already-isotropic Untransplanted default** (`+0.3973`, `gamma0 = 0.000, eta = 0.500`), failing `> 0.0` vs. Untransplanted and pulling the 3-future matched mean gain to **`+0.0329`** (`0.0021` shy of the pre-registered `>= +0.035` gate). Per strict pre-registration discipline, Commit 1 and all thresholds remain untouched and **`FAIL (5/6)`** is recorded verbatim.

- `R135-1` (Consolidated Template Retention Under 8,192 Steps Always-Excited `±1`): **PASS** (`max_cons = 8.890e-18`)
  - `Phase A`: `discovered = 47/48` (`|w_mem| mean = 1.0000, med = 1.0000, p10 = 1.0000`);
  - `Active-Exit`: `exits = 47/47`, `r_core med|w| = 0.06701 (flipped = 0/47)`, `w_trial med|w| = 0.0000`;
  - `End-of-B (8,192 steps)`: **`survived = 47/47`**, `w_trial med|w| = 0.00000` (washed out), **`w_mem med|w| = 0.9283 (p10 = 0.8717, sign_ok = 47/47)`**.
- `R135-2` (4-Action 10-Channel Closed-Loop Learning Geometry, `eps = 0.25`, optimal `0.750`): **PASS** (`max_cons = 1.288e-16`)
  - `Intact (+v)` `m32`: `Off = -0.0032` | `Rank1G = +0.4187` | `Isotropic = +0.3491` | **`Anisotropic = +0.3940 (med = +0.3797, p10 = +0.2531, m128 = +0.6331, m256 = +0.6880)`** | `ShufPrior = +0.3212` (paired `W-T-L`: vs `Off = 48-0-0`, vs `Iso = 29-16-3`, vs `Shuf = 35-8-5`);
  - `Reversed (-v)` `m32`: `Off = -0.0033` | `Rank1G = +0.4558` | `Isotropic = +0.3649` | **`Anisotropic = +0.4274 (med = +0.4195, p10 = +0.2922, m128 = +0.6438, m256 = +0.6899)`** | `ShufPrior = +0.3587` (paired `W-T-L`: vs `Off = 47-0-1`, vs `Iso = 35-11-2`, vs `Shuf = 33-9-6`);
  - `Permuted (Pv)` `m128`: `Off = +0.0126` | `Rank1G = +0.1028` | `Isotropic = +0.6697` | **`Anisotropic = +0.6324 (m32 = +0.4144, med = +0.4078, p10 = +0.2313, m256 = +0.6897)`** | `ShufPrior = +0.6892` (paired `W-T-L`: vs `Rank1G = 42-6-0`, vs `Off = 48-0-0`).
- `R135-3` (Varying-Price + 20% Noise 10-Channel 4-World Fork, `512` Steps): **PASS** (`max_cons = 3.634e-17`)
  - `Intact (o0*o1)`: `m128` `Aniso = +0.2253` vs `Off = +0.0134` (`+0.2119`); `512-step Aniso - Off`: **`mean = +0.1538, med = +0.1577, p10 = +0.1006, p95 = +0.2286, min = +0.0561, max = +0.2724`**;
  - `Reversed (-o0*o1)`: `m128` `Aniso = +0.2152` vs `Off = +0.0202` (`+0.1950`); `512-step Aniso - Off`: **`mean = +0.1555, med = +0.1571, p10 = +0.0952, p95 = +0.2310, min = +0.0429, max = +0.2539`**;
  - `1-Input (o0*o4)`: `512-step Aniso - Off`: **`mean = +0.0381, med = +0.0395, p10 = -0.0051, p95 = +0.0856, min = -0.0238, max = +0.0986`**;
  - `2-Input (o4*o5)`: `512-step Aniso - Off`: **`mean = +0.0365, med = +0.0356, p10 = -0.0122, p95 = +0.1094, min = -0.0479, max = +0.1437`**.
- `R135-4` (Tight-Capacity Never-Return `24/4`, `L1->L2->L3->L4`, & Empty-Pool 10-ch 4-act WN Silence): **PASS** (`max_cons = 1.122e-16`)
  - `Off`: `life = +0.6900 (med = +0.6940, p10 = +0.6774), L4_late = +0.7795`;
  - `Anisotropic`: **`life = +0.6942 (med = +0.6963, p10 = +0.6812), L4_late = +0.7915, dorm_evals/step = 1.35`**, WN silence **`48/48`**;
  - `MetaLearned`: **`life = +0.6963 (med = +0.6972, p10 = +0.6836), L4_late = +0.7960, dorm_evals/step = 1.36`**, WN silence **`48/48`**.
- `R135-5` (Multi-Episode Unannounced Silent Returns & Strict Parameter-Only Behavioral Transplant): **FAIL** (`max_cons = 2.043e-16`, `first_step_greedy_changed = 0/576`)
  - Learned meta-geometry: `M_intact (gamma0 = +0.681 med +0.743, eta = 0.808 med 0.832, ap = 1.134)`, `M_flip (gamma0 = -0.574 med -0.765, eta = 0.800 med 0.840, ap = 1.146)`, `M_perm (gamma0 = +0.116 med +0.138, eta = 0.481 med 0.500, ap = 1.072)`, `M_drift (gamma0 = +0.000, eta = 0.500, ap = 0.261)`;
  - Same-checkpoint parameter-only transplant `m8 / m32` (delta vs. Untransplanted):
    - `Future Intact (+v)` (`Untransplanted: +0.0510 / +0.3574`): **`M_intact +0.1020 (+0.0509) / +0.4086 (+0.0512)`**, `M_flip +0.0529 (+0.0018) / +0.3484 (-0.0090)`, `M_perm +0.0793 (+0.0283) / +0.3835 (+0.0261)`, `M_drift +0.0458 (-0.0052) / +0.3321 (-0.0252)`;
    - `Future Reversed (-v)` (`Untransplanted: +0.0983 / +0.4103`): `M_intact +0.1158 (+0.0174) / +0.3812 (-0.0292)`, **`M_flip +0.1370 (+0.0387) / +0.4599 (+0.0495)`**, `M_perm +0.1246 (+0.0263) / +0.4103 (-0.0001)`, `M_drift +0.0913 (-0.0070) / +0.3767 (-0.0336)`;
    - `Future Permuted (Pv)` (`Untransplanted: +0.0536 / +0.3973`): `M_intact +0.0535 (-0.0001) / +0.3127 (-0.0846)`, `M_flip +0.0618 (+0.0082) / +0.3133 (-0.0840)`, **`M_perm +0.0587 (+0.0051) / +0.3951 (-0.0021)`** *(failed `> 0.0` vs. Untransplanted while dominating all 3 other donors by `+0.080..+0.082`)*, `M_drift +0.0383 (-0.0154) / +0.3151 (-0.0821)`;
  - Aggregate disclosure: **Matched** `m8 = +0.0316, m32 = +0.0329` *(failed `>= +0.035`)* | **Mismatched** `m8 = +0.0137, m32 = -0.0301` | **9-Cell Equal-Weight** `m8 = +0.0196, m32 = -0.0091`.
- `R135-6` (Experienced Agent `A -> B` Into 4,096 Steps Continuous-Excitation White Noise): **PASS** (`max_cons = 5.795e-17`)
  - `Anisotropic`: Epistemic silence **`false_certs = 0/48, reactivated_A = 0/48, rewritten = 0/44, sign_flipped = 0/44`**; Behavioral probing (disclosed): `seeds_changed = 45/48, steps_changed = 4.44%`; Post-noise Intact `m32 = +0.4081 (med = +0.5320, p10 = +0.0219)`;
  - `MetaLearned`: Epistemic silence **`false_certs = 0/48, reactivated_A = 0/48, rewritten = 0/44, sign_flipped = 0/44`**; Behavioral probing (disclosed): `seeds_changed = 45/48, steps_changed = 3.97%`; Post-noise Intact `m32 = +0.3736 (med = +0.4055, p10 = -0.0219)`.
- **Honest Scope Boundaries**:
  1. Experience-shaped meta-geometry creates genuine **directional bias with mismatch cost** (`Matched m32 = +0.0329` vs. `Mismatched m32 = -0.0301`, `9-Cell Equal-Weight = -0.0091`), and `M_perm`'s residual `gamma0 = +0.116` leaves it slightly (`-0.0021`) below the isotropic untransplanted default on `Permuted (Pv)`;
  2. Experienced agents in white noise maintain strict epistemic & template silence (`0/48` false certs, `0/44` rewrites) while still exhibiting `~4.0%–4.4%` transient behavioral probing steps (`45/48` seeds);
  3. `dormant.rs` remains explicit ~1,335-line scaffolding, handed off directly to **Stage 13.6** scaffolding teardown alongside `unified_nom.rs`.
- **Historical Confirmatory Regression Checks on `1aa474b` (Recorded Verbatim, All via `par_map_seeds`)**:
  - **Stage 13.4 (`31600..=31647`)**: **`PASS (4/4)`** (`max_cons = 1.181e-15`, recovered from `0/4 FAIL` at `6fa9a6b` after TwoSum + Kahan exact trophic split fix; `AdaptRLS DirFrg MeanR = 0.8381 / MaxPk = 3.11`, `AdaptBth DirFrg MeanR = 0.8308 / MaxPk = 1.87`, `R134-3 Chatter = 0/48`, `R134-4 S3>S2 = 47/48 (+0.3621)`);
  - **Stage 13.2 (`31400..=31423`)**: **`PASS (4/4)`** (`max_cons = 2.589e-16`, down from `2.274e-13`; all behavioral metrics unchanged);
  - **Stage 13.1 (`31300..=31323`)**: **`FAIL (2/4)`** (`max_cons <= 1.24e-16`; unchanged verdict vs. `6fa9a6b` & `6142cb8`: `R131-1/2` PASS, `R131-3` FAIL `p2_s1 = 19/24, p3_B = 17/24`, `R131-4` FAIL `Pair-B = 38/48, both_ok = 15/24`);
  - **Stage 13.0 (`31200..=31223`)**: **`FAIL (4/6)`** (`max_cons <= 4.60e-16`; unchanged verdict vs. `6fa9a6b` & `6142cb8`: `R130-1/2/4/6` PASS, `R130-3` FAIL `p2_zero = 15/24`, `R130-5` FAIL `M127 +0.01162/+0.00341, Xor-M63 +0.03045/+0.00520`).

## Stage 13.4 Confirmatory Status (`docs/SPEC-STAGE13.4.md`, Frozen at `6fa9a6b`, 48 Unseen Seeds `31600..=31647`)

Zero edits to `crates/isla-core/`, `crates/isla-lab/`, or `docs/SPEC-STAGE13.4.md` after freeze commit `6fa9a6b` (`isla-core` `10/10` + `stage13_0..2` dev `22/22` PASS; `verify` **`6/6` PASS**; Stage 13.4 confirmatory summary: **`FAIL (0/4)`**, recorded verbatim without post-hoc threshold edits):

> **Exact Root Cause of `0/4 FAIL` (Kept Verbatim)**: Every behavioral, tail-risk, exogenous-noise, recovery-time, zero-chattering, and zero-deletion cross-transfer sub-gate passed across all 48 unseen seeds `31600..=31647`, **but** the 30k-step continuous lives in `R134-1` accumulated floating-point Kahan energy ledger drift `max_cons = 1.819e-12` (slightly exceeding the pre-registered `< 1e-12` threshold) and propagated that single shared `max_cons` accumulator across `R134-1..R134-4`. Per strict pre-registration discipline, Commit 1 and the `1e-12` gate are left untouched and `0/4 FAIL` is recorded verbatim.

- `R134-1` (48 Unseen Randomized Continuous Lives, Step-by-Step Peak Monitoring — Axes 1–3): **FAIL** *(all reward/tail sub-gates met; failed solely on `max_cons = 1.819e-12 >= 1e-12`)*
  - `Default  Scalar`: `MeanR=0.8012 MedR=0.8001 P10=0.7397 Min=0.6480 | Roll3M mean=0.00100 med=0.00049 p95=0.00245 max=0.0160 (WSh=33.1%) | Pk>1=8/48 Pk>10=0/48 MaxPk=6.55`;
  - `AdaptRLS Scalar`: `MeanR=0.8392 MedR=0.8441 P10=0.7838 Min=0.6995 | Roll3M mean=0.01680 med=0.00251 p95=0.11422 max=0.2688 (WSh=33.3%) | Pk>1=36/48 Pk>10=15/48 MaxPk=2809.05`;
  - **`AdaptRLS DirFrg`**: **`MeanR=0.8407 MedR=0.8496 P10=0.7679 Min=0.5141 | Roll3M mean=0.00144 med=0.00073 p95=0.00389 max=0.0196 (WSh=28.5%) | Pk>1=5/48 Pk>10=0/48 MaxPk=1.86`** (`1,510×` lower peak);
  - `AdaptBth Scalar`: `MeanR=0.8327 MedR=0.8330 P10=0.7720 Min=0.6816 | Roll3M mean=0.01307 med=0.00294 p95=0.06242 max=0.0813 (WSh=13.0%) | Pk>1=32/48 Pk>10=15/48 MaxPk=266.73`;
  - **`AdaptBth DirFrg`**: **`MeanR=0.8339 MedR=0.8461 P10=0.7642 Min=0.6366 | Roll3M mean=0.00159 med=0.00096 p95=0.00481 max=0.0141 (WSh=18.6%) | Pk>1=6/48 Pk>10=0/48 MaxPk=1.87`** (`143×` lower peak).
- `R134-2` (48 Unseen Fixed 6-Root-Cause Lives, `27,648` steps — `P5:ExogNoise` & Axis 4 Recovery Time): **FAIL** *(all behavioral/noise/recovery/peak sub-gates met; failed solely on carried `max_cons = 1.819e-12 >= 1e-12`)*
  - `Default  Scalar`: `LifeR mean=0.7736 med=0.7675 p10=0.6894 | Pk>1=24/48 Pk>10=1/48 max=219.40 | P5:ExogNs LR=0.8792/0.8836(p10=0.8251) P95R3=0.00729 | Rec med P1=597 P3=308 | P6:CueWake LR=0.6302`;
  - `AdaptBth Scalar`: `LifeR mean=0.8639 med=0.8642 p10=0.8250 | Pk>1=39/48 Pk>10=10/48 max=2090.93 | P5:ExogNs LR=0.7979/0.8299(p10=0.6145) P95R3=0.04492 | Rec med P1=180 P3=128 | P6:CueWake LR=0.5911`;
  - **`AdaptBth DirFrg`**: **`LifeR mean=0.8615 med=0.8621 p10=0.8297 | Pk>1=9/48 Pk>10=0/48 max=5.39 | P5:ExogNs LR=0.8697/0.8740(p10=0.8138, +0.1993 vs Scalar) P95R3=0.00877 | Rec med P1=280 P3=178 | P6:CueWake LR=0.6009`** *(open aging-ossification boundary)*.
- `R134-3` (48 Unseen Seeds — Zero-Evidence Absent-Channel Non-Chattering & Read-Only Dormant Audit): **FAIL** *(all non-chattering/adaptation/consistency sub-gates met; failed solely on carried `max_cons = 1.819e-12 >= 1e-12`)*
  - `Fixed0.96 Scalar`: `P3_C0Adp=97.92% | Chatter0->1=0/48(max=0) | Consist=48/48 | P3_C1Nat=49.52% | BlindDormant Intact=98.02% Reversed=1.98%`;
  - `Fixed0.96 DirFrg`: `P3_C0Adp=100.00% | Chatter0->1=0/48(max=0) | Consist=48/48 | P3_C1Nat=50.33% | BlindDormant Intact=99.02% Reversed=0.98%`;
  - `AdaptRLS  Scalar`: `P3_C0Adp=100.00% | Chatter0->1=0/48(max=0) | Consist=48/48 | P3_C1Nat=49.49% | BlindDormant Intact=93.64% Reversed=6.36%`;
  - `AdaptRLS  DirFrg`: `P3_C0Adp=100.00% | Chatter0->1=0/48(max=0) | Consist=48/48 | P3_C1Nat=50.23% | BlindDormant Intact=96.91% Reversed=3.09%`.
- `R134-4` (48 Unseen Seeds — Axis 5 Zero-Deletion Symmetric Cross-Transfer Frontier Preservation): **FAIL** *(all frontier-preservation sub-gates met; failed solely on carried `max_cons = 1.819e-12 >= 1e-12`)*
  - `Default  Scalar`: `S3>S2=47/48 (+0.3093) | S3: 1k=68.07% Full=91.35% Late=99.48% NetR=+0.6196(p10=+0.5869) | S2: Full=70.70% NetR=+0.3103 | Disj: Full=54.46%`;
  - **`Default  DirFrg`**: **`S3>S2=45/48 (+0.3044) | S3: 1k=68.95% Full=91.61% Late=99.47% NetR=+0.6236(p10=+0.5886) | S2: Full=71.27% NetR=+0.3192 | Disj: Full=54.55%`**;
  - `AdaptRLS Scalar`: `S3>S2=44/48 (+0.3029) | S3: 1k=72.26% Full=90.97% Late=98.48% NetR=+0.6141(p10=+0.4817) | S2: Full=70.76% NetR=+0.3111 | Disj: Full=54.37%`;
  - **`AdaptRLS DirFrg`**: **`S3>S2=47/48 (+0.3621) | S3: 1k=71.78% Full=92.67% Late=100.00% NetR=+0.6395(p10=+0.6089) | S2: Full=68.52% NetR=+0.2774 | Disj: Full=54.90%`**.
- **Honest Scope Boundaries**:
  1. Directional forgetting invariance holds strictly on the **$P$-orthogonal subspace** (not arbitrary zero input coordinates when $P$ has nonzero off-diagonals), and $\operatorname{diag}(P) \le 1/\mathrm{ridge}$ holds in fixed coordinates (smoothly contracting via $\tilde\lambda = 1$ after covariant `obs_scale` jumps);
  2. Immediate post-shift recovery trades ~40–100 extra steps vs. unconstrained Scalar adaptive RLS (still `2×–3×` faster than `Default`) for `143×–1,510×` lower peak rollout instability;
  3. Aging active-slot ossification (`P6:CueWake` `0.6009`) and principled dormant-memory reactivation (`R134-3` blind-read `96.91%` intact vs. `3.09%` reversed) remain open and are handed off directly to **Stage 13.5**.
- **Historical Confirmatory Regression Checks on `6fa9a6b` (Recorded Verbatim)**:
  - **Stage 13.2 (`31400..=31423`)**: **`PASS (4/4)`** (`max_cons = 2.274e-13`, identical to `6142cb8`);
  - **Stage 13.1 (`31300..=31323`)**: **`FAIL (2/4)`** (identical to `6142cb8`: `R131-1/2` PASS, `R131-3/4` FAIL);
  - **Stage 13.0 (`31200..=31223`)**: **`FAIL (4/6)`** (same `4/6` verdict as `6142cb8`: `R130-1/2/4/6` PASS, `R130-3` FAIL `p2_zero = 15/24`, `R130-5` FAIL `M127 +0.01153/+0.00353, Xor-M63 +0.03072/+0.00421`).

## Stage 13.2 Confirmatory Status (`docs/SPEC-STAGE13.2.md`, Frozen at `6142cb8`, 24 Unseen Seeds `31400..=31423`)

Zero edits to `crates/isla-core/`, `crates/isla-lab/`, or `docs/SPEC-STAGE13.2.md` after freeze commit `6142cb8` (`30/30` release workspace tests PASS; `verify` **`6/6` PASS**; Stage 13.2 confirmatory summary: **`PASS (4/4)`**, `max_cons = 2.274e-13`, recorded verbatim alongside full Stage 13.1 & Stage 13.0 regression checks):

- `R132-1` (Compositional Generalization, Origin-Frozen `RolloutMode::Auto`, & Weak-Relation Discovery): **PASS**
  - `1a [World 2B Unseen Action-Pair Holdouts, ALL 4 pairs]`:
    - `(1,1)`: **`Latent = 100.00% (rmse=0.0262)`**, `Sparse55 = 100.00% (rmse=0.0223)` vs. `ObsFed = 55.86% | Dir4 = 49.58% | DirAdd = 0.29% | DirBilin = 55.35%`;
    - `(1,0)`: **`Latent = 100.00% (rmse=0.0232)`**, `Sparse55 = 98.00% (rmse=0.0274)` vs. `ObsFed = 52.34% | Dir4 = 50.94% | DirAdd = 10.48% | DirBilin = 56.84%`;
    - `(0,1)`: **`Latent = 100.00% (rmse=0.0219)`**, `Sparse55 = 100.00% (rmse=0.0174)` vs. `ObsFed = 55.73% | Dir4 = 49.79% | DirAdd = 3.47% | DirBilin = 54.93%`;
    - `(0,0)`: **`Latent = 100.00% (rmse=0.0268)`**, `Sparse55 = 100.00% (rmse=0.0224)` vs. `ObsFed = 58.35% | Dir4 = 50.11% | DirAdd = 0.24% | DirBilin = 53.43%`.
  - `1b [Origin-Frozen RolloutMode::Auto Arbiter]`:
    - 6 Linear Inertial Encodings (144 runs): `ObsFed (>0.1: 7/144, max=5.0518)` | `Latent (>0.1: 0/144, max=0.0269)` | **`Auto (>0.1: 0/144, max=0.0339)`**;
    - Deterministic Nonlinear 8-Step Map: `ObsFed = 0.00006 | Latent = 0.00950` | **`Auto = 0.00006 (ObsFed = 24/24)`**;
    - Position-Only Closed-Loop MPC (`H = 6`): `ObsFed = 0.0399 | Latent = 0.0397` | **`Auto = 0.0398 (lat = 7/24)`**.
  - `1c [Empty-Pool Weak-Relation Discovery (World 2B +1)]`: `Full`: **`z = 16/24, bc = 13/24, raw = 75.76%, dec = 70.12%`** vs. `NoLD`: **`z = 17/24, bc = 0/24, raw = 49.19%, dec = 50.42%`**.
- `R132-2` (Credit Honesty — Anti-Self-Crediting Traps, Collider Positivity Spectrum, `Bernoulli(0.05)` Rare Counterexample, & Unified Origin Baseline): **PASS**
  - `2a [Anti-Self-Crediting Traps]`: `Pure Cont WN = 0/24`, `CopyLoop+Period2Osc = 0/24`, `Closed-Gate 2-Substep = 0/24`, `Centered Null-Act Jensen (act=1/24, bc=0/24, cert=0/24)`, `Uncentered Null-Act Jensen (act=16/24, bc=0/24, cert=0/24)`;
  - `2b [Post-Intermediate Collider |z| > 0.65]`:
    - Null Collider (`p = 50%, 5.0%, 1.9%, 1.0%, 0.0%` Manski): **`0/24` final AND `0/24` ever across ALL FIVE regimes (`0/120` total)**; `Dec` regret `0.0021 / 0.0100 / 0.0166 / 0.0027 / 0.0000` vs. `Raw = 0.1223`;
    - True Causal (`c = +0.5`): `p = 5.0%` **`24/24` final / `24/24` ever** (`Dec reg = 0.0003`); `p = 1.9%` **`24/24` final / `24/24` ever** (`Dec reg = 0.0115`);
  - `2c [Bernoulli(0.05) Rare Counterexample]`: `Uniform 50/50`, `Random 2.5% ZeroGap`, `Rare |z|<0.25 p=1.9%`, AND `Rare |z|<0.25 p=0.0%`: **`0/24` ever AND `0/24` final across ALL FOUR regimes (`0/96` total)**; `Dec` regret `0.0003 / 0.0000 / 0.0033 / 0.0021` vs. `Raw = 0.0117–0.0120`;
  - `2d [Unified Origin Baseline, 1,024 windows]`: `WeakEff Uniform 50/50` **`24/24 (Dec 100.00%)`**; `WeakEff Skewed 85/15` **`22/24 (Dec 100.00%)`**; `NullEff Uniform 50/50` **`0/24 (Dec 51.17%)`**.
- `R132-3` (Reversibility, Interval Unknowns, Scoped Refutation, & Local Knowledge Retention): **PASS**
  - `3a [Confounded 2-Unit]`: `Null (d=0.0)` `dir+ = 0, dir- = 0, cert = 0`; `Reversal (d=+0.5)` **`dir- = 24, cert = 24, y(raw=-0.3312, nn=+0.0013, comb=+0.3355), acc = 100.0%`**; `Consist (d=-0.5)` **`dir+ = 24, cert = 24, y(raw/nn/comb=+0.3355), acc = 100.0%`**;
  - `3b-i [8ch Refutation Isolation (NonNegContinuous)]`: **`bc_rev_demoted = 24/24`**, **`bc_con_survived = 24/24`**, **`ch4_valid = 24/24`**, **`ch4_acc = 100.00%`**;
  - `3b-ii [Mid-Run Reversal (A flips at 6k, B unchanged)]`: `Compete` **`B_ever_lost = 0/24 (0.0 steps), B = 100.00%, A = 69.24%`**; `Decision` **`B_ever_lost = 0/24 (0.0 steps), B = 100.00%, A = 87.24%`**;
  - `3c [3-Phase Paused Exploration (6k -> 6k fixed a1=0 -> 6k)]`: ALL THREE regimes (`Stable`, `HiddenRev a1=1`, `VisibleRev a1=0`): **`bc_p2 = 24/24`**, **`a1_cert_p2 = 0/24`** (honest Unknown without false refutation), **`a0_p2 = 100.00%`**, Phase-3 `Decision` recovery `a1_1k = 93.97% / 92.73% / 94.10%`, `a1_6k = 98.99% / 98.79% / 99.02%`, `a0_6k = 100.00%`.
- `R132-4` (Closed-Loop Online Lifetime Value & Varying-Price Decision Regret): **PASS**
  - `4a [Online Lifetime Return, 5,000 windows, eps=0.30]`:
    - `Reversal (2-unit, d=+0.5)`: `RawLatent = -0.2243 (late -0.2327, 97%)` | `Compete = +0.2024 (late +0.2346, 86%)` | **`Decision = +0.2260 (late +0.2346, 96%)`**;
    - `Consist (2-unit, d=-0.5)`: `RawLatent = +0.2299 (late +0.2348, 97%)` | `Compete = +0.1849 (late +0.2300, 78%)` | **`Decision = +0.2274 (late +0.2348, 96%)`**;
    - `Pre-seeded Jensen 2B`: `RawLatent = +0.1798 (100%)` | `Compete = +0.1373 (1%)` | **`Decision = +0.1738 (late +0.1793, 87%)`**;
    - `Empty-Pool Jensen 2B`: `RawLatent = +0.1472 (late +0.1580, 37%)` | `Compete = +0.1368 (0%)` | **`Decision = +0.1459 (late +0.1560, 29%)`**.
  - `4b [Varying-Price Decision Regret]`:
    - `Seeded Reversal (lam*=-2.0)`: `win(Z/R/S/C) = 0/0/0/24`, `Zero = 0.0919 | Raw = 0.2074 | Sign = 0.0238` | **`Cont/Comp/Dec = 0.0008`**;
    - `Seeded Consist (lam*=+0.67)`: `win(Z/R/S/C) = 0/0/0/24`, `Zero = 0.0939 | Raw = 0.0228 | Sign = 0.0795` | **`Cont/Comp/Dec = 0.0006`**;
    - `EmptyP Reversal / Consist`: `Raw = 0.0022 / 0.0032 | Comp = 0.0375 / 0.0259` | **`Dec = 0.0018 / 0.0029`**;
    - `Seeded 2B Jensen (lam*=+1.0)`: `win(Z/R/S/C) = 24/0/0/0`, `Zero/Sign/Cont/Comp = 0.0224 | Raw = 0.0003` | **`Dec = 0.0027`**.
- **Honest Scope Boundaries**:
  1. Zero-coverage Manski intervals rely on strictly past empirical support `[obs_min, obs_max]` (plus `±2*std` floor) — scale-invariant on bounded worlds, NOT a distribution-free guarantee against unseen unbounded heavy tails;
  2. Compositional credit heads are indexed by 2-step `(obs_channel, second_action)` usage mode (`obs_dim * act_dim`) — Stage 13.3+ long-horizon embodied MPC must avoid $A^H$ sequence tables;
  3. On `R132-1a`, Codex's `Sparse55` direct subset-selection baseline over an explicitly supplied 55-pair bilinear basis also solves unseen action pairs (`98–100%`); `Latent`'s gain is structural efficiency without hand-specified 2-step interaction bases.
- **Historical Regression Checks on `6142cb8` (Recorded Verbatim — Both Regressed)**:
  - **Stage 13.1 (`31300..=31323`)**: **`FAIL (2/4)`** (regressed from `3/4 FAIL` at `1afee2b`):
    - `R131-1`: PASS (`168/168` WN silent, `max_comp_err = 0.000e0`, `rmse_1step = 0.003861`);
    - `R131-2`: PASS (`216/216` iso, `>0.1 = 10/216`, `worst_16s = 6.59195`);
    - **`R131-3`: FAIL** (`3a p2_s1 = 19/24 < 20/24`, `3b p3_B = 16/24 < 20/24`; `3a'` `diff = 1, invariant = 23/24`, `3c` `0/24` & `24/24` PASS);
    - **`R131-4`: FAIL** (`4a Pair-A = 48/48`, **`Pair-B hits = 38/48 < 40/48, both_ok = 15/24 < 17/24`** vs. `mem_ablated = 24/48`; `4b MPC(H=6) = 0.0401`, `oracle = 0.0388`, `settle = 0.0139`, `frozen_exact = 24/24`).
  - **Stage 13.0 (`31200..=31223`)**: **`FAIL (4/6)`** (regressed from `5/6 FAIL` at `1afee2b`):
    - `R130-1`: PASS (`24/24`, `[-1,1] 16s = 0.001731`, `[0,1] 16s = 0.006433`);
    - `R130-2`: PASS (`acc = 0.9264, sol = 19/24, zero_c_fed = 23/24`);
    - **`R130-3`: FAIL** (`3a` WN silence `72/72`, `3b Dormant-ON p2_zero = 15/24 < 23/24, same_id = 19/24` vs. `Dormant-OFF same_id = 11/24`);
    - `R130-4`: PASS (`+0.01182, 24/24`, `48/48`);
    - **`R130-5`: FAIL** (`5a FastEcho = 0/24, Legit = 24/24`, `5b M127 +0.01826 / protOFF +0.01442`, `Xor-M63 +0.03795 / protOFF +0.00588`);
    - `R130-6`: PASS (`0/24`, `+9.81 pp`, `24/24`).

## Stage 13.1 Confirmatory Status (`docs/SPEC-STAGE13.1.md`, Frozen at `1afee2b`, 24 Unseen Seeds `31300..=31323`)

Zero edits to `crates/isla-core/`, `crates/isla-lab/`, or `docs/SPEC-STAGE13.1.md` after freeze commit `1afee2b` (`verify` **`6/6` PASS**; Stage 13.1 confirmatory summary: **`FAIL (3/4)`**, recorded verbatim without post-hoc threshold edits):

- `R131-1` (Bug Fixes `P0-A/P0-B/P1` & 7-Condition Full-Scale + Sparse White-Noise Silence): **PASS** (`max_cons = 1.14e-13`)
  - `1a [P0-A Evict Intercept Comp]`: `Trophic-OFF Strong` (`evicted = 22/24`, **`max_comp_err = 0.000e0`**), `Default Weak SNR` (`evicted = 14/24`, **`max_comp_err = 0.000e0`**);
  - `1b [P0-B Periodic-Term Sens, every 16 steps]`: **`rmse_1step = 0.002045`** (`<= 0.020`);
  - `1c [P1 Explicit RolloutStep::pred_obs == None]`: **`24/24`**;
  - `1d [7-Condition WN Silence, 4,000 steps, 168 runs]`: **`24/24` (`max_c = 0.000`) on ALL SEVEN conditions** (`Cont WN 0.01x/0.1x/1x/4x/100x`, `Disc 5ch-2a Fair`, `Disc 5ch-3a 5%Sp`).
- `R131-2` (Cross-Encoding Continuous Inertial Discovery & Self-Fed Rollout — 9 Encodings × 24 Seeds = 216 Runs): **PASS** (`max_cons = 2.27e-13`)
  - All 9 encodings pass `1s <= 0.025`, `16s med <= 0.030`, and `iso = 24/24` (`216/216` total):
    - `1x [-1,1]`: `1s=0.00057 | 16s mean=0.00105 med=0.00062 max=0.00933 (>0.1:0/24) | sust=0.00095`;
    - `0.5x [-0.5,0.5]`: `1s=0.00082 | 16s mean=0.13182 med=0.00032 max=3.13585 (>0.1:1/24) | sust=0.22404`;
    - `0.1x [-0.1,0.1]`: `1s=0.00170 | 16s mean=0.03678 med=0.00206 max=0.60801 (>0.1:2/24) | sust=0.13233`;
    - `4x [-4,4]`: `1s=0.00046 | 16s mean=0.13137 med=0.00028 max=2.95799 (>0.1:2/24) | sust=0.05441`;
    - `[0, 1] shifted`: `1s=0.00135 | 16s mean=0.01132 med=0.00079 max=0.22927 (>0.1:1/24) | sust=0.03086`;
    - `[+4,+5] shifted`: `1s=0.00616 | 16s mean=0.00815 med=0.00733 max=0.02043 (>0.1:0/24) | sust=0.04624`;
    - `45-deg refl(-1)`: `1s=0.00051 | 16s mean=0.01277 med=0.00050 max=0.28508 (>0.1:1/24) | sust=0.08726`;
    - `45-deg rot (+1)`: `1s=0.00020 | 16s mean=0.04851 med=0.00013 max=0.57539 (>0.1:2/24) | sust=0.25727`;
    - `1x + 4 distract`: `1s=0.00103 | 16s mean=0.00123 med=0.00116 max=0.00303 (>0.1:0/24) | sust=0.00105`.
  - Explicit non-gating `ObsFed` long-tail boundary (handed off to Stage 13.2): **`>0.1 = 9/216` (4.2%)**, `worst_16s = 3.13585`.
  - `2b [Diag Jump 1x -> 4x]`: `pre16 = 0.05341 | imm32_1s = 0.12916 | +1k_16s = 0.06870 | +4k_16s = 0.02987 | avg_sc = 4.00`.
- `R131-3` (Finite-Capacity `cap = 1` Competition, Persistent Protection, & Unbiased Swap): **FAIL** (`max_cons = 4.55e-13`)
  - `3a [Reliability 36%->81%]`: `p1_s0 = 23/24 (p1_mse0 = 0.643) -> p2_s1 = 22/24 (p2_mse1 = 0.198)`, `s0_alive = 24/24`, `swaps = 1.33` -> sub-gate PASS;
  - `3a' [Ruler Swap 0.4 vs 1]`: `ArmA = (s0:14, s1:9)`, `ArmB = (s0:14, s1:9)`, **`diff = 0`, `invariant = 24/24`** -> sub-gate PASS;
  - `3c [P0 Unbiased Swap Sampling, 80% vs 20%]`: `80% Inc vs 20% Cand` **`swapped_to_cand = 0/24 (avg_swaps = 0.00)`**; `20% Inc vs 80% Cand` **`swapped_to_cand = 24/24 (avg_swaps = 1.00)`** -> sub-gate PASS;
  - `3b [Persist Act vs Bg]`: `p1_prot = 20/24`, **`p2_same_id_4k = 20/20`**, `p2_acc = 0.9955 (prot = 0.9955)`, `p2_B_c0 = 24/24`, **`p3_prot = 0/24`**, **`p3_B = 13/24`** (FAILED pre-registered `>= 20/24` threshold, reproducing dev's `9/16` rate; kept verbatim `FAIL`).
- `R131-4` (Zero-Reward Position-Only Embodied Discovery & Frozen Closed-Loop MPC): **PASS** (`max_cons = 2.27e-13`)
  - `4a [Counterfactual Braking Pairs]`: `Pair-A (act-gen)` **`hits = 48/48 (both_ok = 24/24)`**; `Pair-B (same-act exogenous)` **`hits = 43/48 (both_ok = 19/24)`** vs. `mem_ablated = 24/48` (`+19` hits);
  - `4b [256-Step Closed-Loop Goal-Switching]`: `MAE rand = 1.0810 | sign = 0.0725 | H1 = 0.0406 | MPC(H=6) = 0.0391 | oracle = 0.0388`; `Settling MAE sign = 0.0224 | MPC(H=6) = 0.0126 | oracle = 0.0128`; **`frozen_exact = 24/24`**.
- **Stage 13.0 Regression Check on `1afee2b` (`31200..=31223`)**: **`FAIL (5/6)`** — `R130-1` PASS (`[-1,1] 16s = 0.001322`, `[0,1] 16s = 0.003698`), `R130-2` PASS (`acc = 0.9124, sol = 19/24, zero_c_fed = 21/24`), `R130-4` PASS (`+0.01182, 24/24`, `48/48`), **`R130-5` flipped from FAIL to PASS** (`M127 +0.02296/+0.02726`, `Xor-M63 +0.04108/+0.02662`), `R130-6` PASS (`0/24`, `+10.84 pp`, `24/24`), while **`R130-3` regressed to FAIL** (`3a` WN silence `72/72`, `3b same_id = 24/24` vs `6/24`, `p3_600 = 1.0000`, but `p2_zero = 21/24 < 23/24`, matching dev `10/12`).

## Stage 13.0 Confirmatory Status (`docs/SPEC-STAGE13.0.md`, Frozen at `6b71534`, 24 Unseen Seeds `31200..=31223`)

Zero edits to `crates/isla-core/`, `crates/isla-lab/src/verify/`, `crates/isla-lab/tests/stage13_0_dev.rs`, or `docs/SPEC-STAGE13.0.md` after freeze commit `6b71534` (archived Stage 12.2–12.8 on `archive/v2-stage12` at `16b6d66`, unified 4-pillar core with P0 fixed-origin coordinate-drift fix, shared `predict_obs` vector head, compile-time read-only `RolloutView<'a>`, deduplicated `WeightedArmStat`, removed dead `graded_conductance` / `enable_active_probe` / `fixed_alpha_one` / `set_unit_v_state`, isolated `ProbeOverrides`; `verify` **`6/6` PASS**; Stage 13.0 confirmatory summary: **`FAIL (5/6)`**, recorded verbatim without post-hoc threshold edits):

- `verify` (`6/6` PASS): `coord_rollout=PASS` (bit-exact cross-action fixed-origin invariance + 16-step read-only `RolloutView`), `eq_cons_triple=PASS` (`2`-step sub `< 1e-14`, Kahan `< 1e-12`, zero-dangling, `predict_obs + adaptive` triple/ckpt), `epistemic_wn=PASS` (`3`-act positivity + fair / 5%-sparse / continuous `predict_obs` WN silence), `plasticity=PASS` (bit-exact step-1 swap + `1e-3..1e+3` scale invariance `< 1e-12`), `takeover=PASS`, `credit_cal=PASS`.
- `R130-1` (Coordinate-Drift Immunity & Single-Agent Continuous Inertial 16-Step Rollout): **PASS** (`max_cons = 5.68e-14`)
  - `1a [Cross-Action Fixed-Origin]`: **`bit_exact = 24/24`** (zero drift on Action 0 after 160 steps of Action 1 at `x = 1.0`);
  - `1b [Single-Agent RolloutView]`: Pre-seeded identity **`rmse_1step = 0.000006 | rmse_16step = 0.000014`** (`rollout_isolated = 24/24`); Empty-pool `[-1, 1]` **`0.015991 / 0.017214`** (`24/24`); Empty-pool `[0, 1]` shifted **`0.022487 / 0.041946`** (`24/24`).
- `R130-2` (Zero-Marginal Composition & Conserved Trophic Credit Backflow — 4-bit `abcd`, 12,000 steps): **PASS** (`max_cons = 4.55e-13`)
  - `Default`: **`acc = 0.9609 | sol = 22/24 | zero_c_fed = 23/24 | dang0 = 24/24 | cap = 24/24`**;
  - `Shuf-Res`: `0.5163 (0/24, delta = +44.46 pp)`; `Trophic-OFF (trophic_share = 0.0)`: `0.7656 (10/24, delta = +19.53 pp)`.
- `R130-3` (Triple White-Noise Silence & Dormant Same-`UnitId` Recovery): **PASS** (`max_cons = 1.14e-13`)
  - `3a [WN Silence, 4,000 steps]`: `5ch-2act Fair = 24/24`, `5ch-3act 5%-Sparse = 24/24`, **`4ch Cont PredObs = 24/24`**;
  - `3b [Dormant Recovery]`: **`Dormant-ON`** (`p2_zero = 24/24, p3_600 = 1.0000, same_id = 21/24`) vs. `Dormant-OFF` (`p2_zero = 24/24, p3_600 = 0.9964, same_id = 1/24`, **`+20/24`**).
- `R130-4` (Experience-Shaped Plasticity): **PASS**
  - `4a [Adaptive RLS 4-Unit Bi]`: **`adapt = 0.62733` vs. `best_fixed(0.96) = 0.61550`** (**`gap = +0.01182, wins = 24/24`**);
  - `4b [Unit alpha 2×2 Swap]`: **`aF = 0.9741, aM = 0.0473 (+0.9267)`**, **`bit_exact = 24/24`**, **`aM > aF = 48/48`**.
- `R130-5` (Legal Action Memory vs. Parasitic Echo & Intermittent Takeover Return): **FAIL** (`misattr = 0`, `max_cons = 1.14e-13`)
  - `5a [Archetype Discrim]`: **`FastEcho = 0/24`**, **`Legit = 24/24 (fz = 1.0000)`**, **`Distractor = 0/24`** -> sub-gate PASS;
  - `5b [Intermittent Fixed-Int, 24,576 steps]`:
    - `M127 Fixed-Int`: **`FullTk = 0.74230`** vs. `Both = 0.72952 (+0.01278)` vs. `protOFF = 0.72604 (+0.01626)`;
    - `Xor-M63 Fixed-Int`: **`FullTk = 0.78441`** vs. `Both = 0.76477 (+0.01964)` vs. `protOFF = 0.77367 (+0.01074)`.
  - **Honest root cause (gate kept `FAIL`, confound noted)**: `FullTk` beat both `Both` and `protOFF` on both worlds, but two of the four individual margins (`+0.01278` and `+0.01074`) fell slightly below the tightened `+0.015` per-schedule threshold. Moreover, `s13_0.rs` evaluated `R130-5b` with 2 channels and `gamma = 0.0` (rather than Stage 12.7's 4 channels and `gamma = 0.80`), so the higher absolute scores vs. Stage 12.7 cannot be attributed solely to fixed-origin coordinates.
- `R130-6` (Credit Self-Calibration, Null Silence, & Frozen Zero-Shot `7×` Price Jump): **PASS** (`max_cons = 8.88e-16`)
  - `6a [Null Silence]`: **`false_struct = 0/24`**, **`ver>30% = 0/24`**, `|bias| = 0.0138`, `vov = 0.0063`;
  - `6b [7× Price Jump 0.08 -> 0.55 -> 0.08, FROZEN]`: **`SelfModel ret = (0.7470, 0.6184, 0.7483), trap_ver = (1.00, 0.00, 1.00)`** vs. `Action-ISLA = (0.7552, 0.5116, 0.7570)` (**`+10.68 pp` at `c = 0.55`**), `hi_vov(trap = 0.339, clean = 0.014)`, **`frozen_exact = 24/24`**.

## Specifications

Active specifications on `master`:
- [docs/SPEC-STAGE13.0.md](docs/SPEC-STAGE13.0.md) (Stage 13.0 Frozen Pre-Registration)
- [docs/SPEC-STAGE13.1.md](docs/SPEC-STAGE13.1.md) (Stage 13.1 Frozen Pre-Registration)
- [docs/SPEC-STAGE13.2.md](docs/SPEC-STAGE13.2.md) (Stage 13.2 Frozen Pre-Registration)
- [docs/SPEC-STAGE13.4.md](docs/SPEC-STAGE13.4.md) (Stage 13.4 Frozen Pre-Registration)
- [docs/SPEC-STAGE13.5.md](docs/SPEC-STAGE13.5.md) (Stage 13.5 Frozen Pre-Registration)
- [docs/SPEC-STAGE13.6.md](docs/SPEC-STAGE13.6.md) (Stage 13.6 Frozen Pre-Registration)
- [docs/SPEC-STAGE13.7.md](docs/SPEC-STAGE13.7.md) (Stage 13.7 Frozen Pre-Registration)
- [docs/SPEC-STAGE13.8.md](docs/SPEC-STAGE13.8.md) (Stage 13.8 Frozen Pre-Registration)
- [docs/SPEC-STAGE13.9.md](docs/SPEC-STAGE13.9.md) (Stage 13.9 Frozen Pre-Registration)

Archived specifications (`SPEC.md`..`SPEC-STAGE12.8.md`) are preserved verbatim on `archive/v2-symbolic` (`496e244`) and `archive/v2-stage12` (`16b6d66`).
