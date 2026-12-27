# ISLA v2 Dynamics (Stage 14.0+: Anonymous Multi-Hop Local Predictive-Coding Core)

ISLA v2 Dynamics (Stage 14.0+) is a backpropagation-free continuous-time online learning prototype built around a homogeneous pool of local predictive-coding assemblies (`MetaPhasePoolAgent`):
1. **Continuous-Time Complex Damped-Pole Receptors (`ReceptorBank`)**: exact analytical zero-order-hold (ZOH) integration over a log-spaced complex damped-pole spectrum `(decay_a, freq_w)` supporting arbitrary continuous physical `dt` and explicit `Option<f64>` missingness (strictly distinct from literal `Some(0.0)`).
2. **Homogeneous Bilinear Dendritic Pool & Unified `V_0 + u^T D + J` Action Field (`DendUnit`, `WorldAsm`, `MiniRls`)**: continuous relaxation time-constant spectrum `tau in {2.4, 0.85, 0.25, 0.0}`, phase-transition consolidation (`ch_mass`, `sp_mass`, `phase_rho`), policy-centered action contrast `D`, action-blind continuation `J`, zero-knob posterior exploration (`choose_action_vec_dt`), and within-frame root-masked spatial self-prediction (`rls_sp`).
3. **Anonymous Multi-Hop Synchronous Peer Relaxation & Local Receiver Plasticity**: crystallized assemblies broadcast over an anonymous lateral peer bus (`N_LAT_PASSES = 2`), with frame-start `sp_bus_x2` snapshot (`0.0` same-frame target reflow), receiver-side presynaptic-energy-gated homeostasis (`LAT_HOME_DEC`), mature-only unborn-spine pruning (`LAT_UNBORN_DEC`), and strictly read-only frozen causal lesion probing (`PeerLesion`).
4. **Hard Causal & Lifecycle Contracts**: deterministic-policy unexecuted-action fixed-origin protection (`P0-2`), unconditional physical-time TD eligibility decay on `reward = None` + explicit `terminal` settling (`P0-3`), affine reward equivariance, 3-action bus permutation invariance, and versioned integrity-validated checkpoints (`P0-4`).

> **Frozen Archives (Strictly Read-Only)**:
> - **`v1` (`73249d7`)**: ISLA v1 (`RelGraph`, `VisualFrontend`, `SymbolCortex`, embodied demos).
> - **`archive/v2-symbolic` (`496e244`)**: Complete Stage 1–12.1 symbolic/relational/transducer/early-`DynAgent` codebase, `SPEC` files, and verbatim PASS/FAIL records.
> - **`archive/v2-stage12` (`16b6d66`)**: Complete Stage 12.2–12.8 unified-dynamics codebase, `verify 7/7`, `stage12_2..stage12_8` suites, `SPEC-STAGE12.2..12.8.md`, and verbatim PASS/FAIL records.
> - **`archive/v2-stage13` (`b3e1b29`)**: Complete Stage 13.0–13.10 unified 4-pillar `UnifiedDynAgent` + `TakeoverController` + `CreditCalibrator` codebase, `verify 6/6`, `equiv_org_probe`, `stage13_0..stage13_10` suites, `SPEC-STAGE13.0..13.10.md`, and verbatim PASS/FAIL records.
> - **`archive/probe-stage13-3-schur-shadow` (`e0232fe`)**: Archived exploratory Stage 13.3 Schur/Shadow probes (`P1`/`P2`/`P3`).
>
> **Authorship Disclosure**: The Rust codebase, tests, and technical specifications in this repository were primarily authored by Large Language Models (LLMs) under human direction covering research goals, architectural boundaries, and experimental design.

## Workspace Layout

- **`crates/isla-core`** (only `serde` + `serde_json` dependencies; zero `HashSet`/`VecDeque`):
  - `src/dynamics/meta_phase/{mod.rs, units.rs, query.rs, step.rs, tests.rs}`: `MetaPhasePoolAgent`, `MetaPhaseConfig`, `MetaPhaseStats`, `PeerLesion`.
- **`crates/isla-lab`**:
  - `src/lib.rs`: pure-stdlib deterministic parallel seed mapper `par_map_seeds` (`std::thread::scope`, `ISLA_THREADS` override, exact `0..N` bit-identical aggregation).
  - `src/verify/{mod.rs, meta_phase.rs}`: hard architectural invariant verification (`verify`).
  - `src/dynamics/s14_0/{mod.rs, part_b.rs, dev_tests.rs}`: Stage 14.0 confirmatory suite (`32300..=32347`) and fast discriminative dev tests (`871000..=874999`).
  - `scripts/dev-quick`: fast isolated local dev-test runner (`target/isla-dev-fast`, `LTO=off`, incremental, `-D warnings`).
  - CLI subcommands: `verify`, `stage14_0` (`32300..=32347`), and `all`.

## Quick Run

```bash
RUSTFLAGS="-D warnings" cargo test --release --workspace --offline -j 2 -- --test-threads=1
RUSTFLAGS="-D warnings" cargo build --release --offline -j 2 -p isla-lab
./target/release/isla-lab verify
./target/release/isla-lab stage14_0
```

## Stage 14.0 Confirmatory Status (`docs/SPEC-STAGE14.0.md`, Frozen at `6c5f351`, 48 Unseen Seeds `32300..=32347`)

Zero edits to `crates/isla-core/`, `crates/isla-lab/`, or `docs/SPEC-STAGE14.0.md` after freeze commit `6c5f351` (Stage 14.0 confirmatory execution recorded at `84b21ed` prior to archiving Stage 13 on `archive/v2-stage13` at `b3e1b29`; Stage 14.0 confirmatory summary: **`FAIL (3/6)`**, recorded verbatim without post-hoc threshold edits):

- `R140-1` (P0-1..P0-4 Hard Contracts, 3-Action Bus Permutation, & Mid-Life `+100` Shift Recovery, 48 Unseen Seeds `32300..=32347`): **FAIL**
  - `1a [P0-1 Reflow]`: **`ok = 48/48, max_reflow = 0.000e0`** (PASS — bit-exact zero same-frame reflow);
  - `1b [P0-2 DetPi]`: **`lock_ok = 48/48 (max_drift = 0.000e0), wd_ok = 48/48`** (PASS — bit-exact unexecuted origin lock + 48/48 executed withdrawal);
  - `1c [P0-3 Elig/Miss/Term]`: **`ok = 24/48` (FAIL)** — verbatim audit of frozen `s14_0/mod.rs` confirms a test-setup defect: after training `a_term` on `rw = (a == 1) == (o3[0] > 0)`, `1c` hardcoded a terminal step `u = [0, 1], r = +1.0` regardless of `o3[0]`, so on the ~50% (`24/48`) of seeds with `o3[0] == -1.0` the contradictory terminal reward triggered one legitimate `0.992x` consolidation-mass decay step before `reset_episode()`, failing `mass_post >= mass_pre` (whereas `elig_decayed < 1e-12`, `miss_ok`, and `term_elig == 0.0` held cleanly and are independently verified in `verify` and `isla-core`); preserved verbatim as `FAIL` without modifying Commit 1;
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
  3. **Narrow `CT2` cross-clock miss (`0.915` vs. `0.920`), `R140-1c` test-setup defect, & open frontiers**: `CT2` zero-shot `dt = 0.5` transfer landed `0.005` shy of `0.92` (`dt = 1.0: 0.943`, `jitter: 0.986`), `R140-1c` remains `FAIL` verbatim due to the contradictory hardcoded terminal reward in frozen `s14_0/mod.rs`, and `SP3 PureNoise` (`7/24 bad`) & `C3` (`45.0%`) remain open frontiers alongside future `O(d)` local diagonal readouts.
