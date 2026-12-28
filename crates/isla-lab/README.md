# `isla-lab`: Verification & Pre-Registered Stage Records

`crates/isla-lab` contains hard architectural invariant verification (`verify`), fast dev tests, and strictly pre-registered unseen-seed confirmatory suites for `MetaPhasePoolAgent`.

## CLI Usage

```bash
RUSTFLAGS="-D warnings" cargo build --release --offline -j 2 -p isla-lab
./target/release/isla-lab verify
./target/release/isla-lab stage14_0
./target/release/isla-lab stage14_1
./target/release/isla-lab all
```

- `src/lib.rs`: deterministic parallel seed mapper `par_map_seeds` (`std::thread::scope`, `ISLA_THREADS` override, exact `0..N` bit-identical aggregation).
- `src/verify/{mod.rs, meta_phase.rs}`: hard architectural invariant verification (`verify`).
- `src/dynamics/s14_0/`: Stage 14.0 confirmatory suite (`32300..=32347`) and dev tests (`871000..=874999`).
- `src/dynamics/s14_1/`: Stage 14.1 confirmatory suite (`32400..=32447`) and dev tests (`881000..=884999`).

---

## Stage 14.1 Confirmatory Status (`docs/SPEC-STAGE14.1.md`, Frozen at `4657d57`, 48 Unseen Seeds `32400..=32447`)

Zero edits to `crates/isla-core/`, `crates/isla-lab/src/`, or `docs/SPEC-STAGE14.1.md` after freeze commit `4657d57`. Stage 14.1 confirmatory summary: **`FAIL (5/6)`**, recorded verbatim without post-hoc threshold edits:

- `R141-1` (Unified Equations, Fixed `P0-3` Terminal, Spatial No-Collapse & Divisive MoE, & Hard Contracts, 48 Unseen Seeds `32400..=32447`): **PASS**
  - `1a [SharedEqDebts]`: **`ok = 48/48`** (PASS);
  - `1b [P0-3 FixedTerm]`: **`ok = 48/48`** (PASS);
  - `1c [SpNoCollapse & MoE]`: **`ok = 48/48`** (PASS);
  - `1d [P0-1/2/Perm/+100]`: **`p01 = 48/48 (0.000e0)`**, **`p02_lock = 48/48 (0.000e0)`**, **`wd = 48/48`**, **`perm = 48/48 (5.829e-16)`**, **`shift = 99.98% (>=90%: 48/48)`** (PASS).
- `R141-2` (Conditional Habit Overriding `90/10 B:C` Paired Spatial Ablation & `SP2`, 24 Unseen Seeds `32400..=32423`): **PASS**
  - `2a [90/10 B:C Full]`: **`B = 100.0%, C = 95.1%, Both = 95.1%, Dir = 98.8%`** | `NoBus Both = 51.6%` | **`Full - NoBus = +43.42pp [+32.36, +54.17] (23/0)`** (PASS);
  - `2b [SP2 Anomaly]`: **`Norm = 99.3%, Anom = 71.1%, spR2(WN) = 0.0000`** (PASS).
- `R141-3` (Natural Embodied `ABC-XOR` Funnel + Counterfactual & `ABC-1/2` Regression, 24 Unseen Seeds `32400..=32423`): **FAIL**
  - `3a [ABC-XOR n=24]`: `Funnel A = 16/24 (>=16 PASS), +B = 16/24 (>=15 PASS), +C = 6/24 (>=6 PASS, 3x Stage 14.0's 2/24)` | `A% = 35.0%, lC = 70.1% (>=68.0% PASS)` | `CF(n=17): B = 93.3% (>=92.0% PASS), C = 69.8%, Both = 65.7% (>=58.0% PASS),` **`Dir = 84.6% < 85.0% (FAIL by -0.4pp)`**;
  - `3b [ABC-1 Natural]`: **`A = 64.6%, lC = 91.4%, OK = 24/24`** (PASS);
  - `3c [ABC-2 EqNorm]`: **`A = 50.3%, lC = 85.1%, OK = 17/24`** (PASS).
- `R141-4` (Multi-Hop Recursive Bootstrapping `MB1` & `MB2` + Frozen `PeerLesion`, 24 Unseen Seeds `32400..=32423`): **PASS**
  - `4a [MB1 Full]`: **`late = 93.9%`**, `Unrel = 52.5%` | **`Full - Unrel = +41.40pp [+34.81, +47.09] (23/1)`**;
  - `4a [MB1 FrozenLes]`: **`full = 95.51% | cut_sp2sp = 78.26% | 1pass = 95.51% | cut_all = 50.31%`**;
  - `4b [MB2 Full]`: **`2k = 100.0%`**, `Unrel = 69.0%` | **`Full - Unrel = +30.95pp [+24.26, +37.53] (24/0)`**;
  - `4b [MB2 FrozenLes]`: **`full = 99.90% | cut_sp2sp = 99.90% | 1pass = 51.89% | cut_all = 50.18%`**.
- `R141-5` (Noise Silence `U1`, `U2`, `SP3` + `PureNoise` Disclosure & Frozen `T3` Revisit, 24 Unseen Seeds `32400..=32423`): **PASS**
  - `5a [U1 AR(1) Drift]`: **`actGate >= 0.5 = 0.03%, dQ_RMS = 0.0095`** (PASS);
  - `5b [U2 State/3Act]`: **`StateOnly_rms = 0.0012 | 3Act_Hit = 100.00%, max|Q[0]| = 0.000e0`** (PASS);
  - `5c [SP3 Silence]`: **`StateOnly bad = 0/24, rms = 0.0004`** | `PureNoise (disclosed) bad = 8/24, rms = 0.0137, max|dQ| = 1.795` (PASS);
  - `5d [T3 Revisit]`: **`FrzA@16 = 78.1%, FrzA@24 = 89.2%, FrzB@24 = 84.2%`** (PASS).
- `R141-6` (Continuous-Time Zero-Shot Cross-`dt` Transfer `CT2`, 24 Unseen Seeds `32400..=32423`): **PASS**
  - `6a [CT2 ZeroShot]`: **`dt = 1.0: 0.974, dt = 0.5: 0.932, jitter: 0.980`** (PASS).

---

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
