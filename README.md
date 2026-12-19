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
>
> **Authorship Disclosure**: The Rust codebase, tests, and technical specifications in this repository were primarily authored by Large Language Models (LLMs) under human direction covering research goals, architectural boundaries, and experimental design.

## Workspace Layout

- **`crates/isla-core`** (only `serde` + `serde_json` dependencies; zero `HashSet`/`VecDeque`):
  - `src/dynamics/mod.rs`: anonymous signed ports (`Src`, `SignedSrc`) and public re-exports.
  - `src/dynamics/unified/mod.rs` & `unified/evo.rs`: `UnifiedDynAgent`, `RolloutView<'a>`, `RolloutStep`, fixed-origin multi-target prediction (`r_core`, opt-in `u_core`, `obs_core`), conserved Kahan trophic economy, and atomic cone evolution.
  - `src/dynamics/unified_stats.rs`: `UnifiedDynConfig` (24 clean fields + isolated `ProbeOverrides`), fixed-origin `LinRls` with exact one-time intercept shift on membership change, `BlockStat`, shared `WeightedArmStat`, and `TwoArmStat`.
  - `src/dynamics/unified_nom.rs`: multi-channel residual & 2nd-order `Propose != Validate` nomination (`err_vec`).
  - `src/dynamics/takeover.rs`: `TakeoverController` reusing shared `WeightedArmStat` (contemporaneous randomized AB/BA paired trials/probation, `fb_step` clock, non-escalating `Incomplete` exit).
  - `src/dynamics/credit_cal.rs`: `CreditCalibrator` composing two native `UnifiedDynAgent(act_dim = 1)` instances over split-half unbiased gross Value of Verification.
- **`crates/isla-lab`**:
  - CLI subcommands: `verify` (6 hard architectural invariant suites), `stage13_0` (`31200..=31223`), and `all`.

## Quick Run

```bash
RUSTFLAGS="-D warnings" cargo test --release --workspace --offline -j 2 -- --test-threads=1
RUSTFLAGS="-D warnings" cargo build --release --offline -j 2 -p isla-lab
./target/release/isla-lab verify
./target/release/isla-lab stage13_0
```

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
  - **Honest root cause (gate kept `FAIL`)**: Fixed-origin coordinates boosted EVERY arm compared to Stage 12.7 (`M127 Both: 0.7141 -> 0.7295`, `M127 protOFF: 0.6916 -> 0.7260`, `M127 FullTk: 0.7249 -> 0.7423`; `Xor-M63 Both: 0.7499 -> 0.7648`, `Xor-M63 protOFF: 0.7639 -> 0.7737`, `Xor-M63 FullTk: 0.7799 -> 0.7844`). `FullTk` still beat both `Both` and `protOFF` on both worlds (and exceeded Stage 12.7's own `+0.01076` M127 vs-Both margin), but two of the four individual margins (`+0.01278` and `+0.01074`) fell slightly below the tightened `+0.015` per-schedule threshold.
- `R130-6` (Credit Self-Calibration, Null Silence, & Frozen Zero-Shot `7×` Price Jump): **PASS** (`max_cons = 8.88e-16`)
  - `6a [Null Silence]`: **`false_struct = 0/24`**, **`ver>30% = 0/24`**, `|bias| = 0.0138`, `vov = 0.0063`;
  - `6b [7× Price Jump 0.08 -> 0.55 -> 0.08, FROZEN]`: **`SelfModel ret = (0.7470, 0.6184, 0.7483), trap_ver = (1.00, 0.00, 1.00)`** vs. `Action-ISLA = (0.7552, 0.5116, 0.7570)` (**`+10.68 pp` at `c = 0.55`**), `hi_vov(trap = 0.339, clean = 0.014)`, **`frozen_exact = 24/24`**.

## Specifications

Active specifications on `master`:
- [docs/SPEC-STAGE13.0.md](docs/SPEC-STAGE13.0.md) (Stage 13.0 Frozen Pre-Registration)

Archived specifications (`SPEC.md`..`SPEC-STAGE12.8.md`) are preserved verbatim on `archive/v2-symbolic` (`496e244`) and `archive/v2-stage12` (`16b6d66`).
