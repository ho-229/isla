# ISLA v2 Stage 12.7 Pre-Registration Specification
## Takeover Credit (`G_i^(k)`), Finite-Resource Structural Retention, & Verification Cost Accounting

**Status**: FROZEN PRE-REGISTRATION (Commit 1) — Core (`crates/isla-core/`), `verify #26`, and this specification are frozen BEFORE running unseen confirmatory seeds `31000..=31023` (Commit 2).
**Seed Separation**:
- Development probes (`crates/isla-lab/tests/stage12_7_dev.rs`): `8800..=8889`
- Hard architectural verification (`verify #26`): `8890..=8899`
- Strictly unseen confirmatory suite (`crates/isla-lab/src/dynamics/s12_7.rs`): `31000..=31023` (24 seeds, NEVER touched before Commit 2).

---

## 1. Core Scientific Question

Under finite structural capacity and real verification costs, can **contemporaneous, self-controlled takeover credit (`G_i^(k)`)** combined with **revocable finite-resource structural retention** distinguish genuinely self-sustaining world structures from parasitic action-echoes and non-stationary background confounds—producing **positive net full-lifetime behavioral return over both the adaptive substrate (`Both`) and zero-cost 1-step observational screening (`OneStepOnly`)** under intermittent feedback, while exposing the horizon-dependent causal value of structural handoff?

---

## 2. Frozen Core Mechanisms & Exact Architectural Boundaries

All changes reside strictly inside `crates/isla-core/src/dynamics/unified.rs` (revocable retention hook) and `crates/isla-core/src/dynamics/takeover.rs` (`TakeoverController`). Zero new unit equations, zero separate metacognitive controllers, zero hardcoded permanent horizon laws (`block_len`, `max_pairs`, `probation_stride`, `probation_pairs`, `max_gap_aborts`, `screen_z`, `trial_z` are all explicit `TakeoverConfig` parameters). Legacy defaults (`enable_adaptive_rls = false`, `enable_adaptive_alpha = false`, empty `retained_roots`) preserve Stage 12.2–12.6 behavior bit-for-bit.

1. **P0 Credit-Attribution Consistency (`PolicyRole` + Gap Discontinuity)**:
   - Every executed step carries an explicit `PolicyRole` (`NormalSubstrate`, `NormalStruct`, `TrialWarmStart`, `TrialControl`, `ProbationWarmStart`, `ProbationControl`).
   - `sync_heads_and_retention()` runs BEFORE crediting every transition and immediately cancels any active trial or probation referencing an evicted incumbent, challenger, or probation opponent.
   - Any `missing/censored` feedback step (`reward_obs == None`) forces `learn = false` on the substrate and immediately discards any in-progress partial block or unpaired arm (`discard_partial_blocks_on_gap()`), guaranteeing `misattributed_steps == 0` and zero stitching across discontinuous control history.
2. **P0 Strictly Contemporaneous Paired Contrast (`PairCursor` + `PairedStats`)**:
   - Both initial trials (`inc == None`, paired against contemporaneous uniform actions) and replacement trials (`inc == Some`, paired against the incumbent)—as well as long-horizon probation—compare strictly contiguous pairs `(cand_mean - ref_mean)`. No stale historical reward baseline is ever used to award takeover credit.
   - Per-pair arm order (`AB` vs `BA`) is independently randomized from a serialized, deterministic PRNG inside `TakeoverModel` (preserving read-only immutability and byte-exact checkpoint continuation) to break worst-case periodic phase synchronization.
   - **Scope clarification**: Per-pair randomization breaks adversarial fixed-phase synchronization (`24/24 -> <= 2/24`) down to finite-sample statistical Type-I error; it is NOT claimed to make false positives mathematically zero under arbitrary adversarial schedules.
3. **P0 Effective Feedback Clock & Non-Escalating `Incomplete` Exit**:
   - Nomination (`fb_step >= 600 && fb_step % 128 == 0`) and cooldowns advance strictly on effective rewarded steps (`fb_step`), eliminating wall-clock phase locking against periodic feedback schedules.
   - **Hard Principle**: *Insufficient evidence may terminate verification (`Incomplete / Unknown`), but must NEVER increase action authority.*
   - When consecutive gap aborts (`>= max_gap_aborts`) or non-progress rewarded steps prevent completing a contiguous pair, an active trial or probation exits cleanly as `Incomplete`:
     - An incomplete trial drops `trial = None`, immediately revoking its temporary retention root without incrementing `refuted_count`.
     - An incomplete probation drops `probation = None`, **restores `inc` to `prev_inc` if still alive (or returns to `None` / substrate if `prev_inc` was `None`)**, immediately revokes the unverified challenger's retention root, keeps `refuted_count` unchanged, and applies only a brief yield cooldown (`256 fb_steps`) so the candidate remains re-nominatable when longer feedback windows resume.
4. **Revocable Finite-Resource Structural Retention (`UnifiedDynAgent::set_retained_roots`)**:
   - Approved incumbent, active trial challenger, and probation rollback incumbent (plus their transitive `ancestor_cone`) are exempted from eviction while active in those roles.
   - Retained units continue to consume `max_units` capacity (hitting a hard ceiling when all slots are retained) with **zero free energy, zero free conductance `c`, and zero free action authority**, and immediately become evictable again once retention is revoked.
5. **Explicit Verification Cost Accounting**:
   - `TakeoverStats` separates `verify_steps / verify_reward`, `normal_fb_steps / normal_fb_reward`, `missing_steps`, eviction aborts, incomplete exits, and `misattributed_steps`, enabling direct apples-to-apples comparison between `VerifyMode::FullTakeover` and `VerifyMode::OneStepOnly` under identical structural protection and handoff policies.

---

## 3. Hard Architectural Invariants (`verify #26`, dev seeds `8890..=8899`)

`check_stage12_7_takeover_credit` in `crates/isla-lab/src/verify/takeover.rs` must PASS alongside all 25 prior checks (`verify 26/26`):
1. Revocable finite-resource retention (seed `8890`): `c == 0.0`, `energy <= 1e-9`, `conservation_error < 1e-12`, hard `max_units` ceiling freezes mutations when all slots are retained, and revocation restores evictability.
2. Mid-verification triple contract & zero misattribution (seed `8891`): read-only query byte-exactness, `step_frozen` preserves `model_bytes()`, mid-verify 64-step `save_bytes`/`load_bytes` continuation is byte-identical, `misattributed_steps == 0`, `conservation_error < 1e-12`.
3. Background-drift (`0/0.4 -> const 0.5` and `-> indep 90%`) and 16-phase 256-step periodic `1000100110011001` negative controls (seeds `8892..=8893`): zero retention on drift, non-vacuous `16/16` nominations with `<= 2/16` false keeps on periodic background.
4. Phase-lock immunity (`64miss -> 64fb`, seed `8894`) and non-escalating `Incomplete` probation exit on `8/8` for both `prev_inc = None` (seed `8895`) and `prev_inc = Some(old)` (seed `8896`), with `refuted_count == 0` and clean recovery on continuous resume.
5. Dual white-noise silence (fair 50/50 5-ch 2-act & 5%-sparse 5-ch 3-act, 6,000 steps, seeds `8898..=8899`): zero false approvals, `misattributed_steps == 0`, `conservation_error < 1e-12`.

---

## 4. Pre-Registered Confirmatory Suite (`D127-1`..`D127-5`, 24 Unseen Seeds `31000..=31023`)

All five gates are evaluated ONCE on `31000..=31023` and recorded verbatim without post-hoc edits. Overall Stage 12.7 PASS requires ALL FIVE gates (`D127-1..D127-5`) to pass.

### `D127-1`: P0 Integrity, Confound/Schedule Counterexamples, & White-Noise Silence
- **Background-drift & periodic negative controls**:
  - `LowBg(0/0.4)->Const0.5` and `HighBg(0.6/1.0)->Const0.5`: `0/24` false approvals (with `trials_started > 0`);
  - `LowBg(0/0.4)->Indep90%`: `<= 1/24` retained incumbents;
  - `Periodic256` (`1000100110011001`, 16 steps/bit, 16 phases × 24 unseen seeds = 384 runs): non-vacuous `nominated == 384/384`, `false_kept <= 8/384`, `worst_phase <= 3/24`.
- **Feedback-clock & non-escalating `Incomplete` lifecycle**:
  - `64fb->64miss` and `64miss->64fb`: `24/24` started AND `24/24` completed probation in BOTH phases;
  - `PostNom 8/8` & `32/32`: `0/24` stuck, `24/24` `Incomplete` exit with `retained_cone_len == 0` and `refuted_count == 0`, `24/24` approved after resume; `PostNom 64/64`: `24/24` completed;
  - `PostProb(None) 8/8` & `32/32`: `0/24` leaked authority (`inc_id == None`), `24/24` freed unrefuted, `24/24` completed after resume;
  - `PostProb(Old) 1/1`, `8/8`, & `32/32`: `0/24` leaked unverified `new`, `24/24` restored `old` with `refuted_count(new) == 0`, `24/24` upgraded after resume.
- **White-noise silence (6,000 steps, 5-ch)**:
  - Four arms (`fair50 2act Full/1Step`, `sparse5% 3act Full/1Step`): each `<= 1/24` false takeovers.
- **Universal ledger invariant**: `misattributed_steps == 0` and `max_cons < 1e-12` across all runs.

### `D127-2`: Controlled Archetype Discrimination + Preserved Autocorrelation `DIAG`
- **Gated archetypes (12,000 steps, `PureStruct`)**:
  - `FastEcho(Act, α=1.0)` on M127: `kept <= 2/24`;
  - `Legit(Act, α=1.0)` on Anti-Action: `kept >= 22/24` and mean `fz >= 0.98`;
  - `Distractor(Obs1)` on Anti-Action: `kept == 0/24`;
  - `misattributed_steps == 0`.
- **Preserved-baseline `DIAG` boundaries** (non-gating, reported verbatim alongside their original planned reference thresholds so standards never silently erode):
  - `SlowEcho(Act, α=0.0625)` on M127 (orig ref `<= 5/24`);
  - `Genuine(Obs0, α=0.0156)` on M127 under `substeps=2` (orig ref `>= 15/24`).

### `D127-3`: Explicit Verification Cost Accounting Over Full Intermittent Lifetimes (24,576 Steps)
- Four schedules: `M127 Fixed-Int (256/256)`, `M127 Rand-Int (128..384)`, `Xor-M63 Fixed-Int (256/256)`, `Xor-M63 Rand-Int (128..384)`.
- Seven arms: `FullTk(prot=ON)`, `1Step(prot=ON)`, `FullTk(prot=OFF)`, `Both(12.6)`, `Alpha-Only`, `Zero-Unit-RLS`, and `FixedFullDict`.
- All per-schedule `total`, `fb`, `gap`, `vsteps`, `vret`, win counts, and **per-environment regressions** (including any schedule where `FullTk < 1Step` or `FullTk < FixedFullDict`) are reported verbatim.
- **Pass Gate**:
  - Equal-weight 4-schedule mean: `FullTk(prot=ON) - Both >= +0.015`, `FullTk(prot=ON) - 1Step(prot=ON) >= +0.006`, AND `FullTk(prot=ON) - FullTk(prot=OFF) >= +0.015`;
  - `FullTk(prot=ON) > Both(12.6)` on ALL 4 individual schedules;
  - `misattributed_steps == 0` and `max_cons < 1e-12` across all arms.

### `D127-4`: Strict Post-`None` Real-`eps=0.10` Forked Causal Handoff Value & Mid/Long-Horizon Advantage
- Triggered strictly on the step AFTER the agent actually observes its first `None` on each missing gap (`256/256` schedule, 24,576 steps), retaining real `eps = 0.10` and running read-only 128-step unrewarded rollouts (`TakeoverController` vs native substrate) on `M127` and `Xor-M63`.
- Separately reports: (i) conditional-on-incumbent 128-step delta, (ii) all-gaps deployed 128-step delta, and (iii) conditional horizon bins `[1..16]`, `[17..64]`, `[65..128]`.
- **Pass Gate** (explicitly scoped to mid/long-horizon relative advantage; positive short-horizon gain is allowed):
  - On BOTH `M127` and `Xor-M63`: conditional 128-step `delta >= +0.030`, all-gaps deployed 128-step `delta >= +0.020`, AND long-horizon `[65..128]` advantage `>= +0.045`.

### `D127-5`: Continuous Feedback Non-Collapse & Frozen Retention
- Continuous feedback runs (`M127 24k`, `Anti-Action 12k`, `Xor-M63 24k`, `PureStruct`), comparing `FullTk(prot=ON)` against zero-delay `1Step(prot=ON)` verbatim:
  - **Pass Gate**: `Anti-Action` `fz >= 0.98` & `inc >= 22/24`; `M127` `fz >= 0.70` & `inc >= 22/24`; `Xor-M63` `fz >= 0.72` & `inc >= 22/24`; `misattributed_steps == 0`, `max_cons < 1e-12`.
  - Per-world delta vs zero-delay `1Step(prot=ON)` is logged verbatim as verification-delay cost accounting.

---

## 5. Stop Conditions & Rollback Policy

- Any failure in `D127-1..D127-5` is recorded verbatim as `FAIL` in `README.md` with zero post-hoc threshold tuning, seed filtering, or silent core edits after Commit 1.
- Branch `v1` (`73249d7`), `crates/isla-core/src/relation/`, and all prior frozen specifications (`docs/SPEC.md`..`docs/SPEC-STAGE12.6.md`) remain strictly untouched.
- Following Stage 12.7 confirmatory evaluation, stop enumerating hand-crafted credit patches and proceed directly to Stage 12.8: testing whether the system can learn from downstream external outcomes when to distrust and revise its own credit estimators.
