# ISLA v2 Stage 12.1 Specification (Pre-Registered & Frozen Before Confirmatory Runs)

## 1. Research Question & Scope (Pure Integrity Fixes — Zero New Patches)

Independent post-hoc audit of Stage 12 (`040faa3` / `2585618`) established four decisive facts:
1. **Trophic credit is causally dependency-specific**: in `D12-2`, shuffling the recipient of downstream trophic payouts collapses accuracy to `Trophic-OFF` levels (`96.48%` Normal vs `58.83%` Shuffled vs `61.02%` OFF under `enable_gating = false`), and `19/20` solved seeds contain an upstream parent with zero direct surplus and zero behavioral authority whose ablation drops accuracy by `>= 43.8 pp`.
2. **Two theoretical 1-unit ceilings in `SPEC-STAGE12.md` must be retracted/corrected**:
   - On `E2` (`y_t * c_{t-1}`), a single gated unit (`x_t = c_t` if `y_t = +1` else `x_{t-1}`) achieves `62.5%` (`> 50%`); however, under `enable_gating = false` the `50.0%` 1-unit ceiling holds strictly, and on a 4-input product `y_t = a_t b_t c_t d_t` the `50.0%` 1-unit ceiling holds strictly even with gating enabled (since every unit has at most 3 input ports).
   - On `D12-3` (`Food+Check`), a single leaky unit with a piecewise threshold reaches `0.8186`, and `Check` returns a constant `0.8` without revealing hidden observations; thus `D12-3` tests selective fallback / confidence calibration rather than active information acquisition.
3. **Three true structural/accounting/lifecycle integrity bugs in `dynamics/mod.rs`**:
   - **Dangling parent references (`8/24` in `D12-2` ON)**: `has_warming_child` stopped protecting parents once a child reached `auth_age >= 240`, allowing `evict_unit_at` to delete a referenced parent and silently turn its `lookup_state` into `0.0` (mutating gated ports `l` into fixed `0.5` leak rates).
   - **Unlogged eviction dissipation (`cons_ok = 11/24, max_err = 1.16e-2`)**: `evict_unit_at` removed a unit without recording its residual in-transit `pass_buf`.
   - **Same-tick zombie re-promotion**: `maybe_promote_or_demote` demoted a harmful/starved unit without clearing its pre-promotion `TrialProbe` before running Step 2 promotion on the same tick, causing stale Phase-1 `TrialProbe` scores to resurrect demoted units every `grace_steps` under pure white noise.
4. **No new controller patches**: Stage 12.1 deliberately adds **zero** `DyadProbe`, **zero** mutation-schedule tweaks, and **zero** threshold changes. It fixes **only** the three integrity bugs above, adds the first-class `shuffle_trophic_recipient` ablation flag, and establishes a clean, bug-free baseline before equation-level exploration (Stage 12.2).

## 2. Minimal Integrity Changes (`crates/isla-core/src/dynamics/mod.rs`)

1. **Zero-Dangling-Reference Atomic Dependent-Cone Eviction**:
   - Added read-only `DynAgent::dangling_ref_count(&self) -> usize` (hard invariant: `0` at every evolution step).
   - When recycling a non-authorized victim `u` (`age >= grace`, `!is_promising(u)`), compute its transitive dependent cone $D(u)$ (all living units directly or transitively referencing any unit in $D(u)$).
   - `u` is protected if any other member `c` of $D(u)$ is warming, promising, or thriving neutral (`c.age < grace || is_promising(c) || (c.authorized && c.auth_age < 240) || (!c.authorized && c.energy > init_e)`).
   - If $D(u)$ contains any mature authorized descendant, `u` is eligible **only** under true metabolic starvation (`u.energy <= 0.01`); otherwise `u.energy <= init_e` (unchanged).
   - Eviction atomically removes $D(u)$ (`evict_cone`), guaranteeing `dangling_ref_count() == 0` across arbitrary DAGs and cycles with zero deadlocks on non-authorized dead cycles and zero free immortality for unfed parents.
2. **Closed-System 3-Term Energy Conservation**:
   - Added `DynStats::evicted_pass_buf_total: f64` accumulating `u.pass_buf` upon eviction, enforcing:
     $$|\text{energy\_gained\_total} + \text{pass\_buf\_total} + \text{evicted\_pass\_buf\_total} - \text{ext\_injected\_total}| < 10^{-11}.$$
3. **Clean Demotion Without Zombie Resurrection**:
   - When any authorized unit is demoted in `maybe_promote_or_demote`, its stale `TrialProbe` is cleared, the core is rebuilt, and all trial probes are reset immediately before any subsequent promotion can run.
4. **Matched-Mutation Per-Edge Shuffled-Recipient Ablation**:
   - Added `DynConfig::shuffle_trophic_recipient: bool` (default `false`), routing each `(src_id, parent_id)` trophic share to a fixed deterministic non-self, non-parent living unit hashed by `(seed, src_id, parent_id)` (avoiding per-step Universal Basic Income spraying and leaving the mutation RNG untouched).

## 3. Seed Disjointness & Freeze Boundary

- **Dev tests & `verify #20`**: **`8350..=8397`** (disjoint from all confirmatory seeds).
- **Confirmatory suite (`stage12_1`, `crates/isla-lab/src/dynamics/s12_1.rs`)**: 24 strictly unseen seeds **`30400..=30423`** (disjoint from `30300..=30323` and all prior ranges).
- **Freeze boundary**: `crates/isla-core/src/dynamics/`, `crates/isla-core/tests/stage12_1_dev.rs`, `crates/isla-lab/src/verify/`, and `docs/SPEC-STAGE12.1.md` are frozen in Commit 1 before implementing or running `stage12_1`. `docs/SPEC-STAGE12.md` and `relation/` remain byte-identical.

## 4. Confirmatory Benchmarks & Pass Criteria (`30400..=30423`)

1. **`verify` Check #20 (`stage12_1_integrity`)**:
   - 6,000-step evolution across Normal / Shuffled-Recipient / Trophic-OFF with `dangling_ref_count() == 0` at every tick, `evictions_total > 0`, 3-term conservation `< 1e-11`, and dead 2-cycle atomic GC without deadlock.
   - **Pass**: `PASS` (all 20 verify checks pass).
2. **`D121-1` (Strict 50%-Ceiling 3-Way Trophic Control + Gated Parity on `E2`, `24,000` train / `2,000` frozen eval)**:
   - **`D121-1a` (`enable_gating = false`, mathematically strict 50.0% 1-unit ceiling)**: Normal vs Shuffled-Recipient vs Trophic-OFF.
     - **Gate**: Normal `acc >= 0.90 && fed > 1.0` on `>= 20/24` seeds; Normal beats BOTH Shuffled-Recipient AND Trophic-OFF by `>= +0.20` mean accuracy; `0/24` OFF fed; `dangling_ref_count == 0` and 3-term conservation `< 1e-10` on `24/24` across all 3 arms.
   - **`D121-1b` (`enable_gating = true`, default config)**: Normal vs Shuffled-Recipient vs Trophic-OFF.
     - **Gate**: Normal `acc >= 0.90 && fed > 1.0` on `>= 20/24` seeds; Normal beats BOTH Shuffled-Recipient AND Trophic-OFF by `>= +0.15` mean accuracy; `0/24` OFF fed; `dangling_ref_count == 0` and 3-term conservation `< 1e-10` on `24/24` across all 3 arms.
3. **`D121-2` (Selective Fallback `Food+Check` Regression & Integrity, `24,000` train / `4,096` frozen eval)**:
   - Empty pool, default `DynConfig::new(1, 3, seed)` (explicitly testing selective fallback calibration, not active hidden-state VoI).
   - **Gate**: `mean_ret >= 0.808`, `ret > shuf + 0.005` on `>= 16/24` seeds, `dangling_ref_count == 0` and 3-term conservation `< 1e-10` on `24/24`.
4. **`D121-3` (Reversible Cooperation: Form -> Dissolve under Noise -> Recover, `enable_gating = false`)**:
   - Phase 1 (`18,000` steps `y_t * c_{t-1}`) -> Phase 2 (`6,000` steps unpredictable noise) -> Phase 3 (`18,000` steps `y_t * c_{t-1}`).
   - **Gate**: `>= 16/24` seeds achieve `p1 >= 0.90 && p2_auth == 0 && p3 >= 0.90`, with `dangling_ref_count == 0` at every phase and 3-term conservation `< 1e-10` on `24/24`.
5. **`D121-4` (White-Noise Silence & Strict 4-Bit Product Baseline Measurement)**:
   - **`D121-4a` (White Noise, `4,000` steps)**: `>= 22/24` silent (`auth == 0 && ext_injected <= 1e-9`), `24/24` zero dangling refs & `< 1e-10` conservation.
   - **`D121-4b` (Diagnostic non-gating baseline — 4-bit product `y_t = a_t b_t c_t d_t`, `24,000` steps)**: records unmodified single-tick empty-pool accuracy, `dangling_ref_count == 0`, and `< 1e-10` conservation as the exact pre-Stage-12.2 baseline (expected `~50%` due to single-tick synchronous lag + isolated neutral pool).

## 5. Historical Frozen Files Unchanged

All prior frozen specs and cores — including `docs/SPEC-STAGE12.md`, `crates/isla-core/src/relation/`, `crates/isla-core/src/{gate,expr,learner,control,abstractor,state,tests,value_probe}.rs`, `crates/isla-core/src/transducer/`, `crates/isla-lab/src/blind.rs`, and branch `v1` (`73249d7`) — remain byte-identical.
