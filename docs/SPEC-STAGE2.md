# ISLA v2 Stage 2 Specification and Pre-Registration

> **Scope**: Built directly on top of the frozen Stage 1 core (`docs/SPEC.md`, `1,196` production lines in `gate.rs`, `expr.rs`, `learner.rs`, `control.rs`, untouched). Stage 2 adds a single domain-agnostic module (`crates/isla-core/src/abstractor.rs`, budget `< 650` `rustfmt` lines) testing **Level 2 recursive abstraction**:
>
> **Can an online learner synthesize a reusable parameterized predicate from elementary arithmetic, store it in a Tier-1 library to reduce learning cost on downstream tasks, compress a zero-error concrete rule into competing loop generalizations under an MDL + measured-compute objective with a diversity-preserving frontier, actively query distinguishing points (`49`, `121`, `77`/`143`) to falsify weaker hypotheses, and reject incompressible white noise?**

---

## 1. Stage 2 Architectural Pillars (Zero Domain Names)

1. **Elementary Step-Counted Expression AST (`NumExpr` / `BoolExpr`)**:
   - Arithmetic primitives: `Arg(i)`, `Const(u32)`, `Add`, `Sub`, `Mul`, and bounded shift-and-subtract remainder `RepeatSub(a, b)` (`while bv > 0 && av >= bv { av -= bv * 2^k }`, counting every loop step). Note: `RepeatSub` is an explicit bounded remainder primitive in the Stage 2 grammar rather than discovering division from `Add`/`Sub` alone.
   - Predicate & control primitives: `Eq`, `Lt`, `Le`, `Not`, `And`, `Or`, `Call(op_id, args)` (invoking a promoted `OpLibrary` predicate), and bounded quantifiers `ForAll` / `Exists` over an integer loop variable with an arbitrary `BoolExpr` stopping guard.
   - **No built-in `%`, divisibility, square-root, square, or primality primitives.** Every evaluation returns `(Option<bool>, vm_steps)` capped at a strict step budget (`MAX_VM_STEPS = 16_000`). Exhausting `MAX_VM_STEPS` strictly returns `None` (unknown — never a fake deterministic boolean!) while measuring actual runtime compute cost $C_{\text{compute}}(H)$.
2. **Tier-1 Reusable `OpLibrary` & Hierarchical Fallback (Cross-Task Transfer + Negative-Transfer Immunity)**:
   - Newly synthesized predicates follow a three-tier permission hierarchy: **Tier 1 (Thinking / Refinement Seed)**: `validated(12, 0.0)`; **Tier 2 (Prediction / Active Rule)**: `validated(12/14, 0.35)`; **Tier 3 (`OpLibrary` Promotion)**: `validated(20, 0.50)` with `brier_ema < 0.03`.
   - Once promoted, any downstream `Abstractor` sharing the library evaluates `OpLibrary` candidates first (short-circuiting Tier 2 when a library candidate cuts recent error by $\ge 50\%$ or to $0$) while **always retaining elementary arithmetic fallback** whenever library reuse fails to explain the residual, preventing irrelevant library ops from blinding discovery.
   - *Scope note on `T5a`*: the `13.00x` search-evaluation reduction reflects **reuse-first prioritization** of promoted library ops ahead of elementary arithmetic rather than worst-case search-space shrinkage if enumeration order is inverted.
3. **Idle Zero-Error Anti-Unification + Diverse Frontier + Unlabeled Compute Profiling**:
   - Even when the active concrete rule achieves **0% error** on all observed examples, `compress_idle()` inspects repeated concrete clauses `And([T(x, k_1), T(x, k_2), ..., T(x, k_m)])` ($m \ge 3$) and anti-unifies the concrete parameter $k_i$ into a loop variable $v \ge k_1$ with generic stopping guards (`v <= k_m + 2`, `v < x`, `v * v <= x`).
   - Freshly compressed candidates (`prosp_obs == 0`) immediately join the Tier-1 frontier for disagreement querying (`select_query`), but **cannot bypass** prospective `EvidenceGate` validation (`validated(12, 0.35)`) to win `best_hypothesis()` or `predict()`.
   - `profile_compute(&mut self, inputs, lib)` separates unlabeled runtime `vm_steps` measurement (strictly on training-domain inputs, touching zero labels or gates) from supervised prediction validation.
   - Objective function:
     $$J(H) = L(H) + \beta \cdot L_{\text{prosp}}(D \mid H) + \lambda \cdot \bar{C}_{\text{compute}}(H)$$
   - **Diversity-preserving frontier** (`<= 6` slots): protects the incumbent `active` belief plus (i) lowest prospective error, (ii) lowest $J(H)$, (iii) shortest $L(H)$ among low-error survivors, (iv) lowest $\bar{C}_{\text{compute}}(H)$ among low-error survivors, and newest low-error proposals.
4. **Unified Active Falsification**:
   - `select_query(&self, candidates)` is strictly read-only (`&self`), selects the unlabeled candidate maximizing plausibility-weighted predictive variance across the surviving frontier, and assigns `0.0` epistemic value to pure Noisy-TV slots.

---

## 2. Hard Invariants

- **Stage 1 untouched**: `gate.rs`, `expr.rs`, `learner.rs`, `control.rs` remain `< 1,200` lines and all Stage 1 unit tests + `verify` + `stage1` (`T1..T4a`) continue passing identically.
- **Stage 2 footprint budget**: `crates/isla-core/src/abstractor.rs` strictly `< 650` `rustfmt --edition 2024` production lines; zero `HashSet`/`VecDeque`; zero task-named identifiers (`prime`, `sqrt`, `square`, `divisor`, `mod`).
- **Read-only query & checkpoint byte parity**: `predict`, `select_query`, `best_hypothesis` take `&self` and mutate zero bytes; `save_bytes`/`load_bytes` reproduces exact mid-run continuation byte-for-byte.
- **Strict prospective validation**: candidates are never scored on the retrospective buffer that proposed them; white-noise sequences produce `0` promoted library ops or active generalized rules.

---

## 3. Stage 2 Confirmatory Suite (`T4b`, `T5a..T5d`) & Boundary Probe (`D4`)

**Seed Disjointness**:
- Dev / unit tests: `9900..=9999`
- Stage 2 confirmatory suite (`T4b`, `T5a`, `T5b`, `T5c`, `T5d`): 12 unseen seeds `20300..=20311`
- Stage 2 non-gating boundary probe (`D4`): 12 unseen seeds `20400..=20411`

| ID | Task | Frozen Acceptance Criteria (12 seeds `20300..=20311`) |
|---|---|---|
| `T5a` | **Primitive Invention & Cross-Task Transfer** (Task 0: periodic/multiple stream `(a, b) -> y` with ONLY elementary arithmetic -> discovers & prospectively validates `RepeatSub(a, b) == 0` -> promotes to `OpLibrary`; Task 1: unseen common-factor task `(x, y)` comparing search evaluations WITH library vs WITHOUT library) | `12/12` seeds: Task 0 promotes a 100%-accurate predicate into `OpLibrary` (`extrap_acc >= 0.99`); Task 1 solves unseen `(x, y)` with `extrap_acc >= 0.98` and strictly fewer search evaluations WITH library than cold-start WITHOUT library (`>= 2.0x` reduction on `12/12`) |
| `T4b` | **Autonomous Competing Hypothesis Generation & Active Falsification (`49`, `121`, `77`/`143`)** (online stream `2..=48` ONLY using promoted `OpLibrary` — NO hardcoded `H_A`/`H_B`! Idle zero-error compression generates competing hypotheses without bypassing `best_hypothesis()`; Query 1 selects `49` over `{47, 49, 53, 55, 59, 61, Noisy-TV}`; Query 2 selects `121` or `143` to falsify fixed-bound `<= 7`; adversarial square-exclusion decoy check selects `77`/`143` over `121`) | `12/12` seeds: `2..=48` concrete rule achieves `0` errors; idle compressor autonomously emits `>= 2` zero-error competing generalizations with zero validation bypass; Query 1 picks `49` (`0/12` wasted on Noisy-TV) and falsifies concrete `H_A`; Query 2 falsifies fixed-bound `<= 7`; decoy check picks non-square composite (`77`/`143`) and falsifies square-exclusion shortcut |
| `T5b` | **Strictly Frozen Wide Extrapolation & Runtime Compute Selection (`50..=500 \ {q2_n}`)** (after `T4b` active falsification, run prospective validation and unlabeled `profile_compute()` **strictly on training domain `2..=48`**; then **strictly freeze** (`save_bytes` byte-parity verified!) BEFORE selecting `best_hypothesis()` and evaluating read-only on the `450` unseen points in `50..=500 \ {q2_n}`, unseen key semiprimes/squares in `{121, 143, 169, 221, 247} \ {q2_n}`, unseen primes, unseen non-square semiprimes, and runtime VM step speedup of `v*v <= x` vs `v < x`) | `12/12` seeds: zero test-set mutation (`save_bytes` identical before/after eval); best $J(H)$ hypothesis scores `1.000` on unseen key points, `>= 0.99` on all `450` unseen `50..=500 \ {q2_n}` (primes & non-square semiprimes), AND selects the lower-compute `v*v <= x` procedure over `v < x` with measured runtime VM step speedup `>= 5.0x` |
| `T5c` | **Incompressible Random Sequence Negative Control** (stream `(n, rand_bit)` for `n = 2..=140` through the exact same Stage 2 abstractor) | `12/12` seeds: `0` promoted library ops and `0` generalized hypotheses passing prospective `EvidenceGate` |
| `T5d` | **Polluted-Library Negative-Transfer Control** (pre-populate `OpLibrary` with 3 irrelevant binary ops `Eq(a, b)`, `Lt(a, b)`, `Eq(Add(a, b), 0)` and run `2..=48 -> compress -> 49/121 -> 2..=48 validation + unlabeled compute profile -> strictly frozen 50..=500 \ {121}`) | `12/12` seeds: elementary arithmetic fallback is never blinded (`comp >= 2`, strictly frozen unseen `50..=500 \ {121}` accuracy `>= 0.99`, and runtime VM speedup `>= 5.0x`) |

### Stage 2 Boundary Probe (`D4`, Non-Gating, Seeds `20400..=20411`)

- **`D4` (Strict Cold-Start Primality WITHOUT Prior Library Transfer)**: runs `2..=48 -> 50..=200` on an **empty `OpLibrary`** under the same bounded search budget, measuring honestly whether single-shot cold-start can simultaneously invent `RepeatSub == 0` AND loop abstraction from `(n, is_prime(n))` alone, vs requiring developmental cross-task transfer (`T5a -> T4b`).

---

## 4. Stop Conditions and Rollback Rules

- If `abstractor.rs` exceeds `650` `rustfmt` lines or introduces any domain-specific primitive (`%`, `sqrt`, `is_prime`, `is_square`), stop and simplify.
- Failing gates on `20300..=20311` and boundary results on `20400..=20411` remain reported honestly without post-hoc threshold tuning.
