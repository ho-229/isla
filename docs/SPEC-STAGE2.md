# ISLA v2 Stage 2 Specification and Pre-Registration

> **Scope**: Built directly on top of the frozen Stage 1 core (`docs/SPEC.md`, `1,196` production lines in `gate.rs`, `expr.rs`, `learner.rs`, `control.rs`, untouched). Stage 2 adds a single domain-agnostic module (`crates/isla-core/src/abstractor.rs`, budget `< 650` `rustfmt` lines) testing **Level 2 recursive abstraction**:
>
> **Can an online learner synthesize a reusable parameterized predicate from elementary arithmetic, store it in a Tier-1 library to reduce learning cost on downstream tasks, compress a zero-error concrete rule into competing loop generalizations under an MDL + measured-compute objective with a diversity-preserving frontier, actively query distinguishing points (`49`, `121`, `77`/`143`) to falsify weaker hypotheses, and reject incompressible white noise?**

---

## 1. Stage 2 Architectural Pillars (Zero Domain Names)

1. **Elementary Step-Counted Expression AST (`NumExpr` / `BoolExpr`)**:
   - Arithmetic primitives: `Arg(i)`, `Const(u32)`, `Add`, `Sub`, `Mul`, and bounded repeated subtraction `RepeatSub(a, b)` (`while a >= b && b > 0 { a -= b }`, counting every loop step).
   - Predicate & control primitives: `Eq`, `Lt`, `Le`, `Not`, `And`, `Or`, `Call(op_id, args)` (invoking a promoted `OpLibrary` predicate), and bounded quantifiers `ForAll` / `Exists` over an integer loop variable with an arbitrary `BoolExpr` stopping guard.
   - **No built-in modulo, divisibility, square-root, square, or primality primitives.** Every evaluation returns `(bool, vm_steps)` capped at a strict step budget (`MAX_VM_STEPS = 2_000`), measuring actual runtime compute cost $C_{\text{compute}}(H)$.
2. **Tier-1 Reusable `OpLibrary` (Cross-Task Transfer)**:
   - Newly synthesized predicates must pass strict prospective `EvidenceGate` validation on unseen future samples (`Propose != Validate`) before promotion into `OpLibrary`.
   - Once promoted, any downstream `Abstractor` sharing the library can invoke `Call(op_id, ...)` as a single atomic building block (reducing AST description length and hypothesis search evaluations while still charging full runtime `vm_steps`!).
3. **Idle Zero-Error Anti-Unification + Diverse Frontier**:
   - Even when the active concrete rule achieves **0% error** on all observed examples, `compress_idle()` inspects repeated concrete clauses `And([T(x, k_1), T(x, k_2), ..., T(x, k_m)])` ($m \ge 3$) and anti-unifies the concrete parameter $k_i$ into a loop variable $v \ge k_1$ with generic stopping guards (`v <= k_m + 2`, `v < x`, `v * v <= x`).
   - Objective function:
     $$J(H) = L(H) + \beta \cdot L_{\text{prosp}}(D \mid H) + \lambda \cdot \bar{C}_{\text{compute}}(H)$$
   - **Diversity-preserving frontier** (`<= 6` slots): retains (i) best prospective accuracy, (ii) best joint $J(H)$, (iii) shortest description $L(H)$ among low-error survivors, (iv) lowest runtime compute $\bar{C}_{\text{compute}}(H)$ among low-error survivors, and (v) highest predictive disagreement on unlabeled queries—preventing premature pruning of generalizable hypotheses before active queries distinguish them.
4. **Unified Active Falsification**:
   - `select_query(&self, candidates)` is strictly read-only (`&self`), selects the unlabeled candidate maximizing plausibility-weighted predictive variance across the surviving frontier, and assigns `0.0` epistemic value to pure Noisy-TV slots.

---

## 2. Hard Invariants

- **Stage 1 untouched**: `gate.rs`, `expr.rs`, `learner.rs`, `control.rs` remain `< 1,200` lines and all Stage 1 unit tests + `verify` + `stage1` (`T1..T4a`) continue passing identically.
- **Stage 2 footprint budget**: `crates/isla-core/src/abstractor.rs` strictly `< 650` `rustfmt --edition 2024` production lines; zero `HashSet`/`VecDeque`; zero task-named identifiers (`prime`, `sqrt`, `square`, `divisor`, `mod`).
- **Read-only query & checkpoint byte parity**: `predict`, `select_query`, `best_hypothesis` take `&self` and mutate zero bytes; `save_bytes`/`load_bytes` reproduces exact mid-run continuation byte-for-byte.
- **Strict prospective validation**: candidates are never scored on the retrospective buffer that proposed them; white-noise sequences produce `0` promoted library ops or active generalized rules.

---

## 3. Stage 2 Confirmatory Suite (`T4b`, `T5a..T5c`) & Boundary Probe (`D4`)

**Seed Disjointness**:
- Dev / unit tests: `9900..=9999`
- Stage 2 confirmatory suite (`T4b`, `T5a`, `T5b`, `T5c`): 12 unseen seeds `20300..=20311`
- Stage 2 non-gating boundary probe (`D4`): 12 unseen seeds `20400..=20411`

| ID | Task | Frozen Acceptance Criteria (12 seeds `20300..=20311`) |
|---|---|---|
| `T5a` | **Primitive Invention & Cross-Task Transfer** (Task 0: periodic/multiple stream `(a, b) -> y` with ONLY elementary arithmetic -> discovers & prospectively validates `RepeatSub(a, b) == 0` -> promotes to `OpLibrary`; Task 1: unseen common-factor task `(x, y)` comparing search evaluations WITH library vs WITHOUT library) | `12/12` seeds: Task 0 promotes a 100%-accurate predicate into `OpLibrary` (`extrap_acc >= 0.99`); Task 1 solves unseen `(x, y)` with `extrap_acc >= 0.98` and strictly fewer search evaluations WITH library than cold-start WITHOUT library (`>= 2.0x` reduction on `12/12`) |
| `T4b` | **Autonomous Competing Hypothesis Generation & Active Falsification (`49`, `121`, `77`/`143`)** (online stream `2..=48` ONLY using promoted `OpLibrary` — NO hardcoded `H_A`/`H_B`! Idle zero-error compression generates competing hypotheses; Query 1 selects `49` over `{47, 49, 53, 55, 59, 61, Noisy-TV}`; Query 2 selects `121` or `143` to falsify fixed-bound `<= 7`; adversarial square-exclusion decoy check selects `77`/`143` over `121`) | `12/12` seeds: `2..=48` concrete rule achieves `0` errors; idle compressor autonomously emits `>= 2` zero-error competing generalizations; Query 1 picks `49` (`0/12` wasted on Noisy-TV) and falsifies concrete `H_A`; Query 2 falsifies fixed-bound `<= 7`; decoy check picks non-square composite (`77`/`143`) and falsifies square-exclusion shortcut |
| `T5b` | **Wide Extrapolation & Runtime Compute Selection (`50..=500`)** (freeze learning after `T4b` active falsification; evaluate surviving hypotheses on `121, 143, 169, 221, 247`, all unseen primes in `50..=500`, all unseen non-square semiprimes in `50..=500`, and compare measured VM steps of `v*v <= n` vs `v < n` under $J(H)$) | `12/12` seeds: best $J(H)$ hypothesis scores `1.000` on `121/143/169/221/247`, `>= 0.99` on all `50..=500` (primes & non-square semiprimes), AND selects the lower-compute `v*v <= n` procedure over `v < n` with measured runtime VM step speedup `>= 5.0x` |
| `T5c` | **Incompressible Random Sequence Negative Control** (stream `(n, rand_bit)` for `n = 2..=140` through the exact same Stage 2 abstractor) | `12/12` seeds: `0` promoted library ops and `0` generalized hypotheses passing prospective `EvidenceGate` |

### Stage 2 Boundary Probe (`D4`, Non-Gating, Seeds `20400..=20411`)

- **`D4` (Strict Cold-Start Primality WITHOUT Prior Library Transfer)**: runs `2..=48 -> 50..=200` on an **empty `OpLibrary`** under the same bounded search budget, measuring honestly whether single-shot cold-start can simultaneously invent `RepeatSub == 0` AND loop abstraction from `(n, is_prime(n))` alone, vs requiring developmental cross-task transfer (`T5a -> T4b`).

---

## 4. Stop Conditions and Rollback Rules

- If `abstractor.rs` exceeds `650` `rustfmt` lines or introduces any domain-specific primitive (`%`, `sqrt`, `is_prime`, `is_square`), stop and simplify.
- Failing gates on `20300..=20311` and boundary results on `20400..=20411` remain reported honestly without post-hoc threshold tuning.
