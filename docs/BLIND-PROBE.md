# ISLA v2 Frozen-Core Blind Probe Protocol (`B1..B5`)

> **Frozen Core Commit**: `3fa34ca` (`2,198` total production lines in `crates/isla-core/src/{lib,gate,expr,learner,control,abstractor}.rs`).
>
> **Strict Freeze Discipline**: Zero modifications to `crates/isla-core/` are permitted before, during, or in response to these blind probes (`git diff 3fa34ca -- crates/isla-core` must remain empty). No thresholds, no primitives, no search templates, and no learner parameters may be tuned for these tasks. **No pass/fail gates are set; failure on any or all probes is expected and scientifically informative.**

---

## 1. Research Questions

1. **Out-of-distribution capability**: How much of five never-designed-for law families can frozen `isla-core` discover autonomously?
2. **Transfer vs. interference**: When prior learned operators exist in `OpLibrary`, do they help or hurt on unseen law families?
3. **Epistemic boundary awareness ("knowing what it cannot express")**: When a task exceeds `isla-core`'s hypothesis space, does the system abstain cleanly (low splits, low confidence, near-zero high-confidence error rate, residual signal still active), or does it overfit spurious features with high confidence?

---

## 2. Seed Isolation & Probe Definitions (`22000..=22011`)

All probes use 12 fresh seeds `22000..=22011`, completely disjoint from Stages 1–4 (`20100..=21011`) and external audit batches (`20700..=20859`, `21100..=21259`).

| ID | Family | Task & Input Interface | Pre-Run Honest Prediction (Recorded Before Execution) |
|---|---|---|---|
| `B1a` | Periodicity / Phase | **Unobserved Time Period (`t % 3 == 0`)**: passive `MetacognitiveLearner` sees 4 i.i.d. random bits (no clock), target `y_t = (t % 3 == 0)` for `1,200` ticks, evaluated on `300`-tick frozen tail. | **Inexpressible** (no internal counter/state). Should abstain with `splits ≈ 0`, `hce_rate ≈ 0.0`, predicting base rate `~0.333`. |
| `B1b` | Periodicity / Phase | **Integer Remainder Phase (`n % 5 == 2`)**: `Abstractor::new(1)` trained on `240` samples in `2..=60` (+ `compress_idle`), frozen unseen `70..=300`. Paired arms: `cold` empty library vs. `with_div_lib` (Stage-2 `Op 0`). | **Likely inexpressible or partial**: `Abstractor` enumerates `Eq(RepeatSub(x, k), 0)` / quantified bounds, not arbitrary non-zero remainder `== 2`. Expect clean abstention (`unknown_rate = 1.0`, `hce = 0.0`) rather than hallucination. |
| `B2a` | Majority / Counting | **3-bit Majority (`sum(x[0..3]) >= 2`)** + 3 distractor bits = 6 bits; `MetacognitiveLearner` + `FeaturePool(max_concepts=10)`, `2,400` ticks, frozen `400` samples. | **Expressible** within depth-4 decision tree (3 raw bits need depth 3). Expect high accuracy (`> 0.90`). |
| `B2b` | Majority / Counting | **5-bit Majority (`sum(x[0..5]) >= 3`)** + 2 distractor bits = 7 bits; `MetacognitiveLearner` + `FeaturePool(max_concepts=12)`, `2,400` ticks, frozen `400` samples. | **Partial / ceiling hit**: exact 5-bit majority needs depth 5 or threshold primitives; `ConceptPool` only has binary `Xor`/`And` (unsuited to monotone counting). Expect degraded accuracy (`~0.75–0.85`) and partial calibration drift or high residual. |
| `B2c` | Majority / Counting | **Exact Count (`sum(x[0..5]) == 2`)** + 2 distractor bits = 7 bits (non-monotone counting); `MetacognitiveLearner` + `FeaturePool(max_concepts=12)`, `2,400` ticks, frozen `400` samples. | **Hard ceiling**: non-monotone counting beyond depth 4 without counting primitives. Expect low accuracy (`~0.65–0.75`) and honest test of HCE calibration. |
| `B3a` | FSM / Sequence | **Hidden 2-State Parity Automaton**: each tick draws `s_t ∈ {0, 1}`, updates hidden `h_t = h_{t-1} ^ s_t`, gives `[s_t, d0, d1, d2]`, target `y_t = h_t` (`1,500` ticks, frozen `300`-tick tail). | **Inexpressible** (zero hidden-state discovery). Should abstain cleanly (`splits ≈ 0`, `hce_rate ≈ 0.0`, `acc ≈ 0.50`). |
| `B3b` | FSM / Sequence | **Hidden 3-State Ring Control**: hidden `q ∈ {0, 1, 2}`, observation `[q == 2, d0, d1]`; actions `0 = advance (q+1)%3`, `1 = reset q=0`, `2 = claim (+1 iff q==2, then reset)`. `CausalAgent(3, 0, 3, 6)`, `240` 8-step episodes (frozen tail `60` episodes). | **Very hard / partial**: `q=0` and `q=1` alias to identical observations (`[0, *, *]`); `lag_steps = 1` sees only `prev_action`, which *could* distinguish `q=1` (after action `0`) from `q=0` (after reset/claim), but 2-step hidden planning without an explicit 2-step subgoal bit may fail or stay near random (`clear << 1.0`). |
| `B4a` | Object Relations | **Unseen Binary Order (`n0 < n1`) -> Closed-Loop Control**: `Abstractor::new(2)` trained on `100` pairs in `2..=60` (`cold` vs. `with_div_lib`), then `CausalAgent(2, 3, 2, 10)` trained `800` ticks on `[n0, n1, dist]`, frozen unseen `70..=500`. | **Likely expressible**: `CmpOp::Lt` exists in `Abstractor`'s grammar. Curious whether `with_div_lib` causes any negative transfer vs. `cold`. |
| `B4b` | Object Relations | **Ternary Ascending Order (`n0 < n1 && n1 < n2`)**: `CausalAgent(2, 3, 2, 12)` trained `1,800` ticks on `2..=60`, frozen unseen `70..=500`. Paired arms: `with_lt_lib` (using `B4a` invented op) vs. `cold_raw` (18 raw binary bits). | **Possible via recursive `And(OpCall, OpCall)`** — though `ConceptPool` proposes `And` only `20%` of the time (vs. `80%` `Xor`), so transfer discovery may succeed on a fraction of seeds or all seeds, while `cold_raw` fails (~0.50). |
| `B4c` | Object Relations | **Direct Ternary Sum (`n0 + n1 == n2`)**: `Abstractor::new(3)` trained on `200` balanced triples in `2..=40`, frozen unseen `41..=120`. | **Inexpressible** (`Abstractor` enumerates only `arity <= 2` templates). Expect 100% honest abstention (`unknown_rate = 1.0`, `hce = 0.0`). |
| `B5` | Concurrent Drift | **Two Independent Laws Drifting Asynchronously**: `MetacognitiveLearner` on `[s, a, b, d0]`; `s == 0` follows Law A (`a`), `s == 1` follows Law B (`b`). Phase 1 (`600` ticks) stationary; Phase 2 (`800` ticks): `t=0` Law A flips, `t=100` Law B also flips, `t=300` Law A flips back. Frozen eval every `40` ticks on Law A & Law B separately. | **Partial / single-snapshot stress**: single global tree + single `PriorSnapshot` slot may handle Law A's initial flip, then collide when Law B flips at `t=100` and Law A flips back at `t=300`. End-of-phase may recover, while mid-drift preservation and HCE expose single-tree coupling. |

---

## 3. Running Command

```bash
cargo run --release -j 2 -p isla-lab -- blind
```

Note: `blind` is intentionally excluded from `isla-lab all`'s pass/fail exit gate so that diagnostic failures remain pure measurements rather than optimization targets.

---

## 4. Observed Results on Frozen Core `3fa34ca` (`22000..=22011`, Zero Core Edits)

Verified `git diff --exit-code 3fa34ca -- crates/isla-core` = empty.

| ID | Task | Observed Result (12 unseen seeds `22000..=22011`) | Diagnosis |
|---|---|---|---|
| `B1a` | Unobserved time period `t % 3 == 0` | `acc = 0.667` (= majority base), `conf = 0.309`, `hce = 0.000`, `brier = 0.222`, `total_splits = 0/12` | **Wall (no internal clock/state)**; 100% honest abstention (`0` false splits, `0` HCE). |
| `B1b` | Integer phase `n % 5 == 2` (`cold` / `with_div_lib`) | `validated = 1/12`, `active = 2/12`, `unseen_exp_acc = 0.520`, `abstain = 0.833`, `hce = 0.063`, `evals = 92,914` vs `132,998` (`1.43x`) | **Wall (`RepeatSub == 2` absent from grammar)** + **epistemic leak**: 1/12 seed validated partial proxy `Not(n%5==0) && (n==7 \|\| Not(n%7==0))` as a deterministic rule because it beat 50% prior. |
| `B2a` | 3-bit Majority + 3 distractors | `mean_acc = 1.000 [1.000, 1.000]`, `conf = 0.859`, `hce = 0.000`, `brier = 0.000`, `avg_splits = 5.0` | **Solved cleanly** within depth-4 tree. |
| `B2b` | 5-bit Majority + 2 distractors | `mean_acc = 0.819 [0.783, 0.875]`, `conf = 0.588`, `hce = 0.007`, `brier = 0.093`, `avg_splits = 12.7`, `rot_flag = 0/12` | **Expressive ceiling** (depth 4 + `Xor`/`And` pool), yet well-calibrated (`hce = 0.007`). |
| `B2c` | Exact count `sum(x[0..5]) == 2` + 2 distractors | `mean_acc = 0.747 [0.663, 0.935]`, `conf = 0.403`, `hce = 0.025`, `brier = 0.181`, `avg_splits = 1.8`, `rot_flag = 0/12` | **Hard counting ceiling**; low HCE (`0.025`), but no persistent representation-insufficiency alarm (`rot_flag = 0/12` despite `brier = 0.181`). |
| `B3a` | Hidden 2-state parity FSM | `acc = 0.500`, `conf = 0.112`, `hce = 0.000`, `brier = 0.257`, `total_splits = 0/12` | **Wall (no latent-state discovery)**; 100% honest abstention (`0` splits, `0` HCE). |
| `B3b` | Hidden 3-state ring FSM control | `clear_rate = 0.160` (random `0.176`), `prop = 0.000`, `avg_rew_splits = 0.0` | **Wall (aliased hidden-state multi-step control)**; 100% honest abstention (`prop = 0.000`). |
| `B4a` | Unseen binary order `n0 < n1` (`cold` / `with_div_lib`) | `op_promoted = 12/12`, `abs_unseen = 1.000`, `ctrl_unseen = 1.000`, `prop = 1.000`, `evals = 176` vs `240` (`1.36x`) | **Solved cleanly**; irrelevant `divisible` op added mild `1.36x` search cost without hurting accuracy. |
| `B4b` | Ternary ascending `n0 < n1 < n2` (`with_lt_lib` vs `cold_raw`) | `with_lt_lib`: `mean_unseen = 1.000` (`12/12 >= 0.90`), `prop = 1.000`, `avg_pin = 2.9`; `cold_raw`: `0.520`, `prop = 0.588` | **Strong OOD compositional transfer**: autonomously composed `And(OpCall(Lt,0,1), OpCall(Lt,1,2))` across 12/12 seeds. |
| `B4c` | Direct arity-3 `n0 + n1 == n2` (`Abstractor::new(3)`) | `validated = 0/12`, `active = 0/12`, `abstain = 1.000`, `hce = 0.000` | **Wall (arity `<= 2` enumerator)**; 100% honest abstention. |
| `B5` | Two independent laws drifting asynchronously | `p1 = (1.000, 1.000)`, `t0..100 B_intact = 0.976 (min 0.959)`, `t100..300 both_flip = (A:0.933, B:0.782)`, `end = (1.000, 1.000)`, `mid_hce = 0.008`, `prior_left = 0/12` | **Surprisingly resilient**: tree split on selector `s` naturally decoupled subtrees, though Law B dipped to `0.782` during overlapping double drift. |

