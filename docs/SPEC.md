# ISLA v2 Specification and Stage 1 Pre-Registration

> **Scope**: ISLA v1 is frozen verbatim on branch `v1` (commit `73249d7`). On `master`, ISLA v2 drops all task-specific cognitive slots (`SpeakerTrustSlot`, `ContextChannel`, `SubgoalState`, `ToolCausalityState`, `MotorSlot`, `has_signed_mode`) and biology metaphors to test a smaller, deeper hypothesis:
>
> **Can a single online learner discover which experiences should be split apart, which should be merged back, when its own predictions are locally unreliable, which predictive conditions are causally actionable, and which recurring structures deserve compression into reusable concepts?**

---

## 1. Five Core Pillars of ISLA v2

1. **Dual-Drive Hypothesis Generation (`Surprise + Unexplained Variance`)**:
   - Proposes new candidate structures from **two lawful drives**:
     - *Contradiction / Surprise*: urgent nomination when a confident active rule suffers high-confidence errors;
     - *Unexplained Variance (Ignorance)*: low-budget continuous search whenever a calibrated leaf retains Brier variance above threshold (ensuring a calibrated `p = 0.5` root still learns `Y = X`).
   - Nominations use **signed residuals** ($r_t = y_t - \hat{y}_t$) for 1st-order splits and a bounded recent residual buffer for 2nd-order interactions (balanced 2-XOR and `Speaker ∧ Shape`).
2. **Prospective Subtree Competition (`Propose ≠ Validate`)**:
   - Candidate structures are bounded small subtrees (depth $\le 2$ per single proposal step) competing **as a whole** against the currently active model:
     $$\Delta_t = L(M_{\text{active}}, y_t) - L(C, y_t)$$
   - A nominated candidate starts **fresh** with zero leaf statistics and `EvidenceGate = 0.0` *after* nomination; it is evaluated **strictly on unseen future samples** (never on the retrospective buffer that proposed it).
   - Every active split maintains an unsplit parent baseline; if predictive lift collapses on regime shift, the split retracts and **merges back** into its parent.
3. **Functional Self & Independent Suspension ($P(\text{error}_M \mid \phi)$)**:
   - Revoking trust in an active rule is decoupled from adopting a replacement rule.
   - The system runs a **second instance of the exact same `HypothesisLearner`** targeting its own high-confidence error indicator:
     $$E_t = \mathbb{I}\big[\text{conf}(M_{\text{active}}) \ge 0.45 \;\wedge\; |\hat{y}_{\text{active}} - y_t| \ge 0.45\big]$$
   - When the self-error learner matures a local condition predicting $P(E_t = 1 \mid \phi) \ge 0.50$, the agent enters an explicit **`Suspended / Uncertain`** state on that local scope (abstain / withhold reliance while preserving shared parent knowledge and retaining a low controlled probe rate so recovery remains observable).
4. **Three-Tier Permissions (`Think / Predict / Act`)**:
   - **Tier 1 (`Think` — Bounded `ConceptPool` $\mathcal{C}$)**: fixed-budget reservoir (`<= 16` slots) of derived intermediate expressions (`Xor`, `And`, and later Stage 2 parameterized operators) with **zero direct effect** on predictions or actions; predictors may read from $\mathcal{C}$, pinning concepts only when referenced by a validated predictor.
   - **Tier 2 (`Predict` — Active Model + Diversity Frontier $\mathcal{H}$)**: prospectively validated predictors plus a small diverse hypothesis frontier (best active, shortest / lowest-cost alternative, highest-disagreement surviving candidates) used for epistemic querying.
   - **Tier 3 (`Act` — Interventional Subgoal Gate)**: any predictive condition $Z$ proposed via backward-chaining as a subgoal `(action -> Z -> Goal)` carries its own **interventional `EvidenceGate`** verifying $P(\text{Goal} \mid \text{do}(Z))$ rather than trusting observational correlation $P(\text{Goal} \mid Z)$ (refuting non-causal indicator traps).
5. **Active Disagreement & Stage 2 Recursive Abstraction**:
   - Active querying selects the reachable action or query $q$ maximizing predictive disagreement across the surviving hypothesis frontier $\mathcal{H}$:
     $$\text{Epistemic}(q) = \text{Var}_{h \in \mathcal{H}}[\hat{y}_h(q)]$$
   - Stage 2 (built directly on top of the frozen Stage 1 AST without rewriting Stage 1) introduces idle structural compression under $J(H) = L(H) + L(D \mid H) + \lambda C_{\text{compute}}(H)$ and promotes discovered parameterized procedures back into Tier 1 $\mathcal{C}$.

---

## 2. Hard Architectural Invariants (Enforced by `verify` & Unit Tests)

- **Zero task-specific slots in `isla-core`**: no `speaker`, `context`, `subgoal`, `tool`, `delay`, or `2D` structs/fields; inputs are strictly anonymous binary feature vectors, executed actions (`prev_action: Option<u16>`), scalar/binary outcomes, and explicit `missing`/`reset_episode` boundaries.
- **Core footprint budget**: Stage 1 production source in `crates/isla-core/src/` strictly `< 1,200` `rustfmt`-formatted lines (excluding `#[cfg(test)]`).
- **Read-only queries**: `predict`, `query_disagreement`, `plan_action` take `&self` and mutate zero state (verified via full-state serialization byte parity).
- **Checkpoint parity**: mid-run `save_bytes` / `load_bytes` reproduces exact subsequent predictions and actions byte-for-byte.
- **No action credit without executed action**: `prev_action = None` produces zero action-effect updates.
- **White-noise immunity**: pure 50/50 noise with distractor bits keeps promoted split count at `0` (or retracted back to root) and active disagreement at `0`.

---

## 3. Stage 1 Benchmarks (`T1..T4a`) and Diagnostic Probes (`D1..D3`)

**Seed Disjointness**:
- Development / unit tests: `9900..=9999`
- Stage 1 confirmatory suite (`T1..T4a`): 12 fresh unseen seeds `20100..=20111`
- Stage 1 diagnostic boundary probes (`D1..D3`): 12 fresh unseen seeds `20200..=20211`

### Primary Stage 1 Suite (`T1..T4a`)

| ID | Task | Frozen Acceptance Criteria (12 seeds `20100..=20111`) |
|---|---|---|
| `T1` | **Condition Split, 2-XOR, Deception Variants & Merge** (`Y=X`, balanced `X1 XOR X2`, pure white noise + 16 distractors, 4-variant deception: `A` lies on circles only [XOR], `B` lies in env `E` only [XOR], `C` always inverted, global flip, then return to honest -> merge) | `>= 10/12` seeds achieve: `Y=X` tail acc `>= 0.95`; `2-XOR` tail acc `>= 0.90`; white-noise false active splits `== 0`; 4-variant deception tail acc `>= 0.85` on honest & isolated deceptive slices + post-recovery merge back to `<= 1` active splits (`>= 9/12`) |
| `T2` | **Unreceipted Lag ($d=2 \leftrightarrow d=3$) & Context-Gated Action** (strictly i.i.d. actions breaking temporal autocorrelation; costly no-op distractor action; lag switches mid-run; separate arm where an anonymous observation bit gates whether action takes effect) | `>= 10/12` seeds: lag-2 tail accuracy `>= 0.88` (after swap to lag-3, recovery tail `>= 0.85`); context-gated motor distinguishes active vs locked regimes (`active_pred >= 0.85`, `locked_pred <= 0.15`, tail control utility beats unconditioned baseline by `>= +0.25`) |
| `T3` | **Causal Subgoal vs Indicator Trap (`Key + Light + Fake Switch + Destructive Action`)** (`GrabKey` sets `Key=1 & Light=1`; `PressSwitch` sets `Light=1` only; `OpenDoor` yields `+1` iff `Key=1`; `DropKey` clears `Key=0`; mid-run role swap between two keys) | `>= 9/12` seeds: initially tries/falsifies `Fake Switch`, retracts non-causal `Switch -> Light -> Door` subgoal (`switch_rate_late <= 0.15`), discovers true causal `Key -> Door` (`late_clear_rate >= 0.75`), and adapts after role swap (`post_swap_clear_rate >= 0.65`) |
| `T4a` | **Frontier Disagreement Active Query ("49") & Noisy-TV Immunity** (given surviving frontier `{H_A: ¬div(2,3,5), H_B: trial-div to √n}` agreeing on `2..48` plus a pure white-noise Noisy-TV query slot) | `12/12` seeds select a distinguishing sample (`49` or equivalent disagreement point) on query 1 (`disagreement > 0`), immediately falsify `H_A`, and assign `0.0` epistemic value to the Noisy-TV slot (`0/12` wasted queries on Noisy-TV) |

### Diagnostic Boundary Probes (`D1..D3`, Non-Gating in Stage 1)

Reported honestly without tuning thresholds or adding probe-specific patches:
- `D1` (**3-bit Parity `Y = X1 ⊕ X2 ⊕ X3` with distractors**): tests whether Tier 1 `ConceptPool` (think-only rotating pairwise pool) allows depth-2 predictors to discover a 3-way parity rule without depth-3 brute search.
- `D2` (**Alternating Deceiver $\to$ Shuffled Order**): Speaker 1 lies strictly on even turns during Phase 1 (making `speaker=1` and `even_turn` observationally identical), then speaker order is shuffled in Phase 2; measures whether the functional self $P(E_t \mid \phi)$ detects `speaker=1` / `even_turn`, suspends reliance during Phase 1, and corrects attribution to `speaker=1` after shuffling.
- `D3` (**Key + Independently Toggleable Light**): after observing `(Key=0, Light=0 -> 0)`, `(Key=0, Light=1 -> 0)`, `(Key=1, Light=1 -> 1)`, measures whether frontier disagreement between $H_A: \text{Key}$ and $H_B: \text{Key} \wedge \text{Light}$ drives the agent to actively execute `TurnOffLight` after `GrabKey` to test `(Key=1, Light=0)`.

---

## 4. Stop Conditions and Rollback Rules

- If Stage 1 core exceeds `1,200` production lines or requires any task-named branch/slot, stop and simplify before adding features.
- Failing gates on `20100..=20111` remain reported as failures; do not tune thresholds post-hoc or cherry-pick seeds.
- Only proceed to Stage 2 (`T4b`, `T5` MDL+compute template compression) after Stage 1 invariants pass cleanly and `T1..T4a` / `D1..D3` results are audited.
