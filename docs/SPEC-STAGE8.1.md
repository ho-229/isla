# ISLA v2 Stage 8.1 Specification (Pre-Registered & Frozen Before Confirmatory Runs)

## 1. Research Question

Can discovering one discrete structural partition make a previously invisible continuous law learnable **without curriculum** — and can the learner **validate, use, protect, and question** that partition with matching continuous expressive power, without sacrificing noise immunity, concept immutability, or honest failure on genuinely zero-signal discrete problems?

Specifically, Stage 8.1 tests four coupled questions:

1. **Conditional Visibility Discovery (`S81-A`)**: On `M4c-cold` ($a^* = \mathbf{1}[x > c] \oplus q$, random cue/toggle channels and polarities, 2 continuous distractors, zero curriculum), where single-mode marginal loss is $0.250$ for both modes and actions, can online residual-input cross-covariance screening ($s_{q,a} = \mathbb{E}[(y - \hat{p}_{\text{main}})\tilde{z} \mid q, a]$) plus continuous linear shadow readouts autonomously walk the monotone Brier ladder — hidden mode split ($0.250 \to 0.167$) $\to$ continuous latch ($0.167 \to 0.083$) $\to$ reusable 1-bit geometric concept ($0.083 \to 0.015$) — while staying silent on continuous white noise and honestly remaining unable to solve pure discrete 3-way XOR (where no continuous conditional signal exists)?
2. **Continuous-Response Interventional Equivalence (`S81-B`)**: When two modes have identical marginal reward distributions ($P(r = 1 \mid q, a) = 0.50$ for every $(q, a)$) but opposite continuous response slopes ($+x$ vs $-x$), does the four-state equivalence classifier (`Unknown / Distinguishable / SharedTentative / VerifiedEquivalent`) reliably classify them `Distinguishable` with zero false merges — and still cleanly collapse `2 -> 1` (only with `enable_bisim = true`) once the world becomes truly mode-independent fair-coin noise?
3. **Cold Multi-Relation Coexistence & Version Evolution (`S81-C`)**: Does continuous-conditioned shadow evaluation eliminate the conditional-invisibility bottlenecks observed in Stage 8.0, enabling both cold interleaved multi-relation coexistence (`C2-cold`, previously `2/24`) and version-immutable concept evolution (`v1: x_0 > 0 -> v2: x_0 > 2.5`, previously `16/24 FAIL`)?
4. **Counterfactual Learning-Facilitating Value Probe (`S81-D`)**: Can a strictly prequential paired shadow-fork evaluator (`LearningValueProbe`) measure a structure's multi-horizon learning value $V_{\text{learning}}(H, k)$ across `[32, 128, 256, 512]`, separating a learning-enabling structure ($H_{\text{true}}$, negative/flat at $k = 32$ and strongly positive by $k = 512$ as downstream latch and concept discovery unlock) from a decoy partition ($H_{\text{decoy}}$, non-significant), while strictly leaving incomplete horizons `None` (`Unknown`)?

Stage 8.1 adds **no backpropagation, no task-specific rules, and no autonomous Stage 9 meta-policy**. `LearningValueProbe` is a standalone read-only/forked measurement instrument; autonomous resource allocation over $V_{\text{learning}}$ is deferred to Stage 9.

## 2. Core Architectural Mechanisms & Invariants

1. **Prequential Feature Standardization & $O(d)$ Residual-Covariance Screening** (`crates/isla-core/src/relation/screen.rs`):
   - `OnlineZNorm` maintains per-dimension Welford mean/variance strictly prequentially (`normalize` before `update`).
   - `ModeScreener` tracks up to `MAX_SCREEN_CANDS = 96` 1-move candidate `ModeGraph` refinements when continuous features are present (`in_dim > 0`), accumulating $s_{q,a} = \mathbb{E}[(y - \hat{p}_{\text{main}})\tilde{z} \mid q, a]$ and ranking candidates strictly for shadow **nomination** (allocating up to 75% of open shadow slots to top-screened graphs while preserving at least 25% uniform random exploration).
   - Every nominated `ModeShadow` starts strictly at `n = 0` and must pass fresh prospective `PrequentialTest` (`Propose != Validate`).
2. **Continuous Linear Shadow & Live Discovery Bridge (`Perm::Predict` Cap)** (`crates/isla-core/src/relation/use_site.rs`, `mod.rs`):
   - `BinShadowSlot` prequentially evaluates `base`, all `ConceptLibrary` concepts (`Perm::Think` read access, warmed per-cell after first visit), AND per-action `RlsAffine` continuous linear readouts over `z = [cont, latches]`.
   - Live `ModeSlot` maintains an online `bin_cont` linear readout capped strictly at **`Perm::Predict`** (never bypassing concept-gated `Perm::Act` in `select_action_at` / `shared_bin_prob`), keeping exploration balanced while providing `main_loss` visibility for `ModeScreener`, `init_probes`, `LatchShadow` discovery, and blocking premature coarse 1-bit concepts (`0.1875 > 0.1667`).
   - Epistemic-tier separation: when a mode has no active `Perm::Act` concept (`active_concept.is_none()`), `active_brier()` stays `0.25` (so `SampleRing` keeps collecting) and `step_dormant_reverify` competes against `base_loss`, while brand-new concept proposals in `ConceptLibrary` must still beat `main_loss` (including `bin_cont`) after strictly-past-ring proposal prefit (`Propose != Validate`).
   - Binary-mode `LatchShadow` tracks per-`(mode, action)` `RlsAffine` pairs with cell-scaled `fail_age` and installs expanded linear readouts (`install_bin_affine_after_latch`) upon latch promotion.
3. **Origin-Mode Provenance & Class-Balanced Proposal Rings** (`crates/isla-core/src/relation/concept.rs`, `metric.rs`):
   - `ConceptEntry` records `origin_mode: Option<usize>` (cleared when `resize_modes` changes mode count). When `allow_concept_freeze = true`, an unlocked concept may only update in-place at its own `(origin_mode, source_action)`, preventing opposite-polarity modes sharing an unlocked concept from tearing its weights apart before freezing; when `allow_concept_freeze = false` (explicit no-freeze ablation), both locking and cross-mode ownership protection are disabled.
   - Same-subspace locked library matches derive canonical `v + 1` children (`parent = Some(v1.id)`) rather than racing a duplicate scratch `Halfspace` on identical `active_dims`.
   - `SampleRing` stores class-balanced `(pos, neg)` FIFO buffers (`120 + 120`, `MIN_CLASS_BUF = 14.0`) so high on-policy accuracy cannot evict minority failure examples.
   - `reset_episode()` requires at least one validated slot predictor (`has_validated_bin_predictor()` / `perm != Think`) and `init_cal_eps >= 8` before switching `init_q`, preventing uncalibrated blank forks from flipping initial mode on single-episode noise.
4. **Continuous-Response-Aware Four-State Equivalence & Revocation Slow-Track Reset** (`crates/isla-core/src/relation/use_site.rs`, `evidence.rs`):
   - `ModeSlot` tracks per-`(action, cont_dim)` standardized response statistics $\mathbb{E}[(y - 0.5)\tilde{z}_j \mid q, a]$ (`cont_resp`).
   - When `cont_dim > 0 && ci_active.is_none()`, `classify_pair_slots` applies the same four-state `Unknown / Distinguishable / SharedTentative / VerifiedEquivalent` test (`CONT_DIST_MARGIN = 0.12`, `CONT_EQ_TOST_TOL = 0.25`, early contradiction guard `n_total >= 8 && diff >= 0.45`) over `cont_resp`, preventing false collapse of opposite-slope modes with identical marginal reward.
   - When `SurpriseMonitor` confirms a local regime shift and revokes an active concept or `bin_cont` readout, `reset_slow_tracks()` clears stale pre-shift stationary `n_long` history on `base_outcomes` and `cont_resp` (forcing fresh post-shift evidence before `VerifiedEquivalent` can fire — zero false-merge risk, clean post-shift redundancy collapse).
5. **Paired Shadow-Fork Learning-Value Probe (`LearningValueProbe`)** (`crates/isla-core/src/value_probe.rs`):
   - Forks matched local states via `RelationAgent::fork_with_mode_graph(ModeGraph)` without mutating the source agent, steps both branches on identical unlabeled and reward streams, and records strictly prequential paired Brier advantage `mean(L_without - L_with)` across `PROBE_HORIZONS = [32, 128, 256, 512]`. Incomplete horizons remain `None` (`Unknown`).

## 3. Seed Disjointness & Pre-Registration Protocol

- **Dev / unit tests / `verify.rs`**: `9300..=9399` (disjoint from all prior dev ranges `9400..=9999`).
- **Confirmatory suite (`stage8_1.rs`)**: 24 strictly unseen seeds **`28500..=28523`** (disjoint from all prior confirmatory & external audit ranges `20100..=28023`).
- **Freeze boundary**: `crates/isla-core/`, `crates/isla-lab/src/verify.rs`, and `docs/SPEC-STAGE8.1.md` are frozen in Commit 1 before `crates/isla-lab/src/stage8_1.rs` is written or executed. Confirmatory results are reported verbatim in Commit 2 without post-hoc edits to frozen core or thresholds.

## 4. Confirmatory Benchmarks & Pass Criteria (24 Unseen Seeds `28500..=28523`)

1. **`verify` Check #10 (`stage8_1_visibility`)**:
   - Continuous-response equivalence guard (`Distinguishable` + 0 merges on opposite slopes, followed by `2 -> 1` collapse on fair coin with `bisim_on` vs `2` with `bisim_off`), `ModeScreener` continuous white-noise silence, `bin_cont` `Perm::Predict`-only + read-only `query == step_frozen` / `query_action` invariance / `model_bytes()` parity, and `LearningValueProbe` fork isolation + incomplete-horizon `None` (`Unknown`).
   - **Pass**: `PASS` (all 10 checks pass).

2. **`S81-A` (`M4c-cold` Zero-Curriculum Discovery + White-Noise Immunity + Discrete 3-XOR Falsification Boundary)**:
   - **`S81-A1` (`M4c-cold`)**: Fresh agent (`cont_dim = 3, disc_dim = 3, num_actions = 2`, randomized cue/toggle slots and polarities, 2 continuous distractors + 1 discrete distractor), **zero curriculum**, 2,600 direct closed-loop episodes of `M4c` ($a^* = \mathbf{1}[x > c] \oplus q$, random delay 4–8). Frozen evaluation (200 episodes): `q0_acc >= 0.90`, `q1_acc >= 0.90`, 5× out-of-range `[-25, 25]` `oo_acc >= 0.90`, `(x, c)` swap flip `>= 0.85`, mode flip `>= 0.95`, `n_modes == 2`, `latched_slots >= 1`. Also reports discovery-ladder ordering (`ep_mode < ep_latch < ep_concept`).
   - **`S81-A2` (Continuous White-Noise Silence)**: Identical `(3, 3, 2)` config, 1,000 steps of random continuous/discrete inputs and fair-coin reward -> `n_modes == 1 && latched_slots == 0 && concepts_stored == 0`.
   - **`S81-A3` (Honest Discrete 3-XOR Boundary)**: Pure discrete `a* = d0 ^ d1 ^ q_hidden` (`cont_dim = 0, disc_dim = 3, num_actions = 2`), 1,500 episodes -> frozen accuracy `>= 0.85` expected on `<= 2/24` seeds (confirms Stage 8.1 does not claim magic discovery without continuous conditional signal).
   - **Pass**: `M4c-cold >= 19/24`, `white_noise >= 23/24`, `discrete_3xor <= 2/24`.

3. **`S81-B` (Continuous-Response Interventional Equivalence & Fair-Coin Collapse)**:
   - **`S81-B1` (Opposite Slopes, Identical `0.50` Marginal Reward)**: `cont_dim = 2, disc_dim = 2, num_actions = 2`, hidden toggle `q` on randomized `(tog_bit, tog_pol)`, $a^* = \mathbf{1}[x_{c\_slot} > 0] \oplus q$, 1,600 closed-loop steps with `enable_bisim = true`. Per-seed pass: `n_modes == 2`, `bisim_merged == 0`, `classify_pair(0, 1) == Distinguishable`, frozen accuracy `>= 0.90`.
   - **`S81-B2` (Redundancy Collapse & `bisim_off` Necessity)**: Continue paired `bisim_on` and `bisim_off` agents for 1,600 steps of mode-independent fair-coin reward on identical continuous inputs. Per-seed pass (`bisim_on`): started at 2 modes and collapses to `n_modes == 1` with `bisim_merged >= 1`; `bisim_off` control collapses on `<= 2/24`.
   - **Pass**: `opposite_slopes >= 20/24`, `collapse_on >= 19/24`, `collapse_off <= 2/24`.

4. **`S81-C` (Cold Multi-Relation Coexistence & Version-Immutable Evolution)**:
   - **`S81-C1` (`C2-cold`)**: `cont_dim = 3, disc_dim = 3, num_actions = 2`, randomized `(ctx_bit, ctx_pol)`, 2,600 steps of 50/50 interleaved `ctx = 0: x_0 > 0` and `ctx = 1: x_1 > 0` from step 0 with zero curriculum. Frozen evaluation: `ctx0 >= 0.90`, `ctx1 >= 0.90`, `n_modes == 2`, `concepts >= 2`.
   - **`S81-C2` (`v1 -> v2` Evolution)**: Phase 1 (700 steps `ctx = 0: x_0 > 0`) $\to$ Phase 2 (2,600 steps interleaved `ctx = 0: x_0 > 0` & `ctx = 1: x_0 > 2.5`). Frozen evaluation: `r0 >= 0.92`, `r1 >= 0.90`, strip `x_0 ∈ [0.5, 2.0]` `strip0 >= 0.90`, `strip1 >= 0.85`, paired counterfactual `cf >= 0.85`, explicit evolved lineage (`parent.is_some()`), `n_modes == 2`, `concepts >= 2`.
   - **Pass**: `C2-cold >= 19/24` AND `Evol >= 19/24`.

5. **`S81-D` (Paired Shadow-Fork Learning-Value Probe $V_{\text{learning}}(H, k)$)**:
   - On `M4c-cold` (`cont_dim = 3, disc_dim = 3, num_actions = 2`, base `enable_modes = false` to isolate pure structural counterfactuals while keeping all downstream latch/concept/linear learners active), run paired `LearningValueProbe` over 512 episodes:
     - **Case B ($H_{\text{true}}$ = 2-state toggle on `(tog_bit, tog_pol)` vs 1-state `G_0`)**: `summary.significant == true`, `horizon_gain[3] >= 0.05` (`k = 512`), and `horizon_gain[3] > horizon_gain[0]` (late learning gain exceeds short-horizon $k = 32$ gain).
     - **Case C ($H_{\text{decoy}}$ = 2-state toggle on distractor bit vs 1-state `G_0`)**: `summary.significant == false`.
     - **Unknown Horizon Contract**: At episode 64, `horizon_gain[0].is_some()` and `horizon_gain[1..4] == [None, None, None]`.
   - **Pass**: `CaseB >= 19/24`, `CaseC >= 22/24`, `Unknown == 24/24`.

## 5. Historical Frozen Files Unchanged

Prior frozen artifacts remain byte-identical to their freeze commits:
- `3fa34ca`: `crates/isla-core/src/{gate,expr,learner,control,abstractor}.rs`
- `691af51`: `crates/isla-lab/src/blind.rs`
- `2e828b9`: `crates/isla-core/src/state.rs`, `docs/SPEC-STAGE5.1.md`
- `e443f89`: `crates/isla-core/src/transducer/`, `crates/isla-core/src/tests.rs`, `docs/SPEC-STAGE6.md`
- `a9c2f94`: `docs/SPEC-STAGE7.md`
- `09fdb7e`: `docs/SPEC-STAGE7.1.md`
- `05a54cb`: `docs/SPEC-STAGE8.0.md`
- Branch `v1` at `73249d7` untouched.
