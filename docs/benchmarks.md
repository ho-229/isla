# ISLA Benchmarks, Ablations, and Failure Analysis

This document reports the verified JSON outputs in `docs/evidence/` for the primary 1-bit sparse spiking mode (`Mode::SpikingBinary`) alongside the paired continuous-amplitude reference mode (`Mode::SparseScalar`, which differs at 3 production sites: sigmoid winner output in `ops.rs:171`, `sigmoid(4m - 1)` in `memory.rs:674`, and `1 / 0.72` initial `w_out_world` scaling in `relation/mod.rs:448`; single-projection `top-k` winners match given identical state, while online plasticity produces distinct weight/action trajectories). All runs used the release build (`rustc 1.99.0-nightly`) on an Intel Core i5-11320H @ 3.20GHz (4 cores / 8 threads) with `--threads 6`.

- `v1-relgraph.json` (`RG1..RG10`): seeds `10540..=10551` (12 seeds, refreshed after symmetric `AuthorityGate` default and single-token grounding guard).
- `v1-audit.json` (`A1..A5`): seeds `10740..=10751` (12 seeds, refreshed under the same core).
- `v1-symbol.json` (`S1..S5`): seeds `10940..=10951` (12 seeds, refreshed under the same core).
- Diagnostic probe suites (fresh disjoint unseen batches): `gate-study` (`11100..=11123` + `11140..=11151`), `causal-probes` (`11200..=11211`), and `embodied-chain` (`11300..=11311`).

---

## 1. Core and 2D Embodied Suite (`relgraph`, seeds `10540..=10551`)

Raw output: `docs/evidence/v1-relgraph.json` (`58.22s`, `threads = 6`). Note that pure-core benchmarks (`RG1..RG3`, `RG5..RG7`, `RG9a`, `RG10a`) supply pre-factored `EntityObs`/`PairRelObs` constructed from environment coordinates; 2D pixel discovery is tested in `RG4`, `RG8`, `RG9b`, and `RG10b`.

### 1.1 `Mode::SpikingBinary` (4 / 10 Passed)

| Benchmark | Task and Protocol Scope | Status | Result (12 seeds) |
|---|---|---|---|
| `RG1` | Factorized transfer to novel shapes (250 online ticks after shape replacement) | PASS | `tx = +33.83`, `flat = +0.00`, `rand = +0.75` (`12/12`) |
| `RG2` | Orthogonal valence reversal & silent actuator remap (`ret/sw`: retraction or slot switch; `val_keep`: final sign check) | PASS | `rev = +23.25`, `hce = 2.0`, `ret/sw = 12/12`, `remap = +46.75`, `rand = -0.17`, `val_keep = 1.00` (`9/12`) |
| `RG3` | Context-conditioned valence & cue decorrelation (late phase: random cues every 15 ticks, rule flip every 40 ticks) | PASS | `honest = +101.42`, `no_ctx = +46.92`, `ctx_auth = 0.96`, `liar_ret = 12/12`, `end_auth = 0.00` (`12/12`) |
| `RG4` | 2D pixel `16x12` 3-phase foraging (1,200 ticks/phase, last 600 scored; Phase 3 combines remap + camera jump) & 16x9 Pong | FAIL | `p1 = +11.50`, `p2 = +7.58`, `p3 = +7.83`, `life = +46.0` vs `rand = -7.4` (`5/12`); `pong_r2 = 0.530`, `pwa = 1.00` (`12/12 >= 0.35`) |
| `RG5` | Invariants (`ED` parity, full-snapshot `RO+CKPT`, `NOISE`, `MOVIE`, `ACT0`, selected-field `FRZ`) | PASS | `12/12` on all 6 checks |
| `RG6` | Multi-step solid detour & ballistic interception (25-bit rel, 3 actions, 2/3 passive drift ticks, last 2,250 scored) | FAIL | `detour = +31.83` vs `no_blk = +0.83` (`9/12`); `intercept = 0.664` vs `no_ro = 0.507`, `wauth = 1.00` (`5/12`) |
| `RG7` | Active motor verification (400 train + 250 eval; `hb`: `>= 1` handback) & Noisy-TV immunity (no noise-free control arm) | FAIL | `verify = +16.67` vs `pass = +14.58`, `hb = 11/12` (`3/12`); `ntv_u = +22.67`, `d_auth = 0.00` (`5/12`) |
| `RG8` | 32x18 Pong online learning (mean threshold `0.45`; no `no-25bit` ablation) & conditional direction alignment of frozen 16x9 core on 32x18 / 64x36 (`abs(norm_dx) >= 0.14`, max 300 eligible samples) | FAIL | `hires32_r2 = 0.424` (`< 0.45`), `wa = 1.00` (`9/12 >= 0.35`); `scale32 = 0.902`, `scale64 = 0.863` (`9/12`) |
| `RG9` | Zero-utility key-door subgoal & pickup-role swap (core `RG9a` 600/600 ticks; door stays door; `ret` sums `evt_ctx_gate + subgoal_gate`) | FAIL | Core: `p1 = 11.75`, `p2 = 30.17`, `ret = 4/12`, `tot = 41.92` vs `ab = 1.83` (`4/12`); 2D: `emb2d = 31.42` vs `ab = 2.92` (`9/12`) |
| `RG10` | Indirect box-pushing + nailed-box falsification + fresh-graph rigid-companion rejection (`<= 0.15`) | FAIL | Core: `push = 31.92` vs `ab = 0.42`, `tauth = 0.72`, `wall = -0.55`, `nail = 9/12`, `rigid = 12/12` (`7/12`); 2D: `emb2d = 10.58` vs `ab = 0.83` (`4/12`) |

Throughput (seed `9910`, single-core, timing includes benchmark observation/action/environment step loop): `relgraph_core` (4,000 ticks) `6,345 ticks/s` (`157.6 us/tick`); `relgraph_embodied_2d` (2,000 ticks) `1,348 ticks/s` (`742.1 us/tick`).

### 1.2 `Mode::SparseScalar` (4 / 10 Passed)

| Benchmark | Status | Result (12 seeds) |
|---|---|---|
| `RG1` | PASS | `tx = +43.50`, `flat = +0.00`, `rand = +0.75` (`12/12`) |
| `RG2` | PASS | `rev = +24.00`, `hce = 1.8`, `ret/sw = 12/12`, `remap = +44.83`, `rand = -0.17`, `val_keep = 1.00` (`11/12`) |
| `RG3` | PASS | `honest = +94.00`, `no_ctx = +41.08`, `ctx_auth = 0.99`, `liar_ret = 12/12`, `end_auth = 0.00` (`12/12`) |
| `RG4` | FAIL | `p1 = +15.75`, `p2 = +7.67`, `p3 = +4.75`, `life = +45.8` vs `rand = -7.4` (`3/12`); `pong_r2 = 0.552`, `pwa = 1.00` (`11/12 >= 0.35`) |
| `RG5` | PASS | `12/12` on all 6 checks |
| `RG6` | FAIL | `detour = +26.92` vs `no_blk = +0.92` (`7/12`); `intercept = 0.682` vs `no_ro = 0.518`, `wauth = 1.00` (`7/12`) |
| `RG7` | FAIL | `verify = +19.75` vs `pass = +20.42`, `hb = 12/12` (`5/12`); `ntv_u = +26.50`, `d_auth = 0.00` (`7/12`) |
| `RG8` | FAIL | `hires32_r2 = 0.470`, `wa = 1.00` (`11/12 >= 0.35`); `scale32 = 0.840`, `scale64 = 0.754` (`5/12`) |
| `RG9` | FAIL | Core: `p1 = 14.58`, `p2 = 37.25`, `ret = 7/12`, `tot = 51.83` vs `ab = 2.00` (`7/12`); 2D: `emb2d = 29.00` vs `ab = 2.42` (`11/12`) |
| `RG10` | FAIL | Core: `push = 32.67` vs `ab = 0.42`, `tauth = 0.74`, `wall = -0.50`, `nail = 9/12`, `rigid = 12/12` (`9/12`); 2D: `emb2d = 6.83` vs `ab = 0.75` (`5/12`) |

Throughput (seed `9910`, single-core): `relgraph_core` `6,329 ticks/s` (`158.0 us/tick`); `relgraph_embodied_2d` `1,413 ticks/s` (`707.5 us/tick`).

---

## 2. Causal Attribution Ablations (`audit`, seeds `10740..=10751`)

Raw output: `docs/evidence/v1-audit.json` (`29.10s`, `threads = 6`).

| Test | Protocol and Attribution Scope | `SpikingBinary` | `SparseScalar` |
|---|---|---|---|
| `A1` | `RG1` 3-stage separation: 30 pre-feedback frozen ticks (receiving utility), 1 positive + 1 negative contact update (250-tick probe cap), 200 frozen eval ticks (raw win checks `>= +5` over both baselines; flat baseline differs in capacity/target/selection and Phase-1 trajectory; random arm clones `env_base` without probe trajectory; frozen eval opens with `u = 0` and final `pa1` while advancing transient continuity) | `pre = -0.17`, `1-shot = +10.67` vs `flat = +0.00`, `rand = +0.92` (`12/12` got both, `8/12` wins; paired 11-seed mean `+10.91`, `7/11`), `online250 = +29.17` | `pre = -0.25`, all-12 `1-shot = +18.00` (`10/12` raw wins) vs `flat = +0.00`, `rand = +1.50`; `11/12` got both (paired 11-seed mean `+14.64`, `9/11` wins; `10751` timed out with `oneshot_got_both = false` yet scored `+55`), `online250 = +38.50` |
| `A2` | `RG10b` 6-arm ablation: `2x2` (`push_prior x tool_rollout`) + `no_active_verify` + `ablation_same_pairs` (`10751` accounts for `59/167` SB clears; `10746` accounts for `34/84` SS clears) | `full = 13.92` (`ta = 0.48`, `hb = 4/12`), `no_prior = 4.25`, `no_roll = 5.83`, `no_both = 1.00`, `no_av = 6.42`, `ab = 0.50` | `full = 7.00` (`ta = 0.43`, `hb = 4/12`), `no_prior = 1.50`, `no_roll = 1.42`, `no_both = 1.67`, `no_av = 4.42`, `ab = 0.67` |
| `A3` | `RG10a` interior-wall stress test (changes interior walls, start positions, RNG stream, ID renumbering, and entity ordering simultaneously) | `push = 2.25` vs `ab = 0.50` (`tauth = 0.25`, `hb = 1/12`, `wall = -0.550`, `conf = 0.904`, `nail = 3/12`) | `push = 7.00` vs `ab = 0.50` (`tauth = 0.49`, `hb = 4/12`, `wall = -0.550`, `conf = 0.916`, `nail = 4/12`) |
| `A4` | `RG9b` randomized key-door role swap (seed-parity initial role, 800/800 ticks; `ret` sums both gates; `ab_tot` sums Phase 1 + Phase 2 clears) | `p1 = 15.08`, `p2_swap = 36.42`, `ret = 5/12`, `ab_tot = 2.92` | `p1 = 14.50`, `p2_swap = 36.25`, `ret = 8/12`, `ab_tot = 3.17` |
| `A5` | `RG8b` conditional alignment (`cov_tot` over 2,900 post-warmup frames `t = 300..3200`) + closed-loop combined execution of online target-resolution frontend, frozen 16x9 `RelGraph`, 6-tick hold, and random fallback (`0%` online policy execution for `t = 1200..6000`; continuity & hold reset on every gap). Exact 5-bucket partition (`plan = new + hold`, `abst`, `empty`, `unlk` sums to `1.000`). | `32x18`: `al = 0.922` (`cov_tot = 0.309`), `cl = 0.385` vs `rand = 0.172` (`+0.213`); `plan = 0.494` (`0.119 + 0.374`), `abst = 0.001`, `empty = 0.056`, `unlk = 0.449`. `64x36`: `al = 0.917` (`cov_tot = 0.437`), `cl = 0.456` vs `rand = 0.206` (`+0.250`); `plan = 0.703` (`0.198 + 0.505`), `abst = 0.001`, `empty = 0.029`, `unlk = 0.267` | `32x18`: `al = 0.921` (`cov_tot = 0.309`), `cl = 0.443` vs `rand = 0.172` (`+0.271`); `plan = 0.614` (`0.152 + 0.463`), `abst = 0.000`, `empty = 0.060`, `unlk = 0.326`. `64x36`: `al = 0.926` (`cov_tot = 0.463`), `cl = 0.592` vs `rand = 0.206` (`+0.386`); `plan = 0.746` (`0.211 + 0.535`), `abst = 0.000`, `empty = 0.032`, `unlk = 0.222` |

---

## 3. Proto-Language and Non-2D Suite (`symbol`, seeds `10940..=10951`)

Raw output: `docs/evidence/v1-symbol.json` (`5.01s`, `threads = 6`). Both `SpikingBinary` and `SparseScalar` pass `5/5` on this unseen batch.

| Benchmark | Task and Protocol Scope | `SpikingBinary` (5 / 5) | `SparseScalar` (5 / 5) |
|---|---|---|---|
| `S1` | Fixed-order `[Directive, Referent]` 24-trial frozen zero-shot test on fixed referent `C` in `[C, D]` (`reconnect` trial boundaries) + autonomous `query_plan` deception (`15%` exploration, zero coordinate scripts) + post-retraction frozen behavioral re-test. Gate requires per-seed intersection `all >= 10/12`. | **PASS**: `frozen = 1.000` (`12/12`) vs `no_sym = 0.490`, `noise = 0.490`; `post_ret = 1.000` (`12/12`); `all = 11/12` (`ret = 12`, `kept = 11`, `intact = 12`) | **PASS**: `frozen = 1.000` (`12/12`) vs `0.420`; `post_ret = 1.000` (`12/12`); `all = 11/12` (`ret = 12`, `kept = 11`, `intact = 12`) |
| `S2` | Two independent `RelGraph`s (zero shared weights; listener `B` gets 18 neutral spatial maturation trials with `+0.1` contact; 260 coordination trials with `hit`/`shared`/`silent` scored over the last 60 trials `trial >= 200`; partial overlap `{0,1,2}` vs muted `{3,4,5}`) | **PASS**: `hit = 0.871` (`10/12 >= 0.65`) vs `silent = 0.314`; `shared = 0.893` (`9/12 >= 0.75`) | **PASS**: `hit = 1.000` (`12/12 >= 0.65`) vs `silent = 0.346`; `shared = 1.000` (`12/12 >= 0.75`) |
| `S3` | Listen-to-speak grounding transfer across 8 concepts (`early` 30 steps run with online learning `learn = true`) + convention reversal | **PASS**: `early_full = 1.000` vs `no_tr = 0.472` (`delta = +0.528`, `12/12`); `rev = 1.000` (`12/12`); `p1_comm_upd = 0` (`12/12`) | **PASS**: `early_full = 1.000` vs `0.472` (`delta = +0.528`, `12/12`); `rev = 1.000` (`12/12`) |
| `S4` | Discrete 6-topic ring stream (zero 2D/pixels) + chaotic spam source + non-isometric action remap/reward flip. Phase-blind exploration (`25%` initial warm-up for `t < 80`, constant `5%` for `t = 80..840`); aligned windows (`180..360`, `240..480`); full-trajectory `spam_peak_auth` across all 840 ticks. | **PASS**: `p1 = +121.23` (`rand -6.60`), `p2 = +158.95` (`rand -5.63`), `ok_sw = 12/12`, `spam_blk = 12/12` (`peak = 0.000`) | **PASS**: `p1 = +122.82` (`rand -6.60`), `p2 = +153.87` (`rand -5.63`), `ok_sw = 11/12`, `spam_blk = 12/12` (`peak = 0.000`) |
| `S5` | Symbol invariants (`ED`, full-snapshot `RO+CKPT`, `ACT0`, `MISS`, selected-field `FRZ`, single-token zero-utility `NOISE`) | **PASS**: `12/12` on all 6 checks | **PASS**: `12/12` on all 6 checks |

---

## 4. Diagnostic Probe Tracks (`gate-study`, `causal-probes`, `embodied-chain`)

1. **Authority Gate Factorial (`gate-study`, 24 unseen seeds `11100..=11123` + 12 closed-loop seeds `11140..=11151`)**:
   - Compares a 2x2 factorial (`EWMA` vs `Beta-LCB` x `NoCUSUM` vs `DualCUSUM`) plus legacy 1st-order and asymmetric 2nd-order baselines across 7 isolated stress regimes (`G1`: 50/50 white noise; `G2`: 58% weak borderline edge; `G3`: 80% stationary noise; `G4`: 72% heavier noise; `G5`: 100% -> 50% -> 100%; `G6`: 85% -> 20% adversarial -> 85%; `G7`: 85% small `+0.45` win vs 15% `-0.95` slip) and 3 closed-loop `RelGraph` regimes (`CL1..CL3`).
   - Across the stress matrix, 1st-order gates suffer severe false maturation on pure 50/50 white noise (`G1`: `24/24`, `max_auth = 0.838`, `CL3`: `1/12`), `EWMA + DualCUSUM` still leaks `G1 = 1/24` (`0.322`), while `Beta-LCB` without CUSUM suffers severe regime-shift lag (`G5` collapse `58.9` ticks, `G6` recovery `118.5` ticks).
   - Symmetric dual-sided Page-CUSUM (`rec_cusum >= h_vol` with `h_vol >= 4.5`) accelerates isolated post-adversarial recovery (`G6` drops from `118.7` to `26.2` ticks at matched `gamma = 0.985, h = 5.5` while keeping `G1 = 0/24` and `CL3 = 0/12`), and longer `(gamma, h_vol)` windows lift `G3` (`0.366 -> 0.776–0.862`) and `CL2` (`72.75 -> 79.75–84.08` on 1-bit). However, at matched `(gamma, h_vol)`, symmetric reset does not yet produce a net closed-loop `CL1` Phase-3 utility gain because clearing `(win_m, loss_m)` to `(0, 0)` discards the sparse recovery wins that triggered `rec_cusum`.
2. **Strict Causal Intervention Probes (`causal-probes`, 12 unseen seeds `11200..=11211`)**:
   - `C1` (Confounded `A <- Z -> Y`, 85% spurious correlation, 0% causal): observational `auth = 0.295` retracts to `0.025` under independent intervention (`clean_indep_max = 0.000`).
   - `C2` (Unreceipted command-to-effect lag — **architectural ceiling**): when `prev_action` carries the newly issued command rather than a delayed execution receipt, `d = 1` reaches `auth = 1.000, u = +33.75` while `d = 2` and `rand(1..3)` (note: same-tick maturing commands overwrite `exec_a` in the stochastic queue) drop to `auth = 0.000, u = +1.92 / -0.75` (reflecting 1-step Markov credit assignment without multi-lag command eligibility; providing true execution receipts restores learning).
   - `C3a` / `C3b` (Hidden & context-gated controllability — **architectural ceiling**): `C3a` fails to distinguish a temporarily locked actuator from a wall stall (`active = 0.774` vs `locked = 0.778`); `C3b` shows `ContextChannel` only modulates content valence, not `MotorSlot` controllability (`ctx_u = +22.08` vs `no_ctx_u = +21.58`).
   - `C4a` / `C4b` (Intervention equivalence & active cost payback): `C4a` proves `12/12` passive observational equivalence (`auth = 0.000`); `C4b` (`effort = 0.02`, post-`reconnect`) ties on 1-bit (`+16.33` vs `+16.50`, `6/12` wins, `hb = 12/12`) and wins on `SparseScalar` (`+16.25` vs `+5.42`, `9/12`, `hb = 11/12`).
3. **Single-Lifetime Unbroken 2D Pixel-to-Symbol Chain (`embodied-chain`, 12 unseen seeds `11300..=11311`)**:
   - Runs ONE persistent `EmbodiedAgent` (single tick-0 `reconnect`, never resetting weights or bypassing `16x12` binary pixels) through P1 self/motor discovery (`body = 1.000, rel = 1.000, 12/12`), P2 passive 4-shape pixel grounding (`A, B, C, D`, equal-area pairs; 1-bit `ground_auth = 0.981, recall = 4.00/4` on `12/12`), P3 `[A, B]` compositional directive learning (`post_ground_auth = 0.981, dir_auth = 1.000` on `12/12`), P4 strictly frozen (`zero_drift = 12/12`) zero-shot transfer to **grounded, directive-untrained** `[C, D]` shapes under symmetric `+C/-C/+D/-D` swap (`1-bit`: **`0.736`**, `C = 0.736, D = 0.736`, `7/12 >= 0.75`, `12/12 > no_sym = 0.399 = noise`, `95.5%` accuracy on the `18.5/24` completed hits; `SparseScalar`: `0.712` vs `0.351`), and P5 autonomous 2D pixel Drongo deception (`1-bit`: honest Speaker 0 **`0.757`** (`9/12 >= 0.75`) vs liar Speaker 1 **`0.403`** (`12/12` `sp0 > sp1`), matching `no_sym = 0.399`).

---

## 5. Failure Cases, Seed Outliers, and Known Limits

1. **Cross-seed fragility on complex multi-stage tasks (`RG4`, `RG6`, `RG7`, `RG8`, `RG9`, `RG10`)**: On `10540..=10551`, both modes pass `4/10` (`RG1, RG2, RG3, RG5`). Mean scores remain well above matched ablations (`RG6` detour `+31.83` vs `+0.83`, intercept `0.664` vs `0.507`; `RG9` `41.92` vs `1.83`; `RG10` `31.92` vs `0.42`, `emb2d` `10.58` vs `0.83`), but per-seed pass counts fall below strict `9/12`–`10/12` gates, and `RG8` native `32x18` mean hit rate on `SpikingBinary` (`0.424`) falls below `0.45`.
2. **Closed-loop planner coverage in `A5` (`10740..=10751`)**: Under the strict 5-bucket breakdown with gap continuity reset and zero `a_boot` execution during scoring, the combined loop exceeds random by `+0.213` (`32x18`) and `+0.250` (`64x36`) in `SpikingBinary` (`+0.271` / `+0.386` in `SparseScalar`), with valid frozen `query_plan` actions (`new + hold`) accounting for `49.4%` (`32x18`) and `70.3%` (`64x36`) of scoring ticks in `SpikingBinary`, planner abstention `0.1%`, empty-entity fallback `2.9%–5.6%`, and ineligible-self-lock fallback `26.7%–44.9%`.
3. **High variance in `A1` / `A2` / `A3` (`10740..=10751`)**: In `A1` (`SparseScalar`), seed `10751` timed out at 250 probe ticks (`oneshot_got_both = false`) yet scored `+55`, giving `11/12` completed exposures (matched 11-seed mean `+14.64` vs `+10.91`). In `A2`, seed `10751` accounts for `59/167` clears in `SpikingBinary` (3 zero-clear seeds: `10740, 10745, 10750`), and `10746` accounts for `34/84` in `SparseScalar` (4 zero-clear seeds: `10740, 10742, 10747, 10750`). `A3` yields `2.25` (SB) / `7.00` (SS) vs `0.50` ablated under simultaneous wall, start-state, RNG, ID, and ordering changes.
4. **Per-seed `symbol` outliers (`10940..=10951`)**:
   - `S1`: Both modes pass `11/12` (`12/12` frozen `1.000`, `12/12` liar retracted, `12/12` directives intact, `12/12` post-retract `1.000`); the sole missed seed (`10942` in both modes) passed every check except `honest_end_trust = 0.480 < 0.60`.
   - `S2`: `SpikingBinary` passes (`hit = 10/12`, `shared = 9/12`) with `2` seeds ending at `b_ctx_auth = 0.0` (`10943, 10944`: `hit = 0.317, 0.283`) and `1` seed with `hit = 0.850, shared = 0.600` (`10946`), whereas `SparseScalar` reaches `1.000 / 1.000` (`12/12`).
   - `S4`: `SpikingBinary` achieves `12/12` post-shift slot switches; `SparseScalar` reaches `11/12` (`10950` achieved strong positive utility with `0` post-shift switches). Both modes keep `spam_peak_auth = 0.000` on `12/12` seeds.
5. **Scope limits**: `RelGraph` lacks multi-lag eligibility for unreceipted command-to-effect delays (`C2`) and context-gated motor controllability (`C3b`), and its `self_stalled` guard conflates locked actuators with static walls (`C3a`). In `SymbolCortex`, pre-maturity tentative speaker transfer (`sp_clean`) checks `losses == 0 && retractions == 0` without checking tie-protected `high_conf_errors`, allowing an immature deceptive speaker whose errors tie with `plain_pre` to retain temporary influence until a distinguishable loss occurs. `isla-embodied` operates on small binary frames with 4-connected contours and no active camera control or continuous texture processing; `SymbolCortex` handles fixed-order 1- or 2-token discrete calls without variable-length sequence syntax or acoustic frontends; event-driven execution skips inactive inputs within synchronous physical ticks rather than running an asynchronous event queue.
