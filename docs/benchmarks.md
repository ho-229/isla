# ISLA Benchmarks, Ablations, and Failure Analysis

This document reports the verified JSON outputs in `docs/evidence/` for the primary 1-bit sparse spiking mode (`Mode::SpikingBinary`) alongside the paired continuous-amplitude reference mode (`Mode::SparseScalar`, which differs at 3 production sites: sigmoid winner output in `ops.rs:83`, `sigmoid(4m - 1)` in `memory.rs:270`, and `1 / 0.72` initial `w_out_world` scaling in `relation/mod.rs:388`; single-projection `top-k` winners match given identical state, while online plasticity produces distinct weight/action trajectories). All runs used the release build (`rustc 1.99.0-nightly`) on an Intel Core i5-11320H @ 3.20GHz (4 cores / 8 threads) with `--threads 6`.

- `v1-relgraph.json` (`RG1..RG10`): unseen seeds `10540..=10551` (12 seeds).
- `v1-audit.json` (`A1..A5`): unseen seeds `10740..=10751` (12 seeds, disjoint from `relgraph` and dev seeds).
- `v1-symbol.json` (`S1..S5`): unseen seeds `10840..=10851` (12 seeds, disjoint from dev seeds and earlier batches).

---

## 1. Core and 2D Embodied Suite (`relgraph`, seeds `10540..=10551`)

Raw output: `docs/evidence/v1-relgraph.json` (`51.18s`, `threads = 6`). Note that pure-core benchmarks (`RG1..RG3`, `RG5..RG7`, `RG9a`, `RG10a`) supply pre-factored `EntityObs`/`PairRelObs` constructed from environment coordinates; 2D pixel discovery is tested in `RG4`, `RG8`, `RG9b`, and `RG10b`.

### 1.1 `Mode::SpikingBinary` (4 / 10 Passed)

| Benchmark | Task and Protocol Scope | Status | Result (12 seeds) |
|---|---|---|---|
| `RG1` | Factorized transfer to novel shapes (250 online ticks after shape replacement) | PASS | `tx = +33.83`, `flat = +0.00`, `rand = +0.75` (`12/12`) |
| `RG2` | Orthogonal valence reversal & silent actuator remap (`ret/sw`: retraction or slot switch; `val_keep`: final sign check) | PASS | `rev = +23.25`, `hce = 2.0`, `ret/sw = 12/12`, `remap = +46.75`, `rand = -0.17`, `val_keep = 1.00` (`9/12`) |
| `RG3` | Context-conditioned valence & cue decorrelation (late phase: random cues every 15 ticks, rule flip every 40 ticks) | PASS | `honest = +103.00`, `no_ctx = +46.92`, `ctx_auth = 0.97`, `liar_ret = 12/12`, `end_auth = 0.00` (`12/12`) |
| `RG4` | 2D pixel `16x12` 3-phase foraging (1,200 ticks/phase, last 600 scored; Phase 3 combines remap + camera jump) & 16x9 Pong | FAIL | `p1 = +11.50`, `p2 = +7.92`, `p3 = +7.50`, `life = +47.4` vs `rand = -7.4` (`5/12`); `pong_r2 = 0.539`, `pwa = 1.00` (`12/12 >= 0.35`) |
| `RG5` | Invariants (`ED` parity, full-snapshot `RO+CKPT`, `NOISE`, `MOVIE`, `ACT0`, selected-field `FRZ`) | PASS | `12/12` on all 6 checks |
| `RG6` | Multi-step solid detour & ballistic interception (25-bit rel, 3 actions, 2/3 passive drift ticks, last 2,250 scored) | FAIL | `detour = +31.83` vs `no_blk = +0.83` (`9/12`); `intercept = 0.664` vs `no_ro = 0.507`, `wauth = 1.00` (`5/12`) |
| `RG7` | Active motor verification (400 train + 250 eval; `hb`: `>= 1` handback) & Noisy-TV immunity (no noise-free control arm) | FAIL | `verify = +16.67` vs `pass = +14.58`, `hb = 11/12` (`3/12`); `ntv_u = +22.67`, `d_auth = 0.00` (`5/12`) |
| `RG8` | 32x18 Pong online learning (mean threshold `0.45`; no `no-25bit` ablation) & conditional direction alignment of frozen 16x9 core on 32x18 / 64x36 (`abs(norm_dx) >= 0.14`, max 300 eligible samples) | FAIL | `hires32_r2 = 0.434` (`< 0.45`), `wa = 1.00` (`11/12 >= 0.35`); `scale32 = 0.873`, `scale64 = 0.875` (`8/12`) |
| `RG9` | Zero-utility key-door subgoal & pickup-role swap (core `RG9a` 600/600 ticks; door stays door; `ret` sums `evt_ctx_gate + subgoal_gate`) | FAIL | Core: `p1 = 11.75`, `p2 = 30.17`, `ret = 4/12`, `tot = 41.92` vs `ab = 1.83` (`4/12`); 2D: `emb2d = 31.42` vs `ab = 2.92` (`9/12`) |
| `RG10` | Indirect box-pushing + nailed-box falsification + fresh-graph rigid-companion rejection (`<= 0.15`) | FAIL | Core: `push = 24.17` vs `ab = 0.42`, `tauth = 0.55`, `wall = -0.50`, `nail = 6/12`, `rigid = 12/12` (`6/12`); 2D: `emb2d = 8.83` vs `ab = 0.83` (`6/12`) |

Throughput (seed `9910`, single-core, timing includes benchmark observation/action/environment step loop): `relgraph_core` (4,000 ticks) `6,917 ticks/s` (`144.6 us/tick`); `relgraph_embodied_2d` (2,000 ticks) `1,442 ticks/s` (`693.4 us/tick`).

### 1.2 `Mode::SparseScalar` (4 / 10 Passed)

| Benchmark | Status | Result (12 seeds) |
|---|---|---|
| `RG1` | PASS | `tx = +43.50`, `flat = +0.00`, `rand = +0.75` (`12/12`) |
| `RG2` | PASS | `rev = +24.00`, `hce = 1.8`, `ret/sw = 12/12`, `remap = +44.83`, `rand = -0.17`, `val_keep = 1.00` (`11/12`) |
| `RG3` | PASS | `honest = +98.33`, `no_ctx = +41.08`, `ctx_auth = 0.95`, `liar_ret = 12/12`, `end_auth = 0.00` (`12/12`) |
| `RG4` | FAIL | `p1 = +15.75`, `p2 = +7.67`, `p3 = +4.75`, `life = +45.8` vs `rand = -7.4` (`3/12`); `pong_r2 = 0.552`, `pwa = 1.00` (`11/12 >= 0.35`) |
| `RG5` | PASS | `12/12` on all 6 checks |
| `RG6` | FAIL | `detour = +26.92` vs `no_blk = +0.92` (`7/12`); `intercept = 0.682` vs `no_ro = 0.518`, `wauth = 1.00` (`7/12`) |
| `RG7` | FAIL | `verify = +19.75` vs `pass = +20.42`, `hb = 12/12` (`5/12`); `ntv_u = +26.50`, `d_auth = 0.00` (`7/12`) |
| `RG8` | FAIL | `hires32_r2 = 0.423` (`< 0.45`), `wa = 1.00` (`10/12 >= 0.35`); `scale32 = 0.844`, `scale64 = 0.838` (`6/12`) |
| `RG9` | FAIL | Core: `p1 = 14.58`, `p2 = 37.25`, `ret = 7/12`, `tot = 51.83` vs `ab = 2.00` (`7/12`); 2D: `emb2d = 29.00` vs `ab = 2.42` (`11/12`) |
| `RG10` | FAIL | Core: `push = 25.50` vs `ab = 0.42`, `tauth = 0.56`, `wall = -0.55`, `nail = 7/12`, `rigid = 12/12` (`6/12`); 2D: `emb2d = 7.17` vs `ab = 0.75` (`4/12`) |

Throughput (seed `9910`, single-core): `relgraph_core` `6,906 ticks/s` (`144.8 us/tick`); `relgraph_embodied_2d` `1,552 ticks/s` (`644.4 us/tick`).

---

## 2. Causal Attribution Ablations (`audit`, seeds `10740..=10751`)

Raw output: `docs/evidence/v1-audit.json` (`26.33s`, `threads = 6`).

| Test | Protocol and Attribution Scope | `SpikingBinary` | `SparseScalar` |
|---|---|---|---|
| `A1` | `RG1` 3-stage separation: 30 pre-feedback frozen ticks (receiving utility), 1 positive + 1 negative contact update, 200 frozen eval ticks (win requires `>= +5` over both baselines; flat baseline also differs in capacity/target/selection) | `pre = -0.17`, `1-shot = +10.67` vs `flat = +0.00`, `rand = +0.92` (`8/12`), `online250 = +29.17` | `pre = -0.25`, `1-shot = +18.00` vs `flat = +0.00`, `rand = +1.50` (`10/12`), `online250 = +38.50` |
| `A2` | `RG10b` 6-arm ablation: `2x2` (`push_prior x tool_rollout`) + `no_active_verify` + `ablation_same_pairs` (`10751` alone accounts for `54/111` SB clears; `10741` accounts for `51/73` SS clears) | `full = 9.25` (`ta = 0.40`, `hb = 4/12`), `no_prior = 1.83`, `no_roll = 5.83`, `no_both = 2.67`, `no_av = 5.75`, `ab = 0.50` | `full = 6.08` (`ta = 0.27`, `hb = 4/12`), `no_prior = 3.75`, `no_roll = 3.33`, `no_both = 0.92`, `no_av = 3.92`, `ab = 0.67` |
| `A3` | `RG10a` interior-wall stress test (changes interior walls, start positions, RNG stream, ID renumbering, and entity ordering simultaneously) | `push = 1.17` vs `ab = 0.50` (`tauth = 0.24`, `hb = 1/12`, `wall = -0.550`, `conf = 0.904`, `nail = 2/12`) | `push = 3.92` vs `ab = 0.50` (`tauth = 0.50`, `hb = 5/12`, `wall = -0.550`, `conf = 0.915`, `nail = 4/12`) |
| `A4` | `RG9b` randomized key-door role swap (seed-parity initial role, 800/800 ticks; `ret` sums both gates; `ab_tot` sums Phase 1 + Phase 2 clears) | `p1 = 15.08`, `p2_swap = 36.42`, `ret = 5/12`, `ab_tot = 2.92` | `p1 = 14.50`, `p2_swap = 36.83`, `ret = 7/12`, `ab_tot = 3.17` |
| `A5` | `RG8b` conditional alignment (`cov_tot` over 2,900 post-warmup frames `t = 300..3200`) + closed-loop combined execution of online target-resolution frontend, frozen 16x9 `RelGraph`, 6-tick hold, and random fallback (`0%` online policy execution for `t = 1200..6000`; continuity & hold reset on every gap; random arm runs random from `t = 0`, so `t = 1200` states are not paired). Exact 5-bucket partition (`plan = new + hold`, `abst`, `empty`, `unlk` sums to `1.000`). | `32x18`: `al = 0.833` (`cov_tot = 0.300`), `cl = 0.403` vs `rand = 0.172` (`+0.232`); `plan = 0.528` (`0.130 + 0.399`), `abst = 0.001`, `empty = 0.056`, `unlk = 0.415`. `64x36`: `al = 0.916` (`cov_tot = 0.443`), `cl = 0.516` vs `rand = 0.206` (`+0.311`); `plan = 0.701` (`0.200 + 0.501`), `abst = 0.001`, `empty = 0.033`, `unlk = 0.265` | `32x18`: `al = 0.907` (`cov_tot = 0.306`), `cl = 0.428` vs `rand = 0.172` (`+0.256`); `plan = 0.605` (`0.148 + 0.457`), `abst = 0.000`, `empty = 0.063`, `unlk = 0.332`. `64x36`: `al = 0.921` (`cov_tot = 0.460`), `cl = 0.561` vs `rand = 0.206` (`+0.355`); `plan = 0.738` (`0.205 + 0.533`), `abst = 0.001`, `empty = 0.032`, `unlk = 0.229` |

---

## 3. Proto-Language and Non-2D Suite (`symbol`, seeds `10840..=10851`)

Raw output: `docs/evidence/v1-symbol.json` (`4.62s`, `threads = 6`). `SpikingBinary` passes `5/5`; `SparseScalar` passes `4/5` (`S2` `shared >= 0.75` on `8/12` seeds vs `9/12`).

| Benchmark | Task and Protocol Scope | `SpikingBinary` (5 / 5) | `SparseScalar` (4 / 5) |
|---|---|---|---|
| `S1` | Fixed-order `[Directive, Referent]` 24-trial frozen zero-shot test on fixed referent `C` in `[C, D]` (`reconnect` trial boundaries, fixed-token noise control) + autonomous `query_plan` deception (`15%` exploration, zero coordinate scripts) + post-retraction frozen behavioral re-test. Gate requires per-seed intersection `all >= 10/12` (zero drift, `frozen >= 0.75`, `pre_trust >= 0.50`, `retractions >= 1`, `liar_end <= 0.25`, `honest_end >= 0.60`, `directives_intact`, `post_ret >= 0.75`). | **PASS**: `frozen = 1.000` (`12/12`) vs `no_sym = 0.486`, `noise = 0.486`; `post_ret = 1.000` (`12/12`); `all = 11/12` (`ret = 12`, `kept = 11`, `intact = 12`) | **PASS**: `frozen = 1.000` (`12/12`) vs `0.503`; `post_ret = 1.000` (`12/12`); `all = 11/12` (`ret = 12`, `kept = 11`, `intact = 12`) |
| `S2` | Two independent `RelGraph`s (zero shared weights; listener `B` gets 18 neutral spatial maturation trials with `+0.1` contact; partial overlap `{0,1,2}` vs muted `{3,4,5}`; timeout gives `-1.0` to speaker `A` and `0.0` to listener `B`) | **PASS**: `hit = 0.949` (`11/12 >= 0.65`) vs `silent = 0.324`; `shared = 0.946` (`11/12 >= 0.75`) | **FAIL**: `hit = 0.861` (`10/12 >= 0.65`) vs `silent = 0.315`; `shared = 0.857` (`8/12 >= 0.75`) |
| `S3` | Listen-to-speak grounding transfer across 8 concepts (`early` 30 steps run with online learning `learn = true`) + convention reversal | **PASS**: `early_full = 1.000` vs `no_tr = 0.389` (`delta = +0.611`, `12/12`); `rev = 1.000` (`12/12`); `p1_comm_upd = 0` (`12/12`) | **PASS**: `early_full = 1.000` vs `0.397` (`delta = +0.603`, `12/12`); `rev = 1.000` (`12/12`) |
| `S4` | Discrete 6-topic ring stream (zero 2D/pixels) + chaotic spam source + non-isometric action remap/reward flip. Strictly phase-blind exploration (`25%` for `t < 80`, constant `5%` for `t = 80..840`, zero change at shift); aligned windows (`180..360`, `240..480`); full-trajectory `spam_peak_auth` across all 840 ticks. | **PASS**: `p1 = +111.82` (`rand -5.60`), `p2 = +158.28` (`rand -0.13`), `ok_sw = 12/12`, `spam_blk = 12/12` (`peak = 0.000`) | **PASS**: `p1 = +114.07` (`rand -5.60`), `p2 = +164.12` (`rand -0.13`), `ok_sw = 12/12`, `spam_blk = 12/12` (`peak = 0.000`) |
| `S5` | Symbol invariants (`ED`, full-snapshot `RO+CKPT`, `ACT0`, `MISS`, selected-field `FRZ`, single-token zero-utility `NOISE`) | **PASS**: `12/12` on all 6 checks | **PASS**: `12/12` on all 6 checks |

---

## 4. Failure Cases, Seed Outliers, and Known Limits

1. **Cross-seed fragility on complex multi-stage tasks (`RG4`, `RG6`, `RG7`, `RG8`, `RG9`, `RG10`)**: On `10540..=10551`, both modes pass `4/10` (`RG1, RG2, RG3, RG5`). Mean scores remain above matched ablations (`RG6` detour `+31.83` vs `+0.83`, intercept `0.664` vs `0.507`; `RG9` `41.92` vs `1.83`; `RG10` `24.17` vs `0.42`, `emb2d` `8.83` vs `0.83`), but per-seed pass counts fall below strict `9/12`–`10/12` gates, and `RG8` native `32x18` mean hit rates (`0.434` SB / `0.423` SS) also fall below `0.45`.
2. **Closed-loop planner coverage in `A5` (`10740..=10751`)**: Under the strict 5-bucket breakdown with gap continuity reset and zero `a_boot` execution during scoring, the combined loop exceeds random by `+0.232` (`32x18`) and `+0.311` (`64x36`) in `SpikingBinary`, with valid frozen `query_plan` actions (`new + hold`) accounting for `52.8%` (`32x18`) and `70.1%` (`64x36`) of scoring ticks, planner abstention `0.1%`, empty-entity fallback `3.3%–5.6%`, and temporary self-unlock fallback `26.5%–41.5%`.
3. **High variance in `A2` / `A3` (`10740..=10751`)**: In `A2`, seed `10751` alone accounts for `54/111` clears in `SpikingBinary` (with 4 zero-clear seeds: `10740, 10745, 10747, 10750`), and `10741` accounts for `51/73` in `SparseScalar` (5 zero-clear seeds). `A3` yields `1.17` (SB) / `3.92` (SS) vs `0.50` ablated under simultaneous wall, start-state, RNG, ID, and ordering changes.
4. **Per-seed `symbol` outliers (`10840..=10851`)**:
   - `S1`: Every seed in both modes passes `frozen = 1.000`, `post_ret = 1.000`, `liar_retractions >= 1`, and `directives_intact = true`; the single per-seed intersection miss in each mode is `honest_end_trust < 0.60` (`SpikingBinary` seed `10850`: `0.522`; `SparseScalar` seed `10848`: `0.497`).
   - `S2`: `SpikingBinary` misses `1` seed (`10842`: `hit = 0.433, shared = 0.483`). `SparseScalar` fails the `shared >= 0.75` (`9/12`) gate with `4` misses (`10842, 10844, 10845, 10846`: `shared = 0.433–0.733`).
5. **Scope limits**: `isla-embodied` operates on small binary frames with 4-connected contours and no active camera control or continuous texture processing; `SymbolCortex` handles fixed-order 1- or 2-token discrete calls without variable-length sequence syntax or acoustic frontends; event-driven execution skips inactive inputs within synchronous physical ticks rather than running an asynchronous event queue.
