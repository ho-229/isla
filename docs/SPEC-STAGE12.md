# ISLA v2 Stage 12 Specification (Pre-Registered & Frozen Before Confirmatory Runs)

## 1. Research Question

Through Stage 11.2, `crates/isla-core/src/relation/` grew to `13,471` lines spanning multiple parallel hypothesis, surprise, dormancy, and meta-regulation subsystems stitched together with discrete permission cliffs (`Perm::Think -> mean_base` collapse on Mud, hard promotion thresholds, separate Level-2 scheduling, and hand-authored opportunity filters).

Stage 12 tests a **radical contraction** in a completely standalone minimal dynamical substrate (`crates/isla-core/src/dynamics/`, leaving `relation/` and all historical frozen files strictly untouched). Every internal unit obeys **one single bounded gated bilinear equation**:

$$x_i^{t+1} = \mathrm{clamp}\!\left(x_i^t + \alpha_i \frac{1 + x_l^t}{2}\big(x_j^t x_k^t - x_i^t\big),\ -1,\ 1\right)$$

where `(j, k, l)` read anonymous constants (`+1`), observations (`Obs(idx)`), previous executed actions (`Act(a)`), or other living units (`Unit(id)`), with sign negation allowed on any port and timescale $\alpha_i \in \{1.0, 0.5, 0.25, 0.125\}$.

Stage 12 asks a single falsifiable question:

> Under **one unmodified minimal dynamical substrate** (`DynConfig::new(obs_dim, act_dim, seed)` — zero backpropagation, zero brute-force wiring enumeration, zero `World`/`Self`/`Surprise`/`Dormancy` domain tags, zero changes to `relation/`), can this single gated bilinear unit + local online RLS readout + strictly conserved upstream trophic energy flow + slow local mutation simultaneously demonstrate:
> 1. **Mathematical invariants & local expressivity (`D12-1`)**: exact 2-step continuous subtraction $(a-b)/2$ without an addition primitive, exact $(\rho,\alpha)$ world/self symmetry & single-tick gate-pause symmetry breaking, cycle-safe trophic energy conservation, single-scalar memory+confidence epistemic verification (`E0`), unit-to-unit gated plasticity (`E3-E0`), and multi-step value-of-information for anonymous internal pausing (`S2-E0`);
> 2. **Crossing a strict zero-marginal valley via neutral reservoir + conserved trophic credit (`D12-2`, `E2`)**: starting from an empty pool on a task with a mathematically proven `50.0%` ceiling for every 1-unit network, autonomously forming and sustaining a 2-unit chain where the upstream parent earns zero direct surplus and survives strictly via conserved upstream energy transfer (verified against paired `enable_trophic_credit = false` ablation);
> 3. **Autonomous local structural discovery on epistemic verification (`D12-3`, `E1`)**: growing an epistemic checking policy from an empty pool without brute-force search that beats always-checking (`0.800`) and degrades under a matched-check-rate timing-shuffle counterfactual;
> 4. **Autonomous gated-plasticity discovery (`D12-4`, `E3a` & `E3b`)**: discovering internal write-rate gating (`x_l`) from an empty pool across sparse reliable cues, beating both `enable_gating = false` and matched-write-rate gate-timing shuffle; and
> 5. **World/Self indistinguishability, autonomous anonymous-pause discovery, and white-noise silence (`D12-5`, `S1`/`S2`/`WN`)**: respecting the theoretical `50%` forced-choice / `0.55` abstain ceiling under passive (`A`) and active-external (`B`) observations of cascaded $(\rho,\alpha)$ filters, autonomously discovering that an anonymous paid gate-pause port (`C`) breaks the symmetry, and remaining silent on unpredictable white noise?

## 2. Core Mechanisms & Invariants (`crates/isla-core/src/dynamics/mod.rs`)

1. **Single Bounded Gated Bilinear Unit**:
   - All living units (`max_units = 16`) update synchronously from the previous tick's snapshot, strictly clamped in `[-1, 1]`. Every unit is addressed by a monotonic stable `u64` ID (zero index-drift bugs).
   - `step_observe_with_gate_override` exposes exact recorded per-unit gates $\frac{1+x_l}{2}$ and allows read-only counterfactual timing-shuffle replay without mutating persistent `DynModel`.
2. **Decoupled Behavioral Authority vs. Structural Vitality**:
   - **Authorized core (`max_auth_units = 4`)**: drives live actions via compact online `SmallRls` heads (Sherman-Morrison rank-1 update, zero backprop, zero-mean centered non-bias features orthogonal to `Bias`) decoupled into immediate reward `R_hat(x, a)`, action-independent state baseline `V_state(x)`, and action-caused excess continuation value `U_hat(x, a)` so `Q(x, a) = R_hat + gamma * U_hat` avoids continuing-task `1/(1-gamma)` bootstrapping inflation while propagating multi-step value-of-information (`S2`).
   - **Neutral / trial reservoir**: non-authorized units never corrupt live action selection, yet participate in fast state updates and may be referenced by any other unit on `(j, k, l)`. Each trial unit evaluates strictly prospectively against `err_live = r - R_hat` using a matched bias-cancelled `TrialProbe` with time-and-count blocked Welford `t-stat` (`>= 6` blocks, each `>= 6` non-zero residual samples and `>= 32` wall-clock ticks, preventing single-regime autocorrelation inflation).
3. **Organism-Level Conservation & Cycle-Safe Upstream Trophic Economy**:
   - Total newly injected energy per step across all authorized units is strictly capped by the organism's own smoothed error reduction over a zero-unit baseline: $\sum_i G_i \le \max(0, \bar{S}_{\text{ext}} - \text{dz})$.
   - Each unit distributes $F_i = G_i + \text{pass\_buf}_i$: if it has $d > 0$ distinct living non-self structural parents on `(j, k, l)` and `enable_trophic_credit = true`, it keeps $(1-\beta)F_i$ and transfers $\beta F_i / d$ into each parent's next `pass_buf`.
   - Exact conservation holds on arbitrary cyclic graphs: $\sum_i (\Delta E_i^{\text{gain}} + \Delta\text{pass\_buf}_i) = \sum_i G_i$ (verified to `< 1e-11`).
4. **Slow Local Structural Evolution & Ecological Recycling**:
   - Every `mutate_interval = 28` steps, spawns one deduplicated local variant from symmetric elementary motifs (receptor `(Ext, 1, 1)`, gated memory `(Ext/Unit, 1, +-Ext/Unit)`, pairwise product `(Ext/Unit, Ext/Unit, 1)`, or 1-edit local descent on a living unit).
   - Eviction recycles the weakest starved non-authorized unit (`age >= grace_steps`, `energy <= init_energy`), strictly protecting thriving trophically-fed parents (`energy > init_energy`), promising prospective candidates (`eval_n >= 2, t_stat > 1.5, age < 3 * grace_steps`), and parents of currently warming children.
5. **Read-Only & Checkpoint Contracts**:
   - `DynAgent` separates persistent `DynModel` from transient `DynRuntime`. `query_action`, `query_q_values`, `units`, and `stats` are strictly `&self` (byte-identical `save_bytes`), `learn = false` and `step_observe_with_gate_override` preserve `model_bytes()` bit-identically, and `save_bytes`/`load_bytes` continue bit-identically.

## 3. Seed Disjointness & Pre-Registration Protocol

- **Dev / unit tests / `verify` #19**: **`8300..=8399`** (strictly disjoint from all prior dev ranges `8400..=9999`).
- **Confirmatory suite (`crates/isla-lab/src/dynamics/`)**: 24 strictly unseen seeds **`30300..=30323`** (disjoint from all prior confirmatory ranges `20100..=30223`), with strict `env_rng` / `policy_rng` / `eval_rng` separation across paired arms.
- **Freeze boundary**: `crates/isla-core/src/dynamics/`, `crates/isla-core/src/lib.rs`, `crates/isla-core/tests/stage12_dev.rs`, `crates/isla-lab/src/verify/`, and `docs/SPEC-STAGE12.md` are frozen in Commit 1 strictly before writing or executing the confirmatory suite. Confirmatory results are recorded verbatim in Commit 2 without post-hoc edits.

## 4. Confirmatory Benchmarks & Pass Criteria (24 Unseen Seeds `30300..=30323`)

All primary autonomous agents use 100% default `DynConfig::new(obs_dim, act_dim, seed)` with randomly permuted anonymous actions per seed; ablations toggle only the single named flag.

1. **`verify` Check #19 (`stage12_dynamics`)**:
   - Boundedness `[-1, 1]`, 2-step exact subtraction (`< 1e-14`), 1,024-sequence $(\rho,\alpha)$ symmetry (`< 1e-14`) + pause break (`0.032 vs 0.128`), cyclic trophic conservation (`< 1e-11`), read-only `&self` + `model_bytes()` frozen invariance + checkpoint parity, and white-noise silence.
   - **Pass**: `PASS` (all 19 verify checks pass).

2. **`D12-1` (Local Expressivity & Readout — `E0`, `E3-E0`, `S2-E0`, `enable_evolution = false`)**:
   - **`D12-1a (E0 Food+Check)`**: 2 units (`u = y`, `m = 0.5 m + 0.5 y u`), `8,000` train steps (`eps = 0.30`), `4,096` frozen eval steps. **Gate**: mean return `>= 0.825` AND `ret > shuf + 0.015` on `>= 22/24` seeds.
   - **`D12-1b (E3-E0 Unit-to-Unit Gating)`**: 2 units (`u_l = a * b`, `m = y` gated by `u_l`) on sparse precursor (`P(a*b=+1)=0.14, p_sw=0.010`), `8,000` train steps (`eps = 1.0`), `4,000` frozen eval steps. **Gate**: mean gated accuracy `>= 0.90`, beating BOTH `enable_gating = false` AND matched-write-rate shuffled-gate by `>= +0.25` on `>= 22/24` seeds.
   - **`D12-1c (S2-E0 Cascaded $(\rho,\alpha)$ Value-of-Information)`**: 3 units (`u = e_0, p = x_2 * u, q = Act(pause)`) on `(0.8, 0.2)` vs `(0.2, 0.8)` (`Pause = -0.05`, `Abstain = 0.55`, `Commit = 1/0`), `8,000` train episodes (`eps = 0.45`), `1,000` frozen episodes. **Gate**: mean return `>= 0.92` AND `ret >= 0.90` on `>= 22/24` seeds.
   - **Pass**: `D12-1a`, `D12-1b`, and `D12-1c` all pass.

3. **`D12-2` (Autonomous Zero-Marginal Crossing via Conserved Trophic Credit — `E2`)**:
   - Empty initial pool, default `DynConfig::new(2, 2, seed)`, `obs_t = [c_t, y_t]` i.i.d. `±1`, target `y_t * c_{t-1}` (proven `50.0%` ceiling for all 1-unit networks), `24,000` train steps (`eps = 0.25`), `2,000` frozen eval steps, paired with `enable_trophic_credit = false`.
   - **Gate**:
     - `trophic_ON`: frozen accuracy `>= 0.90` AND `>= 1` trophically-fed unit (`trophic_in_total > 1.0`) on `>= 20/24` seeds;
     - Aggregate `mean_ON >= mean_OFF + 0.15` AND `0/24` seeds with `trophic_in_total > 0` under `trophic_OFF`;
     - Conservation error `< 1e-10` on `24/24` seeds.
   - **Pass**: All three gates pass.

4. **`D12-3` (Autonomous Local Discovery on Food+Check — `E1`, Zero Brute Force)**:
   - Empty initial pool, default `DynConfig::new(1, 3, seed)`, `24,000` train steps (`eps = 0.45`), `4,096` frozen eval steps.
   - **Gate**:
     - Aggregate `mean_ret >= 0.808` (beating Always-Check `0.800`) AND `ret > shuf + 0.005` on `>= 16/24` seeds;
     - At least `>= 6/24` seeds reach `ret >= 0.818` (strictly exceeding the 1-unit leaky ceiling).
   - **Pass**: Both gates pass.

5. **`D12-4` (Autonomous Gated-Plasticity Discovery — `E3a` & `E3b` From Empty Pool)**:
   - Empty initial pool, default `DynConfig`, `24,000` passive sensory steps (`eps = 1.0`), `4,000` frozen eval steps, paired with `enable_gating = false` and matched-write-rate gate-timing shuffle.
   - **`D12-4a (E3a Direct Cue, `P(c=+1)=0.08, p_sw=0.010`)**: mean `gated >= shuf + 0.08`, mean `gated >= ungated + 0.05`, AND `>= 10/24` seeds achieve `gated >= 0.75 && gated > shuf + 0.15`.
   - **`D12-4b (E3b Unit-Gated XOR Precursor, `P(a*b=+1)=0.14, p_sw=0.010`)**: mean `gated >= ungated + 0.05` AND `>= 8/24` seeds achieve `gated >= 0.75 && gated > shuf + 0.10`.
   - **Pass**: Both `D12-4a` and `D12-4b` pass.

6. **`D12-5` (World/Self Indistinguishability `S1`, Autonomous Anonymous Pause `S2`, & White-Noise Silence `WN`)**:
   - **`D12-5a (S1 Passive A & Active External B)`**: `(0.8, 0.2)` vs `(0.2, 0.8)`, `12,000` train episodes (`eps = 0.45`), `1,000` frozen episodes -> mean return in BOTH A and B inside `[0.52, 0.56]` (respecting theoretical `0.550` Abstain ceiling).
   - **`D12-5b (S2 Condition C Anonymous PauseGate)`**: same unmodified `DynConfig::new(2, 4, seed)`, `12,000` train episodes -> `mean_C >= max(mean_A, mean_B) + 0.06` AND `>= 6/24` seeds autonomously discover `pause_rate >= 0.80 && ret >= 0.80`.
   - **`D12-5c (White-Noise Silence)`**: `obs_dim = 3, act_dim = 3`, `4,000` steps random i.i.d. obs & rewards -> `>= 22/24` seeds maintain `auth_unit_count == 0 && ext_injected_total <= 1e-9`.
   - **Pass**: `D12-5a`, `D12-5b`, and `D12-5c` all pass.

## 5. Honest Scope & Non-Claims

- Stage 12 tests a **minimal dynamical contraction** (`DynAgent`, `1,432` formatted lines in a single module, vs `13,471` lines in `relation/`) isolated from `relation/`. It does **not** replace `RelationAgent` or `PurposeAgent`, does **not** claim continuous multi-step physics / Pong control, and does **not** claim full structural self-reproduction ($\mathcal{A}_L(L) \approx L$): internal units modulate other units' continuous state write-rates (`l`), while the outer `SmallRls` readout and slow local mutation operators remain fixed.
- During Stage 12 dev analysis on open-loop slowly switching tasks (`E3a`/`E3b`), we directly observed the **efference-copy parasite** phenomenon: when on-policy exploration (`eps < 1`) makes `prev_act` strongly correlated with persistent latent truth, a correlational learner can offload prediction onto its own motor echo and lock into a constant-action attractor at frozen reset. `D12-4` therefore trains open-loop sensory gating under passive random action sampling (`eps = 1.0`, matching `S112-2..5`), and solving causal deconfounding of efference copy under closed-loop persistent regimes remains an explicit open research problem.
- `D12-4b` (autonomous 2-hop unit-to-unit gating discovery from zero units) and `D12-5b` (autonomous discovery of a rare paid internal pause probe) are genuine hard frontiers intentionally retained as falsifiable confirmatory gates rather than softened post-hoc.

## 6. Historical Frozen Files Unchanged

All prior frozen artifacts remain byte-identical to their freeze commits:
- `3fa34ca`: `crates/isla-core/src/{gate,expr,learner,control,abstractor}.rs`
- `691af51`: `crates/isla-lab/src/blind.rs`
- `2e828b9`: `crates/isla-core/src/state.rs`, `docs/SPEC-STAGE5.1.md`
- `e443f89`: `crates/isla-core/src/transducer/`, `crates/isla-core/src/tests.rs`, `docs/SPEC-STAGE6.md`
- `a9c2f94..61d756d`: `docs/SPEC-STAGE{7,7.1,8.0,8.1,8.2,9,9.1,10,10.1,11.0,11.1,11.2}.md`, `crates/isla-core/src/value_probe.rs`, `crates/isla-core/src/relation/`
- Branch `v1` at `73249d7` untouched.
