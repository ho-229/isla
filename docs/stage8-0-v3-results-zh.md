# Stage 8 v3 确诊结果报告（`stage8-0-v3`，全新未见种子 `8640..=8651`）

- **对应冻结预注册**：[stage8-0-v3-prereg-zh.md](stage8-0-v3-prereg-zh.md)（运行前最终冻结提交 `698f08a`）
- **原始结果 JSON**：[stage8-0-v3-results.json](stage8-0-v3-results.json)
- **JSON SHA-256**：`c65b3bf4d123b0ade399c8c225b2608c6f826cd459a3904b13d5be6fa4ddaa29`
- **验证种子**：全新未见 `8640..=8651`（12 种子；远端 32 线程耗时 `18.96s`，完成后已清空 `/tmp/isla-*` 并确认 **`REMOTE_CLEAN`**）
- **历史封存不动**：`stage80.rs`、`stage80v2.rs` 与 `docs/stage8-0-results.*`、`docs/stage8-0-v2-results.*` 全程 `0 bytes diff`；本地 `40/40` 单元测试通过（`-D warnings` 零警告）、`VERIFY_OK envs=14 graph_modes=2`。

---

## 1. 验收门总表（主线与对照严格分报，失败门如实保留）

### 主验收线：`Mode::SpikingBinary`（**1/5 PASS**，表征/撤回/均值全部跃升）

| 验收门 | 结论 | 核心指标（表征 / 迁移 / 撤回 / 行为严格分报） |
|---|---|---|
| `S8v3_anonymous_highd96_distractor_discovery_and_plan` | **FAIL** | `ok=8/12`（距 `9/12` 仅差 1 种子；**全部均值门槛通过**）\| **行为**：**`full=26.1` vs `nosal=7.3` vs `froz=7.2` vs `rand=0.5`**（12/12 种子 `13..39` vs `3..10`）\| **表征**：**`sal=0.93`（12/12 `0.784..0.988`）**, **`n_mx=0.0000`**, **`clk_mx=0.0000`**, **`u=4.5`（12/12 严格 `4..5`，零分裂）**, **`pur=0.987`（12/12 `0.970..0.995`）** |
| `S8v3_latent_transfer_to_unseen_downstream_task` | **FAIL** | `ok=3/12`（**全部均值门槛通过**）\| `p1=27.8` \| **`tx=18.3`（`3.4× fresh`）**, **`frz_enc=21.6`（`4.0× fresh`）** vs `fresh=5.4`（冻结编码器 `8640/8642/8645/8647/8649/8650` 打出 `20..56 vs 2..4`）\| `n_mx=0.0000`, `clk_mx=0.0000` |
| `S8v3_sensory_remap_mismatch_retraction_and_readapt` | **FAIL** | `ok=7/12`（**全部均值门槛通过**）\| **撤回与再适应**：**`ret=31.9/32` 且 `old_sal=0.000`（12/12 全部 384 旧线归零）**, **`new_sal=0.897`（12/12 `0.677..0.982`）** \| **行为**：**`p1=26.9 -> p2=34.4`** vs `no_readapt=9.7`（9/12 种子 Phase 2 达 `37..51`） |
| `S8v3_real_2d_retina_no_bridge_multimodal` | **FAIL** | `ok=8/12`（距 `9/12` 仅差 1 种子）\| **零 2D 前端/零 `BridgeMotor`/对角重置**：`full=12.7` vs `nolat=3.1` vs `rand=1.0`（8 过门种子 `12..23 vs 1..4`）\| **`dist_mx=0.0000`（12/12 全零）**, **`u=8.5/9`** |
| **`S8v3_ed_parity_ro_ckpt_nobodystream_and_walls`** | **PASS** | **`ed=12/12`** \| **`ro=12/12`** \| **`noise96=12/12`** \| **`movie96=12/12`** \| **`arcade_wb=0.6224 (diff=0.000000)`** |

- **3 条诚实边界探针（`ExpectedWall`）**：
  - `S8v3_actionless_zero_salience_wall`：**`12/12`**
  - `S8v3_frozen_learn_false_zero_drift_wall`：**`12/12`**
  - `S8v3_overcapacity_exceeds_M_wall`：**`mean_purity=0.279 < 0.55`**
- **单核吞吐（`96` 路匿名流 + `LatentAssemblyZone` + `StreamStack`）**：**`7,885 ticks/s`**（`126.82 us/tick`）。

### 对照参考：`Mode::SparseScalar`（**2/5 PASS**，仅作参考，不替代主线）
- `discovery`: **PASS**（**`ok=11/12`** \| `full=28.5` vs `nosal=7.3` vs `froz=7.3` vs `rand=0.5` \| `sal=0.91`, `n_mx=0.0000`, `clk_mx=0.0000`, `u=4.7`, `pur=0.983`）
- `transfer`: FAIL（`ok=4/12` \| `p1=33.1` \| `tx=21.8`, `frz_enc=24.9` vs `fresh=3.2`）
- `remap`: FAIL（`ok=5/12` \| `p1=31.8 -> p2=21.0` vs `no_readapt=9.7` \| `ret=32.0/32`, `old_sal=0.000`, `new_sal=0.890`）
- `retina_nobridge`: FAIL（`ok=4/12` \| `full=8.5` vs `nolat=3.1` vs `rand=1.0` \| `dist_mx=0.0000`, `u=7.2`）
- `gate5`: **PASS**（`ed=12/12`, `ro=12/12`, `noise96=12/12`, `movie96=12/12`, `arcade_wb=0.5703 diff=0.000000`）；3 条 `ExpectedWall` 全通过（`12/12`, `12/12`, `0.279`）；单核吞吐 `6,099 ticks/s`。

---

## 2. 同期回归审计与 Prereg §5 精准回退

| 回归套件 | 模式 | 基线（`e16c700` / `8585ca6`） | 本轮 `stage8-0-v3` 实测 | 归因 |
|---|---|---|---|---|
| `stage62` | SB & SS | **5/5 PASS**（双模式） | **5/5 PASS**（双模式，零变化） | 无影响 |
| `stage71h` `pulse6` | **SB** / SS | **PASS `9/12` (`19.5`)** / FAIL `8/12` (`15.8`) | **PASS `9/12` (`19.8`)** / FAIL `8/12` (`16.2`) | 零退化 |
| `stage71h` **`noisy_tv`** | **SB** / SS | **PASS `10/12` (`tv_exec=0.0074`)** / PASS `9/12` (`0.0106`) | **FAIL `9/12` (`tv_exec=0.0163`)** / FAIL `6/12` (`0.0118`) | **命中 `H_s71h_spillover`，仅由 `subgoal.rs` `phase_fb` 触发** |
| `stage71h` `diamond` / `ed_full` | SB | `1/12` / `9/12` | `1/12` / `9/12` | 零变化 |

- **严格执行 Prereg §5 回退线**：`stage71h` 从不调用 `AuthorityGate::with_window` 与 `LatentAssemblyZone`，因此 `noisy_tv` 从 `PASS 10/12 (0.0074)` 滑至 `FAIL 9/12 (0.0163)` **100% 源自 `crates/isla-core/src/subgoal.rs` 中 `ConfirmEdge` 的 `phase_fb` 溢出回退**。
- 本提交按原样实测代码封存 `docs/stage8-0-v3-results.{json,md}` 并打标签 `stage8-0-v3`（与 SHA-256 `c65b3bf4...` 逐字节一致）；紧随其后的下一提交按 Prereg §5 **精准回退 `crates/isla-core/src/subgoal.rs` 至与 `e16c700` `0 bytes diff`**（保证 `stage62` `5/5 PASS` 与 `stage71h` `2/4 PASS` 严格零退化），同时完整保留 `percept.rs` + `latent.rs` 的零回归表征突破。

---

## 3. 竞争假说裁决与 Stage 8 收口结论（绝不在 `8640..=8651` 上二次调参）

1. **匿名高维表征发现与失配撤回已从根上打通（证伪 `H_sep_blocks_remap`）**：恰当 Brier 评分 + 事前预测分离度 `>= 0.18` + `LR_HIST = 0.15` + `with_window(1, 0.99, 7.0)` 将主线 1-bit `SpikingBinary` 的核心表征全面拉升至近满分水平：
   - `ctrl_sal`: `0.55 -> 0.93`（12/12 `0.784..0.988`），`active_units`: `6.0 -> 4.5`（12/12 落在 `4..5` 零分裂），`purity`: `0.930 -> 0.987`（12/12 `0.970..0.995`），`noise_mx = 0.0000`、`clock_mx = 0.0000`（12/12 全零）；
   - 重映射后 `ret = 31.9/32`、`old_sal = 0.000`（12/12 全零）、`new_sal = 0.897`、`p2 = 34.4 vs no_readapt = 9.7`（9/12 种子打出 `37..51`）；
   - 冻结编码器迁移均值跃升至 **`frz_enc = 21.6 vs fresh = 5.4`（`4.0×`）**，`tx = 18.3`（全部均值门槛通过）。
2. **剩留尾差定位清晰（不在 Stage 8 内继续微调）**：Gate 1 (`8/12`)、Gate 3 (`7/12`)、Gate 4 (`8/12`) 的少量未过种子均已不再是 `LatentAssemblyZone` 表征问题（`sal >= 0.78, u in 4..5, pur >= 0.97, old_sal = 0.000` 全 12/12 达标），而是下游 `StreamStack` 在有限预算内的探索/规划方差（如 `transfer` 700 步内偶发未完成 `c2->c3` 探索）。按预注册 §5 停止条件，Stage 8 于此正式封存，进入 Stage 9（真视网膜零手工桥接接入动态多对象/Pong 与跨领域非具身流验证）。

> **工程边界声明**：`8640..=8651` 已永久封存（下一全新未见批次为 `8740..=8751`）；内生节律仍报 `UnavailableNoLocalCycle`，主观体验仍作开放问题。
