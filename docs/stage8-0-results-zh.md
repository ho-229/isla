# Stage 8 首轮确诊结果报告（`stage8-0-v1`，全新未见种子 `8440..=8451`）

- **对应冻结预注册**：[stage8-0-prereg-zh.md](stage8-0-prereg-zh.md)（提交 `b0e3d3c`）
- **原始结果 JSON**：[stage8-0-results.json](stage8-0-results.json)
- **JSON SHA-256**：`46853f9161b15b7adbfe23dd110419b15ed86081c86524ac816b8e68127ad611`
- **验证种子**：全新未见 `8440..=8451`（12 个种子；耗时 `19.85s`，远端 32 线程，完成后已清空 `/tmp/isla-*` 并确认 **`REMOTE_CLEAN`**）
- **本地验证与零退化回归**：本地 `40/40` 单元测试通过（`-D warnings` 零警告）、`VERIFY_OK envs=14 graph_modes=2`；同期远端 `stage62` 保持 **`5/5 PASS`**（双模式全 12/12），`stage71h` 结果与基线 `8375941` 逐小数一致（`2/4 PASS`、`19.5`、`38.5`、`0.6277`）。

---

## 1. 验收门总表（主线与对照严格分报，失败门如实保留）

### 主验收线：`Mode::SpikingBinary`（**1/5 PASS**）

| 验收门 | 结论 | 核心指标（表征 / 迁移 / 撤回 / 行为严格分报） |
|---|---|---|
| `S8_anonymous_highd_distractor_discovery_and_plan` | **FAIL** | `ok=1/12` \| **行为**：`full=27.0` vs `nosal=33.5` vs `froz=8.0` vs `rand=1.4` \| **表征**：`sal=0.63`, **`n_mx=0.0000`**, `clk_mx=1.0000`, `u=5.2`, **`pur=0.907`**（6/12 种子纯度 `0.955..1.000` 且 `u=4..5`） |
| `S8_latent_transfer_to_unseen_downstream_task` | **FAIL** | `ok=2/12` \| `p1=34.5` \| `tx=20.1`, `frz_enc=13.2` vs `fresh=7.7`（`8444` 达 `75/56 vs 3`，`8449` 达 `22/22 vs 1`，`8440` 达 `18/19 vs 1`） |
| `S8_sensory_remap_mismatch_retraction_and_readapt` | **FAIL** | `ok=2/12` \| **撤回与再适应**：**`ret=32.0/32`（12/12 种子全部 32/32 旧可控线撤回！）**，`old_sal=0.044`, `new_sal=0.467` \| **行为**：`p1=34.3 -> p2=39.9` vs `no_readapt=28.2` |
| `S8_real_2d_retina_no_bridge_multimodal` | **FAIL** | `ok=4/12` \| **零 2D 前端/零 `BridgeMotor`/零 `right_half`**：`full=10.4` vs `nolat=4.5` vs `rand=1.3`（`8444` 打出 `31 vs 9 vs 1`）\| **`dist_mx=0.0000`（12/12 全零）**, `u=6.2` |
| `S8_ed_parity_ro_ckpt_nobodystream_and_walls` | **PASS** | **`ed=12/12`** \| **`ro=12/12`** \| **`noise64=12/12`** \| **`movie64=12/12`** \| **`arcade_wb=0.4588 (diff=0.000000)`** |

- **3 条诚实边界探针（`ExpectedWall`）**：
  - `S8_actionless_zero_salience_wall`：**`12/12`**（无执行动作时 `action_updates=0`、`max_sal=0.0000`、`allocated=0`）
  - `S8_frozen_learn_false_zero_drift_wall`：**`12/12`**（`learn=false` 零学习参数漂移）
  - `S8_overcapacity_exceeds_M_wall`：**`mean_purity=0.287 < 0.55`**（20 个正交态挤入 `M=6` 槽位如实撞上容量墙）
- **单核吞吐（`64` 路高维流 + `LatentAssemblyZone` + `StreamStack`）**：**`7,734 ticks/s`**（`129.30 us/tick`）。

### 对照参考：`Mode::SparseScalar`（**1/5 PASS**，仅参考）
- `discovery`: FAIL（`1/12` \| `full=22.6` vs `nosal=25.9` vs `froz=7.5` vs `rand=1.4` \| `sal=0.62`, `n_mx=0.0000`, `clk_mx=1.0000`, `u=5.4`, `pur=0.920`）
- `transfer`: FAIL（`1/12` \| `p1=37.5` \| `tx=13.2`, `frz_enc=14.2` vs `fresh=8.4`）
- `remap`: FAIL（`6/12` \| `p1=34.3 -> p2=35.7` vs `no_readapt=31.8` \| `ret=32.0/32`, `old_sal=0.028`, `new_sal=0.501`）
- `retina_nobridge`: FAIL（`4/12` \| `full=19.1` vs `nolat=4.5` vs `rand=1.3` \| `dist_mx=0.0000`, `u=5.6`）
- `gate5`: **PASS**（`ed=12/12`, `ro=12/12`, `noise64=12/12`, `movie64=12/12`, `arcade_wb=0.5545 diff=0.000000`）；3 条 `ExpectedWall` 全通过（`12/12`, `12/12`, `0.287`）；单核吞吐 `5,612 ticks/s`。

---

## 2. 实证突破与事后因果诊断（严格不改判 `8440..=8451`）

### 本轮已扎实建立的首轮实证
1. **安全、稀疏、ED 一致性与容量墙全部一次全通（Gate 5 `PASS` + 3/3 `ExpectedWall`）**：在 64 路随机噪声与 64 路确定性周期电影上，`LatentAssemblyZone` 实现 `12/12` 全零显著性、零招募、零误计划，且跨缺测与重映射实现 `12/12` 严格逐 bit 事件驱动一致。
2. **自主高维表征形成与 100% 旧连线撤回已经打通**：在 15% 丢脉冲 + 3% 椒盐噪声 + 64 路全排列下，主线在多粒种子自发收束为 `4–5` 个潜态（纯度 `0.907`，其中 6/12 种子 `0.955..1.000`），随机噪声线严格 `0.0000`，多步规划均值达 `27.0 vs froz=8.0 vs rand=1.4`；感觉重映射后 **`12/12` 种子全部实现 `32/32` 旧连线 100% 撤回**（`old_sal: 0.63 -> 0.044`）且 `p2` 恢复至 `39.9`（如 `8446` `52 -> 57 vs no_readapt=5`）。
3. **无任何 2D 前端与手工桥接的原始全排列 8×8 视网膜跨模态闭环首次跑通**：彻底关闭 `ReafferenceField`、`Vision`、`Planner2D`、`BRIDGE_2D_BITS` 与 `BridgeMotor` 后，12 像素背景闪烁干扰严格 `0.0000`，`8444` 打出 `31 vs 9 vs 1`（对照均值 `19.1 vs 4.5`）。

### 本轮暴露的 3 个精确短板（供 `stage8-0-v2` 在全新未见种子 `8540..=8551` 定向修正）
1. **核心机制短板 1 — 策略-时钟同频同步泄漏（`clk_mx = 1.0000`）**：`movie64` 随机探索下 8 周期电影为 `0.0000`，但 Gate 1 智能体学会 4 步奖励循环后，自身动作节拍恰好与外部 4 周期时钟 `t % 4` 锁相；由于 `WireUnit` 目前仅用 1-bit 马尔可夫基线 `w_p: [f32; 2]`（无法预测 `0,0,0,1` 周期），导致 `z_ac_p` 趁虚而入。升级为 4-bit 时间历史基线 `hist_p: [f32; 16]`（每线仅 64 字节，$O(1)$）即可让世界基线以零误差预测周期时钟，彻底封死同频伪相关。
2. **核心机制短板 2 — 真实 2D 视网膜中心像素慢解静默（Gate 4 `u=6.2/9`）**：`4×4` 房间中心的 4 个像素在 `2×2` 本体 4 个位置中均亮起，单线 `a_p[pb=1]` 优势弱于边缘像素，导致房间中央位置较晚形成位置细胞，阻断对角导航（已形成全连通位置细胞的种子即可打出 `31 vs 9`）。
3. **基准设计漏洞 — 原地蹲点捷径（导致 `remap` 中 `no_readapt=28.2` 且 `nosal=33.5`）**：当随机抽到的 `k0/k1` 恰为 `s_tgt` 的撞墙停留键时，智能体无需任何潜态即可反复按 `k0->k1` 蹲在 `s_tgt` 刷出 `61–75` 分（并因此停止探索导致 `8441/8448` 重映射后 `new_sal` 偏低）。后续 `v2` 基准应在触发奖励后将隐态重置到对角（强迫每次重新导航）并提高噪声密度，使消融对照无法靠原地蹲点过关。

> **工程边界声明**：`8440..=8451` 已永久封存；内生节律仍报 `UnavailableNoLocalCycle`，主观体验仍作开放问题。
