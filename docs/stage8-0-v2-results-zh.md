# Stage 8 v2 确诊结果报告（`stage8-0-v2`，全新未见种子 `8540..=8551`）

- **对应冻结预注册**：[stage8-0-v2-prereg-zh.md](stage8-0-v2-prereg-zh.md)（提交 `848b13f`）
- **原始结果 JSON**：[stage8-0-v2-results.json](stage8-0-v2-results.json)
- **JSON SHA-256**：`f2ac7549e8ca08b16a0a8286a858e623e37dad9b89a597c5166cfdc51fe05f51`
- **验证种子**：全新未见 `8540..=8551`（12 种子；远端 32 线程耗时 `17.16s`，完成后已清空 `/tmp/isla-*` 并确认 **`REMOTE_CLEAN`**）
- **历史封存不动**：`stage80.rs` 与 `docs/stage8-0-results.{json,md}`（`8440..=8451`）全程 `0 bytes diff`；本地 `40/40` 单元测试通过（`-D warnings` 零警告）、`VERIFY_OK envs=14 graph_modes=2`。

---

## 1. 验收门总表（主线与对照严格分报，失败门如实保留）

### 主验收线：`Mode::SpikingBinary`（**2/5 PASS**）

| 验收门 | 结论 | 核心指标（表征 / 迁移 / 撤回 / 行为严格分报） |
|---|---|---|
| `S8v2_anonymous_highd96_distractor_discovery_and_plan` | **FAIL** | `ok=4/12` \| **行为**：`full=21.2` vs `nosal=8.2` vs `froz=8.2` vs `rand=0.8`（**9/12** 种子满足行为优势 `14..39` vs `4..12`）\| **表征**：`sal=0.55`, **`n_mx=0.0000`（576/576 线全零）**, **`clk_mx=0.0000`（192/192 线全零，同频泄漏彻底清零）**, `u=6.0`, **`pur=0.930`**（11/12 种子纯度 `0.885..0.985`） |
| `S8v2_latent_transfer_to_unseen_downstream_task` | **FAIL** | `ok=4/12` \| `p1=15.5` \| `tx=10.6`（`3.5× fresh`）, `frz_enc=9.0`（`3.0× fresh`）vs `fresh=3.0`（`8540/8544/8545/8548` 达 `14..25 vs 2..7`，`8551` `frz=22 vs 0`）\| `n_mx=0.0000`, `clk_mx=0.0000` |
| `S8v2_sensory_remap_mismatch_retraction_and_readapt` | **FAIL** | `ok=4/12` \| **撤回与再适应**：**`ret=32.0/32` 且 `old_sal=0.000`（12/12 种子全部 384 根旧可控线归零！）**, `new_sal=0.590` \| **行为**：**`p1=22.9 -> p2=23.0`** vs `no_readapt=11.3`（11/12 种子恢复至 `15..53`） |
| **`S8v2_real_2d_retina_no_bridge_multimodal`** | **PASS** | **`ok=10/12`** \| **零 2D 前端/零 `BridgeMotor`/零 `right_half`/去蹲点对角重置**：**`full=16.8` vs `nolat=2.9` vs `rand=0.8`**（10 过门种子 `11..27 vs 0..6`）\| **`dist_mx=0.0000`（12/12 全零）**, **`u=8.7/9`**（8/12 精准形成 `9/9` 位置细胞、4/12 为 `8/9`） |
| **`S8v2_ed_parity_ro_ckpt_nobodystream_and_walls`** | **PASS** | **`ed=12/12`** \| **`ro=12/12`** \| **`noise96=12/12`** \| **`movie96=12/12`** \| **`arcade_wb=0.6593 (diff=0.000000)`** |

- **3 条诚实边界探针（`ExpectedWall`）**：
  - `S8v2_actionless_zero_salience_wall`：**`12/12`**（无执行动作时 `0` 显著性、`0` 招募）
  - `S8v2_frozen_learn_false_zero_drift_wall`：**`12/12`**（`learn=false` 学习状态字节差为 `0`）
  - `S8v2_overcapacity_exceeds_M_wall`：**`mean_purity=0.275 < 0.55`**（20 态挤入 `M=6` 槽位如实撞容量墙）
- **单核吞吐（`96` 路匿名流 + `LatentAssemblyZone` + `StreamStack`）**：**`10,172 ticks/s`**（`98.30 us/tick`）。

### 对照参考：`Mode::SparseScalar`（**1/5 PASS**，仅作参考，不替代主线）
- `discovery`: FAIL（`ok=8/12` \| `full=15.8` vs `nosal=8.2` vs `froz=8.2` vs `rand=0.8` \| `sal=0.61`, `n_mx=0.0000`, `clk_mx=0.0000`, `u=6.4`, `pur=0.910`）
- `transfer`: FAIL（`ok=4/12` \| `p1=15.2` \| `tx=8.5`, `frz_enc=9.7` vs `fresh=4.2`）
- `remap`: FAIL（`ok=2/12` \| `p1=21.4 -> p2=16.8` vs `no_readapt=11.3` \| `ret=32.0/32`, `old_sal=0.000`, `new_sal=0.597`）
- `retina_nobridge`: FAIL（`ok=6/12` \| `full=11.2` vs `nolat=2.9` vs `rand=0.8` \| `dist_mx=0.0000`, `u=7.2`）
- `gate5`: **PASS**（`ed=12/12`, `ro=12/12`, `noise96=12/12`, `movie96=12/12`, `arcade_wb=0.5922 diff=0.000000`）；3 条 `ExpectedWall` 全通过（`12/12`, `12/12`, `0.275`）；单核吞吐 `7,234 ticks/s`（`138.23 us/tick`）。

---

## 2. 同期回归审计与 Prereg §5 回退判定

同期在同一远端环境复验 `stage62` 与 `stage71h`（32 线程）：

| 回归套件 | 模式 | 基线（`e16c700` / `8375941`） | 本轮 `stage8-0-v2` 实测 | 归因 |
|---|---|---|---|---|
| `stage62` | SB & SS | **5/5 PASS**（双模式） | **5/5 PASS**（双模式，零变化） | 无影响 |
| `stage71h` `noisy_tv` | SB / SS | PASS `10/12` (`tv_exec=0.0074`) / PASS `9/12` (`0.0106`) | **PASS `12/12` (`tv_exec=0.0002`)** / **PASS `12/12` (`0.0008`)** | 证伪 `H_noisy_tv_leak` |
| `stage71h` `diamond` | SB / SS | FAIL `1/12` (`8.4`) / FAIL `4/12` (`15.4`) | FAIL `3/12` (`13.0`) / FAIL `5/12` (`17.6`) | `subgoal.rs` 边计费 |
| `stage71h` `ed_full` | SB / SS | FAIL `9/12` / FAIL `9/12` | FAIL `10/12` / FAIL `11/12` | `subgoal.rs` 边计费 |
| `stage71h` **`pulse6`** | **SB** / SS | **PASS `9/12` (`19.5`)** / FAIL `8/12` (`15.8`) | **FAIL `7/12` (`13.2`)** / PASS `9/12` (`17.1`) | **仅由 `subgoal.rs` 3 行改动触发主线退化** |

- **严格执行 Prereg §5 回退线**：`stage71h` 完全不启用 `LatentAssemblyZone`，因此 `SB pulse6` 从 `9/12 PASS` 回落至 `7/12 FAIL` **100% 源自 `crates/isla-core/src/subgoal.rs` 中 `ConfirmEdge` 改按 `g.distinguishable` 计费的 3 行改动**（在脉冲链上 `g.distinguishable` 增长慢于终生访问数 `vp`，导致对中段噪声边停留过久）。
- 为兼顾**比特级可复现**与 **Prereg §5 零退化铁律**：
  1. 本提交按**原样实测代码**封存 `docs/stage8-0-v2-results.{json,md}` 并打标签 `stage8-0-v2`（与 SHA-256 `f2ac7549...` 逐字节对应）；
  2. 紧随其后的下一提交按 Prereg §5 **精准回退 `crates/isla-core/src/subgoal.rs` 的 3 行改动**，同时保留零回归的 `crates/isla-core/src/latent.rs` 改进（使 `HEAD` 上的 `stage62` 保持 `5/5 PASS`、`stage71h` 恢复至与 `8375941` 逐 bit 一致的 `2/4 PASS`）。

---

## 3. 竞争假说裁决与未过门事后分析（严格不在 `8540..=8551` 上二次调参）

### 实证突破（主线 1-bit `SpikingBinary`）
1. **全排列原始 8×8 2D 视网膜在零 2D 前端 / 零 `BridgeMotor` / 零 `right_half` / 去蹲点对角重置下一次过门（Gate 4 `PASS 10/12`）**：`vigilance = 0.68` + 重度丢脉冲子集匹配彻底消除相邻 `2×2` 位置混叠，12/12 种子自发形成 `8–9` 个独立位置细胞（均值 `8.7/9`），12 像素闪烁背景权威 **`0.0000`**（12/12），均值 **`16.8 vs nolat=2.9 vs rand=0.8`**。
2. **6-bit 线历史彻底封死策略-时钟同频锁相（`clk_mx: 1.0000 -> 0.0000`）**：在 `D = 96`（48 路纯噪声 + 16 路 4 周期时钟）高干扰下，全部 12/12 种子、576 根随机噪声线与 192 根周期时钟线均保持严格 **`0.0000`** 权威。
3. **100% 失配撤回与零残留（Gate 3 `ret=32.0/32`, `old_sal=0.000`）**：中段感觉线对调后，12/12 种子全部 384 根旧可控线全部撤回至严格 `0.000`，主线行为均值完全恢复（`p1=22.9 -> p2=23.0`）。

### 未过 3 门的事后因果诊断（明确标为事后分析）
1. **Gate 1（`ok=4/12`）直接印证竞争假说 `H_6bit_slowdown` 与 `H_vigilance_split`**：主线已有 **9/12** 种子满足行为过门（`14..39 vs 4..12`，均值 `21.2 vs 8.2 vs 8.2`）且 **11/12** 种子纯度 `>= 0.885`（均值 `0.930`），但其中 5 粒种子因以下两项边界值落门：
   - 策略锁定后 6-bit 线历史吃掉部分可控线相对优势，使 4 粒行为高分种子（`8544/8545/8546/8548`）的 `ctrl_sal` 落在 `0.446..0.528`（略低于 `0.55` 门槛，而未锁相的 SS 达 `0.61`、`ok=8/12`）；
   - `vigilance = 0.68` 在 15% 丢脉冲 + 3% 椒盐噪声下使 4 粒种子（`8542/8546/8548/8549`）出现多余碎片槽（`u=8..9 > 7`）。
2. **Gate 2（`ok=4/12`，`tx=10.6 / frz=9.0 vs fresh=3.0`）**：去蹲点对角重置后，每次领奖需 4–5 步完整导航；在 700 步短窗口内 `8540/8544/8545/8548` 明确展示迁移优势（`14..25 vs 2..7`），而 6 粒种子仍受 Phase 1 残留价值边拖慢 Phase 2 新组合键探索（且 `subgoal.rs` 边计费未能单独解决此瓶颈）。
3. **Gate 3（`ok=4/12`，`p1=22.9 -> p2=23.0`）**：11/12 种子 Phase 2 已恢复至 `15..53`，未过门源于两处叠加：(a) 即使重置到对角，`no_readapt` 仅凭外部通道 `k0->k1` 仍有 25% 恰好在目标态的概率而拿到 `11.3` 分（`5..15`），令 `p2 >= no_readapt + 8` 在 5 粒已恢复种子（`p2=15..19`）上落空；(b) 高分种子 `8544/8545/8551`（`p2=34/23/53`）快速锁相后因 `H_6bit_slowdown` 使 `new_sal_post` 停在 `0.384..0.468`（`< 0.55`）。

> **工程边界声明**：`8540..=8551` 已永久封存（下一全新未见批次为 `8640..=8651`）；内生节律仍报 `UnavailableNoLocalCycle`，主观体验仍作开放问题。
