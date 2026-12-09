# 架构大统一与连续生命多物体沙盒实验报告（`unification-v1`）

- **日期**：2026-12-10
- **对应预注册**：[unification-v1-prereg-zh.md](unification-v1-prereg-zh.md)（提交 `984b9b0`）
- **历史归档分支**：`archive/stages-1-to-9`（固定于 `b4b5752` / `tag: stage9-0-v1`，完整保留 31 个历史 `stage*.rs` 与全部已封存记录；历史实验不改判）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲主线）；`Mode::SparseScalar` 仅作对照分报，不替代主线。
- **工程边界与声明**：纯 CPU、零 GPU、零反向传播、仅 `serde = "=1.0.229"` + `serde_json = "=1.0.137"`；学习器只接收感觉活动、实际执行动作副本、在线 utility、effort、missingness；零坐标/物体标签/碰撞方程/`terminal` 注入；内生节律仍报告 `UnavailableNoLocalCycle`，主观体验仍作开放问题。

---

## 1. 架构重构与代码减负总结

工作区总源码规模由重构前的 **27,193 行** 精简至 **10,095 行（减少 62.9%）**，彻底解耦为清晰的三 Crate 边界：

| Crate | 职责与边界 | 单元测试 |
| :--- | :--- | :---: |
| **`crates/isla-core`** | 纯领域无关稀疏事件驱动图核心与通用认知原语（`ops`, `authority`, `memory`, `graph`, `zone`, `stream`, `stream_zones`, `recruit`, `subgoal::MotorBridge`, `latent`），**零 2D/像素/窗口耦合**；移除主分支中的 Stage 9 扁平像素查表实验（已在归档分支完整保留）。 | 18/18 PASS |
| **`crates/isla-embodied`** | 2D 视觉预处理与运动/工具前端（`events`, `motion`, `agency`, `tool`, `frontend`, `planner2d`）及**唯一统一默认具身玩家 `EmbodiedAgent` + 精简 15 字段 `PlayerConfig`**（较原 42 个历史开关大幅收口，默认开启 `body_slots`/`planner2d`/`event_driven`/`neural_replay`/`plastic_cortex`/`wm_zone`/`tool_zone` 全套成熟能力）。 | 14/14 PASS |
| **`crates/isla-bench`** | 收口为 4 条清晰命令：`info`、`verify`（16 环境 × 2 模式强不变式核验）、`regress`（5 项核心回归门 + 单核吞吐）、`sandbox`（全新连续生命多物体沙盒）。 | 6/6 PASS |

**重构过程中发现并修复的两项真实底层缺陷**：
1. **多像素刚体吞噬物体时的像素归属劈裂**（`crates/isla-embodied/src/frontend.rs::extract_blobs`）：原实现在 `2×2` 本体踩到并吞噬 `2×1`/`1×2` 物体时，重合像素因 `on_streak >= 2` 沿用了被吃物体的 `prev_owner`，导致 `2×2` 本体永久劈裂为两个 `1×2`/`2×1` 碎片并污染效价记忆。通过刚体位移归属保持与新像素继承优先级修正彻底解决。
2. **50% 致密白噪雪花屏下的刚体前沿假阳性**（`crates/isla-embodied/src/agency.rs`）：首次在 `R5` 中对 `ReafferenceField` 施加 50% 致密随机白噪时暴露出 3/12 种子假成熟（`local_auth` 最高达 `0.596`）。原因为多方向随机前沿在固定顺序下被挑出正例。通过屏蔽局部互相矛盾的反向刚体前沿（`Left+Right` / `Up+Down`）与全 4 向雪花噪点，在不伤及任何真实刚体（Pong 球拍 / `2×2` 本体）的前提下实现 12/12 白噪绝对静默。

---

## 2. 核心回归套件结果（`isla-bench regress`，12 种子 `7440..=7451`）

- **输出文件**：[unification-v1-regress.json](unification-v1-regress.json)
- **SHA-256**：`c1233298d2ec882a6e3a6e54dd6a68a9138e2c8cd6940845922806e1ef5fce1f`
- **远程验证**：`ho229@192.168.0.102`（32 线程 `--release --offline`，总耗时 `14.91s`，结束后已清理确认 `REMOTE_CLEAN`）

| 验收门 | 主线 `SpikingBinary` | 对照 `SparseScalar` | 结论 |
| :--- | :--- | :--- | :---: |
| **`R1_unified_arcade_pong_and_polarity`**（同一默认 `PlayerConfig`） | `wb_r2=0.706`, `ws_r2=0.548`, `rev_post=0.673`, `body_auth=0.960` | `wb_r2=0.605`, `ws_r2=0.559`, `rev_post=0.620`, `body_auth=1.000` | **PASS / PASS** |
| **`R2_2d_tool_keydoor_cls_and_plastic_cortex`** | `kd=1.000 (noplan=0.507)`, `cls=1.000 (sham=0.382)`, `plastic_occ=0.969` | `kd=1.000 (noplan=0.507)`, `cls=1.000 (sham=0.326)`, `plastic_occ=0.969` | **PASS / PASS** |
| **`R3_pure_core_stream_wm_3way_and_subgoal`**（纯 `isla-core`） | `lock=0.330 (norec=0.085)`, `2way_occ=0.0000`, `noise_mx=0.0000`, `wm=1.000` | `lock=0.330 (norec=0.085)`, `2way_occ=0.0000`, `noise_mx=0.0000`, `wm=1.000` | **PASS / PASS** |
| **`R4_pure_core_latent_salience_and_remap`**（纯 `isla-core`） | `ctrl_sal=0.972`, `purity=0.986`, `noise_mx=0.0000`, `clock_mx=0.0000`, `ret=32.0/32`, `post=0.0000` | `ctrl_sal=0.972`, `purity=0.986`, `noise_mx=0.0000`, `clock_mx=0.0000`, `ret=32.0/32`, `post=0.0000` | **PASS / PASS** |
| **`R5_safety_walls_ed_parity_ro_and_ckpt`** | `ed=12/12`, `ro=12/12`, `noise=12/12`, `movie=12/12`, `actionless=12/12`, `frozen=12/12` | `ed=12/12`, `ro=12/12`, `noise=12/12`, `movie=12/12`, `actionless=12/12`, `frozen=12/12` | **PASS / PASS** |
| **总计** | **5/5 PASS** | **5/5 PASS** | **零退化清零** |

**单核吞吐（`--release`）**：
- `pure_core_latent96_ed`：`SpikingBinary` **118,090 ticks/s（8.5 us/tick）**，`SparseScalar` 117,881 ticks/s（8.5 us/tick）
- `embodied_arcade_ed`：`SpikingBinary` **5,805 ticks/s（172.3 us/tick）**，`SparseScalar` 20,685 ticks/s（48.3 us/tick）
- `continuous_sandbox_4800`：`SpikingBinary` **1,938 ticks/s（516.1 us/tick）**，`SparseScalar` 1,677 ticks/s（596.5 us/tick）

---

## 3. 连续生命多物体交互沙盒结果（`isla-bench sandbox`，全新未见种子 `9040..=9051`）

- **最终封存版本输出文件**：[unification-v1-sandbox.json](unification-v1-sandbox.json)
- **SHA-256**：`615fcb56b4e68d66c0d5da183f65630d68fea05e4ce1dbd7bfe29b8f1f0a826b`
- **注（透明记录）**：在修复 `R5` 白噪安全墙之前，未修 `agency.rs` 版本的首轮 `9040..=9051` 试跑（SHA-256 `a58023b41974967f8f82e392c8fedc262a651a9ba70af47c2a5f78bb0f8de9e5`）曾录得 `SpikingBinary 4/4 PASS`（`life=95.3`, `p1_u2=14.67 (9/12)`）与 `SparseScalar 4/4 PASS`；修复 `R5` 白噪安全墙后为确保已提交代码的严格可复现性，以最终 5/5 回归通过版本重跑并原样封存，**未针对 `9040..=9051` 做任何调参或改阈值**。

| 验收门 | 主线 `SpikingBinary` | 对照 `SparseScalar` | 结论（主线 / 对照） |
| :--- | :--- | :--- | :---: |
| **`S_P1_bootstrap_foraging`**（`>=6.0`, `>=rand+5.0`, `>=9/12`） | `p1_u2=13.50`, `rand=1.67`, `per_seed=8/12` | `p1_u2=19.92`, `rand=1.67`, `per_seed=11/12` | **FAIL** / **PASS** |
| **`S_P2_valence_reversal_readapt`**（`>=4.0`, `>=nomem+3.0`, `hce>=1.0`, `>=9/12`） | `p2_u2=15.25`, `nomem=-1.75`, `hce=5.50`, `per_seed=11/12` | `p2_u2=12.17`, `nomem=-2.33`, `hce=4.00`, `per_seed=11/12` | **PASS** / **PASS** |
| **`S_P3_remap_shift_recovery`**（`>=4.0`, `>=rand+3.0`, `ve>=9/12`, `>=9/12`） | `p3_u2=15.17`, `rand=-2.17`, `verify_ep=12/12`, `per_seed=12/12` | `p3_u2=9.67`, `rand=-2.17`, `verify_ep=12/12`, `per_seed=10/12` | **PASS** / **PASS** |
| **`S_P4_distractor_storm_and_lifetime`**（`>=5.0`, `life>=nm+15`, `life>=rand+20`, `ed/ro=12/12`, `>=9/12`） | `p4_u2=10.50`, **`life=+100.2`** (`nomem=-8.2`, `rand=-12.4`), `ed=12/12`, `ro=12/12`, `per_seed=11/12` | `p4_u2=12.25`, **`life=+103.2`** (`nomem=-5.2`, `rand=-12.4`), `ed=12/12`, `ro=12/12`, `per_seed=9/12` | **PASS** / **PASS** |
| **总计** | **3/4 PASS**（`S_P1` 保持 FAIL） | **4/4 PASS** | — |

### 逐种子明细（主线 `Mode::SpikingBinary`，事后描述性分析）

| 种子 | P1 后半 (`rand`) | P2 后半 (`hce`) | P3 后半 (`ve`) | P4 后半 | 全生命周期 `full` | `no_memory` | `random` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 9040 | +14.0 (+6.0) | +21.0 (5) | +18.0 (6) | +15.0 | **+136.0** | -13.0 | +4.0 |
| 9041 | +24.0 (-2.0) | +18.0 (7) | +16.0 (4) | +7.0 | **+104.0** | -21.0 | -13.0 |
| 9042 | -3.0 (+2.0) | +8.0 (6) | +26.0 (3) | +6.0 | **+104.0** | -31.0 | -6.0 |
| 9043 | +11.0 (+10.0) | +25.0 (8) | +26.0 (5) | +6.0 | **+106.0** | -17.0 | -14.0 |
| 9044 | +5.0 (+2.0) | +5.0 (5) | +7.0 (3) | +11.0 | **+64.0** | +18.0 | -1.0 |
| 9045 | +12.0 (+6.0) | +6.0 (5) | +15.0 (3) | -5.0 | **+47.0** | -20.0 | -12.0 |
| 9046 | +13.0 (-1.0) | +19.0 (4) | +10.0 (3) | +8.0 | **+115.0** | +4.0 | -29.0 |
| 9047 | +18.0 (-5.0) | +10.0 (5) | +12.0 (3) | +13.0 | **+78.0** | -1.0 | -13.0 |
| 9048 | +18.0 (+3.0) | +20.0 (6) | +15.0 (5) | +17.0 | **+130.0** | +4.0 | -26.0 |
| 9049 | +18.0 (-4.0) | +23.0 (5) | +12.0 (4) | +22.0 | **+131.0** | +10.0 | -5.0 |
| 9050 | +7.0 (+8.0) | +22.0 (6) | +19.0 (3) | +11.0 | **+98.0** | -8.0 | -11.0 |
| 9051 | +25.0 (-5.0) | +6.0 (4) | +6.0 (3) | +15.0 | **+90.0** | -24.0 | -23.0 |

**事后观察**：
- 12/12 颗种子的全生命周期净效用均为大幅正值（`+47.0` 至 `+136.0`，均值 **`+100.2`**，分别领先 `no_memory` `+108.4`、`random` `+112.6`）；
- 中段善恶反转（`S_P2` 11/12）、按键重映射+相机平移（`S_P3` 12/12、主动查证 12/12）与干扰风暴（`S_P4` 11/12）均稳健通过；
- `S_P1` 未通过的 4 颗种子中，2 颗（`9043: +11.0 vs rand +10.0`、`9050: +7.0 vs rand +8.0`）自身已达 `>= 6.0`（10/12 种子 `p1_u2 >= 6.0`），仅因短 600 拍窗内随机基线偶发偏高未达 `+5.0` 差值；另 2 颗（`9042: -3.0`、`9044: +5.0`）冷启略慢，但在进入 Phase 2–4 后分别攀升至 `+104.0` 与 `+64.0`。按冻结预注册纪律，`S_P1` 原样记录为 **FAIL**。

---

## 4. 结论与下一阶段入口

架构大统一（第一阶段）已完成并封存（`tag: unification-v1`）：`isla-core` 已成为完全脱离 2D 视网膜与视觉前端的纯领域无关稀疏事件驱动图核心，`isla-embodied` 承载统一默认具身玩家，`isla-bench` 收口为 4 条清晰命令。下一阶段（第二阶段）可直接基于干净的 `isla-core` 开展更深层的认知能力研究（如具身与稀疏符号/语言流的统一结合、统一脉冲世界模型与组合策略等）。
