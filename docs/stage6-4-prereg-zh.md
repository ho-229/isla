# Stage 6.4 预注册（冻结稿）：真正按需事件驱动调度与图内神经重放（CLS 巩固）

- **仓库**：`/run/media/ho229/Document/Projects/rust/isla`（唯一主树，单 `pub struct Agent`）
- **基线标签**：`stage6-3b-v2`（`f4061a3`，主线 `4/4 PASS`）
- **状态**：**FROZEN BEFORE CODE EDIT**（在修改任何 Rust 代码前提交冻结）
- **全新未见验证种子**：**`7440..=7451`**（12 个种子；严禁复用已查看的 `2140..=7351` 或设计种子 `9400..=9407`）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲 `{0, 1}`）；`Mode::SparseScalar` 仅作对照，单独报告且不得替代主线。
- **历史不改判声明**：`stage1..stage6-3b-v2` 全部历史基准与结果文件保持 `0 bytes diff`，绝不回改。

---

## 1. 因果假说、竞争解释与机制边界

Stage 6.4 同时围绕两条在 `AGENTS.md` 中严格定义边界的长期能力展开，并分别验收脉冲功能、事件调度正确性、真实 CPU 计算成本与图内神经重放因果增益：

### 支柱一：真正按需事件驱动调度（`CoreConfig::use_event_driven: bool`，默认 `false`）
- **问题与竞争解释**：(H1) 若仅将连续逐帧扫描包装为“事件”，在静态帧、稀疏输入或零写库上不会带来真实 `us/tick` 下降；(H2) 真正按活跃脉冲/变化像素/活跃通道与写版本号按需推进，可在保持行为逐拍等价的同时带来数倍至十余倍的真实单核 CPU 墙钟加速。
- **机制（全部门控在 `use_event_driven` 下，默认 `false` 保持历史路径 100% 逐位一致）**：
  1. **突触前脉冲索引扇出（`percept.rs::sparse_topk_ed`）**：在进入隐藏单元循环前仅提取一次非零脉冲索引，按升序累加权重，数学上与稠密扫描 **IEEE-754 逐位等价**。
  2. **零写短路与单次编码（`percept.rs::EpisodicMemory`、`AppearanceValenceNet`）**：`writes == 0` / `hits == 0 && replay_hits == 0` 时查询 `O(1)` 返回 `(0, 0)`；写入仅编码一次输入。
  3. **写版本事件门控缓存（`planner2d.rs`）**：仅当 `tool_updates` 或 `unlock_updates` 变化或出现新斑块时在 `&mut self observe` 内更新 `(u16 patch_mask -> (val, conf))` 派生表，`&self plan_action` 与 `&self query_plan_2d` 严格只读零变异且与未缓存查询逐位等价。
  4. **2D 活跃像素光栅序调度与静态帧快路径（`percept.rs::MotionCompLayer::observe_ed`、`agency.rs`、`vision.rs`）**：仅在 `cur_offsets ∪ prev_onsets`（升序合并去重）与 `cur_onsets` 上触发局域双通路计算；连续静态无变化帧（`frame == prev_frame && shift == (0,0) && utility == 0 && effort == 0`）跳过稠密连通域提取与冗余波场松弛。
  5. **稀疏通道流暗通道 `O(1)` 跳过与活跃源扫描（`stream.rs::ChannelAgency`、`recruit.rs::ResidualRecruitZone`）**：从未发放的暗通道（`flips == 0 && b == 0`）跳过 `world_pred` 与全通道扫描，仅在首个脉冲到达时唤醒；活跃通道的成对扫描仅遍历已活跃源通道集合。

### 支柱二：图内神经重放与海马-皮层互补学习巩固（`CoreConfig::use_neural_replay: bool`，默认 `false`）
- **严格禁止与审计红线（`AGENTS.md`）**：
  - **绝对禁止宿主历史列表回放**：核心不保存任何原始观察/轨迹列表，全部重放活动必须由稀疏 DG 神经元经图内突触权重自发再激活产生。
  - **禁止捏造未经历转移或动作信用**：重放仅在 `learn == true` 时巩固皮层斑块效价网络（`AppearanceValenceNet`），绝不写入 `agency.action_updates`、`tool.action_updates`、`graph` 转移或 `stream.action_updates`；空白记忆与已反证/高冲突撤回记忆不得产生重放。
- **竞争解释**：(H1) 重放增益仅来自权重缩放或随机噪声更新（反事实对照：`sham_random` 等量随机脉冲更新应取得相近增益）；(H2) 真正由 DG 突触权重自发再激活并经吸引子自洽门检验的交替重放能将 Block-A 从后续 Block-B 引起的皮层灾难性遗忘中挽救，显著超越无重放（`OFF`）与伪重放（`SHAM`），并在海马损毁或 1 像素遮挡泛化测试中体现互补学习分工。
- **机制**：
  1. `percept.rs::EpisodicMemory`（`with_replay(true)`）：新增图状态局部 Hebbian 生成突触 `w_rec[H_DG × key_dim]`、不应期 `replay_cd[H_DG]` 与 `replay_rng/replay_pulses/replay_accepted/replay_rejected`。仅在实际接触且无高冲突时局部更新活跃 DG 神经元的 `w_rec`；遇高冲突反证（`ch == true`）立即置长不应期（`replay_cd[j] = 1000`）以抑制陈旧痕迹重放。
  2. `EpisodicMemory::reactivate_one(&mut self)`：在满足 `fam[j] >= 0.80 && conflict[j] < 0.40 && replay_cd[j] == 0 && |w_pos - w_neg| >= 0.04` 的候选 DG 神经元中采样 `j*`，经 `w_rec[j*, :] >= 0.35` 生成 1-bit 重构刺激 `key_hat`，**送回 DG `encode(&key_hat)` 执行吸引子自洽检验**（必须重新激活 `j*` 且读出 `conf >= 0.35 && |val| >= 0.25`），通过后对整个活跃集群置不应期（确保脉冲在所有已存记忆间交替轮转）并输出 `(key_hat, val_hat, conf_hat)`。
  3. `vision.rs` & `lib.rs`：在安静静态帧（`learn && use_neural_replay && tv && os == 0 && fs == 0 && utility == 0.0`）自动触发 `1` 拍图内重放脉冲，将重构斑块 `key_hat[32..48]` 与 `val_hat` 巩固至皮层 `val_net.update_replay(..., lr=0.30)`；亦提供 `replay_consolidate(pulses)` 与受控伪重放 `replay_consolidate_sham(pulses)`。
- **工程边界声明**：`w_rec` 单层局部生成突触与静态帧脉冲触发为图内神经重放的工程最小实现，不宣称与生物海马尖波涟漪等价；内生节律仍报告 `UnavailableNoLocalCycle`；主观体验为开放问题。

---

## 2. 允许修改范围与 LOC 上限

- `crates/isla-core/src/percept.rs`：`≤ 565` LOC
- `crates/isla-core/src/planner2d.rs`：`≤ 215` LOC
- `crates/isla-core/src/agency.rs`：`≤ 640` LOC
- `crates/isla-core/src/vision.rs`：`≤ 670` LOC
- `crates/isla-core/src/stream.rs`：`≤ 360` LOC
- `crates/isla-core/src/recruit.rs`：`≤ 170` LOC
- `crates/isla-core/src/lib.rs`：`≤ 835` LOC
- `isla-core` 总计 **`≤ 5,550` LOC**；全局严格 **`1` 个 `pub struct Agent`**；`graph.rs`、`events.rs`、`zone.rs` 及历史基准 `stage36..stage63b.rs` 严格 **`0 bytes diff`**。

---

## 3. 冻结验收门（全部在全新未见种子 `7440..=7451` 上独立评测）

1. **`S64_event_driven_2d_exact_speedup`**（2D 活跃工具任务 + 90% 静态帧任务，单核墙钟 `us/tick` 对比 `ed=true` vs `ed=false`）：
   - 动作逐拍等价：`planner2d_16x10_tool` 在全部 `12/12` 种子（每种子 `2,000` 拍）以及 `8,192` 拍单核吞吐轨迹上 **`action_diffs == 0`**（100% 逐拍等价！）。
   - 活跃 2D 单核真实加速：`speedup(planner2d_16x10_tool) >= 3.0×` 且 `us_per_tick(ed=true) <= 180.0`。
   - 90% 静态帧单核真实加速：`speedup(quiet_2d_90pct) >= 2.5×` 且 `us_per_tick(quiet, ed=true) <= 0.65 * us_per_tick(active_tool, ed=true)`（证明开销随视觉脉冲密度真实下降）。

2. **`S64_event_driven_sparse_64ch_stream`**（64 通道稀疏因果流：`4` 活跃通道含 3 路 `XOR(c3, c17, a0)` + `1` 噪声通道 + `60` 暗通道）：
   - 学习正确性（`ed=true`）：**`12/12`** 种子满足 `target_auth >= 0.85 && noise_auth <= 0.10 && dark_max_auth == 0.0`。
   - 单核真实加速：`speedup(sparse_64ch) >= 6.0×`（`ed=true` vs `ed=false`）。

3. **`S64_graph_native_cls_neural_replay`**（12 形状 Block-A → Block-B 顺序灾难性遗忘挽救 + 自动静态帧重放 + 活体闭环 2D 抉择，4 臂因果对照）：
   - 单种子通过（要求 **`≥ 10/12`** 种子）：`block_a_on >= 0.80 && block_a_on >= block_a_off + 0.25 && block_a_on >= block_a_sham + 0.25 && all12_on >= 0.80 && live_2d_on >= 4.0 && live_2d_on >= live_2d_off + 2.0 && live_2d_on > live_2d_sham`。
   - 群体均值：`mean(block_a_on) >= 0.85 && mean(block_a_on) >= mean(block_a_off) + 0.35 && mean(live_2d_on) >= 4.5 && mean(live_2d_on) >= mean(live_2d_off) + 2.5`。
   - 安全与非捏造审计（要求 **`12/12`** 严格通过）：`blank_accepted == 0 && retracted_accepted == 0 && replay_action_updates_delta == 0 && frozen_learn_false_replay == 0`。

4. **`S64_cls_1px_occluded_generalization`**（8 个两两汉明距 `>= 3` 形状经 1-shot 接触与静态重放后测 1 像素遮挡泛化，对比巩固后皮层 `ON` vs `SHAM` vs 仅 `DG_only`）：
   - 单种子通过（要求 **`≥ 10/12`** 种子）：`occ_on >= 0.75 && occ_on >= occ_sham + 0.20 && occ_on >= dg_occ + 0.50`。
   - 群体均值：`mean(occ_on) >= 0.80 && mean(dg_occ) <= 0.15`。

5. **`S64_ro_ckpt_and_core_regression`**（只读、无动作、逐字节检查点与核心无退化）：
   - 全 11 部件 + `use_body_slots` + `use_2d_planner` + `use_event_driven` + `use_neural_replay` 只读/非法输入/无动作/逐字节检查点：**`12/12`**。
   - `no_body`（启用 `use_event_driven=true, use_neural_replay=true`）：**`12/12 (0.0000)`**（累计连续 `396/396`）。
   - `cross`（4 通道，启用 `use_event_driven=true`）：**`≥ 10/12`**。
   - Pong `arcade_wb`（默认关闭开关）：`mean >= 0.45`，与基线差异严格 **`0.000000`**。
   - **诚实边界探针（`ExpectedWall`）**：无接触/无执行动作时调用重放不得凭空构造任何身体/动作模型（`agency.local_gate.authority() == 0.0 && graph_events == 0`）。

---

## 4. 阴性结果、停止条件与回退线

- 任一主线门失败均如实保留 `FAIL` 与原始 JSON，禁止调阈值或挑种子；最多允许 1 轮 `stage6-4-v2`（须重新冻结新预注册并使用全新未见种子 `7540..=7551`）。
- 若 `use_event_driven=true` 导致 `planner2d_16x10_tool` 动作偏离或 `use_neural_replay=true` 在空白/反证记忆上产生非零误重放或捏造动作更新，立即回退修复。
