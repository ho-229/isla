# Stage 6.4 v2 预注册（冻结稿）：仅修复基准脚手架方差与口径（`isla-core` 零字节改动）

- **仓库**：`/run/media/ho229/Document/Projects/rust/isla`（唯一主树，单 `pub struct Agent`）
- **基线标签**：`stage6-4-v1`（`d47fbfa`，主线 `2/5 PASS`、对照 `1/5 PASS`，全部 `v1` 失败门与原始 JSON 原样保留，绝不改判）
- **状态**：**FROZEN BEFORE CODE EDIT**（在修改任何 Rust 代码前提交冻结）
- **全新未见验证种子**：**`7540..=7551`**（12 个种子；严禁复用已查看的 `2140..=7451` 或设计种子 `9300..=9407`）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲 `{0, 1}`）；`Mode::SparseScalar` 仅作对照，单独报告且不得替代主线。
- **核心引擎零改动承诺**：**`crates/isla-core/` 全部文件严格 `0 bytes diff`**（完全沿用 `stage6-4-v1` 的 `5,373` LOC 引擎与全部 `use_event_driven` / `use_neural_replay` 机制）；`stage36..stage63b.rs` 及所有历史文档/JSON 严格 `0 bytes diff`。本轮仅修改 `crates/isla-bench/src/stage64.rs` 修复 `v1` 暴露的 3 项基准脚手架评测缺陷。

---

## 1. 事后复盘（基于已封存 `stage6-4-v1`）与本轮基准修复项

`stage6-4-v1` 在 `7440..=7451` 上证明了 `isla-core` 两条新机制本身无故障（`2D parity=12/12` 且 `tp_diffs=0/8192`、`64ch 18.09×`、`CLS blkA=0.986 / live2D=+5.92 / audit=12/12`、`occ=0.875 vs dg_only=0.000`、`no_body=12/12 (0.0000)`、`ro=12/12`、`Pong diff=0.000000`），3 个未通过门均源自 `stage64.rs` 评测脚手架本身：

1. **`run_cross64` 误用随机游走干扰点（导致 `cross_ed=0/12`）**：
   - `v1` 在 `stage64.rs` 手写 `run_cross64` 时将干扰物写成了纯随机游走（`nu % 4`），而项目历代标准穿越基准（`stage36.rs::run_cross_rh`、`stage63b` 得 `12/12 [0.9664]`）为双匀速反弹穿越球（`16×10` 房间、双竖墙、`bd=(2,2,1,1)`、`bc=(12,7,-1,0)`、`rot = seed % 2`、`2,048` 拍、`t >= 128`、20% 随机 + 80% 闭环动作）。
   - **修复**：`run_cross64` 精确采用与 `stage36.rs::run_cross_rh` 完全一致的双匀速穿越球场景并开启 `use_event_driven = true`（同时额外记录与 `ed = false` 的动作差异 `ed_action_diffs` 作为诊断字段）。
2. **`run_cls_replay` 的 `live_2d`（6 局）与 `run_occ_gen`（8 探针）小样本量化噪声**：
   - `v1` 中 `cls` 有 `11/12` 种子已过 `blkA/all12`，未过的 `7445/7449` 自身 `ON` 达 `blkA=1.000, live2D=+5/+6`，仅因 `live_2d` 只测 3 对（6 局）导致 `OFF/SHAM` 偶然掷出 `+4/+6`。
   - `v1` 中 `occ` 每形状只遮挡末尾 1 像素（共 8 探针、步长 `0.125`），导致 3 个种子（`7443/7445/7446`）虽达 `0.75–0.875` 仍因 `sham` 偶然中 `5–6/8` 差 `0.075` 未过 `+0.20` 差值。
   - **修复**：
     - `run_cls_replay` 将 `live_2d` 扩展为 Block-A 全部 **`3 × 3 = 9` 组 `(pos, neg)` 配对 × 左右互换 2 摆位 = `18` 局**，并按 `/ 3.0` 归算至与 `v1` 相同的 `[-6.0, +6.0]` 量纲，使二项方差降至 `1/3` 且**全部阈值保持零放宽**；
     - `run_occ_gen` 对 8 个形状（4 个 5 像素 + 4 个 6 像素，两两汉明距 `≥ 3`）遍历**全部 `44` 个单像素遮挡组合**（已验证 `44` 个遮挡斑块两两零碰撞、步长 `1/44 ≈ 0.023`、零人工挑点），**全部阈值保持零放宽**。
3. **`measure_single_core_speedups` 单种子 `tool` 冷启动方差（导致 `SparseScalar` 单种子 `7440` 为 `1.71×`）**：
   - **修复**：`sim_p2d_tool` 顺序连续评测 3 个全新未见种子（`7540..=7542`，每种子 `4,096` 拍，总计 **`12,288` 拍**），以总耗时 `/ 12,288` 计算单核平均 `us/tick`，并严格断言全部 `12,288` 拍 `tool_tp_diffs == 0`。`quiet_2d_90pct`（`7541`, `8,192` 拍）与 `sparse_64ch`（`7542`, `3,000` 拍）继续在并行任务结束后严格单核顺序测速。

---

## 2. 冻结验收门（`7540..=7551`，12 个全新未见种子；相对 `v1` **零放宽任何阈值**）

1. **`S64_event_driven_2d_exact_speedup`**：
   - `parity2d == 12/12`（每种子 `2,000` 拍 `action_diffs == 0`）且 `tool_tp_diffs == 0`（3 种子共 `12,288` 拍逐拍完全等价）；
   - `tool_speedup >= 3.0` 且 `tool_us_on <= 180.0`；
   - `quiet_speedup >= 2.5` 且 `quiet_us_on <= 0.65 * tool_us_on`。
2. **`S64_event_driven_sparse_64ch_stream`**：
   - `64ch == 12/12`（`target_auth >= 0.85 && noise_auth <= 0.10 && dark_max_auth == 0.0`）；
   - `stream64_speedup >= 6.0`。
3. **`S64_graph_native_cls_neural_replay`**：
   - 单种子通过 **`≥ 10/12`**（`block_a_on >= 0.80 && >= block_a_off + 0.25 && >= block_a_sham + 0.25 && all12_on >= 0.80 && live_2d_on >= 4.0 && >= live_2d_off + 2.0 && > live_2d_sham`，其中 `live_2d = net_18 / 3.0`）；
   - 群体均值：`mean(block_a_on) >= 0.85 && >= mean(block_a_off) + 0.35 && mean(live_2d_on) >= 4.5 && >= mean(live_2d_off) + 2.5`；
   - 安全与非捏造审计 **`12/12`**（`blank_accepted == 0 && retracted_accepted == 0 && replay_action_updates_delta == 0 && frozen_learn_false_replay == 0`）。
4. **`S64_cls_1px_occluded_generalization`**：
   - 单种子通过 **`≥ 10/12`**（遍历全部 `44` 单像素遮挡：`occ_on >= 0.75 && >= occ_sham + 0.20 && >= dg_occ + 0.50`）；
   - 群体均值：`mean(occ_on) >= 0.80 && mean(dg_occ) <= 0.15`。
5. **`S64_ro_ckpt_and_core_regression`**：
   - 全 11 部件 + Stage 6.4 全开关只读/非法输入/无动作/逐字节检查点：**`12/12`**；
   - `no_body_s64`（`use_event_driven=true, use_neural_replay=true, use_body_slots=true`）：**`12/12`**（`max_auth == 0.0 && replay_acc == 0`，若通过则连续累计达 **`408/408`**）；
   - `cross_ed`（标准匀速双穿越球 + `use_event_driven=true`）：**`≥ 10/12`**（`true_self_frac >= 0.85 && wrong_on_dist <= 0.08 && end_local_auth >= 0.70`）；
   - Pong `arcade_wb`（默认关闭开关）：`mean >= 0.45` 且与 `use_tool_zone=false` 差异严格 **`0.000000`**；
   - 诚实边界探针（`ExpectedWall`）：`S64_replay_zero_motor_fabrication_probe` 报告 `max_agency_auth == 0.0000 && max_graph_events == 0`。

---

## 3. 停止条件与封存纪律

- 本轮为 Stage 6.4 预注册允许的最终一轮（`v2`），无论成败均如实记录原始 JSON 与全部主线/对照结果并封存标签 `stage6-4-v2`，绝不再调阈值、绝不挑种子、绝不覆盖 `stage6-4-v1`。
- 工程边界不变：`w_rec` 局部突触重放与静态帧脉冲触发为工程最小实现，不宣称生物等价；内生节律仍报告 `UnavailableNoLocalCycle`；主观体验仍作开放问题。
