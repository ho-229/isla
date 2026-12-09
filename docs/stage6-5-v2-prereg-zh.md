# Stage 6.5 v2 预注册（冻结稿）：平滑 EMA 发放率稳态缩放消除重放阈值锯齿抖动

- **仓库**：`/run/media/ho229/Document/Projects/rust/isla`（唯一主树，单 `pub struct Agent`）
- **基线标签**：`stage6-5-v1`（`50c3c6b`，主线 `4/5 PASS`、对照 `4/5 PASS`，全部 `v1` 门与原始 JSON 原样保留，绝不改判）
- **状态**：**FROZEN BEFORE CODE EDIT**（在修改任何 Rust 代码前提交冻结）
- **全新未见验证种子**：**`7740..=7751`**（12 个种子；严禁复用已查看的 `2140..=7651` 或设计种子 `9300..=9507`）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲 `{0, 1}`）；`Mode::SparseScalar` 仅作对照，单独报告且不得替代主线。
- **零放宽承诺**：本轮相对 [stage6-5-prereg-zh.md](stage6-5-prereg-zh.md)（`c8817dd`）**所有 5 项冻结验收门及单种子/均值阈值 100% 保持完全不变**。

---

## 1. 因果定位与单一机理修复（仅改 `percept.rs::AppearanceValenceNet`）

`stage6-5-v1` 在 `7640..=7651` 上已验证主线 `4/5 PASS`（`continual16=11/12`, `live_corrupt_rev=11/12 [corrupt=1.000, rev=1.000, keep=1.000]`, `ablation=12/12 + 12/12`, `ed_parity/ro/no_body=12/12`），唯一未过的 `S65_plastic_cortex_occlusion_and_noise`（`9/12`）在 `12/12` 种子上均已通过 `1occ >= 0.85`（均值 `0.936`）、`1occ > frz`、`salt >= 0.85`、`2occ >= 0.72`，但 `7642/7643` 因**逐拍阶跃式稳态阈值 `theta += eta_th * (fired - 0.125)` 在随机序 DG 重放期间对平衡发放单元引入锯齿抖动**，把满/遮挡细胞集群 Jaccard 压低至 `~0.71`（`7642/7643` 仅差 `0.005–0.023` 未达 `+0.12`）。

### 单一机理改动（纯局部发放率稳态缩放，零反向传播）
- 在 `AppearanceValenceNet` 中新增显式图状态 `rate: Vec<f32>`（启用 `use_plastic_cortex` 时初始化为目标平衡发放率 `target_rate = VAL_K / VAL_HIDDEN = 0.125`）。
- 每次有效学习更新（清醒 `a = 0.04`，重放 `a = 0.024`）执行平滑 EMA 发放率追踪与过活跃阈值缩放：
  - `rate[j] = (1.0 - a) * rate[j] + a * fired[j]`
  - `theta[j] = (2.0 * (rate[j] - target_rate)).clamp(0.0, 0.45)`
- **因果预测**：
  - 对平衡发放的已巩固原型（`rate[j] <= 0.125`），`theta[j]` 平滑趋近 `0.0`，彻底消除随机重放顺序带来的边界抖动，使 1px 遮挡集群稳定度 `jac1` 跃升至 `~0.79`（大幅超过 `frz + 0.12`）并进一步推高 `1occ`；
  - 对过度活跃的枢纽单元（`rate[j] > 0.125`），平滑抬升 `theta[j]`，完整保留反转附带保持（`rev_keep >> NO_HOMEO`）与细胞集群多样性优势；
  - 零接触/`learn=false`/`utility==0` 严格保持 `rate`、`theta`、`w_in` 零变异。

---

## 2. 允许修改范围与全部冻结验收门

- 仅修改 `crates/isla-core/src/percept.rs`（平滑 EMA 稳态缩放）与 `crates/isla-bench/src/stage65.rs`（更新种子至 `7740..=7751` 及 `prereg_commit`）；`isla-core` 其余 11 个文件及 `stage1..stage64.rs` 严格 **`0 bytes diff`**，`isla-core` 总计 **`≤ 5,650` LOC**。
- 5 项冻结验收门与阈值 **100% 沿用 `stage6-5-v1`（`c8817dd`）原文**，绝不放宽：
  1. `S65_plastic_cortex_occlusion_and_noise`
  2. `S65_continual_3block_new_repr_and_retention`
  3. `S65_live_2d_corrupted_foraging_and_reversal`
  4. `S65_plasticity_ablation_necessity`
  5. `S65_ed_parity_ro_ckpt_and_core_regression` + `ExpectedWall` 探针 `S65_plastic_zero_contact_and_actionless_wall`。

---

## 3. 停止条件

- 本轮为 Stage 6.5 预注册允许的最终一轮（`v2`），无论成败均如实记录原始 JSON 与全部主线/对照结果并封存标签 `stage6-5-v2`，绝不再调阈值或追加轮次。
