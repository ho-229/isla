# Stage 5.0 v2 预注册方案（已冻结）：唯一一轮定点收口（E/I 平衡 DG 分离 + 1-shot 实际代价记忆 + 交错平衡探测）

- 日期：2026-12-08
- 状态：**已冻结**（先冻结提交，后改 Rust 代码；按 Stage 5.0 止损线本轮为**唯一一轮 `v2`**，无论结果均如实封板打 `stage5-0-v2`，不刷 `v3`）
- 回退基线：commit `3ae66f6`（tag `stage5-0-v1`，`5740..=5751`，主线 `SpikingBinary 3/6 PASS` / 参照 `SparseScalar 4/6 PASS`，保持不动）
- **全新未见确认种子**：**`5840..=5851`**（12 颗；`2140..=5751` 均已查看，禁止复用；数学预检仅使用独立设计种子 `9000..=9023`）
- 主线与参照：`Mode::SpikingBinary` 为唯一主线验收口径；`Mode::SparseScalar` 仅作同种子对照单独报告。
- 阈值纪律：**全部 6 项确认门阈值与 Stage 5.0 v1（`c8002c9`）完全一致，零放宽、零挑种子。**

---

## 1. 基于 `stage5-0-v1` 因果诊断的 3 处定点修改

1. **`EpisodicMemory::encode` 改为 E/I 平衡颗粒细胞窗口（[percept.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/percept.rs)）**：
   - *因果诊断*：线性 ON 点积 `sum_{x_i=1} w_{j,i}` 无法分离真子集 `V={0,4}` 与超集 `L3={0,1,4}`（空房间下 `DG` 平均共享 `2.42/8` 神经元，`val_net` 共享 `5–6/8`），写入 `L3=-0.85` 直接把仅 1-shot `+0.30` 的 `V` 拉负（`9000..=9023` 设计种子仅 `2/24` 能反转），同时造成 `conflict` 跨房间 `fam` 串扰（`s=5751` 比值 `0.5011`）。
   - *修改*：仅为 `EpisodicMemory::encode` 增加 `ei_balanced = true` 路径：非空输入时按兴奋/抑制净平衡驱动 `drive_j = 1.0 - (acc_j * inv).abs()` 选 `top-k`（全 `0` 仍保持严格暗静默；`SparseScalar` 仍用 `sigmoid(drive_j) ≈ 0.73`）。**零**额外权重、**零**额外内存、**零**哈希表。`AppearanceValenceNet`、`agency.rs`、`stream.rs`、`zone.rs` 的 `sparse_topk` 保持原线性语义不变。
   - *设计种子预检（`9000..=9023`）*：`|V∩L3|: 2.42 → 0.08 (max 1)`，`|H∩L3|: 2.71 → 0.21`，`T4` 新奇度 `0.0627 → 0.0013 (24/24 < 0.25, max 0.012)`。
   - *诚实权衡声明*：E/I 平衡窗口显著提升离散经历的正交分离度，但对 1-bit 键抖动高度敏感（任何单比特变化都会映射到新集合）；平滑外形泛化由保持线性的 `AppearanceValenceNet` 承担。
2. **`track_val` 语义回退权重与 `cell_effort` 实际代价步长（[vision.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/vision.rs)）**：
   - `track_val` 中默认 `sw` 系数由 `0.30 → 0.15`（`mem_distrust` 时仍将 `ew` 降权至 `0.20×`），避免已被 `L3` 线性串扰拖负的 `val_net` 压过精确命中的 `epi_mem` 正幅值（`9000..=9023` 反转 `2/24 → 24/24`）。
   - `cell_effort` 更新由 `0.40/0.60 → 0.25/0.75`、每拍衰减由 `0.9992 → 0.9996`（`effort` 为精确已实现的物理步代价，单次踩 `0.30` 泥潭记 `0.225` 即可触发价值波避让，不再被迫把 5 行泥潭每行踩两遍，同时仍保留慢遗忘以适应地形变化）。
3. **`oneshot` 记忆权限探测改为交错平衡暴露（[stage50.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage50.rs)）**：
   - 将 `eval_os` 探测段由 `(round+r)%2` 整块同符号连发（且全部固定于 `(3,5)` 左侧）改为与 `conflict` 一致的交错平衡 `3` 轮 `(H(3,5,uh), V(11,5,uv))`（共 `24` 次），确保探测真正向 `epi_mem` vs `val_net` 提供可分辨反事实证据；同时将 `SEEDS` 切换至全新未见 **`5840..=5851`**。
   - *不改动 `arcade` 路径与 `0.45` 阈值*：`arcade_wb` 不读写 `epi_mem` 与 `wm_zone`，`v1` 的 `0.4357`（`SparseScalar 0.4828`）按原门在新种子 `5840..=5851` 上复验。

---

## 2. 修改边界与行数上限

- 仅允许修改 `isla-core` 中的 **`percept.rs`（`469 → ≤ 478` 行）** 与 **`vision.rs`（`591 → ≤ 595` 行）**。
- **零字节改动**：`graph.rs (897)`、`events.rs (223)`、`agency.rs (523)`、`stream.rs (267)`、`zone.rs (715)`、`lib.rs (647)`。
- `isla-core` 总行数 `≤ 4,345` 行；全仓仅 **1 个 `pub struct Agent`**。
- 新增/扩展 `percept.rs` 单测，验证 E/I 平衡 DG 在双模式下均能将子集 `V` 与超集 `L3` 有效分离且保持 `0` 输入暗静默。

---

## 3. 验收门（与 `c8002c9` 完全一致，全新种子 `5840..=5851`）

1. `S50_conjunctive_xor_eq`：`≥ 11/12`，`null 12/12`，`single_abl 12/12`
2. `S50_vanished_cue_wm`：`≥ 11/12`，`reconnect_iso 12/12`，`mean(full) ≥ mean(no_wm) + 0.50`
3. `S50_cleanup_mem`：`oneshot ≥ 11/12` 且 `conflict ≥ 11/12`
4. `S50_cleanup_cost_rev`：`effort ≥ 11/12` 且 `rev_vcost ≥ 11/12`
5. `S50_ro_ckpt`：`12/12`
6. `S50_core_regression`：`no_body 12/12 (0.0000)`、`cross ≥ 10/12`、`arcade_wb ≥ 0.45`
7. 下一代诊断墙探针：`S50_xor3_wall_probe`、`S50_long_blank_wm_probe`（继续诚实报告 `ExpectedWall`）

---

## 4. 停止条件与回退线

- 本轮为 Stage 5.0 唯一 `v2`；无论 `6/6` 或部分 `FAIL` 均如实封板提交并打 tag **`stage5-0-v2`**，随后直接进入第 2 步（**Stage 5.1：墙 2 身体/工具双向解耦**，新种子 `5940..=5951`）。
- 完整回退线：`git reset --hard stage5-0-v1`（commit `3ae66f6`）。
