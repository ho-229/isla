# Stage 6.3b v2 预注册（冻结稿）：多诱饵反转失败消除表（`failed_patches`）

- **基线标签**：`stage6-3b-v1`（`87267e0`，主线 `3/4 PASS`，`S63b_unconfounded_key_door_and_chain3 FAIL` 原样保留不改判）
- **状态**：**FROZEN BEFORE CODE EDIT**（先冻结提交，后改 Rust）
- **全新未见验证种子**：**`7340..=7351`**（12 个种子；严禁复用 `2140..=7251` 或 `9300..=9307`）
- **主验收线**：`Mode::SpikingBinary`；`Mode::SparseScalar` 仅作对照参考。

---

## 1. 单点机制修复（仅改 `crates/isla-core/src/planner2d.rs`）

- **因果根因**（见 [stage6-3b-results-zh.md](stage6-3b-results-zh.md)）：`stage6-3b-v1` 中 `2room3k` 有 2 个诱饵（`kh`, `kl`）与 1 个真键（`kv`），反转后单槽 `last_failed_patch: Option<[u8; PATCH_DIM]>` 在 `kv ↔ kl` 之间互相覆盖形成 2-键往复乒乓，导致 `7249/7251` 在反转后始终未尝试第 3 个键 `kh`（`rev=0/12`）。
- **最小修复**：将 `last_failed_patch: Option<[u8; PATCH_DIM]>` 升级为有界 FIFO 失败集合 `failed_patches: Vec<[u8; PATCH_DIM]>`（上限 `8`，任一使能器成功开门 `dist_off >= 1` 时清空；重复失败移至队尾）。候选排序惩罚为 `rpen = 0.45 + 0.05 * pos`（未失败斑块为 `0.0`），确保多诱饵反转严格按顺序遍历每个未试候选而无 2-键循环。
- **范围与 LOC 约束**：
  - 仅允许修改 `crates/isla-core/src/planner2d.rs`（`≤ 195` LOC），其余全部 `isla-core` 文件（含 `agency.rs`、`lib.rs`、`graph.rs`、`events.rs`、`percept.rs`、`stream.rs`、`vision.rs`、`zone.rs`、`recruit.rs`）严格 **`0 bytes diff`**；
  - `isla-core` 总计 `≤ 5,240` LOC；单 `pub struct Agent`；
  - 所有历史结果文件与 `stage36..stage63.rs` 保持 `0 bytes diff`；仅更新 `stage63b.rs` 中的验证种子至 `7340..=7351` 与 `prereg_version`/`prereg_commit` 标签。

---

## 2. 冻结验收门（与 `stage6-3b-v1` 完全一致，**零阈值放宽**）

1. `S63b_multislot_body_ABCA`：`grid >= 10/12`（`g3=3, b3=3, all 4 >= 15, a2_e250 >= 8, a2_e250 >= nbe + 5`）&& `mean(a2_e250) >= 10.0` && `>= mean(nbe) + 8.0` && `>= mean(be) + 4.0` && `no_body_bs == 12/12 (0.0000, 0 slots)`。
2. `S63b_unconfounded_key_door_and_chain3`：`2room3k >= 10/12`（`s1 >= 10, cl >= 10, rev >= 9, s1 >= np + 4`）&& `chain3 >= 9/12`（`>= 9, > np`, `mean >= 9.0, >= np + 5.0`）&& 无回退 `tool >= 9/12`、`swamp >= 10/12`、`lwall >= 9/12`。
3. `S63b_3ctx_dg_abca_retention`：`dg3 == 12/12`（`>= 0.90, rej >= 4, >= nodg + 0.30`）&& `stream3 >= 11/12`（`>= 0.85, ret >= 3, nmx <= 0.10`）。
4. `S63b_ro_ckpt_and_core_regression`：`ro == 12/12` && `no_body == 12/12 (0.0000)` && `cross >= 10/12` && `arcade_wb >= 0.45` 且 `diff == 0.000000`。

## 3. 停止条件

- 本轮为 Stage 6.3b 的最终一次确认轮次（无论通过与否均如实封板，不再重跑 6.3b，随即转入 Stage 6.4）。
