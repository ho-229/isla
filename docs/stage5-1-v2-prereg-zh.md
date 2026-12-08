# Stage 5.1 v2 预注册方案（已冻结）：零核心改动修复 `run_ident` 重锚时序并在 `6040..=6051` 复验全部 5 门

- 日期：2026-12-08
- 状态：**已冻结**（先冻结提交，后改 `stage51.rs`；本轮为 Stage 5.1 **唯一一轮 `v2`**，无论结果均如实封板打 `stage5-1-v2`）
- 回退基线：commit `7d45747`（tag `stage5-1-v1`，`5940..=5951`，`4/5 PASS` 双模式，保持不动）
- **全新未见确认种子**：**`6040..=6051`**（12 颗；`2140..=5951` 均已查看，禁止复用）
- 主线与参照：`Mode::SpikingBinary` 为唯一主线验收口径；`Mode::SparseScalar` 仅作同种子对照单独报告。
- 阈值纪律：**全部 5 项确认门阈值与 `stage5-1-v1`（`e20f76e`）完全一致，零放宽、零挑种子。**

---

## 1. 修改范围（`isla-core` **0 字节改动**！）

仅修改 [stage51.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage51.rs)：
1. 将 `SEEDS` 切换为全新未见 **`6040..=6051`**，更新 `prereg_version`/`prereg_commit`。
2. 修复 `run_ident` 中 `reconnect()` 后的 `ReafferenceField` 2 拍重锚时序：
   - **(a) `weld_2x1`**：拉长同向连续平移段（`t % 16 < 8`），使无脱离门对照 `naive` 有机会观察连续刚性推进。
   - **(b) `birth_touch`**：`push_only` 保持零撤离纯右推；`post_detach` 起始贴合 `(3,5),(4,5)`，先推 2 拍完成重锚再执行 `Left, Left` 撤离脱离（`B` 留原地），随后折返右推 `8` 拍 × `6` 回合，并**严格在最终箱子坐标 `(bx, 5)` 上读取 `tool_auth_at`**。
   - **(c) `weld_shift`（`Tool → Body` 逆向切换）**：起始 `(3,5)` 与箱子 `(5,5)` 留空隙，先执行轮换锚定 2 步完成 `ReafferenceField` 重锚并标记 `detached[(5,5)] = 1`，再右推至 `tool_auth_at(tbx, tby) >= 0.80`，随后胶合焊接并执行 `Left / Up / Down` 撤离/侧移序列检验二阶 CUSUM 撤回。
   - **(d) `chain_push_wall_probe`**：起始 `(1,5)`、`B=(5,5)`、`C=(6,5)`，让 `A` 先自由移动 3 步完成重锚与 `detached` 标记后再推 `B C` 双箱列车。
3. **`crates/isla-core/` 全部 8 个文件 0 字节改动**（`4,409` 行，1 个 `pub struct Agent`）。

---

## 2. 验收门（与 `e20f76e` 完全一致，`6040..=6051`）

1. `S51_indirect_tool_2d_bidir`：双向 `≥ 11/12`、`null 12/12 (≤0.10)`、`hijack_bidir < hijack_oneway`（或 `≤ 0.01`）
2. `S51_body_vs_tool_ident`：`weld_2x1 12/12`、`birth push_only 12/12`、`birth post_detach ≥ 11/12`、`weld_shift ≥ 11/12`
3. `S51_multi_zone_coexist`：`≥ 11/12`（`vanished_4r ≥ 0.85, mid_switch ≥ 0.85`）且 `tool_fp ≤ 0.10 (12/12)`
4. `S51_ro_ckpt`：`12/12`
5. `S51_core_regression`：`no_body 12/12 (0.0000)`、`cross ≥ 10/12`、`arcade_wb ≥ 0.45`
6. `S51_chain_push_wall_probe`：诊断探针（`ExpectedWall`）

---

## 3. 停止条件与回退线

- 无论结果如何均如实封板提交并打 tag **`stage5-1-v2`**（不刷 `v3`）。
- 完整回退线：`git reset --hard stage5-1-v1`（commit `7d45747`）。
