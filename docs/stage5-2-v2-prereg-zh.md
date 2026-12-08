# Stage 5.2 v2 预注册方案（已冻结）：唯一一轮收口（发育门控工具反向反馈 + Phase 1 外缘死锁重生）

- 日期：2026-12-08
- 状态：**已冻结**（先冻结提交，后改 Rust 代码；本轮为 Stage 5.2 **唯一一轮 `v2`**，无论结果均如实封板打 `stage5-2-v2`）
- 回退基线：commit `fe8986b`（tag `stage5-2-v1`，`6140..=6151`，主线 `3/5 PASS` / 参照 `4/5 PASS`，保持不动）
- **全新未见确认种子**：**`6240..=6251`**（12 颗；`2140..=6151` 均已查看，禁止复用）
- 阈值纪律：**全部 5 项确认门阈值与 `stage5-2-v1`（`a390891`）完全一致，零放宽、零挑种子。**

---

## 1. 两处极简因果修改

1. **工具→身体反向反馈发育门控（[lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs)，+0 行）**：
   - 诊断证据：`WallBottom`（`s=6140/6145/6149`）全程 `tool_g = 0.000`（无推挤工具），但未成熟 `detached_mask` 在 `y=7` 球拍带误触发 `1,414–2,019` 次。
   - 修改：`let ext_m = (self.config.use_tool_zone && self.tool.gate.wins >= 2).then_some(self.tool.detached_mask());`
   - 语义：遵循发育门控原则，仅当工具通路在**至少 2 次相隔的已分离推挤经历**中胜出后，才取得向 `ReafferenceField` 发送前缘抑制与 `ray_open` 障碍反馈的权限；无推挤经历的环境（如 Pong 4 球场）保持严格零干扰。
2. **Phase 1 同口径推箱子外缘死锁重生（[stage52.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage52.rs)）**：
   - 诊断证据：`s=6141/6143/6147` 全部把 1×1 箱子推进了物理上不可拉回的外边界（`(8,9) / (14,0) / (15,3)`），而 Phase 2 原本就有 `no_push >= 80` 外缘重生。
   - 修改：在 `run_tool_one` Phase 1 中对 **`bidir` 与 `oneway` 同口径** 加入外缘死锁重生（`bx == 0 || bx == W-1 || by == 0 || by == H-1` 且连续 `120` 拍未移动时重生至开阔内区）；切换 `SEEDS` 至 **`6240..=6251`**。
3. **零字节改动**：`graph.rs / events.rs / percept.rs / vision.rs / zone.rs / agency.rs / stream.rs`（`isla-core = 4,487` 行不变，仅 **1 个 `pub struct Agent`**）。

---

## 2. 停止条件与回退线

- 无论 `5/5` 或部分 `FAIL` 均如实封板打 tag **`stage5-2-v2`**（不刷 `v3`），随后直接进入第 2 步 **Stage 5.3（新种子 `6340..=6351`）**。
- 回退线：`git reset --hard stage5-2-v1`（commit `fe8986b`）。
