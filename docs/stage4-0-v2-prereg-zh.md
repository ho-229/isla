# Stage 4.0 v2 预注册方案（已冻结）：`S40_indirect_tool_2d` 定点修复（匿名遇阻换目标 + 钉死主动高分歧轴查证）

- 日期：2026-12-08
- 状态：**已冻结**（先冻结提交，后改代码；Stage 4.0 唯一允许的 `v2` 修复轮，跑完无论结果如实封板，立即进入 Stage 4.1 `EpisodicMemory` 闭环与多目标冲突）
- 回退基线：commit `05ce48c`（tag `stage4-0-v1`，`5340..=5351`，`4/5 PASS` 保持不动，失败门 `S40_indirect_tool_2d` 永不改判）
- **全新未见确认种子**：**`5440..=5451`**（12 颗；`2140..=5351` 均已查看，禁止复用）
- **全部 5 项确认门阈值与 `S40_conjunctive_probe` 诊断探针与 v1 逐字一致**，零放宽、零 oracle 坐标。

---

## 基于 v1 逐种子证据与 `agency.rs` 源码核查的仅 3 项定点改动

1. **匿名探索遇阻 3 拍换目标（[stage40.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage40.rs)）**：
   - *v1 因果证据*：`agency.rs:377,399` 中对 `1×1` 孤立墙柱 `W1/W2` `ray_open == true`；v1 探索器按 `t / 24` 固定顶墙连撞 ~18 拍无位移，连续执行 `self_local.update(aoh, STAY, 0.018)` 并推高 `stale_peak`，造成 `s=5340, 5350` 末态 `body_auth = 0.00` 及 `sp == None` 期间推箱误清 `belief[B]`（`s=5341, 5342, 5349`）。
   - *改动*：仅依据在线 `sp == last_sp`（零 oracle）累计 `blocked_streak`，当 `blocked_streak >= 3` 时递增 `focus_epoch` 切换至下一个匿名 `1×1` 亮像素（仍会对 `W1`、`W2` 反复试推 3 拍验证零误报，不再原地顶墙 20 拍）。
2. **`Phase 3` 钉死查证改用只读高分歧推挤轴（[stage40.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage40.rs)）**：
   - *v1 因果证据*：`v1` 中 `nail` 失败的 6/6 颗种子全部满足 `|nail_pre - nail_post| < 1e-6`（完全零更新），因代码硬按 `CARD4[0] = (0, -1)` 试推未训练的南北轴（`ps = 0.00 == H_world` 等预测零优势），或 Phase 2 刚重生后 160 拍未重新碰箱（`5344..5347` `nail_pre < 0.70`）。
   - *改动*：钉死前重获窗口放宽至 `320` 拍（一旦 `tool_auth_at(B) >= 0.70 && gate.authority() >= 0.70` 立即退出）；钉死后按 `tr.query_push(a)[d_cls]` 从高到低选择后方空闲的推挤轴（严格只读主动分歧查证：优先检验 `H_tool` 与 `H_world(STAY)` 分歧最大的轴）；若原地被钉死阻挡达 `8` 拍则暂移 1 步空位保持 `body_auth` 在线后再回推。
3. **`ContactToolTracker` 正向推挤学习率 `0.22 → 0.35`（[stream.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/stream.rs)，1 处常量）**：
   - 保持首推严格 `ps = 0.00`（`adv = 0`，零先验加分）、保持反向钉死/失败学习率 `0.06` 不变（保障 CUSUM 快速撤回）、保持 `Wall W / Ball C / null_tool` 零接触正向更新；仅加快四方向互不相交接触网络在稀疏接触下的收敛速度（`s=5345/46/47`）。
   - 同时仅当 `self_pos.is_some()` 时因 `curr[i] == 0 && p_from != Some(i)` 清除 `belief[i]`（若直接身体暂不可见 `self_pos.is_none()`，无法分辨是否由自身推走）。

---

## 工程边界与停止条件

- `graph.rs / zone.rs / events.rs / vision.rs / agency.rs / percept.rs / lib.rs` **0 字节改动**（`stream.rs` 保持 `≤ 280` 行，`isla-core ≤ 4,085` 行，仅 1 个 `pub struct Agent`）。
- 全部 5 项门 + 1 项 `S40_conjunctive_probe` 阈值与 v1 严格一致；**跑完即封板打 tag `stage4-0-v2`**，随后进入 Stage 4.1（全新种子 `5540..=5551`）。
