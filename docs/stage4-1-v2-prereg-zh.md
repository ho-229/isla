# Stage 4.1 v2 预注册方案（已冻结）：修正无动作 `reconnect()` 误衰减 `local_gate` 与 3 处测试构造 bug

- 日期：2026-12-08
- 状态：**已冻结**（先冻结提交，后改 Rust 代码；Stage 4.1 唯一允许的 `v2` 修复轮，跑完无论结果如实封板）
- 回退基线：commit `64b50e7`（tag `stage4-1-v1`，`5540..=5551`，`2/6 PASS` 保持不动，历史失败门永不改判）
- **全新未见确认种子**：**`5640..=5651`**（12 颗；`2140..=5551` 均已查看，禁止复用）
- **全部 6 项确认门阈值与 `S41_vanished_cue_probe` 诊断探针与 v1（`c420a70`）逐字一致**，零放宽。

---

## 基于已查看种子 `5540` 只读微诊断的仅 4 项定点改动

1. **`agency.rs:402` 无执行动作时不执行 `decay_absent`（[agency.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/agency.rs)，1 处条件 `&& prev_action.is_some()`）**：
   - *v1 因果证据*：`diag41` 逐拍追踪证明 `EpisodicMemory` 在 `conflict` 前 7 次接触中 **`7/7` 全胜（`w=7, l=0`）**，但每次 `reconnect()` 后的 `t=0` 首帧（`prev_action == None`）`belief_peak()` 尚未重锚，`agency.rs:402` 误扣 `decay_absent(0.92)`，连续直线回合（惯性 `ew=0` 等预测）下 `bauth` 一路跌至 `1.00→0.89→0.72→0.54→0.35→0.15→0.00`（`sf=false`），同时冻结了 `oneshot.mem_auth`、`conflict` 反转写入（`conf_pre == conf_post` 12/12）、`rev_verify.post_B`（仅 3 颗偶发保住 `bauth` 的种子已是 `0.94/1.00/1.00`，其余全 `0.00`）与 `effort.mud_S_2h` 后半程。
   - *合同一致性*：严格符合 `AGENTS.md`“无 executed action 不得产生 action-conditioned responsibility”；连续对局（`prev_action.is_some()`，含 `no_body`、`cross`、`offscreen`、`async`、`arcade`、失联遗忘）行为 **100% 不变**。
2. **5 房间采用形状+位置均不同的 `area=4` 静态建筑地标（[stage41.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage41.rs)）**：
   - *v1 因果证据*：v1 中 5 个房间全用同一 `2×2` 方块，导致 `key` 的 `7` 个 `1` 比特中有 `6` 个完全重合（`diff_r0_r1 = 2`），未见房间 `Room 4` 与已见房间在 `sparse_topk` 上严重重叠（`novel_max = 0.601`）。
   - *改动*：5 房间分别使用 `2×2`（`(0,0)`）、`4×1`（`(12,0)`）、`1×4`（`(0,6)`）、`L4`（`(13,7)`）、未见 `T4`（`(6,0)`）5 种真实不同的 `area=4` 地标（`vision.rs` 0 改动）。
3. **修复 `stage41.rs::run_v` 正常臂非法瞬移（[stage41.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage41.rs)）**：
   - 正常臂在 `(2,2)` 直接 `ax=12; ay=7` 未调 `reconnect()`，触发了 `Agent` 正当的主动身体查证（`norm=6.000`）；改为切换目标信标位置 `(2,2) ↔ (12,7)` 而非瞬移身体。
4. **`oneshot` 平衡探针从 `4` 轮增至 `5` 轮（`20` 次平衡对比，[stage41.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage41.rs)）**：
   - 确保 `AuthorityGate` 二阶 `95%` 下置信界在非自选可分辨样本上有足够独立样本数稳定跨过 `0.70`。

---

## 工程边界与停止条件

- `percept.rs (468)`、`vision.rs (580)`、`lib.rs (644)`、`graph.rs`、`zone.rs`、`events.rs`、`stream.rs` **全部 0 字节改动**；`agency.rs` 保持 **`523` 行（+0 行）**，`isla-core` 保持 **`4,148` 行（≤ 4,185）**，仅 **1 个 `pub struct Agent`**。
- 除 `stage41` 全部 6 门 + 1 探针外，同步跑 `verify`（14 环境双模式检查点）与全单测。
- **停止条件**：本轮跑完即如实封板打 tag **`stage4-1-v2`**（D 部分收官），随后决定并推进第 ③ 步最小可解释多区域 `ZoneGraph`（C1）。
