# Stage 5.0 预注册方案（已冻结）：Part D 收尾 + 第 ③ 步最小可解释多区域 C1（击穿合取时序墙与消失线索工作记忆墙）

- 日期：2026-12-08
- 状态：**已冻结**（先冻结提交，后改 Rust 代码）
- 回退基线：commit `1adfc48`（tag `stage4-1-v2`，`5640..=5651`，`2/6 PASS` 保持不动；`stage4-0-v2` `7e08791` 保持不动，历史失败门永不改判）
- **全新未见确认种子**：**`5740..=5751`**（12 颗；`2140..=5651` 均已查看，禁止复用；数学预检仅使用独立设计种子 `9000..=9023`）
- 主线与参照：`Mode::SpikingBinary`（1-bit `{0, 1}` 稀疏脉冲）为唯一主线验收口径；`Mode::SparseScalar`（`sigmoid` `top-k`）仅作同种子对照单独报告。
- 设计原则（回应用户对可解释性的要求）：**每个新增区域只承担 1 项单一、可直接只读检查、可单开关消融的职责**，且只在 Part D 实测撞墙的问题上引入。

---

## 1. 两项 Part D 收尾 + 两个最小可解释 C1 区域

### Part D 精准收尾
1. **DG 稀疏模式分离与合取几何熟悉度（[percept.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/percept.rs)）**：
   - 将 `H_DG` 从 `256` 扩至 **`512`**（保持 `K_DG = 8`，稀疏度从 `3.12%` 收紧至 `1.56%`）。
   - 将 `EpisodicMemory::query` 的熟悉度汇总从算术平均改为**合取几何平均**：`m = (exp(mean(ln(f_j + 0.02))) - 0.02).max(0.0); conf = m * m`。
   - *性质*：对真正经历过的键（8 个活跃神经元均被同步更新，`f_1=…=f_8`），`conf` **与之前完全一致**（1-shot `0.64`、冲突后 `0.16`、5 次写入冲突 `0.907 → 0.371`）；对仅共享一半神经元的半相似新奇房间，未见神经元把整体置信度压低（设计种子均值 `0.374 → 0.048`），体现“整组神经元共同熟悉才算见过”的合取语义。
2. **消除 `expose_single` 机械重复 `Down→Up` 锚定循环（[stage50.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage50.rs)）**：
   - `diag41` 逐拍验证表明，`bauth` 跌落 `1.00→0.89→0.72→0.54→0.35→0.15→0.00` 精确等于 `decay_absent(0.92)` 衰减曲线——因为测试辅助函数 20 次机械重复 `Down→Up`，把 `world_local` 训出了“静止点自发下落”的伪世界规律，阻塞了重锚。按调用序号轮换 4 个合法初始锚定方向即可恢复真实无偏检验（`agency.rs` **0 字节改动**，保持 `no_body = 180/180 = 0.0000` 完整不变）。

### 最小可解释多区域 C1（放入 [zone.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/zone.rs)）
3. **Zone 1：`ContextMemoryZone`（稀疏脉冲工作记忆慢区 — 专打墙 3：消失线索 `0.196 → ≥0.85`）**：
   - 领域无关 `D`-bit 持续活动区（接在 `Agent` / `VisualFrontend` 中 `D = 32`），支持 `SpikingBinary`（`{0, 1}` 脉冲）与 `SparseScalar`（`sigmoid` 参照）：
     - **有感觉线索输入时**（`any bit == 1`）：前馈驱动 + 侧抑制立即刷新并锁定至新线索（中局切换房间线索无残影重叠）；
     - **空白延迟期**（输入全 `0`）：循环自激按 `γ = 0.975` 慢衰减，膜状态 `≥ θ = 0.25` 的单元继续发放持续脉冲（有效保持约 `54` 拍，超期自然回落为未知全 `0`）；
     - **`missing()` / `reconnect()`**：立即清零，严禁跨中断/跨回合幽灵泄漏。
   - 由 `CoreConfig::use_wm_zone`（默认 `true`）控制，支持同种子 `false` 因果消融。
   - *诚实命名*：工程上为带侧抑制重置与指数慢衰减的持久活动工作记忆区，**不宣称**生物前额叶微回路等价性。
4. **Zone 2：`ConjunctiveDelayZone`（两两滞后树突符合稀疏脉冲区 — 专打墙 1：`XOR / EQ 0.0000 → ≥0.70`）**：
   - 建立在 `max_lag = 6` 轴突动作延迟环之上，遍历全部任务无关滞后对 `1 ≤ l1 < l2 ≤ max_lag`（`C(6,2) = 15` 对，**零**硬编码 `(1,4)/(2,5)`、**零**硬编码 `XOR/EQ`）。
   - 每 `(通道, 滞后对 (l1, l2))` 配备互不相交的稀疏脉冲符合检测群体（`K = 4` 神经元 / `(a_{t-l1}, a_{t-l2}) ∈ {0..na}^2`，无偏初值 `p = 0.50`，`lr_c = 0.10`）。
   - **严格因果奥卡姆替代假说 `H_alt(i, j)`**：每拍结果前从 `{H_world (6-bit 稀疏历史/基率), H_single(1..=max_lag), p_add(i,j) = clamp(p_i + p_j - base_p, 0, 1)}` 中选折扣 Brier EMA 最低者作为替代解释，经对称截断 Brier 误差 `min(1.0, 2*(p-y)^2)` 送入**零改动**的二阶 `AuthorityGate(min_gap = 2)`。
   - *性质*：在单滞后可控通道（`direct_set / lag4`）上 `H_single` 已达 `0` 误差，**等预测零加分**，`ConjunctiveDelayZone` 保持严格静默（奥卡姆剃刀）；在周期/随机噪声上严格 `0.0000`；仅当存在真实跨滞后非线性交互（`XOR / EQ / AND`）时对应滞后对才成熟并支持只读 `query_conj(ch, l1, l2, a_now)` 闭环控制与剪线撤回。

---

## 2. 竞争解释与工程边界

- **H1（C1 真实新能力假说）**：`ConjunctiveDelayZone` 精确找回 `XOR(1,4)`、`EQ(2,5)`、`AND(1,4)` 与 10% 噪声 `XOR(1,4)`，同种子单滞后消融仍 `0.0000`，单滞后通道保持奥卡姆静默 `≤ 0.10`，空世界/随机/周期严格 `≤ 0.10`；`ContextMemoryZone` 将消失线索准确率从 `~0.20` 拉至 `≥ 0.85`，支持中局换线索且跨 `reconnect` 零幽灵泄漏。
- **H2（过拟合/虚假交互假说）**：若靠 `16` 格参数过拟合获胜，则 `rand25/rand50/null`、错误滞后对、单滞后通道或 3 阶 `XOR3` 将出现虚假 `auth > 0.10`；同种子对照直接排除。
- **修改范围与行数上限**：
  - `percept.rs`（`468 → ≤ 476` 行）、`vision.rs`（`580 → ≤ 605` 行）、`lib.rs`（`644 → ≤ 660` 行）、`zone.rs`（`546 → ≤ 730` 行）。
  - **零字节改动**：`graph.rs`、`events.rs`、`agency.rs`、`stream.rs`。
  - `isla-core` 总行数 `≤ 4,375` 行；全仓仅 **1 个 `pub struct Agent`**。
  - 新增 `crates/isla-bench/src/stage50.rs` 并在 `crates/isla-bench/src/main.rs` 注册 `stage50` 子命令。

---

## 3. 冻结验收门（确认种子 `5740..=5751`，6 项确认门 + 2 项下一代显式墙探针）

1. **`S50_conjunctive_xor_eq`（C1 击穿墙 1：`XOR / EQ / AND` + 奥卡姆静默 + 消融 + 闭环 + 剪线）**：
   - 9 通道无序流（4 动作，`max_lag = 6`，`2,400` 拍）：`xor_1_4`、`eq_2_5`、`and_1_4`、`xor_1_4_noisy10`、`direct_set`、`lag4`、`blink_p4`、`rand25`、`rand50`。
   - 检查：
     - `xor_1_4` `best_pair == (1,4)` 且 `auth >= 0.70`；`eq_2_5` `best_pair == (2,5)` 且 `auth >= 0.70`；`and_1_4` `best_pair == (1,4)` 且 `auth >= 0.70`；`xor_n10` `best_pair_2h == (1,4)` 且后半程均值 `>= 0.55`。
     - 错误滞后对最大权限 `<= 0.10`；奥卡姆静默：`direct_set / lag4` 上 `conj_max_auth <= 0.10`（同时单滞后 `ChannelAgency` 正确 `>= 0.70`）；`blink_p4 / rand25 / rand50` 及独立 8 通道零控制空世界全 `<= 0.10`（`12/12`）。
     - 闭环 `XOR(1,4)` 控制（`ε=0.10`，`query_conj`）：点亮率 `>= 0.80`（vs 随机 `≈ 0.50`），随后贪婪剪线撤回（`end_auth < 0.30 && ret >= 1`）。
     - 同种子单滞后消融（`ChannelAgency` 无 `ConjunctiveDelayZone`）：`xor_1_4` 与 `eq_2_5` 均 `<= 0.10`（`12/12`）。
   - **通过标准**：`≥ 11/12` 种子全过，且空世界 `12/12`、单滞后消融 `12/12`。

2. **`S50_vanished_cue_wm`（C1 击穿墙 3：消失线索延迟匹配 + 中局换线索 + 跨回合零泄漏）**：
   - (a) 4 房间消失线索 1-shot 双条件 XOR（`area=4` 地标仅在 `t=0..=2` 闪现随后**完全消失**，空白延迟后抵达并结算效用）：`Full (use_wm_zone=true)` 准确率 `>= 0.85`（且均值 `>= no_wm + 0.50`）。
   - (b) 中局换线索（`t=0..=1` 闪 Room 0，`t=2..=3` 闪 Room 1，`t>=4` 全空白）：按最新 Room 1 规则选择，准确率 `>= 0.85`。
   - (c) 跨 `reconnect()` 隔离：Room 0 闪现后 `reconnect` 进入空白无地标房间，`wm_zone` 活跃比特严格为 `0`（`12/12`）。
   - **通过标准**：`≥ 11/12` 种子满足 (a)(b)，`12/12` 满足 (c)，且 `mean(full) >= mean(no_wm) + 0.50`。

3. **`S50_cleanup_oneshot_conflict`（Part D 收尾：4 房间 1-shot + 新奇度 + `mem_auth` + 冲突反转与噪声撤回）**：
   - 严格沿用 Stage 4.1 原始阈值：`oneshot`: `full_acc >= 0.85 && novel_conf < 0.25 && mem_auth >= 0.70`（`mean(1st_ret) >= 0.85`, 胜 `no_epi/no_dg >= +0.25`）；`conflict`: `hce_fired && conf_post < 0.5 * conf_pre && val_post < 0.0 && r0_post >= 0.80 && r1_keep >= 0.85 && noise_post_auth < 0.30 && noise_ret >= 1`。
   - **通过标准**：`oneshot >= 11/12` 且 `conflict >= 11/12`（`>= 10/12` 不可替代）。

4. **`S50_cleanup_effort_reversal`（Part D 收尾：泥潭权衡/绕行 + 正效用反转 + 高代价查证）**：
   - 沿用 Stage 4.1 原始阈值（泥潭 Phase 2 `52` 回合评估后半程 `26..52`）：`open_R >= 0.70, mud_S_2h >= 0.70, detour_2h >= 0.70, mean(net_full) > mean(net_nocost)`；`pre_A >= 0.70, post_B >= 0.70, haz <= 0.10, v_eff < 0.20*always, v_eff <= nocost, norm <= 0.10`。
   - **通过标准**：`effort >= 11/12` 且 `rev_vcost >= 11/12`。

5. **`S50_ro_ckpt`（只读查询与检查点字节一致）**：
   - 含活跃 `ContextMemoryZone + EpisodicMemory + cell_effort` 的统一 `Agent` 与 `ConjunctiveDelayZone`：`prev_action=None` 零动作更新、`query*(&self)` 零字节变异、跨 `missing/reconnect` 检查点逐比特一致（`12/12`）。

6. **`S50_core_regression`（统一 `Agent` 不退化抽检，种子 `5740..=5751`）**：
   - `no_body 12/12 (0.0000)`、`cross >= 10/12`、`arcade WallBottom >= 0.45`（加 `verify` 14 环境双模式检查点）。

7. **两项下一代显式诊断墙探针（非修补门，诚实记录 C1 之后的新边界）**：
   - **`S50_xor3_wall_probe`**：3 阶合取 `XOR(a(t-1), a(t-3), a(t-5))` → 预期成对 `ConjunctiveDelayZone` 严格 `≈ 0.0000`（`ExpectedWall`）。
   - **`S50_long_blank_wm_probe`**：`65` 拍超长空白延迟（超过 `γ=0.975, θ=0.25` 约 `54` 拍保持窗）→ 预期 `ContextMemoryZone` 自然衰减回未知（`ExpectedWall`）。

---

## 4. 停止条件与回退线

- 任何门 `FAIL` 均如实封板提交 `stage5-0-v1`（不改阈值、不挑种子）；至多允许 1 轮基于因果诊断的 `v2` 定点修复（全新种子 `5840..=5851`）。
- 完整回退线：`git reset --hard stage4-1-v2`（commit `1adfc48`）。
