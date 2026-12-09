# Stage 6.1 预注册方案（已冻结）：相关性门控 WM 抗干扰 + 2D 内部脉冲自桥接跨模态规划

- 日期：2026-12-09
- 状态：**已冻结**（先冻结提交，后改 Rust 代码）
- 回退基线：commit `cd7b1e3`（tag `stage6-0-v2`，`6540..=6551`，主线 `Mode::SpikingBinary` **`6/6 PASS`**，参照 `SparseScalar` `5/6 PASS`，`no_body 288/288`，Pong `0.000000`），保持不动。
- **全新未见确认种子**：**`6640..=6651`**（12 颗；`2140..=6551` 均已查看，禁止复用）。
- 主线与参照：`Mode::SpikingBinary` 为唯一主线验收口径；`Mode::SparseScalar` 仅作同种子对照单独报告。
- 核心跃迁：
  1. 击穿 Stage 5.3 的 **`S53_distractor_wm_wall_probe`**（抗延迟期无关新奇干扰 `T4`），并同时用**4 选一**（盲猜 `0.250`）彻底收口长程 WM 差值验证，外加 **Kamin 阻断 + 反作弊解锁（`T4` 真成覆写线索时 1-shot 晋升）**；
  2. 去掉环境代劳喂 `ch0 = ax >= 8` 的拐杖，把 `Agent` 内部自检出的 2D 粗稀疏脉冲**自桥接**进 `CrossChannelConjZone` 与 Stage 6.0 效用规划器。

---

## 1. 两个极简、零新结构体的机制改动（均在唯一 `Agent` 内）

1. **效用相关性门控工作记忆 + 预测误差候选晋升（[vision.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/vision.rs) + [lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs)）**：
   - 复用既有 E/I 平衡 DG `EpisodicMemory`（`key_dim = 32, out_dim = 2`，不新增记忆结构体）作为 `ctx_rel`，仅在实际经历 `utility != 0` 接触后记录当前有效场景线索的效用相关性（熟悉度 `conf ∈ [0, 1]`）。
   - `CoreConfig::wm_relevance_gated: bool`（`#[serde(default = "default_true")]`，默认 `true`，单开关可消融回 Stage 5.3 自底向上覆写）。
   - 门控规则（`step_wm_gated`）：
     - WM 为空、关门控、新线索与当前相同、当前线索尚未被效用证实（`cur_rel < 0.25`）、或新线索已被效用证实（`new_rel >= 0.25`，支持真实任务线索中局切换）→ **正常写入 `wm_zone`**，并清空候选缓冲 `wm_cand`；
     - 当前已维持高相关性线索（`cur_rel >= 0.25`）且新线索为未证实新奇线索（`new_rel < 0.25`）→ **拒绝覆写 `wm_zone`**（保持原线索并递增 `age`，`wm_rejected += 1`），同时暂存到 32-bit 影子候选缓冲 `wm_cand`（跨 `clear_continuity / reconnect` 立即清零）。
   - **Kamin 阻断与预测误差晋升**（`learn == true` 且发生真实效用接触 `utility != 0`）：
     - 若现有 `wm_zone` 无高置信反转误差（`eh == false`），正常写入 `(wm_zone, patch)` 与 `ctx_rel(wm_zone)`，**绝不晋升 `wm_cand`**（无关干扰即使在 `learn=true` 下反复出现也持续被阻断）；
     - 若现有 `wm_zone` 出现高置信正负号反转意外（`pc >= 0.45 && |pv| >= 0.25 && pv * utility < 0`）且 `wm_cand` 非空 → 将 `wm_cand` 写入 `ctx_rel`（晋升获得覆写权，`wm_promotions += 1`）并 1-shot 绑定 `(wm_cand, patch) → utility`，不破坏原线索记忆。
   - *诚实局限*：本机制区分“有/无既往效用经验的线索”，不区分两个**均已熟悉且有效用经验**的线索中哪一个属于当前阶段（由 `S61_familiar_distractor_wm_wall_probe` 诚实记录为下一代墙）。

2. **2D → 抽象流内部稀疏脉冲自桥接 `bridge_2d_to_stream`（[lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs) + [vision.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/vision.rs)）**：
   - `CoreConfig::bridge_2d_to_stream: bool`（`#[serde(default)]`，默认 `false` 显式 opt-in，零开销影响既有配置）。
   - 开启后外部 `stream_obs` 长度仍为 `K = config.stream_channels`；`Agent` 内部向 `stream / stream_conj / stream_cross / stream_goal` 追加 `BRIDGE_2D_BITS = 4` 个**完全来自自身 2D 追踪内部状态**的只读二进制脉冲（受发育门控：`local_gate.authority() >= 0.30 && !occluded`，未认出自身身体前全 `0` 暗静默，零 oracle 坐标标签）：
     - `K+0`：`right_half`（`belief_peak.x * 2 >= width`）
     - `K+1`：`bottom_half`（`belief_peak.y * 2 >= height`）
     - `K+2`：`self_moved`（本体运动脉冲）
     - `K+3`：`self_adjacent_object`（与非自身 track `box_l1 <= 1` 的粗邻接/接触脉冲）
   - `stream_max_auth()` 仍只汇总外部流通道 `0..K`，避免自身可控内部位污染外部空世界检出；`ChannelAgency / CrossChannelConjZone / StreamGoalZone / plan_stream_action` **零字节改动**即可直接跨模态发现与多步规划。
   - *诚实局限*：4-bit 桥接仅暴露粗半区/运动/邻接，不暴露细粒度单像素坐标（由 `S61_fine_coord_bridge_wall_probe` 诚实记录为下一代墙）。

---

## 2. 修改边界与行数上限

- 仅允许修改 `isla-core` 中 **`vision.rs`（`591 → ≤ 628` 行）** 与 **`lib.rs`（`735 → ≤ 778` 行）**；`isla-core` 总行数 **`≤ 4,798`** 行；全仓仅 **1 个 `pub struct Agent`**。
- **零字节改动**：`graph.rs (897)`、`events.rs (223)`、`percept.rs (476)`、`agency.rs (531)`、`stream.rs (344)`、`zone.rs (924)` 与全部历史 bench `stage36..stage60.rs`。
- 新增 `crates/isla-bench/src/stage61.rs` 并在 `main.rs` 注册 `stage61`；在 `lib.rs` 增加 `wm_relevance_gated` 与 `bridge_2d_to_stream` 双模式不变量单测。

---

## 3. 冻结验收门（全新未见确认种子 `6640..=6651`，5 项确认门 + 2 项下一代诊断墙探针）

1. **`S61_relevance_gated_wm_4choice`（击穿 `T4` 干扰墙 + 4 选一收口长程 WM + Kamin 阻断 + 反作弊晋升）**：
   - 4 房间 `R0..R3` × 4 个互异 `area <= 3` 形状（`H / V / L3 / R3`，位置轮转配平，盲猜精确 `0.250`），每对仅 1-shot 接触（`+1` 对应形状，其余 `-1`）：
   - (a) `160` 拍空白延迟 4 选一：`eg_160 >= 0.85`，且批次 **`mean(eg_160) >= mean(pas_160) + 0.60`**（收口 Stage 5.3 字面差值）；
   - (b) 干扰免疫：`80` 拍空白延迟中在 `t=25, 40, 55` 闪 3 拍新奇干扰 `T4`：`dist_gated >= 0.85`、`wm_rejected > 0`，且 **`mean(dist_gated) >= mean(dist_ungated) + 0.55`**（对比同种子 `wm_relevance_gated=false` 消融）；
   - (c) 真实中局换线索：`40` 拍空白 + 另一已学房间线索 + `40` 拍空白 → `sw_40_40 >= 0.85`；
   - (d) **Kamin 阻断**（`12` 次 `learn=true` 试次中每次延迟闪 `T4`，但原房间规则不变）：`T4` 相关性 `< 0.25`、`promotions == 0`、`kamin_acc >= 0.85`；
   - (e) **反作弊解锁**（克隆已训 `Agent`，在 `R0 → T4` 试次中令 `H` 反转为 `-1`、`V` 为 `+1`，跑 `6` 次自由在线 `learn=true` 试次）：`promotions >= 1`、`rel(T4) >= 0.25`，随后 `learn=false` 评估 `R0 → T4` 选 `V >= 0.85` **且** 纯 `R0` 仍选 `H >= 0.85`（零灾难遗忘）；
   - (f) 跨 `reconnect()` 隔离：`active_count == 0`（`12/12`）。
   - **通过标准**：`≥ 11/12` 满足 (a)–(e)、`12/12` 满足 (f)、且两项批次消融差值均达标。

2. **`S61_2d_bridge_xor_utility_plan`（零 `ch0` 2D→流跨模态 `XOR / EQ` + 纯效用规划控制）**：
   - `16×10` 2D 移动身体（奇数种子 `rot90`）+ 自主弹跳干扰球；外部匿名流**仅 4 路（不含任何 `ax/ay` 通道！）**：`0: XOR(ax>=8, a_bit)`（`utility = +1` iff `ch0==1`）、`1: EQ(ay>=5, a_bit)`、`2: rand50`、`3: blink_p4`（`2,600` 拍探索）。
   - 检查：`body_auth >= 0.70`；`ch0` 最佳三元组为 `(K+0, 1, 1) >= 0.70`；`ch1` 最佳为 `(K+1, 1, 1) >= 0.70`；`ch2/ch3 <= 0.10`；`goal(0) >= 0.70` 且错目标 `<= 0.10`；同种子 `bridge_2d_to_stream=false` 消融在 `ch0/ch1` 上均 `<= 0.10`（`12/12`）；纯只读 `query_plan_stream(3)`（**零硬编码目标通道号、零 `ch0 = ax >= 8`**）在左右半区交替 `4×75` 拍闭环控制 `ch0 >= 0.80` vs 随机 `≈ 0.50`（跳过每次 `reconnect` 后前 4 拍 re-anchor）。
   - **通过标准**：`≥ 11/12` 且无桥消融 `12/12`。

3. **`S61_2d_proximity_2step_lock`（零标签 2D 邻接接触 + 2 步跨模态流锁链规划）**：
   - `10×8` 房间 + 中心 `2×2` 静态基座，奇数种子 `rot90`，外部匿名流仅 3 路：`0: unlock`（上一拍与基座 `L1 <= 1` 且 `a==0` 时锁存为 `1`）、`1: chest`（`unlock(t-1)==1` 且 `a==2` 时触发 `+1.0` 效用并重置 `unlock=0`）、`2: rand50`（`2,600` 拍探索）。
   - 检查：`body_auth >= 0.70`、`cross_gate(0, K+3, 1, 1) >= 0.70`、`cross_gate(1, 0, 1, 1) >= 0.70`、`goal(1) >= 0.70`、`ch2 <= 0.10`、无桥消融 `ch0 <= 0.10`（`12/12`）；只读 `query_plan_stream(3)` 在**邻接且未解锁**时选 `a=0`、**已解锁**时选 `a=2`、**远离且未解锁**时返回 `None`（不瞎按 `a=0`）。
   - **通过标准**：`≥ 11/12` 且无桥消融 `12/12`。

4. **`S61_ro_ckpt_and_null_bridge`（全功能 + 内部桥接只读/检查点逐字节一致 + 空世界暗静默）**：
   - 全区 + `wm_relevance_gated` + `bridge_2d_to_stream` + `use_stream_planner` 同开：非法输入零变异、`prev_action=None` 全 6 学习器零更新、只读查询零变异、跨部分/完全缺测与 `reconnect_multimodal` 检查点逐字节一致（`12/12`）；
   - 联合空世界（无身体弹跳球 + 6 路零控流 + `bridge_2d_to_stream=true`，`1,600` 拍）：`body_max <= 0.10`、外部 `stream_max <= 0.10`、`goal_max == 0.0`（`12/12`）。

5. **`S61_core_regression`（零退化抽检，`6640..=6651`）**：
   - `no_body 12/12 (0.0000)`、`cross >= 10/12`、`arcade_wb >= 0.45`（含同种子 `tool=false` 持平检查），加 `verify` 14 环境双模式检查点。

6. **两项下一代显式诊断墙探针（`ExpectedWall`）**：
   - **`S61_familiar_distractor_wm_wall_probe`**：在 `R0` 延迟期插入 1 拍**同样有效用经验的熟悉线索 `R1`**，记录 `wm_zone` 将其作为合法切换接纳（指向未来阶段/槽位选择性注意）。
   - **`S61_fine_coord_bridge_wall_probe`**：外部通道 `XOR(ax % 2 == 1, a_bit)`（单像素奇偶），验证 4-bit 粗自桥接严格 `≈ 0.0000`（不假装暴露细粒度像素坐标）。

---

## 4. 停止条件与回退线

- 任何门 `FAIL` 均如实封板提交并打 tag **`stage6-1-v1`**（不改阈值、不挑种子）；至多允许 1 轮基于因果诊断的 `v2`（全新种子 `6740..=6751`）。
- *诚实命名*：`ctx_rel + wm_cand` 为工程预测误差门控锁存与 Kamin 阻断近似，`bridge_2d_to_stream` 为显式 4-bit 粗内部脉冲桥接，不宣称生物前额叶/基底节等价；主观体验仍作开放问题；内生节律仍报告 `UnavailableNoLocalCycle`。
- 完整回退线：`git reset --hard stage6-0-v2`（commit `cd7b1e3`）。
