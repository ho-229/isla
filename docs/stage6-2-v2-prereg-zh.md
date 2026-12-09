# Stage 6.2 `v2` 预注册方案（已冻结，唯一允许修订轮）

- 日期：2026-12-09
- 状态：**已冻结**（先冻结提交，后改 Rust 代码）
- 历史基线（保持不动、不改判）：
  - `stage6-1-v2`（commit `47ee7ce`，`6740..=6751`，双模式 `5/5 PASS`）
  - `stage6-2-v1`（commit `8dfeb21`，`6840..=6851`，主线 `SpikingBinary 2/5 PASS`、参照 `SparseScalar 3/5 PASS`，全部 `FAIL` 门如实保留）
- **全新未见确认种子**：**`6940..=6951`**（12 颗；`2140..=6851` 均已查看，禁止复用；`v2` 预检仅使用独立设计种子 `9200..=9223`）
- 主线与参照：`Mode::SpikingBinary` 为唯一主线验收口径；`Mode::SparseScalar` 仅作同种子参照单独报告。

---

## 1. 对 `stage6-2-v1`（`6840..=6851`）的只读因果诊断结论

1. **`S62_3way_walls_and_2way_occam`（主臂 `12/12`，仅 `abl=11/12`）**：
   - `6843/6846/6849` 逐通道检查：`c2 (XOR_ssa) = 0.0000`、`c3 (XOR3_aaa) = 0.0000`（全部 `12/12` 严格为零）；`c4 (AND3(0,1,a==2))` 分别为 `0.2995 / 0.0838 / 0.0583`。
   - 根因：`AND3(0,1,a==2)` 并非零边际 3 阶函数，其真实 1 阶条件概率 `P(c4=1 | a==2) = 0.25` vs `P(c4=1 | a!=2) = 0.00` 确有微弱 1 阶互信息，`abl` 测到的是未改动 `ChannelAgency` 对 `a==2` 的部分边际检测，而非 1 阶学会了 `AND3`。
2. **`S62_large_stream_32_64_scaling` — `32ch x_ssa = 8/12`（`6844/6845/6849/6850 = 0.0`）**：
   - 4 颗失败种子在 `t = 5,400` 时 `c30_rec` 仅 **`156 / 257 / 166 / 178`**（总候选 `445` 对），`saw_27_28 = false`。
   - 根因：`drop_dud` 使用了未加权整数计数 `wins <= losses + 1`。对随机 `SSA` 槽，输赢概率各 `0.50`（仅幅度 `|adv|` 亏损更大：`win_m < loss_m`、`evidence() < 0`），整数 `wins - losses` 做对称随机游走，把约 `18/24` 个槽位长期卡死，使周转率降慢 `4.3×`。
3. **`S62_large_stream_32_64_scaling` — `null32 = 11/12`（`6848: 0.1052`）**：
   - `st_mx = 0.0000`，瞬态峰来自 `stream_recruit` `SSA(8,17)`（`t=2245, 0.1052`），系 `SSA lr=0.22` 叠加 `AuthorityGate::new(2)` 在数百万 slot-ticks 下的极值波动。
4. **`S62_large_stream_32_64_scaling` — `64ch s64_and3 = 11/12`（`6851 = 0.0`）**：
   - `saw_60_61 = false@0`：一次性 `co_done` 在 `pos_cnt = 12` 触发时受 `src_base_p` 抽样方差及 10 条同相位中继拷贝挤压，未进入 top-5。
5. **`S62_2key_simultaneous_lock_plan` — `11/12`（`6849 = 0.0`）**：
   - `t = 600` 时 `stream_cross(0,1)` 瞬态触及 `auth = 0.701, brier = 0.0132`（`ext_hits = 312`），`ext_ok` 清空 `active: 3 → 0` 后未回绕 `qpos`（已达 `10/10`），随后 `stream_cross` 撤回至 `0.000`，`ch2` 永久停留在 `active = 0`。
6. **`S62_core_regression` — `arcade_wb`（主线 `0.4473`，精确 `0.000000` 持平）**：
   - 未改动旧通路的种子抽样波动；**保持原阈值 `>= 0.45` 不动**。

---

## 2. 冻结微修（仅改 `recruit.rs` 与 `stage62.rs`，其余 `isla-core` 文件零字节改动）

1. **[recruit.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/recruit.rs)**（保持 **`≤ 155` 行**，`isla-core` 总计 **`≤ 4,965` 行**）：
   - **幅度加权剪枝**：`sl.gate.wins <= sl.gate.losses + 1` → `sl.gate.evidence() <= 0.5 && (sl.gate.brier_ema() >= sl.last_be * 0.82 || sl.age >= sl.prune_age() * 3)`，复用 `AuthorityGate` 既有 `evidence() = win_m - loss_m`，彻底消除整数随机游走卡槽。
   - **瞬态外部掩码恢复**：当 `ext_ok && !sol` 回收未成熟槽位时，重置 `self.qpos = 0; self.co_stage = 0;`，确保外部低阶边撤回后 3 阶招募能立即恢复探索。
   - **两阶段共现突击**：`co_done: bool` → `co_stage: u8`（分别在 `pos_cnt >= 12` 与 `pos_cnt >= 40` 各执行一次 top-5 突击，`co_on` 在线均值窗 `min(pos_cnt, 40)`）。
   - **空世界极值抑制**：`AuthorityGate::new(2)` → `AuthorityGate::new(3)`，`SSA` `(lr, lr2, warm)` 从 `(0.22, 0.16, 64)` 调为 `(0.18, 0.15, 72)`。
   - *独立设计种子预检（`9200..=9223`，24 颗）*：`2key=24/24 | 32ch=24/24 (sol=0) | 64ch=24/24 (sol=0) | null32_max=0.0000`。
2. **[stage62.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage62.rs)**：
   - 确认种子切换为全新未见 **`6940..=6951`**。
   - `S62_3way_walls_and_2way_occam` 的无招募消融拆分为：零边际纯 3 阶墙 **`ch2 (XOR_ssa)` 与 `ch3 (XOR3_aaa)` 严格 `<= 0.10`**（`12/12`），并单独断言带 1 阶边际的 `ch4 (AND3)` 在 1 阶 `stream` 中未被掌握（**`< 0.50`**，`12/12`）。
   - **全部 5 项验收门通过人数与数值阈值零放宽**（含 `arcade_wb >= 0.45`、`null32 <= 0.10`、`32ch/64ch/2key >= 11/12`、`zero_rec == 12/12`）。

---

## 3. 停止条件与回退线

- 本轮为 Stage 6.2 唯一允许的 `v2`；无论结果如何均如实封板提交并打 tag **`stage6-2-v2`**，不改阈值、不挑种子、不再追加 `v3`。
- 完整回退线：`stage6-2-v1`（`8dfeb21`）或 `stage6-1-v2`（`47ee7ce`）。
