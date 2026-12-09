# Stage 7 (`stage7-0-v2`) 确诊实验结果（`7940..=7951`）

- **对应冻结预注册**：[stage7-0-v2-prereg-zh.md](stage7-0-v2-prereg-zh.md)（提交 `04dc36a`）
- **原始结果 JSON**：[stage7-0-v2-results.json](stage7-0-v2-results.json)
- **JSON SHA-256**：`b02fe01bd85f9fac8a70633f37a44ae624ce9681fddb9a2ae09fd945c6c6bfe9`
- **验证种子**：全新未见 `7940..=7951`（12 个种子；耗时 `16.79s`，远端 32 线程，完成后已清空 `/tmp/isla-s70-v2` 并确认 `REMOTE_CLEAN`）
- **历史不改判声明**：`stage7-0-v1`（标签 `stage7-0-v1`，提交 `12690fb`，`1/5 PASS`）与 `docs/stage7-0-results.{json,md}` 保持 `0 bytes diff`；受保护核心模块（`graph.rs`、`events.rs`、`zone.rs`、`agency.rs`、`percept.rs`、`vision.rs`、`stream.rs`、`planner2d.rs`、`ops.rs`、`recruit.rs`）与历史基准 `stage1..stage65.rs` 保持 `0 bytes diff`。
- **代码预算与回归**：`isla-core = 5,836 LOC`（满足 `≤ 5,850`），单 `pub struct Agent`，本地 `36/36` 单元测试与 `VERIFY_OK` 全部通过；同期远端复核 `stage62` 仍为 **`5/5 PASS`**（双模式全 12/12，`2way_occ = 0.0000`，`sol_rec = 0`）。

---

## 1. 验收门总表（主线与对照严格分报，失败门如实保留）

### 主验收线：`Mode::SpikingBinary`（**0/5 PASS**）

| 验收门 | 结论 | 关键指标（均值 / 逐种子通过数） | 相对 `v1` 变化 |
|---|---|---|---|
| `S70_deep_6step_causal_chain_vs_flat_wall` | **FAIL** | `ok=9/12` \| `sub=22.8` vs `flat_d3=9.2` vs `rand=7.2` \| `plan=4.9 us/q` \| `chain_len=5.5`（11/12 种子打出 `6.00` 步与 `23–27` 收益，均值达标；差 1 种子过门） | `8/12 (19.2) -> 9/12 (22.8)` |
| `S70_conjunctive_and_diamond_strategy_composition` | **FAIL** | `ok=7/12` \| `sub=18.8` vs `flat_d3=6.6` vs `norec=4.3` \| `c4_ssa=0.97` \| `chain_len=5.6`（8/12 种子打出 `24–29` 收益，11/12 `c4_ssa=1.00`） | `3/12 (11.8, c4=0.68) -> 7/12 (18.8, c4=0.97)` |
| `S70_zeroshot_goal_transfer_reroute_and_cost` | **FAIL** | `ok=2/12` \| `tx=26.1 (haz=0.2)` \| `p1_main=0.82 -> p2_bak=16.0` vs `flat=11.2` \| `cost_net=29.4` vs `21.1`（`cost 12/12`、`haz 12/12 <= 1`） | `haz: 2.0 -> 0.2`, `bak: 14.0 -> 16.0` |
| `S70_multimodal_2d_stream_subgoal_composition` | **FAIL** | `ok=4/12` \| `full=13.6` vs `nobridge=7.8` vs `nosub=6.3` \| `body_auth=1.00`（`Planner2D=OFF`；`7946=28, 7948=27, 7940=21, 7941=18`） | `0/12 (10.1) -> 4/12 (13.6)` |
| `S70_ro_ckpt_ed_parity_and_core_regression` | **FAIL** | `ed=11/12`（`7948: action_diffs=131`）\| `ro=12/12` \| `no_body=12/12 (mx=0.0000，累计 456/456)` \| `arcade_wb=0.4801 vs 0.4801 (diff=0.000000)` | 暴露 `stream.rs` 暗拍 ED 偏差 |

- **诚实边界探针（`ExpectedWall`）**：
  - `S70_zero_utility_no_subgoal_wall`：`false_plans = 0/12`
  - `S70_noise_stream_no_hallucinated_chain_wall`：`false_plans = 0 / 7,200`
- **单核规划吞吐**：`207,665 queries/s`（**`4.82 us/query`**）

### 对照参考：`Mode::SparseScalar`（**1/5 PASS**，仅作参考，不替代主线）

| 验收门 | 结论 | 关键指标 |
|---|---|---|
| `S70_deep_6step_causal_chain_vs_flat_wall` | **FAIL** | `ok=9/12` \| `sub=22.8` vs `flat_d3=9.2` vs `rand=7.2` \| `plan=10.3 us/q` |
| `S70_conjunctive_and_diamond_strategy_composition` | **FAIL** | `ok=7/12` \| `sub=18.8` vs `flat_d3=6.6` vs `norec=4.3` \| `c4_ssa=0.97` |
| `S70_zeroshot_goal_transfer_reroute_and_cost` | **FAIL** | `ok=1/12` \| `tx=26.1 (haz=0.2)` \| `p1_main=0.82 -> p2_bak=14.1` vs `flat=11.2` \| `cost_net=29.4` vs `21.1` |
| `S70_multimodal_2d_stream_subgoal_composition` | **FAIL** | `ok=3/12` \| `full=13.0` vs `nobridge=7.8` vs `nosub=6.3` \| `body_auth=1.00` |
| `S70_ro_ckpt_ed_parity_and_core_regression` | **PASS** | `ed=12/12` \| `ro=12/12` \| `no_body=12/12 (mx=0.0000)` \| `arcade_wb=0.5127 vs 0.5127 (diff=0.000000)` |

- **诚实边界探针**：`zero_utility = 0/12`，`noise_wall = 0 / 7,200`；单核吞吐 `115,631 queries/s`（`8.65 us/query`）。

---

## 2. 能力分项报告与诚实失败根因（不改判，遵守停止条件）

### 已获得因果实证的新能力
1. **反事实对比筛选彻底根除重置边抄近道**：`chain6` 上 **11/12** 种子规划出完整 6 步链（`planned_steps = 6.0000`、`rewards_sub = 23–27`），单核规划仅 `4.82 us/query`；`7942`（`27 vs 15`）与 `7946`（`27 vs 17`）均打出最高分，仅因 `FLAT_D3` 随机前缀走运未达 `2×`。
2. **3 路汇聚招募恢复且不伤 Occam 静默**：`c4_ssa` 均值从 `0.68` 升至 **`0.97`**（11/12 达到 `1.00`），`diamond6` 上 **8/12** 种子完成完整 6 步 AND 菱形组合（`24–29` vs `flat=6.6` vs `norec=4.3`）；同时 `stage62` 仍全 12/12（`2way_occ = 0.0000`）。
3. **跨模态 2D 具身 + 4 步抽象链联合闭环跑通（`Planner2D = OFF`）**：在 `7946 (28 vs 10 vs 6)`、`7948 (27 vs 5 vs 7)`、`7940 (21 vs 7 vs 6)`、`7941 (18 vs 6 vs 7)` 上，系统首次完全不用 `Planner2D`，仅靠在线学得的 `ReafferenceField` + `BridgeMotor` + 抽象因果链实现端到端跨模态规划。
4. **努力成本择路与危险规避**：成本择路连续两轮 **`12/12`**（`29.4` vs `21.1`），`tx_haz` 降至 **`0.2`**（12/12 `≤ 1`），`no_body` 累计 **`456/456 (0.0000)`**，零效用与纯噪声 `ExpectedWall` 严格零幻觉。

### 暴露出的真实瓶颈与缺陷（下一阶段优先解决）
1. **事件驱动首翻前暗拍偏差（`ed = 11/12`，`7948: 131` 次动作偏离，触及预注册回退警报）**：`stream.rs:65` 在 `use_event_driven=true && u.flips == 0 && b == 0` 时跳过 `self_maps` 与 `gates` 更新，而 `ed=false` 会在长链末端通道（`c5`）首次翻转前的约 25 个暗拍里微调 `self_maps` 初始权重；在 `7948` 的阈值临界点上造成 `1e-4` 差异放大为动作偏离。这是一个存在于既有 `ChannelAgency` 中的真实精确等价缺陷（此前 `stage64` 未测试“长静默后首翻”通道），后续须在不破坏稀疏加速的前提下修正首翻冷启动对齐。
2. **纯随机探索下深链/跨模态边成熟率不足（结构性瓶颈）**：`chain6` 的 `7943`、`diamond6` 的 `7940/7942/7950/7951`、`adapt3` Part B 的 8 个种子以及 `multimodal_2d` 的 7 个种子失败，共同根因是**被动随机探索下，深层子目标与 2D 桥接边（如 `b0 -> c0`）的 `0 -> 1` 正事件过于稀疏，单边 `AuthorityGate` 停在 `0.30..0.49` 未越过 `0.50` 门槛**。这说明靠纯随机探索无法稳定喂饱深因果图——下一步需要**信息增益/子目标驱动的主动探索与稀疏事件置信度校准**，以及对 `StreamGoalZone` 少样本切换的更快响应（Gate 3A `7940/7942/7943`）。
3. **工程边界**：`CausalSubgoalPlanner` 是只读 AND/OR 因果图规划器，不宣称生物 PFC 等价；内生节律仍报 `UnavailableNoLocalCycle`，主观体验仍作开放问题。
