# Stage 7 (`stage7-0-v1`) 确诊实验结果（`7840..=7851`）

- **对应冻结预注册**：[stage7-0-prereg-zh.md](stage7-0-prereg-zh.md)（提交 `5456368`）
- **原始结果 JSON**：[stage7-0-results.json](stage7-0-results.json)
- **JSON SHA-256**：`d18e9c2e3e42f20e6e146b63ff3e712688a8f15dffb73cae46595f10a13d217e`
- **验证种子**：全新未见 `7840..=7851`（12 个种子；运行耗时 `16.37s`，远端 32 线程，完成后已清空 `/tmp/isla-s70`）
- **核心代码量**：`isla-core = 5,827 LOC`（满足 `≤ 5,850`），单 `pub struct Agent`，受保护历史模块与历史基准 `0 bytes diff`，本地 `36/36` 单元测试与 `VERIFY_OK` 全部通过。

---

## 1. 验收门总表（主线与对照严格分报，失败门如实保留）

### 主验收线：`Mode::SpikingBinary`（**1/5 PASS**）

| 验收门 | 结论 | 关键指标（均值 / 逐种子通过数） |
|---|---|---|
| `S70_deep_6step_causal_chain_vs_flat_wall` | **FAIL** | `ok=8/12` \| `sub=19.2` vs `flat_d3=9.7` vs `rand=6.7` \| `plan=5.8 us/q` \| `chain_len=5.8`（9 种子 `24-25`，3 种子因 reset 混杂边抄近道降至 `2-8`） |
| `S70_conjunctive_and_diamond_strategy_composition` | **FAIL** | `ok=3/12` \| `sub=11.8` vs `flat_d3=5.3` vs `norec=4.2` \| `c4_ssa=0.68` \| `chain_len=4.6`（4 种子 `25-27`，4 种子 `c4` 招募被过松 `ext_solved` 清掉，4 种子遇 reset 抄近道） |
| `S70_zeroshot_goal_transfer_reroute_and_cost` | **FAIL** | `ok=2/12` \| `tx=35.4 (haz=2.0)` \| `p1_main=0.87 -> p2_bak=14.0` vs `flat=15.2` \| `cost_net=29.6` vs `20.4`（成本 `12/12`、迁移 `12/12`，断边重路由 `p2_bak` 受 reset 边与 `FLAT_D3` 5 步近视上限影响） |
| `S70_multimodal_2d_stream_subgoal_composition` | **FAIL** | `ok=0/12` \| `full=10.1` vs `nobridge=8.2` vs `nosub=5.8` \| `body_auth=1.00`（`Planner2D=OFF`） |
| `S70_ro_ckpt_ed_parity_and_core_regression` | **PASS** | `ed=12/12` \| `ro=12/12` \| `no_body=12/12 (mx=0.0000，累计 444/444)` \| `arcade_wb=0.5244 vs 0.5244 (diff=0.000000)` |

- **诚实边界探针（`ExpectedWall`）**：
  - `S70_zero_utility_no_subgoal_wall`：`false_plans = 0/12`（成熟因果图零效用时严格不捏造目标）
  - `S70_noise_stream_no_hallucinated_chain_wall`：`false_plans = 0 / 7,200`（纯噪声 + 随机效用零幻觉）
- **单核规划吞吐**：`190,605 queries/s`（**`5.25 us/query`**）

### 对照参考：`Mode::SparseScalar`（**1/5 PASS**，仅作参考，不替代主线）

| 验收门 | 结论 | 关键指标 |
|---|---|---|
| `S70_deep_6step_causal_chain_vs_flat_wall` | **FAIL** | `ok=8/12` \| `sub=19.2` vs `flat_d3=9.7` vs `rand=6.7` \| `plan=12.1 us/q` |
| `S70_conjunctive_and_diamond_strategy_composition` | **FAIL** | `ok=3/12` \| `sub=11.8` vs `flat_d3=5.3` vs `norec=4.2` \| `c4_ssa=0.68` |
| `S70_zeroshot_goal_transfer_reroute_and_cost` | **FAIL** | `ok=1/12` \| `tx=35.4 (haz=2.0)` \| `p1_main=0.87 -> p2_bak=11.5` vs `flat=15.2` \| `cost_net=29.6` vs `20.4` |
| `S70_multimodal_2d_stream_subgoal_composition` | **FAIL** | `ok=0/12` \| `full=10.1` vs `nobridge=8.2` vs `nosub=5.7` \| `body_auth=1.00` |
| `S70_ro_ckpt_ed_parity_and_core_regression` | **PASS** | `ed=12/12` \| `ro=12/12` \| `no_body=12/12 (mx=0.0000)` \| `arcade_wb=0.5442 vs 0.5442 (diff=0.000000)` |

- **诚实边界探针**：`zero_utility = 0/12`，`noise_wall = 0 / 7,200`；单核吞吐 `103,171 queries/s`（`9.69 us/query`）。

---

## 2. 事后因果诊断（仅用于定位 `v1` 失败机理，不改变本轮判定）

1. **核心缺陷 A（重置混杂边抄近道，直接拖垮 Gate 1 / 2 / 3B）**：在 `CrossChannelConjZone` 中，下游重置通道（如 `c4` 重置 `c1`）因为准确预测了 `1 -> 0` 重置，整体 Brier 与真正使能父通道（`c0 -> c1`）相近；但它在 `cur=0 -> 1` 方向缺乏反事实对比（`p(sv=0)` 仅反映未控边缘概率 `~0.70-0.84`，而 `p(sv=1)` 未访问停留在 `0.50`）。`v1` 的 `tier_ops` 未检验 `p(sv) - p(1 - sv)` 反事实因果对比，导致在 `7840/7842/7847`（Gate 1）及 Gate 2 / 3B 部分种子上误把 reset 边当快捷算子，跳过前置子目标并原地死循环。
2. **核心缺陷 B（稀疏 3 路脉冲被过松 `ext_solved` 提前清空，拖垮 Gate 2 的 4 个种子）**：`stream_zones.rs` 以全局 Brier `< 0.02` 判定 2 路已解决（`ext_solved = true`），但 12% 占空比的 3 路汇聚脉冲 `c4` 即使 2 路漏报 30%，全局 Brier 仍可偶发低于 `0.02`，从而清除尚未成熟的 `RecruitSSA` 槽位（`7841/7845/7847/7850`）。
3. **跨模态 2D-流协同退化（Gate 4 `0/12`）**：待在已查看种子 `7840` 上核查 `c0/b0` 边成熟度、奖励瞬移重置 `bx=0` 对 `agency` 的冲击与 `subgoal_chain` 实际输出，再冻结 `stage7-0-v2` 预注册（全新未见种子 `7940..=7951`）。
