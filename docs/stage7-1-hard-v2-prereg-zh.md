# Stage 7.1 硬审计补短板预注册（`stage7-1-hard-v2`，未见种子 `8340..=8351`）

- **日期**：2026-12-09
- **基线提交**：`8375941`（核心 `16eae7f`，已封存 `stage7-1-hard-v1` 于 `8240..=8251`）
- **本轮性质**：进入 Stage 8 前的定向机制补短板（小幅外科手术修复，不扩写架构，不修改历史封存文档与种子 `8240..=8251` 结果）
- **主验收线**：`Mode::SpikingBinary`；`Mode::SparseScalar` 仅作对照分报，不替代主线
- **全新未见确诊种子**：`8340..=8351`（12 个种子；此前已查看/封存种子 `2140..=8251` 与设计种子 `9300..=9611` 均不用于本轮确诊主张）

---

## 1. 事后因果诊断（来自已查看的 `stage7-1-hard-v1` / `8240..=8251`，不冒充未见确诊）

对 `8240..=8251` 的逐门因果链（`source -> arrival -> credit/gate -> weight -> frozen plan`）核对后，定位出**两处真实通用机制缺陷**（而非原猜测的单纯 `solve_pair` 排序问题）：

1. **`AuthorityGate::observe` 的单位衰减与幅值增量量纲失配**（`crates/isla-core/src/percept.rs`）：
   - 现有实现每条可辨观察都按固定 `GATE_GAMMA = 0.97` 衰减 `win_m/loss_m/err_m/var_m/cnt_m`，却按优势幅值 `m = |adv| ∈ (0.05, 1.0]` 累加。
   - 当真实因果边已达到零误差（`brier = 0.0000`），但因在策略下对照基线（如 `s_p`/`p_add`）误差中等导致单步优势 `m ≈ 0.10..0.30` 时，`win_m` 稳态被强行压低至 `m / 0.03 ≈ 3..10`，使固定先验 `GATE_PRIOR = 1.2` 主导并触发**纯连胜下的虚假撤回**：
     - 实测 `8245` `P6 e0->1`：`w=701, l=9, br=0.0000`，却 `ret=4, auth=0.247`；
     - 实测 `8250` `P6 e4->5`：`w=177, l=7, br=0.0000`，却 `ret=1, auth=0.434`；
     - 实测 `8243` `P6 e2->3`：`w=267, l=1, br=0.0000`，却 `ret=3, auth=0.530`（引发 `ConfirmEdge` 持续抢占 `c4==1` 瞬时脉冲）；
     - 实测 `DIA 8241/8243/8245`：`p0->p1`/`p2->p3` 预测 `p1=1.00, p0=0.00`、`w=297..615`，却 `auth=0.22..0.46`。
2. **`subgoal.rs` 缺乏因果否决（Explaining Away）与子目标前瞻保活排序**（`crates/isla-core/src/subgoal.rs`）：
   - 当某目标通道 `c` 已有成熟的 `ls == 1` 真实因果父边 `s2` 证明动作 `a` 在当前状态 `cur[s2]` 下必败（`p_tgt(cur[s2], a) < 0.25` 且 `p_tgt(1-cur[s2], a) - p_tgt(cur[s2], a) >= 0.45`），`tier_ops(1)` 与 `tier_ops(2)` 仍允许伪相关捷径（如 `8240` 中 `p5=0 -> p1` 一步伪捷径 `p=0.935`，或 `8242` 中 `p1(ls=2) -> p5` 滞后伪捷径 `br=0.014`）绕过真实父边，导致冻结评估陷入死循环。
   - 同时 `solve_pair` 仅依据平均 `is_persistent` 排序，未检查后一个子目标的首动作是否在前瞻意义下破坏前一个子目标。

---

## 2. 竞争假说与区分观测

- **`H_core_fix`（主假说）**：
  1. 在 `AuthorityGate::observe` 中将衰减系数按信息量重标定为 `g = 1.0 - (1.0 - GATE_GAMMA) * m`（`m = 1.0` 时与原 `0.97` 严格一致；小 `m` 时同步慢学慢忘，稳态有效样本量不再被小 `m` 压垮；同时 `|adv| <= 0.05` 仍零更新，CUSUM 失配撤回速度不变）；
  2. 在 `subgoal.rs` 增加只读的成熟父边因果否决（仅在 `s2` 对同一动作 `a` 存在强状态反事实 `>= 0.45` 且当前预测失败 `< 0.25` 时否决 `reqs=[]` 一步捷径或误差显著更差的同动作伪边，不伤及不同动作的 OR 备选支路）与 `solve_pair` 的前瞻保活排序（先做不会被后步动作踩坏的前提）。
  - **事前预测**：在全新未见种子 `8340..=8351` 的 `stage71h` 相同合同下，主线 `Mode::SpikingBinary` 的 Gate 1（`pulse6`）、Gate 2（`noisy_tv`）与 **Gate 3（`diamond_reroute`）全部过门**，且 **零** 噪声/雪花屏/`no_body` 权威泄漏，**零** `stage60/62/63b/64/70/71` 回归。
- **`H_inflation_risk`（安全竞争假说）**：
  - 时间重标定衰减 `g = 1 - 0.03*m` 可能导致弱随机涨落更易累积出假正权威，或拖慢断边/换体撤回速度。
  - **区分观测**：检查 `stage71h` 的 `noise_auth`、`tv_static_auth`、`active_no_body`（必须全 `0.0000`）、`bak_cur` 断边重爬（必须 `>= 9/12`）、以及 `stage62` 换体/噪声稳健性（必须保持 `5/5 PASS`）与 `stage63b` 断边撤回回归。
- **`H_or_collateral`（规划副作用竞争假说）**：
  - `subgoal.rs` 的因果否决可能误杀合法 OR 备选路径（如断边重爬或双路目标）。
  - **区分观测**：核对 `stage71h` Gate 3 Part B（断边重爬）、`stage63b`（主备路径切换）与新增 Sussman 冲突/OR 支路单元测试。

---

## 3. 明确范围外项（不在此轮修改）

- **刻意不修改 `ResidualRecruitZone` 的 ED `world.update_dark` 近似**（沿用已确认原则：行为已 `24/24` 逐拍动作零差，不把浮点逐 bit 相等当通用智能前置条件）。
- 对应处理：**保持原 Gate 4 判定标准不变、不放宽门限**；在 `8340..=8351` 报告中如实同时报告原 Gate 4（含严格 `ed_full` 内部槽数对齐）结果，以及行为级动作一致性 `action_diffs`、`ro`、`active_no_body`、`arcade_wb` 与 3 条 `ExpectedWall` 探针。

---

## 4. 冻结验收与回退线（针对全新未见种子 `8340..=8351`）

1. **主线 `Mode::SpikingBinary` 确诊目标**：
   - `S71H_nonperiodic_6step_pulse_chain_and_perm`：**PASS**（沿用原冻结门限：`>= 9/12`、`cur >= 16.0`、`cur >= rand + 12.0`、`cur >= flat + 12.0`、`blind_p1_4_max == 0`、`noise_auth < 0.05`）
   - `S71H_nonperiodic_noisy_tv_perm_and_exec_audit`：**PASS**（沿用原冻结门限：`>= 9/12`、`cur >= 24.0`、`tv_exec_late < 0.06`、`static_auth < 0.05`）
   - `S71H_nonperiodic_break_reroute_and_diamond_perm`：**PASS**（沿用原冻结门限：`>= 9/12` 联合通过、`dia_cur >= 16.0`、`dia_cur >= dia_flat + 6.0`、`dia_cur >= dia_norec + 6.0`、`ssa >= 0.65`、`p1 >= 0.85`、`bak_cur >= 14.0`、`bak_p1_4_max == 0`）
   - Gate 4 合同项：`action_diffs == 0`（`12/12`）、`ro == 12/12`、`active_no_body == 12/12`（全 `0.0000`）、`arcade_wb >= 0.50` 且 `diff == 0`、3 条 `ExpectedWall` 全 `0`（严格 `ed_full` 槽数子项如实报告，若失败保持失败）。
2. **既有回归零退化**：
   - 本地 `cargo test --workspace -j 2 -- --test-threads=1` 全绿（含新增 `AuthorityGate` 小优势连胜无假撤回、因果否决不误杀 OR、Sussman 冲突 `solve_pair` 单元测试）；
   - 远端既有回归 `stage62`（5/5 PASS）、`stage63b`（含 `ro=12/12`）、`stage71` 不退化。
3. **阴性结果处理与停止/回退线**：
   - 若安全红线（`noise_auth`、`tv_static_auth`、`active_no_body`、`ExpectedWall`、`stage62` 撤回）出现任何违规，**立即回退对应改动并停止**；
   - 若 Gate 3 仍在未见种子 `8340..=8351` 失败，**如实封存失败报告**，不调阈值、不挑种子、不反复在 `8340..=8351` 上刷改，按实证结论决定是否直接转入 Stage 8。
