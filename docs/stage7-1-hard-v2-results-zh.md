# Stage 7.1 硬审计补短板确诊结果与回退封存（`stage7-1-hard-v2`，`8340..=8351`）

- **对应冻结预注册**：[stage7-1-hard-v2-prereg-zh.md](stage7-1-hard-v2-prereg-zh.md)（提交 `2d605fc`）
- **原始结果 JSON**：[stage7-1-hard-v2-results.json](stage7-1-hard-v2-results.json)
- **JSON SHA-256**：`7118b9d0e1b6d30b07e8d26d607e76d1114150cc8d52b7492f67ce35f7fbc108`
- **验证种子**：全新未见 `8340..=8351`（12 个种子；耗时 `17.25s`，远端 32 线程，完成后已清空 `/tmp/isla-*` 并确认 **`REMOTE_CLEAN`**）
- **结论与处置**：**本轮候选失败并按预注册 §4 完整回退 `crates/` 至已验证基线 `16eae7f`（`8375941`）**；`8340..=8351` 永久封存为已查看种子，后续 Stage 8 确诊将使用全新未见种子 `8440..=8451`。

---

## 1. 验收结果（主线与对照严格分报，失败门如实保留）

### 主验收线：`Mode::SpikingBinary`（**0/4 PASS**）
| 验收门 | 结论 | 实测指标 |
|---|---|---|
| `S71H_nonperiodic_6step_pulse_chain_and_perm` | **FAIL** | `ok=3/12` \| `cur=5.8` vs `rand=0.1` vs `flat=0.1` vs `cyc4=0 (all_p1..4_max=0)` \| `chain=4.6` \| `n_mx=0.0000` \| `6.8 us/q` |
| `S71H_nonperiodic_noisy_tv_perm_and_exec_audit` | **FAIL** | `ok=5/12` \| `cur=15.8` vs `rand=0.8` vs `cyc4=0` \| `tv_exec=0.0095`, `tv_plan=0.0040` \| `static_mx=0.0000` |
| `S71H_nonperiodic_break_reroute_and_diamond_perm` | **FAIL** | `ok=0/12` \| `dia=18.1` vs `flat=9.8` vs `norec=4.3 (ssa=0.92)` \| `p1=1.00 -> bak=1.1` vs `rand=0.0` vs `cyc4=0` |
| `S71H_full_ed_state_parity_active_nobodystream_ro_and_walls` | **FAIL** | `ed_full=10/12` \| `ro=12/12` \| `active_no_body=12/12 (b=0.0000, s=0.0000, fc=0)` \| `arcade_wb=0.5983 (diff=0.000000)` |

- 3 条 `ExpectedWall` 探针全 `0`（`0/12`、`0/7200`、`0/12`）。

### 对照参考：`Mode::SparseScalar`（**0/4 PASS**，仅参考）
- `pulse6` FAIL（`4/12`, `7.7`）、`noisy_tv` FAIL（`2/12`, `12.9`）、`diamond_reroute` FAIL（`0/12`, `dia=20.7`, `bak=3.2`）、`ed_full_ro_nobody` FAIL（`ed_full=10/12`, `ro=12/12`, `active_no_body=12/12`, `arcade_wb=0.6217`）；3 条 `ExpectedWall` 全 `0`。

### 同期既有回归（触发回退线）
- `stage62`：`5/5 PASS`（两模式无退化）
- `stage63b`：主线退化为 **`3/4 PASS`**（`S63b_multislot_body_ABCA` 降至 `7/12 FAIL`；对照 `4/4 PASS`）
- `stage71`：主线严重退化为 **`1/5 PASS`**（`pulse6` `0/12`、`cur=0.2`；`noisy_tv` `5/12`；`diamond_reroute` `dia=22.3` 显著上升但 `bak=0.3` 崩盘）

---

## 2. 因果归因（历史种子 `8140` 事后核查）

在已查看的历史种子 `stage71/8140` 上核对 `CrossChannelConjZone` 成熟边与冻结规划轨迹，结论明确证实了预注册中的竞争假说 **`H_inflation_risk`（传递相关膨胀）**：

1. **`AuthorityGate` 改为 `g = 1.0 - (1.0 - GATE_GAMMA) * m` 引发滞后传递伪边成熟**：
   - 尽管纯随机噪声与 `no_body` 仍保持严格 `0.0000`，但小优势慢忘让在策略下的 **lag-2 传递相关边** 成熟到了高权威与极低误差：`ch1(ls=2) -> ch3`（`auth=0.935, br=3.40e-5`）、`ch3(ls=2) -> ch5`（`auth=0.673, br=7.42e-29`）。
   - 结果规划器直接选出跳步计划 `[(0,1), (1,1), (3,1), (5,1)]`（跳过 `ch2` 和 `ch4`），在 `s=[0,1,0,0,0,0]` 时直接按 `a=3` 失败，把原本 `10/12` 的 6 步脉冲链打崩成 `0/12`。
   - 同时慢忘也拖慢了 `stage63b` 换体 `ABCA` 的适应（主线退回 `7/12`）。
2. **`subgoal` 因果否决确实显著拉升了随机菱形**（`dia` 从 `v1` 的 `8.4` 升至 `18.1` SB / `20.7` SS，且 `stage71` 菱形 `22.3`），但在联合实验失败触发回退线后，严格遵守预注册 §4：**完整回退 `crates/` 至已验证基线 `16eae7f`**，不留未独立复验的残余核心改动，也不在 `8340..=8351` 上刷改调参。

## 3. 带入 Stage 8 的直接教训

- **不要放宽 `AuthorityGate` 对小优势的遗忘率**（`GATE_GAMMA = 0.97` 充当了极关键的“天然传递相关滤波器”，防住了策略诱导的 lag-2 捷径伪成熟）；
- 规划器若对同一动作存在近因 `ls=1` 与远因 `ls>=2` 竞争，必须显式以近因因果父边为主，不能仅靠全局 `brier_ema` 差值区分；
- 已按回退线将核心保持在完全通过审计与回归的 `16eae7f`，不再在离散匿名开关细枝末节上消耗轮次，直接转入 **Stage 8（拆掉手写 `right_half` 桥接、从匿名稀疏神经流中自主形成可迁移可撤回中间状态）**。
