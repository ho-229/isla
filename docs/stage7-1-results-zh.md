# Stage 7.1 (`stage7-1-v1`) 确诊实验结果（`8040..=8051`）

- **对应冻结预注册**：[stage7-1-prereg-zh.md](stage7-1-prereg-zh.md)（提交 `93f6a16`）
- **原始结果 JSON**：[stage7-1-results.json](stage7-1-results.json)
- **JSON SHA-256**：`d40030c74e4f411a8b8859d54067571d78dba7c3304f0e5a2da508be274155cd`
- **验证种子**：全新未见 `8040..=8051`（12 个种子；耗时 `18.96s`，远端 32 线程，完成后已清空 `/tmp/isla-s71` 并确认 `REMOTE_CLEAN`）
- **代码边界**：`isla-core = 5,998 LOC`（满足 `≤ 6,000`），单 `pub struct Agent`，受保护模块与 `stage1..stage70.rs`、`docs/stage7-0-*` 均保持 `0 bytes diff`；本地 `36/36` 单元测试与 `VERIFY_OK` 全部通过。

---

## 1. 验收门总表（主线与对照严格分报，失败门如实保留）

### 主验收线：`Mode::SpikingBinary`（**2/5 PASS**）

| 验收门 | 结论 | 关键指标（均值 / 逐种子通过数） |
|---|---|---|
| `S71_autonomous_6step_pulse_chain_exponential_wall` | **FAIL** | `ok=0/12` \| `cur=0.0` vs `rand=0.1` vs `flat=0.1` \| `chain=0.0` |
| `S71_hard_and_passive_noisy_tv_immunity` | **PASS** | **`ok=11/12`** \| **`cur=47.2` vs `rand=0.3`（157×）** \| **`tv_late=0.0086`** \| **`static_auth=0.0000`**（11/12 种子打出 `48–56` 收益且零雪花屏权威） |
| `S71_multimodal_2d_stream_active_curiosity` | **FAIL** | `ok=0/12` \| `full=12.5` vs `rand=6.8` vs `nobridge=7.3` \| **`b0->c0=0.75`（12/12 `≥ 0.50`！）**（`8051=32, 8045=29`，但高速拿奖导致 `step_env` 瞬移重置把 `body_auth` 打落到 `0.28–0.60`） |
| `S71_live_and_diamond_and_break_reroute` | **FAIL** | `ok=0/12` \| `dia=13.5` vs `flat=13.8` vs `norec=11.4 (c4=0.83)` \| `p1=1.00 -> bak=0.0 vs 0.1` |
| `S71_ed_parity_ro_ckpt_no_body_and_walls` | **PASS** | **`ed=12/12`** \| **`ro=12/12`** \| **`no_body=12/12 (mx=0.0000，累计 468/468)`** \| **`arcade_wb=0.4673 (diff=0.000000)`** |

- **3 条诚实边界探针（`ExpectedWall`）**：
  - `S71_zero_utility_no_utility_goal_wall`：`false_plans = 0/12`（好奇绝不捏造效用目标）
  - `S71_pure_noise_zero_curiosity_plan_wall`：`false_plans = 0 / 7,200`（纯噪声流严格零锁定）
  - `S71_frozen_learn_false_zero_curiosity_wall`：`visit_deltas = 0/12`（`learn=false` 严格零更新）

### 对照参考：`Mode::SparseScalar`（**2/5 PASS**，仅作参考，不替代主线）

| 验收门 | 结论 | 关键指标 |
|---|---|---|
| `S71_autonomous_6step_pulse_chain_exponential_wall` | **FAIL** | `ok=1/12` \| `cur=2.6` vs `rand=0.1` vs `flat=0.1` |
| `S71_hard_and_passive_noisy_tv_immunity` | **PASS** | `ok=11/12` \| `cur=46.8` vs `rand=0.3` \| `tv_late=0.0036` \| `static_auth=0.0000` |
| `S71_multimodal_2d_stream_active_curiosity` | **FAIL** | `ok=0/12` \| `full=11.7` vs `rand=9.5` vs `nobridge=6.8` \| `b0->c0=0.82` |
| `S71_live_and_diamond_and_break_reroute` | **FAIL** | `ok=0/12` \| `dia=18.3` vs `flat=12.1` vs `norec=11.4 (c4=0.83)` \| `p1=1.00 -> bak=1.9 vs 0.1` |
| `S71_ed_parity_ro_ckpt_no_body_and_walls` | **PASS** | `ed=12/12` \| `ro=12/12` \| `no_body=12/12 (mx=0.0000)` \| `arcade_wb=0.4917 (diff=0.000000)` |

- 3 条 `ExpectedWall` 探针全 `0`。

---

## 2. 初步实证亮点与待定位问题

1. **已获得决定性证据**：Gate 2 证明子目标脚手架驱动的认知好奇可在被动噪声 + 可控 Hard Noisy TV 同时存在时，对雪花屏实现 `0.0000` 权威与 `0.86%` 后半程占用，同时把 4 步脉冲链从随机探索的 `0.3` 推升至 **`47.2`（157×）**；Gate 3 证明主动好奇把跨模态 `b0 -> c0` 的成熟率推升至 **`12/12`**（此前 Stage 7 `v2` 仅 5/12）；Gate 5 验证 `ed=12/12` 精确等价修复生效。
2. **待在已查看种子 `8040` 上定位**：为何 4 步脉冲链（Gate 2）打出 157×，而 6 步脉冲链（Gate 1 / 4B）在 `2,400` / `1,400` 拍内未爬到第 6 阶；Gate 3 高速触发 `fire` 后的无 `reconnect` 瞬移如何打落 `body_auth`；以及 Gate 4A 中 `dia_cur` 为何在 `c4_ssa=1.0` 的部分种子上偏低。定位完毕后冻结 `stage7-1-v2` 预注册（全新未见种子 `8140..=8151`，零阈值放松）。
