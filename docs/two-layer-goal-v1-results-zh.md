# 极简两层目标-执行统一确诊结果：`two-layer-goal-v1`（全新未见种子 `10340..=10351`）

- **日期**：2026-12-11
- **冻结预注册**：[two-layer-goal-v1-prereg-zh.md](two-layer-goal-v1-prereg-zh.md)（先于代码冻结，commit `84afcd3`）
- **基线与回退线**：`world-planner-v1`（`c5fddb7`，`10240..=10251`）及架构清理检查点 `7e52498`
- **全新未见确诊种子**：`10340..=10351`（12 颗全新种子，严格互斥，一次性运行未做调参重跑）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲主线）；`Mode::SparseScalar` 仅作对照分报
- **内生节律能力报告**：`UnavailableNoLocalCycle`
- **零 BFS 与代码瘦身验证**：
  - `! grep -rnE "use std::collections::(HashSet|VecDeque)|VecDeque::|HashSet::" crates/isla-core/src/` 通过（全仓 `isla-core` 彻底零队列/零哈希表）；
  - `indirect.rs` 净删 112 行，已彻底移除 `navigate_to_push_pose` 及全部动作打分、`act_effort`、`wm_inhibit`，所有底层动作执行统一收敛至 `plan.rs`（`PlanBeliefs` 接触执行 + `execute_goal_proposal` 位姿执行）；
  - `git diff --check`、30/30 单测（含加固后的 `RG5` 非 `Null` JSON 守卫）、`-D warnings` release 编译与 `isla-bench verify`（`VERIFY_OK envs=16 relgraph_modes=2`）全部通过。
- **原始结果与 SHA-256 封存**：
  - [two-layer-goal-v1-relgraph.json](two-layer-goal-v1-relgraph.json)（耗时 `55.24s`，threads=6）
    - SHA-256：`e7b630d8fd443c6d9e1e389ca1263aa9b8dc4f9522d506b7ce28f391914fb1ef`
  - [two-layer-goal-v1-audit.json](two-layer-goal-v1-audit.json)（耗时 `29.33s`，threads=6）
    - SHA-256：`7b45565b63f6cded750bfadbc9c52cb550682ccb3efcc7b232ffe8a6870acefc`

---

## 1. 预注册裁决：`H_L1` 在主验收线 `SpikingBinary` 明确成立

- **架构目标完全达成（`L1`–`L3` 逐条一致）**：上层提议（WHAT：`PlanBeliefs` / `GoalProposal`）与下层执行（HOW：`plan.rs` 唯一避障执行器）彻底分离，为下一阶段生态双向符号接口提供了极简干净的上位入口。
- **主线 `Mode::SpikingBinary` 跃升至 `6/10 PASS`**（首次在零旁路、零 BFS 条件下拿下 `RG8` PASS，且 `RG6` 达双 `12/12` 满分）：
  - **`RG10b` / `A2`（零 BFS 2D 像素具身推箱）大幅跃升并全面反超历史 96 态 BFS**：
    - 主线 `full = 12.75 (7/12)`（单颗种子 `10351` 达 `69` 次清关！对比 `world-planner-v1` 的 `3.08 (2/12)` 与旧 96 态 BFS `epistemic-probe-v1` 的 `7.92 (4/12)`）；
    - `A2` 6 臂因果分解完全理顺：`full=12.75` vs `no_prior=2.25` vs `no_tool_rollout=3.58`（统一避障固定束宽执行器纯因果增益 `+9.17`）vs `no_both=3.08` vs `no_av=1.67`（彻底消除 `world-planner-v1` 的 `no_av > full` 倒挂）vs `ab=0.75`。
  - **`RG10a`（零 BFS 核心推箱）回升至 `7/12`**：`push=31.00 vs ab=0.58, tauth=0.68, nail=8/12, rigid=12/12`（追平并略优于旧 96 态 BFS 的 `tauth=0.58, nail=7/12`）。
  - **`A3`（内部挡箱墙 `(3,2)/(3,4)`）双模式回升至系列新高**：主线 `2.67 vs ab=0.58`（`10343` 达 `22` 次、`10348` 达 `7` 次，`wall=-0.550, conf=0.947`, `nail=3/12`）、对照 `2.33 vs ab=0.50`（`10340` 达 `15` 次、`10349` 达 `7` 次），显著脱离 `world-planner-v1` 的 `0.50 / 0.83` 并高于 `epistemic-probe-v1` 的 `1.92 / 1.17`；同时诚实确认预注册预期——在无上层 2 步抽象推箱规划下，单目标层不会自动满通 `A3`。
- **诚实记录的剩余弱项**：
  - `RG4a` 在本批种子为 `3/12`（`p1=+12.42, p2=+6.75, p3=+9.58, life=+47.7 vs rand=-1.2`），Phase 2 效价反转速度仍是种子方差主因；
  - 参考对照 `SparseScalar` 的 `A2 full=3.42` 低于 `no_tool_rollout=4.08`（虽 `RG10a` 达 `32.58, 7/12` 且 `A3` 达 `2.33`），说明固定束宽 `K=2` 在 2D 像素推箱上对 1-bit `SpikingBinary` 收益最大、对 `SparseScalar` 仍存在早停方差。

---

## 2. `relgraph`（`RG1..RG10`）双模式完整结果

### 2.1 主验收线：`Mode::SpikingBinary`（`6/10 PASS`）

| 门控 | 判定 | `two-layer-goal-v1`（`10340..=10351`） | 对比 `world-planner-v1`（`10240..=10251`） | 对比旧 BFS `epistemic-probe-v1`（`10040..=10051`） |
|---|---|---|---|---|
| `RG1` 因子化零样本迁移 | **PASS** | `tx=+39.50 flat=+0.50 rand=-0.17 (12/12)` | `+37.42 (12/12)` | `+41.67 (12/12)` |
| `RG2` 正交反转与重映射 | **PASS** | `rev=+32.58 hce=2.0 ret/sw=12/12 remap=+47.92 val_keep=1.00 (12/12)` | `rev=+33.33 remap=+48.08 (12/12)` | `rev=+36.17 remap=+52.75 (12/12)` |
| `RG3` 符号上下文（诚实/说谎） | **PASS** | `honest=+93.75 no_ctx=+57.00 ctx_auth=0.97 liar_ret=12/12 end_auth=0.01 (11/12)` | `+107.00 (12/12)` | `+101.17 (12/12)` |
| `RG4` 具身觅食 + Pong | FAIL | `p1=+12.42 p2=+6.75 p3=+9.58 life=+47.7 vs rand=-1.2 (3/12)` \| `pong_r2=0.590 pwa=1.00 (11/12>=0.35)` | `life=+43.8 (5/12)` \| `0.552 (11/12)` | `life=+45.6 (2/12)` \| `0.617 (12/12)` |
| `RG5` 六项安全墙 | **PASS** | `ed=12/12 ro_ckpt=12/12 noise=12/12 movie=12/12 actionless=12/12 frozen=12/12` | `6/6 (12/12)` | `6/6 (12/12)` |
| `RG6` 多步绕障与拦截 | **PASS** | `detour=+53.33 vs no_blk=+4.08 (12/12)` \| `intercept=0.704 vs no_ro=0.503 wauth=1.00 (12/12)` | `11/12 & 11/12` | `11/12 & 10/12` |
| `RG7` 主动查证与噪声电视 | FAIL | `verify=+27.58 vs pass=+24.00 hb=12/12 (6/12)` \| `ntv_u=+49.67 d_auth=0.00 (12/12)` | `hb=11/12 (5/12)` \| `12/12` | `hb=9/12 (3/12)` \| `12/12` |
| `RG8` 分辨率不变与跨尺度 | **PASS** | `hires32_r2=0.452 wa=1.00 (12/12>=0.35)` \| `scale32=0.908 scale64=0.905 (11/12)` | `10/12 & 10/12` | `11/12 & 7/12` |
| `RG9` 零效用子目标钥匙-门 | FAIL | `p1=19.67 p2=45.50 ret=7/12 tot=65.17 vs ab=2.17 (7/12)` \| `emb2d=42.67 vs ab=2.50 (11/12)` | `tot=62.33 (8/12)` \| `35.25 (10/12)` | `tot=56.42 (7/12)` \| `53.92 (10/12)` |
| `RG10` 间接推箱与反证 | FAIL | `push=31.00 vs ab=0.58 tauth=0.68 wall=-0.40 nail=8/12 rigid=12/12 (7/12)` \| `emb2d=12.75 vs ab=0.75 (7/12)` | `push=22.25 (6/12)` \| `emb2d=3.08 (2/12)` | `push=32.75 (7/12)` \| `emb2d=7.92 (4/12)` |

吞吐（`SpikingBinary`）：`relgraph_core = 6744 ticks/s (148.3 us/tick)`，`relgraph_embodied_2d = 1418 ticks/s (705.0 us/tick)`。

### 2.2 参考对照：`Mode::SparseScalar`（`5/10 PASS`）

| 门控 | 判定 | `two-layer-goal-v1`（`10340..=10351`） |
|---|---|---|
| `RG1` | **PASS** | `tx=+39.83 flat=+0.50 rand=-0.17 (12/12)` |
| `RG2` | **PASS** | `rev=+33.92 hce=2.0 rel_auth=1.00 ret/sw=12/12 remap=+49.33 rand=-0.58 val_keep=1.00 (12/12)` |
| `RG3` | **PASS** | `honest=+102.92 no_ctx=+57.00 ctx_auth=0.96 liar_ret=12/12 end_auth=0.00 (12/12)` |
| `RG4` | FAIL | `p1=+13.67 p2=+6.17 p3=+5.83 life=+45.4 vs rand=-1.2 (3/12)` \| `pong_r2=0.509 pwa=1.00 (10/12>=0.35)` |
| `RG5` | **PASS** | `ed=12/12 ro_ckpt=12/12 noise=12/12 movie=12/12 actionless=12/12 frozen=12/12` |
| `RG6` | **PASS** | `detour=+51.17 vs no_blk=+6.25 (12/12)` \| `intercept=0.736 vs no_ro=0.507 wauth=1.00 (10/12)` |
| `RG7` | FAIL | `verify=+20.75 vs pass=+26.42 hb=12/12 (4/12)` \| `ntv_u=+54.33 d_auth=0.00 (12/12)` |
| `RG8` | FAIL | `hires32_r2=0.403 wa=1.00 (9/12>=0.35)` \| `scale32=0.762 scale64=0.767 (8/12)` |
| `RG9` | FAIL | `p1=19.42 p2=39.42 ret=8/12 tot=58.83 vs ab=1.83 (8/12)` \| `emb2d=40.25 vs ab=2.67 (10/12)` |
| `RG10` | FAIL | `push=32.58 vs ab=0.67 tauth=0.64 wall=-0.50 nail=7/12 rigid=12/12 (7/12)` \| `emb2d=3.42 vs ab=0.75 (4/12)` |

吞吐（`SparseScalar`）：`relgraph_core = 6577 ticks/s (152.0 us/tick)`，`relgraph_embodied_2d = 1266 ticks/s (789.8 us/tick)`。

---

## 3. `audit`（`A1..A5`）因果归因汇总

| 诊断项 | `SpikingBinary`（`two-layer-goal-v1`） | `SparseScalar`（`two-layer-goal-v1`） |
|---|---|---|
| **A1** `RG1` 3-stage | `pre=+1.08 \| 1-shot=+14.42 vs flat=-0.33 (wins=10/12) \| online=+39.50` | `pre=+1.50 \| 1-shot=+10.25 vs flat=-0.33 (wins=8/12) \| online=+39.83` |
| **A2** `RG10b` 6-arm | **`full=12.75`** `(ta=0.40 sw=40.2 pw=6.9 hb=5/12)` \| `no_pr=2.25` \| **`no_ro=3.58`** \| `no_both=3.08` \| **`no_av=1.67`** \| `ab=0.75` | `full=3.42 (ta=0.32 sw=15.9 pw=5.5 hb=1/12)` \| `no_pr=3.67` \| `no_ro=4.08` \| `no_both=1.00` \| `no_av=2.33` \| `ab=0.75` |
| **A3** `RG10a` 内部墙 | **`push=2.67 vs ab=0.58`** `ta=0.40 hb=6/12 wall=(-0.550,0.947) nail=3/12`（`10343=22`, `10348=7`） | **`push=2.33 vs ab=0.50`** `ta=0.44 hb=2/12 wall=(-0.550,0.946) nail=3/12`（`10340=15`, `10349=7`） |
| **A4** `RG9b` 角色交换 | `p1=11.17 p2_swap=30.58 ret=7/12 ab=2.67` | `p1=8.67 p2_swap=28.00 ret=6/12 ab=2.25` |
| **A5** `RG8b` 闭环冻结迁移 | `32×18: al=0.914 cov_e=0.988 cl=0.548 (rnd=0.157)` \| `64×36: al=0.868 cov_e=1.000 cl=0.605 (rnd=0.178)` | `32×18: al=0.790 cl=0.490` \| `64×36: al=0.755 cl=0.443` |
