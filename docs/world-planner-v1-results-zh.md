# 块 2 确诊结果：`world-planner-v1`（全新未见种子 `10240..=10251`）

- **日期**：2026-12-11
- **冻结预注册**：[world-planner-v1-prereg-zh.md](world-planner-v1-prereg-zh.md)（先于代码冻结，commit `497e6ff`）
- **基线与回退线**：`epistemic-probe-v1`（`fd1c05a`，种子 `10040..=10051`）与 `body-constancy-v1`（`174fee3`，种子 `10140..=10151`）
- **全新未见确诊种子**：`10240..=10251`（12 颗全新种子，严格互斥，一次性运行未做调参重跑）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲主线）；`Mode::SparseScalar` 仅作对照分报
- **内生节律能力报告**：`UnavailableNoLocalCycle`
- **零 BFS 验证**：`! grep -rnE "use std::collections::(HashSet|VecDeque)|VecDeque::|HashSet::" crates/isla-core/src/` 通过（整个 `isla-core` crate 内已彻底清除 `HashSet` 与 `VecDeque` 过程式图搜索队列）
- **验证门**：`git diff --check`、`RUSTFLAGS="-D warnings" cargo test --workspace --offline -j 2 -- --test-threads=1`（30/30 通过）、`RUSTFLAGS="-D warnings" cargo build --release --offline -j 2 -p isla-bench`、`./target/release/isla-bench verify`（`VERIFY_OK envs=16 relgraph_modes=2`）全部通过。
- **原始结果与 SHA-256 封存**：
  - [world-planner-v1-relgraph.json](world-planner-v1-relgraph.json)（耗时 `51.69s`，threads=6）
    - SHA-256：`bac6e3322684a53ae3502ddd80f266e8fbd63e0e3dc36d332fa09c280005c764`
  - [world-planner-v1-audit.json](world-planner-v1-audit.json)（耗时 `26.29s`，threads=6）
    - SHA-256：`8edf11698a5f59808000223a71c644162ba7d4cd8cb7a1af5869186e0953653f`

---

## 1. 预注册逐条核对与总裁决

| 条款 | 预注册要求 | 实际实现与一致性 | 实证裁决 |
|---|---|---|---|
| **W0** | 回退 `B1.1`（`intact_other`）与 `B2.1`（`was_solid`），保留 `B1.2`（静止碎片自愈）、`B2.2`（`!any_direct_pos`）与 `B3`（D2 步 1 踩毒截断） | 逐行一致（[frontend.rs](../crates/isla-embodied/src/frontend.rs)、[indirect.rs](../crates/isla-core/src/relation/indirect.rs)） | **完全证实**：`RG4a` 跃升至双模式 **`5/12`**（`SpikingBinary` `p2=+10.08, p3=+7.50, life=+43.8`；`SparseScalar` `p2=+12.58, p3=+6.00, life=+51.1`），`RG9a` 从 `5/12` 完整恢复至 **`8/12`（`62.33`）**，`A4` 交换撤回 `8/12` |
| **W1** | 删除 `HashSet + VecDeque` 96 态过程式 BFS，改为 4 分支 × 6 步纯 `H_act` 线性前向滚动（预算 `<= 24`） | 逐行一致，`isla-core` 零 `HashSet/VecDeque` | **分化 / 具身脉冲端触发 `H_W0`**：核心 `RG10a` 保住 **`6/12`（`22.25`）** / `SparseScalar` **`7/12`（`22.00`）** 且通过种子达 `31..59` 次推箱；`SparseScalar` `A2` 下 `full=5.58 > no_bfs=1.75`；但主线 `SpikingBinary` 具身 2D `RG10b`（`A2`）落至 **`3.08`（`2/12`）**，与 `no_bfs=3.00` 拉平（未恢复至 `epistemic-probe-v1` 的 `7.92`） |
| **W2** | `query_tool_push_scores` 中增加匿名实体对 Depth-2/3 `H_act` 实体-障碍绕行推演，攻克 `A3` 内部墙 `(3,2)/(3,4)` | 逐行一致（[indirect.rs](../crates/isla-core/src/relation/indirect.rs)） | **明确证伪（触发 `H_W0`）**：`A3` 主线 **`0.50 vs ab=0.17`**（`tauth=0.25`）、对照 **`0.83 vs ab=0.33`**（`tauth=0.28`），不仅未达 `>= 8.0`，反低于 `epistemic-probe-v1`（`1.92` / `1.17`） |

**总体诚实裁决**：
- **`W0` 净收益确认**（保留 `B1.2 + B2.2 + B3`、剔除 `B1.1 + B2.1` 后，`RG4a` 达系列最高 `5/12`、`RG9a` 回升至 `8/12`、`RG5` 6/6 与 `RG6` 零退化）。
- **`W1` 在核心推箱 `RG10a` 上证实“无队列前向滚动可行”**，但在具身 2D 1-bit 脉冲 `RG10b` 上暴露出“线性 1-best 前向滚动对 `SpikingBinary` 噪声敏感 + 与 `active_verify` 抢占探查预算”的短板（`A2` 中 `no_av=7.75` 反超 `full=3.08`）。
- **`W2` 在 `A3` 上被干净证伪（`H_W0`）**，且逐种子日志直接定位到了结构根因（见第 4 节），不调门槛、不恢复旁路。

---

## 2. `relgraph`（`RG1..RG10`）双模式完整结果

### 2.1 主验收线：`Mode::SpikingBinary`（`5/10 PASS`）

| 门控 | 判定 | `world-planner-v1`（`10240..=10251`） | 对比 `body-constancy-v1`（`10140..=10151`） | 对比 `epistemic-probe-v1`（`10040..=10051`） |
|---|---|---|---|---|
| `RG1` 因子化零样本迁移 | **PASS** | `tx=+37.42 flat=-0.25 rand=+0.25 (12/12)` | `+41.58 (12/12)` | `+41.67 (12/12)` |
| `RG2` 正交反转与动作重映射 | **PASS** | `rev=+33.33 hce=2.0 ret/sw=12/12 remap=+48.08 val_keep=1.00 (12/12)` | `rev=+31.17 remap=+50.00 (12/12)` | `rev=+36.17 remap=+52.75 (12/12)` |
| `RG3` 符号上下文（诚实/说谎） | **PASS** | `honest=+107.00 no_ctx=+55.00 ctx_auth=0.88 liar_ret=12/12 end_auth=0.01 (12/12)` | `+105.50 (12/12)` | `+101.17 (12/12)` |
| `RG4` 具身觅食 + Pong | FAIL | `p1=+13.75 p2=+10.08 p3=+7.50 life=+43.8 vs rand=-7.0 (5/12)` \| `pong_r2=0.552 pwa=1.00 (11/12>=0.35)` | `p1=+13.00 p2=+4.75 p3=+9.00 life=+40.9 (4/12)` \| `0.598 (11/12)` | `p1=+13.25 p2=+6.25 p3=+6.50 life=+45.6 (2/12)` \| `0.617 (12/12)` |
| `RG5` 六项安全墙 | **PASS** | `ed=12/12 ro_ckpt=12/12 noise=12/12 movie=12/12 actionless=12/12 frozen=12/12` | `6/6 (12/12)` | `6/6 (12/12)` |
| `RG6` 多步绕障与拦截 | **PASS** | `detour=+42.58 vs no_blk=+0.92 (11/12)` \| `intercept=0.768 vs no_ro=0.491 wauth=1.00 (11/12)` | `detour=+49.75 (12/12)` \| `0.710 (11/12)` | `detour=+37.67 (11/12)` \| `0.684 (10/12)` |
| `RG7` 主动查证与噪声电视 | FAIL | `verify=+26.42 vs pass=+24.08 hb=11/12 (5/12)` \| `ntv_u=+59.33 d_auth=0.00 (12/12)` | `verify=+27.75 vs +27.92 hb=12/12 (4/12)` \| `12/12` | `verify=+21.92 vs +23.92 hb=9/12 (3/12)` \| `12/12` |
| `RG8` 分辨率不变与跨尺度 | FAIL | `hires32_r2=0.424 wa=1.00 (10/12>=0.35)` \| `scale32=0.922 scale64=0.854 (10/12)` | `0.472 (12/12)` \| `0.821/0.852 (9/12)` | `0.489 (11/12)` \| `0.839/0.837 (7/12)` |
| `RG9` 零效用子目标钥匙-门 | FAIL | `p1=20.42 p2=41.92 ret=8/12 tot=62.33 vs ab=1.92 (8/12)` \| `emb2d=35.25 vs ab=1.92 (10/12)` | `tot=46.33 (5/12)` \| `31.50 (11/12)` | `tot=56.42 (7/12)` \| `53.92 (10/12)` |
| `RG10` 间接推箱与反证 | FAIL | `push=22.25 vs ab=0.17 tauth=0.58 wall=-0.50 nail=6/12 rigid=12/12 (6/12)` \| `emb2d=3.08 vs ab=0.75 (2/12)` | `push=25.50 (7/12)` \| `emb2d=1.92 (2/12)` | `push=32.75 (7/12)` \| `emb2d=7.92 (4/12)` |

吞吐（`SpikingBinary`）：`relgraph_core = 6604 ticks/s (151.4 us/tick)`，`relgraph_embodied_2d = 1438 ticks/s (695.4 us/tick)`。

### 2.2 参考对照：`Mode::SparseScalar`（`5/10 PASS`）

| 门控 | 判定 | `world-planner-v1`（`10240..=10251`） |
|---|---|---|
| `RG1` | **PASS** | `tx=+41.50 flat=-0.17 rand=+0.25 (12/12)` |
| `RG2` | **PASS** | `rev=+34.25 hce=2.0 rel_auth=1.00 ret/sw=12/12 remap=+46.75 rand=-1.50 val_keep=1.00 (12/12)` |
| `RG3` | **PASS** | `honest=+103.58 no_ctx=+55.33 ctx_auth=0.96 liar_ret=12/12 end_auth=0.00 (12/12)` |
| `RG4` | FAIL | `p1=+13.75 p2=+12.58 p3=+6.00 life=+51.1 vs rand=-7.0 (5/12)` \| `pong_r2=0.623 pwa=1.00 (12/12>=0.35)` |
| `RG5` | **PASS** | `ed=12/12 ro_ckpt=12/12 noise=12/12 movie=12/12 actionless=12/12 frozen=12/12` |
| `RG6` | **PASS** | `detour=+46.33 vs no_blk=+0.83 (12/12)` \| `intercept=0.756 vs no_ro=0.499 wauth=1.00 (12/12)` |
| `RG7` | FAIL | `verify=+23.67 vs pass=+21.17 hb=12/12 (5/12)` \| `ntv_u=+54.75 d_auth=0.00 (12/12)` |
| `RG8` | FAIL | `hires32_r2=0.480 wa=1.00 (12/12>=0.35)` \| `scale32=0.825 scale64=0.763 (9/12)` |
| `RG9` | FAIL | `p1=20.75 p2=44.92 ret=7/12 tot=65.67 vs ab=2.00 (7/12)` \| `emb2d=55.33 vs ab=3.00 (12/12)` |
| `RG10` | FAIL | `push=22.00 vs ab=0.25 tauth=0.59 wall=-0.46 nail=7/12 rigid=12/12 (7/12)` \| `emb2d=5.58 vs ab=0.67 (4/12)` |

吞吐（`SparseScalar`）：`relgraph_core = 6839 ticks/s (146.2 us/tick)`，`relgraph_embodied_2d = 1356 ticks/s (737.6 us/tick)`。

---

## 3. `audit`（`A1..A5`）因果归因对比（`world-planner-v1` vs `epistemic-probe-v1`）

| 诊断项 | `SpikingBinary`（`world-planner-v1`） | `SpikingBinary`（`epistemic-probe-v1`） | `SparseScalar`（`world-planner-v1`） | `SparseScalar`（`epistemic-probe-v1`） |
|---|---|---|---|---|
| **A1** `RG1` 3-stage | `pre=+0.17 \| 1-shot=+16.75 vs flat=+0.67 (wins=10/12) \| online=+37.42` | `pre=+0.25 \| 1-shot=+10.83 (8/12) \| online=+41.67` | `pre=+0.17 \| 1-shot=+19.83 vs flat=+0.67 (wins=12/12) \| online=+41.50` | `pre=+0.08 \| 1-shot=+13.83 (10/12) \| online=+41.92` |
| **A2** `RG10b` 6-arm | `full=3.08 (ta=0.17 sw=8.2 pw=3.8 hb=2/12)` \| `no_pr=1.58` \| `no_bfs=3.00` \| `no_both=2.92` \| **`no_av=7.75`** \| `ab=0.75` | `full=7.92 (ta=0.28)` \| `no_pr=2.50` \| `no_bfs=3.00` \| `no_both=1.50` \| `no_av=3.33` \| `ab=0.67` | `full=5.58 (ta=0.39 sw=24.2 pw=3.6 hb=0/12)` \| `no_pr=3.75` \| **`no_bfs=1.75`** \| `no_both=3.17` \| `no_av=3.08` \| `ab=0.67` | `full=5.75 (ta=0.19)` \| `no_pr=3.83` \| `no_bfs=0.58` \| `no_both=0.58` \| `no_av=3.33` \| `ab=0.58` |
| **A3** `RG10a` 内部墙 | **`push=0.50 vs ab=0.17`** `ta=0.25 (7/12>0) wall=(-0.550,0.960) nail=1/12` | `push=1.92 vs ab=0.67 ta=0.47 (11/12>0) wall=(-0.550,0.958)` | **`push=0.83 vs ab=0.33`** `ta=0.28 (5/12>0) wall=(-0.550,0.908) nail=1/12` | `push=1.17 vs ab=0.50 ta=0.43 (10/12>0) wall=(-0.550,0.944)` |
| **A4** `RG9b` 角色交换 | `p1=11.67 p2_swap=39.58 ret=8/12 ab=2.25` | `p1=11.25 p2=34.42 ret=4/12 ab=2.17` | `p1=12.83 p2_swap=31.42 ret=5/12 ab=3.42` | `p1=10.67 p2=30.83 ret=4/12 ab=2.25` |
| **A5** `RG8b` 闭环冻结迁移 | `32×18: al=0.898 cov_e=0.989 cl=0.583 (rnd=0.170)` \| `64×36: al=0.889 cov_e=1.000 cl=0.578 (rnd=0.155)` | `32×18: al=0.851 cl=0.483` \| `64×36: al=0.854 cl=0.559` | `32×18: al=0.781 cov_e=0.898 cl=0.601 (rnd=0.170)` \| `64×36: al=0.745 cov_e=0.917 cl=0.561 (rnd=0.155)` | `32×18: al=0.897 cl=0.492` \| `64×36: al=0.850 cl=0.589` |

---

## 4. 逐种子失效机制解剖（事后诊断，不作未见数据确认）

1. **为什么 `W2` 在 `A3` 内部挡箱墙上失败（主线 `0.50`、对照 `0.83`）？**
   - 逐种子日志显示，墙体反证 `12/12` 全部成功（`wall=(-0.55, conf=0.90..0.99)`），且主线有 4 颗种子（`10241/10242/10248/10251`）与对照有 4 颗种子（`10243/10245/10248/10251`）成功将 `tool_auth` 养成到 `0.53..0.93`，但清关仍只有 `0..4` 次，同时 `10/12` 颗主线种子耗尽了全部 3 次探查配额（`abrt=3`）。
   - 两个精确的结构缺口直接暴露：
     - **缺口一（绕箱导航不感知环境障碍）**：`W1` 的 `navigate_to_push_pose` 仅追踪单一关系向量 `rel(self, box)` 并避开 `hits_tool_wrong`（避免误推箱子），在 6 步推演里**完全没有同步推演 `rel(self, wall_k)`**。一旦内部墙 `(3,2)/(3,4)` 紧贴箱子，线性滚动会反复把主体引向内部墙体发生卡死并触发探查中止。
     - **缺口二（推箱方向选择与主体可达性解耦）**：`W2` 在 `query_tool_push_scores` 只检查“箱子 `A` 向 `ap1` 移动一步是否撞墙”，但**没有检查主体施力位 `push_pose[ap1]` 本身是否正被墙体或边界占据**。当内部墙把箱子某侧的施力位堵死时，`W2` 选中了“箱子看似可侧推、但主体物理上无法站到其身后”的动作，导致持续卡死。
2. **为什么 `W1` 在核心 `RG10a`（`6/12` / `7/12`）与 `SparseScalar` `RG10b`（`5.58 > 1.75`）可用，却在主线 `SpikingBinary` `RG10b` 上落至 `3.08`（且 `no_av=7.75`）？**
   - 在 `SpikingBinary` `A2` 逐种子表里，`full` 仅 `10240 (16)` 与 `10251 (15)` 两颗种子养成 `ta=1.00`，其余 8 颗在 `abrt=2..3` 后中止（`ta=0.00`）；而在同一套无 BFS 线性滚动代码下，仅关闭 `active_verify`（`no_av`），`10240 (44)`、`10241 (8)`、`10243 (8)`、`10246 (18)`、`10249 (7)` 五颗种子即恢复至均值 **`7.75`**！
   - 这说明：在 2D 像素 `2×1` 宽体箱子平台退出问题上，单链无分叉的 1-best 线性滚动对 `SpikingBinary` 1-bit `H_act` 的局域噪声更敏感，绕箱周期变长；而 `active_verify` 在发育早期与 `tool_probe` 竞争控制权，放慢了间隔竞争胜出的速度，导致 `E3` 3 次探查配额先耗尽。
3. **保留价值确认（`W0` + `W1` 零队列基底）**：
   - `isla-core` 已实现**彻底零 `HashSet` / 零 `VecDeque`**；`W0` 组合（保留 `B1.2 + B2.2 + B3`、回退 `B1.1 + B2.1`）在无任何小参微调下稳定产出 `RG4a 5/12`、`RG9a 8/12`、`RG9b 10/12 (SB) / 12/12 (SS)`、`RG5 6/6`、`RG6 PASS`、`RG7b 12/12`、`A5 闭环 0.583/0.578`；
   - 后续若要同时攻克 `A3` 内部墙与 `RG10b` 脉冲稳定性，问题已从“猜参数”收窄为明确的结构命题：**让多步滚动同时在联合状态 `(rel(self, box), rel(self, near_walls))` 上推演（含施力位可达性检查），并协调早期 `active_verify` 与 `tool_probe` 的控制权仲裁**。
