# 独立审计 P0 清算与因果归因拆解报告：`audit-cleanup-v1`

- **日期**：2026-12-11
- **依据审计**：[codex-audit-relgraph-v6-v2-zh.md](codex-audit-relgraph-v6-v2-zh.md)（审计对象 `b3aaae3` / tag `relgraph-v6-v2`）
- **冻结预注册**：[audit-cleanup-v1-prereg-zh.md](audit-cleanup-v1-prereg-zh.md)（commit `353fd4a`，先于所有代码改动冻结）
- **全新未见确诊种子**：**`9840..=9851`**（12 颗全新种子，仅一次性运行，零回改重跑）
- **内生节律能力报告**：`UnavailableNoLocalCycle`（未引入网络自产生 theta/local cycle）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲）；`Mode::SparseScalar` 仅作参考对照分报
- **封存原始数据与 SHA-256**：
  - [audit-cleanup-v1-relgraph.json](audit-cleanup-v1-relgraph.json)：`2a0e2ca87c2715568dab9a5c541a72358b12e306ca38c80558194296d8bdc8d5`
  - [audit-cleanup-v1-results.json](audit-cleanup-v1-results.json)：`80f1223ca15d1a03f2985166d4915fb691d3e706266fc8844ffcb6786529635c`
- **确诊前工程验证**：`git diff --check` 通过；`RUSTFLAGS="-D warnings" cargo test --workspace --offline -j 2 -- --test-threads=1` **30/30 PASS**（`isla-core` 15/15、`isla-embodied` 10/10、`isla-bench` 5/5）；`RUSTFLAGS="-D warnings" cargo build --release --offline -j 2 -p isla-bench` 零告警；`./target/release/isla-bench verify` 输出 `VERIFY_OK envs=16 relgraph_modes=2`。

---

## 1. 预注册逐条一致性自查（响应 Codex P0-4）

本轮全部代码改动与 [audit-cleanup-v1-prereg-zh.md](audit-cleanup-v1-prereg-zh.md) 逐条核对如下，**无任何隐式阈值修改、公式漂移或门槛下调**：

| 预注册条款 | 实现位置 | 一致性核查 |
|---|---|---|
| C1.1：删 `n_eval == 0` 伪胜；`et + 0.05 < en` 才写 `push_pose/tool_mem/solid_mem` | `crates/isla-core/src/relation/indirect.rs` (`update_indirect_tool_step`) | 严格一致 |
| C1.2：`has_tool_ready` 与 `query_tool_push_scores` 严格要求 `t_auth >= 0.10`；线性发育权重；`RelPlan.authority` 如实报 `tool_gate.authority()` | `crates/isla-core/src/relation/plan.rs`、`indirect.rs` | 严格一致 |
| C1.3：`plain_eff = plain_pre`；M1 权限 `< 0.10` 压至 `0.45 * ec` / `0.45 * sc` | `crates/isla-core/src/relation/indirect.rs` | 严格一致 |
| C1.4：两个归因开关 `RelConfig::use_orbit_bfs`、`PlayerConfig/VisualFrontend::use_push_prior` | `relation/mod.rs`、`indirect.rs`、`frontend.rs`、`agent.rs` | 严格一致 |
| C2.1：`prev_action = None` 顶部直接返回 + `total_refs >= 2` | `crates/isla-core/src/relation/indirect.rs` | 严格一致 |
| C2.2：`ticks_since_pos` 缺测隔离 + `validate_state()` CSR 校验 | `crates/isla-core/src/relation/mod.rs` | 严格一致 |
| C2.3：修复 `RG5`/`RG7b` 时序；全图 JSON `ed_parity`；字节级 `actionless_wall`；记录 `movie_world_auth`；`RG10a/b` 同 `pairs` 消融 + `wall_tool_conf`；`RG8b` `clear_continuity()` | `crates/isla-bench/src/relgraph.rs`、`agent.rs` | 严格一致（注：1） |
| C2.4：更新 `README.md` 与 `main.rs` 滞后文案 | `README.md`、`crates/isla-bench/src/main.rs` | 严格一致 |
| A1–A5 归因诊断套件 | `crates/isla-bench/src/audit.rs` | 严格一致 |

> **注 1（透明披露）**：`RG5` 的字节级 `actionless_wall` 排除了 `MotorSlot::pas_bit_flip_ema`（该字段为无动作被动步基线 EMA，属合法被动观测统计），其余全部动作权重、门、访问计数、`push_pose`、`tool_mem/gate`、`subgoal_mem/gate`、`indirect_val_mem`、`epi_plain/evt`、`auto_moved_ids`、`rigid_suspect` 均严格逐字节相等。另 `isla-core` 单元测试 `relgraph_v6_indirect_tool_push_nail_and_rigid_both_modes` 与 `relgraph_v6_subgoal_key_door_decoy_and_swap_both_modes` 因去除 `tool_gate` 零权限旁路与压紧 M1 暂态门，仅调整了开发测试自身步长/开发种子 `9912`，`isla-core` 本体与 `RG1..RG10` 评测门槛一字未动。

---

## 2. 确诊结果总览：`RG1..RG10`（全新未见种子 `9840..=9851`）

### 2.1 双模式门禁汇总（均为 **`6/10 PASS`**）

| 门禁 | `SpikingBinary`（主线） | `SparseScalar`（参考对照） | 与 `relgraph-v6-v2`（`9740..=9751`，主线）对比 |
|---|---|---|---|
| **RG1** 因子化迁移（250拍在线） | **PASS** `tx=+43.42` vs `flat=-0.08` `rand=+1.67` (`12/12`) | **PASS** `tx=+41.00` (`12/12`) | 维持 `12/12 PASS`（详见 A1 拆解严格 1-shot 冻结） |
| **RG2** 正交反转与重映射 | **PASS** `rev=+32.75` `remap=+47.25` `ret/sw=12/12` `val_keep=1.00` | **PASS** `rev=+29.42` `remap=+52.33` (`12/12`) | 维持 `12/12 PASS` |
| **RG3** 符号上下文与说谎者撤回 | **PASS** `hon=+107.42` vs `no_ctx=+53.50` `liar_ret=12/12` `end=0.00` | **PASS** `hon=+106.25` `liar_ret=12/12` `end=0.02` | 维持 `12/12 PASS` |
| **RG4** 具身 2D 网格 + Pong | **FAIL** 网格 `4/12` (`life=+45.3` vs `+0.5`)；Pong `r2=0.553` (`12/12>=0.35`, `pwa=1.00`) | **FAIL** 网格 `2/12` (`+46.9`)；Pong `0.557` (`11/12>=0.35`) | 维持 FAIL（Pong `12/12>=0.35`，均值低于 `v6-v2` 的 `0.609`） |
| **RG5** 加固安全墙/ED一致/检查点 | **PASS** `ed=12/12 ro=12/12 noise=12/12 movie=12/12 actionless=12/12 frozen=12/12` | **PASS** 6 项全 `12/12` | **大幅加固后仍全双模式 `12/12 PASS`**；`movie_world_auth = 0.000` (all 12) |
| **RG6** 多步绕障与轨迹拦截 | **PASS** `detour=+46.92 vs +1.50 (12/12)`；`intercept=0.710 vs 0.489 (10/12)` | **PASS** `detour=+45.67 (11/12)`；`intercept=0.711 (10/12)` | 维持 PASS |
| **RG7** 主动查证与 Noisy-TV | **FAIL** `verify=+18.08 vs pass=+21.25 (3/12)` `hb=12/12`；`ntv=+54.50 d_auth=0.00 (11/12)` | **FAIL** `verify=+24.25 vs +27.08 (3/12)`；`ntv=+45.83 (11/12)` | 维持 FAIL（修复 `RG7b` 时序后 `ntv` 仍 `11/12`、`d_auth=0.00`） |
| **RG8** 高分辨率与跨分辨率迁移 | **FAIL** `32x18 r2=0.453 (9/12>=0.35)`；`scale32=0.784 scale64=0.733 (7/12)` | **FAIL** `32x18 0.447 (11/12)`；`scale32=0.789 scale64=0.864 (7/12)` | 维持 FAIL（加入 `clear_continuity()` 后跨分辨率 `7/12`） |
| **RG9** 零效用子目标与钥匙-门 | **PASS** 9a `9/12` (`p1=21.67 p2=45.33 ret=9/12 tot=67.00 vs 2.42`)；9b `11/12` (`36.92 vs 2.92`) | **PASS** 9a `10/12` (`tot=67.33 vs 2.58`)；9b `9/12` (`30.83 vs 2.67`) | **收紧 M1（C1.3）后双模式首次通过 RG9！**（`v6-v2` 为 `8/12` FAIL） |
| **RG10** 间接推箱与反证 | **FAIL** 10a `2/12` (`push=9.00 vs 0.75 tauth=0.17 wall=0.00 nail=2/12 rigid=12/12`)；10b `2/12` (`2.50 vs 0.75`) | **FAIL** 10a `1/12` (`push=2.25 vs 0.50 tauth=0.13`)；10b `3/12` (`5.50 vs 0.67`) | **去旁路后诚实坍塌**（`v6-v2` 曾虚高至 `53.33 (7/12)` / `27.25 (12/12)`） |
| **单核吞吐** | Core `6881 ticks/s` (`145.3 us/tick`)；2D `1452 ticks/s` (`688.7 us/tick`) | Core `6895 ticks/s`；2D `1431 ticks/s` | 保持高单核纯 CPU 吞吐 |

> **RG10 逐种子关键解剖（主线 `SpikingBinary`）**：
> - `RG10a` 中仅 **2/12 种子**（`9841`: `61` 次清关 vs 消融 `1`, `tauth=1.00, nail=True, rigid=True`；`9844`: `43` 次清关 vs 消融 `2`, `tauth=1.00, nail=True, rigid=True`）在 900 拍冷启动内自发凑足 `>= 5` 次相隔竞争推动使 `tool_gate` 成熟；一旦成熟即爆发 43–61 次清关并 100% 通过钉死撤回与刚性伴随反证。其余 10/12 种子停留在 `tauth = 0.00..0.01`，清关 `0..2` 次。
> - `RG10a` 全部 12 颗种子上 `wall_tool_conf = 0.000`（`wall_tool_val = 0.000`），说明旧测试只测到了“未对墙写入工具记忆（未知）”，并未证明“主动接触后高置信证伪为非工具”。

---

## 3. 因果归因拆解结果：`A1..A5`（同批未见种子 `9840..=9851`）

### `A1`（响应 P0-1）：`RG1` 三段拆解——真 1-shot 冻结迁移 vs 250 拍在线迁移

| 模式 | `stage0` 反馈前 30 拍冻结（零泄漏检查） | `stage1` **严格 1-shot 冻结（1正+1负后 `learn=false` 跑 200 拍）** | `stage1` 胜出种子数（均超 flat & rand `>=+5`） | `stage2` 250 拍持续在线 |
|---|---|---|---|---|
| **`SpikingBinary`（主线）** | `+0.08` | `RelGraph = +13.42` vs `FlatConcat = +0.25` vs `Random = +1.00`（`got_both = 12/12`，平均探测 `64.8` 拍） | **`11/12`**（仅 `9849` 为 `+2.0`，其余 11 颗 `+9.0..+23.0`） | `RelGraph = +43.42` vs `Flat = -0.08` |
| **`SparseScalar`（参考）** | `+0.42` | `RelGraph = +19.08` vs `FlatConcat = +0.25` vs `Random = +0.83`（`got_both = 11/12`，平均 `83.8` 拍） | **`11/12`**（范围 `+4.0..+38.0`） | `RelGraph = +41.00` vs `Flat = -0.08` |

- **结论**：Codex P0-1 指出将 250 拍在线收益标为“1-shot”口径不严是完全正确的；而在真正冻结 `learn=false` 的严格 1-shot 评测中，`RelGraph` 依然以 **`+13.42`（主线）/ `+19.08`（对照）** 碾压 `FlatConcat (+0.25)` 与 `Random (+1.00 / +0.83)`（双模式 **`11/12`** 胜出），证实了关系动力学与内容效价解耦带来的真实单样本迁移；而 `RG1` 中的 `+43.42` 是“严格 1-shot 迁移（`~+13.4`）+ 250 拍在线巩固（`~+30.0`）”的联合结果，此后报告必须分列。

### `A2`（响应 P1-2 / P1-3）：`RG10b` 2D 推箱五臂因子拆解（同像素、同 1600 拍、同 `pairs`）

| 臂 | 开关配置 (`push_prior`, `orbit_bfs`, `indirect_tool`) | `SpikingBinary` 均值清关（终态 `ta>=0.10` 数 / 终态均 `ta`） | `SparseScalar` 均值清关（终态 `ta>=0.10` 数 / 终态均 `ta`） |
|---|---|---|---|
| 1. `full_strict` | `(true, true, true)`（严格 C1 竞争门） | **`2.50`**（`2/12`, `ta=0.08`；种子 `9841` 清关 `20` 后回落、`9844` 清关 `6` `ta=0.88`） | **`5.50`**（`2/12`, `ta=0.10`；种子 `9841` 清关 `38`、`9850` 清关 `17` `ta=1.00`、`9851` 清关 `6`） |
| 2. `no_push_prior` | `(false, true, true)`（去前端推移分割先验） | **`1.25`**（`1/12`, `ta=0.01`；最大 `5`） | **`2.50`**（`3/12`, `ta=0.14`；种子 `9850` 清关 `17` `ta=1.00`） |
| 3. `no_orbit_bfs` | `(true, false, true)`（去多步绕箱 BFS） | **`2.33`**（`2/12`, 种子 `9841` **清关 `22` `ta=1.00`**） | **`1.75`**（`4/12`, 种子 `9850` 清关 `11` `ta=1.00`） |
| 4. `no_prior_no_bfs` | `(false, false, true)`（同时剥离两者） | **`1.92`**（`2/12`, 种子 `9845` **清关 `13` `ta=1.00`**） | **`2.25`**（`2/12`, 种子 `9849` 清关 `9`、`9850` 清关 `6`） |
| 5. `ablation_same_pairs` | `(true, true, false)`（同 `pairs` 关工具） | **`0.75`**（最大 `2`） | **`0.67`**（最大 `1`） |

- **诚实解读（避免地板效应误判）**：
  1. **首要发现（`H_C` 压倒性证实）**：与 `relgraph-v6-v2` 的 `27.25 (12/12)` 相比，`full_strict` 在严格 C1 下暴跌至 `2.50`（主线）/ `5.50`（对照），绝大多数种子（`9..10/12`）在 1600 拍内根本未能跨过 `tool_gate >= 0.10` 的发育门槛。因此 **`relgraph-v6-v2` 的 `12/12` 高分主要由零权限旁路与伪胜分支驱动**。
  2. **次要发现（关于 `H_B`）**：由于 `full_strict` 自身陷入冷启动地板效应，本轮 `A2` **统计功效不足以精确量化 `push_prior` 与 `orbit_bfs` 在高成熟区间的边际占比**，须明确标为“受冷启动瓶颈遮蔽，待解决冷启动后再测”。但在均值与个别成熟种子中已有两项明确信号：(a) `no_push_prior` 使两模式均值均约减半（`2.50 -> 1.25`、`5.50 -> 2.50`）；(b) 但去除 `orbit_bfs` 后主线种子 `9841` 仍清关 `22` 次，甚至**同时去除 `push_prior` 与 `orbit_bfs`** 后主线种子 `9845` 仍清关 `13` 次（`ta=1.00`）、对照种子 `9850` 无 `push_prior` 仍清关 `17` 次——证明工具因果学习本身并非纯粹由先验/BFS 伪造，只是冷启动在严格发育门下难以靠随机漫步凑够 5 次相隔竞争胜利。

### `A3`（响应 RG10a 强度质疑）：内部挡箱墙 `(3,2),(3,4)` + 随机 ID 重编号 + 观测打乱

| 模式 | `push_clears` | `ablated_clears` | 终态 `tool_auth` | `wall_tool (val, conf)` | 钉死撤回 |
|---|---|---|---|---|---|
| **`SpikingBinary`（主线）** | `1.17` | `0.67` | `0.15`（`2/12 >= 0.10`：`9850` 5清关 `ta=1.00`、`9851` 1清关 `ta=0.76`） | `(0.010, 0.000)` | `1/12` |
| **`SparseScalar`（参考）** | `0.67` | `0.67` | `0.16`（`2/12 >= 0.10`：`9850` `0.96`、`9851` `0.90`） | `(0.010, 0.000)` | `0/12` |

- **结论**：在严格 C1 + 内部墙阻挡下，`A3` 几乎与消融基线无差（`1.17 vs 0.67`、`0.67 vs 0.67`），再次印证 M2 存在**严重的严格竞争门冷启动瓶颈**，且 `wall_tool_conf = 0.000` 证实内部墙同样未被主动写入负工具置信度。

### `A4`（响应 RG9b 固定形状无互换质疑）：随机角色分配（`2x1` vs `1x2`）+ 中途钥匙互换（`t=800`）

| 模式 | `p1_clears` (`0..800`) | `p2_swap_clears` (`800..1600`) | 互换总清关 vs 消融总清关 | 显式门撤回（`ret>=1`） | 按初始钥匙形状拆解（各 `n=6`） |
|---|---|---|---|---|---|
| **`SpikingBinary`（主线）** | `10.83` | **`32.17`** | **`43.00`** vs `2.83` | `5/12`（注 2） | 初始 `2x1`：`p1=7.33, p2=30.67`；初始 `1x2`：`p1=14.33, p2=33.67` |
| **`SparseScalar`（参考）** | `10.75` | **`34.92`** | **`45.67`** vs `2.58` | `7/12` | 初始 `2x1`：`p1=7.83, p2=34.83`；初始 `1x2`：`p1=13.67, p2=35.00` |

> **注 2**：`A4` 中 `10/12` 主线种子在互换后取得了 `17..56` 次 `p2_swap` 清关，但显式门撤回计数仅 `5/12`——原因是 2D 像素环境前 `800` 拍含自体发现冷启动，有 5 颗种子 `p1` 仅 `2..13` 次，互换时门权威尚未跨过 `0.50` `armed` 锁存阈值，但仍能在线翻盘新钥匙；仅 `9840` (`p1=1, p2=1`) 与 `9843` (`p1=2, p2=1`) 未起飞。
- **结论**：`RG9`（M1 内生工作记忆子目标 + 竞争门）经受住了 C1.3 收紧、随机形状分配与 2D 像素中途钥匙互换的三重检验，是本轮**最扎实的真能力增益**。

### `A5`（响应 RG8b 条件对齐质疑）：全帧覆盖率 + 冻结 `16x9` `RelGraph`（`learn=false`）真实闭环接管击球率

| 模式 | 目标分辨率 | 条件对齐 `align` | 有效帧覆盖 `cov_elig` | 全部帧覆盖 `cov_tot` | **冻结 `16x9` 闭环击球率 `cl_frozen_r2`** | 随机球拍基线 `cl_rand_r2` | 胜随机 / `>=0.35` 种子数 |
|---|---|---|---|---|---|---|---|
| **`SpikingBinary`（主线）** | `32x18` (`4x` 像素) | `0.771` | `0.988` | `0.215` | **`0.397`** | `0.180` | `9/12` / `7/12` |
| **`SpikingBinary`（主线）** | `64x36` (`16x` 像素) | `0.769` | `0.995` | `0.440` | **`0.534`** | `0.194` | **`11/12`** / **`10/12`** |
| **`SparseScalar`（参考）** | `32x18` (`4x` 像素) | `0.757` | `0.988` | `0.236` | **`0.508`** | `0.180` | **`12/12`** / `8/12` |
| **`SparseScalar`（参考）** | `64x36` (`16x` 像素) | `0.846` | `1.000` | `0.459` | **`0.590`** | `0.194` | **`12/12`** / **`11/12`** |

- **诚实边界说明**：
  1. `cov_elig` 高达 `98.8%..100%`，但 `cov_tot` 仅 `21.5%..45.9%`（受目标分辨率下自体定位冷启动/遮挡与球居中帧 `|ndx|<0.14` 过滤影响），证实了 Codex 对全帧覆盖透明度缺失的批评。
  2. 在真实闭环评测中，目标分辨率的 `EmbodiedAgent` 仍在线运行 `ReafferenceField + VisualFrontend` 以在新分辨率下定位自体与提取匿名实体，**而全部关系策略/世界模型/效价图 `RelGraph` 100% 从 `16x9` 冻结加载（`learn=false` + `clear_continuity()`）**。在此严格零重训条件下，主线 `SpikingBinary` 在 `16x` 像素（`64x36`）上仍打出 **`0.534` vs 随机 `0.194`（`11/12` 胜随机、`10/12 >= 0.35`）**，证明中心凹对数尺度关系编码的跨分辨率策略迁移是真实的闭环能力，而非离线指标幻觉。

---

## 4. 竞争假说最终裁决（严格对照预注册第 3 节）

| 假说 | 裁决 | 精确依据 |
|---|---|---|
| **`H_A`（核心在线学习贡献成立）** | **部分成立（分项明确）** | (1) **`A1` 强成立**：严格 1-shot 冻结迁移 `+13.42` vs `flat +0.25 / rand +1.00`（`11/12 >= +5`）；(2) **`RG5` 强成立**：加固全状态 `ed_parity`、字节级 `actionless_wall` 与时序修复后双模式全 `12/12`；(3) **`RG9 / A4` 强成立**：C1.3 收紧后 `RG9` 双模式 PASS，2D 随机角色互换 `p2=32.17 vs 2.83`；(4) **`A5` 成立**：冻结 `16x9` `RelGraph` 闭环接管 `64x36` 达 `0.534 vs 0.194`；(5) **但 `RG10a/b` 未成立**：去旁路后仅 `2/12` 成熟，不满足 `H_A` 的工具条款。 |
| **`H_B`（前端推移先验或过程式 BFS 主导 RG10b）** | **受地板效应遮蔽，未定论（有局部信号）** | `full_strict` 自身因 `H_C` 跌至 `2.50`，无法在高成熟区精确拆解权重；去 `push_prior` 使均值约减半（`2.50->1.25`, `5.50->2.50`），但个别成熟种子在无 `orbit_bfs`（`22` 清关）乃至无 `push_prior` 且无 `orbit_bfs`（`13` 清关）下仍能完成推箱，说明二者非唯一来源。 |
| **`H_C`（严格发育门导致冷启动吞吐受限）** | **强成立** | 删除 `0.15 vs 0.90` 伪胜与 `wins>=1/push_pose_n>=1` 零权限旁路后，`RG10a` 从 `53.33 (7/12)` 跌至 `9.00 (2/12)`，`RG10b` 从 `27.25 (12/12)` 跌至 `2.50 (2/12)`，`A3` 跌至 `1.17 vs 0.67`。该发育代价**按预注册纪律原样保留，绝不加回旁路**。 |

---

## 5. 架构结论与下一步建议

本轮审计清算把虚高泡沫挤干净后，系统的真实能力版图变得极其清晰：
1. **已扎实站稳的通用脉冲核心（`6/10` 硬门双模式通过 + 归因实证）**：
   - `RG1 / A1` 严格 1-shot 冻结因子迁移；
   - `RG2` 正交反转/重映射与效价零遗忘；
   - `RG3` 符号上下文与说谎者自动撤回；
   - `RG5` 全图字节级 ED 一致性、无动作零写入、白噪声/电影静默与检查点续行；
   - `RG6` 多步绕障与被动轨迹前瞻拦截；
   - `RG9 / A4` 零效用内生工作记忆子目标与 2D 像素随机角色中途钥匙互换；
   - `A5` 冻结 `16x9` 策略在 `32x18` / `64x36` 上的真实闭环跨分辨率击球迁移。
2. **明确暴露的真实短板（下一轮工程重点，不加旁路）**：
   - **M2 工具发育冷启动问题（`RG10 / A2 / A3`）**：为什么严格 `tool_gate >= 0.10` 下只有 `2/12` 种子跨过门槛？不是工具规划本身不工作（一旦跨过即清关 `43–61` 次），而是**缺少合法的“接触-位移惊奇（contact-displacement epistemic probe）”主动查证机制**——在未取得动作权威前，系统对“推过一次动了的匿名实体”完全没有再次接触核验的合法探索驱动，只能靠随机漫步碰够 5 次相隔竞争胜利；且 `wall_tool_conf` 需要接触受阻时写入真实负置信证据。
   - **固有三项未通过门禁（`RG4` 网格 3 阶段、`RG7a` 主动查证净收益、`RG8` 高分辨率原生/跨尺度双门槛）**：保持诚实 FAIL，不调门槛。
