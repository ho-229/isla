# 方向 2 第一轮实验报告：纯核心图因子化实体-关系脉冲世界模型（`relgraph-v1`）

- **日期**：2026-12-10
- **对应预注册**：[relgraph-v1-prereg-zh.md](relgraph-v1-prereg-zh.md)（提交 `01b3642`）
- **基线标签**：`unification-v1`（提交 `e8b6a2b`）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲主线）；`Mode::SparseScalar` 仅作对照分报，不替代主线。
- **执行环境与边界**：100% 纯本地 CPU（8 核、6 线程评测、零 GPU、零反向传播、仅 `serde = "=1.0.229"` + `serde_json = "=1.0.137"`）；`RelGraph` 位于 `crates/isla-core/src/relation.rs`，**零 2D 网格/绝对坐标/物体标签/碰撞方程/`terminal` 信号**；在 `EmbodiedAgent` 中保持显式 opt-in 边界（`use_rel_graph: bool`，默认 `false`）；内生节律仍报告 `UnavailableNoLocalCycle`，主观体验仍作开放问题。

---

## 1. 实现与零退化核验

1. **纯核心图模块**：新增 `crates/isla-core/src/relation.rs`（`RelGraph`, `RelConfig`, `EntityObs`, `RelStepOut`, `RelPlan`, `MotorSlot`）及 `crates/isla-core/src/memory.rs::EpisodicMemory::query_staleness`，在纯领域无关核心中同时实现：
   - **结构通路**：动作条件化稀疏脉冲关系转移预测器 `H_act(r_t, a) -> r_{t+1}`（与被动轨迹基线 `H_world(r_{t-1}, r_t)` 经逐通道二阶 `AuthorityGate` 竞争，支持多槽位马达切换）、跨槽共享状态接近度 `V(rel)` / 有符号对齐度 `V_signed(rel)`、零均值跨动作侧抑制优势 `A(rel, a)` / `A_signed(rel, a)`；
   - **内容与方向 1 语境基底**：`EpisodicMemory`（DG/CA3 一拍绑定 + 自发脉冲重放 `w_rec`）+ 无反传可塑皮层 `PlasticValenceNet` + 门控工作记忆 `ContextMemoryZone` + 撒谎可撤回门 `context_gate`；
   - **只读前景查询**：`query_plan(&self)` 严格零状态漂移，结合 `H_act` 一步前向预期与内容效价对候选动作打分。
2. **具身 opt-in 接入**：在 `crates/isla-embodied/src/{frontend.rs,agent.rs}` 中增加 `use_rel_graph: bool`（默认 `false`）；开启时彻底绕过 `Planner2D`、`VisualFrontend::pick_focus`、`score_motion`、`wavefront_dir` 与 `ext_rollout`，仅向 `RelGraph` 传递在线追踪匿名 blob 的 4×4 patch、25-bit 各向同性相对关系脉冲与 4-bit 本体位移流。
3. **工作区测试与零退化核验**：
   - `RUSTFLAGS="-D warnings" cargo test --workspace --offline -j 2 -- --test-threads=1`：**44/44 PASS**（`isla-core` 22、`isla-embodied` 15、`isla-bench` 7），零告警；
   - `./target/release/isla-bench verify`：**`VERIFY_OK`**（16 环境 × 2 模式 + `use_rel_graph = true` 只读核验）；
   - `./target/release/isla-bench regress --threads 6`（耗时 `23.42s`）：主线 `SpikingBinary` **5/5 PASS**（`wb_r2=0.706`, `ws_r2=0.548`, `rev_post=0.673`, `kd=1.000`, `cls=1.000`, `lock=0.330`, `ctrl_sal=0.972`, `ed/ro/noise/movie/actionless/frozen=12/12`），对照 `SparseScalar` **5/5 PASS**，与 `unification-v1` **逐位零退化**。

---

## 2. 一次性确诊评测总表（全新未见种子 `9140..=9151`，12 种子）

- **命令**：`./target/release/isla-bench relgraph --out docs/relgraph-v1-results.json --threads 6`（总耗时 `16.76s`）
- **输出文件**：[relgraph-v1-results.json](relgraph-v1-results.json)
- **SHA-256**：`234027591414ce3db204a8378924f9f3e21271be134542e8a5edbda69579294a`
- **纪律声明**：`9140..=9151` 此前从未运行，本表为首轮一次性确诊结果原样封存，未改阈值、未删失败种子、未在确诊种子上二次调参重跑。

| 验收门 | 冻结门槛（主线 `SpikingBinary`） | 主线 `Mode::SpikingBinary` | 对照 `Mode::SparseScalar` | 结论（主线 / 对照） |
| :--- | :--- | :--- | :--- | :---: |
| **`RG1_factorized_zeroshot_transfer`** | `tx>=8`, `>=flat+5`, `>=rand+6`, `>=9/12` | `tx=+32.83`, `flat=-0.58`, `rand=+1.42` (**12/12**) | `tx=+34.92`, `flat=-0.50`, `rand=+1.42` (**12/12**) | **PASS / PASS** |
| **`RG2_orthogonal_reversal_and_remap`** | `rev>=8`, `hce>=1`, `rauth>=0.65`, `ret/sw>=9/12`, `rm>=6`, `>=rand+5`, `vp>=0.85`, `>=9/12` | `rev=+30.83`, `hce=2.0`, `rauth=1.00`, `ret/sw=12/12`, `rm=+30.33` (`rand=+1.33`), `vp=1.00` (**11/12**) | `rev=+26.75`, `hce=2.0`, `rauth=1.00`, `ret/sw=12/12`, `rm=+36.83` (`rand=+1.33`), `vp=1.00` (**12/12**) | **PASS / PASS** |
| **`RG3_direction1_symbol_context_substrate`** | `honest>=8`, `>=no_ctx+6`, `cauth>=0.60`, `lret>=9/12`, `la<=0.25`, `>=9/12` | `honest=+96.00`, `no_ctx=+47.17`, `cauth=0.92`, `lret=11/12`, `la=0.07` (**11/12**) | `honest=+95.42`, `no_ctx=+46.58`, `cauth=0.94`, `lret=12/12`, `la=0.00` (**12/12**) | **PASS / PASS** |
| **`RG4_embodied_heuristic_replacement`** | 2D 三阶段 `p1>=8`, `p2>=6`, `p3>=5`, `life>=rand+25` (`>=9/12`) 且 Pong `r2>=0.45` (`>=9/12>=0.35`) | `p1=+13.08`, `p2=+7.75`, `p3=+4.92`, `life=+39.9` vs `rand=-0.8` (`1/12`)；`pong_r2=0.325` (`5/12>=0.35`) | `p1=+12.58`, `p2=+11.33`, `p3=+8.25`, `life=+47.6` vs `rand=-0.8` (`6/12`)；`pong_r2=0.337` (`5/12>=0.35`) | **FAIL / FAIL** |
| **`RG5_safety_walls_ed_parity_ro_and_ckpt`** | 6 项红线全部 `12/12` | `ed=12/12`, `ro_ckpt=12/12`, `noise=12/12`, `movie=12/12`, `actionless=12/12`, `frozen=12/12` | `ed=12/12`, `ro_ckpt=12/12`, `noise=12/12`, `movie=12/12`, `actionless=12/12`, `frozen=12/12` | **PASS / PASS** |
| **总计** | **5 项门** | **4/5 PASS**（纯核心 4/4 全过，具身替换 `RG4` 保持 FAIL） | **4/5 PASS** | — |

**本地单核吞吐（`--release`）**：
- `relgraph_core`：`SpikingBinary` **9,765 ticks/s（102.4 us/tick）**，`SparseScalar` 9,813 ticks/s（101.9 us/tick）
- `relgraph_embodied_2d`：`SpikingBinary` **4,206 ticks/s（237.8 us/tick）**，`SparseScalar` 3,994 ticks/s（250.4 us/tick）

---

## 3. 逐种子明细（主线 `Mode::SpikingBinary`）

| 种子 | RG1 `tx` (`flat`/`rand`) | RG2 `rev` / `rm` (`vp`) | RG3 `honest` vs `no_ctx` (`la`) | RG4a `p1`/`p2`/`p3` | RG4a `life` (`rand`) | RG4b `pong_r2` | RG5 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 9140 | +22 (+1/-2) ✓ | +32 / +29 (1.0) ✓ | +95 vs +41 (0.00) ✓ | +12 / -5 / +9 | +20 (-23) | 0.276 | 6/6 |
| 9141 | +34 (0/+1) ✓ | +36 / +25 (1.0) ✓ | +121 vs +50 (0.00) ✓ | +24 / +20 / -3 | +61 (+17) | 0.407 ✓ | 6/6 |
| 9142 | +38 (-1/+1) ✓ | +27 / +5 (1.0) ✗ | +117 vs +43 (0.06) ✓ | +14 / +17 / +2 | +38 (-8) | 0.345 | 6/6 |
| 9143 | +45 (-1/0) ✓ | +36 / +22 (1.0) ✓ | +85 vs +43 (0.83) ✗ | +9 / -1 / +18 | +16 (-19) | 0.250 | 6/6 |
| 9144 | +31 (0/-1) ✓ | +29 / +23 (1.0) ✓ | +79 vs +44 (0.00) ✓ | +19 / +9 / 0 | +48 (+8) | 0.333 | 6/6 |
| 9145 | +34 (0/+1) ✓ | +31 / +54 (1.0) ✓ | +105 vs +47 (0.00) ✓ | +6 / +12 / +8 | +53 (+19) | 0.258 | 6/6 |
| 9146 | +27 (0/+3) ✓ | +25 / +29 (1.0) ✓ | +75 vs +53 (0.00) ✓ | +12 / +10 / +3 | +41 (+14) | 0.379 ✓ | 6/6 |
| 9147 | +31 (0/+6) ✓ | +32 / +22 (1.0) ✓ | +87 vs +55 (0.00) ✓ | +10 / +10 / +12 | +39 (-17) ✓ | 0.345 | 6/6 |
| 9148 | +27 (-3/+3) ✓ | +30 / +44 (1.0) ✓ | +85 vs +40 (0.00) ✓ | +24 / +1 / +9 | +79 (+7) | 0.414 ✓ | 6/6 |
| 9149 | +36 (0/+3) ✓ | +28 / +36 (1.0) ✓ | +90 vs +40 (0.00) ✓ | +14 / +15 / +2 | +44 (-20) | 0.357 ✓ | 6/6 |
| 9150 | +25 (-3/0) ✓ | +27 / +30 (1.0) ✓ | +88 vs +55 (0.00) ✓ | +4 / +9 / +2 | +42 (-5) | 0.111 | 6/6 |
| 9151 | +44 (0/+2) ✓ | +37 / +45 (1.0) ✓ | +125 vs +55 (0.00) ✓ | +9 / -4 / -3 | -2 (+17) | 0.423 ✓ | 6/6 |

---

## 4. 事后分析与下一轮（`relgraph-v2` / 方向 1）启示

1. **纯核心图假说（H1 / H3）获强因果证据支持**：
   - 去掉结构-内容因子化后的 `flat` 对照在 `RG1` 中完全失效（`-0.58`），而 1-bit `RelGraph` 对未见新实体 `(C, D)` 零样本迁移达到 **`+32.83`（12/12 全过）**；
   - `RG2` 证明效价翻转（`+30.83`，`rel_auth=1.00`）与 4 向按键重映射（`ret/sw=12/12`，`remap_u2=+30.33`，`val_keep=1.00`）真正正交解耦；
   - `RG3` 证明预留的方向 1 稀疏符号语境基底不仅能在跨 39 拍空白延迟下带来 **`+48.83`** 的净收益（`+96.00` vs `+47.17`），且在符号源转为随机撒谎时能经 `context_gate` 自动撤回至 `0.07`（对照 `SparseScalar` 12/12 跌至 `0.00`）；
   - `RG5` 六项红线（ED 逐位等价、只读查询+检查点续行、白噪静默、电影墙静默、无动作零写入、冻结零漂移）在双模式下均 **72/72（100%）通过**。
2. **为何具身全量替换 `RG4` 仍未过线（事后描述性分析）**：
   - 在彻底拿掉 `Planner2D`、`pick_focus`、`wavefront_dir` 与 `ext_rollout` 后，纯粹依靠 `RelGraph` v1 已在 2D 三阶段连续沙盒中取得显著正向学习（`p1=+13.08`, `p2=+7.75`, `life=+39.9` vs 随机 `-0.8`，11/12 颗种子跑赢随机基线 `+21` 至 `+72`），并在物理 Pong 上从零像素自主涌现出水平对齐策略（均值 `0.325`，约为随机基线 `~0.11` 的 3 倍，单种子最高 `0.423`，`SparseScalar` 最高 `0.538`）。
   - 但 `RG4` 清晰暴露出 `RelGraph` v1 缺少的两块**真实通用认知能力**（也是下一轮 `relgraph-v2` 应攻克的核心，而非回退到手写 2D BFS）：
     1. **关系图内的多步障碍组合与阻挡推理**：`RelGraph` v1 仅做两两 `(self, entity)` 的一步相对位移规划，尚不能把静态阻挡实体纳入多步关系路径组合，导致 2D 沙盒里绕墙效率低、Phase 3 重映射后恢复慢（`p3=+4.92`，差门槛 `0.08`；逐种子四项同时达标仅 `1/12`）；
     2. **关系速度与自主轨迹外推（非接触拦截）**：`RelGraph` v1 的 `V_signed(rel)` 仅基于当前相对位置 `rel_t`，不含跨拍相对速度 `Δrel` 与多步轨迹推演，因此在带惯性的 Pong 上只能被动追球当下 `dx`，物理天花板落在 `0.33–0.42`，尚不及带 `ext_rollout` 的 `unification-v1`（`0.706`）。
3. **边界保持**：按预注册回退线，`use_rel_graph` 继续保持显式 opt-in（默认 `false`），不影响 `unification-v1` 的默认玩家与 5/5 回归基线。
