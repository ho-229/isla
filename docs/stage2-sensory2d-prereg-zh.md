# Stage 2 预注册方案（已冻结）：显式 `sensory_2d` 前端 + 零改动 `SparseGraph` 跨环境闭环

- 日期：2026-12-07
- 状态：**已冻结**（2026-12-07 用户确认；在 Stage 1 v5 锁定 `isla-core::graph` `f3e8100` 基础上冻结，先提交锁 SHA-256 再实现并在 `192.168.0.102` 运行）
- **核心架构约束（先验严格分层）**：
  1. **`crates/isla-core/src/graph.rs`（879 行）保持零修改**：`SparseGraph` 仍完全不知道 `(width, height)`、2D 邻域、球拍、球、砖块、目标或陷阱；
  2. **显式可插拔空间前端 `crates/isla-core/src/vision.rs`**（挂在 `isla_core::sensory_2d` 下）：明确声明全部各向同性 2D 物理/视觉先验，**禁止** 1D `body_move`、反弹/碰撞方程、球拍/球/目标/陷阱物体标签、或裁判标志（`point`/`serve`/`rack`/`terminal`）；
  3. **同一套 `Agent`（`lib.rs` 公共合同不变）**不改代码、不切分支，同时跑通 `arcade`（3 动作、惯性驱动、侧面/底面 4 球场 + 极性反转）与 `grid`（4 动作、2D 避障、2 布局 × `Identity`/`Rotate90`/`Reverse180` + 旋转切换）。
- **全新未见确认种子**：**`2840..=2851`**（12 颗；`2340..=2751` 均已查看）。

---

## 1. 显式声明的 `sensory_2d` 视觉先验 vs 在线学习职责

| 层 | 机制 | 属于先验还是在线学习？ |
|---|---|---|
| **M/P 瞬态/持续分层** | 逐像素记录连续点亮拍数 `on_streak[i]`；以 `on_streak < 8`（瞬态）与 `on_streak >= 8`（持续）分别做各向同性 4-邻域连通分量，避免移动体贴墙/擦砖时与静态背景粘连 | 显式声明的 2D 视觉先验（类似视网膜 M/P 通路，零物体标签） |
| **匿名轮廓连续性** | 最多 `24` 个匿名轮廓 `Track`（半像素质心 `2x, 2y`、面积、2D 速度、年龄），按最近邻（`L1 + 2|Δarea|`）跨帧关联；`missing`/`reconnect` 清空瞬态关联 | 显式声明的 2D 物体连续性先验 |
| **自我可控体发现** | 对每个匿名 `Track` 用**实际执行动作** `prev_action` 在发生真实位移 `(dx, dy) ≠ (0, 0)` 时在线累计各动作 2D 均值位移（衰减 `0.95`），以动作间 2D 速度极差选出最可控轨迹 `self_id` | **纯在线学习**（不硬编码面积/位置/轴向） |
| **固体阻挡与效价归因** | 试图向某相邻像素移动却未动且 `u = 0` → 标记该持续轨迹 `blocked`；实得 `u ≠ 0` 时归因至接触/邻近轨迹 `valence`；若发生 `1 消失 + 1 同时新现` 且消失位于接触区，新轨迹继承 `0.5 * sign(u)` 暂定效价（可被后续真实接触推翻；**配 `no_valence_respawn` 消融**） | **纯在线学习**（+ 显式声明的同时消现对应先验，独立消融检验） |
| **事件驱动 `SparseGraph` (`D=20`)** | 编码 20-bit 各向同性 2D 匿名特征：`self` 2D 位移（4）、到焦点相对 2D 方向（4）、轴对齐（2）、焦点 2D 速度（4）、4-邻域障碍（4）、邻近/移动事件（2）。仅在真实运动/阻挡/效用事件发生时推入 `SparseGraph::step`（`grid` 几乎每拍，`arcade` 每 ~6–12 拍），零空闲开销；情景门 $z_t$ 原样负责极性反转/90° 旋转的分化与旧槽零写入保护 | **纯在线脉冲图学习**（`Mode::SpikingBinary` 主线，零改动 Stage 1 v5 内核） |
| **只读前瞻选键** | 通过 `SparseGraph::query_depth(a, 1)`（`&self` 零副作用）读取各候选键 `a` 预测的 2D 位移 `(dx_hat, dy_hat)`，沿 2D 朝向焦点方向点积打分，避开已学负效价/阻挡邻格，辅以局部访问热度 `cell_heat`（衰减 `0.92`）绕障与不确定期（冷启动/`Unknown`）主动查证探索 | 领域无关局部策略（无 BFS oracle、无仿真器状态） |

---

## 2. 冻结验收门（12 颗全新未见种子 `2840..=2851`，`Mode::SpikingBinary` 主线）

| 门 ID | 环境与协议 | 主线验收门（对比 `Ablation::LocalOnly` 随机持键基线） | 同期对照/诊断 |
|---|---|---|---|
| **S2-A `arcade` 4 球场冷启动** | `wall-side`, `wall-bottom`, `bricks-side`, `bricks-bottom`（各 16,384 拍，正常极性，无裁判 reset 信号） | **全部 4 场**后半段接球率 `pos/(pos+neg)` 较 `LocalOnly` 高 **`≥ +25 pp`**，且 `wall-*` 均值 **`≥ 0.55`**、`bricks-*` 均值 **`≥ 0.50`** | 报告每场 `self` 发现率、前后半接球率、清砖数 |
| **S2-B `arcade` 极性反转 `A→B→A`** | `wall-side`：`+1 → -1 → +1`（各 8,192 拍，内部 `Drive::apply` 反转，`accepted_key` 原样回传） | B 段后半接球率较 `LocalOnly` 高 **`≥ +20 pp`**；A2 段恢复至 `≥ 0.55`；`SparseGraph` 切离旧槽期**严格零写入（12/12）**；报告槽分化数与恢复延迟 | 对照 `single_slot` |
| **S2-C `grid` 2D 四动作冷启动** | `PillarsA` & `BarB` × `{Identity, Rotate90, Reverse180}`（6 组各 4,096 拍） | **全部 6 组**后半段目标纯度 `pos/(pos+neg)` **`≥ 0.70`** 且净效用 `pos - neg ≥ +15`（随机基线 `≈ 0`） | 同期报 `no_valence_respawn` 消融（透明验证同外观 1-px 消现对应贡献） |
| **S2-D `grid` 旋转切换 `A→B→A`** | `PillarsA`：`Identity → Rotate90 → Identity`（各 2,048 拍） | **≥ 10/12** 槽分化（`dom_B ≠ dom_A`）、恢复段后半 `C/T ≥ 0.75`、切离旧槽零写入 **12/12**、三段后半净效用全显著为正 | 对照 `single_slot` |
| **S2-E 工程与吞吐** | 全量 `cargo test --locked --offline -- --test-threads=1` + `verify`（14 环境任意中途 `save_bytes/load_bytes` 逐字节一致）+ 单核 release 吞吐 | **0 警告**、全部单测与 `verify` PASS、`graph.rs` 保持 0 改动（879 行）、全 `isla-core` **`< 2,500` 行** | 报告 `wall-side` / `bricks-side` / `grid-pillars-a` 单核 `ticks/s` |

**回退线**：失败门保持 FAIL，不改 `graph.rs` 凑 Pong 指标、不硬编码 1D 轴向或物体标签，如实记录全部消融与失败原因。
