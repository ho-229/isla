# Stage 3.4 预注册方案（已冻结）：单套统一 `Agent` 收口 + 发育式可撤回权限门（`L3`）+ 功能性自我监测

- 日期：2026-12-08
- 状态：**已冻结**（先冻结提交，后改代码）
- 历史只读基线标签（可用 `git worktree add` 精确复现）：`stage1-v5 (f3e8100)`、`stage2-v6 (2189461)`、`stage3-1-v4 (8f14bbc)`、`stage3-2 (cf00d28)`、`stage3-3 (6d75db3)`
- 回退基线：commit `6d75db3`（tag `stage3-3`）
- **核心边界与单树收口**：
  - `crates/isla-core/src/graph.rs`（897 行）、`zone.rs`（546 行）、`events.rs`（223 行）**0 字节改动**。
  - **删除重复变体**：删除 `Stage32Agent`、`Stage33GoalAgent` 与 `crates/isla-core/src/memory.rs`；`isla-core` 主树只维护**唯一一套 2D 闭环玩家 `Agent`** 与唯一一份 4-连通轮廓追踪器 `extract_blobs`（`stage2 / stage32 / stage33 / stage34 / verify / bench` 全部驱动这同一套 `Agent`）。总代码行数从 `4,019` 行净减至 **`< 3,300` 行**。
  - `CoreConfig::new` 默认 **`valence_respawn = false`**（诚实现代默认；旧版 `stage2` 同外观 `1×1` `GridProbe` 显式 opt-in 保留原对照合同）。
  - 零 GPU、零反向传播、零碰撞公式、零物体/裁判/反转标签；`Mode::SpikingBinary`（1-bit 稀疏脉冲）为主线，`Mode::SparseScalar` 仅作参照分列报告。
- **全新未见确认种子**：**`4040..=4051`**（12 颗；`2340..=3951` 均已查看）。

---

## 1. `AuthorityGate`（`L3` 发育式可撤回权限门）与 `SelfMonitor`

按 `AGENTS.md`（2026-11-24 / 发育与置信度校准规则）实现独立于任务的通用 `AuthorityGate`，分别管理 **3 条通路**：`body_auth`（可控主体判断与动作→位移模型）、`valence_auth`（外观→效用预测）、`ext_auth`（外部运动物体反弹前瞻推演）：

1. **出生静默旁观**：初始 `evidence = 0.0`、`authority = 0.0`；新通路可旁观、事前预测并随真实后果学习，但不立即接管动作/注意。
2. **具体替代解释竞争 + 同预测零增量**：每次比较 `adv = alt_err - model_err`（外部预测对比**速度惯性**；外观效用对比**中性 `0.5`**；自身动作对比**无控静止**）。当 `|adv| ≤ 0.05`（双方预测相同，例如直线飞行拍）时，**不给任何一方增加相对优势**。
3. **跨时相隔确认（防同事件连帧刷票）**：相邻 `< min_gap_ticks`（`4` 拍）内的连续帧按共同事件结算，不重复叠加信任。每次相隔可辨胜出按事前置信度增量 `0.35 + 0.65 * conf` 缓慢累积；`authority = clamp((evidence - 2.0) / 5.0, 0.0, 1.0)`（需约 6–10 次相隔可辨胜出才完全成熟）。
4. **反证快速撤权与校准记账**：若替代解释胜出（`adv < -0.05`），立即扣减 `2.5 * (1.0 + conf)`；若发生**高置信错误**（`conf ≥ 0.50` 且预测错），额外 `evidence *= 0.4` 并记 `high_conf_errors += 1`。当 `authority` 从 `≥ 0.50` 跌落至 `< 0.30` 时记 `retractions += 1` 并将控制权交还本地跟踪；再次恢复至 `≥ 0.65` 时记 `handbacks += 1`。同时分别记录**旁观样本 vs 自控样本**（`passive_wins / active_wins`）、`unknown_judgments`（`conf < 0.25`）与独立在线 Brier 校准分。
5. **全局运动补偿物理门槛**：仅当原始内部变化 `raw ≥ 10`、补偿后残差下降 `≥ 60%` 且匹配亮像素 `≥ 8` 时才判定全局相机平移（防止 `ArcadeWorld` 仅有 3 像素挡板移动时误判为相机抖动，任务无关、不查环境名）。
6. **通用任意斜率事件驱动外部反弹推演**：统一 `Agent` 内置 `ext_graph: SparseGraph`（12 位：4 位最近非零位移符号 + 8 邻域静态二值视网膜，仅在外部移动轮廓实际换格时触发事件更新）；当 `ext_auth > 0` 时做**严格只读**多步推演（按观测速度比推进、仅由 `&ext_graph` 决定是否翻转轴向，零碰撞公式），并用 `ext_auth` 平滑混合本地线性跟踪与反弹推演落点。

---

## 2. 事前冻结验收门（`4040..=4051`，统一 `Agent` 主线 `SpikingBinary`，`SparseScalar` 分列报告）

| 门 ID | 考核内容 | 冻结通过条件（12 颗未见种子） |
|---|---|---|
| `S34_l3_maturation` | 出生静默→同预测零增量→相隔反弹确认渐进放权（半速挡板拦截 16,384 拍） | `≥ 10/12` 种子：初始 `auth == 0`、直线拍零增量、末期 `ext_auth ≥ 0.70`、后半程接球率 `≥ 0.70`；均值高于 `reactive (+0.10)` 与 `linear (+0.05)` |
| `S34_l3_revoke` | 正常 `4,096` → **外部预测静默损坏 `2,048`** → 恢复 `4,096` | `≥ 11/12` 种子：损坏段 `min_auth ≤ 0.25` 且 `retractions ≥ 1`，恢复段 `end_auth ≥ 0.70` 且 `handbacks ≥ 1`；损坏段接球率高于不撤权 `always_on` 消融 |
| `S34_self_no_body` | **无可控主体 + 2 个自主干扰物** vs **有可控主体 + 2 个干扰物**（各 2,048 拍） | `12/12` 种子：无主体时误认率 `false_self_frac ≤ 0.05` 且 `body_auth ≤ 0.10`；有主体时识别率 `true_self_frac ≥ 0.90` |
| `S34_unified_async` | 唯一 `Agent` 跑 `AsyncShapeGrid`（`bar_id / bar_rot / tri_id / A1→B→A2 / ±1 微抖动`，零 `valence_respawn`） | 全部 5 子项均 `≥ 10/12` 达标（冷启动 prec `≥ 0.85` & net `≥ +15`；反转三段全 `≥ 0.80`；微抖动 `≥ 0.80` 且高于 `no_mc`），`respawn == 0` |
| `S34_unified_grid_rot` | 唯一 `Agent` 跑旧 `GridProbe` `Identity → Rotate90 → Identity` 切换（显式 `valence_respawn=true`） | `≥ 10/12` 种子槽位分化、`12/12` 旧槽零写入、三段净分均值均 `> +30`（证明合体未破坏 Stage 2 多槽位切换） |
| `S34_unified_arcade` | 唯一 `Agent` 跑真实 `16×9` `ArcadeWorld` 4 球场（附 `no_ext_rollout` 对照与正常对局代价） | `wall-bottom` 后半程接球率均值 **`≥ 0.50`**（守住 Stage 2 已过门无退化）；其余 3 球场（`wall-side / bricks-side / bricks-bottom`）及 `full vs no_ext_rollout` 实测如实报告 |
| `S34_ep_check` | `EpisodicMemory` 迁移后回归（`AB/AC` 1-shot + 覆写 + 新键校准） | `≥ 11/12` 种子召回 `≥ 0.85`、覆写 `≥ 0.90`、保持 `≥ 0.75`、新键置信度 `< 0.25` |
| `S34_eng` | 单树收口与工程门 | 仅 1 套 `Agent`、`memory.rs` 已删除、仅 1 份 `extract_blobs`、`isla-core < 3,300` 行、`graph.rs / zone.rs / events.rs` 0 改动、0 警告、全单测通过、`VERIFY_OK`、只读与中途存档续行 `12/12` |

- 任何失败门严格保留 **FAIL**，不调阈值、不挑种子、不删除失败样本。
