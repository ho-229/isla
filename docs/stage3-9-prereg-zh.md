# Stage 3.9 预注册方案（已冻结）：轻量删补丁——互不重叠稀疏动作集群与彻底移除 `agency.rs` `base_hold > 1` 分叉

- 日期：2026-12-08
- 状态：**已冻结**（先冻结提交，后改代码；三步路线 **① 轻量删补丁 → ② D（深功能自我难题）→ ③ 按需最小 C1** 的第 ① 步）
- 回退基线：commit `51d9057`（tag `stage3-8-v2`，`5040..=5051`，`15/15 PASS`；历史阶段判定全部保持不动）
- **全新未见确认种子**：**`5140..=5151`**（12 颗；`2140..=5051` 均已查看，禁止复用）
- **先验声明（按 `AGENTS.md`）**：为每个独立的运动副本（efference copy）通道与全局平移方向分配互不重叠的 `K = 8` 稀疏脉冲集群属于**任务无关的结构化初始连接先验**（类似标线通路）；全部输出突触权重 `w_out` 仍从严格 **`0.0`** 起步在线学习，**不编码任何动作方向、映射、极性或可控性答案**。主线 `Mode::SpikingBinary`，`Mode::SparseScalar` 仅作参照分别报告。

---

## 1. 因果链与竞争解释

- **为什么此前删不掉 `agency.rs` 的 `if base_hold > 1` 补丁？**
  - 在 Stage 3.6 v3 与 Stage 3.7 v1 中，统一施加 `min_conf` 时离散环境（`offscreen`、`cross`、`async`）均发生回退；我们推断原因是 `SparseMap::new` 的随机哈希输入投影在 `ego_world (9→64)`、`ego_self (na→64)`、`self_local (na→256)` 上造成动作间神经元共享，导致：① `ArcadeWorld` 中性 `Stay` 键从 `Left/Right` 继承虚假方向权重；② 离散 `4` 键在部分种子上互相泄漏、被 `min_conf` 误杀；③ 动作数增多（如 `na = 12`）时串扰急剧恶化。
- **竞争解释与区分观测**：
  - **H1（串扰是根因）**：改用互不重叠 `K = 8` 稀疏集群后，未训练动作的串扰泄漏严格为 **`0.0000`**；**无需任何 `base_hold > 1` 分叉**（统一 `MIN_CONF = 0.35`、统一上层精度门控注意衰减、统一 `ray_open`），全部既有 `15/15` 门仍保持通过，且在高动作数（`na = 12`）与同种子 `random_action_hash`（同样统一 `MIN_CONF = 0.35`）消融对照中胜出。
  - **H2（`base_hold == 1` 本身不能承受 `MIN_CONF = 0.35` 或精度注意衰减）**：即便零串扰，离散门（`offscreen / cross / async / body_transfer`）仍回退。

---

## 2. 精确机制改动（更短、更干净、更好解释；`graph.rs / zone.rs / events.rs / vision.rs / percept.rs` **0 字节改动**）

### 改动 1：`SparseMap::new_disjoint` 互不重叠稀疏集群（[agency.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/agency.rs)）
- 对 `ego_world (9)`、`ego_self (na)`、`self_local (na)` 三个 discrete one-hot 通道，默认使用 `SparseMap::new_disjoint(in_dim, 8, seed, mode)`（`world_local (17)` 为 multi-hot 邻域模式，保持 `SparseMap::new(17, 256, 8, ...)`）：
  - 当 `in_dim * k ≤ 256` 时，分配 `h = in_dim * k` 个神经元（例如 `na = 3` 为 `24`、`na = 4` 为 `32`，较原 `256` 缩小 **8–10.7 倍**），随机打乱 `0..h` 后为每个输入通道 `c` 分配独占的 `k = 8` 个神经元，连接权重为 `[0.8, 1.2]`（其余 `0.0`），仍经由完全相同的 `sparse_topk` 产出 1-bit `{0,1}` 脉冲（`SpikingBinary`）或 `sigmoid` 稀疏率（`SparseScalar`）；
  - 当 `in_dim * k > 256` 时，在 `h = 256` 上循环均衡分配以最小化重叠。
- 新增显式 opt-in 消融开关 `AgencyConfig::random_action_hash` / `CoreConfig::random_action_hash`（默认 `false`），**仅用于同种子 A/B 因果对照**。

### 改动 2：彻底删除 `agency.rs` 全部 `base_hold > 1` 分叉（[agency.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/agency.rs) & [lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs)）
- 删除 `let inertial = self.cfg.base_hold > 1;`：
  1. **统一间隔门槛**：`const MIN_CONF: f32 = 0.35;`（离散与惯性完全一致，取代 `if inertial { 0.35 } else { 0.0 }`）；
  2. **统一上层精度门控空间注意衰减**：对非遮挡且远离 `prior_peak` 的像素，学习权重乘以 `attn_damp = 1.0 - 0.80 * self.local_gate.authority() * self.vis_conf`（撤权时 `local_auth → 0` 自动恢复 `1.0` 全图搜索，取代 `if inertial && vis_conf >= 0.50 { 0.20 } else { 1.0 }`）；
  3. **统一几何前方通路检测 `ray_open`**：沿 `k_dir` 前瞻 `1..=4` 格，遇视口边界返回 `false`；遇 `s == 1` 且带垂直静态邻格（内墙）返回 `false`；遇 `curr == 0` 返回 `true`（同时覆盖 `1×1` 离散与 `3×1` 刚体贴边，取代 `inertial && !at_border`；`STAY` 反证仍严格要求 `open_ahead` 即 `s == 1` 为空格）。
- [lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs) 顺手将 `eff_clean` 统一为 `self.key_streak >= u16::from(self.config.base_hold.min(3))`（不改动其余 `lib.rs` 逻辑，保持单因素清晰）。
- 明确结果：**`agency.rs` 中 `base_hold > 1` / `base_hold <= 1` / `let inertial` 出现次数严格为 `0`**。

---

## 3. 冻结验收门（16 项，全新未见种子 `5140..=5151`）

### 新增 1 项零串扰与高动作数门
1. **`S39_zero_crosstalk`**（`12/12` 种子）：
   - 对 `na ∈ {3, 4, 8, 16}`：连续训练 `0` 号与 `2` 号动作 200 拍后，所有未执行动作（含中性 `Stay` 键）的 `query_local(b)` 最大预测概率严格 **`== 0.0`（≤ 1e-6）**（同期报告同种子 `random_action_hash` 的非零泄漏率）；
   - 高动作数 **`na = 12`**（4 个有效移动键 + 8 个中性空键，`16×10` 网格 `2,048` 拍）：`true_self_frac ≥ 0.90`、`end_local_auth ≥ 0.70`、8 个空键最大虚假预测 **`≤ 0.05`**，且在空键误预测率与准确率上严格优于同种子 `random_action_hash` 消融。

### 既有全部 15 项 Stage 3.8 v2 冻结门（阈值逐字不变，零放宽）
2–16：`S39_active_verify_remap`、`S39_drift_verify_cost`、`S39_body_transfer`、`S39_passive_continue`、`S39_noise_vs_shift`、`S39_calibration`、`S39_l3_revoke`、`S39_agent_no_body`、`S39_agent_cross`（+ `random_hash` 与 `first_order` 消融）、`S39_agent_first_person`、`S39_agent_offscreen`（+ `random_hash` 消融）、`S39_agent_async`、`S39_agent_grid_rot`、`S39_agent_arcade`（+ `random_hash` 与 `first_order` 消融）、`S39_ro_ckpt`。

- **工程边界**：`agency.rs ≤ 525` 行且 **0 处 `base_hold > 1` / `base_hold <= 1` / `let inertial`**；`isla-core ≤ 3,805` 行；仅 **1 个 `pub struct Agent`**；`graph.rs / zone.rs / events.rs / vision.rs / percept.rs` **0 字节改动**；`0` 警告、全单测与 `VERIFY_OK`。
- **停止条件**：本轮轻量删补丁按单轮收尾（仅当出现明确程序 bug 才考虑 1 次修复），封板后立即转入 **第 ② 步（D 部分：间接控制/工具链、非 2D 抽象感官流、多目标冲突 + 接通 `EpisodicMemory`）**。
