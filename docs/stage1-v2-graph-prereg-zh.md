# Stage 1 v2 预注册方案（已冻结）：去饱和稀疏迹、动作算子与可预测性门控两相图

- 日期：2026-12-07
- 状态：**已冻结**（2026-12-07 用户确认；在 v1 失败止损报告 [stage1-v1-results-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage1-v1-results-zh.md) 的根因诊断基础上冻结，先提交锁 SHA-256 再实现并在 `192.168.0.102` 运行；v1 失败判定与证据保持原样不改判）
- 目标仓库：`/run/media/ho229/Document/Projects/rust/isla`（仅修改 `isla-core::graph` 与 `isla-bench`）
- **全新未见确认种子**：**`2440..=2451`**（12 颗；v1 的 `2340..=2351` 已查看，不复用为确认门）
- **先验边界不变**：`isla-core::graph` 完全不感知 `(width, height)`、2D 邻域、物体标签或裁判标志；`sensory_2d` 仍独立在外。

---

## 1. 针对 Stage 1 v1 失败的 4 项最小数学修正（零任务捷径）

| v1 实测失败证据（`2340..=2351`） | v2 最小数学修正（全部局部、领域无关） | 同期消融对照 |
|---|---|---|
| 1. `peak-1` 慢迹在连续流常驻 `0.94..0.99`，G1 34/38 稠密（`edge_visits=2444`, `norm_x≈30`），G4 纯平稳 A 仅 `0.497` | **慢基线适应 + 稀疏死区**：维持局部慢均值 $\bar{r}^{(\ell)}_d$（$\alpha_{\text{bg}} = \tfrac{1}{256}$，仅 `learn=true` 更新），取 $q^{(\ell)}_d = \text{deadzone}(r^{(\ell)}_d - \bar{r}^{(\ell)}_d,\; \tau = 0.08)$。高频白噪声/常亮背景自动归零，稀有事件慢迹保留异号稀疏脉冲 | `uncentered_peak`（退回 v1 原始未去基线 `peak-1` 迹） |
| 2. G1 `fixed_hidden`（`0.606`）在 10/12 脉冲与 11/12 标量种子反超 `full`（`0.547`）；8/9 纯白噪声位污染 `W^{in}` | **输出位可预测性门控 + 小 $\beta$ + 翻转行衰减**：按每输出位 $d$ 的在线 prequential 相对基准损失改善 $g^{\text{fb}}_d \in [0,1]$ 门控反馈（纯白噪声位 `L_model ≥ L_base ⇒ g^{fb}_d = 0`）；$\beta = 0.75, \eta_h = 0.20$；仅对 `h^+_j ≠ h^-_j` 的翻转行施加 `λ_in = 3e-3` 修剪无关输入权 | `no_skill_gate`（强制 $g^{\text{fb}}_d = 1$）；<br>`fixed_hidden`（要求 `full` **反超**）；<br>`positive_only`；`fa_random_fb` |
| 3. 1-bit `e(a)` 加性拼接被 36 维连续迹淹没（仅占 3.4% 能量） | **动作条件预测算子**：共享一次稀疏编码 $\mathbf{h}^-(\mathbf{q}_t)$，每槽按实执行动作 $a \in \{0,\dots,A-1\}$ 维护独立读出 $(W^{\text{out},(m,a)}, W^{\text{skip},(m,a)}, c^{(m,a)})$（G1 固定 `a` 仍为 2/3-bit 奇偶校验、G2 固定 `a` 仍为延迟 XOR，绝不可线性求解）；`W_max = 6.0` 防稀有事件 logit 截断 | —（同时保留 G4 `single_slot`、`wipe_on_reconnect`、`plastic_shared_win`） |
| 4. `recent` 长期拟合旧场 A 滞后，且 G4 `sham_deplete` 脉冲误裂 `6/12`；G4(b) `128/32` 存在 `0.50` 数学上限 | **快跟踪器块末指数遗忘**：每块拟合 `learn_buf` 前对 `recent` 乘 `0.75`（`η_rec = 0.35`），平稳期略保守于成熟槽（防假裂）、切换后 1–2 块立即反转；`BLOCK_LEN = 24`（128 拍重连段含 `⌊127/24⌋ = 5` 个满块 `< REC_WARM(2)+k(4)=6`，`wipe_on_reconnect` 数学上仍无法单段招募，恢复段理论 `C/T` 上限 `80/128 = 0.625`） | `wipe_on_reconnect`；`single_slot`；`plastic_shared_win` |

**主线与参照继续分列**：`Mode::SpikingBinary`（严格 1-bit `k-WTA` 稀疏脉冲，主线）与 `Mode::SparseScalar`（同构 `top-k(sigmoid)` 参照）独立报告。

---

## 2. 冻结数学方程（`H = 64, k = 8, L = 4`）

1. **去饱和稀疏适应迹**（$\alpha \in [1.0, 0.25, 0.0625, 0.015625]$，`single_fast_trace` 仅 `[0.5]`；$\alpha_{\text{bg}} = \tfrac{1}{256}$；$\tau = 0.08$）：
   $$r^{(\ell)}_{t,d} = \max\!\big((1 - \alpha_\ell)\, r^{(\ell)}_{t-1,d},\; s_{t,d}\big), \qquad q^{(\ell)}_{t,d} = \begin{cases} r^{(\ell)}_{t,d} - \bar{r}^{(\ell)}_{t,d} & |r^{(\ell)}_{t,d} - \bar{r}^{(\ell)}_{t,d}| \ge \tau \\ 0 & \text{otherwise} \end{cases}$$
   慢基线 $\bar{r}^{(\ell)}_d$ 初值为 `0`、仅在 `learn == true && obs.is_some()` 于计算完当拍特征后更新（`learn == false` 严格零写入）；`missing()` / `reconnect()` 清空瞬态 $r^{(\ell)}$ 而**保留**慢基线 $\bar{r}^{(\ell)}$。只读推演 `query_depth` 复用冻结的 $\bar{r}^{(\ell)}$。
2. **`minus` 相与动作条件 log-odds 预测**（$F = L D$，每拍仅编码一次；初值 $W^{\text{in}} \sim U[-0.25, 0.25]$，`positive_only` 取 $U[0, 0.25]$ 并截断 $\ge 0$；读出初值 `0`；$W_{\max} = 6.0$）：
   $$u^-_j = b_j + \sum_{i:\, q_i \ne 0} W^{\text{in}}_{ji}\, q_i, \qquad \mathbf{h}^- = \text{Select}_k(\mathbf{u}^- - \boldsymbol{\theta})$$
   $$\ell^{(m,a)}_d = c^{(m,a)}_d + \sum_{j \in \mathbf{h}^-} W^{\text{out},(m,a)}_{dj}\, h^-_j + \sum_{i:\, q_i \ne 0} W^{\text{skip},(m,a)}_{di}\, q_i, \qquad \hat{y}^{(m,a)}_d = \sigma(\ell^{(m,a)}_d)$$
3. **局部可预测性门控**（仅在 `learn && action_transition_valid` 使用**更新前**预测更新，$\alpha_{\text{sk}} = \tfrac{1}{256}$，初值 $\ln 2$，预热 `64` 步；$p_{\text{base},d} = \text{clamp}(\bar{r}^{(0)}_d, 10^{-3}, 1 - 10^{-3})$）：
   $$\text{rel\_skill}_d = \frac{L_{\text{base},d} - L_{\text{model},d}}{\max(L_{\text{base},d},\; 0.01)}, \qquad g^{\text{fb}}_d = \text{clamp}\!\left(\frac{\text{rel\_skill}_d - 0.005}{0.045},\; 0.0,\; 1.0\right)$$
4. **`plus` 相局部两相更新**（仅 `learn && action_transition_valid` 且激活槽未暂停；$\delta_d = s_{t+1,d} - \hat{y}^{(m,a)}_d$；$\beta = 0.75, \eta_h = 0.20, \eta_o = 0.20, \lambda_{\text{in}} = 3\times 10^{-3}, \lambda_o = 5\times 10^{-4}, \eta_\theta = 0.01$）：
   $$u^+_j = u^-_j + \beta \sum_{d=0}^{D-1} g^{\text{fb}}_d\, W^{\text{fb}}_{jd}\, \delta_d, \qquad \mathbf{h}^+ = \text{Select}_k(\mathbf{u}^+ - \boldsymbol{\theta})$$
   - 主臂 $W^{\text{fb}}_{jd} = W^{\text{out},(m,a)}_{dj}$；`fa_random_fb` 用固定随机矩阵 $B_{jd} \sim U[-0.5, 0.5]$；$\boldsymbol{\delta} = \mathbf{0}$ 时 $\mathbf{h}^+ = \mathbf{h}^-$ **自动零写入**。
   - 仅对 `dh_j = h^+_j - h^-_j != 0` 的行 $j$：先整行乘 $(1 - \lambda_{\text{in}})$ 修剪无关权，再加 $\tfrac{\eta_h}{1 + \|\mathbf{q}\|^2}\, dh_j\, q_i$ 与 $\Delta b_j = \eta_h\, dh_j$。
   - 仅更新当前 `(m, a)` 读出：$\Delta W^{\text{out}} = \tfrac{\eta_o}{1+k} \delta_d h^-_j$、$\Delta W^{\text{skip}} = \tfrac{\eta_o}{1+\|\mathbf{q}\|^2} \delta_d q_i$、$\Delta c = \eta_o \delta_d$（乘 $1 - \lambda_o$，截断 $[-W_{\max}, W_{\max}]$）。
   - 多槽分裂后（$M > 1$）冻结共享 $W^{\text{in}}, b, \theta$（`plastic_shared_win` 除外）。
5. **解耦效用读出与只读多步推演**：与 v1 相同（$\mathbf{h}^{\text{obs}}_t$ 仅吃瞬时观测特征，`V` 步长按 `1 + ||s||^2 + ||h||^2` 归一化，$\eta_v = 0.2, \gamma = 0.95$；奖励/努力翻转对感觉与情景状态零影响）。
6. **慢尺度情景门 $z_t \in [0, 8)$**：`BLOCK_LEN = 24, WIN = 6, REC_WARM = 2, ACT_DEADZONE = 0.15, δ_sw = 0.08, δ_rec = 0.15`；逐拍 `learn` 掩码、相邻重复 `(before, a, after)` 合并、块前冻结参数计算 $w^{\text{act}}_d$ 与 $L^{(p)}_t$；块末拟合 `recent` 前对其读出权乘 `0.75` 再以 `η_rec = 0.35` 单遍拟合 `learn_buf`；招募新槽从零以 `η_rec = 0.35` 拟合最近 2 个纯新块 `learn_buf`；`reconnect()` 清瞬态迹、未满半块与 `pair_wins`，保留 `recent` 与 `rec_wins`（`wipe_on_reconnect` 清空）。

---

## 3. 验收门（12 颗全新未见种子 `2440..=2451`）

沿用 v1 三条反作弊规则（单槽/未分化 B 段 `C/T` 强制 `0.0`；持续恢复需连续 $\ge 2$ 结算宏块；`wrong_slot_jumps` 与 `unknown_transitions` 拆分）：

| 门 ID | 任务构造（G1–G3 与 v1 完全一致，不降难度） | 主线（`SpikingBinary`）验收门 | 关键对照预期 |
|---|---|---|---|
| **G1_full** | $D=9, A=2$，$(x_1 \oplus x_2) \oplus (g \land a_t)$ + 5 随机干扰；训 4,096 / 测 1,024 | **≥ 10/12** `acc ≥ 0.90` & `brier < 0.10`，且均值 **`full > fixed_hidden`** | 胜过 `fixed_hidden`、`no_skill_gate`、`uncentered_peak`、`positive_only` |
| **G2_t4 / G2_t16** | $D=8, A=2$ 连续流互斥规则灯 → $T \in \{4,16,32\}$ → 探针+`a` → $p \oplus c \oplus a$ → $2T$ 间隔（512 训 / 128 测） | $T=4,16$ **≥ 10/12 `acc ≥ 0.85`**；$T=16$ 较 `single_fast_trace` 高 **≥ +0.25**（$T=32$ 报告项，预期 ≥ 0.75） | 胜过 `single_fast_trace` 与 `uncentered_peak` |
| **G3_depth2 / G3_depth3** | $D=12, A=2$ 唯一 2-hot 全分支树（2 步 7 态 4 叶 / 3 步 15 态 8 叶）+ `reconnect` 叶效用 + 奖惩对调 | 2 步 **≥ 11/12 `init&rev ≥ 0.90`**；3 步 **≥ 10/12 `init&rev ≥ 0.85`**；感觉/情景逐字节不变 | 胜过 `soft_marginal_rollout` |
| **G4_continuous** | $D=8, A=2$ 4 受控 1-hot 置换 `A→B→A`（各 2,048 拍）+ 4 慢耗砖干扰 | **≥ 10/12** 分化、持续恢复、后半 **`C/T ≥ 0.80`**、切离 A 期严格零写入、错槽跳变 ≤ 1 | 回 A 冻结精度显著高于 `single_slot` |
| **G4_reconnect_128** | 同上，每 128 拍 `reconnect()`（每段 5 满块 `< 6`） | **≥ 10/12** 分化、持续恢复、后半 **`C/T ≥ 0.55`**（数学上限 `80/128 = 0.625`）且已确认精度 **`C/(C+E) ≥ 0.98`**、零写入、错槽跳变 ≤ 1 | `wipe_on_reconnect` 应 `≤ 1/12` 分化 |
| **G4_sham_deplete** | `A→A→A` 加速耗砖假切换 | **≤ 1/12** 误裂 | — |

**工程硬门**：`crates/isla-core/src/graph.rs` 精简至 **< 900 行**（含单测）、0 警告、全量单测与 `verify` 通过、报告单核 `ticks/sec`、`mean_spikes/tick` 与 `edge_visits/tick`。

**回退线**：失败门保持失败；若脉冲主线与标量参照分叉则定位离散 `k-WTA` 对比步长；若 G1/G2 仍双败则止损分析 `rel_skill` 与 `h^+ - h^-` 翻转率，不调参挑种子、不跳过 Stage 1 接 Pong。
