# Stage 1 预注册方案（v1，已冻结）：`isla-core` 无视觉先验最小稀疏两相图

- 日期：2026-12-07
- 状态：**已冻结**（2026-12-07 用户确认冻结；以 Git 提交与 `sha256sum` 锁定，先冻结后实现并在 `192.168.0.102` 运行）
- 目标仓库：`/run/media/ho229/Document/Projects/rust/isla`（仅修改 `isla-core` 与 `isla-bench` 评测命令，不动旧仓 `isla-legacy-20261207` / `isla-pong2`）
- **核心范围（不带 2D 视觉先验）**：直接检验 `isla-core` 图核本身的数学原理——修复旧 `recurrent_cooperation` 暴露的 **5 个数学缺陷**，用 **4 个极快无空间先验试金石** 证伪。本轮**不**刷 Pong 接球率（接 `sensory_2d` 视觉前端跑 `arcade` + `grid` 属 Stage 2）。
- **先验分工**：
  - 本轮 `graph` 模块**完全不知道 `(width, height)` 或 2D 邻域**，仅接收抽象稀疏/二值比特向量 $\mathbf{s}_t \in \{0,1\}^D$、实际执行键 $a_t \in \{0,\dots,A-1\}$、实得效用 $u_t$、努力 $e_t$、`missing` 与 `reconnect`。
  - 既有 2D `events.rs` 保留在显式声明的 `sensory_2d` 空间前端位置，不混入图核。

---

## 1. 针对旧表征图的 5 项数学修复与竞争解释

| 旧图缺陷（`isla-pong2`） | 本轮最小修复（`isla-core::graph`） | 同期消融对照（验证必要性） |
|---|---|---|
| 1. 纯正权 $w \in [0.31, 0.71)$，无抑制 | **有符号 E-I 权重** $W^{\text{in}}, W^{\text{out}}, W^{\text{skip}} \in [-W_{\max}, W_{\max}]$ + **`k-WTA` 侧抑制** | `positive_only`（强制 $W^{\text{in}} \ge 0$） |
| 2. 无方向 Brier 标量 + 单下游截断 + 固定随机感受野 | **两相局部对比学习（`minus/plus`）**：$\Delta W^{\text{in}}_{ji} \propto (h^+_j - h^-_j) x_i$（汇总全部输出残差，零全局 BP） | `fixed_hidden`（$\eta_h = 0$，固定 Reservoir）；<br>`fa_random_fb`（固定随机反馈矩阵 $B$，无权值转置） |
| 3. 边际残差加权平均 + `IDLE=32` 删旧边 | **log-odds 空间加法合成**（条件偏残差）+ **休眠情景永不因闲置淘汰** | —（与 `single_slot` 对照联合检验） |
| 4. 单一超短衰减 $0.5^t$ + 独立边际多步糊化 | **多时间尺度迹** $\alpha_\ell \in \{1, \tfrac{1}{4}, \tfrac{1}{16}, \tfrac{1}{64}\}$ + **稀疏锐化 `top-k`/阈值多步只读推演** | `single_fast_trace`（仅 $\alpha = 0.5$）；<br>`soft_marginal_rollout`（软概率直接喂下一步） |
| 5. 单峰均值相消 + `reconnect()` 清空慢证据 | **潜在情景槽 $z_t \in [0, 8)$**（仅写激活槽，未选旧槽零写入）+ **跨 `reconnect` 累积块内合法结算的损失差** + **动作对照过滤无关漂移** | `single_slot`（禁招募 $M_{\max}=1$）；<br>`wipe_on_reconnect`（重连清空候选滑窗） |

**主线与参照分开报告**：
- **脉冲/二值主线（`Mode::SpikingBinary`）**：隐层激活为严格 1-bit 稀疏脉冲 $\mathbf{h} \in \{0,1\}^H$（每拍恰好最多 $k$ 个细胞发放）；
- **同构稀疏标量参照（`Mode::SparseScalar`）**：同一拓扑与邻接表，仅将隐层输出改为 $\text{top-}k(\sigma(u_j - \theta_j)) \in [0,1]$，单独报告，**不**冒充脉冲主线通过。

---

## 2. 冻结数学方程（快尺度局部数学 + 慢尺度生态治理）

### 2.1 输入迹与合法状态（严格领域无关）
对当前观测 $\mathbf{s}_t \in \{0,1\}^D$（在 $L=4$ 个时间尺度 $\alpha \in [1.0, 0.25, 0.0625, 0.015625]$ 上维护标准 **peak-1 突触脉冲迹**，避免单拍闪光被 $\alpha = 1/64$ 压扁至 `0.0156`）：
$$\mathbf{r}^{(\ell)}_t = \max\!\big((1 - \alpha_\ell)\,\mathbf{r}^{(\ell)}_{t-1},\; \mathbf{s}_t\big) \in [0, 1]^D$$
对候选/实际执行动作 $a \in \{0,\dots,A-1\}$，构造拼接特征向量 $\mathbf{x}_t(a) = [\mathbf{r}^{(0)}_t, \dots, \mathbf{r}^{(L-1)}_t, \mathbf{e}(a)] \in \mathbb{R}^F$（$F = L D + A$；仅遍历非零项 $x_i > 10^{-3}$）。
- `missing()`：清空全部 $\mathbf{r}^{(\ell)}$ 与 `has_prev`，不学习、不产生 transition；
- `reconnect(opening)`：清空全部 $\mathbf{r}^{(\ell)}$ 后以 `opening` 初始化 $\mathbf{r}^{(\ell)}_0 = \mathbf{s}_0$，**不**产生跨空档跃迁；若 $M > 1$ 则状态置 `Unknown`，**保留**慢速情景候选滑窗与 `recent` 读出（见 §2.4）。

### 2.2 快尺度前向（`minus` 相）与两相局部学习（`plus` 相）
给定隐层容量 $H = 64$、稀疏度 $k = 8$（$12.5\%$；支持配置）、权重初值 $W^{\text{in}}_{ji} \sim U[-0.25, 0.25]$（`positive_only` 消融取 $U[0, 0.25]$ 并截断 $\ge 0$）、$W^{\text{out}}, W^{\text{skip}}, b, c = 0$、权重上界 $W_{\max} = 4.0$：
1. **`minus` 相（动作 $a_t$ 发出后、真实 $\mathbf{s}_{t+1}$ 到达前）**：
   $$u^-_j = b_j + \sum_{i:\, x_i > 0} W^{\text{in}}_{ji}\, x_i, \qquad \mathbf{h}^- = \text{Select}_k(\mathbf{u}^- - \boldsymbol{\theta})$$
   在当前激活槽 $m$ 上计算 **log-odds 预测**：
   $$\ell^{(m)}_d = c^{(m)}_d + \sum_{j \in \mathbf{h}^-} W^{\text{out},(m)}_{dj}\, h^-_j + \sum_{i:\, x_i > 0} W^{\text{skip},(m)}_{di}\, x_i, \qquad \hat{y}^{(m)}_d = \sigma(\ell^{(m)}_d)$$
2. **`plus` 相（真实 $\mathbf{s}_{t+1}$ 到达后，仅当 `learn && transition_valid && prev_action.is_some()` 且当前处于未暂停的 `Provisional/Confirmed(m)`）**：
   - 输出残差（严格局部 log-loss / Bernoulli 梯度）：$\delta_d = s_{t+1, d} - \hat{y}^{(m)}_d \in (-1, 1)$；
   - 局部反馈驱动（主臂 $W^{\text{fb}} = (W^{\text{out},(m)})^\top$，第 1 步由 `h^-` 打破对称；对照臂 `fa_random_fb` 为固定随机有符号矩阵 $B_{jd} \sim U[-0.5, 0.5]$；$\beta = 1.5$）：
     $$u^+_j = u^-_j + \beta \sum_{d=0}^{D-1} W^{\text{fb}}_{jd}\, \delta_d, \qquad \mathbf{h}^+ = \text{Select}_k(\mathbf{u}^+ - \boldsymbol{\theta})$$
     *关键性质*：$\boldsymbol{\delta} = \mathbf{0}$ 时 $\mathbf{u}^+ = \mathbf{u}^- \Rightarrow \mathbf{h}^+ = \mathbf{h}^-$，**自动零写入**。
   - 局部权重更新（$\eta_h = 0.05,\; \eta_o = 0.15$，按活跃输入范数归一化 `norm = 1 + ||x||^2` / `1 + k`，带微衰减 $\lambda = 10^{-4}$ 与截断 $[-W_{\max}, W_{\max}]$）：
     $$\Delta W^{\text{in}}_{ji} = \frac{\eta_h}{\text{norm}_x}(h^+_j - h^-_j)\, x_i, \qquad \Delta b_j = \eta_h (h^+_j - h^-_j)$$
     $$\Delta W^{\text{out},(m)}_{dj} = \frac{\eta_o}{1 + k}\, \delta_d\, h^-_j, \qquad \Delta W^{\text{skip},(m)}_{di} = \frac{\eta_o}{\text{norm}_x}\, \delta_d\, x_i, \qquad \Delta c^{(m)}_d = \eta_o\, \delta_d$$
   - **稳态阈值适应**（慢变量，防死神经元与赢家通吃，$\eta_\theta = 0.01$，目标率 $\rho = k / H$）：
     $$\theta_j \leftarrow \text{clamp}\big(\theta_j + \eta_\theta\, (h^-_j - \rho),\; -2.0,\; 2.0\big)$$
   - *注*：多槽（$M > 1$）时为防止 B 场改写共享 $W^{\text{in}}$ 破坏 A 场旧槽编码，本轮主臂在首次招募第 2 槽前共同学习 $W^{\text{in}}$，分裂后冻结既有槽共用的 $W^{\text{in}}$（仅新/活跃槽读出 $W^{\text{out},(m)}, W^{\text{skip},(m)}$ 学习）；**同时**记录若 `W^{in}` 继续更新是否导致干扰的对照（`plastic_shared_win`）。

### 2.3 独立效用读出与只读多步前瞻 `query(&self, action)`
- 效用读出与感觉转移**严格解耦**（无奖阶段 `u = 0` 不污染效用，奖励反转不改任何感觉权重）；其中 $\mathbf{h}^{\text{obs}}_t$ 仅以瞬时观测特征 $[\mathbf{s}_t, \mathbf{0}, \dots, \mathbf{0}]$ 计算（不含旧延迟迹与动作位，保证 `reconnect()` 后末端学习与多步推演语义一致）：
  $$\hat{u}(\mathbf{s}_t) = v_0 + \sum_{d:\, s_d=1} w^V_d + \sum_{j \in \mathbf{h}^{\text{obs}}_t} u^V_j h^{\text{obs}}_{t,j}$$
  仅以实得 $u_t$ 更新 $\Delta w^V, \Delta u^V, \Delta v_0 \propto \eta_v (u_t - \hat{u}(\mathbf{s}_t))$（$\eta_v = 0.2$）。
- **只读 $K$ 步推演（`query_depth(&self, first_action, depth)`，`&self` 零副作用）**：
  - 在只读局部副本上（不改 `self` 任何字段）：第 1 步喂入 `first_action` 得 $\hat{\mathbf{y}}_1$；
  - **主臂（稀疏锐化）**：取 $\tilde{s}_{1,d} = 1[\hat{y}_{1,d} \ge 0.5]$（若全 $< 0.5$ 则置 0）作为下一步观测继续推演至 `depth` 步（后续步按动作集合取最大期望累计效用 $\sum_{\tau=1}^K \gamma^{\tau-1} \hat{u}(\tilde{\mathbf{s}}_\tau)$，$\gamma = 0.95$）；
  - **对照臂（`soft_marginal_rollout`）**：直接把连续概率 $\hat{\mathbf{y}}_\tau \in [0,1]^D$ 喂入下一步迹。

### 2.4 慢尺度生态治理：跨 `reconnect` 潜在情景门 $z_t$（$M_{\max} = 8$）
- **逐拍 `learn` 掩码（修复旧 P0 漏洞）**：宏块长度 `BLOCK_LEN = 32` 个有效动作转移（试金石流紧凑；仅计数 `transition_valid && prev_action.is_some()` 且**相邻重复 `(before, a, after)` 合并为 1 次**）。**仅 `learn == true` 的拍**写入块内 `learn_buf`；`learn == false` 期间成熟槽**严格零写入**（即便同一块内混有冻结与学习拍，冻结拍也不进入 `learn_buf`）。
- **严格事前动作敏感掩码（抗无关漂移/耗砖）**：用**块前冻结参数**与严格事前状态 $\mathbf{r}_t$（绝不看 $\mathbf{s}_{t+1}$）计算每个比特 $d$ 在 `{models[0..M], recent}` 上的最大动作预测极差，加死区 `0.15` 过滤有限样本噪声：
  $$g_d = \max_{p \in \{0,\dots,M-1,\text{rec}\}}\;\max_{a,b \in [0,A)} \big|\hat{y}^{(p)}_d(a) - \hat{y}^{(p)}_d(b)\big|, \qquad w^{\text{act}}_d = \max(0,\; g_d - 0.15)$$
  对每个有效转移计算加权二元交叉熵（预测截断到 $[10^{-4}, 1-10^{-4}]$；若 $\sum_d w^{\text{act}}_d = 0$ 则该拍权重为 0、不计相对优势）：
  $$L^{(p)}_t = \frac{\sum_{d=0}^{D-1} w^{\text{act}}_d \cdot \text{BCE}\big(s_{t+1,d},\; \hat{y}^{(p)}_d(a_t)\big)}{\max(\sum_d w^{\text{act}}_d,\; 10^{-3})}$$
  对与动作无关的慢消耗/重填干扰位，各动作预测相同 $\Rightarrow w^{\text{act}}_d = 0$；对新情景中刚变为受控的新比特，`recent` 预热 2 块后产生动作极差 $\Rightarrow w^{\text{act}}_d > 0$。
- **块级冻结 prequential 比较（滑窗 `WIN = 6`，`REC_WARM = 2`）**：
  - 块内用块前冻结参数评估全部 `models[0..M]` 与快跟踪候选 `recent`（独立读出 $W^{\text{out,rec}}, W^{\text{skip,rec}}, c^{\text{rec}}$，共享只读 $\mathbf{h}^-$ 不改写 $W^{\text{in}}$，快学习率 $\eta_{\text{rec}} = 0.25$）；
  - 块末将成对块均损失差 $b_{p,q} = \bar{L}_q - \bar{L}_p$ 推入长度 6 的环形队列；
  - `Unknown → Confirmed(best)`：滑窗均值损失最低者 `best` 相对次低者 `second` 满足 $k \ge 2$、$k_+ = k$（$k=2$）或 $k_+ \ge \lceil 0.75 k \rceil$、$\bar{b} \ge \delta_{\text{sw}} = 0.08$（$k \ge 3$ 需 $r = \bar{b}/(\text{se}+10^{-9}) \ge 2.0$）且未被 `recent` 反证；
  - `Confirmed(cur) → Confirmed(best)`：$k \ge 3$、$k_+ \ge \lceil 0.75 k \rceil$、$\bar{b} \ge \delta_{\text{sw}}$、$r \ge 2.5$ 且 `best` 未被反证；
  - `Confirmed(cur) → Unknown`（反证撤回）：`recent` 预热 $\ge 2$ 块，相对 `cur` 满足 `passes_switch(delta_rec)`（$\delta_{\text{rec}} = 0.15$）且多槽时 $\bar{b}_{\text{rec,cur}} \ge 0.5\max(0, \min_{j\ne\text{cur}}\bar{b}_{\text{cur},j})$；单槽时设 `paused = true` 保护 `models[0]`；
  - **招募新槽（`learn_buf` 非空且 $M < 8$）**：`recent` 预热 $\ge 2$ 块，此后对**所有**旧槽 $m$ 满足 $k \ge 4$（$k=4$ 须 4/4，$k=5,6$ 须 $\ge 80\%$）、$\bar{b}_{\text{rec},m} \ge \delta_{\text{rec}} = 0.15$、$r \ge 3.0$ → 从零以 $\eta_{\text{rec}}$ 拟合**最近 2 个均支持新槽（`b > 0`）的纯新块 `learn_buf`** 初始化 `models[M]`（绝不混入旧 EMA 残余），切至 `Confirmed(M)`，清空 `recent` 与 `rec_wins`。**旧槽永不因闲置被删除或覆盖。**
  - **`reconnect()` 行为**：清瞬态迹与未满半块缓冲，多槽时置 `Unknown`，**保留 `recent` 与已结算的 `rec_wins` 跨重连累积**（对照臂 `wipe_on_reconnect` 则清空）。

---

## 3. 四个裸图试金石与事前冻结验收门（全部 12 种子 `2340..=2351`）

全部计分均以**整段总有效步数 $T = C + E + U$** 为分母，**事前冻结**以下三条反作弊规则：
1. **单槽禁白拿分**：若某臂在切换后的 B 段未形成与 A 不同的主槽（`dom_B == dom_A` 或平票），则 **B 段 `C/T` 强制记 `0.0`**（恢复段 A 仍按实际是否输出 `dom_A` 计分，不连坐清零）；
2. **持续恢复延迟**：切换后首次出现**连续 $\ge 2$ 个已结算宏块**稳定输出正确槽号的首拍偏移；
3. **跳变拆分**：`wrong_slot_jumps` 仅计 `Confirmed(i) → Confirmed(j)` 且 $j \ne \text{expected}$；`unknown_transitions` 单独报告。

| 试金石 | 任务构造（零 2D 先验，纯匿名二值流） | 主线（`SpikingBinary`）验收门（12 种子） | 关键对照预期 |
|---|---|---|---|
| **G1 非单调条件计算** | $D=9$（`x1, x2, g` + 5 随机干扰 + 1 输出位 `y`），$A=2$：在下一拍 `y` 呈现 $(x_1 \oplus x_2) \oplus (g \land a_t)$；在线训练 4,096 拍，冻结评测 1,024 拍 | **≥ 10/12** 冻结准确率 **≥ 0.90**（Brier < 0.10） | 显著高于 `positive_only` 与 `fixed_hidden`（并列报 `fa_random_fb`） |
| **G2 延迟历史反转** | 连续流（无 episode 标志，$D=8, A=2$：`c0, c1, p0, p1` + 3 干扰位 + 1 结果位 `y`）：1 拍互斥规则灯（2-bit one-hot：`c0` / `c1`）→ **$T \in \{4, 16, 32\}$** 拍干扰延迟 → 互斥探针（`p0` / `p1`）+ 实键 $a$ → 下一拍结果位 $p \oplus c \oplus a$ → 间隔 $2T$ 拍空白/干扰进入下一试次；各训练 512 试次、冻结测 128 试次 | $T=4, 16$ **≥ 10/12 ≥ 0.85**；$T=32$ 报告实测值（预期 **≥ 0.75**） | $T=16$ 上较 `single_fast_trace` 高 **≥ +0.25** |
| **G3 多步延迟效用组合** | 无奖期学全分支动作树（$D=12, A=2$，每节点唯一 2-hot 编码）：**2 步** $s_0 \xrightarrow{a_0} s_1 \xrightarrow{a_1} s_2$（7 态 4 叶）与 **3 步** $\to s_3$（15 态 8 叶）；`reconnect()` 后仅在末端叶给一对 `+1/-1` 效用（其余 `0`，再测一次**奖惩对调**）；从 $s_0$ 冻结首次自由选择 | 2 步与奖惩对调 **≥ 11/12 正确率 ≥ 0.90**；3 步 **≥ 10/12 ≥ 0.85**；奖惩对调后感觉预报**逐值不变** | 对比 `soft_marginal_rollout` 报告 2 步/3 步差距 |
| **G4 情景切换与旧权保护** | $D=8, A=2$：4 个受控 1-hot 态位按动作条件置换 `A → B → A`（各 2,048 拍，如 A 顺/逆循环移位、B 反向置换），同时含 **4 个与动作无关的慢消耗/重填干扰位**（模拟打砖）；分测 **(a) 连续无重连**、**(b) 每 128 拍 `reconnect()`**、**(c) `A→A` 耗砖假切换** | (a)(b) **≥ 10/12** 分化（`dom_B ≠ dom_A`）、恢复段持续恢复且后半 `C/T ≥ 0.80`、**切离 A 槽（暂停及 B 槽激活）期间旧槽 A 权重严格零写入**、错槽跳变 ≤ 1；<br>(c) 假切换 **≤ 1/12** 误裂 | (b) 显著优于 `wipe_on_reconnect`；回 A 冻结预报精度显著高于 `single_slot`（并列报 `plastic_shared_win`） |

**工程与效率硬门**：
- `isla-core` 总代码保持精简（目标新增 **< 900 行**）、零环境依赖、0 编译警告；
- 覆盖单测：非法输入不变、`query(&self)` 只读不变、混合 `learn=false/true` 块内零泄漏、任意块中途 `save_bytes/load_bytes` 续行逐字节一致、奖励/努力翻转对感觉与情景状态零影响；
- 102 单核 `release` 实测 `ticks/sec`、`mean_spikes/tick` 与 `edge_visits/tick`；
- **回退线**：若 `SpikingBinary` 某门失败而 `SparseScalar` 通过，保留失败判定并定位是离散 `h^+ - h^-` 过硬还是 $\beta$/稳态阈值问题；若两者皆败，直接止损重审数学公式，**不**调参硬凑或跳过 Stage 1 直接去接 Pong。
