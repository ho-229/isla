# Stage 1 v5 预注册方案（已冻结）：有界局部反馈微扰收口

- 日期：2026-12-07
- 状态：**已冻结**（2026-12-07 用户确认；在 v4 报告 [stage1-v4-results-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage1-v4-results-zh.md) 基础上仅改 1 处局部反馈幅值公式，锁定单一统一参数点；v1–v4 全部失败判定保持原样）
- **全新未见确认种子**：**`2740..=2751`**（12 颗；`2340..=2651` 均已查看）
- **唯一改动（相对 v4 `0b3a21e`）**：保留全部已获因果证实的部件（DG `ValueHead` `H_dg=256, k_dg=4` + 1-bit Markov `L_persist` + Weber 慢迹死区与低频稀有增益 + 独立 `obs_mean` + 动作条件读出 + `REC_DECAY=0.75` + `H=64, k=8, η_h=0.20`），将无上界 `β = max(1.0, 2.5 * s_u)` 替换为**固定 `β = 0.75` + 逐隐元反馈微扰截断**：
  $$\Delta u_j = \text{clamp}\!\left(0.75 \sum_{d=0}^{D-1} g^{\text{fb}}_d W^{\text{fb}}_{jd} \delta_d,\; -0.5,\; +0.5\right), \qquad u^+_j = u^-_j + \Delta u_j$$
  - $\boldsymbol{\delta} = \mathbf{0}$ 时仍精确 $\Delta u_j = 0 \Rightarrow \mathbf{h}^+ = \mathbf{h}^-$ 零写入；
  - 消除 v4 中成熟槽 `||W^{out}||≈4, s_u≈1.5` 导致的 `|Δu_j|≈15` 暴力改写（保护 `G4` 切入 B 前 72 拍与 `G2` 非探针拍）；
  - `fixed_beta` 消融退回无截断固定 `β = 0.75`，直接检验 `±0.5` 截断的独立作用。
- **验收门**：与 v4 完全一致（零降门槛，`graph.rs < 900` 行，0 警告，13/13 单测 + `verify`，`SpikingBinary` 主线与 `SparseScalar` 参照分列）。失败门保持 FAIL；完成后随即推进 Stage 2。
