# ISLA：方向与工程规则（精简 2-crate 架构）

## 项目方向

构建一个**纯 CPU、零 GPU、通用在线学习器**：策略是穿过已学习的、动作条件化因果世界表示的路径；目标内容从实际经历的效用（`utility`）中形成。Pong 只是检验环境之一，不是算法定义。

- **主线与参照**：稀疏事件驱动 / 脉冲路径是目标实现（只遍历活跃事件 $k \ll N$，复杂度 $O(k \cdot d)$，热路径零 `HashMap` 与零每拍堆分配）。同构稀疏连续标量只作核对公式与受控差异的参照，其结果不计为脉冲主线通过。
- **架构分工（2-crate 硬隔离）**：
  - `crates/isla-core`：环境无关的纯 Rust 内存内学习核（仅依赖 `serde`/`serde_json`）。**严禁**依赖任何环境或 GUI crate。对外保持极简语言无关纯值 API（`step` / `query(&self)` / `reconnect` / `missing` / `save_bytes` / `load_bytes`），将来需要接外部进程/任意 sensory 时再在外面包薄 IPC 壳，探索期不提前引入 DSL 或跨进程 IPC。
  - `crates/isla-bench`：物理环境适配器（单板球场 `arcade`、非球拍 2D 网格探针 `grid` 等）、消融与反事实 runner、统一 CLI。
- **体量硬纪律（防止重新长成 20 万行）**：
  - `isla-core` 保持精简可读（目标 **< 2,000–3,000 行**）；
  - 不保留 `v1..v50` 平行历史代码或一次性 bin；实验版本靠 Git commit 与远端归档追溯；
  - 任何新增层级必须内置一键消融（`Ablation`），且只有在相对下层底座产生可归因正净收益时才保留；亏损或失配时必须能自动撤回交还下层（取消无超时硬保持）。

## 学习边界

`isla-core` 每拍只接收：

- 匿名感觉活动（`SensoryInput`，经严格尺寸与二值范围校验）；
- 上一拍**实际已经执行**的动作副本（`prev_action: Option<u16>`，`efference copy`）；
- 在线实得 `utility`（`f32`）与努力 `effort`（`f32`）；
- 真缺测/删失（`frame: None` 或 `missing()`）与真实装置/相机中断（`reconnect(opening)`）。

禁止 `isla-core` 接收、推断或保存：

- simulator state、物体标签、几何/碰撞方程、裁判判分/发球/清架标志、未来结果或 oracle label；
- host-side successor table、轨迹、replay 内容或 proposed action；
- BP/autodiff 预训练、外部监督表或把 readout 伪装成神经活动的语义缓存。

生命周期铁律：

- `missing()` / `frame: None`：不注入感觉、不产生 observed transition、不学习，清理瞬态资格迹与帧连续性；
- `reconnect(opening)`：断开单拍跃迁（绝不跨空档伪造 `(before, after)`），清理瞬态资格迹；允许跨真实重连保留**各段内已合法结算的慢速块级证据**；
- `prev_action == None`：不得产生动作条件化 transition 或责任；
- `query(&self, candidate)`：借用规则强制只读，绝不修改任何状态、权重、RNG 或时钟；
- `save_bytes` / `load_bytes`：完整图状态（含块中途未结算统计），须通过任意拍中途存盘读盘续行逐字节一致验证；
- 情景/多槽保护：未获选旧槽严格零写入；`Unknown` 期间禁止修改任何成熟旧槽。

## 发育与可撤回授权原则

- 实际经历可以一次记住；提高对某种解释、动作关系、归属或策略的信任时，须对比具体替代解释的事前预测；相同预测不增加相对优势。
- 新通路从旁观与预测起步，在多次容许替代解释胜出的经历中得到确认后才渐进获得偏置/动作权限；新反证到来时必须能撤回至 `Unknown` 并交还下层。
- 置信度须能由后续真实经历校准，记录高置信错误、撤回延迟与弃权比例；总分母一律计入整段总拍数 $T = C + E + U$（防止靠大量弃权刷高准确率）。

## 实验、验证与务实审计纪律

- 机制改动前先写并冻结简短 prereg（竞争解释、区分观测、单槽/持续恢复/跳变精确定义、验收门与回退线），再实现和运行。
- 失败门保持失败：不事后调阈值、不挑 seed、不删失败样本；已查看的种子（旧仓 `2140–2145`、`2240–2245`）不再作新确认集，新确认性实验使用未查看的新出生种子（如 `2340+`）。
- 区分 pre-registered 确认结论与 post-hoc 事后描述。
- **独立审计（务实使用）**：优先修真正影响结论或接口正确性的问题（公式与声明不符、指标失真、写入/冻结泄漏、因果反例、算术错误）；拒绝形式主义矫枉过正（如拿未分化单槽白拿 `1.0` 的机械计分否决真实分化恢复、在探索阶段堆砌法务级归档仪式）。
- **Rust 验证**：不运行 `cargo fmt` 或 `cargo fmt --check`；重型构建与批量实验在远端服务器 `ho229@192.168.0.102` 执行（按服务器核数并行，如 `-j 32`）；单测涉及确定性/共享状态时加 `--test-threads=1`；改动后运行 `git diff --check`。

## 历史遗产位置

- 旧 `isla` 运行时：`/run/media/ho229/Document/Projects/rust/isla-legacy-20261207`
- 旧 `isla-pong2`（含 P0 报告与对照基线）：`/run/media/ho229/Document/Projects/rust/isla-pong2`
- 远端无损备份：`ho229@192.168.0.102:/media/datapool/ho229/isla-data/isla-pong2/archives/pre-reset-20261207/`
