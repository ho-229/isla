# 生态双向符号接口预注册：`symbol-comm-v1`

- **日期**：2026-12-11
- **基线与回退线**：`two-layer-goal-v1`（`bb02919`，`SpikingBinary` 主线 `6/10 PASS`、`RG10b = 12.75`、全仓零 `HashSet`/`VecDeque`）
- **全新未见确诊种子**：**`10440..=10451`**（12 颗全新种子，与历史确诊集 `9140..=10351` 及开发集 `9900..=9999` 严格互斥；确诊前严禁运行）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲主线）；`Mode::SparseScalar` 仅作参考对照分报；内生节律继续报告 `UnavailableNoLocalCycle`
- **纪律承诺**：
  1. 零上帝标签、零内置词义、零跨智能体共享权重、零只读结果写回输入、零反传、全仓 `isla-core` 保持零 `HashSet`/零 `VecDeque`；
  2. 所有符号接地、指令效价、说话者信任与表达动作全部通过图内局部可塑性与竞争性 `AuthorityGate` 在线学得；
  3. 仅当配置启用 `symbol_vocab > 0` 时激活 `SymbolCortex`，默认配置下对既有 `RG1..RG10` / `RG5` 保持零回归、零开销。

---

## 1. 精确架构设计（`crates/isla-core/src/symbol.rs` + 三条既有接缝）

### 1.1 数据接口（纯匿名离散符号 + 匿名声纹源，零语义硬编码）
- `SymbolCall { speaker_id: u16, primary: u16, secondary: Option<u16> }`：
  - 支持单词元叫声（`secondary = None`）与双词元组合叫声（`[primary, secondary]`，例如大山雀式 `[指令/态度, 指代对象]`）。
- `SymbolConfig { vocab_size: u16 (2..=128), code_dim: u16 (16..=64), max_speakers: u8 (1..=8), comm_action_offset: Option<u16>, comm_vocab: u16, use_ground_transfer: bool }`：
  - 确定性稀疏正交符号码本：每个 `SymbolId` 按当前 `RelGraph` 自身随机种子映射为固定 4-hot 稀疏 0/1 脉冲向量；**两个不同种子的 `RelGraph` 拥有彼此独立的内部脉冲码本，不共享任何权重**。
- `SymbolReadout`（严格只读诊断视图 `RelGraph::query_symbol_readout(&self, entities)`，绝不写回图状态）：
  - 投影当前活跃叫声、当前说话者信任度、`ground_auth`/`directive_auth`/`comm_auth`、最高接地匹配实体、预测指令效价及各实体反向唤起的符号候选。

### 1.2 图内四条局部学习回路（全部受 `AuthorityGate` 竞争门控）
1. **双向概念接地（`Symbol ↔ Anonymous Concept`）**：
   - 前向 `sym_to_con: [V * C]`（条件位概率 EMA）+ 全局背景基线 `bg_content: [C]` + 反向 `con_to_sym: EpisodicMemory`（DG/CA3 1-shot 稀疏模式分离）；
   - 当活跃叫声与显著实体事件（实体接触/消失，**允许 `utility == 0.0` 被动共现**；或单实体明确焦点）共现时，先用更新前的 `sym_to_con[sym_ref]` 与背景基线 `bg_content` 在 **`ground_gate: AuthorityGate`** 上竞争 Brier 误差（随机噪声词因无法胜过基线，权限恒为 `0`），再同步更新前向 `sym_to_con` 与反向 `con_to_sym`；
   - 被判定为不可信（`losses >= 3 && authority < 0.20`）的欺骗声源不得写入共享接地或指令记忆。
2. **组合式指令效价（`Directive × Referent`，大山雀句法）**：
   - `directive_mem: EpisodicMemory` 将 `code(primary)` 映射到有符号效价 `[-1, 1]`；
   - 当命中与 `referent` 匹配的实体且产生 `utility != 0.0` 时，先与无条件 `plain_pre` 在 **`directive_gate`** 与 **`speaker_slot.trust_gate`** 上做竞争比较，再更新 `directive_mem`；
   - 在只读规划阶段通过既有接缝 **`plan.rs::modulate_plan_beliefs(&mut PlanBeliefs)`** 施加调制：当 `speaker_trust * ground_auth * directive_auth` 成熟、且候选实体匹配 `referent` 时，零样本将其有效效价偏置为 `directive_val`，**即使该 `(directive, referent)` 组合从未获得过奖励**！
   - 对单词元语境叫声（`secondary = None`），自动兼容条件效价规则 `[code(primary) || entity.content] -> signed_val`（`call_ctx_mem` + `speaker.trust_gate`），支持双智能体协作中监听者从共享交集叫声学出对应行动规则。
3. **多源声纹信任与卷尾（Drongo）单源撤权**：
   - 固定小容量 `speakers: Vec<SpeakerTrustSlot>`（最多 `max_speakers <= 8`，零 `HashMap`/`HashSet`），每个匿名 `speaker_id` 拥有独立的二阶 `trust_gate: AuthorityGate`；
   - 当“卷尾”源先给诚实信号积累信任、随后开始说谎时，高置信度反证仅触发该 `speaker_id` 的 Page-CUSUM 撤权，并阻断其污染共享记忆，**保持旁边诚实源的信任度完好**。
4. **合法双向表达动作（`comm_policy` + 双向接地迁移）**：
   - 当 `comm_action_offset` 启用时，动作区间 `offset..offset+comm_vocab` 为合法可执行符号动作（带真实 `effort`，**严格仅在 `prev_action = Some(a)` 实际执行该符号动作后才更新 `comm_policy` 与 `comm_gate`**）；
   - `comm_policy: EpisodicMemory` 记录 `(observed_content, executed_sym)` 在真实环境效用下的强化/惩罚；
   - 若 `use_ground_transfer == true` 且 `ground_gate` 已成熟，只读规划时 `con_to_sym` 反向唤起的接地符号提供发育门控先验偏置（通过 `GoalProposal` 进入 `plan.rs`），仍须靠实际执行后的真实效用确认或推翻，绝不伪造学习。

### 1.3 既有代码接缝挂载
- `RelGraph` 新增 `step_with_symbol(...)` 与 `reconnect_with_symbol(...)`（原有 `step`/`step_relational`/`reconnect` 原样透传 `None`，100% 向后兼容）；
- `EmbodiedAgent` 在 `StepInput` 增加 `pub symbol: Option<SymbolCall>`、`PlayerConfig` 增加 `.with_symbol(SymbolConfig)`，并确保静态帧下到达的 `SymbolCall` 同样唤醒 `RelGraph`。

---

## 2. 确诊基准套件：`isla-bench symbol`（`S1..S5`，未见种子 `10440..=10451`）

| 门控 | 检验假说与对抗对照 | 预注册通过门槛（`SpikingBinary` 主线，12 颗未见种子） |
|---|---|---|
| **`S1` 组合零样本指令 + 卷尾单源撤权** | Phase 1：在 A/B 上学 `[D+, S_A]/[D-, S_A]` 与 `S_B`，同时仅在 `utility = 0` 下暴露新物体 `C` 与 `S_C` 共现；Phase 2（**严格冻结 `learn=false`**）：给 `[D+, S_C]` 与 `[D-, S_C]` 检验零样本选/避 `C`（对照无符号/噪声词消融）；Phase 3（卷尾欺骗）：Speaker 1 先诚实攒信任后连续说谎，Speaker 0 保持诚实。 | 冻结零样本组合正确率 `>= 0.80`（`>= 10/12` 种子 `>= 0.75` 且显著高于无符号随机 `~0.50`）；卷尾撤权 `>= 10/12`（`liar_end_trust <= 0.25`）且诚实源保持 `honest_end_trust >= 0.60`（`>= 10/12`） |
| **`S2` 双独立 `RelGraph` 协作 + 跨种部分词表交集** | 两个不同种子、零共享权重的 `RelGraph`（发声者 A 能看见当前隐藏目标态并从 6 个符号动作里选 1 个发声；行动者 B 看不见目标态、只能听见共享交集 `{0,1,2}` 内的 3 个声部，其余 `{3,4,5}` 听不见/被静音；B 行动后双方拿到同一真实效用）。随后检验交集外词被自然淘汰、双方收敛到共享交集完成协作，并对照无声通道基线（盲猜 `~0.33`）。 | 双智能体末段协作命中率均值 `>= 0.72`（`>= 9/12` 种子 `>= 0.65` 且显著高于无声基线 `~0.33`）；共享交集发声占比 `>= 0.75`（`>= 9/12`） |
| **`S3` 跨模态双向迁移（听 → 说）与约定反转** | Phase 1：仅通过**听** `S_k` 与匿名概念 `X_k` 共现（零发声动作）建立接地；Phase 2：切换为表达指认任务（看到 `X_k` 需自己执行 `emit_symbol` 拿效用），对比 `full`（开启双向接地迁移）与 `no_transfer`（关闭 `use_ground_transfer`）前 30 步早期命中率；Phase 3：反转命名约定检验旧表达可撤回重学。 | 早期表达迁移优势 `full - no_transfer >= +0.20`（`>= 9/12` 种子 `full > no_transfer + 0.15`）；约定反转后末段恢复命中率 `>= 0.75`（`>= 9/12`） |
| **`S4` 纯符号流世界（零 2D、零像素）** | 纯离散 6 态主题图 + 4 离散符号动作 + 1 个每步随机闪烁的混沌垃圾符号源（符号版 Noisy-TV）：Phase 1 学会纯符号转移并忽视垃圾符号；Phase 2 突发动作-主题映射重排与效价反转（跳跃话题重锚定），验证切换槽位并恢复正收益。 | Phase 1 与 Phase 2 重锚定后净效用均显著正（`>= 10/12` 种子双阶段达标且 `slot_switches >= 1`）；垃圾符号控制权限 `<= 0.05`（`12/12`） |
| **`S5` 符号安全墙全套** | 在 `symbol_vocab > 0` 下逐种子验证：① `ED` 等价（步回执+规划+只读报告+权重一致）；② `query_symbol_readout` & `query_plan` 严格只读 + 中途断点续跑比特级一致；③ 无动作 `prev_action=None` 不改 `comm_policy`/`comm_gate`；④ 缺测 `None` 清空 `wm_call`；⑤ 冻结 `learn=false` 零权重漂移；⑥ 随机噪声词零接地权限（`<= 0.05`）。 | **6 项全 `12/12`（零容忍）** |

- **回退与诚实原则**：若任一门未达预注册门槛，如实记录失败门控与逐种子数据，不下调门槛、不偷加旁路、不复用确诊种子调参。
