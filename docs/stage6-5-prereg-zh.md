# Stage 6.5 预注册（冻结稿）：无反向传播的在线可塑皮层表征（局部竞争 Hebbian + 发放率稳态 + 第三因子门控）

- **仓库**：`/run/media/ho229/Document/Projects/rust/isla`（唯一主树，单 `pub struct Agent`）
- **基线提交**：`3d020a0`（基于 `stage6-4-v2` `8758e2b` 的零漂移工程减负提交）
- **状态**：**FROZEN BEFORE CODE EDIT**（在修改任何 Rust 代码前提交冻结）
- **全新未见验证种子**：**`7640..=7651`**（12 个种子；严禁复用已查看的 `2140..=7551` 或设计种子 `9300..=9507`）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲 `{0, 1}`）；`Mode::SparseScalar` 仅作对照，单独报告且不得替代主线。
- **历史不改判声明**：`stage1..stage6-4-v2` 全部历史基准与结果文件保持 `0 bytes diff`，所有历史 `FAIL` 门（含 `stage6-4-v2` 的 `occ=9/12`）原样保留。

---

## 1. 因果问题、竞争假说与局部学习机制

`stage6-4-v2` 清晰暴露了当前皮层外观网络（`AppearanceValenceNet`，`VAL_HIDDEN=64, VAL_K=8`）锁死随机投影 `w_in` 的表征容量上限：在 1-bit `Mode::SpikingBinary` 下，1 像素遮挡泛化均值 `0.803`、单种子仅 `9/12` 未过门，且在面对 1 像素椒盐噪声、2 像素遮挡及汉明距 2 的相反效价极小对时表征稳定度不足（满/遮挡细胞集群 Jaccard 仅 `~0.51`）。

### 竞争假说
- **H0（固定随机投影足够）**：仅靠 `w_out` 在线学习与 CLS 重放已接近 64 单元 1-bit 网络上限，开放 `w_in` 可塑性只会造成表征漂移或神经元塌缩，无法显著提升未见遮挡/噪声泛化与极小对分离。
- **H1（无监督局部 Hebbian 足够）**：仅靠竞争 Hebbian 拉近 `w_in` 即可提升泛化，无需稳态阈值 `theta`、无需第三因子反向排斥，也无需海马 CLS 重放即可持续学习。
- **H2（完整局部三因子 + 稳态 + 发育元可塑 + CLS 重放协同）**：在纯局部脉冲规则（零 backprop）下：
  1. **发育元可塑局部竞争对齐**：仅当前获胜 `top-k` 单元更新入突触 `w_in[j, :]`，朝 `(活跃像素 +1.0, 非活跃像素 -0.35)` 以随访问成熟度衰减的速率 `eta = base_eta / (1.0 + 0.18 * vis[j])`（清醒 `0.24` / 重放 `0.14`）移动并做局部 L2 归一，形成与真实稀疏输入对齐的感受野，同时保护已成熟原型不漂移；
  2. **第三因子相反效价排斥**：若获胜单元已具相反效价承诺（`vis[j] >= 0.5 && w_out[j] * target < -0.02` 且非高置信反转 `hce`），不拉近而对冲突活跃像素施加局部反 Hebbian 排斥（清醒 `0.22` / 重放 `0.10`），使汉明距 2 的相反效价极小对雕琢出正交细胞集群；高置信反转（`hce == true`）跳过 `w_in` 拉/推并衰减 `vis *= 0.25`，保证效价翻转不被成熟度锁死；
  3. **发放率稳态阈值 `theta[j]`**：每次学习更新 `theta[j] = (theta[j] + eta_th * (fired[j] - K/H)).clamp(0.0, 0.45)`（`K/H = 8/64 = 0.125`，清醒 `0.030` / 重放 `0.015`），在平衡输入下无额外惩罚，但在偏斜频次或局部反转时抑制过活跃枢纽单元、保护未受影响形状并维持集群多样性；
  4. **与 Stage 6.4 图内 CLS 神经重放协同**：无重放时可塑 `w_in` 在顺序块间发生灾难性漂移，与图内 DG `w_rec` 交替重放协同则同时实现新表征形成、旧记忆保持与强遮挡/噪声泛化。

### 一次写入主张与严格边界
- **默认关闭 opt-in**：新增 `CoreConfig::use_plastic_cortex: bool`（默认 `false`）及受控消融开关 `cortex_no_homeo: bool`、`cortex_no_third_factor: bool`（均默认 `false`）。默认关闭时行为与基线 100% 逐位一致。
- **零漂移边界**：在 `learn == false`、缺测帧、只读 `query`、`utility == 0.0` 或空白/已撤回重放时，`w_in`、`theta` 与 `rf_updates` 必须严格零变异。
- **事件驱动逐拍等价**：`ops.rs::sparse_topk_theta` 在 `ed = true` 与 `ed = false` 下严格 IEEE-754 逐位一致；重放写入后清除 `quiet_val_ticks` 以保证 2D 闭环逐拍等价。
- **工程边界声明**：该局部可塑性作用于 16 维 4×4 斑块皮层模块（`AppearanceValenceNet`），为无反向传播在线表征学习的最小闭合检验，不宣称已替代全部 `extract_blobs` 或达到生物皮层等价；内生节律仍报 `UnavailableNoLocalCycle`，主观体验仍作开放问题。

---

## 2. 允许修改范围与 LOC 预算

- 仅修改：`crates/isla-core/src/ops.rs`、`percept.rs`、`vision.rs`、`lib.rs` 及新增基准 `crates/isla-bench/src/stage65.rs`（接入 `main.rs`）。
- 严格 **`0 bytes diff`**：`graph.rs`、`events.rs`、`zone.rs`、`agency.rs`、`stream.rs`、`recruit.rs`、`planner2d.rs`、`stream_zones.rs` 及全部历史基准 `stage1..stage64.rs`。
- `isla-core` 总计 **`≤ 5,650` LOC**；全局严格 **`1` 个 `pub struct Agent`**。

---

## 3. 冻结验收门（全新未见种子 `7640..=7651`，12 个种子；表征指标与读出/行为指标分开报告）

1. **`S65_plastic_cortex_occlusion_and_noise`**（8 个两两汉明距 `≥ 3` 形状经活体 `Agent` 1-shot 接触 + 120 拍真实静态帧 DG 重放，评测全部 `44` 个 1px 遮挡 `occ1`、`84` 个 1px 椒盐噪声 `salt1`、`96` 个 2px 遮挡 `occ2` 与满/遮挡细胞集群 Jaccard `jac1`；4 臂：`PLASTIC+REPLAY` vs `FROZEN+REPLAY` vs `PLASTIC+SHAM` vs `DG_ONLY`）：
   - 单种子通过（要求 **`≥ 10/12`**）：`occ1_pl >= 0.85 && occ1_pl >= occ1_sham + 0.30 && occ1_pl >= dg_occ1 + 0.65 && occ1_pl > occ1_frz && salt1_pl >= 0.85 && occ2_pl >= 0.72 && jac1_pl >= jac1_frz + 0.12`。
   - 群体均值：`mean(occ1_pl) >= 0.88 && mean(occ1_pl) >= mean(occ1_frz) + 0.06 && mean(salt1_pl) >= 0.88 && mean(salt1_pl) >= mean(salt1_frz) + 0.06 && mean(occ2_pl) >= 0.78 && mean(jac1_pl) >= mean(jac1_frz) + 0.15 && mean(dg_occ1) <= 0.15`。

2. **`S65_continual_3block_new_repr_and_retention`**（3 阶段顺序持续学习共 **16 形状**：Block A 6 个 4px → 160 拍静态重放；Block B 6 个 5px → 300 拍静态重放；Block C 4 个全新 6px、与 A/B 汉明距 `≥ 3` → 300 拍静态重放；关 `episodic` 测 Block A 18 局 + Block C 8 局活体 2D 闭环抉择；3 臂：`PLASTIC+REPLAY` vs `PLASTIC_NO_REPLAY` vs `FROZEN+REPLAY`）：
   - 单种子通过（要求 **`≥ 10/12`**）：`blkA >= 0.83 && blkB >= 0.83 && blkC >= 0.75 && all16 >= 0.85 && blkA >= blkA_norep + 0.30 && liveA >= 4.0 && liveC >= 4.0 && opp_jac_pl < opp_jac_frz && units_used >= 32`（其中 `liveA = net_18 / 3.0`，`liveC = net_8 * 0.75`，量纲均为 `[-6, +6]`）。
   - 群体均值：`mean(all16) >= 0.90 && mean(blkA) >= 0.90 && mean(blkC) >= 0.85 && mean(blkA) >= mean(blkA_norep) + 0.40 && mean(liveA) >= 4.5 && mean(liveC) >= 4.5 && mean(opp_jac_pl) <= mean(opp_jac_frz) - 0.10`。

3. **`S65_live_2d_corrupted_foraging_and_reversal`**（活体闭环 2D 未见破损变体觅食 + 效价反转撤回）：
   - 阶段 A：活体接触 4 原型（`2+ / 2-`）+ 120 拍静态重放后关 `episodic`、`learn=false`，在活体 2D 房间对未见 1px 遮挡 & 1px 椒盐噪声变体做 16 局闭环抉择（`corrupt_acc`），对比 `PLASTIC+REPLAY` vs `FROZEN+REPLAY` vs `PLASTIC+SHAM`。
   - 阶段 B：反转其中 1 对原型效价（3 次接触 + 80 拍静态重放），检验活体 2D 反转偏好（`rev_acc`，4 局）与未反转原型保持（`keep_acc`，4 局）。
   - 单种子通过（要求 **`≥ 10/12`**）：`corrupt_acc_pl >= 0.80 && corrupt_acc_pl >= corrupt_acc_sham + 0.25 && rev_acc_pl >= 0.75 && keep_acc_pl >= 0.75`。
   - 群体均值：`mean(corrupt_acc_pl) >= 0.85 && mean(corrupt_acc_pl) >= mean(corrupt_acc_frz) + 0.05 && mean(rev_acc_pl) >= 0.85 && mean(keep_acc_pl) >= 0.80`。

4. **`S65_plasticity_ablation_necessity`**（局部机制必要性消融：`FULL_PLASTIC` vs `NO_THIRD_FACTOR` vs `NO_HOMEOSTASIS`）：
   - 第三因子必要性（16 形状含汉明距 2 极小对）：**`≥ 10/12`** 种子满足 `all16_full > all16_nothird && opp_jac_full < opp_jac_nothird`，且群体均值 `mean(all16_full) >= mean(all16_nothird) + 0.08 && mean(opp_jac_full) <= mean(opp_jac_nothird) - 0.12`。
   - 稳态阈值必要性（8 形状反转附带保持 `rev_keep` + 16 形状活跃单元数 `units`）：**`≥ 9/12`** 种子满足 `rev_keep_full >= rev_keep_nohomeo`，且群体均值 `mean(rev_keep_full) >= mean(rev_keep_nohomeo) + 0.10 && mean(units_full) > mean(units_nohomeo)`。

5. **`S65_ed_parity_ro_ckpt_and_core_regression`**（事件驱动等价、只读/检查点/零漂移与核心无退化）：
   - `use_plastic_cortex=true` 下 `ed=true` vs `ed=false` 逐拍等价：**`12/12`** 种子 `action_diffs == 0`；
   - 全 12 部件 + `use_plastic_cortex=true` 只读/非法输入/无动作/`learn=false` 零 `w_in` 漂移/逐字节检查点：**`12/12`**；
   - `no_body`（`full_player + use_plastic_cortex=true`）：**`12/12 (0.0000)`**（累计连续 **`420/420`**）；
   - Pong `arcade_wb`（默认关闭新开关）：`mean >= 0.45` 且与基线差异严格 **`0.000000`**；
   - 诚实边界探针（`ExpectedWall`）：`S65_plastic_zero_contact_and_actionless_wall` 报告 `max_win_delta == 0.0 && max_theta_delta == 0.0 && max_rf_updates == 0 && max_agency_auth == 0.0`。

---

## 4. 阴性结果、停止条件与回退线

- 任一主线门失败均如实保留 `FAIL` 与原始 JSON，禁止调阈值或挑种子；最多允许 1 轮 `stage6-5-v2`（须重新冻结新预注册并使用全新未见种子 `7740..=7751`）。
- 若 `use_plastic_cortex=true` 破坏事件驱动逐拍等价、在 `learn=false` / 零接触下发生非零 `w_in` 漂移，或在 `no_body` 上产生任意非零虚假自我权威，立即回退修复。
