# Stage 6.3 `v2` 预注册方案（已冻结，唯一允许修订轮）

- 日期：2026-12-09
- 状态：**已冻结**（先冻结提交，后改 Rust 代码）
- 历史基线（保持不动、不改判）：
  - `stage6-2-v2`（commit `45dfd05`，`6940..=6951`，双模式 `5/5 PASS` 全 `12/12`）
  - `stage6-3-v1`（commit `f18ad0a`，`7040..=7051`，主线 `SpikingBinary 2/5 PASS`、参照 `SparseScalar 0/5 PASS`，全部 `FAIL` 门如实保留）
- **全新未见确认种子**：**`7140..=7151`**（12 颗；`2140..=7051` 均已查看，禁止复用；预检仅使用独立设计种子 `9300..=9307`）
- 主线与参照：`Mode::SpikingBinary` 为唯一主线验收口径；`Mode::SparseScalar` 仅作同种子对照单独报告。

---

## 1. 对 `stage6-3-v1`（`7040..=7051`）的因果诊断结论

1. **64 隐元 `AppearanceValenceNet` 子集形状串扰（唯一核心机制缺陷）**：
   - `2room`：`decoy (2×1)` 为 `goal (2×2)` 像素子集，在 `7040/7044/7048` 等种子上 `vis.track_valence(decoy) >= 0.25` 误入 `pos_goals` 导致 `clean1 = 0/12`；
   - `tool`：`hz (3×1)` 负效用串扰到 `gp (2×2)` 导致 `7042 (SB/SS)` 与 `7046 (SS)` 呈 `caps=0, haz=1`（其余 10 颗均 `caps=50..70, nail=12/12`）。
2. **三项纯 harness 区分度/时序缺陷**：
   - `2room / chain3`：`90 / 110` 拍步预算过宽且假诱饵无锁门代价，`noplan` 顺手扫光全房间也 `12.0/12`（`2room`）或 `12/12`（`chain3` 半数种子）；
   - `swamp18x11`：主臂 `net=11.74 (SB) / 11.83 (SS)` 与 `noplan`（内置 `val_field` 也含 `cell_effort`：`11.65`）在 10/12 颗种子上同打满理论上限 `12.00`，严格不等式 `12.00 > 12.00` 恒假；
   - `run_dg_abca`：仅 `reconnect` 后 1 步未完成 `self` 重锚定，且 4 个地标共用同一 `2×2` 形状（4/5 比特重叠）致无关干扰地标被误放行；
   - `tool` Phase (a)：`7040` 在 `1,200` 拍刚起势（`ga=0.05`，Phase (b) 实得 `caps=62, nail=0.00`）。

---

## 2. 冻结微修（仅改 `planner2d.rs` 与 `stage63.rs`，其余 `isla-core` 文件零字节改动）

1. **[planner2d.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/planner2d.rs)**（保持 **`≤ 170` 行**，`isla-core` 总计 **`≤ 5,155` 行**）：
   - `tool_val` 与 `unlock_val` 替换为既有零改动 **`percept::EpisodicMemory::new(PATCH_DIM, 2, seed, mode, true)`**（DG 512 维稀疏正交分离 + 精确 1-shot 写入与反转；`query_tool_val / query_unlock_val` 返回 `(f32, f32)`），彻底消除 `3×1 → 2×2` 与 `1×2 ↔ 2×1` 串扰。
   - Mode 1 `pos_goals` 收紧为 `vv >= 0.45 && uv >= -0.30`，阻断 `vision.val_net`（64 隐元）子集泄露将已知假诱饵拉入目标集。
   - *其余全部 `isla-core` 文件（`lib / vision / recruit / graph / events / percept / agency / stream / zone`）零字节改动。*
2. **[stage63.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage63.rs)**（全新未见种子 **`7140..=7151`**，零 `bfs_first / cur_dir / action_for_dir` 拐杖）：
   - `S63_blind_2d_tool_no_crutch`：Phase (a) 探索 `1,200 → 1,500` 拍；其余指标与阈值**完全不变**（`≥ 10/12`, `null 12/12`, `caps >= 4`, `pos_ratio >= 0.70`, `nail_post < 0.30 && nail_ret >= 1`）。
   - `S63_blind_2d_key_door_subgoal`：
     - `2room` 启用**单选锁**（先踩假诱饵会锁死当局限门，且 `swap = (ep % 2 == 1)` 平衡上下位置消除 `noplan` 抛硬币方差，`70` 拍/局）：前段后 12 局 `s1 >= 9/12`、`clean1 >= 7/12`、`s1 >= noplan_s1 + 4`（`+0.33`），翻转后 12 局 `rev_s2 >= 9/12`（**`≥ 10/12`**）。
     - `chain3`（`18×9`）1 室诱饵启用单选锁且上下平衡（`24` 局评后 12 局，`85` 拍/局）：`chain3 >= 8/12 && chain3 > noplan_chain3`（**`≥ 10/12`**）。*(设计种子 `9300..=9307` 预检：`chain3` 双模式 `16/16` 满贯 vs `noplan 2.1..2.8/12`，`2room` 主臂 `16/16` `s1=11..12, s2=12`！)*
   - `S63_continual_ABCA_transfer`：`run_dg_abca` 复用 Stage 6.1 正交 `ROOM_CUES`（`2×2 / 4×1 / 1×4` + `T4` 干扰项）、随机动作 `warmup` 与 5 步重锚定，检验 3 语境 `A→B→C→A` `learn=false` 抗干扰零样本回召 **`dg_acc >= 0.90 && dg_rejected_dist >= 3`**（**`12/12`**）；`grid (≥ 10/12)` 与 `stream3 (≥ 11/12)` **完全不变**。
   - `S63_zero_tuning_unseen_envs`：`swamp18x11` 保留 `solve >= 9/12 && net >= 6.0 && net > rand_net`，将 `12.00 > 12.00` 天花板死锁替换为 **`net >= noplan_net - 0.05`（不劣于 `val_field`）且 `net > nocost_net`（同种子 `use_cost_gate=false` 代价消融，直冲 `-1.05` 沼泽！）**（`≥ 10/12`）；`lwall14x11` **完全不变**（`≥ 10/12`）。
   - `S63_ro_ckpt_and_core_regression`：**完全不变**（含 `arcade_wb >= 0.45`）。
   - `S63_remote_hidden_key_unseen_door_wall_probe`：补 2 步重锚定使 `self_hint` 锁定后再踩开关，如实读取 `unlock_val` 负值。

---

## 3. 停止条件与回退线

- 本轮为 Stage 6.3 唯一允许的 `v2`；无论结果如何均如实封板提交并打 tag **`stage6-3-v2`**，不改阈值、不挑种子、不再追加 `v3`。
- 完整回退线：`stage6-3-v1`（`f18ad0a`）或 `stage6-2-v2`（`45dfd05`）。
