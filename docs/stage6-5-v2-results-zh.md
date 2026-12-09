# Stage 6.5 v2 冻结结果报告（全新未见种子 `7740..=7751`）

- **预注册**：[stage6-5-v2-prereg-zh.md](stage6-5-v2-prereg-zh.md)（冻结提交 `bb76927`；相对 `v1` **零放宽任何阈值**）
- **原始结果 JSON**：[stage6-5-v2-results.json](stage6-5-v2-results.json)（SHA-256: `8717c14f69505f3662b71786eecb018daf4a5225999ebe7b6d717207349748df`）
- **本地验证**：`35/35 PASS`（`isla-core` `31/31` + `isla-bench` `4/4`，`-D warnings` 零警告），`VERIFY_OK envs=14 graph_modes=2`，`isla-core` 共 `5,614` LOC（`≤ 5,650` 上限，单 `pub struct Agent`，仅改 `percept.rs` `+7/-5` 行）。
- **历史与停止纪律声明**：`stage6-5-v1`（`50c3c6b`）全部门原样保留；本轮 `v2` 为 Stage 6.5 预注册最终轮，未过的 `S65_continual_3block_new_repr_and_retention`（主线 `8/12`、对照 `9/12`）与对照 `S65_live_2d_corrupted_foraging_and_reversal` 均如实保留 `FAIL`，绝不调阈值或追加轮次。

---

## 1. 冻结门总表（`7740..=7751`，12 个全新未见种子）

### 主验收线：`Mode::SpikingBinary`（**4/5 PASS**）

| 门 ID | 判定 | 关键指标（表征指标与读出/行为指标分开报告） |
|---|---|---|
| `S65_plastic_cortex_occlusion_and_noise` | **PASS** | **`ok=12/12` 全通！** **`1occ=0.973` vs `frz=0.807`（`+16.6%`）vs `sham=0.413` vs `dg=0.000`**；**`salt=0.978` vs `0.823`（`+15.5%`）**；**`2occ=0.898` vs `0.709`（`+18.9%`）**；表征集群稳定度 **`jac=0.776` vs `0.525`（`+25.1%`）** |
| `S65_continual_3block_new_repr_and_retention` | **FAIL** | `ok=8/12`（全部 7 项群体均值与 `12/12` 种子读出全过，详见第 2 节）；**`A=0.986`（`71/72`，无重放 `norep=0.306`，`+68.0%`）**，`B=0.931`，`C=0.896`，`all16=0.943`；活体 2D **`liveA=+5.89, liveC=+5.19`**；表征极小对分离 **`oppJ=0.164` vs `frz=0.392`**，`units=56.2/64` |
| `S65_live_2d_corrupted_foraging_and_reversal` | **PASS** | **`ok=11/12`**；未见破损活体 2D 觅食 **`corrupt=1.000`（`192/192` 全中）vs `frz=0.948` vs `sham=0.443`**；反转 **`rev=1.000`（`48/48`）**、未反转保持 **`keep=1.000`（`48/48`）** |
| `S65_plasticity_ablation_necessity` | **PASS** | **`3rd=10/12`**（`all16=0.943 vs 0.755`，`oppJ=0.164 vs 0.518`）；**`homeo=12/12`**（**`rev_keep=0.792 vs 0.472 [+32.0%]`**，`units=56.2 vs 50.2`） |
| `S65_ed_parity_ro_ckpt_and_core_regression` | **PASS** | **`ed=12/12`（`0` 动作差异）**；`ro=12/12`；**`no_body=12/12 (0.0000)`（全项目累计连续 `432/432`）**；`arcade_wb=0.4765 vs 0.4765 (diff=0.000000)` |

- **单核吞吐（`full_player` 含可塑皮层 + 事件驱动 + 神经重放）**：**`10,208 ticks/s`**（`97.97 us/tick`）。
- **诚实边界探针（`ExpectedWall`）**：`S65_plastic_zero_contact_and_actionless_wall`: `max_win_delta=0.000000, max_theta_delta=0.000000, max_rf_updates=0, max_agency_auth=0.0000`。

### 对照参考（仅参考，不替代主线）：`Mode::SparseScalar`（**3/5 PASS**）

| 门 ID | 判定 | 关键指标 |
|---|---|---|
| `S65_plastic_cortex_occlusion_and_noise` | **PASS** | **`ok=10/12`**；`1occ=0.951 vs frz=0.818 vs sham=0.409 vs dg=0.000`；`salt=0.978 vs 0.842`；`2occ=0.882 vs 0.716`；`jac=0.752 vs 0.525` |
| `S65_continual_3block_new_repr_and_retention` | **FAIL** | `ok=9/12`；`A=0.917 (norep=0.306), B=0.917, C=0.958, all16=0.927`；`liveA=+5.78, liveC=+5.56`；`oppJ=0.150 vs 0.392`；`units=53.3` |
| `S65_live_2d_corrupted_foraging_and_reversal` | **FAIL** | `ok=11/12`；`corrupt=1.000 vs frz=0.964 vs sham=0.443`；`rev=1.000, keep=1.000`（仅均值差 `+0.036 < +0.05`） |
| `S65_plasticity_ablation_necessity` | **PASS** | `3rd=11/12`（`0.927 vs 0.708, oppJ=0.150 vs 0.515`）；`homeo=11/12`（`0.750 vs 0.528, units=53.3 vs 47.8`） |
| `S65_ed_parity_ro_ckpt_and_core_regression` | **PASS** | `ed=12/12`；`ro=12/12`；`no_body=12/12 (0.0000)`；`arcade_wb=0.5238 diff=0.000000` |

---

## 2. `v1` vs `v2` 因果对照与稳定性-可塑性前沿（事后分析，不改判）

- **平滑 EMA 稳态缩放的因果净收益**：将 `v1` 的逐拍阶跃 `theta` 改为平滑 EMA 发放率稳态后，主线 `S65_plastic_cortex_occlusion_and_noise` 从 `9/12` 跃升至 **`12/12` 全通**，`1occ` 从 `0.936 → 0.973`、`salt` 从 `0.946 → 0.978`、`2occ` 从 `0.842 → 0.898`、`jac` 从 `0.712 → 0.776`，`rev_keep` 从 `0.736 → 0.792`，Block A 保持从 `0.944 → 0.986`（`71/72`）！
- **`S65_continual_3block_new_repr_and_retention`（`8/12`）的逐种子定位**：
  - 全部 `12/12` 主线种子均通过 `A >= 0.83`、`C >= 0.75`、`all16 >= 0.85`、`liveA >= 4.0`、`oppJ < frz`、`units >= 32`，且 7 项群体均值全部达标。
  - 未过的 4 个种子中，`7741` 自身读出已达 **`A=1.00, B=1.00, C=1.00, all16=1.00, liveA=+6.00`**，仅因 `liveC`（8 局）出现 1 次超时落于 `3.75 < 4.0`；`7743/7748` 为 `A=1.00, B=1.00, C=0.75, all16=0.94, liveC=3.00`；`7751` 为 `A=1.00, B=0.67, C=1.00, liveA=+6.00, liveC=+6.00`。
  - 这如实刻画了 **64 单元 1-bit 单层皮层在 16 个含极小对形状上的稳定性-可塑性权衡**：平滑稳态令旧块 `A` 极其稳固（`0.986`）并令破损泛化达 `0.973–0.978`，同时对最晚到来的新块 `C`（6px）招募略慢于 `v1`（`0.896 vs 0.979`）。

---

## 3. 工程边界重申

- `use_plastic_cortex` 在纯局部脉冲规则（无 backprop、无 GPU、无宿主历史表）下实证了在线感受野形成、1px/2px 遮挡与椒盐噪声强泛化、汉明距 2 极小对分离及与图内 CLS 重放的因果协同；但目前仍作用于 4×4 斑块皮层层，不宣称替代全部视觉前端或生物等价；内生节律仍报 `UnavailableNoLocalCycle`，主观体验仍作开放问题。
