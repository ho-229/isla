# Stage 6.5 v1 冻结结果报告（全新未见种子 `7640..=7651`）

- **预注册**：[stage6-5-prereg-zh.md](stage6-5-prereg-zh.md)（冻结提交 `c8817dd`）
- **原始结果 JSON**：[stage6-5-results.json](stage6-5-results.json)（SHA-256: `660245262f816268bbe26623757fe863fd01e046ef37499eb643d6e71505331b`）
- **本地验证**：`35/35 PASS`（`isla-core` `31/31` + `isla-bench` `4/4`，`-D warnings` 零警告），`VERIFY_OK envs=14 graph_modes=2`，`isla-core` 共 `5,612` LOC（`≤ 5,650` 上限，单 `pub struct Agent`，未改动模块及 `stage1..stage64.rs` 严格 `0 bytes diff`）。
- **历史不改判声明**：本轮 `v1` 的 `FAIL` 门（`S65_plastic_cortex_occlusion_and_noise`, `9/12`）原样保留，绝不改判。

---

## 1. 冻结门总表（`7640..=7651`，12 个全新未见种子）

### 主验收线：`Mode::SpikingBinary`（**4/5 PASS**）

| 门 ID | 判定 | 关键指标（表征指标与读出/行为指标分开报告） |
|---|---|---|
| `S65_plastic_cortex_occlusion_and_noise` | **FAIL** | `ok=9/12`（差 1 种子达 `10/12`）；群体均值与单种子读出极强：**`1occ=0.936`（`12/12 >= 0.909`）vs `frz=0.831` vs `sham=0.411` vs `dg=0.000`**；**`salt=0.946` vs `0.841`**；**`2occ=0.842` vs `0.732`**；表征 `jac=0.712` vs `0.526`（`+0.186`） |
| `S65_continual_3block_new_repr_and_retention` | **PASS** | **`ok=11/12`**；`A=0.944`（无重放 `norep=0.347`，`+59.7%`），`B=0.972`，**新 `C=0.979`**，`all16=0.964`；活体 2D **`liveA=+5.53, liveC=+5.75`**；表征极小对分离 **`oppJ=0.141` vs `frz=0.398`（重叠降至 `2.8×` 以下）**，`units=57.0/64` |
| `S65_live_2d_corrupted_foraging_and_reversal` | **PASS** | **`ok=11/12`**；未见破损活体 2D 觅食 **`corrupt=1.000`（`192/192` 全中！）vs `frz=0.896`（`+10.4%`）vs `sham=0.448`**；反转 **`rev=1.000`（`48/48`）**、未反转保持 **`keep=1.000`（`48/48`）** |
| `S65_plasticity_ablation_necessity` | **PASS** | **`3rd=12/12`**（`all16=0.964 vs 0.771`，`oppJ=0.141 vs 0.555`）；**`homeo=12/12`**（`rev_keep=0.736 vs 0.486`，`units=57.0 vs 50.1`） |
| `S65_ed_parity_ro_ckpt_and_core_regression` | **PASS** | **`ed=12/12`（`0` 动作差异）**；`ro=12/12`；**`no_body=12/12 (0.0000)`（全项目累计连续 `420/420`）**；`arcade_wb=0.4871 vs 0.4871 (diff=0.000000)` |

- **单核吞吐（完整玩家含可塑皮层 + 事件驱动 + 神经重放）**：`9,664 ticks/s`（`103.47 us/tick`）。
- **诚实边界探针（`ExpectedWall`）**：`S65_plastic_zero_contact_and_actionless_wall`: `max_win_delta=0.000000, max_theta_delta=0.000000, max_rf_updates=0, max_agency_auth=0.0000`（零接触/无动作/`learn=false` 严格零漂移）。

### 对照参考（仅参考，不替代主线）：`Mode::SparseScalar`（**4/5 PASS**）

| 门 ID | 判定 | 关键指标 |
|---|---|---|
| `S65_plastic_cortex_occlusion_and_noise` | **FAIL** | `ok=9/12`；`1occ=0.932 vs frz=0.852 vs sham=0.322 vs dg=0.000`；`salt=0.940 vs 0.848`；`2occ=0.841 vs 0.749`；`jac=0.706 vs 0.526` |
| `S65_continual_3block_new_repr_and_retention` | **PASS** | `ok=10/12`；`A=0.917 (norep=0.306), B=0.931, C=0.979, all16=0.938`；`liveA=+5.06, liveC=+5.75`；`oppJ=0.134 vs 0.398`；`units=56.7` |
| `S65_live_2d_corrupted_foraging_and_reversal` | **PASS** | **`ok=12/12`**；`corrupt=1.000 vs frz=0.917 vs sham=0.479`；`rev=1.000, keep=1.000` |
| `S65_plasticity_ablation_necessity` | **PASS** | **`3rd=12/12`**（`0.938 vs 0.688, oppJ=0.134 vs 0.538`）；**`homeo=12/12`**（`0.736 vs 0.528, units=56.7 vs 47.4`） |
| `S65_ed_parity_ro_ckpt_and_core_regression` | **PASS** | `ed=12/12`；`ro=12/12`；`no_body=12/12 (0.0000)`；`arcade_wb=0.5407 diff=0.000000` |

---

## 2. 事后失败定位（主线 `S65_plastic_cortex_occlusion_and_noise` `9/12`）

- 全部 `12/12` 主线种子均已大幅通过 `1occ >= 0.85`（最低 `0.909`）、`1occ > frz`、`salt >= 0.85`、`2occ >= 0.72` 与 `dg == 0.000`。
- 未过的 `7642`（`jac_delta=+0.097`）与 `7643`（`jac_delta=+0.115`，距 `+0.12` 仅差 `0.005`）以及对照的 `7642/7643` 均源自同一真实机制现象：**逐拍阶跃式稳态更新（`theta += eta_th * (fired - 0.125)`）在随机序 DG 重放期间对平衡发放的神经元引入锯齿抖动**，导致满/遮挡细胞集群 Jaccard 被压低在 `~0.71`（而无抖动时可达 `~0.85+`）。
- 机理修复假说（待在设计种子验证并冻结入 `stage6-5-v2`，全新未见种子 `7740..=7751`）：将逐拍阶跃 `theta` 替换为**平滑 EMA 发放率稳态缩放**（`rate[j]` 指数移动平均，`theta[j]` 仅对超过平衡目标率 `K/H` 的过活跃单元平滑抬升），在消除平衡重放抖动、大幅提升满/遮挡集群稳定度 `jac` 的同时，保留全部过活跃抑制、反转保持与多样性优势。
