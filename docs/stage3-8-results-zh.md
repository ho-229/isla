# Stage 3.8 v1 确认报告（B 部分：分歧驱动主动查证、交还与换体迁移）

- 日期：2026-12-08
- 状态：**如实记录并封存为 `stage3-8-v1`（`12/15 PASS / 3/15 FAIL`）**；按预注册停止条件，因定位出 3 处明确缺陷，将冻结 **Stage 3.8 v2**（唯一 1 轮诊断修复）并在全新未见种子 `5040..=5051` 上验证。
- 冻结预注册：[stage3-8-prereg-zh.md](stage3-8-prereg-zh.md)（commit `2e5b0da`，SHA-256 `7bf3e14f6a3d73066298ef2f2e112b51b2b6d723c3794b6f8287e871d50d6e40`）
- 原始结果 JSON：[stage3-8-results.json](stage3-8-results.json)（SHA-256 `49f076a793ff26b2b9019c32c65d6622c9f3fa45962da7eb083d41df12194ce0`）
- 确认种子：**`4940..=4951`**（12 颗；未放宽阈值、未挑种子、未重跑；`2140..=4951` 均已查看）
- 运行环境：`ho229@192.168.0.102`（纯 CPU，`--threads 32`，`--locked --offline`，`RUSTFLAGS="-D warnings"`，耗时 `2m23s`；远端 `/tmp/isla-s38` 已清理）

---

## 1. 总判定与工程核验

- **主线 `Mode::SpikingBinary`（1-bit 稀疏脉冲）：`12/15 PASS`，`3/15 FAIL`**。
- **参照 `Mode::SparseScalar`（仅作对照）：`12/15 PASS`，`3/15 FAIL`**。
- **工程边界（全通过）**：`agency.rs = 520 ≤ 525` 行；`isla-core = 3,794 ≤ 3,800` 行；仅 **1 个 `pub struct Agent`**；`graph.rs / zone.rs / events.rs / vision.rs` **0 字节改动**；`0` 警告；单测 **`22/22`**（`18 isla-core + 4 isla-bench`）；`VERIFY_OK envs=14 graph_modes=2`（含 `query_disagreement` 只读校验）；单核吞吐 `arcade 20,497 ticks/s`、`async_saccade 9,153 ticks/s`。

---

## 2. 冻结门总表（`4940..=4951`，`SpikingBinary` 主线）

| 门 ID | 主线结果 | 判定 |
|---|---|---|
| `S38_active_verify_remap` | `info=0.974` vs `rnd=0.515`（**`+0.459`**），`dis_caps=178.3` vs `always=14.2`（`12.6×`），`vt=30.0` vs `rnd=57.3`；但 `a2_ct=1.000 vs off=1.000`（后半段天花板平局）且 `hb&dist=9/12`（`4942/4950/4951` 在冷却期结算漏记 `hb`） | **FAIL** |
| `S38_drift_verify_cost` | 正常对局代价 **`12/12` 满分**（`vf=0.0085` vs `alw=0.492`, `net=+243 vs +127`, `eff=0.5 vs 99.5`）；漂移热身误用 `3×1` 横条导致 `Up/Down` 未学（`ro=0/12`, `d_other_min=0.000`；唯一触发 `s=4941` `non_drift=1.00`） | **FAIL** |
| `S38_body_transfer` | **`12/12` 全满分 `1.000`**：同规则 `1.000 (wa=0.000, a=1.00, pre20=1.00 vs 0.53, pc=35.6 vs 42.8)`；旋转换体 `1.000 (a=1.00)`；断连+诱饵 `dec_a=0.00 (fa=0.000, ab=17.0, vf=0.20)` | **PASS** |
| `S38_passive_continue` | **`11/12`**：零主体 `loc≤0.000, vt=0, ext_a=1.00, bacc=0.9597`（唯一未过 `4950 bacc=0.717`）；先控后断连变体 `loc=0.00, ab=59.9, ext=1.00, bacc=0.968` | **PASS** |
| `S38_noise_vs_shift` | **`12/12`**：`p10=0.889/sf=0.951/ret=5.4` vs `fo=0.614/0.691/59.0`（`10.9×`），`k=2.6/n85=3.75`，`p45=0.0004, drift=0.000` | **PASS** |
| `S38_calibration` | **`12/12`**：`err_mae=0.0105, var_mae=0.0043, vol=(0.088→0.773), brier=(0.0040→0.580)` | **PASS** |
| `S38_l3_revoke` | **`12/12`**：`s2=0.4685` vs `always_on=0.2956`（`+17.3 pp`） | **PASS** |
| `S38_agent_no_body` | **`12/12` 全 `0.0000`**（累计 **96/96** 零误认） | **PASS** |
| `S38_agent_cross` | `5/12`（`true=0.8968, wrong=0.0119, la=0.875`；同种子 `fo` 亦跌至 `4/12`） | **FAIL** |
| `S38_agent_first_person` | **`12/12`**：`ego=[1,1,1], ret=1.9, hb=1.9, nav=411.9 vs 19.7` | **PASS** |
| `S38_agent_offscreen` | **`12/12` 全 `1.0000`** | **PASS** |
| `S38_agent_async` | **`5/5`（`60/60` 满分！）**：`sacc 12/12 (0.986 vs 0.482), sf=0.988, rsp=0` | **PASS** |
| `S38_agent_grid_rot` | **`12/12`（`a2_ct=1.000`）**：`net=[+92.3,+96.0,+92.1], jumps=0` | **PASS** |
| `S38_agent_arcade` | **`wb=0.5308` PASS**（`pad=0.947, bfp=0.022, sf=0.738` vs `fo=0.4561`, `wb_vf=0.1217`）；`bb=0.5333 (pad=0.954)`；`ws=0.3657`；`bs=0.2913` | **PASS** |
| `S38_ro_ckpt` | **`12/12`**（`async=12/12, arcade=12/12, ro_disagree=12/12`） | **PASS** |

---

## 3. 事后定位的 3 处明确缺陷（已查看种子 `4940..=4951`）

1. **`agency.rs` `reset_for_transfer()` 过宽**：交叉遮挡短暂丢峰（`bmax < 0.08`）几拍后重锚回同一主体（移动 `> 3` 格）时也误清零 `local_gate`，导致 `cross` 与 `fo` 同步跌至 `5/12 / 4/12` 且 `ArcadeWorld` `wb_vf` 抬高至 `0.12`。
2. **`lib.rs` 冷却期漏记交还 + `slot_unc` 预算截断单块**：`12` 拍中止预算把 `SparseGraph` `BLOCK_LEN = 24` 从中间截断；当块在冷却期内完成确认时 `self.verifying` 已为 `false`，漏记 `verify_handbacks`。
3. **`stage38.rs` 测试构造缺陷**：`run_drift_cost` 热身用 `3×1` 横条（上下平动 `n_on > 1` 未训练 `Up/Down`）；`run_remap` 仅取后半段 `1024..2048` 导致 `Disabled` 凭 `4%` 残余随机探索饱和至 `1.000` 平局。
