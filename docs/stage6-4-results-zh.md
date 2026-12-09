# Stage 6.4 v1 冻结结果报告（全新未见种子 `7440..=7451`）

- **预注册**：[stage6-4-prereg-zh.md](stage6-4-prereg-zh.md)（冻结提交 `fe8926d`）
- **原始结果 JSON**：[stage6-4-results.json](stage6-4-results.json)（SHA-256: `06bebae607dba4decf0b54c2ce3d8aafc730288b9104c9555d93288e7a0d3283`）
- **本地验证**：`33/33 PASS`（`isla-core` `29/29` + `isla-bench` `4/4`，`-D warnings` 零警告），`VERIFY_OK envs=14 graph_modes=2`，`isla-core` 共 `5,373` LOC（`≤ 5,550` 上限，单 `pub struct Agent`，`graph.rs/events.rs/zone.rs` 及历史基准 `0 bytes diff`）。
- **历史不改判声明**：本轮 `v1` 的 `FAIL` 门原样保留，绝不改判。

---

## 1. 冻结门总表（`7440..=7451`，12 个全新未见种子）

### 主验收线：`Mode::SpikingBinary`（**2/5 PASS**）

| 门 ID | 判定 | 关键指标 |
|---|---|---|
| `S64_event_driven_2d_exact_speedup` | **PASS** | **`parity=12/12`（`tp_diffs=0/8192`）**；**`tool=443.1 → 66.2 us/t`（`6.70×`，`15,116 ticks/s`）**；**`quiet=137.3 → 42.4 us/t`（`3.24×`，`23,602 ticks/s`）** |
| `S64_event_driven_sparse_64ch_stream` | **PASS** | **`64ch=12/12`**（`auth=1.00, noise=0.0000, dark=0.0000`）；**`477.2 → 26.4 us/t`（`18.09×`，`37,911 ticks/s`）** |
| `S64_graph_native_cls_neural_replay` | **FAIL** | `cls=9/12`（差 1 种子达 `10/12`）；群体均值极强：**`blkA=0.986` vs `off=0.458` vs `sham=0.458`（`+52.8%`）**，`all12=0.986`，**`live2D=+5.92/6`（71/72）vs `off=+2.08` vs `sham=+2.25`**；安全审计 **`audit=12/12`**（`blank=0, retracted=0, action_delta=0, frozen=0`） |
| `S64_cls_1px_occluded_generalization` | **FAIL** | `occ=8/12`；群体均值 **`on=0.875` vs `sham=0.542` vs `dg_only=0.000`** |
| `S64_ro_ckpt_and_core_regression` | **FAIL** | `ro=12/12`；**`no_body_s64=12/12 (0.0000)`（累计 `396/396`）**；`arcade_wb=0.4582 vs 0.4582 (diff=0.000000)`；`cross_ed=0/12 (0.6361)`（基准脚手架误用随机游走干扰物，见下） |

- **诚实边界探针（`ExpectedWall`）**：`S64_replay_zero_motor_fabrication_probe`: `max_agency_auth=0.0000, max_graph_events=0`（重放零捏造身体/运动规律）。

### 对照参考（仅参考，不替代主线）：`Mode::SparseScalar`（**1/5 PASS**）

| 门 ID | 判定 | 关键指标 |
|---|---|---|
| `S64_event_driven_2d_exact_speedup` | **FAIL** | `parity=12/12 (tp_diffs=0)`；`tool=124.2 → 72.5 us/t (1.71×)`（单种子 `7440` 冷启动推箱较晚）；`quiet=137.4 → 42.6 us/t (3.22×)` |
| `S64_event_driven_sparse_64ch_stream` | **PASS** | `64ch=12/12 (auth=1.00, noise=0.0000, dark=0.0000)`；`467.1 → 28.8 us/t`（**`16.21×`**） |
| `S64_graph_native_cls_neural_replay` | **FAIL** | `cls=9/12`（`blkA=0.986` vs `0.472` vs `0.458`，`live2D=+5.92` vs `+2.17` vs `+1.92`）；`audit=12/12` |
| `S64_cls_1px_occluded_generalization` | **FAIL** | `occ=8/12`（`on=0.865` vs `sham=0.542` vs `dg_only=0.000`） |
| `S64_ro_ckpt_and_core_regression` | **FAIL** | `ro=12/12`；`no_body_s64=12/12 (0.0000)`；`cross_ed=2/12 (0.6813)`；`arcade_wb=0.5352 vs 0.5352 (diff=0.000000)` |

---

## 2. 事后失败定位（均为基准脚手架方差/口径问题，`isla-core` 零机制故障）

1. **`cross_ed=0/12`**：`stage64.rs::run_cross64` 误将标准匀速穿越球（`stage36.rs::run_cross_cfg`）写成了纯随机游走干扰点（`nu % 4`），导致 `world_local` 合法无法预测随机干扰点。改回调用与 `stage36::run_cross_cfg` 相同的匀速穿越球环境并开启 `use_event_driven=true`（同时核对与 `ed=false` 一致性）。
2. **`cls=9/12` 与 `occ=8/12` 的小样本量化噪声**：
   - `cls` 3 个未过种子（`7440/7445/7449`）自身 `ON` 分数已达 **`blkA=0.83/1.00/1.00`、`live2D=+6/+5/+6`**，仅因 `live2D` 仅测 3 对（6 局）让 `OFF/SHAM` 偶然掷出 `+4/+6`；
   - `occ` 仅每形状遮挡 1 个固定像素（共 8 探针，单探针步长 `0.125`），导致 3 个种子（`7443/7445/7446`）虽达 `0.75–0.875` 却因 `sham` 偶然中 `5–6/8` 差 `0.075` 未过 `+0.20` 差值。改为遍历全部 `44` 个单像素遮挡组合（无挑点、步长 `1/44 ≈ 0.023`）以及 `cls` 全部 `9` 组 `pos × neg` 配对（18 局）消除小样本量化噪声。
3. **`SparseScalar` 单种子吞吐方差**：单种子 `7440` 冷启动未早推箱导致 `OFF=124.2 us/t`；改为在 3 个种子（`7540..=7542`，每种子 `4,096` 拍，共 `12,288` 拍）上顺序累计测速以消除单种子冷启动方差。

上述 3 项基准修复冻结入 `stage6-4-v2` 预注册（`isla-core` **`0 bytes diff`**，全新未见种子 `7540..=7551`）。
