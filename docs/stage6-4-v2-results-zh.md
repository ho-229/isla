# Stage 6.4 v2 冻结结果报告（全新未见种子 `7540..=7551`）

- **预注册**：[stage6-4-v2-prereg-zh.md](stage6-4-v2-prereg-zh.md)（冻结提交 `f85eaa3`；相对 `v1` **零放宽任何阈值**）
- **原始结果 JSON**：[stage6-4-v2-results.json](stage6-4-v2-results.json)（SHA-256: `b35b5b907f030ee5cd31863f41c0c11cbb36db5071ebab541b6b6ae84f47ac11`）
- **核心引擎零改动核验**：`git diff stage6-4-v1 -- crates/isla-core/` 严格 **`0` 字节**（完全沿用 `stage6-4-v1` 的 `5,373` LOC 引擎、单 `pub struct Agent`）；仅修改 `crates/isla-bench/src/stage64.rs`。
- **本地验证**：`33/33 PASS`（`isla-core` `29/29` + `isla-bench` `4/4`，`-D warnings` 零警告），`VERIFY_OK envs=14 graph_modes=2`。
- **历史与停止纪律声明**：`stage6-4-v1`（`d47fbfa`）全部 `FAIL` 门原样保留；本轮 `v2` 为 Stage 6.4 预注册最终轮，未过的 `S64_cls_1px_occluded_generalization`（主线 `9/12`）与对照 `S64_event_driven_2d_exact_speedup` 均如实保留 `FAIL`，绝不调阈值或追加轮次。

---

## 1. 冻结门总表（`7540..=7551`，12 个全新未见种子）

### 主验收线：`Mode::SpikingBinary`（**4/5 PASS**）

| 门 ID | 判定 | 关键指标 |
|---|---|---|
| `S64_event_driven_2d_exact_speedup` | **PASS** | **`parity=12/12`（`24,000` 拍）+ `tp_diffs=0`（3 种子 `12,288` 拍）**；**`tool=340.6 → 68.0 us/t`（`5.01×`，`14,710 ticks/s`）**；**`quiet=128.1 → 43.4 us/t`（`2.95×`，`23,065 ticks/s`，`0.638 × tool`）** |
| `S64_event_driven_sparse_64ch_stream` | **PASS** | **`64ch=12/12`**（`auth=1.00, noise=0.0000, dark=0.0000`）；**`463.7 → 25.8 us/t`（`17.98×`，`38,769 ticks/s`）** |
| `S64_graph_native_cls_neural_replay` | **PASS** | **`cls=10/12`**；**`blkA=1.000`（`72/72`）vs `off=0.458` vs `sham=0.528`（`+54.2%` / `+47.2%`）**；`all12=0.986`（`142/144`）；**`live2D=+6.00/6`（`216/216` 全中！）vs `off=+2.14` vs `sham=+2.14`**；**`audit=12/12`**（`blank=0, retracted=0, action_delta=0, frozen=0`） |
| `S64_cls_1px_occluded_generalization` | **FAIL** | `occ=9/12`（差 1 种子达 `10/12`）；群体均值全部达标：**`on=0.803` vs `sham=0.470`（`+33.3%`）vs `dg_only=0.000`**；全 `12/12` 种子 `on >= 0.75` 且 `dg_only == 0.000`（详见第 2 节） |
| `S64_ro_ckpt_and_core_regression` | **PASS** | **`ro=12/12`**；**`no_body_s64=12/12 (mx=0.0000)`（全项目累计连续 `408/408`）**；**`cross_ed=12/12`（`0.9794`，`ed_diffs=0/24,576`）**；**`arcade_wb=0.5018 vs 0.5018 (diff=0.000000)`** |

- **跨任务逐拍等价总计**：`parity2d`（`24,000` 拍）+ `tool_tp`（`12,288` 拍）+ `cross_ed`（`24,576` 拍）= **`60,864` 拍全部 `0` 动作差异**（双模式合计 `121,728` 拍零差异）。
- **诚实边界探针（`ExpectedWall`）**：`S64_replay_zero_motor_fabrication_probe`: `max_agency_auth=0.0000, max_graph_events=0`（零接触重放绝不捏造任何身体/运动转移）。

### 对照参考（仅参考，不替代主线）：`Mode::SparseScalar`（**4/5 PASS**）

| 门 ID | 判定 | 关键指标 |
|---|---|---|
| `S64_event_driven_2d_exact_speedup` | **FAIL** | `parity=12/12 (tp_diffs=0)`；`tool=344.3 → 68.7 us/t (5.01×)`；`quiet=198.8 → 50.9 us/t (3.91×)`（仅因 `50.9 / 68.7 = 0.74 > 0.65` 比值未过） |
| `S64_event_driven_sparse_64ch_stream` | **PASS** | `64ch=12/12 (auth=1.00, noise=0.0000, dark=0.0000)`；`451.1 → 28.2 us/t`（**`16.00×`**） |
| `S64_graph_native_cls_neural_replay` | **PASS** | `cls=10/12`；`blkA=0.972 vs 0.403 vs 0.528`；`all12=0.972`；**`live2D=+6.00/6`（`216/216`）vs `+1.75` vs `+1.58`**；`audit=12/12` |
| `S64_cls_1px_occluded_generalization` | **PASS** | **`occ=11/12`**（**`on=0.816` vs `sham=0.466` vs `dg_only=0.000`**） |
| `S64_ro_ckpt_and_core_regression` | **PASS** | `ro=12/12`；`no_body_s64=12/12 (0.0000)`；`cross_ed=12/12 (0.9667, ed_diffs=0)`；`arcade_wb=0.4771 vs 0.4771 (diff=0.000000)` |

---

## 2. 未通过门逐种子事后诊断（不改判）

1. **主线 `Mode::SpikingBinary` — `S64_cls_1px_occluded_generalization`（`9/12`，差 1 种子）**：
   - 全部 `12/12` 种子均满足 `occ_on >= 0.75`（`0.750..0.864`，均值 `0.803`）、`dg_occ == 0.000`（严格 DG 模式分离），且全部 `12/12` 种子 `occ_on > occ_sham`（净增益 `+0.159..+0.568`，均值 `+0.333`，零倒挂）。
   - 仅 3 个种子（`7546: 0.841 vs 0.659 [+0.182]`、`7547: 0.841 vs 0.659 [+0.182]`、`7548: 0.795 vs 0.636 [+0.159]`）因 `1-shot` 接触后皮层在 `sham` 下仍保留了 `0.636–0.659`，使 `ON - SHAM` 仅差 `1–2/44` 探针未达单种子 `+0.20` 差值线（其中 `7546/7547` 自身准确率已达 `37/44 = 84.1%`；同批种子在 `SparseScalar` 下因保留连续激活梯度达 `11/12 PASS`）。
   - 科学启示：这清晰暴露了 1-bit `VAL_HIDDEN=64` 固定随机投影在 `1`-像素遮挡泛化上的单层表征上限，也为下一阶段多步/层级表征学习提供了明确的实证基线。
2. **对照 `Mode::SparseScalar` — `S64_event_driven_2d_exact_speedup`**：
   - `tool`（`5.01×`）与 `quiet`（`3.91×`）单核加速均大幅达标且 `0` 动作差异，仅因 `SparseScalar` 下 `quiet_us_on = 50.9 us/t` 相对 `tool_us_on = 68.7 us/t` 的比值为 `0.74`（略高于 `0.65` 静态比例上限）。

---

## 3. 工程边界重申

- `use_event_driven` 为真正按活跃脉冲/变化像素/暗通道/写版本推进的 CPU 调度实现（`5.01×` 活跃 2D、`17.98×` 稀疏 64 通道，且 `60,864` 拍零动作差异），但仍为逐拍离散时间推进而非异步硬件脉冲时间队列。
- `use_neural_replay` 为图内 DG `w_rec` 单层局部生成突触 + 吸引子自洽门的最小 CLS 巩固实现（无任何宿主轨迹回放缓存），不宣称与生物海马尖波涟漪等价；内生节律仍报告 `UnavailableNoLocalCycle`；主观体验仍为开放问题。
