# Stage 6.3b v2 冻结结果报告（全新未见种子 `7340..=7351`）

- **预注册**：[stage6-3b-v2-prereg-zh.md](stage6-3b-v2-prereg-zh.md)（冻结提交 `8ef4960`）
- **原始结果 JSON**：[stage6-3b-v2-results.json](stage6-3b-v2-results.json)（SHA-256: `fac7b249cd68ca3307a7dd39102957c84073dbe564d07b9f0dbaf6bdef04f655`）
- **本地验证**：`31/31 PASS`（`isla-core` `27/27` + `isla-bench` `4/4`，`-D warnings` 零警告），`isla-core` 仅改动 `planner2d.rs`（`189 ≤ 195` LOC，共 `5,228` LOC，单 `pub struct Agent`）。
- **历史不改判声明**：`stage6-3-v1/v2` 与 `stage6-3b-v1` 的所有历史失败门与 JSON 保持 `0 bytes diff` 原样不改判。

---

## 1. 冻结门总表（`7340..=7351`，12 个全新未见种子，零阈值放宽）

### 主验收线：`Mode::SpikingBinary`（**4/4 PASS — 全部通过！**）

| 门 ID | 判定 | 关键指标 |
|---|---|---|
| `S63b_multislot_body_ABCA` | **PASS** | `grid=12/12`（`g3=12/12, b3=12/12`, `A2=81.8` vs `nobslots=63.8` vs `1slot=58.5`; **`a2_e250=15.2` vs `nobslots=0.2` [`76×`] vs `b_e250=2.4` [`6.3×`]**）; `no_body_bs=12/12 (0.0000)` |
| `S63b_unconfounded_key_door_and_chain3` | **PASS** | **`2room3k=12/12`**（`s1=11.5, clean=11.5, rev=11.9/12 [143/144]` vs `np=1.6`）；**`chain3=10/12`**（`11.3/12` vs `np=3.1`）；无回退 `tool=10/12 (47.4)`、`swamp=12/12 (11.7)`、`lwall=10/12 (21.9)` |
| `S63b_3ctx_dg_abca_retention` | **PASS** | **`dg3=12/12`**（`acc=1.000` vs `nodg=0.500, rej=6.0`）；**`stream3=12/12`**（`ret=3.1, nmx=0.0000`） |
| `S63b_ro_ckpt_and_core_regression` | **PASS** | `ro=12/12`（11 部件 + `body_slots` + `p2d`）；**`no_body=12/12 (0.0000)`（累计连续 `384/384`）**；`cross=12/12 (0.9664)`；`arcade_wb=0.4891 vs 0.4891 (diff=0.000000)` |

### 对照参考（仅参考，不替代主线）：`Mode::SparseScalar`（**3/4 PASS**）

| 门 ID | 判定 | 关键指标 |
|---|---|---|
| `S63b_multislot_body_ABCA` | **PASS** | `grid=11/12`（`g3=12/12, b3=12/12`, `A2=78.0` vs `57.3` vs `41.2`; `a2_e250=15.2` vs `0.5` vs `2.1`）；`no_body_bs=12/12 (0.0000)` |
| `S63b_unconfounded_key_door_and_chain3` | **FAIL** | **`2room3k=12/12`**（`s1=11.5, clean=11.4, rev=11.7` vs `1.9`）；`chain3=8/12`（`8.7` vs `3.2`，对照线如实记 FAIL）；无回退 `tool=12/12 (59.2)`、`swamp=12/12 (11.7)`、`lwall=10/12 (23.2)` |
| `S63b_3ctx_dg_abca_retention` | **PASS** | `dg3=12/12`（`acc=1.000` vs `0.500, rej=6.0`）；`stream3=12/12`（`ret=3.1, nmx=0.0000`） |
| `S63b_ro_ckpt_and_core_regression` | **PASS** | `ro=12/12`；`no_body=12/12 (0.0000)`；`cross=12/12 (0.9605)`；`arcade_wb=0.4755 vs 0.4755 (diff=0.000000)` |

### 单核吞吐基线（Stage 6.4 前）

- `SpikingBinary` `planner2d_16x10_tool`: `2,376 ticks/s`（`420.80 us/tick`）
- `SparseScalar` `planner2d_16x10_tool`: `2,425 ticks/s`（`412.38 us/tick`）

---

## 2. 结论与下一步

- Stage 6.3 `v2` 暴露的三项具体缺陷（单槽身体映射回切换延迟、`chain3` 锁死混淆负信用/开门幽灵 `bump_cd` 与多诱饵反转 2-键往复、以及 `dg3` 脚手架重锚缺陷）已全部在主线 `Mode::SpikingBinary` 上获得 **`4/4 PASS`** 的全新未见种子确认（`12/12` 多槽召回、`12/12` 三键反转、`12/12` 三上下文 DG 零样本召回、`12/12` 零误认与检查点一致性）。
- 依预注册停止条件封板 `stage6-3b-v2`，立即转入 **Stage 6.4**（全新未见种子 `7440..=7451`：真正按需事件驱动调度以验证真实 CPU `us/tick` 加速 + 图内神经重放而非宿主历史回放）。
