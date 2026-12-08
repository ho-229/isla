# Stage 3.1 v4 评测结果报告（全新未见种子 `3740..=3751`）

- 日期：2026-12-08
- 对应冻结预注册：[stage3-1-v4-zone-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage3-1-v4-zone-prereg-zh.md)（commit `1007b83`，SHA-256 `8ff9efe4659a21223456dd44193ebe400a9311b07e7c871c66053373c23613e9`）
- 原始证据 JSON：[stage3-1-v4-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage3-1-v4-results.json)（SHA-256 `ad0b3a96d3b148831740783c851863bfbbb064f11bde967516a76d6776f3f5f7`）
- 运行环境：`ho229@192.168.0.102`（`RUSTFLAGS="-D warnings"`，`--locked --offline -j 32`，单测 `--test-threads=1`；16/16 单测通过；`VERIFY_OK`；`stage3 --threads 32` 耗时 **45.95s**；远端 `/tmp/isla-s3v4` 已清理 `REMOTE_CLEAN`）
- 已封板基线：`graph.rs / vision.rs / events.rs / lib.rs` **0 字节改动**；`zone.rs = 546 ≤ 550` 行。
- 已查看种子：`3740..=3751`（后续 Stage 3.2 改用全新未见种子 **`3840..=3851`**）。
- **总判定（1-bit 脉冲主线）：`3/7` 门正式 PASS（`S3_T1_order 12/12 = 1.0000`、`S3_T1_swap 12/12 = 1.0000`、`S3_E_eng`）；`4/7` 门（`T2_rel / T2_swap / T3 / T4`）如实保留 FAIL。两项结构改动一证真、一证伪：去掉零延迟 `Z2 → Z1` 反向翻转稳定复现正收益（`T2 +6.12 pp`，`T1` 达满分 `1.0000`）；但 `dend_gain = 1.0` 双室乘积在 12 颗未见种子上与 `no_dend` 打平且拉低 `T3`（`-5.21 pp`），已诚实证伪（小样本 4 种子假阳性）。按预注册停止线封存 Stage 3.1，转入 Stage 3.2。**

---

## 1. 事前冻结验收门（`SpikingBinary` 主线 vs `SparseScalar` 参照分列）

| 门 ID | `SpikingBinary`（主线，1-bit 稀疏脉冲） | `SparseScalar`（参照，连续小数） |
|---|---|---|
| `S3_T1_order`（同画面异先后） | **PASS `12/12`**（**`full=1.0000`**, `@512=0.9782`, `no_dend=1.0000`, `no_del=0.5651`, `w_fb=0.9987`, `z1=0.4997`, `z1_4t=0.5397`, `no_rec=0.9990`, `fix_z2=0.8877`, `no_td=0.9997`, `sg_y=1.00, sg_n=0.00`） | **PASS `11/12`**（`full=0.9499`, `@512=0.9870`, `no_dend=0.9036`, `no_del=0.5078`, `w_fb=0.9238`, `fix_z2=0.7806`） |
| `S3_T1_swap`（`Z2` 互换 / 静音） | **PASS `12/12`**（**`swap_flip=1.0000`**, **`mute_acc=0.5013`**） | **PASS `11/12`**（`swap_flip=0.9505`, `mute_acc=0.5000`） |
| `S3_T2_rel`（延迟三元异或） | **FAIL `0/12`**（`full=0.5687`, `no_dend=0.5690`, `no_del=0.5368`, **`w_fb=0.5075`**, `no_rec=0.6012`, **`no_td=0.6217` (最高 0.859)**, `fix_z2=0.5267`, `j_sameR=0.541, j_diffR=0.606`） | **FAIL `0/12`**（`full=0.5036`, `no_dend=0.4958`, `no_td=0.5046`, `j_sameR=0.774, j_diffR=0.797`） |
| `S3_T2_swap`（关系互换 / 静音） | **FAIL `0/12`**（`swap_flip=0.5690`, `mute_acc=0.5020`；超出 50% 部分 1:1 归因于 `Z2`） | **FAIL `0/12`**（`swap_flip=0.5023`, `mute_acc=0.4987`） |
| `S3_T3_complete`（残缺补全） | **FAIL `0/12`**（`full_cue=0.9792`, `partial=0.6875`, `no_rec=0.6736`, **`no_dend=0.7396`**, `no_del=0.5451`, `with_hebb=0.4965`, `jac_gap=0.176 (nr=0.158)`, `washout=0.003`） | **FAIL `1/12`**（`full_cue=1.0000`, `partial=0.6806`, `no_rec=0.7882`, `no_dend=0.6910`, `no_del=0.6632`, `with_hebb=0.4236`） |
| `S3_T4_assembly`（反单细胞审计） | **FAIL**（`T1=5/12`：`cov=0.46, reuse=0.48, jgap=0.460`；`T2=0/12`：`cov=0.45, reuse=0.58, jgap=0.026`；**`ro_ckpt=12/12`**） | **FAIL**（`T1=0/12`：`cov=0.37`；`T2=0/12`：`cov=0.27`；`ro_ckpt=12/12`） |
| `S3_E_eng`（工程门） | **PASS**（0 警告、16/16 单测、`VERIFY_OK`、已封板文件 0 改动、**`zone.rs = 546 ≤ 550` 行**） | — |

- 单核 release 吞吐：`SpikingBinary` **32,435 拍/秒**（`30.83 µs/拍`，`21,013` 边），`SparseScalar` **36,449 拍/秒**（`27.44 µs/拍`，`20,072` 边）。

## 2. 逐种子 `T2` 与一证真 / 一证伪小结

- **证真（稳定泛化到 12 颗全新种子）**：
  1. 去掉时间错配的零延迟 `Z2 → Z1` 反向翻转：`T1` 达 **12/12 满分 `1.0000`**（`+43.49 pp` 领先 `no_delay 0.5651`），`T2` 由 `0.5075` 升至 **`0.5687`（`+6.12 pp`）**，且 `swap_flip = 0.5690` 与 `full` 精确 1:1 对应；再关掉 `Z2 → Z1` 顶下调制 `td_ctx` 后 `T2` 升至 **`0.6217`**（逐种子 `[0.637, 0.574, 0.734, 0.586, 0.859, 0.789, 0.512, 0.625, 0.543, 0.516, 0.504, 0.582]`，单种子首次在零反传 1-bit 脉冲下突破 `0.859`）。
  2. 1-bit 脉冲继续全面领先连续小数参照：`T1 1.0000 (12/12)` vs `0.9499 (11/12)`，`T2 0.5687 (no_td 0.6217)` vs `0.5036 (no_td 0.5046)`，`T3` 主线保持 `full > no_rec > no_del > with_hebb` 单调排序（参照线 `full < no_rec`）。
- **证伪（诚实记录，不保留到未来默认配置）**：
  - `dend_gain = 1.0`（`u_fast * u_hist` 直接双室乘积）在 12 颗未见种子上对 `T2` 无净收益（`0.5687` vs `no_dend 0.5690`），且把 `T3` 从 `0.7396` 拉低到 `0.6875`（`-5.21 pp`；v3 为 `0.8090`），仅对连续小数 `T1` 有 `+4.63 pp`。先前在 `3640..=3643`（4 颗已查看种子）测到的 `0.706 vs 0.595` 属高方差小样本假阳性。后续复用 `ZoneGraph` 应默认 `dend_gain = 0.0`（以 **v3 的 `ETA_THETA=0.01` + `no_dend` + `no_upper_fb`** 为推荐基线）。
