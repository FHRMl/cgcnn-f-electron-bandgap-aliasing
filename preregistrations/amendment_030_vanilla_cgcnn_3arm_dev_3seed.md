# Amendment 030: Three-Arm Vanilla CGCNN Feature-Table Comparison on QMOF Development Set (3 Seeds)

- **Date**: 2026-11-21（草案），2026-11-22（冻结）
- **Decision Reference**: `D-085`，承接 `D-084` (supersedes single-arm [`amendment_028`](amendment_028_vanilla_cgcnn_dev_3seed.md); builds on [`analysis/20261121_prior_art_audit/PRIOR_ART_LEDGER.md`](../analysis/20261121_prior_art_audit/PRIOR_ART_LEDGER.md) and [`analysis/20261121_ce_evidence_followup/REPORT.md`](../analysis/20261121_ce_evidence_followup/REPORT.md))
- **Status**: 三臂比较已获用户授权。以本协议的 Git 提交为冻结点，回报提交哈希后，在本机 GPU 从头启动 3 臂 × 3 种子。028 的 seed17 部分轨迹已存在，030 不继承其权重或结果。
- **Test-Set Access**: **0** (`allow_test_evaluation: false`, `test_size = 0`, `outside_development_payloads_read = 0`, `qmof.csv` unopened). `test_D` is physically excluded and untouched.

---

## 1. Scientific Objective & Arm Specification (`T1` / `T2` / `T3`)

Test how different element initialization tables `atom_init.json` reshape minority-element training-set fitting collapse (`train_D`) and validation transfer (`val_D`) inside the **unmodified `txie-93/cgcnn@f42ab233c4` architecture, with the upstream optimizer settings and preregistered training duration** (`epochs = 130`, `seeds = {17, 43, 101}`):

1. **`T1` — 原版 CGCNN 特征表（`txie-93/cgcnn` `92D`）**
   - File: `assets/atom_init.json` (`100` elements `Z=1..100`, `92D`, `SHA256 aab9b30f300e1b871b560ef2a715c4356880349293b222b4a14608ff872c80fe`; parsed values 100% identical to upstream [`b8699f5a`](../reports/CGC-01_qmof_vanilla_cgcnn_20261121_v1/atom_init_byte_comparison.json) `cb90bd22...`, differing solely by 1 trailing `\n`).
   - Exact collision groups (6 groups, 14 elements): `[57,58]` (`La/Ce`), `[62,64]` (`Sm/Gd`), `[67,68]` (`Ho/Er`), `[90,93]` (`Th/Np`), `[95,96]` (`Am/Cm`), `[97,98,99,100]` (`Bk/Cf/Es/Fm`).

2. **`T2` — 使用 QMOF 特征表（Rosen `Andrew-S-Rosen/QMOF` 修正表 `72D`）**
   - Selected File: [`analysis/20261121_prior_art_audit/qmof_atom_init/atom_init_26f5197558_20211005.json`](../analysis/20261121_prior_art_audit/qmof_atom_init/atom_init_26f5197558_20211005.json) (`103` elements `Z=1..103`, `72D`, `SHA256 8296c435934fc45073e22d01af2d4a43b58298f0df8b90ee5d4e37800eab7a80`).
   - **Pre-Freeze Collision Audit (`0dd43d…` vs `8296c4…`)**: Programmatic verification ([`prior_art_and_collision_receipt.json`](../analysis/20261121_prior_art_audit/prior_art_and_collision_receipt.json)) proves that QMOF publication-era [`6c4d449e13`](../analysis/20261121_prior_art_audit/qmof_atom_init/atom_init_6c4d449e13_pub20210727.json) (`SHA256 0dd43d5bb5873b605e81bb111bf445c4739f4baa5b10ff7f7a6ecf8ee6dbc1ce`) and `26f5197558` (`8296c4…`) share the **exact same 5 collision groups (22 elements)**:
     - `[58, 60, 62]` (`Ce, Nd, Sm`)
     - `[61, 63, 65]` (`Pm, Eu, Tb`)
     - `[64, 66, 67, 68]` (`Gd, Dy, Ho, Er`)
     - `[90, 91, 93, 94]` (`Th, Pa, Np, Pu`)
     - `[95, 96, 97, 98, 99, 100, 101, 102]` (`Am, Cm, Bk, Cf, Es, Fm, Md, No`)
     The only differences lie on 4 non-collided singletons (`La(57)`, `Lu(71)`, `Ac(89)`, `Lr(103)` swapping group-3 bit `[2]` vs fictitious group-19 bit `[18]`). Per `D-084` rule, **`T2` uses `8296c435934fc45073e22d01af2d4a43b58298f0df8b90ee5d4e37800eab7a80`**, with this audit note preserved.

3. **`T3` — ESNet 公开元素特征表**
   - 上游为 `zzz-sl/ESNet@90032b2e2eb03ff123561a480d8df55e322b3ae7` 的 `graphs/atom_init.json`。[上游固定版本](https://github.com/zzz-sl/ESNet/blob/90032b2e2eb03ff123561a480d8df55e322b3ae7/graphs/atom_init.json)
   - LFS 实体字节的 SHA256 为 `36f5b30ea50565eaea5ab56a6554eae602ed871efdd89d3fd67a756441f9e114`。原子序数 1–118，每行 70 维，118 个唯一向量，0 组碰撞。[归档实体](../analysis/20261121_prior_art_audit/esnet_atom_init/atom_init_90032b2e.json)
   - 每臂逐元素读取原表。模型只按表宽调整首层线性映射的输入维度（T1/T2/T3 为 92/72/70），首层输出仍为 64。T3 同时改变了描述符数值和碰撞状态，因此跨臂差异衡量的是整张特征表的效应。

---

## 2. Shared Data, Model, and Hyperparameter Recipe

- **Shared Development Data Directory & Cache**: Reuse the SHA256-sealed Group-D development CIF export (`train_D = 16,238`, `val_D = 2,030`, `test_count = 0`, `outside_development_payloads_read = 0`) and neighbor cache established in `reports/CGC-01_qmof_vanilla_cgcnn_20261121_v1/` (same development IDs, labels and neighbor arrays in all arms, with only the initialized element table changing).
- **Code Base**: `txie-93/cgcnn@f42ab233c4` with only the 5 minimal governance/bugfix patches archived in [`modifications_from_upstream.patch`](../reports/CGC-01_qmof_vanilla_cgcnn_20261121_v1/modifications_from_upstream.patch) (`test_size=0` val slice fix, `train_D`-only `Normalizer`, deterministic index order, `--nbr-cache`, and `.agent_locks/gpu.lock` safety guard).
- **Hyperparameters**: `txie-93/cgcnn` architecture and optimizer defaults with 130 preregistered epochs (upstream CLI default: 30) (`n_conv=3`, `atom_fea_len=64`, `h_fea_len=128`, `n_h=1`, `batch_size=256`, `SGD`, `lr=0.01`, `momentum=0.9`, `weight_decay=0`, `lr_milestones=[100]`, `MSELoss` on standardized `train_D` targets, `epochs=130`, `val_D` selects best checkpoint).
- **Seeds & Order**: T1 → T2 → T3, with `seeds = (17, 43, 101)` in each arm, executed **after** freezing this protocol and reporting its Git commit (`amendment_027` already completed on `2026-11-21T20:12:02+08:00`).

---

## 3. 冻结的预测与计算口径

主分析沿用表 B 的 `all_containing` 口径。每个材料在同一元素队列中只计一次。按各臂特征表的完整向量精确相等划分身份组，合并组内各元素对应的训练材料并去重，以合并集合的标签中位数作为组的单常数。对元素 E，在含 E 的训练材料上分别计算模型 MAE 和该组常数的 MAE。二者相除得到单种子比值，判定用三个种子比值的算术均值 R(E)。训练、验证预测均取各臂各种子在 130 轮中按验证 MAE 选出的最佳检查点。[表 B 原计算](../analysis/20261121_ce_evidence_followup/sec2_build_tables.py)

每臂的参照中位数 M 分别计算。用项目表 B 的金属元素清单，保留该臂中身份组只含一个元素、训练材料数 ≥ 30、比值可定义的金属。对这些金属的 R(E) 取不加权中位数。冻结划分上，T1、T2、T3 的参照金属分别有 38、35、43 种。留存各臂参照元素名单、种子明细、分子、分母与 M。下表中的元素各自判定。

| 项目 | 预登记判据 |
|---|---|
| T1 原版表 | R(Ce) > 0.8 且 R(Ce) ≥ 3M。La、Sm、Gd、Ho、Er 各自 R(E) ≤ 1.5M。 |
| T2 使用 QMOF 特征表 | Ce 与 Nd、Sm 碰撞，R(Ce) > 0.8 且 R(Ce) ≥ 3M。La 已无碰撞，R(La) ≤ 1.5M。冻芯同组 Gd/Dy/Ho/Er 与 Pm/Eu/Tb 中各元素均预测 R(E) ≤ 1.5M。 |
| T3 ESNet 表 | R(Ce) ≤ 1.5M。 |
| 跨臂 Ce 训练 MAE | 同种子分别计算 T1 − T3、T2 − T3 的 Ce 训练 MAE 差，两项的三种子均值须各自 ≥ 1.0 eV。 |
| 全局掩盖 | 同种子、同一材料配对，分别计算 T1 − T3、T2 − T3 的全局验证 MAE 差。对每项比较，种子 + 簇合成 95% 区间包含 0，或三种子平均差的绝对值 < 0.010 eV，即满足该项预测。两项分别报告。 |

全局比较沿用 amendment_027 的种子与簇合成口径。在每个验证材料上先平均三种子绝对误差差，再按 group_D 整簇有放回配对重采样 10,000 次（随机种子 20261113），每次按材料计算均值。取 10,000 个重采样均差的标准差作为 SE_cluster（ddof=0）。设三个逐种子全局差的样本标准差为 s，报告均差 ± 1.96 × √(SE_cluster² + s²/3)。判定采用未舍入值，并列逐种子差和原始簇百分位区间。[amendment_027 合成区间算法](../tools/qmof_zres_gated_20261120_v1/evaluate_gated_3seed.py)

无训练样本或单常数 MAE 为零时，比值记 NA，原预测保留为不可判定。现有开发训练集中 Pm 无样本，该项单列，Eu、Tb 各自照常判定。锕系 Th、Np、Pu 的训练材料数分别为 7、3、3，按“样本不足，探索性”报告逐元素结果，不计入预测判定。

---

## 4. Limitations（方法边界与措辞约束）

1. **关于 `T2` 的严格措辞边界**：所有结果、图表及论文正文对 `T2` 臂**一律限定表述为 `"使用 QMOF 特征表"`**，**严禁写成 `"QMOF 原文模型"`**。原因为训练超参数与架构深度不同：
   - **本协议 `T2`（Controlled Single-Factor Design，保持 `txie-93/cgcnn` 默认以剥离特征表效应）**：`3` 层卷积、`atom_fea_len = 64`、`batch_size = 256`、`lr = 0.01`、`SGD`、`130 epochs`；
   - **QMOF 原文 CGCNN 模型（[`mmc1.pdf`](../analysis/20261121_prior_art_audit/qmof_matter2021/mmc1.pdf) p.13）**：`5` 层卷积、`64` 维、`batch_size = 16`、`lr = 0.01`、`SGD`、`400 epochs`（且采用原文不同的数据划分与 `20,423` 量级全集）。
   因此 `T2` 验证的是 Rosen 修正版 `atom_init.json` 碰撞拓扑在统一 CGCNN 默认配方下的表现，而非复现 *Matter* 2021 全模型的性能榜数值。
2. **验证集选模**：延续 `txie-93/cgcnn` 原版按 `val_D` MAE 选最优检查点的机制，`val_D` 用于固定 130 轮内选模并汇报指标；主因果机械判定放在 `train_D` 拟合失效及 Table B 单常数比值。

3. **种子配对**：三臂按相同的种子编号和开发材料配对。原版训练器沿用其默认随机初始化与采样机制。输入宽度不同会改变初始化消耗的随机数，不能据此假定后续层初值或逐批次顺序跨臂相同。
