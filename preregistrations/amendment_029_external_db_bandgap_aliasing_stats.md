# Amendment 029: External Band-Gap Database Coverage Gate and Pre-Registered Three-Layer Element-Aliasing Statistics

- **Date**: 2026-11-21
- **Decision Reference**: `D-082` (executes the user-approved external statistics protocol originally drafted as `amendment_028` in [`REPORT_phase1.md`](../analysis/20261121_external_db_survey/REPORT_phase1.md) §4; filed sequentially as `amendment_029` because concurrent `D-081` assigned `amendment_028` to [`amendment_028_vanilla_cgcnn_dev_3seed.md`](amendment_028_vanilla_cgcnn_dev_3seed.md))
- **Frozen Isolation & Training Prohibition**: Pure CPU statistical evaluation only; **0 models trained**, **0 GPU locks acquired**, **0 reads of `test_D` or `qmof.csv`**, **0 reads of JARVIS validation/test labels**. Frozen Phase-1 [`prediction_table.csv`](../analysis/20261121_external_db_survey/prediction_table.csv) (`sha256 = e44bed56b26cd710620396b07cc7b970dc978c26e95e550505c147534c5a6e92`) and [`REPORT_phase1.md`](../analysis/20261121_external_db_survey/REPORT_phase1.md) (`sha256 = 6670e6a95ccd58ad9775003f0f0897c9b3bbc8c5b38ca2258908257da5763a1b`) remain untouched.
- **Pre-Download Registration Lock**: Registered and SHA256-locked (`preregistration_lock_receipt.json`) strictly **before** any dataset download into git-ignored `data_cache/external_db_amendment028_20261121_v1/`.

---

## 1. Approved Data Sources, Snapshots, Licenses, and Split Isolation

1. **Matbench `matbench_mp_gap` v0.1 (`dataset_id = matbench_mp_gap`)**
   - Source URL: `https://ml.materialsproject.org/projects/matbench_mp_gap.json.gz`
   - Expected Size & Hash: `137,068,566` bytes; compressed `sha256 = 58b65746bd88329986ed66031a2ac1369c7c522f7bc9f9081528e07097c2c057` (uncompressed JSON SHA256 also recorded at verification).
   - License: Upstream Materials Project **CC BY 4.0** (Matbench wrapper archive standalone license unstated, preserved as caveat).
   - Statistical Scope & Future Governance Lock: Computed across the **full snapshot** (`106,113` structures, column `gap pbe`). Because the full snapshot's labels are inspected here, **any subsequent ML model comparison on `matbench_mp_gap` v0.1 in this project is permanently locked to `exploratory` status** (`D-082`; never eligible for `active` `性能比较`).

2. **NIST JARVIS-DFT 3D `2021-08-18` Figshare v9 (`dataset_id = jarvis_opt` and `jarvis_mbj`)**
   - Source DOI & URL: `10.6084/m9.figshare.6815699.v9` (published `2021-08-18T21:17:51Z`), file `jdft_3d-8-18-2021.json.zip` (file ID `29204826`, `https://ndownloader.figshare.com/files/29204826`).
   - Expected Size & Hash: `31,911,815` bytes; upstream `md5 = 8f619035a2cd8030de1ce38ce8b561b2` (`.zip` and inner `jdft_3d-8-18-2021.json` SHA256 recorded upon download).
   - License: **CC BY 4.0** (`https://creativecommons.org/licenses/by/4.0/`).
   - **ALIGNN 2021 Paper Standard Split — Training Partition Only (`val_labels_read = 0`, `test_labels_read = 0`)**:
     - Evaluated independently per target (`optb88vdw_bandgap` and `mbj_bandgap`) using the exact `usnistgov/alignn` `v2021.11.16` `alignn/data.py` `get_id_train_val_test` routine:
       1. Scan raw list in file order solely for non-missing target presence (`isinstance(v, (int, float)) and not isinstance(v, bool)` — zero numerical reads/comparisons) to form `valid_indices`.
       2. Partition `total_size = len(valid_indices)` with `split_seed = 123`, `train_ratio = 0.8`, `val_ratio = 0.1`, `test_ratio = 0.1`, `keep_data_order = False` (`random.Random(123).shuffle(list(range(total_size)))`; `id_train = ids[:int(0.8 * total_size)]`).
       3. Extract labels and element sets **exclusively** for `id_train`; `id_val` and `id_test` labels remain completely unread.

---

## 2. Optional Reverse Control: OQMD (`Ce_3` Frozen-Core) Feasibility & Frozen Supplemental Prediction

- **Download Status**: **Not downloaded in this amendment**; first report fixed-version snapshot availability, byte sizes, and licenses (`oqmd_snapshot_feasibility.json`) for user authorization:
  - Route A (Official OQMD MySQL Dumps, `https://oqmd.org/download/`, **CC-BY 4.0**): fixed releases `v1.8` (`21,034,479,961` B = `19.59 GiB`, exceeds 12 GiB cache rule), `v1.7` (`17.89 GiB`), `v1.6` (`16.47 GiB`), `v1.5` (`14.30 GiB`), `v1.4` (`11.15 GiB`), `v1.3` (`9.14 GiB`), raw MySQL import ~100 GB unless stream-parsed.
  - Route B (NIST/ALIGNN Figshare Fixed JSON `oqmd_without_cfid`, DOI `10.6084/m9.figshare.14206169.v1`, **CC BY 4.0**): `all_oqmd.json.zip` (`63,227,093` B = `60.30 MiB`, `md5 = e0fab1c79ac8ceb51f98363abbccb723`, ~800k 3D entries with `_oqmd_band_gap`; lacks per-entry VASP POTCAR headers so `Ce_3` relies on OQMD workflow documentation).
- **Frozen Supplemental Prediction (Separate from `prediction_table.csv`)**:
  - Archived in [`supplemental_oqmd_prediction.csv`](../analysis/20261121_amendment028_external_db_stats/supplemental_oqmd_prediction.csv) (`sha256 = 01e02bb5547f3199a51faec436c0356252d2b93dbfc33d9635a9c1db49322bf0`, sealed in `supplemental_oqmd_prediction.sha256`):
  - Statement (`SUPP-OQMD-LACE-W1-001`): *"OQMD 中 La/Ce 的 W₁ 显著小于 MP 中 La/Ce 的 W₁"* (tested on Layer `(ii)` `gap > 0.1 eV` and Layer `(iii)` sole-metal ionic compounds, requiring $n(\text{La})\ge 30$ and $n(\text{Ce})\ge 30$ in both datasets).
  - Falsification rule: Confirmed iff $\Delta W_1 = W_1^{\text{MP}}(\text{La},\text{Ce}) - W_1^{\text{OQMD}}(\text{La},\text{Ce}) \ge 0.30\text{ eV}$ **and** the 10,000-replicate nonparametric two-dataset bootstrap 95% interval (`seed = 20261121`) lower bound $> 0$; falsified if all four counts $\ge 30$ and threshold fails; marked `无法判断` if any cell has $n < 30$.

---

## 3. Target Elements, Two-Step Execution Gate, and Pre-Registered Three-Layer Thresholds

- **Target Alias Groups (14 collided elements from `C-39`, plus 10 f-block reference elements in element tables)**:
  - `La/Ce` (`Z=57,58`), `Sm/Gd` (`Z=62,64`), `Ho/Er` (`Z=67,68`), `Th/Np` (`Z=90,93`), `Am/Cm` (`Z=95,96`), `Bk/Cf/Es/Fm` (`Z=97,98,99,100`).
- **Step 1 Coverage Gate (Mandatory before statistical verdict)**:
  - Compute per-element sample count $n_L(E)$ in each authorized dataset/split and layer $L \in \{(\text{i}),(\text{ii}),(\text{iii})\}$. Any element cell with $n_L(E) < 30$ is marked **`无法判断`** and **never** replaced by another database.
  - Group verdict rule: if fewer than 2 members of group $G$ have $n_L(E) \ge 30$ (meaning both members of any 2-element pair must satisfy $n_L \ge 30$), the group verdict in layer $L$ is **`无法判断`**.
- **Step 2 Pre-Registered Layer Definitions & Thresholds (Fixed; zero post-hoc threshold changes)**:
  - **Layer `(i)` — 近零隙条目占比 (`gap < 0.1 eV`)**:
    - Cohort: $S_{(\text{i})}(E) = \{x : Z_E \in Z_x\}$, $p_{<0.1}(E) = k_{<0.1}(E) / n_{(\text{i})}(E)$.
    - Group verdict: **`是`** iff an eligible pair $(A, B)$ satisfies $|\Delta p_{<0.1}| \ge 0.10$ **and** the 10,000-replicate nonparametric bootstrap 95% interval (`boot_interval_95`, `seed = 20261121`) of $p_{<0.1}(B) - p_{<0.1}(A)$ strictly excludes `0.0`; otherwise **`否`**.
  - **Layer `(ii)` — 非金属有隙子集分布与 $W_1$ (`gap > 0.1 eV`)**:
    - Cohort: $S_{(\text{ii})}(E) = \{x : Z_E \in Z_x \land \text{gap}(x) > 0.1\}$.
    - Metric: exact empirical 1-Wasserstein distance $W_1(A, B)$ and two-sided two-sample permutation test ($B = 10,000$, `seed = 20261121`, $p = (1 + \#\{W_1^{\text{perm}} \ge W_1^{\text{obs}}\}) / (B + 1)$).
    - Group verdict: **`是`** iff $W_1 \ge 0.50\text{ eV}$ **and** $p < 0.01 / \binom{m}{2}$ ($m = |G_{\ge 30}|$, so $p < 0.01$ for pairs); otherwise **`否`**.
  - **Layer `(iii)` — 唯一金属离子化合物子集**:
    - Periodic sets: `METALS` identical to [`src/cgc_mof/features.py`](../src/cgc_mof/features.py#L17-L18); `ANIONS = {7, 8, 9, 16, 17, 34, 35, 53}` (`N, O, F, S, Cl, Se, Br, I`).
    - Cohort: $S_{(\text{iii})}(E) = \{x : (Z_x \cap \text{ANIONS} \neq \emptyset) \land (Z_x \cap \text{METALS} = \{Z_E\})\}$ (all gaps $\ge 0$ retained to capture ionic gap collapse as well as gap shift; within-subset `n > 0.1` and `W1(>0.1)` recorded as auxiliary diagnostics only).
    - Group verdict: **`是`** iff $W_1 \ge 0.50\text{ eV}$ **and** 10,000-permutation $p < 0.01 / \binom{m}{2}$; otherwise **`否`**.
