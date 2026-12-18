# When Degenerate Atomic Features Meet Divergent DFT Treatment of f Electrons: Hidden Band-Gap Errors in Crystal Graph Neural Networks

[![License: MIT](https://img.shields.io/badge/Code_License-MIT-blue.svg)](LICENSE)
[![Data DOI: 10.5281/zenodo.25296949](https://img.shields.io/badge/Zenodo_Data-10.5281%2Fzenodo.25296949-teal.svg)](https://doi.org/10.5281/zenodo.25296949)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](environment.yml)

Official reproduction and diagnostic code repository accompanying our *Journal of Chemical Information and Modeling* (ACS JCIM) article:

> **When Degenerate Atomic Features Meet Divergent DFT Treatment of f Electrons: Hidden Band-Gap Errors in Crystal Graph Neural Networks**  
> Yi Yuan, Wen-Lin Luo, and Cheng-Hui Li\*  
> *State Key Laboratory of Coordination Chemistry, School of Chemistry, Nanjing University, Nanjing 210023, P. R. China*

---

## Overview

Widely reused element-level atomic feature tables (`atom_init.json`) in crystal graph neural networks (GNNs)—including the original 92-dimensional CGCNN table (**T1**, also distributed in JARVIS-Tools and used by ALIGNN) and the 72-dimensional QMOF revision (**T2**)—map multiple lanthanide and actinide elements to **identical numeric vectors** (e.g., `La=Ce`, `Sm=Gd`, `Ho=Er`, `Th=Np` in **T1**; `Ce=Nd=Sm` and four other f-block groups in **T2**). Whenever high-throughput density functional theory (DFT) databases place one partner's 4f/5f states in the valence shell while leaving the other's empty or frozen in the PAW core, crystal GNNs suffer **>1 eV systematic, opposite-sign element-level band-gap errors** (such as `Ce+/La−`, `Gd+/Sm−`, and `Np+/Th−`) while global validation mean absolute error (MAE) shifts by **<4 meV** on QMOF (and global test MAE shifts by **7.8 meV** on Materials Project fold 0) because rare-earth and actinide compounds represent a small fraction of benchmark crystals and MOFs.

This repository provides four self-contained modules covering:
1. **`01_feature_degeneracy/`** — Exact-match atomic feature-table degeneracy screening, byte-verified JSON feature tables (`T1`, `T2`, `T3`, and 96D matched-capacity binary controls `B1`/`B2`), and SHA-256 verification.
2. **`02_dft_and_divergence_diagnostics/`** — Pre-training VASP PAW f-electron convention & occupancy diagnostics (metadata tables only; **zero** raw `POTCAR` files), the three-layer Wasserstein/bootstrap band-gap divergence engine (`stats_engine.py`), and `Ce(III)`/`Ce(IV)` bond-valence-sum (BVS) + stoichiometry + DDEC6 oxidation-state scripts.
3. **`03_cgcnn_controls/`** — Minimally patched `txie-93/cgcnn` (`f42ab233c4ee0c416879d6bc2d22a264418413ad` + 5 minimal patches documented in `modifications_from_upstream.patch`), training drivers and JSON configs for Matbench `mp_gap` fold 0 (`T1` vs. `T3`, 26 epochs), QMOF `T1`/`T2`/`T3` (130 epochs), matched-capacity `B1` vs. `B2`, nested `10%/25%/50%/100%` data-scaling curves (seeds `17, 43, 101`, strict `test_D` isolation), and the pretrained JARVIS-DFT ALIGNN evaluation driver.
4. **`04_analysis_and_figures/`** — Vectorized 10,000-replicate whole-cluster bootstrap & 3-seed combined confidence-interval engine, 18-submission Matbench `mp_gap` leaderboard screening, and automated scripts reproducing **Main Figures 1–5** (600-DPI PNG, vector PDF, editable SVG), **TOC graphic**, **Main Tables 1–3**, **SI Figure S1**, and **all 25 SI Tables S1–S11b**.

---

## Repository Structure

```text
cgcnn-f-electron-bandgap-aliasing/
├── 01_feature_degeneracy/
│   ├── feature_tables/                     # Verified T1, T2, T3, B1, B2 JSON feature tables
│   ├── build_b1_b2_tables.py               # Deterministic 96D 4-bit MSB B1 & B2 generator
│   ├── screen_feature_degeneracy.py        # Exact-match vector degeneracy & L1/L2 distance screener
│   └── verify_feature_tables.py            # SHA-256 & collision topology verifier (7/7 tables)
├── 02_dft_and_divergence_diagnostics/
│   ├── metadata/
│   │   └── cross_database_paw_f_electron_conventions.csv  # PAW title/date/Z_val metadata (no POTCAR)
│   ├── protocol_constants.py               # Periodic-table sets, thresholds, and RNG seeds
│   ├── paw_pretraining_diagnostic.py       # Stage 1 PAW-only vs. Stage 2 PAW+occupancy predictions
│   ├── stats_engine.py                     # 3-layer divergence engine (<0.1 eV, >0.1 eV W1, single-metal-ion)
│   └── ce_oxidation_state_diagnostics.py   # MP (N=260) & QMOF dev (N=16) Ce(III)/Ce(IV) diagnostics
├── 03_cgcnn_controls/
│   ├── cgcnn_patched/                      # txie-93/cgcnn@f42ab23 + 5 minimal reproducibility patches
│   ├── configs/                            # Frozen JSON configs (QMOF 3-table, B1/B2, scaling, MP fold0, JARVIS)
│   ├── drivers/                            # Graph cache builder, QMOF/Matbench drivers, JARVIS ALIGNN scorer
│   └── modifications_from_upstream.patch   # Unified diff against unmodified upstream txie-93/cgcnn
├── 04_analysis_and_figures/
│   ├── bootstrap_and_stats.py              # 10,000-cluster bootstrap, 3-seed CIs, 18-model leaderboard screener
│   ├── reproduce_main_figures.py           # Renders Figures 1-5, Fig 4b, SI Fig S1, and TOC (PNG/PDF/SVG)
│   ├── reproduce_tables.py                 # Recomputes Main Tables 1-3 and SI Tables S1-S11b (28 CSVs)
│   └── reproduce_all.py                    # One-click end-to-end verifier & figure/table reproduction runner
├── preregistrations/
│   ├── amendment_029_external_db_bandgap_aliasing_stats.md
│   ├── amendment_030_vanilla_cgcnn_3arm_dev_3seed.md
│   ├── amendment_031_identity_learning_curve.md
│   ├── amendment_031_resource_addendum.md
│   ├── amendment_032_matbench_fold0.md
│   ├── amendment_033_jarvis_testfold.md
│   ├── PREREGISTRATION_PROVENANCE.json     # Commit SHA-1, timestamp, Git blob SHA-1, and SHA-256 ledger
│   ├── verify_preregistrations.py          # Verifies git hash-object & SHA-256 parity of all 6 protocols
│   └── README.md
├── .gitignore
├── .zenodo.json
├── CITATION.cff
├── LICENSE                                 # MIT License (2026, Yi Yuan, Wen-Lin Luo, and Cheng-Hui Li)
├── environment.yml
└── requirements.txt
```

---

## Installation

All reproduction, statistical bootstrap, figure-rendering, and table-generation scripts run on CPU in under 60 seconds using standard scientific Python (`python>=3.10`, `numpy`, `scipy`, `matplotlib`, `pillow`, `scikit-learn`, `torch`).

### Option A: Conda / Mamba (`environment.yml`)

```bash
conda env create -f environment.yml
conda activate cgcnn-f-electron-aliasing
```

### Option B: `pip` (`requirements.txt`)

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

---

## Companion Zenodo Data Archive

Download and extract **`zenodo_archive_v1.zip`** from **[https://doi.org/10.5281/zenodo.25296949](https://doi.org/10.5281/zenodo.25296949)** (licensed under **CC-BY-4.0**), which provides all frozen split manifests, `group_D` / reduced-formula cluster assignments, per-structure model predictions across every run and seed, 18-model Matbench `mp_gap` out-of-fold predictions, feature tables, and lightweight non-CIF summary metadata (with **zero** held-out QMOF `test_D` labels/predictions and **zero** raw VASP `POTCAR` files):

```bash
unzip zenodo_archive_v1.zip -d ./zenodo_archive_v1
export ZENODO_DATA_DIR="./zenodo_archive_v1"
# Windows PowerShell:
# $env:ZENODO_DATA_DIR = ".\zenodo_archive_v1"
```

Expected top-level layout inside `$ZENODO_DATA_DIR`:
- `splits_and_manifests/{qmof, matbench_mp_gap, jarvis_dft, oxidation_states}/`
- `predictions/{qmof/amendment_030, qmof/amendment_031, matbench_mp_gap/fold0, matbench_mp_gap/leaderboard_18models, jarvis_dft}/`
- `metadata_and_features/{atom_init, dft_paw_metadata, external_divergence_3layer}/`

---

## Reproducing All Figures, Tables, and Diagnostics

### 1. One-Click End-to-End Reproduction (Recommended)

Run all 11 verification and reproduction steps—verifying preregistration Git blob hashes, all 7 atomic feature table SHA-256 digests, PAW priors, three-layer 10,000-resample divergences, `Ce(III)`/`Ce(IV)` splits, patched CGCNN model architectures, Matbench fold 0 SHA-256 splits, JARVIS-DFT ALIGNN scores, 10,000-cluster bootstrap CIs, **all 8 publication figures** (`600-DPI PNG + vector PDF + editable SVG`), and **all 28 Main + SI tables**:

```bash
python 04_analysis_and_figures/reproduce_all.py \
  --data-dir "$ZENODO_DATA_DIR" \
  --out-dir ./output
```

Outputs written to `./output/`:
- `./output/figures/{png_600dpi, pdf_vector, svg_vector}/`: `Figure_1`, `Figure_2`, `Figure_3`, `Figure_4`, `Figure_4b`, `Figure_5`, `Figure_S1_diagnostic_scorecard`, and `TOC_graphic` + `figures_manifest.json` + `SHA256SUMS.txt`.
- `./output/tables/csv/`: `Table_1.csv`–`Table_3.csv` and `Table_S1.csv`–`Table_S11b.csv` (28 CSVs) + `TABLES_SUMMARY.md` + `tables_manifest.json` + `SHA256SUMS.txt`.
- `./output/reproduction_receipt.json`: Machine-verifiable pass/timing receipt across all modules.

### 2. Running Individual Modules

```bash
# Module 1: Screen & verify T1, T2, T3, B1, and B2 atomic feature tables (no Zenodo archive required)
python 01_feature_degeneracy/verify_feature_tables.py
python 01_feature_degeneracy/screen_feature_degeneracy.py

# Module 2: PAW f-electron conventions, 3-layer W1/bootstrap divergence, and Ce(III)/Ce(IV) diagnostics
python 02_dft_and_divergence_diagnostics/paw_pretraining_diagnostic.py
python 02_dft_and_divergence_diagnostics/stats_engine.py --data-dir "$ZENODO_DATA_DIR"
python 02_dft_and_divergence_diagnostics/ce_oxidation_state_diagnostics.py --data-dir "$ZENODO_DATA_DIR"

# Module 3: Verify patched CGCNN parameter counts, strict test_D=0 isolation, MP fold 0 split, and JARVIS scores
python 03_cgcnn_controls/drivers/run_qmof_controls.py --verify-configs
python 03_cgcnn_controls/drivers/run_matbench_fold0.py --verify-split --data-dir "$ZENODO_DATA_DIR"
python 03_cgcnn_controls/drivers/run_jarvis_alignn_eval.py --score-only --data-dir "$ZENODO_DATA_DIR"

# Module 4: Recompute 10,000-cluster bootstrap CIs, Main Figures 1-5 / Fig S1 / TOC, and all 28 tables
python 04_analysis_and_figures/bootstrap_and_stats.py --data-dir "$ZENODO_DATA_DIR"
python 04_analysis_and_figures/reproduce_main_figures.py --data-dir "$ZENODO_DATA_DIR" --out-dir ./output/figures
python 04_analysis_and_figures/reproduce_tables.py --data-dir "$ZENODO_DATA_DIR" --out-dir ./output/tables
```

### 3. Retraining Controlled CGCNN Experiments from Raw CIF Archives (Optional, GPU)

To retrain the controlled CGCNN experiments from scratch after downloading upstream raw crystal structures (QMOF relaxed CIFs or Matbench `matbench_mp_gap` structures), first build offline `.npz` neighbor caches with `03_cgcnn_controls/drivers/build_graph_cache.py`, then invoke `run_qmof_controls.py` (`--suite 3table`, `--suite identity`, or `--suite learning_curve`) or `run_matbench_fold0.py` using the frozen hyperparameters in `03_cgcnn_controls/configs/`.

---

## Pre-Registered Git Commits Crosswalk

All pre-registered protocols cited in the Main Text (*Data and Software Availability*) and Supporting Information (Sections S4, S6–S9, S11; Tables S4b, S6a, S9a, S9b, and S11b) are archived **byte-for-byte** under [`preregistrations/`](preregistrations/) and verified via `python preregistrations/verify_preregistrations.py`. (Raw ancestor directory trees of the internal multi-project laboratory monorepo are withheld from the public `.git` object store to protect held-out QMOF `test_D` target labels and third-party copyrighted reference PDFs.)

| Short SHA-1 | Full 40-Character Commit SHA-1 | Commit Timestamp (UTC+08:00) | Scope & Manuscript / SI Citation | Byte-Exact Protocol Snapshot (`git hash-object` Blob SHA-1) |
|---|---|---|---|---|
| `08728e0` | `08728e05c0ab9ffec3f34495b71e0966ea27b117` | `2026-11-21T01:10:25+08:00` | External 4-database 3-layer divergence protocol (SI Tables S9a, S9b R01) | [`amendment_029_external_db_bandgap_aliasing_stats.md`](preregistrations/amendment_029_external_db_bandgap_aliasing_stats.md) (`3316beea...`) |
| `9e582f8` | `9e582f8656b9953bd9d54e5a45b22f78d24f216e` | `2026-11-22T00:37:55+08:00` | QMOF 3-table CGCNN (`T1`/`T2`/`T3`, 130 ep, 3 seeds; Main Text, SI Tables S4b, S9a, S9b R02) | [`amendment_030_vanilla_cgcnn_3arm_dev_3seed.md`](preregistrations/amendment_030_vanilla_cgcnn_3arm_dev_3seed.md) (`1f373471...`) |
| `3332fc4` | `3332fc4b36fada8d626108d4102c8d40ac80a733` | `2026-11-22T00:40:23+08:00` | `amendment_030` GPU launch timestamp receipt (SI Table S4b R03) | *(launch receipt commit)* |
| `e657ede` | `e657eded1a8c2cf201c7cd5473003c0030a1e06d` | `2026-11-22T23:12:02+08:00` | QMOF 96D `B1`/`B2` identity control & nested `10%–100%` scaling (Main Text, SI Tables S6a, S9a, S9b R03) | [`amendment_031_identity_learning_curve.md`](preregistrations/amendment_031_identity_learning_curve.md) (`f00d0bda...`) |
| `e0ba597` | `e0ba59790fa183bf49aff451a1370efd89189db7` | `2026-11-23T00:20:15+08:00` | Two-epoch GPU concurrency equivalence addendum (SI Section S9, Table S9b R03) | [`amendment_031_resource_addendum.md`](preregistrations/amendment_031_resource_addendum.md) (`6f872c32...`) |
| `f8f7dba` | `f8f7dbadec23b76a7ad74a7af364cc92691008f8` | `2026-11-23T00:24:33+08:00` | JARVIS-DFT OptB88vdW train-fold ALIGNN inference archive (SI Table S9b R04) | *(JARVIS train-fold archive commit)* |
| `89a07c1` | `89a07c12536f0c38ba0a0e85e65087c069c809c1` | `2026-11-23T00:27:31+08:00` | Matbench `mp_gap` fold 0 paired CGCNN `T1` vs. `T3` (Main Text, SI Tables S9a, S9b R05, S11b) | [`amendment_032_matbench_fold0.md`](preregistrations/amendment_032_matbench_fold0.md) (`41a2bd96...`) |
| `4450f33` | `4450f33ecf7ff0ef29ef03b7e800a378def814d5` | `2026-11-23T12:16:17+08:00` | JARVIS-DFT 10% held-out test-fold ALIGNN preregistration (Main Text, SI Section S8, Tables S9a, S9b R06) | [`amendment_033_jarvis_testfold.md`](preregistrations/amendment_033_jarvis_testfold.md) (`681b2697...`) |
| `85ba88a` | `85ba88a9fcd200b329a5fe9dcdd633d58a6e0980` | `2026-11-23T12:48:33+08:00` | JARVIS-DFT 10% test-fold power & bias report commit (SI Table S9b R06) | *(JARVIS test-fold report commit)* |

---

## Upstream Data Attribution & Licenses

- **Code License**: All original software in this repository is released under the **[MIT License](LICENSE)** (`Copyright (c) 2026 Yi Yuan, Wen-Lin Luo, and Cheng-Hui Li`). `03_cgcnn_controls/cgcnn_patched/` derives from `txie-93/cgcnn` (`f42ab233c4ee0c416879d6bc2d22a264418413ad`) and preserves its upstream MIT License (`Copyright (c) 2018 Tian Xie`).
- **Companion Dataset License**: `zenodo_archive_v1.zip` ([DOI: 10.5281/zenodo.25296949](https://doi.org/10.5281/zenodo.25296949)) is released under **Creative Commons Attribution 4.0 International (`CC-BY-4.0`)**, attributing the four upstream `CC BY 4.0` benchmarks analyzed in this work:
  1. **QMOF Database** — Rosen et al., *Matter* **2021**, *4*, 1578–1597 (`CC BY 4.0`).
  2. **Materials Project & Matbench `mp_gap` v0.1** — Jain et al., *APL Mater.* **2013**, *1*, 011002; Dunn et al., *npj Comput. Mater.* **2020**, *6*, 138 (`CC BY 4.0`).
  3. **NIST JARVIS-DFT 3D (2021-08-18 release)** — Choudhary et al., *npj Comput. Mater.* **2020**, *6*, 173; Figshare DOI: `10.6084/m9.figshare.6815699.v9` (`CC BY 4.0`).
  4. **2021 NIST/ALIGNN-Derived OQMD Snapshot (`oqmd_without_cfid` v1)** — Saal et al., *JOM* **2013**, *65*, 1501–1509; Kirklin et al., *npj Comput. Mater.* **2015**, *1*, 15010; Choudhary, Figshare DOI: `10.6084/m9.figshare.14206169.v1` (`CC BY 4.0`).
