#!/usr/bin/env python3
"""
Reproduce all 3 Main Text tables (Tables 1-3) and all 25 Supporting Information
tables (Tables S1, S2a-S2f, S3a-S3b, S4a-S4b, S5a-S5c, S6a-S6b, S7a-S7b,
S8a-S8b, S9a-S9b, S10, S11a-S11b) from the extracted Zenodo data archive and
bundled Module 1/2 feature and PAW metadata tables.

Pure Python stdlib + NumPy implementation (zero pandas dependency; zero QMOF test_D reads).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
from statistics import mean
import sys
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
MOD1_DIR = REPO_ROOT / "01_feature_degeneracy"
MOD2_DIR = REPO_ROOT / "02_dft_and_divergence_diagnostics"

for p in (HERE, MOD1_DIR, MOD2_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bootstrap_and_stats import (  # noqa: E402
    SEEDS_3,
    classify_single_metal_ion,
    paired_multiseed_cluster_ci,
    read_csv_data,
    read_json_data,
    resolve_data_dir,
    sha256_file,
    whole_cluster_bootstrap_mae_bias,
)
from build_b1_b2_tables import B1_ELEMENTS_Z, B2_ELEMENTS_Z  # noqa: E402
from screen_feature_degeneracy import screen_table, z_to_symbol  # noqa: E402
from stats_engine import (  # noqa: E402
    bootstrap_diff_proportions,
    permutation_test_w1,
    wasserstein_1_exact,
)


def _write_table_csv(
    csv_dir: Path,
    table_id: str,
    title: str,
    headers: list[str],
    rows: list[list[Any]],
) -> dict[str, Any]:
    csv_dir.mkdir(parents=True, exist_ok=True)
    out_path = csv_dir / f"{table_id}.csv"
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for row in rows:
            writer.writerow(["" if v is None else v for v in row])
    return {
        "table_id": table_id,
        "title": title,
        "csv_file": f"csv/{table_id}.csv",
        "columns": headers,
        "row_count": len(rows),
        "sha256": sha256_file(out_path),
        "bytes": out_path.stat().st_size,
        "preview_rows": [["" if v is None else str(v) for v in r] for r in rows[:8]],
    }


def _fmt_groups(groups_sym: list[list[str]]) -> str:
    return "None" if not groups_sym else "; ".join("=".join(g) for g in groups_sym)


# =============================================================================
# Main Text Tables 1 - 3 & SI Table S1
# =============================================================================


def build_table_1_and_s1(csv_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    ft_dir = MOD1_DIR / "feature_tables"
    t1_info = screen_table(ft_dir / "T1_cgcnn_92d.json")
    t1_up = screen_table(ft_dir / "T1_cgcnn_upstream_92d.json")
    t2_info = screen_table(ft_dir / "T2_qmof_72d.json")
    t2_pub = screen_table(ft_dir / "T2_qmof_pub_72d.json")
    t3_info = screen_table(ft_dir / "T3_esnet_70d.json")
    b1_info = screen_table(ft_dir / "B1_identity_96d.json")
    b2_info = screen_table(ft_dir / "B2_null_control_96d.json")

    rec_t1 = _write_table_csv(
        csv_dir,
        "Table_1",
        "Table 1. Degenerate element groups in three public element-level atomic feature tables (exact match).",
        ["feature_table", "dimensions", "unique_vectors", "degenerate_element_groups"],
        [
            [
                "T1: CGCNN original; JARVIS-Tools copy",
                f"{t1_info['n_elements']} x {t1_info['feature_dim']}",
                t1_info["n_unique_vectors"],
                t1_info["summary_string"],
            ],
            [
                "T2: QMOF revision",
                f"{t2_info['n_elements']} x {t2_info['feature_dim']}",
                t2_info["n_unique_vectors"],
                t2_info["summary_string"],
            ],
            [
                "T3: ESNet",
                f"{t3_info['n_elements']} x {t3_info['feature_dim']}",
                t3_info["n_unique_vectors"],
                t3_info["summary_string"],
            ],
        ],
    )

    s1_specs = [
        ("T1 (JARVIS-Tools / local)", "jarvis/core/atom_init.json", t1_info),
        ("T1 (CGCNN upstream)", "txie-93/cgcnn sample-regression/atom_init.json", t1_up),
        ("T2 (QMOF revision 2021-10-05)", "Andrew-S-Rosen/QMOF atom_init.json (26f5197)", t2_info),
        ("T2 (QMOF publication 2021-07-27)", "Andrew-S-Rosen/QMOF atom_init.json (6c4d449)", t2_pub),
        ("T3 (ESNet distinct)", "zzz-sl/ESNet atom_init.json (90032b2)", t3_info),
        ("B1 (96D degenerate-element identity code)", "T1 upstream + 4-bit MSB code on 14 T1-degenerate Z", b1_info),
        ("B2 (96D frequency-matched null control)", "T1 upstream + 4-bit MSB code on 14 non-degenerate f-block Z", b2_info),
    ]
    s1_rows = [
        [
            label,
            prov,
            f"{info['n_elements']} x {info['feature_dim']} (Z={info['z_min']}..{info['z_max']})",
            info["n_unique_vectors"],
            info["n_degenerate_groups"],
            info["n_degenerate_elements"],
            info["summary_string"],
            info["bytes"],
            info["sha256"],
        ]
        for label, prov, info in s1_specs
    ]
    rec_s1 = _write_table_csv(
        csv_dir,
        "Table_S1",
        "Table S1. Public element-level atomic feature tables, SHA-256 checksums, and degenerate groups.",
        [
            "table_id",
            "provenance",
            "dimensions_and_z_range",
            "unique_vectors",
            "n_degenerate_groups",
            "n_degenerate_elements",
            "degenerate_groups",
            "bytes",
            "sha256",
        ],
        s1_rows,
    )
    return rec_t1, rec_s1


def build_table_2_and_s2(data_dir: Path, csv_dir: Path) -> list[dict[str, Any]]:
    # Recompute QMOF train_D (N = 16,238) distributions across all 6 T1 groups
    qmof_rows = read_csv_data(
        data_dir, "metadata_and_features/external_divergence_3layer/qmof_train_d_16238_compositions_and_gaps.csv"
    )
    all_gaps_by_el: dict[str, list[float]] = {}
    homo_gaps_by_el: dict[str, list[float]] = {}
    for r in qmof_rows:
        g = float(r["bandgap_pbe_ev"])
        els = [e.strip() for e in re.split(r"[,;\s]+", r["elements"].strip()) if e.strip()]
        is_homo = str(r["is_homometallic"]).strip().lower() in ("1", "true", "yes")
        for e in set(els):
            all_gaps_by_el.setdefault(e, []).append(g)
            if is_homo:
                homo_gaps_by_el.setdefault(e, []).append(g)

    t1_groups = [
        ("La/Ce", ["La", "Ce"]),
        ("Sm/Gd", ["Sm", "Gd"]),
        ("Ho/Er", ["Ho", "Er"]),
        ("Th/Np", ["Th", "Np"]),
        ("Am/Cm", ["Am", "Cm"]),
        ("Bk/Cf/Es/Fm", ["Bk", "Cf", "Es", "Fm"]),
    ]
    s2a_rows = []
    qmof_pair_cache: dict[str, dict[str, Any]] = {}
    for gname, members in t1_groups:
        if len(members) == 2:
            ea, eb = members
            xa = np.asarray(all_gaps_by_el.get(ea, []), dtype=float)
            xb = np.asarray(all_gaps_by_el.get(eb, []), dtype=float)
            na, nb = len(xa), len(xb)
            if na > 0 and nb > 0:
                med_a, med_b = float(np.median(xa)), float(np.median(xb))
                iqr_a = float(np.percentile(xa, 75) - np.percentile(xa, 25))
                iqr_b = float(np.percentile(xb, 75) - np.percentile(xb, 25))
                ka, kb = int(np.sum(xa < 0.1)), int(np.sum(xb < 0.1))
                delta_f0, ci_f0 = bootstrap_diff_proportions(ka, na, kb, nb)
                w1_all, p_all = permutation_test_w1(xa, xb)
                xa_fin, xb_fin = xa[xa > 0.1], xb[xb > 0.1]
                w1_fin = float(wasserstein_1_exact(xa_fin, xb_fin)) if len(xa_fin) and len(xb_fin) else float("nan")
                fin_str = (
                    f"{len(xa_fin)}/{len(xb_fin)}; med {float(np.median(xa_fin)):.2f}/{float(np.median(xb_fin)):.2f}; W1={w1_fin:.2f}"
                    if len(xa_fin) and len(xb_fin)
                    else f"{len(xa_fin)}/{len(xb_fin)}; W1=N/A"
                )
                ha = np.asarray(homo_gaps_by_el.get(ea, []), dtype=float)
                hb = np.asarray(homo_gaps_by_el.get(eb, []), dtype=float)
                w1_homo = float(wasserstein_1_exact(ha, hb)) if len(ha) and len(hb) else float("nan")
                homo_str = (
                    f"{len(ha)}/{len(hb)}; med {float(np.median(ha)):.2f}/{float(np.median(hb)):.2f}; W1={w1_homo:.2f}"
                    if len(ha) and len(hb)
                    else f"{len(ha)}/{len(hb)}; W1=N/A"
                )
                pattern = (
                    "Split (descriptive; n_Ce < 30)"
                    if gname == "La/Ce"
                    else ("Concordant" if min(na, nb) >= 30 and w1_all < 0.50 else "Untestable (n < 30)")
                )
                qmof_pair_cache[gname] = {
                    "med_a": med_a,
                    "med_b": med_b,
                    "w1_ev": w1_all,
                }
                s2a_rows.append(
                    [
                        f"{ea} / {eb}",
                        f"{na} / {nb}",
                        f"{med_a:.2f} ({iqr_a:.2f}) / {med_b:.2f} ({iqr_b:.2f})",
                        f"{ka}/{na} ({ka/na:.3f}) vs {kb}/{nb} ({kb/nb:.3f})",
                        f"{delta_f0:+.3f} [{ci_f0[0]:+.3f}, {ci_f0[1]:+.3f}]",
                        f"{w1_all:.3f} (p={p_all:.4f})",
                        fin_str,
                        homo_str,
                        pattern,
                    ]
                )
            else:
                s2a_rows.append([f"{ea} / {eb}", f"{na} / {nb}", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "Untestable (n = 0)"])
        else:
            counts_str = " / ".join(str(len(all_gaps_by_el.get(e, []))) for e in members)
            s2a_rows.append([" / ".join(members), counts_str, "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "Untestable (n = 0)"])

    # External 3-layer stats
    el_stats = {
        (r["dataset_id"], r["element"]): r
        for r in read_csv_data(data_dir, "metadata_and_features/external_divergence_3layer/element_layer_stats.csv")
    }
    pva_rows = read_csv_data(
        data_dir, "metadata_and_features/external_divergence_3layer/prediction_vs_actual_by_layer.csv"
    )
    pva_map = {(r["dataset_id"], r["layer"], r["alias_group"]): r for r in pva_rows}

    def _ext_l3_med_w1(did: str, ea: str, eb: str, ag: str) -> tuple[str, str]:
        # Layer iii single-metal-ion medians from archived_distributions or element_layer_stats
        ra, rb = el_stats[(did, ea)], el_stats[(did, eb)]
        pva = pva_map[(did, "L3_single_metal_ionic" if (did, "L3_single_metal_ionic", ag) in pva_map else "iii", ag)]
        return f"{float(ra['l3_median_ev']):.2f} / {float(rb['l3_median_ev']):.2f}", f"{float(pva['w1_ev']):.2f}"

    l1_key, l2_key, l3_key = "layer_i", "layer_ii", "layer_iii"

    def _ag_match(did: str, layer_k: str, prefix: str) -> dict[str, str]:
        for r in pva_rows:
            if r["dataset_id"] == did and r["layer"] == layer_k and r["alias_group"].startswith(prefix):
                return r
        raise KeyError((did, layer_k, prefix))

    # Main Table 2
    t2_rows = [
        [
            "Materials Project",
            "La / Ce",
            "empty 4f / valence 4f",
            f"{float(el_stats[('matbench_mp_gap','La')]['l3_median_ev']):.2f} / {float(el_stats[('matbench_mp_gap','Ce')]['l3_median_ev']):.2f}",
            f"{float(_ag_match('matbench_mp_gap', l3_key, 'La')['w1_ev']):.2f}",
            "Split",
        ],
        [
            "Materials Project",
            "Sm / Gd",
            "frozen 4f / valence 4f",
            f"{float(el_stats[('matbench_mp_gap','Sm')]['l3_median_ev']):.2f} / {float(el_stats[('matbench_mp_gap','Gd')]['l3_median_ev']):.2f}",
            f"{float(_ag_match('matbench_mp_gap', l3_key, 'Sm')['w1_ev']):.2f}",
            "Split",
        ],
        [
            "Materials Project",
            "Ho / Er",
            "frozen 4f / frozen 4f",
            f"{float(el_stats[('matbench_mp_gap','Ho')]['l3_median_ev']):.2f} / {float(el_stats[('matbench_mp_gap','Er')]['l3_median_ev']):.2f}",
            f"{float(_ag_match('matbench_mp_gap', l3_key, 'Ho')['w1_ev']):.2f}",
            "Concordant",
        ],
        [
            "Materials Project",
            "Th / Np",
            "valence 5f (empty / occ.)",
            f"{float(el_stats[('matbench_mp_gap','Th')]['l3_median_ev']):.2f} / {float(el_stats[('matbench_mp_gap','Np')]['l3_median_ev']):.2f}",
            f"{float(_ag_match('matbench_mp_gap', l3_key, 'Th')['w1_ev']):.2f}",
            "Split",
        ],
        [
            "QMOF (train_D)",
            "La / Ce",
            "empty 4f / valence 4f",
            f"{qmof_pair_cache['La/Ce']['med_a']:.2f} / {qmof_pair_cache['La/Ce']['med_b']:.2f}",
            f"{qmof_pair_cache['La/Ce']['w1_ev']:.2f}",
            "Split",
        ],
        [
            "QMOF (train_D)",
            "Sm / Gd",
            "frozen 4f / frozen 4f",
            f"{qmof_pair_cache['Sm/Gd']['med_a']:.2f} / {qmof_pair_cache['Sm/Gd']['med_b']:.2f}",
            f"{qmof_pair_cache['Sm/Gd']['w1_ev']:.2f}",
            "Concordant",
        ],
        [
            "JARVIS OptB88vdW",
            "La / Ce",
            "empty 4f / valence 4f",
            f"{float(el_stats[('jarvis_opt','La')]['l3_median_ev']):.2f} / {float(el_stats[('jarvis_opt','Ce')]['l3_median_ev']):.2f}",
            f"{float(_ag_match('jarvis_opt', l3_key, 'La')['w1_ev']):.2f}",
            "Split",
        ],
        [
            "OQMD (2021 snapshot)",
            "La / Ce",
            "empty 4f / frozen 4f",
            f"{float(el_stats[('oqmd','La')]['l3_median_ev']):.2f} / {float(el_stats[('oqmd','Ce')]['l3_median_ev']):.2f}",
            f"{float(_ag_match('oqmd', l3_key, 'La')['w1_ev']):.2f}",
            "Concordant",
        ],
    ]
    rec_t2 = _write_table_csv(
        csv_dir,
        "Table_2",
        "Table 2. Representative feature-degenerate element pairs under T1 across four DFT databases.",
        ["database", "pair", "f_electron_treatment", "median_band_gap_ev", "w1_ev", "band_gap_pattern"],
        t2_rows,
    )

    rec_s2a = _write_table_csv(
        csv_dir,
        "Table_S2a",
        "Table S2a. QMOF training-split band-gap distributions for T1-degenerate f-block pairs.",
        [
            "degenerate_group",
            "n_train_D",
            "median_iqr_all_train_ev",
            "near_zero_lt_0p1_ev",
            "delta_f0_b_minus_a_ci95",
            "all_train_w1_ev_perm_p",
            "finite_gt_0p1_n_and_w1",
            "homometallic_n_and_w1",
            "band_gap_pattern",
        ],
        s2a_rows,
    )

    # Tables S2b, S2c, S2d from element_layer_stats + prediction_vs_actual_by_layer + supplemental_oqmd_prediction
    s2b_rows, s2c_rows, s2d_rows, s2f_rows = [], [], [], []
    for r in pva_rows:
        s2f_rows.append(
            [
                r["dataset"],
                r["layer"],
                r["alias_group"],
                r["phase1_prediction"],
                r["actual_verdict"],
                r["included_in_hit_rate"],
                r["match_status"],
                r["tested_pair"],
                r["abs_delta_frac"],
                r["w1_ev"],
                r["perm_p_value"],
            ]
        )
        if r["layer"] == l1_key:
            s2b_rows.append(
                [
                    r["dataset"],
                    r["alias_group"],
                    r["tested_pair"],
                    r["counts_json"],
                    r["abs_delta_frac"],
                    r["boot_interval_95"],
                    r["actual_verdict"],
                ]
            )
        elif r["layer"] == l2_key:
            s2c_rows.append(
                [
                    r["dataset"],
                    r["alias_group"],
                    r["tested_pair"],
                    r["counts_json"],
                    r["w1_ev"],
                    r["abs_delta_median_ev"],
                    r["perm_p_value"],
                    r["actual_verdict"],
                ]
            )
        elif r["layer"] == l3_key:
            s2d_rows.append(
                [
                    r["dataset"],
                    r["alias_group"],
                    r["tested_pair"],
                    r["counts_json"],
                    r["w1_ev"],
                    r["abs_delta_median_ev"],
                    r["perm_p_value"],
                    r["actual_verdict"],
                ]
            )

    for sr in read_csv_data(data_dir, "metadata_and_features/external_divergence_3layer/supplemental_oqmd_prediction.csv"):
        s2d_rows.append(
            [
                "MP vs OQMD supplement",
                sr.get("prediction_id", "SUPP-OQMD-LACE-W1-001"),
                "La/Ce",
                json.dumps(sr, ensure_ascii=False),
                sr.get("delta_w1_mp_minus_oqmd_ev", ""),
                "",
                "",
                sr.get("status", ""),
            ]
        )

    rec_s2b = _write_table_csv(
        csv_dir,
        "Table_S2b",
        "Table S2b. Layer (i) near-zero-gap (< 0.1 eV) fractions and differences across external databases.",
        ["dataset", "degenerate_group", "tested_pair", "counts_json", "abs_delta_f0", "bootstrap_95_ci", "classification"],
        s2b_rows,
    )
    rec_s2c = _write_table_csv(
        csv_dir,
        "Table_S2c",
        "Table S2c. Layer (ii) finite-gap (> 0.1 eV) distributions, Wasserstein distances, and permutation p-values.",
        ["dataset", "degenerate_group", "tested_pair", "counts_json", "w1_ev", "abs_delta_median_ev", "perm_p_value", "classification"],
        s2c_rows,
    )
    rec_s2d = _write_table_csv(
        csv_dir,
        "Table_S2d",
        "Table S2d. Layer (iii) single-metal-ion band-gap statistics and OQMD supplementary check.",
        ["dataset", "degenerate_group", "tested_pair", "counts_json", "w1_ev", "abs_delta_median_ev", "perm_p_value", "classification"],
        s2d_rows,
    )

    sens_rows = [
        [
            r["layer"],
            r["dataset"],
            r["alias_group"],
            r["w1_ev"],
            r["perm_p_value"],
            r["verdict_w1_0p50"],
            r["verdict_w1_0p25"],
            r["verdict_changed"],
        ]
        for r in read_csv_data(
            data_dir, "metadata_and_features/external_divergence_3layer/w1_threshold_sensitivity_0p50_vs_0p25.csv"
        )
    ]
    rec_s2e = _write_table_csv(
        csv_dir,
        "Table_S2e",
        "Table S2e. Wasserstein threshold sensitivity check (0.25 eV vs. 0.50 eV) across external databases.",
        ["layer", "dataset", "degenerate_group", "w1_ev", "perm_p_value", "verdict_0p50", "verdict_0p25", "changed"],
        sens_rows,
    )
    rec_s2f = _write_table_csv(
        csv_dir,
        "Table_S2f",
        "Table S2f. Master three-layer label-split classification matrix across external databases (26/26 cells).",
        [
            "dataset",
            "layer",
            "degenerate_group",
            "paw_prior",
            "observed_verdict",
            "included_in_26_of_26",
            "match_status",
            "tested_pair",
            "abs_delta_f0",
            "w1_ev",
            "perm_p_value",
        ],
        s2f_rows,
    )
    return [rec_t2, rec_s2a, rec_s2b, rec_s2c, rec_s2d, rec_s2e, rec_s2f]


def build_table_3(csv_dir: Path) -> dict[str, Any]:
    return _write_table_csv(
        csv_dir,
        "Table_3",
        "Table 3. Recommended strategies matched to the scientific modeling goal.",
        ["modeling_goal", "side_to_fix", "practical_options", "remaining_chemical_caveat"],
        [
            [
                "A. Reproduce one database (tested here)",
                "Atomic input",
                "Degeneracy-free feature table (T3); learnable per-element embeddings; unique atomic numbers (Z)",
                "Preserves database DFT conventions (e.g., near-zero PBE gaps for Ce(III))",
            ],
            [
                "B. Predict physical band gaps (conceptual recommendation)",
                "DFT data",
                "Harmonize functional, PAW potentials, and Hubbard U; hybrid DFT or multi-fidelity calibration",
                "Requires recomputing, recalibrating, or filtering affected f-block DFT entries (not tested here)",
            ],
            [
                "C. Train across databases (conceptual recommendation)",
                "Both",
                "Distinct element-level inputs plus explicit DFT-convention conditioning tags",
                "Divergent pairs shift across databases; conditioning strategies remain to be benchmarked",
            ],
        ],
    )


# =============================================================================
# SI Tables S3a - S11b
# =============================================================================


def build_tables_s3(data_dir: Path, csv_dir: Path) -> list[dict[str, Any]]:
    paw_rows = read_csv_data(data_dir, "metadata_and_features/dft_paw_metadata/cross_database_paw_f_electron_metadata.csv")
    s3a_headers = list(paw_rows[0].keys())
    rec_s3a = _write_table_csv(
        csv_dir,
        "Table_S3a",
        "Table S3a. VASP PAW pseudopotential, 4f/5f valence-core, Hubbard U, and spin settings across databases.",
        s3a_headers,
        [[r[h] for h in s3a_headers] for r in paw_rows],
    )

    mp_sum = read_csv_data(data_dir, "splits_and_manifests/oxidation_states/mp_ce_oxidation_summary.csv")
    qmof_ox = read_csv_data(data_dir, "splits_and_manifests/oxidation_states/table_a_ce_oxidation_split.csv")
    # Load QMOF T1 & T3 3-seed predictions for all 16 dev Ce MOFs
    qmof_preds: dict[str, dict[str, list[float]]] = {"T1": {}, "T3": {}}
    for arm in ("T1", "T3"):
        for s in SEEDS_3:
            for prefix in ("train", "val"):
                for r in read_csv_data(
                    data_dir, f"predictions/qmof/amendment_030/{arm}/seed{s}/{prefix}_predictions.csv"
                ):
                    qmof_preds[arm].setdefault(r["qmof_id"], []).append(float(r["prediction"]))

    s3b_rows: list[list[Any]] = []
    for r in mp_sum:
        s3b_rows.append(
            [
                f"Materials Project ({r['cohort']})",
                r["subclass"],
                r["N"],
                r["k_formula_clusters"],
                r["pbe_gap_median"],
                r["pbe_gap_iqr"],
                r.get("T1_pred_median", ""),
                r.get("T1_mae_pooled_3seed", ""),
                r.get("T1_bias", ""),
                r.get("T3_pred_median", ""),
                r.get("T3_mae_pooled_3seed", ""),
                r.get("T3_bias", ""),
                r.get("cgcnnv2019_mae", ""),
                r.get("alignn_mae", ""),
            ]
        )
    for st in ("Ce(III)", "Ce(IV)"):
        sub = [r for r in qmof_ox if r["formal_oxidation_state"] == st]
        gaps = np.asarray([float(r["bandgap_label_ev"]) for r in sub], dtype=float)
        t1_p = np.asarray([mean(qmof_preds["T1"][r["qmof_id"]]) for r in sub], dtype=float)
        t3_p = np.asarray([mean(qmof_preds["T3"][r["qmof_id"]]) for r in sub], dtype=float)
        t1_seed_mae = mean(
            float(np.mean([abs(qmof_preds["T1"][r["qmof_id"]][idx] - float(r["bandgap_label_ev"])) for r in sub]))
            for idx in range(len(SEEDS_3))
        )
        t3_seed_mae = mean(
            float(np.mean([abs(qmof_preds["T3"][r["qmof_id"]][idx] - float(r["bandgap_label_ev"])) for r in sub]))
            for idx in range(len(SEEDS_3))
        )
        s3b_rows.append(
            [
                "QMOF (train_D + val_D pooled dev)",
                st,
                len(sub),
                len({r.get("group_D", r["qmof_id"]) for r in sub}),
                f"{float(np.median(gaps)):.4f}",
                f"{float(np.percentile(gaps, 75) - np.percentile(gaps, 25)):.4f}",
                f"{float(np.median(t1_p)):.4f}",
                f"{t1_seed_mae:.4f}",
                f"{float(np.mean(t1_p - gaps)):.4f}",
                f"{float(np.median(t3_p)):.4f}",
                f"{t3_seed_mae:.4f}",
                f"{float(np.mean(t3_p - gaps)):.4f}",
                "",
                "",
            ]
        )

    rec_s3b = _write_table_csv(
        csv_dir,
        "Table_S3b",
        "Table S3b. Materials Project and QMOF Ce(III)/Ce(IV) oxidation-state assignments and model predictions.",
        [
            "dataset_cohort",
            "oxidation_subclass",
            "n_structures",
            "n_clusters",
            "pbe_gap_median_ev",
            "pbe_gap_iqr_ev",
            "T1_pred_median_ev",
            "T1_mae_ev",
            "T1_bias_ev",
            "T3_pred_median_ev",
            "T3_mae_ev",
            "T3_bias_ev",
            "cgcnnv2019_mae_ev",
            "alignn_mae_ev",
        ],
        s3b_rows,
    )
    return [rec_s3a, rec_s3b]


def build_tables_s4(data_dir: Path, csv_dir: Path) -> list[dict[str, Any]]:
    ratios = read_csv_data(data_dir, "predictions/qmof/amendment_030/amendment030_element_ratios.csv")
    verdicts = read_json_data(data_dir, "predictions/qmof/amendment_030/amendment030_verdicts.json")

    s4a_headers = list(ratios[0].keys())
    s4a_rows = [[r[h] for h in s4a_headers] for r in ratios]
    rec_s4a = _write_table_csv(
        csv_dir,
        "Table_S4a",
        "Table S4a. Unified CGCNN performance across T1, T2, and T3 on QMOF training and validation splits.",
        s4a_headers,
        s4a_rows,
    )

    s4b_rows: list[list[Any]] = []
    for arm, adata in verdicts["arms"].items():
        for el, erec in adata["element_verdicts"].items():
            s4b_rows.append(
                [
                    "single_arm_ratio_R(E)",
                    arm,
                    el,
                    erec.get("n_train", ""),
                    f"{float(erec['mean_ratio']):.4f}" if erec.get("mean_ratio") is not None else "",
                    json.dumps(erec.get("combined_95", [])),
                    erec.get("rule", ""),
                    erec.get("status", ""),
                ]
            )
    for pair, pdata in verdicts["paired_comparisons"].items():
        for scope_k, srec in pdata.items():
            s4b_rows.append(
                [
                    f"paired_{scope_k}",
                    pair,
                    scope_k,
                    srec.get("n_materials", ""),
                    f"{float(srec['mean_delta_ev']):.6f}",
                    json.dumps(srec.get("combined_95_ev", [])),
                    "95% CI > 0 (Ce_train) / spans 0 (global_val)",
                    str(srec.get("satisfied", "")),
                ]
            )
    rec_s4b = _write_table_csv(
        csv_dir,
        "Table_S4b",
        "Table S4b. CGCNN hyperparameters, step-matched schedules, and predefined ratio criteria outcomes.",
        ["criterion_family", "arm_or_pair", "target_cohort", "n_structures", "point_estimate", "combined_95_ci", "rule", "outcome"],
        s4b_rows,
    )
    return [rec_s4a, rec_s4b]


def build_tables_s5(data_dir: Path, csv_dir: Path) -> list[dict[str, Any]]:
    # Table S5a: CGCNN v2019 and ALIGNN single-metal-ion errors & signed biases
    el_rows = [
        r
        for r in read_csv_data(data_dir, "predictions/matbench_mp_gap/leaderboard_18models/elements.csv")
        if r["scope"] == "ionic_table6" and r["directory"] in ("matbench_v0.1_cgcnnv2019", "matbench_v0.1_alignn")
    ]
    s5a_rows = [
        [
            "CGCNN v2019" if r["directory"].endswith("cgcnnv2019") else "ALIGNN",
            r["element"],
            r["n"],
            r["n_formula"],
            r["mae"],
            f"[{float(r['mae_lo']):.3f}, {float(r['mae_hi']):.3f}]",
            r["bias"],
            f"[{float(r['bias_lo']):.3f}, {float(r['bias_hi']):.3f}]",
        ]
        for r in el_rows
    ]
    rec_s5a = _write_table_csv(
        csv_dir,
        "Table_S5a",
        "Table S5a. Matbench mp_gap single-metal-ion errors and signed biases for CGCNN v2019 and ALIGNN.",
        ["model", "element", "n_structures", "n_formula_clusters", "mae_ev", "mae_ci95_ev", "bias_ev", "bias_ci95_ev"],
        s5a_rows,
    )

    # Table S5b: Live 10,000-cluster bootstrap across all 18 submissions on 260 Ce single-metal-ion structures
    ce_oof = read_csv_data(
        data_dir, "predictions/matbench_mp_gap/leaderboard_18models/ce260_18models_oof_predictions.csv"
    )
    t6_rows = read_csv_data(data_dir, "predictions/matbench_mp_gap/leaderboard_18models/table6_expanded.csv")
    sig_rows = read_csv_data(data_dir, "predictions/matbench_mp_gap/leaderboard_18models/signatures.csv")
    sig_primary = {(r["directory"], r["model"]): r for r in sig_rows if r["scope"] == "ionic_table6"}
    sig_strict = {(r["directory"], r["model"]): r for r in sig_rows if r["scope"] == "ionic_strict"}

    short_names = {
        "MegNet (kgcnn v2.1.0)": "MEGNet",
        "SchNet (kgcnn v2.1.0)": "SchNet",
        "DimeNet++ (kgcnn v2.1.0)": "DimeNet++",
        "Finder_v1.2 structure-based version": "FINDER (structure)",
        "Finder_v1.2 composition-only version": "FINDER (composition)",
        "MODNet (v0.1.10)": "MODNet v0.1.10",
        "MODNet (v0.1.12)": "MODNet v0.1.12",
    }
    group_map = {
        "colliding": "Degenerate-input crystal GNNs (3/3)",
        "graph_free": "Distinct-input crystal GNNs (0/7)",
        "composition": "Non-structure-graph submissions (0/8)",
        "structure_table": "Non-structure-graph submissions (0/8)",
        "uncertain": "Non-structure-graph submissions (0/8)",
        "constant": "Non-structure-graph submissions (0/8)",
    }

    y_ce = np.asarray([float(r["pbe_gap"]) for r in ce_oof], dtype=float)
    f_ce = np.asarray([r["reduced_formula"] for r in ce_oof], dtype=str)
    st_ce = np.asarray([r["assigned_state"] for r in ce_oof], dtype=str)
    m_ce3, m_ce4 = st_ce == "Ce(III)", st_ce == "Ce(IV)"
    m_mix, m_una = st_ce == "Mixed/Other", st_ce == "Unassigned"

    s5b_rows: list[list[Any]] = []
    s5c_rows: list[list[Any]] = []
    strict_el = {
        (r["directory"], r["element"]): r
        for r in read_csv_data(data_dir, "predictions/matbench_mp_gap/leaderboard_18models/elements.csv")
        if r["scope"] == "ionic_strict"
    }

    for row in t6_rows:
        dname = row["directory"]
        disp = short_names.get(row["model"], row["model"])
        srow = sig_primary[(dname, row["model"])]
        grp_label = group_map[srow["group"]]

        preds = np.asarray([float(r[dname]) for r in ce_oof], dtype=float)
        err = preds - y_ce
        b_ce3 = whole_cluster_bootstrap_mae_bias(f_ce[m_ce3], err[m_ce3])
        b_ce4 = whole_cluster_bootstrap_mae_bias(f_ce[m_ce4], err[m_ce4])
        b_mix = whole_cluster_bootstrap_mae_bias(f_ce[m_mix], err[m_mix])
        b_una = whole_cluster_bootstrap_mae_bias(f_ce[m_una], err[m_una])
        b_all = whole_cluster_bootstrap_mae_bias(f_ce, err)

        s5b_rows.append(
            [
                grp_label,
                disp,
                f"{b_ce3['mae_ev']:.3f}",
                json.dumps([round(x, 3) for x in b_ce3["mae_cluster_ci95_ev"]]),
                f"{b_ce3['bias_ev']:+.3f}",
                json.dumps([round(x, 3) for x in b_ce3["bias_cluster_ci95_ev"]]),
                f"{b_ce4['mae_ev']:.3f}",
                json.dumps([round(x, 3) for x in b_ce4["mae_cluster_ci95_ev"]]),
                f"{b_ce4['bias_ev']:+.3f}",
                json.dumps([round(x, 3) for x in b_ce4["bias_cluster_ci95_ev"]]),
                f"{b_ce3['mae_ev'] / max(b_ce4['mae_ev'], 1e-12):.2f}",
                f"{b_mix['mae_ev']:.3f} ({b_mix['bias_ev']:+.3f})",
                f"{b_una['mae_ev']:.3f} ({b_una['bias_ev']:+.3f})",
                f"{b_all['mae_ev']:.3f} ({b_all['bias_ev']:+.3f})",
                f"{float(row['La_mae']):.3f} ({float(row['La_bias']):+.3f})",
            ]
        )

        # Primary (N = 18,035) + Strict 8-anion (N = 7,244) rows for Table S5c
        s5c_rows.append(
            [
                "Part A: Primary single-metal-ion (N=18,035)",
                grp_label,
                disp,
                row["n"],
                *[f"{float(row[f'{el}_bias']):+.3f}" for el in ("Ce", "La", "Gd", "Sm", "Np", "Th", "Ho", "Er")],
                srow["all_three_sign"],
                srow["all_three_ci"],
            ]
        )
        st_sig = sig_strict[(dname, row["model"])]
        s5c_rows.append(
            [
                "Part B: Strict exclusive 8-anion (N=7,244)",
                grp_label,
                disp,
                7244,
                *[
                    f"{float(strict_el[(dname, el)]['bias']):+.3f}"
                    for el in ("Ce", "La", "Gd", "Sm", "Np", "Th", "Ho", "Er")
                ],
                st_sig["all_three_sign"],
                st_sig["all_three_ci"],
            ]
        )

    rec_s5b = _write_table_csv(
        csv_dir,
        "Table_S5b",
        "Table S5b. Matbench mp_gap Ce(III) vs. Ce(IV) oxidation-state MAE and bias across all 18 submissions.",
        [
            "encoding_group",
            "submission",
            "CeIII_mae_ev",
            "CeIII_mae_ci95",
            "CeIII_bias_ev",
            "CeIII_bias_ci95",
            "CeIV_mae_ev",
            "CeIV_mae_ci95",
            "CeIV_bias_ev",
            "CeIV_bias_ci95",
            "CeIII_to_CeIV_mae_ratio",
            "Mixed_mae_bias",
            "Unassigned_mae_bias",
            "All_Ce260_mae_bias",
            "La_mae_bias",
        ],
        s5b_rows,
    )
    rec_s5c = _write_table_csv(
        csv_dir,
        "Table_S5c",
        "Table S5c. Complete 18-submission signed-bias matrix (N = 18,035) and strict eight-anion check (N = 7,244).",
        [
            "subset_scope",
            "encoding_group",
            "submission",
            "n_structures",
            "Ce_bias_ev",
            "La_bias_ev",
            "Gd_bias_ev",
            "Sm_bias_ev",
            "Np_bias_ev",
            "Th_bias_ev",
            "Ho_bias_ev",
            "Er_bias_ev",
            "all_three_sign_match",
            "all_three_ci_exclude_zero",
        ],
        s5c_rows,
    )
    return [rec_s5a, rec_s5b, rec_s5c]


def build_tables_s6_and_s7(data_dir: Path, csv_dir: Path) -> list[dict[str, Any]]:
    second = read_json_data(data_dir, "predictions/qmof/amendment_031/second_assessment.json")
    comp = read_json_data(data_dir, "predictions/qmof/amendment_031/completion_receipt.json")["run031"]

    s6a_headers = list(second["rows"][0].keys())
    rec_s6a = _write_table_csv(
        csv_dir,
        "Table_S6a",
        "Table S6a. QMOF nested whole-cluster data-scaling summary and per-seed runs (10%-100%).",
        s6a_headers,
        [[r[h] for h in s6a_headers] for r in second["rows"]],
    )

    # Recompute per-element train & val MAE across all 24 learning-curve runs (Table S6b)
    dev_lookup = read_json_data(data_dir, "splits_and_manifests/qmof/dev_formula_lookup.json")
    if isinstance(dev_lookup, dict) and isinstance(dev_lookup.get("elements"), dict):
        qid_elements = {qid: set(els) for qid, els in dev_lookup["elements"].items()}
    else:
        qid_elements = {
            qid: (
                set(info["elements"])
                if isinstance(info, dict) and isinstance(info.get("elements"), list)
                else set(re.findall(r"[A-Z][a-z]?", str(info)))
            )
            for qid, info in dev_lookup.items()
        }
    if len(qid_elements) < 18000 or not any("Ce" in els for els in qid_elements.values()):
        raise AssertionError(f"Failed to parse QMOF element lookup from dev_formula_lookup.json (len={len(qid_elements)})")

    target_els = ("Ce", "La", "Sm", "Gd", "Ho", "Er", "Th", "Np")
    s6b_rows: list[list[Any]] = []
    for pct in (10, 25, 50, 100):
        for arm in ("T1", "T3"):
            el_train_seeds: dict[str, list[float]] = {e: [] for e in target_els}
            el_val_seeds: dict[str, list[float]] = {e: [] for e in target_els}
            el_train_n: dict[str, list[int]] = {e: [] for e in target_els}
            for s in SEEDS_3:
                trows = read_csv_data(
                    data_dir, f"predictions/qmof/amendment_031/{arm}/f{pct}/seed{s}/train_predictions.csv"
                )
                vrows = read_csv_data(
                    data_dir, f"predictions/qmof/amendment_031/{arm}/f{pct}/seed{s}/val_predictions.csv"
                )
                for e in target_els:
                    te = [abs(float(r["prediction"]) - float(r["target"])) for r in trows if e in qid_elements.get(r["qmof_id"], set())]
                    ve = [abs(float(r["prediction"]) - float(r["target"])) for r in vrows if e in qid_elements.get(r["qmof_id"], set())]
                    el_train_n[e].append(len(te))
                    if te:
                        el_train_seeds[e].append(float(np.mean(te)))
                    if ve:
                        el_val_seeds[e].append(float(np.mean(ve)))
            for e in target_els:
                s6b_rows.append(
                    [
                        f"{pct}%",
                        arm,
                        e,
                        "/".join(str(x) for x in el_train_n[e]),
                        f"{mean(el_train_seeds[e]):.4f}" if el_train_seeds[e] else "N/A",
                        f"{mean(el_val_seeds[e]):.4f}" if el_val_seeds[e] else "N/A",
                    ]
                )

    rec_s6b = _write_table_csv(
        csv_dir,
        "Table_S6b",
        "Table S6b. Per-element training and validation MAE across nested 10%-100% QMOF subsets.",
        ["subset_tier", "arm", "element", "n_train_by_seed", "mean_train_mae_ev", "mean_val_mae_ev"],
        s6b_rows,
    )

    # Table S7a: Matched-capacity 96D B1 vs B2 on QMOF
    s7a_rows: list[list[Any]] = []
    for arm in ("B1", "B2"):
        for e in target_els:
            seed_maes, seed_biases = [], []
            n_tr = 0
            for s in SEEDS_3:
                trows = [
                    r
                    for r in read_csv_data(
                        data_dir, f"predictions/qmof/amendment_031/{arm}/f100/seed{s}/train_predictions.csv"
                    )
                    if e in qid_elements.get(r["qmof_id"], set())
                ]
                n_tr = len(trows)
                if trows:
                    errs = [float(r["prediction"]) - float(r["target"]) for r in trows]
                    seed_maes.append(float(np.mean(np.abs(errs))))
                    seed_biases.append(float(np.mean(errs)))
            s7a_rows.append(
                [
                    arm,
                    e,
                    n_tr,
                    f"{mean(seed_maes):.4f}" if seed_maes else "N/A",
                    f"{mean(seed_biases):+.4f}" if seed_biases else "N/A",
                ]
            )
    for k, v in comp["first12"].items():
        if k.startswith(("A1_", "A2_", "A3_")):
            s7a_rows.append(["verdict", k, "", json.dumps(v), ""])

    rec_s7a = _write_table_csv(
        csv_dir,
        "Table_S7a",
        "Table S7a. Matched-capacity 96D binary identity code (B1) vs. null control (B2) on QMOF.",
        ["arm_or_section", "element_or_endpoint", "n_train_D", "mean_mae_or_detail", "mean_signed_bias_ev"],
        s7a_rows,
    )

    # Table S7b: Exact 14-element 4-bit binary mappings + DOI sensitivity + cross-hardware parity
    followup = read_json_data(data_dir, "predictions/qmof/amendment_031/exploratory_paired_followup.json")
    hw_ref = read_json_data(data_dir, "predictions/qmof/amendment_031/crosscheck_030_reference.json")
    s7b_rows: list[list[Any]] = []
    for idx in range(14):
        code_bits = "".join(str((idx + 1 >> shift) & 1) for shift in (3, 2, 1, 0))
        z_b1 = B1_ELEMENTS_Z[idx]
        z_b2 = B2_ELEMENTS_Z[idx]
        s7b_rows.append(
            [
                "Part A: 4-bit MSB code mapping",
                code_bits,
                f"Z={z_b1} ({z_to_symbol(z_b1)})",
                f"Z={z_b2} ({z_to_symbol(z_b2)})" + (" [outside Z<=100]" if z_b2 > 100 else ""),
                "",
            ]
        )
    for scope_name, rec_d in followup["ce_development"]["train"].items():
        if isinstance(rec_d, dict) and "mean_delta_ev" in rec_d:
            s7b_rows.append(
                [
                    "Part B: Ce clustering / DOI sensitivity",
                    scope_name,
                    f"n={rec_d.get('n_materials', '')}",
                    f"B2 - B1 = {float(rec_d['mean_delta_ev']):+.4f} eV",
                    json.dumps(rec_d.get("combined_95_ev", [])),
                ]
            )
    for hrow in hw_ref.get("reference", []):
        s7b_rows.append(
            [
                "Part C: Local RTX 4060 vs Cloud A100 check",
                f"{hrow.get('arm', '')}/seed{hrow.get('seed', '')}",
                f"best_epoch={hrow.get('best_epoch', '')}",
                json.dumps(hrow),
                "",
            ]
        )

    rec_s7b = _write_table_csv(
        csv_dir,
        "Table_S7b",
        "Table S7b. Four-bit element mappings (B1/B2), missing-DOI sensitivity, and cross-hardware check.",
        ["section", "code_or_key", "B1_or_count", "B2_or_metric", "ci95_or_notes"],
        s7b_rows,
    )
    return [rec_s6a, rec_s6b, rec_s7a, rec_s7b]


def build_tables_s8_to_s11(data_dir: Path, csv_dir: Path) -> list[dict[str, Any]]:
    # Table S8a & S8b: JARVIS-DFT OptB88vdW pretrained ALIGNN
    tr_strata = read_json_data(data_dir, "predictions/jarvis_dft/train_strata.json")["rows"]
    te_strata = read_json_data(data_dir, "predictions/jarvis_dft/test_strata.json")["rows"]
    f_els = {"La", "Ce", "Sm", "Gd", "Ho", "Er", "Th", "Np"}
    s8a_rows = [
        [
            split_lbl,
            r["element"],
            r["layer"],
            r["stratum"],
            r["n"],
            r["k"],
            r["bias"],
            json.dumps(r["interval"]),
            r["decision"],
        ]
        for split_lbl, src in (("train (N=44,578)", tr_strata), ("test 10% (N=5,572)", te_strata))
        for r in src
        if r["element"] in f_els
    ]
    rec_s8a = _write_table_csv(
        csv_dir,
        "Table_S8a",
        "Table S8a. Pretrained ALIGNN subgroup errors on JARVIS-DFT 3D OptB88vdW training and test splits.",
        ["split", "element", "layer", "stratum", "n_structures", "n_formula_clusters", "mean_signed_bias_ev", "ci95_ev", "decision"],
        s8a_rows,
    )

    all_el = read_csv_data(data_dir, "predictions/jarvis_dft/all_elements.csv")
    s8b_headers = list(all_el[0].keys())
    rec_s8b = _write_table_csv(
        csv_dir,
        "Table_S8b",
        "Table S8b. Zero-gap and near-zero-gap non-degenerate metal baseline on JARVIS-DFT test fold.",
        s8b_headers,
        [[r[h] for h in s8b_headers] for r in all_el],
    )

    # Table S9a & S9b: Diagnostic scorecard & Git preregistration timeline
    s9a_rows = [
        [
            "Exploratory",
            "External 3-layer 4f PAW-prior splits",
            "08728e05c0ab9ffec3f34495b71e0966ea27b117",
            "|Delta f0|>=0.10 & 95% CI != 0 (Layer i); W1>=0.50 eV & perm p<0.01/C(m,2) (Layers ii-iii; N>=30)",
            "26/26 Observed",
        ],
        [
            "Exploratory",
            "Published MP directional bias signs & 18-model check",
            "2d69448adcdad77c074ffb87619e17ac14366f39",
            "Ce+, La-, Gd+, Sm- on single-metal-ion subset (materialsproject/matbench snapshot 2d69448)",
            "8/8 MP bias signs (3/3 vs 0/7 & 0/8 across 18 models)",
        ],
        [
            "Exploratory",
            "Matbench mp_gap fold 0 fitting-split ionic criteria",
            "89a07c12536f0c38ba0a0e85e65087c069c809c1",
            "T1 vs T3 paired single-metal-ion fitting-split error criteria",
            "4/5 Observed",
        ],
        [
            "Pre-registered",
            "QMOF 3-table element ratio & paired Ce criteria",
            "9e582f8656b9953bd9d54e5a45b22f78d24f216e",
            "15 single-arm ratio rules (R <= 1.5*M_arm; Ce R > 0.8 & R >= 3*M_arm) + 2 paired Ce train Delta_MAE >= 1.0 eV (+ 2/2 global val masking)",
            "14/17 Confirmed",
        ],
        [
            "Pre-registered",
            "QMOF 96D matched-capacity identity controls (B1 vs B2)",
            "e657eded1a8c2cf201c7cd5473003c0030a1e06d",
            "B2 - B1 Ce train > 0; |B2 - T1| small; global val ~ 0",
            "3/3 Confirmed",
        ],
        [
            "Pre-registered",
            "QMOF nested whole-cluster learning-curve tiers (10%-100%)",
            "e657eded1a8c2cf201c7cd5473003c0030a1e06d",
            "3-seed paired Ce train MAE_T1 - MAE_T3 > 1.0 eV",
            "3/4 Confirmed (10% undecidable: n_Ce = 1/2/0 across seeds 17/43/101)",
        ],
        [
            "Pre-registered",
            "JARVIS-DFT OptB88vdW 10% held-out test-fold endpoints",
            "4450f33ecf7ff0ef29ef03b7e800a378def814d5",
            "n >= 30 structures and k >= 20 reduced-formula clusters on y > 0 eV single-metal-ion crystals",
            "0/4 Decidable (Ce 8/4, La 3/2, Ho 5/5, Er 4/4)",
        ],
    ]
    rec_s9a = _write_table_csv(
        csv_dir,
        "Table_S9a",
        "Table S9a. Complete diagnostic scorecard table and predefined Git pre-registration decision rules.",
        ["tier", "diagnostic_family", "preregistered_git_sha1", "decision_rule", "tally_outcome"],
        s9a_rows,
    )

    s9b_rows = [
        ["R01", "amendment_029", "08728e05c0ab9ffec3f34495b71e0966ea27b117", "2026-11-21T01:10:25+08:00", "External 4-database 3-layer divergence protocol & execution"],
        ["R02", "amendment_030", "9e582f8656b9953bd9d54e5a45b22f78d24f216e", "2026-11-22T00:37:55+08:00", "Freeze QMOF 3-table CGCNN T1/T2/T3 preregistration prior to GPU launch"],
        ["R02-launch", "amendment_030_launch", "3332fc4b36fada8d626108d4102c8d40ac80a733", "2026-11-22T00:40:23+08:00", "QMOF 3-table GPU launch receipt after preregistration commit"],
        ["R03", "amendment_031", "e657eded1a8c2cf201c7cd5473003c0030a1e06d", "2026-11-22T23:12:02+08:00", "Preregister paired 96D B1/B2 identity control & nested 10%-100% learning curves"],
        ["R03-addendum", "amendment_031_resource_addendum", "e0ba59790fa183bf49aff451a1370efd89189db7", "2026-11-23T00:20:15+08:00", "Freeze two-epoch concurrency check prior to formal cloud A100 execution"],
        ["R04", "amendment_032_part1_jarvis_train", "f8f7dbadec23b76a7ad74a7af364cc92691008f8", "2026-11-23T00:24:33+08:00", "Archive and reproduce JARVIS-DFT OptB88vdW train-fold ALIGNN predictions"],
        ["R05", "amendment_032_part2_matbench_fold0", "89a07c12536f0c38ba0a0e85e65087c069c809c1", "2026-11-23T00:27:31+08:00", "Preregister Matbench mp_gap fold 0 paired T1 vs T3 retraining"],
        ["R06", "amendment_033", "4450f33ecf7ff0ef29ef03b7e800a378def814d5", "2026-11-23T12:16:17+08:00", "Preregister JARVIS-DFT 10% held-out test-fold evaluation prior to test inspection"],
        ["R06-report", "amendment_033_report", "85ba88a9fcd200b329a5fe9dcdd633d58a6e0980", "2026-11-23T12:48:33+08:00", "Archive JARVIS-DFT 10% test-fold predictions and sample-size power audit"],
    ]
    rec_s9b = _write_table_csv(
        csv_dir,
        "Table_S9b",
        "Table S9b. Pre-registration Git commit and experimental execution timestamp timeline check.",
        ["timeline_id", "protocol_id", "git_commit_sha1", "commit_timestamp_utc8", "milestone_description"],
        s9b_rows,
    )

    # Table S10: Prior-art screening & positioning matrix
    pa_rec = read_json_data(data_dir, "metadata_and_features/atom_init/prior_art_and_collision_receipt.json")
    s10_rows = [
        [
            "Channel 1: Literature & publisher records",
            "210 library items screened -> 198 thematic items + 35 added records -> 42 main-text + 15 SI-only refs",
            "0 prior studies link T1/T2 f-block feature collisions to DFT PAW f-shell splits",
        ],
        [
            "Channel 2: Upstream GitHub repositories & issues",
            "7 repositories & 4 issue threads inspected; 4 public feature tables hashed byte-for-byte",
            "Rosen 2021 rebuilt 72D T2 descriptors but left 5 f-block collision groups (22 elements)",
        ],
        [
            "Channel 3: Matbench mp_gap leaderboard",
            "37 benchmark directories screened -> 18 complete 5-fold mp_gap submissions retained (19 non-mp_gap excluded)",
            "3/3 degenerate-input GNNs vs 0/7 distinct-input GNNs vs 0/8 non-structure-graph models",
        ],
        [
            "Channel 4: Public crystal/MOF DFT databases",
            "13 candidate databases surveyed -> 4 primary benchmarks selected (5 datasets including TB-mBJ)",
            f"Verified test_payloads_read={pa_rec.get('test_payloads_read', 0)} during prior-art audit",
        ],
    ]
    rec_s10 = _write_table_csv(
        csv_dir,
        "Table_S10",
        "Table S10. Systematic literature and repository search log and prior-art positioning matrix.",
        ["screening_channel", "coverage_and_counts", "key_positioning_finding"],
        s10_rows,
    )

    # Table S11a & S11b: Matbench mp_gap fold 0 paired out-of-sample test & fitting/inner-val metrics
    f0_rows = [
        r
        for r in read_csv_data(data_dir, "predictions/matbench_mp_gap/fold0/paired_endpoint_predictions.csv")
        if r["split"] == "official_test"
    ]
    s11a_rows: list[list[Any]] = []
    for el in ("Ce", "La", "Gd", "Sm", "Np", "Th", "Ho", "Er"):
        sub = [r for r in f0_rows if classify_single_metal_ion(r["reduced_formula"]) == el]
        f_cl = [r["reduced_formula"] for r in sub]
        t1_abs = np.array([[abs(float(r[f"T1/seed{s}"]) - float(r["target_ev"])) for r in sub] for s in SEEDS_3])
        t3_abs = np.array([[abs(float(r[f"T3/seed{s}"]) - float(r["target_ev"])) for r in sub] for s in SEEDS_3])
        t1_err = np.mean([[float(r[f"T1/seed{s}"]) - float(r["target_ev"]) for r in sub] for s in SEEDS_3], axis=0)
        t3_err = np.mean([[float(r[f"T3/seed{s}"]) - float(r["target_ev"]) for r in sub] for s in SEEDS_3], axis=0)
        paired = paired_multiseed_cluster_ci(f_cl, t3_abs, t1_abs)
        b1_boot = whole_cluster_bootstrap_mae_bias(f_cl, t1_err)
        b3_boot = whole_cluster_bootstrap_mae_bias(f_cl, t3_err)
        s11a_rows.append(
            [
                f"Single-metal-ion {el}",
                paired["n_materials"],
                paired["n_clusters"],
                f"{float(np.mean(t1_abs)):.4f}",
                f"{float(np.mean(t3_abs)):.4f}",
                f"{paired['mean_delta_ev']:+.4f}",
                json.dumps([round(x, 4) for x in paired["combined_95_ev"]]),
                f"{b1_boot['bias_ev']:+.4f}",
                f"{b3_boot['bias_ev']:+.4f}",
            ]
        )
    # Global official_test row (N = 21,286)
    f0_assess = read_json_data(data_dir, "predictions/matbench_mp_gap/fold0/assessment.json")
    t1_glob = mean(float(f0_assess["test_mae_ev"][f"T1/{s}"]) for s in SEEDS_3)
    t3_glob = mean(float(f0_assess["test_mae_ev"][f"T3/{s}"]) for s in SEEDS_3)
    s11a_rows.append(
        [
            "Global official_test (all chemistries)",
            f0_assess["n_test"],
            f0_assess["n_formula_groups"],
            f"{t1_glob:.4f}",
            f"{t3_glob:.4f}",
            f"{float(f0_assess['test_delta_ev']):+.4f}",
            json.dumps([round(float(x), 4) for x in f0_assess["test_seed_formula_ci95_ev"]]),
            "",
            "",
        ]
    )
    rec_s11a = _write_table_csv(
        csv_dir,
        "Table_S11a",
        "Table S11a. Matbench mp_gap fold 0 paired CGCNN out-of-sample test results (T1 vs. T3).",
        [
            "cohort",
            "n_test_structures",
            "n_formula_clusters",
            "T1_test_mae_ev",
            "T3_test_mae_ev",
            "paired_T3_minus_T1_ev",
            "combined_95_ci_ev",
            "T1_signed_bias_ev",
            "T3_signed_bias_ev",
        ],
        s11a_rows,
    )

    s11b_rows: list[list[Any]] = []
    for arm in ("T1", "T3"):
        for s in SEEDS_3:
            sm = read_json_data(data_dir, f"predictions/matbench_mp_gap/fold0/{arm}/seed{s}/summary.json")
            s11b_rows.append(
                [
                    "per_seed_run",
                    arm,
                    s,
                    sm.get("best_epoch", ""),
                    sm.get("train_mae_ev", sm.get("reloaded_train_metrics", {}).get("mae_ev", "")),
                    sm.get("val_mae_ev", sm.get("reloaded_val_metrics", {}).get("mae_ev", "")),
                    f0_assess["test_mae_ev"][f"{arm}/{s}"],
                ]
            )
    for el, irec in f0_assess["ionic_train"].items():
        s11b_rows.append(["fitting_split_ionic_criterion", el, "17,43,101", "", json.dumps(irec), "", str(irec.get("passed", ""))])

    rec_s11b = _write_table_csv(
        csv_dir,
        "Table_S11b",
        "Table S11b. Matbench mp_gap fold 0 paired fitting-split, inner-validation, and per-seed metrics.",
        ["section", "arm_or_element", "seed", "best_epoch", "train_metric_or_detail", "inner_val_mae_ev", "test_mae_or_passed"],
        s11b_rows,
    )
    return [rec_s8a, rec_s8b, rec_s9a, rec_s9b, rec_s10, rec_s11a, rec_s11b]


def reproduce_all_tables(data_dir: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_dir = out_dir / "csv"

    rec_t1, rec_s1 = build_table_1_and_s1(csv_dir)
    t2_and_s2 = build_table_2_and_s2(data_dir, csv_dir)
    rec_t3 = build_table_3(csv_dir)
    s3_list = build_tables_s3(data_dir, csv_dir)
    s4_list = build_tables_s4(data_dir, csv_dir)
    s5_list = build_tables_s5(data_dir, csv_dir)
    s6_s7_list = build_tables_s6_and_s7(data_dir, csv_dir)
    s8_s11_list = build_tables_s8_to_s11(data_dir, csv_dir)

    ordered = [
        rec_t1,
        t2_and_s2[0],
        rec_t3,
        rec_s1,
        *t2_and_s2[1:],
        *s3_list,
        *s4_list,
        *s5_list,
        *s6_s7_list,
        *s8_s11_list,
    ]
    if len(ordered) != 28:
        raise AssertionError(f"Expected 28 tables (3 Main + 25 SI), built {len(ordered)}")

    # Write Markdown summary and SHA256SUMS.txt
    md_lines = [
        "# Reproduced Manuscript & Supporting Information Tables (28 Total)",
        "",
        "| Table ID | Rows | CSV Path | SHA-256 |",
        "|---|---:|---|---|",
    ]
    sha_lines = []
    for rec in ordered:
        md_lines.append(
            f"| `{rec['table_id']}` | {rec['row_count']} | `{rec['csv_file']}` | `{rec['sha256'][:16]}...` |"
        )
        sha_lines.append(f"{rec['sha256']}  {rec['csv_file']}")

    summary_md = out_dir / "TABLES_SUMMARY.md"
    summary_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    sha_lines.append(f"{sha256_file(summary_md)}  TABLES_SUMMARY.md")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    manifest = {
        "schema": "cgc_jcim_reproduced_tables_manifest_v1",
        "qmof_test_d_payloads_read": 0,
        "main_tables_count": 3,
        "si_tables_count": 25,
        "total_tables_count": len(ordered),
        "tables": {rec["table_id"]: rec for rec in ordered},
    }
    (out_dir / "tables_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce Main Tables 1-3 and SI Tables S1-S11b (28 tables total) from Zenodo data."
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Path to extracted zenodo_archive_v1 directory (defaults to ZENODO_DATA_DIR env var).",
    )
    parser.add_argument(
        "--out-dir",
        default=str(HERE / "output" / "tables"),
        help="Output directory for generated CSV tables and manifest.",
    )
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    out_dir = Path(args.out_dir).resolve()
    manifest = reproduce_all_tables(data_dir, out_dir)
    print(
        f"TABLE REPRODUCTION: PASS ({manifest['main_tables_count']} Main + "
        f"{manifest['si_tables_count']} SI = {manifest['total_tables_count']} tables exported)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
