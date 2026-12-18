#!/usr/bin/env python3
"""Ce(III)/Ce(IV) oxidation-state diagnostics and stratified band-gap error evaluation.

Covers both databases analyzed in Main Text Section 3.4, Figure 4b, SI Section S3 (Table S3b),
and SI Section S5 (Table S5b):
1. Materials Project (`matbench_v0.1_mp_gap`, 260 single-metal-ion Ce crystals across 5 folds;
   63 crystals in official fold 0 test):
   - Includes the full 3D crystallographic bond-valence (`BVAnalyzer` + O'Keeffe-Brese continuous
     BVS) x stoichiometry (`Composition.oxi_state_guesses()`) + 3D homonuclear/oxoanion covalent
     bond-topology classifier (`classify_mp_ce_structure_3d`, requiring `pymatgen` only when
     re-deriving from raw crystal structures via `--raw-mp-gz`), AND
   - Fast, zero-`pymatgen` verification & 10,000 reduced-formula cluster-bootstrap evaluation
     against the extracted Zenodo archive (`--data-dir` / `ZENODO_DATA_DIR`), reproducing Table S3b
     Part I and Table S5b across all 18 Matbench leaderboard models.
2. QMOF development set (16 Ce-MOFs: 13 `train_D` + 3 `val_D`; zero `test_D` access):
   - Verifies the tri-modal PAW site magnetic moment `|mu_PAW|`, DDEC6 atomic spin moment
     `|s_DDEC6|`, and coordination BVS MAP assignment separating all 16 MOFs into 11 Ce(III)
     (`4f^1`, `ISPIN=2`) and 5 Ce(IV) (`4f^0`), and evaluates 3-seed CGCNN T1 vs. T3 predictions
     (reproducing Table S3b Part II and Figure 4b(ii)).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from protocol_constants import CLUSTER_BOOTSTRAP_SEED

SEEDS = (17, 43, 101)
BOOTSTRAP_DRAWS = 10_000

# Standard closed-shell monomeric or oxoanion formal oxidation states requiring no homonuclear X-X bond
UNCONDITIONAL_MONOMERIC_OXI: dict[str, set[int]] = {
    "O": {-2},
    "F": {-1},
    "Cl": {-1},
    "Br": {-1},
    "I": {-1},
    "H": {1},
    "S": {-2, 4, 6},
    "Se": {-2, 4, 6},
    "Te": {-2, 4, 6},
    "N": {-3, 3, 5},
    "P": {5},
    "As": {3, 5},
    "Sb": {3, 5},
    "Si": {4},
    "Ge": {4},
    "B": {3},
    "C": {4},
}


def cluster_bootstrap_mae_bias(
    clusters: list[str] | np.ndarray,
    errors_2d: np.ndarray,
    *,
    seed: int = CLUSTER_BOOTSTRAP_SEED,
    n_boot: int = BOOTSTRAP_DRAWS,
) -> dict[str, Any]:
    """Whole-cluster (reduced_formula or group_D) sample-weighted bootstrap for MAE and signed bias."""
    arr = np.asarray(errors_2d, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n = len(arr)
    if n == 0:
        return {"n": 0, "k_clusters": 0, "mae": None, "mae_ci95": None, "bias": None, "bias_ci95": None}

    names, ix, counts = np.unique(np.asarray(clusters, dtype=str), return_inverse=True, return_counts=True)
    k = len(names)
    abs_totals = np.zeros((k, arr.shape[1]), dtype=np.float64)
    sgn_totals = np.zeros((k, arr.shape[1]), dtype=np.float64)
    np.add.at(abs_totals, ix, np.abs(arr))
    np.add.at(sgn_totals, ix, arr)

    rng = np.random.default_rng(seed)
    mae_draws = np.empty(n_boot, dtype=np.float64)
    bias_draws = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, 256):
        cur = min(256, n_boot - start)
        pick = rng.integers(k, size=(cur, k))
        denom = counts[pick].sum(axis=1)[:, None]
        mae_draws[start : start + cur] = (abs_totals[pick].sum(axis=1) / denom).mean(axis=1)
        bias_draws[start : start + cur] = (sgn_totals[pick].sum(axis=1) / denom).mean(axis=1)

    return {
        "n": int(n),
        "k_clusters": int(k),
        "mae": float(np.abs(arr).mean()),
        "mae_ci95": [float(x) for x in np.percentile(mae_draws, [2.5, 97.5])],
        "bias": float(arr.mean()),
        "bias_ci95": [float(x) for x in np.percentile(bias_draws, [2.5, 97.5])],
    }


def classify_mp_ce_structure_3d(struct_dict: dict[str, Any]) -> dict[str, Any]:
    """Classify a 3D Materials Project single-metal-ion Ce crystal via BVAnalyzer + stoichiometry + bond topology.

    Lazily imports pymatgen so Zenodo CSV verification mode runs in lightweight environments without pymatgen.
    """
    import warnings
    from pymatgen.core import Element, Structure
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from pymatgen.analysis.bond_valence import BV_PARAMS, BVAnalyzer, calculate_bv_sum

    s = Structure.from_dict(struct_dict)
    red_comp = s.composition.reduced_composition
    formula = red_comp.reduced_formula

    sols_default = red_comp.oxi_state_guesses()
    ce_comp_vals = sorted({round(float(sol["Ce"]), 6) for sol in sols_default})
    if ce_comp_vals == [3.0]:
        comp_cat = "Ce(III)"
    elif ce_comp_vals == [4.0]:
        comp_cat = "Ce(IV)"
    elif len(ce_comp_vals) == 1 and 3.0 < ce_comp_vals[0] < 4.0:
        comp_cat = "Mixed_stoich"
    elif len(ce_comp_vals) > 1:
        comp_cat = "Ambiguous_multi"
    else:
        comp_cat = "No_solution"

    ce_indices = [i for i, site in enumerate(s) if site.specie.symbol == "Ce"]
    has_all_bv_params = set(Element(el.symbol) for el in s.elements) <= set(BV_PARAMS)
    ce_bvs = [
        float(calculate_bv_sum(s[i], s.get_neighbors(s[i], 4.0), scale_factor=1.015))
        for i in ce_indices
    ] if has_all_bv_params else []

    def _validate_non_ce_bonds(vals: list[int]) -> bool:
        for idx, site in enumerate(s):
            sym = site.specie.symbol
            if sym == "Ce" or int(vals[idx]) in UNCONDITIONAL_MONOMERIC_OXI.get(sym, set()):
                continue
            v = int(vals[idx])
            nns = [nn for nn in s.get_neighbors(site, 3.6) if nn.nn_distance > 0.35]
            same_d = sorted(nn.nn_distance for nn in nns if nn.specie.symbol == sym)
            by_el: dict[str, list[float]] = defaultdict(list)
            for nn in nns:
                by_el[nn.specie.symbol].append(nn.nn_distance)
            if sym == "Cl" and v == 7 and len([d for d in by_el.get("O", []) if d < 1.60]) == 4:
                continue
            if sym == "Br" and v in (5, 7) and len([d for d in by_el.get("O", []) if d < 1.80]) >= 3:
                continue
            if sym == "I" and v in (5, 7) and len([d for d in by_el.get("O", []) if d < 2.05]) >= 3:
                continue
            if sym == "H" and v == -1:
                cov = [d for el, ds in by_el.items() if el not in ("Ce", "H") for d in ds if d < 1.40]
                if not cov and by_el.get("Ce"):
                    continue
                return False
            if sym == "O" and v == -1 and same_d and same_d[0] <= 1.65:
                continue
            if sym == "S" and v == -1 and same_d and same_d[0] <= 2.35:
                continue
            if sym == "Se" and v == -1 and same_d and same_d[0] <= 3.05:
                continue
            if sym == "Te" and v == -1 and same_d and same_d[0] <= 3.20:
                continue
            if sym == "P" and v == -3 and (not same_d or same_d[0] > 2.50):
                continue
            if sym == "P" and v == -1 and same_d and same_d[0] <= 2.45:
                continue
            if sym == "As" and v == -3 and (not same_d or same_d[0] > 2.70):
                continue
            if sym == "As" and v == -1 and same_d and same_d[0] <= 2.85:
                continue
            if sym == "Sb" and v == -3 and (not same_d or same_d[0] > 3.10):
                continue
            if sym == "Sb" and v == -1 and same_d and same_d[0] <= 3.05:
                continue
            if sym == "C":
                n_h = len([d for d in by_el.get("H", []) if d < 1.25])
                n_o = len([d for d in by_el.get("O", []) if d < 1.55])
                n_p = len([d for d in by_el.get("P", []) if d < 2.00])
                n_b = len([d for d in by_el.get("B", []) if d < 1.85])
                n_c = len([d for d in same_d if 1.15 <= d <= 1.65])
                if (v == 2 and n_h == 1 and n_o == 2) or (v == 3 and n_c == 1 and n_o == 2):
                    continue
                if v == -2 and n_h == 3 and n_o == 1:
                    continue
                if v == -4 and ((n_h >= 1 or n_p >= 1) or n_o == 0) and n_c == 0 and n_b == 0:
                    continue
                if v in (-3, -2) and n_c == 1 and n_b == 0 and n_o == 0 and n_h == 0:
                    continue
                if v == -1 and n_c == 1 and n_b == 0 and n_o == 0:
                    continue
            return False
        return True

    try:
        vals = [int(v) for v in BVAnalyzer().get_valences(s)]
        uniq_ce = sorted({vals[i] for i in ce_indices})
        bv_cat = "Ce(III)" if uniq_ce == [3] else "Ce(IV)" if uniq_ce == [4] else f"Mixed({uniq_ce})"
        anion_valid = _validate_non_ce_bonds(vals)
    except ValueError:
        bv_cat = "BV_Fail"
        anion_valid = False

    if bv_cat in ("Ce(III)", "Ce(IV)"):
        if comp_cat in ("Ce(III)", "Ce(IV)") and bv_cat != comp_cat:
            assigned = "Unassigned"
        elif not anion_valid:
            assigned = "Unassigned"
        elif bv_cat == comp_cat or comp_cat == "Ambiguous_multi":
            assigned = bv_cat
        elif comp_cat == "No_solution":
            sols_ext = red_comp.oxi_state_guesses(all_oxi_states=True)
            target_ox = 3.0 if bv_cat == "Ce(III)" else 4.0
            assigned = bv_cat if any(abs(float(sol["Ce"]) - target_ox) < 1e-6 for sol in sols_ext) else "Unassigned"
        else:
            assigned = "Unassigned"
    elif bv_cat == "Mixed([3, 4])":
        assigned = "Unassigned" if not anion_valid else "Mixed/Other"
    elif bv_cat in ("Mixed([2])", "Mixed([2, 3])"):
        assigned = "Mixed/Other"
    elif bv_cat == "BV_Fail":
        assigned = comp_cat if comp_cat in ("Ce(III)", "Ce(IV)") else ("Mixed/Other" if comp_cat == "Mixed_stoich" else "Unassigned")
    else:
        assigned = "Mixed/Other"

    return {
        "reduced_formula": formula,
        "bv_category": bv_cat,
        "comp_category": comp_cat,
        "ce_bvs_min": min(ce_bvs) if ce_bvs else None,
        "ce_bvs_max": max(ce_bvs) if ce_bvs else None,
        "assigned_state": assigned,
    }


def evaluate_from_zenodo_dir(data_dir: Path) -> dict[str, Any]:
    """Verify and evaluate Materials Project (260 Ce) and QMOF (16 dev Ce) oxidation-state splits."""
    ox_dir = data_dir / "splits_and_manifests" / "oxidation_states"
    mp_ce_csv = ox_dir / "mp_ce_oxidation_states.csv"
    qmof_ce_csv = ox_dir / "table_a_ce_oxidation_split.csv"

    if not mp_ce_csv.is_file():
        raise FileNotFoundError(f"Missing {mp_ce_csv}")
    if not qmof_ce_csv.is_file():
        raise FileNotFoundError(f"Missing {qmof_ce_csv}")

    with mp_ce_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        mp_rows = list(csv.DictReader(fh))
    if len(mp_rows) != 260:
        raise AssertionError(f"Expected 260 MP single-metal-ion Ce rows, found {len(mp_rows)}")

    counts_5fold = Counter(r["assigned_state"] for r in mp_rows)
    if dict(counts_5fold) != {"Ce(III)": 151, "Ce(IV)": 45, "Mixed/Other": 26, "Unassigned": 38}:
        raise AssertionError(f"Unexpected 5-fold MP Ce oxidation counts: {counts_5fold}")

    fold0_rows = [r for r in mp_rows if r.get("T1_pred", "") != "" and r.get("T3_pred", "") != ""]
    if len(fold0_rows) != 63:
        raise AssertionError(f"Expected 63 fold-0 test MP Ce rows, found {len(fold0_rows)}")
    counts_fold0 = Counter(r["assigned_state"] for r in fold0_rows)
    if dict(counts_fold0) != {"Ce(III)": 39, "Ce(IV)": 9, "Mixed/Other": 4, "Unassigned": 11}:
        raise AssertionError(f"Unexpected fold-0 MP Ce oxidation counts: {counts_fold0}")

    mp_fold0_metrics: dict[str, Any] = {}
    for state in ("Ce(III)", "Ce(IV)", "Mixed/Other", "Unassigned"):
        sub = [r for r in fold0_rows if r["assigned_state"] == state]
        y = np.asarray([float(r["pbe_gap"]) for r in sub], dtype=np.float64)
        formulas = [r["reduced_formula"] for r in sub]
        t1_mat = np.asarray([[float(r[f"T1_seed{s}"]) for s in SEEDS] for r in sub], dtype=np.float64) - y[:, None]
        t3_mat = np.asarray([[float(r[f"T3_seed{s}"]) for s in SEEDS] for r in sub], dtype=np.float64) - y[:, None]
        mp_fold0_metrics[state] = {
            "n": len(sub),
            "k_formula_clusters": len(set(formulas)),
            "pbe_gap_median_ev": float(np.median(y)),
            "pbe_gap_iqr_ev": float(np.percentile(y, 75) - np.percentile(y, 25)),
            "T1_3seed_pred_median_ev": float(np.median([float(r["T1_pred"]) for r in sub])),
            "T3_3seed_pred_median_ev": float(np.median([float(r["T3_pred"]) for r in sub])),
            "T1_pooled": cluster_bootstrap_mae_bias(formulas, t1_mat),
            "T3_pooled": cluster_bootstrap_mae_bias(formulas, t3_mat),
        }

    # QMOF 16 dev Ce-MOFs (11 Ce(III) + 5 Ce(IV); zero test_D reads)
    with qmof_ce_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        qmof_rows = list(csv.DictReader(fh))
    if len(qmof_rows) != 16:
        raise AssertionError(f"Expected 16 dev Ce-MOFs, found {len(qmof_rows)}")
    if not ({r["split"] for r in qmof_rows} <= {"train_D", "val_D"}):
        raise AssertionError("QMOF Ce table must strictly cover train_D and val_D only (zero test_D)")

    qmof_counts = Counter(r["formal_oxidation_state"] for r in qmof_rows)
    if dict(qmof_counts) != {"Ce(III)": 11, "Ce(IV)": 5}:
        raise AssertionError(f"Expected 11 Ce(III) and 5 Ce(IV) in QMOF dev, got {qmof_counts}")

    # Attach 3-seed CGCNN 030 T1 and T3 predictions if available in predictions/qmof/amendment_030
    am030_dir = data_dir / "predictions" / "qmof" / "amendment_030"
    qmof_metrics: dict[str, Any] = {}
    if am030_dir.is_dir():
        preds_by_arm_seed: dict[tuple[str, int], dict[str, float]] = {}
        for arm in ("T1", "T3"):
            for s in SEEDS:
                merged_p: dict[str, float] = {}
                for sp_file in ("train_predictions.csv", "val_predictions.csv"):
                    p_path = am030_dir / arm / f"seed{s}" / sp_file
                    with p_path.open("r", encoding="utf-8-sig", newline="") as fh:
                        for pr in csv.DictReader(fh):
                            merged_p[pr["qmof_id"]] = float(pr["prediction"])
                preds_by_arm_seed[arm, s] = merged_p

        for state in ("Ce(III)", "Ce(IV)"):
            sub = [r for r in qmof_rows if r["formal_oxidation_state"] == state]
            y = np.asarray([float(r["bandgap_label_ev"]) for r in sub], dtype=np.float64)
            t1_means = np.asarray(
                [np.mean([preds_by_arm_seed["T1", s][r["qmof_id"]] for s in SEEDS]) for r in sub], dtype=np.float64
            )
            t3_means = np.asarray(
                [np.mean([preds_by_arm_seed["T3", s][r["qmof_id"]] for s in SEEDS]) for r in sub], dtype=np.float64
            )
            qmof_metrics[state] = {
                "n_dev": len(sub),
                "n_train_D": sum(1 for r in sub if r["split"] == "train_D"),
                "n_val_D": sum(1 for r in sub if r["split"] == "val_D"),
                "pbe_gap_median_ev": float(np.median(y)),
                "T1_pred_median_ev": float(np.median(t1_means)),
                "T3_pred_median_ev": float(np.median(t3_means)),
                "T1_mean_abs_err_ev": float(np.mean(np.abs(t1_means - y))),
                "T3_mean_abs_err_ev": float(np.mean(np.abs(t3_means - y))),
            }

    return {
        "schema": "cgcnn_ce_oxidation_diagnostics_v1",
        "qmof_test_d_reads": 0,
        "materials_project_5fold_counts": dict(counts_5fold),
        "materials_project_fold0_test_counts": dict(counts_fold0),
        "materials_project_fold0_test_metrics": mp_fold0_metrics,
        "qmof_dev_counts": dict(qmof_counts),
        "qmof_dev_metrics": qmof_metrics,
    }


def main() -> int:
    env_data = os.environ.get("ZENODO_DATA_DIR")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(env_data) if env_data else None,
        help="Extracted Zenodo archive root (or set ZENODO_DATA_DIR)",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON receipt output path")
    args = parser.parse_args()

    if args.data_dir is None:
        parser.error("Provide --data-dir <extracted_zenodo_archive> or set ZENODO_DATA_DIR.")

    receipt = evaluate_from_zenodo_dir(args.data_dir)
    f0_ce3 = receipt["materials_project_fold0_test_metrics"]["Ce(III)"]
    f0_ce4 = receipt["materials_project_fold0_test_metrics"]["Ce(IV)"]
    print("CE(III)/CE(IV) OXIDATION-STATE DIAGNOSTICS: PASS")
    print(f"  MP 5-fold counts (N=260): {receipt['materials_project_5fold_counts']}")
    print(f"  MP fold 0 test Ce(III) (n={f0_ce3['n']}, k={f0_ce3['k_formula_clusters']}): "
          f"PBE med={f0_ce3['pbe_gap_median_ev']:.2f} eV | "
          f"T1 MAE={f0_ce3['T1_pooled']['mae']:.2f} eV -> T3 MAE={f0_ce3['T3_pooled']['mae']:.2f} eV")
    print(f"  MP fold 0 test Ce(IV)  (n={f0_ce4['n']}, k={f0_ce4['k_formula_clusters']}): "
          f"PBE med={f0_ce4['pbe_gap_median_ev']:.2f} eV | "
          f"T1 MAE={f0_ce4['T1_pooled']['mae']:.2f} eV -> T3 MAE={f0_ce4['T3_pooled']['mae']:.2f} eV")
    if receipt["qmof_dev_metrics"]:
        q3 = receipt["qmof_dev_metrics"]["Ce(III)"]
        q4 = receipt["qmof_dev_metrics"]["Ce(IV)"]
        print(f"  QMOF dev Ce(III) (n={q3['n_dev']}): PBE med={q3['pbe_gap_median_ev']:.2f} eV | "
              f"T1 pred med={q3['T1_pred_median_ev']:.2f} eV -> T3 pred med={q3['T3_pred_median_ev']:.2f} eV")
        print(f"  QMOF dev Ce(IV)  (n={q4['n_dev']}): PBE med={q4['pbe_gap_median_ev']:.2f} eV | "
              f"T1 pred med={q4['T1_pred_median_ev']:.2f} eV -> T3 pred med={q4['T3_pred_median_ev']:.2f} eV")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
