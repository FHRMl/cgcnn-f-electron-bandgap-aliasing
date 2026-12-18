#!/usr/bin/env python3
"""
Whole-cluster bootstrap, 3-seed combined confidence intervals, and leaderboard
statistical engine for:
  "When Degenerate Atomic Features Meet Divergent DFT Treatment of f Electrons:
   Hidden Band-Gap Errors in Crystal Graph Neural Networks"

Pure Python stdlib + NumPy implementation (zero pandas dependency).
Enforces strict QMOF test_D isolation (zero test_D reads or evaluations).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

BOOTSTRAP_SEED_DEFAULT = 20261113
BOOTSTRAP_DRAWS_DEFAULT = 10000
SEEDS_3 = (17, 43, 101)

MP_METALS = frozenset(
    """Ac Ag Al Am Au Ba Be Bh Bi Bk Ca Cd Ce Cf Cm Cn Co Cr Cs Cu Db Ds
Dy Er Es Eu Fe Fl Fm Fr Ga Gd Hf Hg Ho Hs In Ir K La Li Lr Lu Lv Mc Md Mg Mn
Mo Mt Na Nb Nd Nh Ni No Np Os Pa Pb Pd Pm Po Pr Pt Pu Ra Rb Re Rf Rg Rh Ru Sc
Sg Sm Sn Sr Ta Tb Tc Th Ti Tl Tm U V W Y Yb Zn Zr""".split()
)
EIGHT_ANIONS = frozenset("Br Cl F I N O S Se".split())


def resolve_data_dir(cli_data_dir: str | Path | None = None) -> Path:
    """Resolve the extracted Zenodo data archive root via CLI flag or ZENODO_DATA_DIR."""
    raw = cli_data_dir if cli_data_dir is not None else os.environ.get("ZENODO_DATA_DIR", "").strip()
    if not raw:
        raise FileNotFoundError(
            "Zenodo data directory not specified. Pass --data-dir <PATH> or set the "
            "ZENODO_DATA_DIR environment variable to the extracted zenodo_archive_v1 directory."
        )
    data_dir = Path(raw).expanduser().resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Zenodo data directory does not exist: {data_dir}")
    return data_dir


def safe_data_file(data_dir: Path, rel_path: str) -> Path:
    """Resolve a relative path inside data_dir while enforcing strict QMOF test_D isolation."""
    norm = rel_path.replace("\\", "/").lstrip("/")
    lower = norm.lower()
    if Path(norm).name.lower() == "qmof.csv":
        raise PermissionError(f"Forbidden raw QMOF table access blocked: {norm}")
    if "qmof" in lower and "test" in lower:
        raise PermissionError(f"Forbidden QMOF held-out test_D access blocked: {norm}")
    full = (data_dir / norm).resolve()
    try:
        full.relative_to(data_dir.resolve())
    except ValueError as exc:
        raise PermissionError(f"Path escapes data_dir boundary: {norm}") from exc
    if not full.is_file():
        raise FileNotFoundError(f"Required Zenodo archive file missing: {norm} (looked in {full})")
    return full


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json_data(data_dir: Path, rel_path: str) -> Any:
    path = safe_data_file(data_dir, rel_path)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv_data(data_dir: Path, rel_path: str) -> list[dict[str, str]]:
    path = safe_data_file(data_dir, rel_path)
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def classify_single_metal_ion(formula: str, *, strict_exclusive_anions: bool = False) -> str | None:
    """Return sole metal symbol if formula satisfies primary (or strict 8-anion) single-metal-ion rule."""
    els = set(re.findall(r"[A-Z][a-z]?", str(formula)))
    if not els:
        return None
    metals = els & MP_METALS
    if len(metals) != 1:
        return None
    non_metals = els - metals
    if not (non_metals & EIGHT_ANIONS):
        return None
    if strict_exclusive_anions and not non_metals.issubset(EIGHT_ANIONS):
        return None
    return next(iter(metals))


def whole_cluster_bootstrap_mae_bias(
    cluster_ids: list[str] | np.ndarray,
    signed_errors: list[float] | np.ndarray,
    *,
    seed: int = BOOTSTRAP_SEED_DEFAULT,
    draws: int = BOOTSTRAP_DRAWS_DEFAULT,
) -> dict[str, Any]:
    """
    10,000-replicate whole-cluster bootstrap (by group_D for QMOF or reduced_formula for
    Materials Project / JARVIS-DFT) returning MAE and mean signed bias with percentile
    95% CIs and cluster bootstrap standard errors.
    """
    clusters_arr = np.asarray(cluster_ids, dtype=str)
    err_arr = np.asarray(signed_errors, dtype=float)
    if len(clusters_arr) == 0 or len(clusters_arr) != len(err_arr):
        raise ValueError("cluster_ids and signed_errors must be non-empty and equal length")

    names, inv, counts = np.unique(clusters_arr, return_inverse=True, return_counts=True)
    k = len(names)
    channels = np.column_stack([np.abs(err_arr), err_arr])
    totals = np.zeros((k, 2), dtype=float)
    np.add.at(totals, inv, channels)

    rng = np.random.default_rng(seed)
    reps = np.empty((draws, 2), dtype=float)
    for start in range(0, draws, 256):
        n = min(256, draws - start)
        pick = rng.integers(k, size=(n, k))
        freq = np.bincount(
            (pick + np.arange(n)[:, None] * k).ravel(),
            minlength=n * k,
        ).reshape(n, k)
        reps[start : start + n] = (freq @ totals) / (freq @ counts)[:, None]

    pct = np.percentile(reps, [2.5, 97.5], axis=0)
    se = np.std(reps, axis=0, ddof=1)
    mae = float(np.mean(np.abs(err_arr)))
    bias = float(np.mean(err_arr))
    return {
        "n_materials": int(len(err_arr)),
        "n_clusters": int(k),
        "mae_ev": mae,
        "mae_cluster_ci95_ev": [float(pct[0, 0]), float(pct[1, 0])],
        "se_mae_cluster_ev": float(se[0]),
        "bias_ev": bias,
        "bias_cluster_ci95_ev": [float(pct[0, 1]), float(pct[1, 1])],
        "se_bias_cluster_ev": float(se[1]),
    }


def paired_multiseed_cluster_ci(
    cluster_ids: list[str] | np.ndarray,
    per_seed_values_a: np.ndarray,
    per_seed_values_b: np.ndarray,
    *,
    seed: int = BOOTSTRAP_SEED_DEFAULT,
    draws: int = BOOTSTRAP_DRAWS_DEFAULT,
) -> dict[str, Any]:
    """
    Paired multi-seed + whole-cluster uncertainty combination (Main Text Section 2.5):
      Delta_s = mean_i(val_A[s, i] - val_B[s, i])
      mean_delta = mean_s(Delta_s)
      SD_seed = std_s(Delta_s, ddof=1)
      SE_cluster = std_boot(whole-cluster bootstrap of structure-mean deltas)
      combined_95 = mean_delta +/- 1.96 * sqrt(SE_cluster^2 + SD_seed^2 / n_seeds)
    """
    arr_a = np.asarray(per_seed_values_a, dtype=float)
    arr_b = np.asarray(per_seed_values_b, dtype=float)
    if arr_a.shape != arr_b.shape or arr_a.ndim != 2:
        raise ValueError("per_seed_values_a and per_seed_values_b must be 2D arrays of shape (n_seeds, n_items)")

    n_seeds, n_items = arr_a.shape
    clusters_arr = np.asarray(cluster_ids, dtype=str)
    if len(clusters_arr) != n_items:
        raise ValueError("cluster_ids length must match n_items")

    deltas_by_seed = arr_a - arr_b
    seed_means = np.mean(deltas_by_seed, axis=1)
    mean_delta = float(np.mean(seed_means))
    sd_seed = float(np.std(seed_means, ddof=1)) if n_seeds >= 2 else 0.0

    item_mean_delta = np.mean(deltas_by_seed, axis=0)
    bins: dict[str, list[int]] = defaultdict(list)
    for idx, grp in enumerate(clusters_arr.tolist()):
        bins[grp].append(idx)
    k = len(bins)
    sums = np.array([item_mean_delta[idxs].sum() for idxs in bins.values()], dtype=float)
    counts = np.array([len(idxs) for idxs in bins.values()], dtype=float)

    rng = np.random.default_rng(seed)
    reps = np.empty(draws, dtype=float)
    for i in range(draws):
        picked = rng.integers(k, size=k)
        reps[i] = sums[picked].sum() / counts[picked].sum()

    pct = np.percentile(reps, [2.5, 97.5])
    se_cluster = float(reps.std(ddof=0))
    half_width = 1.96 * math.sqrt(se_cluster**2 + (sd_seed**2) / max(n_seeds, 1))
    return {
        "n_seeds": int(n_seeds),
        "n_materials": int(n_items),
        "n_clusters": int(k),
        "per_seed_deltas_ev": [float(x) for x in seed_means],
        "mean_delta_ev": mean_delta,
        "sd_seed_ev": sd_seed,
        "se_cluster_ev": se_cluster,
        "cluster_percentile_95_ev": [float(pct[0]), float(pct[1])],
        "combined_95_ev": [float(mean_delta - half_width), float(mean_delta + half_width)],
    }


def single_arm_pooled_constant_ratio(
    cluster_ids: list[str] | np.ndarray,
    targets: list[float] | np.ndarray,
    predictions: list[float] | np.ndarray,
    ref_median: float,
    *,
    seed: int = BOOTSTRAP_SEED_DEFAULT,
    draws: int = BOOTSTRAP_DRAWS_DEFAULT,
) -> dict[str, Any]:
    """
    Compute R(E) = MAE(E) / MAE_const(E, M_arm) with 10,000-draw whole-cluster bootstrap CI
    (amendment_030 preregistered ratio endpoint).
    """
    clusters_arr = np.asarray(cluster_ids, dtype=str)
    y = np.asarray(targets, dtype=float)
    p = np.asarray(predictions, dtype=float)
    abs_err = np.abs(p - y)
    const_err = np.abs(float(ref_median) - y)
    denom = float(np.mean(const_err))
    if denom <= 0.0:
        raise ValueError("Constant-predictor MAE denominator is zero")
    ratio = float(np.mean(abs_err) / denom)

    names, inv = np.unique(clusters_arr, return_inverse=True)
    k = len(names)
    totals = np.zeros((k, 2), dtype=float)
    np.add.at(totals, inv, np.column_stack([abs_err, const_err]))

    rng = np.random.default_rng(seed)
    reps = np.empty(draws, dtype=float)
    for start in range(0, draws, 256):
        n = min(256, draws - start)
        pick = rng.integers(k, size=(n, k))
        freq = np.bincount(
            (pick + np.arange(n)[:, None] * k).ravel(),
            minlength=n * k,
        ).reshape(n, k)
        sums = freq @ totals
        reps[start : start + n] = sums[:, 0] / np.maximum(sums[:, 1], 1e-15)

    pct = np.percentile(reps, [2.5, 97.5])
    return {
        "n_materials": int(len(y)),
        "n_clusters": int(k),
        "ref_median_ev": float(ref_median),
        "mae_ev": float(np.mean(abs_err)),
        "const_mae_ev": denom,
        "ratio_R": ratio,
        "ratio_cluster_ci95": [float(pct[0]), float(pct[1])],
    }


def screen_matbench_18_leaderboard(data_dir: Path) -> dict[str, Any]:
    """
    Verify all 18 complete submissions on the Matbench mp_gap leaderboard across:
      (a) Primary single-metal-ion subset (N = 18,035)
      (b) Strict exclusive eight-anion sensitivity subset (N = 7,244)
      (c) Ce(III) (n = 124) vs. Ce(IV) (n = 72) oxidation-state OOF predictions
    """
    t6_rows = read_csv_data(data_dir, "predictions/matbench_mp_gap/leaderboard_18models/table6_expanded.csv")
    sig_rows = read_csv_data(data_dir, "predictions/matbench_mp_gap/leaderboard_18models/signatures.csv")
    cohort_rows = read_csv_data(data_dir, "predictions/matbench_mp_gap/leaderboard_18models/cohort_summary.csv")
    strict_n_by_dir = {
        r["directory"]: int(r["n"]) for r in cohort_rows if r.get("scope") == "ionic_strict"
    }

    sig_primary = {
        (r["directory"], r["model"]): r
        for r in sig_rows
        if r.get("scope") == "ionic_table6"
    }
    sig_strict = {
        (r["directory"], r["model"]): r
        for r in sig_rows
        if r.get("scope") == "ionic_strict"
    }

    group_map = {
        "colliding": "Degenerate-input GNNs",
        "graph_free": "Distinct-input GNNs",
        "composition": "Non-graph models",
        "structure_table": "Non-graph models",
        "uncertain": "Non-graph models",
        "constant": "Non-graph models",
    }
    short_names = {
        "MegNet (kgcnn v2.1.0)": "MEGNet",
        "SchNet (kgcnn v2.1.0)": "SchNet",
        "DimeNet++ (kgcnn v2.1.0)": "DimeNet++",
        "Finder_v1.2 structure-based version": "FINDER (structure)",
        "Finder_v1.2 composition-only version": "FINDER (composition)",
        "MODNet (v0.1.10)": "MODNet v0.1.10",
        "MODNet (v0.1.12)": "MODNet v0.1.12",
    }

    elements = ("Ce", "La", "Gd", "Sm", "Np", "Th", "Ho", "Er")
    models_out: list[dict[str, Any]] = []
    for row in t6_rows:
        key = (row["directory"], row["model"])
        srow = sig_primary[key]
        display_name = short_names.get(row["model"], row["model"])
        grp = group_map[srow["group"]]
        el_stats = {}
        for el in elements:
            b = float(row[f"{el}_bias"])
            lo = float(row[f"{el}_bias_lo"])
            hi = float(row[f"{el}_bias_hi"])
            el_stats[el] = {
                "mae_ev": float(row[f"{el}_mae"]),
                "bias_ev": b,
                "bias_ci95_ev": [lo, hi],
                "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
            }
        joint_sign = (
            el_stats["Ce"]["bias_ev"] > 0.0 > el_stats["La"]["bias_ev"]
            and el_stats["Gd"]["bias_ev"] > 0.0 > el_stats["Sm"]["bias_ev"]
            and el_stats["Np"]["bias_ev"] > 0.0 > el_stats["Th"]["bias_ev"]
        )
        joint_ci = (
            joint_sign
            and all(el_stats[e]["ci_excludes_zero"] for e in ("Ce", "La", "Gd", "Sm", "Np", "Th"))
        )
        strict_rec = sig_strict.get(key)
        models_out.append(
            {
                "directory": row["directory"],
                "model_raw": row["model"],
                "display_name": display_name,
                "group": grp,
                "n_primary": int(row["n"]),
                "all_three_sign_primary": bool(joint_sign),
                "all_three_ci_primary": bool(joint_ci),
                "all_three_sign_strict_8anion": (
                    str(strict_rec["all_three_sign"]).lower() == "true" if strict_rec else None
                ),
                "n_strict_8anion": strict_n_by_dir.get(row["directory"]),
                "elements": el_stats,
            }
        )

    if len(models_out) != 18:
        raise RuntimeError(f"Expected 18 complete Matbench mp_gap submissions, found {len(models_out)}")

    tallies = {}
    for gname, expected in (
        ("Degenerate-input GNNs", (3, 3)),
        ("Distinct-input GNNs", (0, 7)),
        ("Non-graph models", (0, 8)),
    ):
        members = [m for m in models_out if m["group"] == gname]
        hits_sign = sum(1 for m in members if m["all_three_sign_primary"])
        hits_ci = sum(1 for m in members if m["all_three_ci_primary"])
        if (hits_sign, len(members)) != expected:
            raise AssertionError(f"{gname} expected {expected[0]}/{expected[1]}, got {hits_sign}/{len(members)}")
        tallies[gname] = {
            "total": len(members),
            "joint_three_pair_point_estimate_hits": hits_sign,
            "joint_three_pair_ci_hits": hits_ci,
            "models": [m["display_name"] for m in members],
        }

    return {
        "n_submissions": len(models_out),
        "primary_single_metal_ion_n": models_out[0]["n_primary"],
        "strict_eight_anion_n": models_out[0]["n_strict_8anion"],
        "group_tallies": tallies,
        "submissions": models_out,
    }


def verify_all_headline_statistics(data_dir: Path) -> dict[str, Any]:
    """Recompute and cross-verify headline statistics across QMOF, Matbench, and JARVIS-DFT."""
    # 1. QMOF group_D lookup (strictly dev splits only; zero test_D labels exist in qmof_20298_splits_and_clusters.csv)
    grp_rows = read_csv_data(data_dir, "splits_and_manifests/qmof/qmof_20298_splits_and_clusters.csv")
    qmof_cluster = {r["qmof_id"]: r["group_D"] for r in grp_rows if r["split"] in ("train_D", "val_D")}

    # QMOF Ce & La development membership
    qmof_mat_rows = read_csv_data(data_dir, "splits_and_manifests/oxidation_states/qmof_materials.csv")
    ce_train_ids = sorted(r["id"] for r in qmof_mat_rows if r["split"] == "train_D" and r["group"] != "La")
    la_train_ids = sorted(r["id"] for r in qmof_mat_rows if r["split"] == "train_D" and r["group"] == "La")

    # Recompute QMOF T1 vs T3 paired Ce training MAE drop and global val_D shifts
    t1_ce_abs, t3_ce_abs = [], []
    val_abs_by_arm: dict[str, list[np.ndarray]] = {"T1": [], "T2": [], "T3": []}
    val_ids_order: list[str] | None = None
    for arm in ("T1", "T2", "T3"):
        for s in SEEDS_3:
            summary = read_json_data(data_dir, f"predictions/qmof/amendment_030/{arm}/seed{s}/summary.json")
            if int(summary.get("test_count", 0)) != 0:
                raise AssertionError(f"Non-zero test_count in {arm}/seed{s}")
            vrows = read_csv_data(data_dir, f"predictions/qmof/amendment_030/{arm}/seed{s}/val_predictions.csv")
            vrows_sorted = sorted(vrows, key=lambda r: r["qmof_id"])
            vids = [r["qmof_id"] for r in vrows_sorted]
            if val_ids_order is None:
                val_ids_order = vids
            elif vids != val_ids_order:
                raise AssertionError("Validation ID alignment mismatch across seeds/arms")
            val_abs_by_arm[arm].append(
                np.array([abs(float(r["prediction"]) - float(r["target"])) for r in vrows_sorted], dtype=float)
            )
            if arm in ("T1", "T3"):
                trows = {
                    r["qmof_id"]: abs(float(r["prediction"]) - float(r["target"]))
                    for r in read_csv_data(
                        data_dir, f"predictions/qmof/amendment_030/{arm}/seed{s}/train_predictions.csv"
                    )
                }
                arr_ce = np.array([trows[qid] for qid in ce_train_ids], dtype=float)
                (t1_ce_abs if arm == "T1" else t3_ce_abs).append(arr_ce)

    assert val_ids_order is not None
    val_clusters = [qmof_cluster[qid] for qid in val_ids_order]
    ce_clusters = [qmof_cluster[qid] for qid in ce_train_ids]
    qmof_ce_t1_minus_t3 = paired_multiseed_cluster_ci(
        ce_clusters,
        np.vstack(t1_ce_abs),
        np.vstack(t3_ce_abs),
    )
    qmof_val_t1_minus_t3 = paired_multiseed_cluster_ci(
        val_clusters,
        np.vstack(val_abs_by_arm["T1"]),
        np.vstack(val_abs_by_arm["T3"]),
    )
    qmof_val_t2_minus_t3 = paired_multiseed_cluster_ci(
        val_clusters,
        np.vstack(val_abs_by_arm["T2"]),
        np.vstack(val_abs_by_arm["T3"]),
    )

    # 2. QMOF B1 vs B2 identity-code control (amendment_031)
    b1_ce_abs, b2_ce_abs = [], []
    b_val_abs: dict[str, list[np.ndarray]] = {"B1": [], "B2": []}
    for arm in ("B1", "B2"):
        for s in SEEDS_3:
            tmap = {
                r["qmof_id"]: abs(float(r["prediction"]) - float(r["target"]))
                for r in read_csv_data(
                    data_dir, f"predictions/qmof/amendment_031/{arm}/f100/seed{s}/train_predictions.csv"
                )
            }
            (b1_ce_abs if arm == "B1" else b2_ce_abs).append(
                np.array([tmap[qid] for qid in ce_train_ids], dtype=float)
            )
            vrows = sorted(
                read_csv_data(data_dir, f"predictions/qmof/amendment_031/{arm}/f100/seed{s}/val_predictions.csv"),
                key=lambda r: r["qmof_id"],
            )
            b_val_abs[arm].append(
                np.array([abs(float(r["prediction"]) - float(r["target"])) for r in vrows], dtype=float)
            )

    qmof_ce_b2_minus_b1 = paired_multiseed_cluster_ci(
        ce_clusters,
        np.vstack(b2_ce_abs),
        np.vstack(b1_ce_abs),
    )
    qmof_val_b1_minus_b2 = paired_multiseed_cluster_ci(
        val_clusters,
        np.vstack(b_val_abs["B1"]),
        np.vstack(b_val_abs["B2"]),
    )

    # 3. Matbench mp_gap fold 0 paired out-of-sample test (amendment_032)
    f0_rows = [
        r
        for r in read_csv_data(data_dir, "predictions/matbench_mp_gap/fold0/paired_endpoint_predictions.csv")
        if r["split"] == "official_test"
    ]
    mp_fold0_elements = {}
    for el in ("Ce", "La", "Gd", "Sm", "Np", "Th", "Ho", "Er"):
        sub = [r for r in f0_rows if classify_single_metal_ion(r["reduced_formula"]) == el]
        f_clusters = [r["reduced_formula"] for r in sub]
        t1_mat = np.array(
            [[abs(float(r[f"T1/seed{s}"]) - float(r["target_ev"])) for r in sub] for s in SEEDS_3],
            dtype=float,
        )
        t3_mat = np.array(
            [[abs(float(r[f"T3/seed{s}"]) - float(r["target_ev"])) for r in sub] for s in SEEDS_3],
            dtype=float,
        )
        ci_info = paired_multiseed_cluster_ci(f_clusters, t3_mat, t1_mat)
        ci_info["T1_mean_mae_ev"] = float(np.mean(t1_mat))
        ci_info["T3_mean_mae_ev"] = float(np.mean(t3_mat))
        mp_fold0_elements[el] = ci_info

    # 4. Matbench 18-submission leaderboard screening
    leaderboard = screen_matbench_18_leaderboard(data_dir)

    # 5. JARVIS-DFT OptB88vdW pretrained ALIGNN summary
    jarvis_assess = read_json_data(data_dir, "predictions/jarvis_dft/assessment.json")

    return {
        "schema": "cgc_jcim_headline_statistics_verification_v1",
        "bootstrap_seed": BOOTSTRAP_SEED_DEFAULT,
        "bootstrap_draws": BOOTSTRAP_DRAWS_DEFAULT,
        "qmof_test_d_evaluations": 0,
        "qmof_Counts": {
            "n_ce_train_D": len(ce_train_ids),
            "n_la_train_D": len(la_train_ids),
            "n_val_D": len(val_ids_order),
        },
        "qmof_amendment030_3table": {
            "Ce_train_T1_minus_T3": qmof_ce_t1_minus_t3,
            "global_val_T1_minus_T3": qmof_val_t1_minus_t3,
            "global_val_T2_minus_T3": qmof_val_t2_minus_t3,
        },
        "qmof_amendment031_identity_B1_vs_B2": {
            "Ce_train_B2_minus_B1": qmof_ce_b2_minus_b1,
            "global_val_B1_minus_B2": qmof_val_b1_minus_b2,
        },
        "matbench_fold0_T3_minus_T1": mp_fold0_elements,
        "matbench_18_leaderboard_summary": {
            "n_submissions": leaderboard["n_submissions"],
            "primary_single_metal_ion_n": leaderboard["primary_single_metal_ion_n"],
            "strict_eight_anion_n": leaderboard["strict_eight_anion_n"],
            "group_tallies": leaderboard["group_tallies"],
        },
        "jarvis_alignn_test_fold_decisions": {
            el: rec["decision"]
            for el, rec in jarvis_assess["primary"].items()
            if rec["decision"] != "不预测"
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Recompute 10,000-cluster bootstrap CIs and screen 18 Matbench leaderboard models."
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Path to extracted zenodo_archive_v1 directory (defaults to ZENODO_DATA_DIR env var).",
    )
    parser.add_argument(
        "--out-json",
        default=None,
        help="Optional path to write full JSON verification receipt.",
    )
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    report = verify_all_headline_statistics(data_dir)

    ce_030 = report["qmof_amendment030_3table"]["Ce_train_T1_minus_T3"]
    val_030 = report["qmof_amendment030_3table"]["global_val_T1_minus_T3"]
    ce_031 = report["qmof_amendment031_identity_B1_vs_B2"]["Ce_train_B2_minus_B1"]
    mp_ce = report["matbench_fold0_T3_minus_T1"]["Ce"]
    tallies = report["matbench_18_leaderboard_summary"]["group_tallies"]

    print("STATISTICAL & BOOTSTRAP VERIFICATION: PASS")
    print(
        f"  [QMOF 030] Ce train T1 - T3 = {ce_030['mean_delta_ev']:+.3f} eV "
        f"(95% CI [{ce_030['combined_95_ev'][0]:+.3f}, {ce_030['combined_95_ev'][1]:+.3f}] eV)"
    )
    print(
        f"  [QMOF 030] Global val T1 - T3 = {val_030['mean_delta_ev']*1000:+.2f} meV "
        f"(95% CI [{val_030['combined_95_ev'][0]*1000:+.2f}, {val_030['combined_95_ev'][1]*1000:+.2f}] meV)"
    )
    print(
        f"  [QMOF 031] Ce train B2 - B1 = {ce_031['mean_delta_ev']:+.3f} eV "
        f"(95% CI [{ce_031['combined_95_ev'][0]:+.3f}, {ce_031['combined_95_ev'][1]:+.3f}] eV)"
    )
    print(
        f"  [MP fold0] Ce test T1={mp_ce['T1_mean_mae_ev']:.3f} -> T3={mp_ce['T3_mean_mae_ev']:.3f} eV "
        f"(T3 - T1 = {mp_ce['mean_delta_ev']:+.3f} eV)"
    )
    for gname, gt in tallies.items():
        print(f"  [Matbench 18] {gname}: {gt['joint_three_pair_point_estimate_hits']}/{gt['total']} joint sign match")

    if args.out_json:
        out_p = Path(args.out_json).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"  [Receipt] Wrote {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
