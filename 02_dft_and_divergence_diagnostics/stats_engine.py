#!/usr/bin/env python3
"""Three-layer band-gap divergence statistical engine (Main Text Section 2.3 & Table 2; SI Section S2).

Implements all pre-training band-gap divergence checks from amendment_029 (commit 08728e0):
- Coverage gate: n_L(E) >= 30 required for each compared element in Layer L; otherwise `Untestable`.
- Layer (i): near-zero-gap fraction (E_g < 0.1 eV), Split iff |Delta f_0| >= 0.10 and
  10,000-replicate nonparametric bootstrap 95% CI excludes 0 (seed = 20261121).
- Layer (ii): finite band gaps (E_g > 0.1 eV), Split iff exact empirical 1-Wasserstein distance
  W_1 >= 0.50 eV and two-sided 10,000-permutation p < 0.01 / C(m, 2) (seed = 20261121).
- Layer (iii): primary single-metal-ion subset (exactly one metal species and at least one
  common anion from {N, O, F, S, Cl, Se, Br, I}; N = 18,035 in Materials Project), plus
  strict exclusive 8-anion whitelist sensitivity subset (all non-metals restricted exclusively
  to {N, O, F, S, Cl, Se, Br, I}; N = 7,244 in Materials Project, SI Table S5c Part B),
  and side-by-side W_1 >= 0.25 eV sensitivity check (SI Table S2e) and OQMD reverse-control
  two-dataset bootstrap check SUPP-OQMD-LACE-W1-001 (SI Table S2d).

Pure CPU stdlib + NumPy implementation (zero pandas/pymatgen required).
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import gzip
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
from typing import Iterable, Sequence
import zipfile

import numpy as np

from protocol_constants import (
    ALIGNN_SPLIT_SEED,
    ALIGNN_TEST_RATIO,
    ALIGNN_VAL_RATIO,
    ANIONS,
    COVERAGE_MIN_N,
    GAP_THRESHOLD_EV,
    LAYER_I_ABS_DIFF_THRESHOLD,
    LAYER_II_W1_THRESHOLD_EV,
    LAYER_III_W1_THRESHOLD_EV,
    METALS,
    N_RESAMPLES,
    PERM_P_ALPHA,
    RNG_SEED,
    SENSITIVITY_W1_THRESHOLD_EV,
    SUPP_OQMD_DELTA_W1_THRESHOLD_EV,
    T1_ALIAS_GROUPS,
    TARGET_24_FBLOCK_ELEMENTS,
    Z_TO_SYMBOL,
    parse_element_z,
)


@dataclass(frozen=True)
class MaterialRecord:
    record_id: str
    z_set: frozenset[int]
    gap_ev: float


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def alignn_get_id_train_val_test(
    total_size: int,
    split_seed: int = ALIGNN_SPLIT_SEED,
    val_ratio: float = ALIGNN_VAL_RATIO,
    test_ratio: float = ALIGNN_TEST_RATIO,
) -> tuple[list[int], list[int], list[int]]:
    """Exact replica of usnistgov/alignn v2021.11.16 alignn/data.py get_id_train_val_test."""
    train_ratio = 1.0 - val_ratio - test_ratio
    n_train = int(train_ratio * total_size)
    n_test = int(test_ratio * total_size)
    n_val = int(val_ratio * total_size)
    ids = list(range(total_size))
    random.Random(split_seed).shuffle(ids)
    id_train = ids[:n_train]
    id_val = ids[-(n_val + n_test) : -n_test] if n_test > 0 else ids[-(n_val + n_test) :]
    id_test = ids[-n_test:] if n_test > 0 else []
    return id_train, id_val, id_test


def wasserstein_1_exact(left: Sequence[float] | np.ndarray, right: Sequence[float] | np.ndarray) -> float | None:
    """Exact 1D empirical 1-Wasserstein distance: integral of |F_left(x) - F_right(x)| dx."""
    n_l, n_r = len(left), len(right)
    if n_l == 0 or n_r == 0:
        return None
    left_counts = Counter(float(x) for x in left)
    right_counts = Counter(float(x) for x in right)
    breakpoints = sorted(left_counts.keys() | right_counts.keys())
    cum_l = 0
    cum_r = 0
    pieces: list[float] = []
    for start, stop in itertools.pairwise(breakpoints):
        cum_l += left_counts[start]
        cum_r += right_counts[start]
        pieces.append((stop - start) * abs(cum_l / n_l - cum_r / n_r))
    return math.fsum(pieces)


def permutation_test_w1(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_perm: int = N_RESAMPLES,
    seed: int = RNG_SEED,
    chunk_size: int = 250,
) -> tuple[float, float]:
    """Two-sided two-sample permutation test on exact 1D Wasserstein-1 distance."""
    n_a, n_b = int(a.shape[0]), int(b.shape[0])
    if n_a == 0 or n_b == 0:
        raise ValueError("Cannot run W1 permutation test on empty array")
    w_obs = wasserstein_1_exact(a, b)
    assert w_obs is not None

    pooled = np.concatenate([a.astype(np.float64), b.astype(np.float64)])
    m = n_a + n_b
    pooled_sorted = np.sort(pooled, kind="mergesort")
    diffs = np.diff(pooled_sorted)
    if not np.any(diffs > 0):
        return float(w_obs), 1.0

    inv_sum = (1.0 / n_a) + (1.0 / n_b)
    k_over_nb = np.arange(1, m, dtype=np.float64) / float(n_b)
    base_mask = np.zeros(m, dtype=np.uint8)
    base_mask[:n_a] = 1

    rng = np.random.default_rng(seed)
    ge_count = 0
    remaining = int(n_perm)
    while remaining > 0:
        cur = min(chunk_size, remaining)
        batch = np.broadcast_to(base_mask, (cur, m)).copy()
        batch = rng.permuted(batch, axis=1)
        cum_a = np.cumsum(batch[:, :-1], axis=1, dtype=np.float64)
        w_batch = np.abs(cum_a * inv_sum - k_over_nb) @ diffs
        ge_count += int(np.sum(w_batch >= w_obs - 1e-12))
        remaining -= cur

    p_val = float((1 + ge_count) / (n_perm + 1))
    return float(w_obs), p_val


def bootstrap_diff_proportions(
    k_a: int,
    n_a: int,
    k_b: int,
    n_b: int,
    *,
    n_boot: int = N_RESAMPLES,
    seed: int = RNG_SEED,
) -> tuple[float, list[float]]:
    """Nonparametric bootstrap 95% confidence interval for f_{0,B} - f_{0,A}."""
    p_a = k_a / n_a
    p_b = k_b / n_b
    rng = np.random.default_rng(seed)
    boot_a = rng.binomial(n_a, p_a, size=n_boot) / float(n_a)
    boot_b = rng.binomial(n_b, p_b, size=n_boot) / float(n_b)
    diff = boot_b - boot_a
    lo, hi = np.quantile(diff, [0.025, 0.975])
    return float(p_b - p_a), [float(lo), float(hi)]


def _multinomial_w1_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int,
    rng: np.random.Generator,
    chunk_size: int = 500,
) -> np.ndarray:
    n_a, n_b = int(a.shape[0]), int(b.shape[0])
    support = np.unique(np.concatenate([a.astype(np.float64), b.astype(np.float64)]))
    if support.shape[0] <= 1:
        return np.zeros(n_boot, dtype=np.float64)
    du = np.diff(support)
    idx_a = np.searchsorted(support, a.astype(np.float64))
    idx_b = np.searchsorted(support, b.astype(np.float64))
    p_a = np.bincount(idx_a, minlength=support.shape[0]).astype(np.float64) / float(n_a)
    p_b = np.bincount(idx_b, minlength=support.shape[0]).astype(np.float64) / float(n_b)
    p_a /= p_a.sum()
    p_b /= p_b.sum()

    out = np.empty(n_boot, dtype=np.float64)
    pos = 0
    while pos < n_boot:
        cur = min(chunk_size, n_boot - pos)
        ca = rng.multinomial(n_a, p_a, size=cur)
        cb = rng.multinomial(n_b, p_b, size=cur)
        cdf_a = np.cumsum(ca[:, :-1], axis=1, dtype=np.float64) / float(n_a)
        cdf_b = np.cumsum(cb[:, :-1], axis=1, dtype=np.float64) / float(n_b)
        out[pos : pos + cur] = np.abs(cdf_a - cdf_b) @ du
        pos += cur
    return out


def evaluate_supp_oqmd_lace_w1(
    mp_records: Sequence[MaterialRecord],
    oqmd_records: Sequence[MaterialRecord],
    *,
    n_boot: int = N_RESAMPLES,
    seed: int = RNG_SEED,
) -> dict:
    """Evaluate OQMD frozen-core Ce_3 reverse-control check (SUPP-OQMD-LACE-W1-001)."""
    mp_la = element_layer_arrays(mp_records, parse_element_z("La"))
    mp_ce = element_layer_arrays(mp_records, parse_element_z("Ce"))
    oq_la = element_layer_arrays(oqmd_records, parse_element_z("La"))
    oq_ce = element_layer_arrays(oqmd_records, parse_element_z("Ce"))

    layers_out = {}
    for idx, layer_key in enumerate(("layer_ii", "layer_iii")):
        a_mp, b_mp = mp_la[layer_key], mp_ce[layer_key]
        a_oq, b_oq = oq_la[layer_key], oq_ce[layer_key]
        counts = {
            "mp_La": int(len(a_mp)),
            "mp_Ce": int(len(b_mp)),
            "oqmd_La": int(len(a_oq)),
            "oqmd_Ce": int(len(b_oq)),
        }
        if min(counts.values()) < COVERAGE_MIN_N:
            layers_out[layer_key] = {"counts": counts, "verdict": "Untestable", "confirmed": False}
            continue
        w1_mp = wasserstein_1_exact(a_mp, b_mp)
        w1_oq = wasserstein_1_exact(a_oq, b_oq)
        assert w1_mp is not None and w1_oq is not None
        delta_obs = float(w1_mp - w1_oq)
        rng = np.random.default_rng(seed + idx + 10)
        diff_boot = _multinomial_w1_bootstrap(a_mp, b_mp, n_boot=n_boot, rng=rng) - _multinomial_w1_bootstrap(
            a_oq, b_oq, n_boot=n_boot, rng=rng
        )
        lo, hi = np.quantile(diff_boot, [0.025, 0.975])
        confirmed = bool(delta_obs >= SUPP_OQMD_DELTA_W1_THRESHOLD_EV and lo > 0.0)
        layers_out[layer_key] = {
            "counts": counts,
            "w1_mp_ev": float(w1_mp),
            "w1_oqmd_ev": float(w1_oq),
            "delta_w1_ev": delta_obs,
            "boot_interval_95": [float(lo), float(hi)],
            "threshold_delta_w1_ev": SUPP_OQMD_DELTA_W1_THRESHOLD_EV,
            "confirmed": confirmed,
            "verdict": "Confirmed" if confirmed else "Not confirmed",
        }
    return {
        "prediction_id": "SUPP-OQMD-LACE-W1-001",
        "overall_confirmed_both_layers": bool(
            layers_out["layer_ii"]["confirmed"] and layers_out["layer_iii"]["confirmed"]
        ),
        "layers": layers_out,
    }


def is_primary_single_metal_ion(z_set: frozenset[int], target_z: int | None = None) -> bool:
    """Primary single-metal-ion filter: exactly 1 metal species and >=1 common 8-anion (N = 18,035 in MP)."""
    metals = z_set & METALS
    if len(metals) != 1 or not (z_set & ANIONS):
        return False
    return True if target_z is None else (metals == {target_z})


def is_strict_eight_anion_single_metal(z_set: frozenset[int], target_z: int | None = None) -> bool:
    """Strict 8-anion sensitivity filter: single metal and ALL non-metals in {N,O,F,S,Cl,Se,Br,I} (N = 7,244 in MP)."""
    metals = z_set & METALS
    nonmetals = z_set - METALS
    if len(metals) != 1 or not nonmetals or not (nonmetals <= ANIONS):
        return False
    return True if target_z is None else (metals == {target_z})


def element_layer_arrays(records: Sequence[MaterialRecord], target_z: int) -> dict[str, np.ndarray]:
    """Extract band-gap arrays across Layer (i), Layer (ii), primary Layer (iii), and strict 8-anion Layer (iii)."""
    gaps_i: list[float] = []
    gaps_iii: list[float] = []
    gaps_iii_strict: list[float] = []
    for rec in records:
        if target_z not in rec.z_set:
            continue
        gaps_i.append(rec.gap_ev)
        if is_primary_single_metal_ion(rec.z_set, target_z):
            gaps_iii.append(rec.gap_ev)
            if is_strict_eight_anion_single_metal(rec.z_set, target_z):
                gaps_iii_strict.append(rec.gap_ev)
    arr_i = np.asarray(gaps_i, dtype=np.float64)
    return {
        "layer_i": arr_i,
        "layer_ii": arr_i[arr_i > GAP_THRESHOLD_EV],
        "layer_iii": np.asarray(gaps_iii, dtype=np.float64),
        "layer_iii_strict_8anion": np.asarray(gaps_iii_strict, dtype=np.float64),
    }


def _summary_quantiles(arr: np.ndarray) -> dict[str, float | None]:
    if len(arr) == 0:
        return {"median_ev": None, "q25_ev": None, "q75_ev": None, "iqr_ev": None}
    q25, med, q75 = np.quantile(arr, [0.25, 0.5, 0.75], method="linear")
    return {"median_ev": float(med), "q25_ev": float(q25), "q75_ev": float(q75), "iqr_ev": float(q75 - q25)}


def summarize_element_layers(records: Sequence[MaterialRecord], target_z: int) -> dict:
    arrays = element_layer_arrays(records, target_z)
    out: dict[str, object] = {"symbol": Z_TO_SYMBOL[target_z], "z": int(target_z)}
    for key in ("layer_i", "layer_ii", "layer_iii", "layer_iii_strict_8anion"):
        arr = arrays[key]
        n = int(len(arr))
        k_lt = int(np.sum(arr < GAP_THRESHOLD_EV)) if n > 0 else 0
        out[key] = {
            "n": n,
            "k_lt_0p1": k_lt,
            "n_eq_0p1": int(np.sum(arr == GAP_THRESHOLD_EV)) if n > 0 else 0,
            "frac_lt_0p1": float(k_lt / n) if n > 0 else None,
            **_summary_quantiles(arr),
            "coverage_ok": bool(n >= COVERAGE_MIN_N),
        }
    return out


def evaluate_group_layer_i(
    group_name: str,
    elements: Sequence[str],
    elem_summaries: dict[str, dict],
    *,
    n_boot: int = N_RESAMPLES,
    seed: int = RNG_SEED,
) -> dict:
    eligible = [el for el in elements if elem_summaries[el]["layer_i"]["n"] >= COVERAGE_MIN_N]
    counts = {el: elem_summaries[el]["layer_i"]["n"] for el in elements}
    fracs = {el: elem_summaries[el]["layer_i"]["frac_lt_0p1"] for el in elements}
    if len(eligible) < 2:
        return {
            "alias_group": group_name,
            "layer": "layer_i",
            "classification": "Untestable",
            "eligible_elements": eligible,
            "counts": counts,
            "fracs_lt_0p1": fracs,
            "delta_f0": None,
            "boot_interval_95": None,
        }
    pairs = list(itertools.combinations(eligible, 2))
    best_pair = None
    best_abs = -1.0
    best_res = None
    any_sig = False
    for idx, (el_a, el_b) in enumerate(pairs):
        sa, sb = elem_summaries[el_a]["layer_i"], elem_summaries[el_b]["layer_i"]
        diff, interval = bootstrap_diff_proportions(
            sa["k_lt_0p1"], sa["n"], sb["k_lt_0p1"], sb["n"], n_boot=n_boot, seed=seed + idx
        )
        sig = (abs(diff) >= LAYER_I_ABS_DIFF_THRESHOLD) and (interval[0] > 0.0 or interval[1] < 0.0)
        any_sig = any_sig or sig
        if abs(diff) > best_abs:
            best_abs = abs(diff)
            best_pair = f"{el_a}/{el_b}"
            best_res = (diff, interval)
    assert best_res is not None
    return {
        "alias_group": group_name,
        "layer": "layer_i",
        "classification": "Split" if any_sig else "Concordant",
        "tested_pair": best_pair,
        "eligible_elements": eligible,
        "counts": counts,
        "fracs_lt_0p1": fracs,
        "delta_f0": float(best_res[0]),
        "abs_delta_f0": float(abs(best_res[0])),
        "boot_interval_95": best_res[1],
    }


def evaluate_group_layer_w1(
    group_name: str,
    layer_key: str,
    elements: Sequence[str],
    elem_arrays: dict[str, dict[str, np.ndarray]],
    elem_summaries: dict[str, dict],
    w1_threshold_ev: float,
    *,
    n_perm: int = N_RESAMPLES,
    seed: int = RNG_SEED,
) -> dict:
    eligible = [el for el in elements if elem_summaries[el][layer_key]["n"] >= COVERAGE_MIN_N]
    counts = {el: elem_summaries[el][layer_key]["n"] for el in elements}
    medians = {el: elem_summaries[el][layer_key]["median_ev"] for el in elements}
    if len(eligible) < 2:
        return {
            "alias_group": group_name,
            "layer": layer_key,
            "classification": "Untestable",
            "classification_w1_0p25": "Untestable",
            "changed_at_0p25": False,
            "eligible_elements": eligible,
            "counts": counts,
            "medians_ev": medians,
            "w1_ev": None,
            "perm_p_value": None,
        }
    pairs = list(itertools.combinations(eligible, 2))
    alpha_eff = PERM_P_ALPHA / float(len(pairs))
    best_pair = None
    best_w1 = -1.0
    best_p = 1.0
    any_sig = False
    any_sig_0p25 = False
    for idx, (el_a, el_b) in enumerate(pairs):
        w1_val, p_val = permutation_test_w1(
            elem_arrays[el_a][layer_key], elem_arrays[el_b][layer_key], n_perm=n_perm, seed=seed + idx
        )
        if w1_val >= w1_threshold_ev and p_val < alpha_eff:
            any_sig = True
        if w1_val >= SENSITIVITY_W1_THRESHOLD_EV and p_val < alpha_eff:
            any_sig_0p25 = True
        if w1_val > best_w1:
            best_w1 = w1_val
            best_p = p_val
            best_pair = f"{el_a}/{el_b}"
    cls_050 = "Split" if any_sig else "Concordant"
    cls_025 = "Split" if any_sig_0p25 else "Concordant"
    return {
        "alias_group": group_name,
        "layer": layer_key,
        "classification": cls_050,
        "classification_w1_0p25": cls_025,
        "changed_at_0p25": cls_050 != cls_025,
        "tested_pair": best_pair,
        "eligible_elements": eligible,
        "counts": counts,
        "medians_ev": medians,
        "w1_ev": float(best_w1),
        "perm_p_value": float(best_p),
        "alpha_effective": float(alpha_eff),
    }


def evaluate_dataset_three_layers(
    dataset_id: str,
    records: Sequence[MaterialRecord],
    target_elements: Iterable[str] = TARGET_24_FBLOCK_ELEMENTS,
    alias_groups: Sequence[tuple[str, Sequence[str]]] = T1_ALIAS_GROUPS,
    *,
    n_resamples: int = N_RESAMPLES,
    seed: int = RNG_SEED,
) -> dict:
    elem_arrays: dict[str, dict[str, np.ndarray]] = {}
    elem_summaries: dict[str, dict] = {}
    for sym in target_elements:
        z = parse_element_z(sym)
        elem_arrays[sym] = element_layer_arrays(records, z)
        elem_summaries[sym] = summarize_element_layers(records, z)

    groups_out: dict[str, dict[str, dict]] = {
        "layer_i": {},
        "layer_ii": {},
        "layer_iii": {},
        "layer_iii_strict_8anion": {},
    }
    for g_idx, (g_name, g_els) in enumerate(alias_groups):
        groups_out["layer_i"][g_name] = evaluate_group_layer_i(
            g_name, g_els, elem_summaries, n_boot=n_resamples, seed=seed + 100 * g_idx + 1
        )
        groups_out["layer_ii"][g_name] = evaluate_group_layer_w1(
            g_name, "layer_ii", g_els, elem_arrays, elem_summaries, LAYER_II_W1_THRESHOLD_EV,
            n_perm=n_resamples, seed=seed + 100 * g_idx + 2,
        )
        groups_out["layer_iii"][g_name] = evaluate_group_layer_w1(
            g_name, "layer_iii", g_els, elem_arrays, elem_summaries, LAYER_III_W1_THRESHOLD_EV,
            n_perm=n_resamples, seed=seed + 100 * g_idx + 3,
        )
        groups_out["layer_iii_strict_8anion"][g_name] = evaluate_group_layer_w1(
            g_name, "layer_iii_strict_8anion", g_els, elem_arrays, elem_summaries, LAYER_III_W1_THRESHOLD_EV,
            n_perm=n_resamples, seed=seed + 100 * g_idx + 4,
        )

    n_primary_ionic = sum(1 for r in records if is_primary_single_metal_ion(r.z_set))
    n_strict_ionic = sum(1 for r in records if is_strict_eight_anion_single_metal(r.z_set))
    return {
        "dataset_id": dataset_id,
        "n_records": len(records),
        "n_primary_single_metal_ion": n_primary_ionic,
        "n_strict_eight_anion_single_metal": n_strict_ionic,
        "elements": elem_summaries,
        "groups": groups_out,
    }


def load_records_from_summary_csv(csv_path: Path, id_col: str, elements_col: str, gap_col: str) -> list[MaterialRecord]:
    """Load MaterialRecord list from a lightweight Zenodo composition+gap CSV."""
    out: list[MaterialRecord] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            raw_els = row[elements_col].replace(",", " ").replace(";", " ").split()
            if all(tok.isdigit() for tok in raw_els):
                z_set = frozenset(int(tok) for tok in raw_els)
            else:
                z_set = frozenset(parse_element_z(tok) for tok in raw_els)
            out.append(MaterialRecord(record_id=row[id_col], z_set=z_set, gap_ev=float(row[gap_col])))
    return out


def _detect_columns(csv_path: Path) -> tuple[str, str, str]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        cols = next(csv.reader(fh))
    id_col = next(c for c in cols if c in ("id", "record_id", "qmof_id", "jid", "entry_id", "position"))
    el_col = next(c for c in cols if c in ("elements", "elements_z", "z_list"))
    gap_col = next(c for c in cols if c in ("target", "gap_ev", "target_ev", "bandgap_ev", "bandgap_pbe_ev", "pbe_gap"))
    return id_col, el_col, gap_col


def main() -> int:
    env_data = os.environ.get("ZENODO_DATA_DIR")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(env_data) if env_data else None,
        help="Path to extracted Zenodo archive root (or set ZENODO_DATA_DIR)",
    )
    parser.add_argument(
        "--n-resamples",
        type=int,
        default=N_RESAMPLES,
        help="Number of permutation/bootstrap draws (default: 10000 matching manuscript)",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON receipt output path")
    args = parser.parse_args()

    if args.data_dir is None:
        parser.error("Provide --data-dir <extracted_zenodo_archive> or set ZENODO_DATA_DIR.")

    mp_csv = args.data_dir / "splits_and_manifests" / "matbench_mp_gap" / "materials.csv"
    ext_dir = args.data_dir / "metadata_and_features" / "external_divergence_3layer"

    datasets_to_eval: list[tuple[str, Path]] = []
    if mp_csv.is_file():
        datasets_to_eval.append(("matbench_mp_gap", mp_csv))
    for ds_id, fname in (
        ("jarvis_opt", "jarvis_optb88vdw_train_44578_target24_gaps.csv"),
        ("jarvis_mbj", "jarvis_tbmbj_train_14537_target24_gaps.csv"),
        ("oqmd", "oqmd_2021_816735_target24_gaps.csv"),
        ("qmof_train_d", "qmof_train_d_16238_compositions_and_gaps.csv"),
    ):
        cand = ext_dir / fname
        if cand.is_file():
            datasets_to_eval.append((ds_id, cand))

    if not datasets_to_eval:
        raise FileNotFoundError(f"Could not locate summary CSVs under {args.data_dir}")

    results: dict[str, dict] = {}
    loaded_records: dict[str, list[MaterialRecord]] = {}
    for ds_id, csv_path in datasets_to_eval:
        id_c, el_c, gap_c = _detect_columns(csv_path)
        recs = load_records_from_summary_csv(csv_path, id_c, el_c, gap_c)
        loaded_records[ds_id] = recs
        res = evaluate_dataset_three_layers(ds_id, recs, n_resamples=args.n_resamples)
        results[ds_id] = res
        print(
            f"[{ds_id}] N={res['n_records']:,} (primary ionic={res['n_primary_single_metal_ion']:,}, "
            f"strict 8-anion={res['n_strict_eight_anion_single_metal']:,})"
        )
        for g_name in ("La/Ce", "Sm/Gd", "Ho/Er", "Th/Np"):
            g3 = res["groups"]["layer_iii"][g_name]
            w1_str = f"{g3['w1_ev']:.3f} eV" if g3["w1_ev"] is not None else "N/A"
            print(f"  Layer (iii) {g_name:<7}: {g3['classification']:<11} (W1={w1_str}, counts={g3['counts']})")

    supp_oqmd = None
    if "matbench_mp_gap" in loaded_records and "oqmd" in loaded_records:
        supp_oqmd = evaluate_supp_oqmd_lace_w1(
            loaded_records["matbench_mp_gap"], loaded_records["oqmd"], n_boot=args.n_resamples
        )
        l3 = supp_oqmd["layers"]["layer_iii"]
        print(
            f"[SUPP-OQMD-LACE-W1-001] Layer (iii) Delta W1 = {l3['delta_w1_ev']:.3f} eV "
            f"(95% CI {l3['boot_interval_95']}) -> {l3['verdict']}"
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(
                {
                    "schema": "cgcnn_three_layer_divergence_stats_v1",
                    "n_resamples": args.n_resamples,
                    "rng_seed": RNG_SEED,
                    "datasets": results,
                    "supp_oqmd_lace_w1_001": supp_oqmd,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
