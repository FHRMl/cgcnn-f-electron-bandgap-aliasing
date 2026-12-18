#!/usr/bin/env python3
"""Screen element-level atomic feature tables (atom_init.json) for exact vector degeneracy.

Implements the exact-match degeneracy check defined in Main Text Section 2.1, Table 1,
and Supporting Information Section S1 (Table S1):
- Two elements are feature-degenerate (colliding) iff their feature vectors match
  identically in every entry with zero rounding tolerance.
- Also reports minimum non-zero L1/L2 pairwise distances across distinct vectors.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

SYMBOLS_118 = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
    "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb "
    "Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr "
    "Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split()


def z_to_symbol(z: int) -> str:
    if 1 <= z <= len(SYMBOLS_118):
        return SYMBOLS_118[z - 1]
    return f"Z{z}"


def screen_table(path: Path) -> dict[str, Any]:
    raw_bytes = path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    table = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(table, dict) or not table:
        raise ValueError(f"Expected non-empty JSON object in {path}")

    z_keys = sorted(int(k) for k in table.keys())
    first_vec = table[str(z_keys[0])]
    dim = len(first_vec)

    groups_by_vec: dict[tuple[float, ...], list[int]] = defaultdict(list)
    vectors_by_z: dict[int, np.ndarray] = {}

    for z in z_keys:
        raw_vec = table[str(z)]
        if not isinstance(raw_vec, list) or len(raw_vec) != dim:
            raise ValueError(f"Inconsistent vector length at Z={z} in {path}: expected {dim}")
        vec_tuple = tuple(float(v) for v in raw_vec)
        if not all(math.isfinite(v) for v in vec_tuple):
            raise ValueError(f"Non-finite entry at Z={z} in {path}")
        groups_by_vec[vec_tuple].append(z)
        vectors_by_z[z] = np.asarray(vec_tuple, dtype=np.float64)

    degenerate_groups = []
    for vec_tuple, zs in groups_by_vec.items():
        if len(zs) > 1:
            syms = [z_to_symbol(z) for z in zs]
            degenerate_groups.append(
                {
                    "z_list": zs,
                    "symbols": syms,
                    "label": "=".join(syms),
                    "size": len(zs),
                }
            )
    degenerate_groups.sort(key=lambda g: g["z_list"][0])

    # Compute nearest non-zero L1 and L2 distance among distinct vectors
    min_nonzero_l1 = math.inf
    min_nonzero_l2 = math.inf
    nearest_distinct_pairs: list[str] = []
    for i, z_a in enumerate(z_keys):
        va = vectors_by_z[z_a]
        for z_b in z_keys[i + 1 :]:
            vb = vectors_by_z[z_b]
            diff = np.abs(va - vb)
            l1 = float(np.sum(diff))
            if l1 == 0.0:
                continue
            l2 = float(np.sqrt(np.sum(diff * diff)))
            if l1 < min_nonzero_l1 - 1e-12:
                min_nonzero_l1 = l1
                min_nonzero_l2 = l2
                nearest_distinct_pairs = [f"{z_to_symbol(z_a)}/{z_to_symbol(z_b)}"]
            elif abs(l1 - min_nonzero_l1) <= 1e-12:
                nearest_distinct_pairs.append(f"{z_to_symbol(z_a)}/{z_to_symbol(z_b)}")

    n_degenerate_elements = sum(g["size"] for g in degenerate_groups)
    return {
        "file_name": path.name,
        "bytes": len(raw_bytes),
        "sha256": sha256,
        "n_elements": len(z_keys),
        "z_min": z_keys[0],
        "z_max": z_keys[-1],
        "feature_dim": dim,
        "n_unique_vectors": len(groups_by_vec),
        "n_degenerate_groups": len(degenerate_groups),
        "n_degenerate_elements": n_degenerate_elements,
        "degenerate_groups": degenerate_groups,
        "summary_string": "; ".join(g["label"] for g in degenerate_groups) if degenerate_groups else "None",
        "min_nonzero_l1": None if math.isinf(min_nonzero_l1) else round(min_nonzero_l1, 8),
        "min_nonzero_l2": None if math.isinf(min_nonzero_l2) else round(min_nonzero_l2, 8),
        "nearest_distinct_pairs_sample": nearest_distinct_pairs[:10],
    }


def main() -> int:
    here = Path(__file__).resolve().parent
    default_tables_dir = here / "feature_tables"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--table",
        type=Path,
        action="append",
        help="Path to an atom_init.json file to screen (can be passed multiple times). Defaults to all JSONs in feature_tables/.",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to write JSON screening report.")
    parser.add_argument("--out-csv", type=Path, default=None, help="Optional path to write CSV summary table.")
    args = parser.parse_args()

    paths = args.table if args.table else sorted(default_tables_dir.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No JSON feature tables found in {default_tables_dir}")

    results = [screen_table(p) for p in paths]

    print(f"{'Table File':<30} {'Shape':<11} {'Unique':<7} {'Groups (Els)':<14} {'Degenerate Groups'}")
    print("-" * 108)
    for r in results:
        shape = f"{r['n_elements']}x{r['feature_dim']}"
        grp = f"{r['n_degenerate_groups']} ({r['n_degenerate_elements']})"
        print(f"{r['file_name']:<30} {shape:<11} {r['n_unique_vectors']:<7} {grp:<14} {r['summary_string']}")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps({"schema": "cgcnn_feature_degeneracy_screen_v1", "tables": results}, indent=2) + "\n",
            encoding="utf-8",
        )
    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "file_name",
            "sha256",
            "bytes",
            "n_elements",
            "feature_dim",
            "n_unique_vectors",
            "n_degenerate_groups",
            "n_degenerate_elements",
            "summary_string",
        ]
        with args.out_csv.open("w", encoding="utf-8", newline="\n") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for r in results:
                writer.writerow({k: r[k] for k in fields})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
