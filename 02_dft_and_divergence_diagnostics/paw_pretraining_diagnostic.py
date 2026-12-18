#!/usr/bin/env python3
"""Pre-training PAW f-electron core/valence and f-shell occupancy diagnostic check.

Cross-checks any element-level atomic feature table (atom_init.json) against database
VASP PAW pseudopotential metadata tables (zero raw POTCAR files required) to flag
high-risk degenerate element pairs prior to GNN training (Main Text Sections 2.3 & 3.1,
Table 2; Supporting Information Sections S2, S3, and S9, Tables S2f & S3a).

Evaluates both diagnostic stages documented in SI Section S9:
- Stage 1 (PAW-only prior rule): flags pairs where one member places partially occupied
  4f electrons in the PAW valence window while the partner has an empty or frozen-core 4f
  shell; marks valence-5f pairs (Th/Np) as `undecided` when both share valence-5f PAW.
- Stage 2 (PAW + ground-state f-shell occupancy): incorporates closed-shell empty f^0
  (e.g., 5f^0 Th(IV)) versus open-shell partially occupied valence f^n (e.g., 5f^n Np),
  flagging Th/Np as `Split`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import itertools
import json
import os
from pathlib import Path
from typing import Any

from protocol_constants import Z_TO_SYMBOL

DATABASES = (
    ("materials_project", "mp_f_treatment", "mp_f_occupancy", "mp_paw_label"),
    ("qmof", "qmof_f_treatment", "qmof_f_occupancy", "qmof_paw_title"),
    ("jarvis_dft", "jarvis_f_treatment", "jarvis_f_occupancy", "jarvis_paw_label"),
    ("oqmd_2021", "oqmd_f_treatment", "oqmd_f_occupancy", "oqmd_paw_label"),
)


def find_degenerate_groups(feature_table_path: Path) -> list[tuple[str, list[str]]]:
    raw = json.loads(feature_table_path.read_text(encoding="utf-8"))
    by_vec: dict[tuple[float, ...], list[int]] = defaultdict(list)
    for z_str, vec in raw.items():
        by_vec[tuple(float(x) for x in vec)].append(int(z_str))
    groups: list[tuple[str, list[str]]] = []
    for zs in by_vec.values():
        if len(zs) > 1:
            zs_sorted = sorted(zs)
            syms = [Z_TO_SYMBOL.get(z, f"Z{z}") for z in zs_sorted]
            groups.append(("/".join(syms), syms))
    groups.sort(key=lambda item: item[0])
    return groups


def classify_pair_risk(
    treat_a: str,
    occ_a: str,
    treat_b: str,
    occ_b: str,
) -> tuple[str, str, str]:
    """Return (paw_only_prior, paw_plus_occupancy_prior, rationale)."""
    if "absent" in (treat_a, treat_b) or not treat_a or not treat_b:
        return "Untestable (absent)", "Untestable (absent)", "One or both elements absent from database"

    low_gap_valence = {"valence_4f", "valence_5f"}
    closed_or_frozen_4f = {"empty_4f", "frozen_4f"}

    # Stage 1: Pure PAW core/valence partition rule
    if (treat_a in closed_or_frozen_4f and treat_b == "valence_4f") or (
        treat_b in closed_or_frozen_4f and treat_a == "valence_4f"
    ):
        paw_only = "Split"
    elif treat_a in closed_or_frozen_4f and treat_b in closed_or_frozen_4f:
        paw_only = "Concordant"
    elif treat_a == "valence_5f" and treat_b == "valence_5f":
        paw_only = "undecided"
    elif treat_a == treat_b and treat_a in low_gap_valence:
        paw_only = "undecided"
    else:
        paw_only = "Split"

    # Stage 2: PAW partition + ground-state f-shell occupancy (empty f^0 vs open-shell valence f^n)
    def effective_regime(treat: str, occ: str) -> str:
        if treat in closed_or_frozen_4f or occ in ("4f0", "5f0", "frozen_4f"):
            return "empty_or_frozen_f"
        return "open_valence_f"

    reg_a = effective_regime(treat_a, occ_a)
    reg_b = effective_regime(treat_b, occ_b)
    if reg_a != reg_b:
        paw_occ = "Split"
        rationale = f"Divergent f-electron regime ({treat_a}/{occ_a} vs {treat_b}/{occ_b})"
    else:
        paw_occ = "Concordant" if paw_only == "Concordant" else "Same-regime valence f (check empirical W1 / U)"
        rationale = f"Matched f-electron regime ({treat_a}/{occ_a} vs {treat_b}/{occ_b})"

    return paw_only, paw_occ, rationale


def load_paw_metadata(csv_path: Path) -> dict[str, dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        return {row["element"].strip(): row for row in csv.DictReader(fh)}


def run_pretraining_diagnostic(feature_table_path: Path, paw_csv_path: Path) -> list[dict[str, Any]]:
    paw_meta = load_paw_metadata(paw_csv_path)
    groups = find_degenerate_groups(feature_table_path)
    rows: list[dict[str, Any]] = []

    for group_label, syms in groups:
        for db_name, treat_col, occ_col, paw_col in DATABASES:
            # Evaluate pairwise across group members covered in metadata table
            covered = [s for s in syms if s in paw_meta]
            if len(covered) < 2:
                continue
            for el_a, el_b in itertools.combinations(covered, 2):
                ra, rb = paw_meta[el_a], paw_meta[el_b]
                paw_only, paw_occ, rationale = classify_pair_risk(
                    ra[treat_col], ra[occ_col], rb[treat_col], rb[occ_col]
                )
                rows.append(
                    {
                        "feature_table": feature_table_path.name,
                        "degenerate_group": group_label,
                        "pair": f"{el_a}/{el_b}",
                        "database": db_name,
                        "paw_a": ra[paw_col],
                        "paw_b": rb[paw_col],
                        "f_treatment_a": ra[treat_col],
                        "f_treatment_b": rb[treat_col],
                        "f_occupancy_a": ra[occ_col],
                        "f_occupancy_b": rb[occ_col],
                        "stage1_paw_only_prior": paw_only,
                        "stage2_paw_plus_occupancy_prior": paw_occ,
                        "high_risk_flag": paw_occ == "Split",
                        "rationale": rationale,
                    }
                )
    return rows


def main() -> int:
    here = Path(__file__).resolve().parent
    repo_root = here.parent
    env_data = os.environ.get("ZENODO_DATA_DIR")

    default_paw = here / "metadata" / "cross_database_paw_f_electron_conventions.csv"
    if env_data:
        cand = Path(env_data) / "metadata_and_features" / "dft_paw_metadata" / "cross_database_paw_f_electron_metadata.csv"
        if cand.is_file():
            # We still default to our structured conventions table if columns differ, or allow explicit --paw-metadata
            pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--feature-table",
        type=Path,
        default=repo_root / "01_feature_degeneracy" / "feature_tables" / "T1_cgcnn_92d.json",
        help="Path to atom_init.json feature table to screen",
    )
    parser.add_argument(
        "--paw-metadata",
        type=Path,
        default=default_paw,
        help="Path to cross-database PAW f-electron metadata CSV (titles/Z_val only; zero raw POTCAR)",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--out-csv", type=Path, default=None, help="Optional CSV output path")
    args = parser.parse_args()

    rows = run_pretraining_diagnostic(args.feature_table, args.paw_metadata)
    key_pairs = {"La/Ce", "Sm/Gd", "Ho/Er", "Th/Np"}
    print(f"Pre-training PAW & f-occupancy diagnostic for {args.feature_table.name}:")
    print(f"{'Database':<19} {'Pair':<8} {'PAW Labels':<32} {'Stage 1 (PAW)':<16} {'Stage 2 (PAW+Occ)'}")
    print("-" * 104)
    for r in rows:
        if r["pair"] in key_pairs:
            paws = f"{r['paw_a']} vs {r['paw_b']}"
            print(
                f"{r['database']:<19} {r['pair']:<8} {paws:<32} "
                f"{r['stage1_paw_only_prior']:<16} {r['stage2_paw_plus_occupancy_prior']}"
            )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(
                {
                    "schema": "cgcnn_paw_pretraining_diagnostic_v1",
                    "feature_table": args.feature_table.name,
                    "paw_metadata": args.paw_metadata.name,
                    "zero_raw_potcar_files": True,
                    "evaluations": rows,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    if args.out_csv is not None and rows:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", encoding="utf-8", newline="\n") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
