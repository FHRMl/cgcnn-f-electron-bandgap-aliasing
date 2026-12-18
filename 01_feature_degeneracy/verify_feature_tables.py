#!/usr/bin/env python3
"""Verify SHA-256 checksums, cross-version equivalences, and exact collision groups for T1, T2, T3, B1, and B2.

Reproduces Main Text Table 1 and Supporting Information Section S1 (Table S1) and Section S7 (Table S7b).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from screen_feature_degeneracy import screen_table, z_to_symbol

EXPECTED_TABLES: dict[str, dict[str, Any]] = {
    "T1_cgcnn_92d.json": {
        "arm": "T1 (archived LF)",
        "sha256": "aab9b30f300e1b871b560ef2a715c4356880349293b222b4a14608ff872c80fe",
        "bytes": 28393,
        "n_elements": 100,
        "feature_dim": 92,
        "n_unique_vectors": 92,
        "groups_z": [
            [57, 58],
            [62, 64],
            [67, 68],
            [90, 93],
            [95, 96],
            [97, 98, 99, 100],
        ],
    },
    "T1_cgcnn_upstream_92d.json": {
        "arm": "T1 (upstream txie-93/cgcnn@f42ab23)",
        "sha256": "cb90bd2257dbf8cfc4e6b2b6d4348d4616e8e9680f1339b1461137032e0f1894",
        "bytes": 28392,
        "n_elements": 100,
        "feature_dim": 92,
        "n_unique_vectors": 92,
        "groups_z": [
            [57, 58],
            [62, 64],
            [67, 68],
            [90, 93],
            [95, 96],
            [97, 98, 99, 100],
        ],
    },
    "T2_qmof_72d.json": {
        "arm": "T2 (Andrew-S-Rosen/QMOF@26f5197558)",
        "sha256": "8296c435934fc45073e22d01af2d4a43b58298f0df8b90ee5d4e37800eab7a80",
        "bytes": None,
        "n_elements": 103,
        "feature_dim": 72,
        "n_unique_vectors": 86,
        "groups_z": [
            [58, 60, 62],
            [61, 63, 65],
            [64, 66, 67, 68],
            [90, 91, 93, 94],
            [95, 96, 97, 98, 99, 100, 101, 102],
        ],
    },
    "T2_qmof_pub_72d.json": {
        "arm": "T2 (Andrew-S-Rosen/QMOF@6c4d449e13 publication-date)",
        "sha256": "0dd43d5bb5873b605e81bb111bf445c4739f4baa5b10ff7f7a6ecf8ee6dbc1ce",
        "bytes": None,
        "n_elements": 103,
        "feature_dim": 72,
        "n_unique_vectors": 86,
        "groups_z": [
            [58, 60, 62],
            [61, 63, 65],
            [64, 66, 67, 68],
            [90, 91, 93, 94],
            [95, 96, 97, 98, 99, 100, 101, 102],
        ],
    },
    "T3_esnet_70d.json": {
        "arm": "T3 (zzz-sl/ESNet@90032b2e)",
        "sha256": "36f5b30ea50565eaea5ab56a6554eae602ed871efdd89d3fd67a756441f9e114",
        "bytes": None,
        "n_elements": 118,
        "feature_dim": 70,
        "n_unique_vectors": 118,
        "groups_z": [],
    },
    "B1_identity_96d.json": {
        "arm": "B1 (T1 + 4-bit degenerate-element identity code)",
        "sha256": "4a284adec2fe95c9cec2c073a5872634aa513e1a27701d4a95d73cae2f5fe22a",
        "bytes": None,
        "n_elements": 100,
        "feature_dim": 96,
        "n_unique_vectors": 100,
        "groups_z": [],
    },
    "B2_null_control_96d.json": {
        "arm": "B2 (T1 + 4-bit frequency-matched null control)",
        "sha256": "4dc54420988384d7780869855875fe61e3ba6d3dbdeb61a607d71e09ad7a5354",
        "bytes": None,
        "n_elements": 100,
        "feature_dim": 96,
        "n_unique_vectors": 92,
        "groups_z": [
            [57, 58],
            [62, 64],
            [67, 68],
            [90, 93],
            [95, 96],
            [97, 98, 99, 100],
        ],
    },
}


def verify_all(tables_dir: Path, data_dir: Path | None = None) -> dict[str, Any]:
    verified: dict[str, Any] = {}
    for fname, spec in EXPECTED_TABLES.items():
        fpath = tables_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing required feature table: {fpath}")
        res = screen_table(fpath)
        if res["sha256"] != spec["sha256"]:
            raise AssertionError(f"{fname} SHA-256 mismatch: {res['sha256']} != {spec['sha256']}")
        if spec["bytes"] is not None and res["bytes"] != spec["bytes"]:
            raise AssertionError(f"{fname} byte size mismatch: {res['bytes']} != {spec['bytes']}")
        if res["n_elements"] != spec["n_elements"] or res["feature_dim"] != spec["feature_dim"]:
            raise AssertionError(f"{fname} shape mismatch: {res['n_elements']}x{res['feature_dim']}")
        if res["n_unique_vectors"] != spec["n_unique_vectors"]:
            raise AssertionError(f"{fname} unique count mismatch: {res['n_unique_vectors']} != {spec['n_unique_vectors']}")
        got_groups = [g["z_list"] for g in res["degenerate_groups"]]
        if got_groups != spec["groups_z"]:
            raise AssertionError(f"{fname} collision groups mismatch: {got_groups} != {spec['groups_z']}")
        verified[fname] = {"arm": spec["arm"], **res}

    # 1. Verify T1 LF vs upstream byte & dictionary equivalence
    t1_lf_raw = (tables_dir / "T1_cgcnn_92d.json").read_bytes()
    t1_up_raw = (tables_dir / "T1_cgcnn_upstream_92d.json").read_bytes()
    if t1_lf_raw != t1_up_raw + b"\n":
        raise AssertionError("T1_cgcnn_92d.json and T1_cgcnn_upstream_92d.json must differ solely by 1 trailing LF")
    if json.loads(t1_lf_raw.decode("utf-8")) != json.loads(t1_up_raw.decode("utf-8")):
        raise AssertionError("Parsed T1 dictionaries differ")

    # 2. Verify T2 2021-10-05 vs 2021-07-27 publication-date equivalence
    t2_cur = json.loads((tables_dir / "T2_qmof_72d.json").read_text(encoding="utf-8"))
    t2_pub = json.loads((tables_dir / "T2_qmof_pub_72d.json").read_text(encoding="utf-8"))
    diff_z = sorted(int(z) for z in t2_cur if t2_cur[z] != t2_pub[z])
    if diff_z != [57, 71, 89, 103]:
        raise AssertionError(f"Expected T2 pub vs cur diffs only at [57, 71, 89, 103], got {diff_z}")
    for z in diff_z:
        v_cur = t2_cur[str(z)]
        v_pub = t2_pub[str(z)]
        diff_idx = [i for i, (a, b) in enumerate(zip(v_cur, v_pub)) if a != b]
        if diff_idx != [2, 18]:
            raise AssertionError(f"Expected T2 bit swap at indices [2, 18] for Z={z}, got {diff_idx}")

    # 3. Optional cross-check against Zenodo archive directory if provided
    zenodo_matches: dict[str, str] = {}
    if data_dir is not None:
        zen_feat_dir = data_dir / "metadata_and_features"
        if zen_feat_dir.is_dir():
            known_hashes = {spec["sha256"]: fname for fname, spec in EXPECTED_TABLES.items()}
            for zf in sorted(zen_feat_dir.rglob("*.json")):
                h = hashlib.sha256(zf.read_bytes()).hexdigest()
                if h in known_hashes:
                    zenodo_matches[zf.relative_to(data_dir).as_posix()] = known_hashes[h]

    return {
        "schema": "cgcnn_feature_table_verification_v1",
        "status": "PASS",
        "t1_lf_vs_upstream_only_trailing_lf": True,
        "t1_parsed_dict_equal": True,
        "t2_pub_vs_cur_collision_groups_identical": True,
        "t2_pub_vs_cur_singleton_bit_swap_elements": [f"{z_to_symbol(z)}(Z={z})" for z in diff_z],
        "zenodo_cross_verified_files": zenodo_matches,
        "tables": verified,
    }


def main() -> int:
    here = Path(__file__).resolve().parent
    env_data = os.environ.get("ZENODO_DATA_DIR")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=here / "feature_tables",
        help="Directory containing T1, T2, T3, B1, and B2 JSON files",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(env_data) if env_data else None,
        help="Optional extracted Zenodo archive root (or ZENODO_DATA_DIR) for cross-verification",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to write verification receipt JSON")
    args = parser.parse_args()

    receipt = verify_all(args.tables_dir, args.data_dir)
    print("FEATURE TABLE VERIFICATION: PASS (7/7 SHA-256 digests & exact collision topologies verified)")
    for fname, rec in receipt["tables"].items():
        print(
            f"  [OK] {fname:<28} | {rec['n_elements']:>3}x{rec['feature_dim']:<2} | "
            f"sha256={rec['sha256'][:16]}... | groups={rec['n_degenerate_groups']} ({rec['n_degenerate_elements']} els)"
        )
    if receipt["zenodo_cross_verified_files"]:
        print(f"  [OK] Cross-verified {len(receipt['zenodo_cross_verified_files'])} matching feature tables in Zenodo data-dir")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
