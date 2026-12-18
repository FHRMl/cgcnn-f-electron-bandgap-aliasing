#!/usr/bin/env python3
"""Construct matched-parameter 96-dimensional binary identity (B1) and null-control (B2) tables.

Implements the pre-registered 4-bit unsigned binary suffix encoding from amendment_031
(Git commit e657eded1a8c2cf201c7cd5473003c0030a1e06d; SI Section S7, Tables S7a-S7b):
- Base table: T1 (92-dimensional CGCNN atom_init.json covering Z = 1..100).
- B1 (degenerate-element identity code): assigns 4-bit codes 0001..1110 (1..14, MSB first)
  in ascending atomic number Z across the 14 T1-degenerate elements:
    Z in [57, 58, 62, 64, 67, 68, 90, 93, 95, 96, 97, 98, 99, 100]
  and 0000 to all remaining elements.
- B2 (frequency-matched null control): assigns 4-bit codes 0001..1110 (1..14, MSB first)
  in ascending atomic number Z across the 14 greedy frequency-matched non-colliding
  heavy/f-block control elements:
    Z in [59, 60, 61, 65, 66, 69, 71, 89, 91, 92, 94, 101, 102, 103]
  (note: T1 tabulates Z = 1..100; codes 12..14 for Z = 101..103 remain part of the
  frozen mapping definition without adding rows beyond Z = 100).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SYMBOLS_118 = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
    "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb "
    "Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr "
    "Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split()

B1_ELEMENTS_Z = [57, 58, 62, 64, 67, 68, 90, 93, 95, 96, 97, 98, 99, 100]
B2_ELEMENTS_Z = [59, 60, 61, 65, 66, 69, 71, 89, 91, 92, 94, 101, 102, 103]

EXPECTED_B1_SHA256 = "4a284adec2fe95c9cec2c073a5872634aa513e1a27701d4a95d73cae2f5fe22a"
EXPECTED_B2_SHA256 = "4dc54420988384d7780869855875fe61e3ba6d3dbdeb61a607d71e09ad7a5354"


def build_96d_table(base_t1: dict[str, list[int]], coded_z_list: list[int]) -> dict[str, list[int]]:
    if sorted(coded_z_list) != coded_z_list or len(coded_z_list) != 14:
        raise ValueError("Expected 14 atomic numbers sorted in strictly ascending Z order.")
    code_by_z = {z: idx for idx, z in enumerate(coded_z_list, start=1)}
    out: dict[str, list[int]] = {}
    for z_str, vec in base_t1.items():
        z_int = int(z_str)
        bits = [int(ch) for ch in f"{code_by_z.get(z_int, 0):04b}"]
        out[z_str] = list(vec) + bits
    return out


def write_deterministic_json(path: Path, payload: dict) -> str:
    raw = json.dumps(payload, indent=2, allow_nan=False).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def main() -> int:
    here = Path(__file__).resolve().parent
    default_dir = here / "feature_tables"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--t1-path",
        type=Path,
        default=default_dir / "T1_cgcnn_upstream_92d.json",
        help="Path to 92-dimensional T1 atom_init.json (default: feature_tables/T1_cgcnn_upstream_92d.json)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_dir,
        help="Output directory for B1_identity_96d.json and B2_null_control_96d.json",
    )
    parser.add_argument(
        "--strict-sha256",
        action="store_true",
        default=True,
        help="Verify exact SHA-256 parity against pre-registered amendment_031 tables",
    )
    args = parser.parse_args()

    base_t1 = json.loads(args.t1_path.read_text(encoding="utf-8"))
    b1_table = build_96d_table(base_t1, B1_ELEMENTS_Z)
    b2_table = build_96d_table(base_t1, B2_ELEMENTS_Z)

    b1_path = args.out_dir / "B1_identity_96d.json"
    b2_path = args.out_dir / "B2_null_control_96d.json"
    b1_sha = write_deterministic_json(b1_path, b1_table)
    b2_sha = write_deterministic_json(b2_path, b2_table)

    if args.strict_sha256:
        if b1_sha != EXPECTED_B1_SHA256:
            raise AssertionError(f"B1 SHA-256 mismatch: {b1_sha} != {EXPECTED_B1_SHA256}")
        if b2_sha != EXPECTED_B2_SHA256:
            raise AssertionError(f"B2 SHA-256 mismatch: {b2_sha} != {EXPECTED_B2_SHA256}")

    print(f"Wrote {b1_path.name} (100 x 96, SHA-256: {b1_sha})")
    print(f"Wrote {b2_path.name} (100 x 96, SHA-256: {b2_sha})")
    print("\n4-bit code assignment crosswalk (ascending Z within each 14-element set):")
    for code_idx, (z1, z2) in enumerate(zip(B1_ELEMENTS_Z, B2_ELEMENTS_Z), start=1):
        bits = f"{code_idx:04b}"
        s1 = SYMBOLS_118[z1 - 1]
        s2 = SYMBOLS_118[z2 - 1]
        note = " (beyond T1 Z<=100 range)" if z2 > 100 else ""
        print(f"  code {code_idx:2d} ({bits}): B1 -> {s1:2s} (Z={z1:3d}) | B2 -> {s2:2s} (Z={z2:3d}){note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
