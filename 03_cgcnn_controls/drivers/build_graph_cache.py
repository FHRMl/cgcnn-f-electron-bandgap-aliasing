#!/usr/bin/env python3
"""Build deterministic offline `.npz` crystal graph caches (`radius=8.0`, `max_num_nbr=12`).

Matches `cgcnn_patched/cgcnn/data.py` CIF parsing byte-for-byte with deterministic
`1e-6` Angstrom neighbor distance tie-breaking. Supports building caches from either:
  1. A directory of `.cif` files + `id_prop.csv` (`--cif-dir`), or
  2. An upstream `matbench_mp_gap.json.gz` archive (`--matbench-gz` + `--ids-csv`).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def extract_structure_graph(struct, radius: float = 8.0, max_num_nbr: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not struct.is_ordered:
        raise ValueError("Disordered partial-occupancy crystal structure encountered")
    z = np.asarray([site.specie.Z for site in struct], dtype=np.uint8)
    nbr_idx = np.zeros((len(z), max_num_nbr), dtype=np.int64)
    nbr_dist = np.full((len(z), max_num_nbr), radius + 1.0, dtype=np.float64)
    for i, nbs in enumerate(struct.get_all_neighbors(radius, include_index=True)):
        ordered = sorted(nbs, key=lambda x: (round(float(x[1]), 6), int(x[2])))[:max_num_nbr]
        for j, nb in enumerate(ordered):
            nbr_dist[i, j] = float(nb[1])
            nbr_idx[i, j] = int(nb[2])
    return z, nbr_dist, nbr_idx


def save_npz_cache(
    out_npz: Path,
    ids: list[str],
    atoms_list: list[np.ndarray],
    dists_list: list[np.ndarray],
    idxs_list: list[np.ndarray],
    radius: float = 8.0,
    max_num_nbr: int = 12,
) -> str:
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    offsets = np.cumsum([0] + [len(z) for z in atoms_list], dtype=np.int64)
    tmp = out_npz.with_name(f".{out_npz.name}.tmp")
    with tmp.open("wb") as fh:
        np.savez(
            fh,
            qmof_ids=np.asarray(ids),
            z_uint8=np.concatenate(atoms_list),
            nbr_dist_f64=np.concatenate(dists_list),
            nbr_idx_i64=np.concatenate(idxs_list),
            offsets=offsets,
            radius=float(radius),
            max_num_nbr=int(max_num_nbr),
        )
    os.replace(tmp, out_npz)
    h = hashlib.sha256()
    with out_npz.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def build_from_cif_dir(cif_dir: Path, out_npz: Path, radius: float, max_num_nbr: int) -> str:
    from pymatgen.core import Structure

    id_prop = cif_dir / "id_prop.csv"
    if not id_prop.is_file():
        raise FileNotFoundError(f"Missing {id_prop}")
    ids, atoms, dists, idxs = [], [], [], []
    with id_prop.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.reader(fh):
            if not row:
                continue
            cid = row[0].strip()
            st = Structure.from_file(str(cif_dir / f"{cid}.cif"))
            z, d, idx = extract_structure_graph(st, radius=radius, max_num_nbr=max_num_nbr)
            ids.append(cid)
            atoms.append(z)
            dists.append(d)
            idxs.append(idx)
    return save_npz_cache(out_npz, ids, atoms, dists, idxs, radius=radius, max_num_nbr=max_num_nbr)


def build_from_matbench_gz(gz_path: Path, ids_filter: set[str] | None, out_npz: Path, radius: float, max_num_nbr: int) -> str:
    from pymatgen.core import Structure

    obj = json.loads(gzip.decompress(gz_path.read_bytes()).decode("utf-8"))
    if obj.get("columns") != ["structure", "gap pbe"]:
        raise ValueError("Unexpected matbench_mp_gap.json.gz columns")
    ids, atoms, dists, idxs = [], [], [], []
    for raw_idx, (sdict, _) in zip(obj["index"], obj["data"]):
        cid = f"mb-mp-gap-{int(raw_idx) + 1:06d}"
        if ids_filter is not None and cid not in ids_filter:
            continue
        st = Structure.from_dict(sdict)
        z, d, idx = extract_structure_graph(st, radius=radius, max_num_nbr=max_num_nbr)
        ids.append(cid)
        atoms.append(z)
        dists.append(d)
        idxs.append(idx)
    return save_npz_cache(out_npz, ids, atoms, dists, idxs, radius=radius, max_num_nbr=max_num_nbr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--cif-dir", type=Path, help="Directory containing id_prop.csv and <id>.cif files")
    src_group.add_argument("--matbench-gz", type=Path, help="Path to matbench_mp_gap.json.gz")
    parser.add_argument("--ids-csv", type=Path, default=None, help="Optional single-column/id_prop CSV filtering Matbench IDs")
    parser.add_argument("--out-npz", type=Path, required=True, help="Output .npz crystal graph cache path")
    parser.add_argument("--radius", type=float, default=8.0, help="Neighbor cutoff radius in Angstrom (default: 8.0)")
    parser.add_argument("--max-num-nbr", type=int, default=12, help="Max neighbors per atom (default: 12)")
    args = parser.parse_args()

    if args.cif_dir is not None:
        digest = build_from_cif_dir(args.cif_dir, args.out_npz, args.radius, args.max_num_nbr)
    else:
        ids_set = None
        if args.ids_csv is not None:
            with args.ids_csv.open("r", encoding="utf-8-sig", newline="") as fh:
                ids_set = {row[0].strip() for row in csv.reader(fh) if row and row[0].strip() != "id"}
        digest = build_from_matbench_gz(args.matbench_gz, ids_set, args.out_npz, args.radius, args.max_num_nbr)

    print(f"Wrote {args.out_npz} (SHA-256: {digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
