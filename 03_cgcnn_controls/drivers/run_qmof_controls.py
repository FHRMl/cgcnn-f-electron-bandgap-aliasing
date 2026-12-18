#!/usr/bin/env python3
"""Training driver for QMOF CGCNN controls (`T1/T2/T3`, `B1 vs B2`, and `10%..100%` learning curves).

Implements the exact protocols locked in:
- `amendment_030` (Git commit `9e582f8656b9953bd9d54e5a45b22f78d24f216e`): 3-arm feature-table
  comparison (`T1`, `T2`, `T3`) across seeds `{17, 43, 101}` for 130 epochs on `train_D` (16,238)
  + `val_D` (2,030), with held-out `test_D` (2,030) strictly excluded (`test_size = 0`).
- `amendment_031` (Git commit `e657eded1a8c2cf201c7cd5473003c0030a1e06d` + `e0ba597`):
  Part A matched-parameter 96D 4-bit controls (`B1` vs. null control `B2`, 81,089 parameters each)
  and Part B nested whole-cluster (`group_D`) data-scaling learning curves (`10%`, `25%`, `50%`,
  `100%` of `train_D` for `T1` and `T3` across seeds `{17, 43, 101}`).

Modes:
- `--verify-configs`: verifies all feature-table SHA-256 digests, model parameter counts
  (T1=80,833, T2=79,553, T3=79,425, B1=81,089, B2=81,089), and (if `--data-dir` is given)
  strict `test_D` isolation across Zenodo split manifests.
- `--smoke-test --out-dir <dir>`: runs a fast 2-epoch end-to-end synthetic `.npz` execution of
  `cgcnn_patched/main.py` across `T1`, `T3`, and `B1` to verify training, checkpointing, and
  prediction CSV generation on CPU or GPU.
- `--suite {3table,identity,learning_curve} --inputs-dir <dir> --nbr-cache <cache.npz> --out-dir <dir>`:
  launches the full 130-epoch training runs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MODULE3_DIR = HERE.parent
REPO_ROOT = MODULE3_DIR.parent
PATCHED_DIR = MODULE3_DIR / "cgcnn_patched"
CONFIGS_DIR = MODULE3_DIR / "configs"
TABLES_DIR = REPO_ROOT / "01_feature_degeneracy" / "feature_tables"

if str(PATCHED_DIR) not in sys.path:
    sys.path.insert(0, str(PATCHED_DIR))

from cgcnn.model import CrystalGraphConvNet  # noqa: E402
import main as cgcnn_main  # noqa: E402

SUITE_CONFIGS = {
    "3table": CONFIGS_DIR / "qmof_3table_T1_T2_T3_130ep.json",
    "identity": CONFIGS_DIR / "qmof_identity_controls_B1_vs_B2_130ep.json",
    "learning_curve": CONFIGS_DIR / "qmof_nested_learning_curves_130ep.json",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_configs_and_isolation(data_dir: Path | None = None) -> dict:
    verified_arms = {}
    for suite_name, cfg_path in SUITE_CONFIGS.items():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg["dataset"]["test_size"] != 0 or not cfg["dataset"]["held_out_test_d_excluded"]:
            raise AssertionError(f"{suite_name} config violates test_D exclusion")
        for arm, spec in cfg["arms"].items():
            tbl_path = (MODULE3_DIR / spec["feature_table"]).resolve()
            actual_sha = sha256_file(tbl_path)
            if actual_sha != spec["sha256"]:
                raise AssertionError(f"{suite_name}/{arm} table SHA-256 mismatch: {actual_sha} != {spec['sha256']}")
            tbl = json.loads(tbl_path.read_text(encoding="utf-8"))
            dim = len(next(iter(tbl.values())))
            if dim != spec["input_dim"]:
                raise AssertionError(f"{suite_name}/{arm} dim mismatch: {dim} != {spec['input_dim']}")
            net = CrystalGraphConvNet(orig_atom_fea_len=dim, nbr_fea_len=41, atom_fea_len=64, n_conv=3, h_fea_len=128, n_h=1)
            n_params = sum(p.numel() for p in net.parameters())
            if n_params != spec["trainable_parameters"]:
                raise AssertionError(f"{suite_name}/{arm} parameter count {n_params} != {spec['trainable_parameters']}")
            verified_arms[f"{suite_name}:{arm}"] = {
                "table_file": tbl_path.name,
                "sha256": actual_sha,
                "input_dim": dim,
                "trainable_parameters": n_params,
            }

    manifest_check = None
    if data_dir is not None:
        splits_csv = data_dir / "splits_and_manifests" / "qmof" / "qmof_20298_splits_and_clusters.csv"
        if splits_csv.is_file():
            role_counts: dict[str, int] = {}
            test_d_ids: set[str] = set()
            dev_ids: set[str] = set()
            with splits_csv.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                cols = set(reader.fieldnames or [])
                forbidden = {"target", "bandgap", "pbe_gap", "prediction"}
                if cols & forbidden:
                    raise AssertionError(f"QMOF 20,298 split manifest contains forbidden label/pred columns: {cols & forbidden}")
                for row in reader:
                    sp = row["split"]
                    role_counts[sp] = role_counts.get(sp, 0) + 1
                    if sp == "test_D":
                        test_d_ids.add(row["qmof_id"])
                    else:
                        dev_ids.add(row["qmof_id"])
            if role_counts != {"train_D": 16238, "val_D": 2030, "test_D": 2030}:
                raise AssertionError(f"Unexpected QMOF split counts: {role_counts}")
            if test_d_ids & dev_ids:
                raise AssertionError("Overlap detected between test_D and train_D/val_D!")

            # Check nested subset inputs if present
            nested_dir = data_dir / "splits_and_manifests" / "qmof" / "nested_subsets" / "inputs"
            nested_checked = 0
            if nested_dir.is_dir():
                for csv_file in sorted(nested_dir.glob("*.csv")):
                    with csv_file.open("r", encoding="utf-8-sig", newline="") as fh:
                        ids_in_sub = {r[0] for r in csv.reader(fh) if r}
                    if ids_in_sub & test_d_ids:
                        raise AssertionError(f"test_D ID leaked into {csv_file.name}!")
                    nested_checked += 1
            manifest_check = {
                "split_counts": role_counts,
                "test_d_disjoint_from_dev": True,
                "nested_subset_files_checked": nested_checked,
            }

    return {
        "status": "PASS",
        "verified_arms": verified_arms,
        "zenodo_manifest_isolation": manifest_check,
    }


def run_synthetic_smoke_test(out_dir: Path) -> dict:
    """Run a 2-epoch synthetic .npz smoke test of cgcnn_patched across T1 (92D), T3 (70D), and B1 (96D)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(17)
    n_train, n_val = 24, 8
    n_tot = n_train + n_val
    ids = [f"synth-{i:04d}" for i in range(n_tot)]
    atoms, dists, idxs = [], [], []
    # Include La(57), Ce(58), Sm(62), Gd(64), O(8) atoms so f-block vectors are exercised directly
    palette = np.array([8, 8, 57, 58, 62, 64], dtype=np.uint8)
    for _ in range(n_tot):
        z = rng.choice(palette, size=6, replace=True).astype(np.uint8)
        d = rng.uniform(1.9, 4.5, size=(6, 12)).astype(np.float64)
        nb = rng.integers(0, 6, size=(6, 12), dtype=np.int64)
        atoms.append(z)
        dists.append(d)
        idxs.append(nb)

    cache_npz = out_dir / "synthetic_graph_cache.npz"
    offsets = np.cumsum([0] + [len(z) for z in atoms], dtype=np.int64)
    np.savez(
        cache_npz,
        qmof_ids=np.asarray(ids),
        z_uint8=np.concatenate(atoms),
        nbr_dist_f64=np.concatenate(dists),
        nbr_idx_i64=np.concatenate(idxs),
        offsets=offsets,
        radius=8.0,
        max_num_nbr=12,
    )

    smoke_results = {}
    for arm, tbl_name in (
        ("T1", "T1_cgcnn_92d.json"),
        ("T3", "T3_esnet_70d.json"),
        ("B1", "B1_identity_96d.json"),
    ):
        arm_in = out_dir / f"inputs_{arm}"
        arm_out = out_dir / f"run_{arm}"
        arm_in.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(TABLES_DIR / tbl_name, arm_in / "atom_init.json")
        with (arm_in / "id_prop.csv").open("w", encoding="utf-8", newline="\n") as fh:
            w = csv.writer(fh, lineterminator="\n")
            for idx, cid in enumerate(ids):
                gap = 0.15 if (idx % 2 == 0) else 2.65
                w.writerow([cid, f"{gap:.4f}"])

        rc = cgcnn_main.main(
            [
                "--disable-cuda",
                "--epochs", "2",
                "--batch-size", "8",
                "--lr-milestones", "1",
                "--train-size", str(n_train),
                "--val-size", str(n_val),
                "--test-size", "0",
                "--seed", "17",
                "--nbr-cache", str(cache_npz),
                "--out-dir", str(arm_out),
                str(arm_in),
            ]
        )
        if rc != 0:
            raise RuntimeError(f"Smoke test failed for {arm} with exit code {rc}")
        summary = json.loads((arm_out / "summary.json").read_text(encoding="utf-8"))
        if summary["status"] != "passed" or summary["test_count"] != 0 or summary["test_evaluated"] is not False:
            raise AssertionError(f"Invalid smoke summary for {arm}: {summary}")
        smoke_results[arm] = {
            "parameter_count": summary["parameter_count"],
            "train_mae_ev": summary["reloaded_train_metrics"]["mae_ev"],
            "val_mae_ev": summary["reloaded_val_metrics"]["mae_ev"],
        }
    return {"status": "PASS", "runs": smoke_results}


def run_full_suite(
    suite: str,
    inputs_dir: Path,
    nbr_cache: Path,
    out_dir: Path,
    arms_filter: list[str] | None,
    fractions_filter: list[int] | None,
    seeds_filter: list[int] | None,
    disable_cuda: bool,
) -> int:
    cfg = json.loads(SUITE_CONFIGS[suite].read_text(encoding="utf-8"))
    seeds = seeds_filter or cfg["seeds"]
    arms = arms_filter or list(cfg["arms"].keys())
    fractions = fractions_filter or cfg["dataset"].get("fractions_pct", [100])

    for arm in arms:
        spec = cfg["arms"][arm]
        tbl_path = (MODULE3_DIR / spec["feature_table"]).resolve()
        for frac in fractions:
            for seed in seeds:
                if suite == "learning_curve":
                    id_prop_src = inputs_dir / f"{seed}-{frac}.csv"
                    train_n = int(cfg["dataset"]["train_sizes_by_fraction_and_seed"][str(frac)][str(seed)])
                    run_out = out_dir / arm / f"f{frac}" / f"seed{seed}"
                else:
                    id_prop_src = inputs_dir / "id_prop.csv"
                    train_n = int(cfg["dataset"]["train_size"])
                    run_out = out_dir / arm / f"seed{seed}"

                val_n = int(cfg["dataset"]["val_size"])
                stage_dir = run_out / "_staged_inputs"
                stage_dir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(id_prop_src, stage_dir / "id_prop.csv")
                shutil.copyfile(tbl_path, stage_dir / "atom_init.json")

                argv = [
                    "--epochs", str(cfg["optimization"]["epochs"]),
                    "--batch-size", str(cfg["optimization"]["batch_size"]),
                    "--lr", str(cfg["optimization"]["lr"]),
                    "--momentum", str(cfg["optimization"]["momentum"]),
                    "--weight-decay", str(cfg["optimization"]["weight_decay"]),
                    "--lr-milestones", *[str(m) for m in cfg["optimization"]["lr_milestones"]],
                    "--train-size", str(train_n),
                    "--val-size", str(val_n),
                    "--test-size", "0",
                    "--seed", str(seed),
                    "--nbr-cache", str(nbr_cache),
                    "--out-dir", str(run_out),
                ]
                if disable_cuda:
                    argv.append("--disable-cuda")
                argv.append(str(stage_dir))
                rc = cgcnn_main.main(argv)
                if rc != 0:
                    return rc
    return 0


def main() -> int:
    env_data = os.environ.get("ZENODO_DATA_DIR")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-configs", action="store_true", help="Verify feature tables, parameter counts, and test_D isolation")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast 2-epoch synthetic smoke test of patched CGCNN")
    parser.add_argument("--suite", choices=["3table", "identity", "learning_curve"], default="3table")
    parser.add_argument("--data-dir", type=Path, default=Path(env_data) if env_data else None, help="Extracted Zenodo archive root")
    parser.add_argument("--inputs-dir", type=Path, default=None, help="Directory with id_prop.csv (or <seed>-<pct>.csv for learning_curve)")
    parser.add_argument("--nbr-cache", type=Path, default=None, help="Path to precomputed QMOF development .npz graph cache")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for training runs or smoke test")
    parser.add_argument("--arms", nargs="+", default=None, help="Optional subset of arms to run")
    parser.add_argument("--fractions", nargs="+", type=int, default=None, help="Optional subset of learning-curve percentages (10 25 50 100)")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Optional subset of seeds (17 43 101)")
    parser.add_argument("--disable-cuda", action="store_true", help="Run on CPU")
    args = parser.parse_args()

    if args.verify_configs:
        res = verify_configs_and_isolation(args.data_dir)
        print("QMOF CGCNN CONFIG & ISOLATION VERIFICATION: PASS")
        for k, v in res["verified_arms"].items():
            print(f"  [OK] {k:<20} | {v['input_dim']}D | params={v['trainable_parameters']:,} | sha256={v['sha256'][:16]}...")
        if res["zenodo_manifest_isolation"]:
            print(f"  [OK] Zenodo QMOF split isolation: {res['zenodo_manifest_isolation']}")
        return 0

    if args.smoke_test:
        if args.out_dir is None:
            parser.error("--smoke-test requires --out-dir <temp_output_dir>")
        res = run_synthetic_smoke_test(args.out_dir)
        print(f"QMOF PATCHED CGCNN 2-EPOCH SMOKE TEST: PASS -> {res['runs']}")
        return 0

    if args.inputs_dir is None or args.nbr_cache is None or args.out_dir is None:
        parser.error("Full training requires --inputs-dir, --nbr-cache, and --out-dir (or pass --verify-configs / --smoke-test).")

    return run_full_suite(
        args.suite,
        args.inputs_dir,
        args.nbr_cache,
        args.out_dir,
        args.arms,
        args.fractions,
        args.seeds,
        args.disable_cuda,
    )


if __name__ == "__main__":
    raise SystemExit(main())
