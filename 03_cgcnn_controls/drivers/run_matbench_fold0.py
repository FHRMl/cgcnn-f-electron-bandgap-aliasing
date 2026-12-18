#!/usr/bin/env python3
"""Training and sealed-evaluation driver for Matbench `mp_gap` fold 0 (`T1 vs T3`, 26 epochs).

Implements `amendment_032` (Git commit `89a07c12536f0c38ba0a0e85e65087c069c809c1`; SI Section S11):
- Partitions the 84,890 official fold 0 training structures deterministically by sorting
  `SHA-256("CGC01-am032-inner-v1|<structure_id>")`, assigning the first 4,244 structures (5%)
  to `inner_val` (preserving official row order) and the remaining 80,646 structures (95%)
  to `inner_train` (fitting split, preserving official row order).
- Trains `T1` (92D, 80,833 params) and `T3` (70D, 79,425 params) across seeds `{17, 43, 101}`
  for 26 epochs (8,216 gradient updates, `MultiStepLR` 0.1x step after epoch 20 at 6,320 updates,
  matching QMOF's 8,320/6,400 updates within 1.3%).
- Seals all 6 best validation-MAE checkpoints (`seal.json`) strictly before running out-of-fit
  inference (`predict.py`) on the 21,223 held-out official fold 0 test structures.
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

HERE = Path(__file__).resolve().parent
MODULE3_DIR = HERE.parent
PATCHED_DIR = MODULE3_DIR / "cgcnn_patched"
CFG_PATH = MODULE3_DIR / "configs" / "matbench_fold0_T1_vs_T3_26ep.json"

if str(PATCHED_DIR) not in sys.path:
    sys.path.insert(0, str(PATCHED_DIR))

import main as cgcnn_main  # noqa: E402
import predict as cgcnn_predict  # noqa: E402

INNER_SALT = "CGC01-am032-inner-v1"


def compute_inner_95_5_split(official_train_ids: list[str], salt: str = INNER_SALT) -> tuple[list[str], list[str]]:
    """Deterministic SHA-256 95%/5% inner split matching fold0.py (80,646 fit / 4,244 inner_val)."""
    if len(official_train_ids) != 84890:
        raise ValueError(f"Expected 84,890 official fold 0 train IDs, got {len(official_train_ids)}")
    ordered = sorted(
        official_train_ids,
        key=lambda k: (hashlib.sha256(f"{salt}|{k}".encode("utf-8")).hexdigest(), k),
    )
    hold_val = set(ordered[: len(ordered) // 20])
    inner_train = [k for k in official_train_ids if k not in hold_val]
    inner_val = [k for k in official_train_ids if k in hold_val]
    return inner_train, inner_val


def verify_split_against_zenodo(data_dir: Path) -> dict:
    manifest_csv = data_dir / "splits_and_manifests" / "matbench_mp_gap" / "fold0_inner_split_manifest.csv"
    if not manifest_csv.is_file():
        raise FileNotFoundError(f"Missing {manifest_csv}")

    official_train_ids: list[str] = []
    recorded_roles: dict[str, str] = {}
    with manifest_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            cid = row["id"]
            role = row["fold0_role"]
            recorded_roles[cid] = role
            if role in ("inner_train", "inner_val"):
                official_train_ids.append(cid)

    inner_train, inner_val = compute_inner_95_5_split(official_train_ids)
    if len(inner_train) != 80646 or len(inner_val) != 4244:
        raise AssertionError(f"Unexpected inner split sizes: {len(inner_train)} / {len(inner_val)}")

    for cid in inner_train:
        if recorded_roles[cid] != "inner_train":
            raise AssertionError(f"Role mismatch for {cid}: expected inner_train, got {recorded_roles[cid]}")
    for cid in inner_val:
        if recorded_roles[cid] != "inner_val":
            raise AssertionError(f"Role mismatch for {cid}: expected inner_val, got {recorded_roles[cid]}")
    n_test = sum(1 for v in recorded_roles.values() if v == "official_test")
    if n_test != 21223:
        raise AssertionError(f"Expected 21,223 official_test rows, found {n_test}")

    return {
        "status": "PASS",
        "total_rows": len(recorded_roles),
        "inner_train": len(inner_train),
        "inner_val": len(inner_val),
        "official_test": n_test,
        "salt_verified": INNER_SALT,
    }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_fold0_pipeline(
    dev_dir: Path,
    dev_cache_npz: Path,
    heldout_dir: Path | None,
    heldout_cache_npz: Path | None,
    out_dir: Path,
    disable_cuda: bool,
) -> int:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    arms = list(cfg["arms"].keys())
    seeds = cfg["seeds"]

    # Phase 1: Train all 6 (arm, seed) models with test_size = 0
    for arm in arms:
        tbl_path = (MODULE3_DIR / cfg["arms"][arm]["feature_table"]).resolve()
        for seed in seeds:
            run_dir = out_dir / "jobs" / arm / f"seed{seed}"
            stage_in = run_dir / "_inputs"
            stage_in.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dev_dir / "id_prop.csv", stage_in / "id_prop.csv")
            shutil.copyfile(tbl_path, stage_in / "atom_init.json")

            argv = [
                "--epochs", "26",
                "--batch-size", "256",
                "--lr", "0.01",
                "--momentum", "0.9",
                "--weight-decay", "0.0",
                "--lr-milestones", "20",
                "--train-size", "80646",
                "--val-size", "4244",
                "--test-size", "0",
                "--seed", str(seed),
                "--nbr-cache", str(dev_cache_npz),
                "--out-dir", str(run_dir),
            ]
            if disable_cuda:
                argv.append("--disable-cuda")
            argv.append(str(stage_in))
            rc = cgcnn_main.main(argv)
            if rc != 0:
                return rc

    # Phase 2: Seal all 6 checkpoints prior to official fold 0 test inference
    seal_doc = {
        "protocol_commit": cfg["preregistration_commit_sha1"],
        "runs": {
            f"{arm}/seed{seed}": {
                name: sha256_file(out_dir / "jobs" / arm / f"seed{seed}" / name)
                for name in ("model_best.pth.tar", "config.json", "summary.json", "train_predictions.csv", "val_predictions.csv")
            }
            for arm in arms
            for seed in seeds
        },
    }
    seal_path = out_dir / "seal.json"
    seal_path.write_text(json.dumps(seal_doc, indent=2) + "\n", encoding="utf-8")
    print(f"Sealed all 6 checkpoints in {seal_path}")

    # Phase 3: Official fold 0 test inference (only if heldout inputs provided)
    if heldout_dir is not None and heldout_cache_npz is not None:
        for arm in arms:
            tbl_path = (MODULE3_DIR / cfg["arms"][arm]["feature_table"]).resolve()
            eval_in = out_dir / "_heldout_inputs" / arm
            eval_in.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(heldout_dir / "id_prop.csv", eval_in / "id_prop.csv")
            shutil.copyfile(tbl_path, eval_in / "atom_init.json")
            for seed in seeds:
                run_dir = out_dir / "jobs" / arm / f"seed{seed}"
                p_argv = [
                    str(run_dir / "model_best.pth.tar"),
                    str(eval_in),
                    "--nbr-cache", str(heldout_cache_npz),
                    "--out-csv", str(run_dir / "official_test_predictions.csv"),
                ]
                if disable_cuda:
                    p_argv.append("--disable-cuda")
                rc = cgcnn_predict.main(p_argv)
                if rc != 0:
                    return rc
    return 0


def main() -> int:
    env_data = os.environ.get("ZENODO_DATA_DIR")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-split", action="store_true", help="Verify deterministic SHA-256 80,646/4,244 inner split against Zenodo manifest")
    parser.add_argument("--data-dir", type=Path, default=Path(env_data) if env_data else None, help="Extracted Zenodo archive root")
    parser.add_argument("--dev-dir", type=Path, default=None, help="Directory with 84,890-row fold 0 dev id_prop.csv")
    parser.add_argument("--dev-cache-npz", type=Path, default=None, help="Path to fold 0 dev .npz graph cache")
    parser.add_argument("--heldout-dir", type=Path, default=None, help="Optional directory with 21,223-row official test id_prop.csv")
    parser.add_argument("--heldout-cache-npz", type=Path, default=None, help="Optional path to official test .npz graph cache")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for fold 0 runs")
    parser.add_argument("--disable-cuda", action="store_true", help="Force CPU execution")
    args = parser.parse_args()

    if args.verify_split:
        if args.data_dir is None:
            parser.error("--verify-split requires --data-dir or ZENODO_DATA_DIR")
        res = verify_split_against_zenodo(args.data_dir)
        print(f"MATBENCH FOLD 0 SHA-256 INNER SPLIT VERIFICATION: PASS -> {res}")
        return 0

    if args.dev_dir is None or args.dev_cache_npz is None or args.out_dir is None:
        parser.error("Provide --verify-split --data-dir <dir>, or --dev-dir / --dev-cache-npz / --out-dir for training.")

    return run_fold0_pipeline(
        args.dev_dir,
        args.dev_cache_npz,
        args.heldout_dir,
        args.heldout_cache_npz,
        args.out_dir,
        args.disable_cuda,
    )


if __name__ == "__main__":
    raise SystemExit(main())
