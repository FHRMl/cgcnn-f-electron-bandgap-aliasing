#!/usr/bin/env python3
"""JARVIS-DFT 3D OptB88vdW pretrained ALIGNN evaluation and subgroup scoring driver.

Implements `amendment_033` (Git commit `4450f33ecf7ff0ef29ef03b7e800a378def814d5`, alongside
training-fold archive `f8f7dbadec23b76a7ad74a7af364cc92691008f8`; SI Section S8, Tables S8a-S8b):
- Mode 1 (`--run-inference --dataset-zip <jdft_3d-8-18-2021.json.zip> --model-zip <jv_optb88vdw_bandgap_alignn.zip>`):
  verifies upstream SHA-256 checksums, reconstructs the exact `random.Random(123)` 80/10/10
  (`44,578` train / `5,572` unread val / `5,572` test) partition, loads `checkpoint_300.pt`
  in `eval()`/`torch.no_grad()` mode, and writes full-precision float32 predictions.
- Mode 2 (`--score-only --data-dir <ZENODO_DATA_DIR>`):
  scores archived per-structure predictions across `train` (44,578) and `test` (5,572) using
  10,000 reduced-formula cluster-bootstrap resamples (`seed = 20261113`), verifies the mandatory
  `n >= 30` and `k >= 20` decidability gate (`0/4` primary positive-gap single-metal-ion test
  endpoints decidable), and evaluates the zero-gap (`y = 0 eV`) non-degenerate metal baseline
  (reproducing SI Tables S8a and S8b with zero `pymatgen`/`pandas` dependency!).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DIAG_DIR = REPO_ROOT / "02_dft_and_divergence_diagnostics"
if str(DIAG_DIR) not in sys.path:
    sys.path.insert(0, str(DIAG_DIR))

from protocol_constants import (  # noqa: E402
    ANION_SYMBOLS,
    CLUSTER_BOOTSTRAP_SEED,
    METAL_SYMBOLS,
    T1_ALIAS_GROUPS,
)

EXPECTED_DATASET_SHA256 = "03e5af365067117d97c73b83fc74b86f79cdba4cc592b346f5aa2209a24c3925"
EXPECTED_MODEL_ZIP_SHA256 = "6692dbb300a8284cfeb92dfe033e11eee899e2a6ce07cdef4c0b10663967c879"
EXPECTED_CKPT_SHA256 = "519920ea4e68b06d4d6f9d184843ad5711055ab2c7eee62fde633d5971bf2df2"

TARGETS = {"Ce": "positive", "La": "negative", "Ho": "covers_zero", "Er": "covers_zero"}
T1_DEGENERATE_14 = frozenset(el for _, grp in T1_ALIAS_GROUPS for el in grp)
N_BOOT = 10_000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def fold_positions(total_valid: int = 55723) -> dict[str, list[int]]:
    order = list(range(total_valid))
    random.Random(123).shuffle(order)
    return {
        "train": order[:44578],
        "val": order[-11144:-5572],
        "test": order[-5572:],
    }


def cluster_bootstrap_stats(
    rows: list[tuple[str, float, float]],
    *,
    seed: int = CLUSTER_BOOTSTRAP_SEED,
    n_boot: int = N_BOOT,
) -> dict:
    """Compute n, k_clusters, MAE, signed bias, and 95% reduced-formula cluster CI."""
    if not rows:
        return {"n": 0, "k": 0, "mae": None, "bias": None, "ci95": None, "median_gap": None}
    formulas, targets, errs = zip(*rows)
    labels, ix, sizes = np.unique(np.asarray(formulas, dtype=str), return_inverse=True, return_counts=True)
    k = len(labels)
    err_arr = np.asarray(errs, dtype=np.float64)
    sums = np.bincount(ix, weights=err_arr)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for first in range(0, n_boot, 200):
        cur = min(200, n_boot - first)
        draws = rng.integers(k, size=(cur, k))
        means[first : first + cur] = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return {
        "n": len(rows),
        "k": int(k),
        "mae": float(np.mean(np.abs(err_arr))),
        "bias": float(np.mean(err_arr)),
        "ci95": [float(x) for x in np.percentile(means, [2.5, 97.5])],
        "median_gap": float(np.median(targets)),
    }


def decide_endpoint(sym: str, st: dict) -> str:
    if sym not in TARGETS:
        return "Unpredicted"
    if st["n"] < 30 or st["k"] < 20:
        return "Undecidable"
    lo, hi = st["ci95"]
    rule = TARGETS[sym]
    passed = (
        (st["bias"] > 0 and lo > 0)
        if rule == "positive"
        else (st["bias"] < 0 and hi < 0)
        if rule == "negative"
        else (lo <= 0 <= hi)
    )
    return "Confirmed" if passed else "Not confirmed"


def score_from_zenodo(data_dir: Path) -> dict:
    pred_dir = data_dir / "predictions" / "jarvis_dft"
    split_csv = data_dir / "splits_and_manifests" / "jarvis_dft" / "jarvis_optb88vdw_split_index.csv"

    # Load chemistry index by position (0..55722)
    chem_by_pos: dict[int, tuple[str, set[str], str | None]] = {}
    if split_csv.is_file():
        with split_csv.open("r", encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                pos = int(r["position"])
                els = set(r["elements"].replace(",", " ").split())
                metals = els & METAL_SYMBOLS
                sole_m = next(iter(metals)) if (len(metals) == 1 and (els & ANION_SYMBOLS)) else None
                chem_by_pos[pos] = (r["reduced_formula"], els, sole_m)

    def _load_split_rows(split_name: str) -> list[tuple[int, str, set[str], str | None, float, float]]:
        chem_pred = pred_dir / f"jarvis_{split_name}_predictions_with_chemistry.csv"
        raw_pred = pred_dir / ("jarvis_train_predictions.csv" if split_name == "train" else "test_predictions.csv")
        src = chem_pred if chem_pred.is_file() else raw_pred
        if not src.is_file():
            raise FileNotFoundError(f"Missing JARVIS {split_name} predictions: {src}")
        loaded = []
        with src.open("r", encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                pos = int(r["position"])
                y = float(r["target_ev"])
                yhat = float(r["prediction_ev"])
                if "reduced_formula" in r and "elements" in r:
                    rf = r["reduced_formula"]
                    els = set(r["elements"].replace(",", " ").split())
                    metals = els & METAL_SYMBOLS
                    sole_m = next(iter(metals)) if (len(metals) == 1 and (els & ANION_SYMBOLS)) else None
                else:
                    rf, els, sole_m = chem_by_pos[pos]
                loaded.append((pos, rf, els, sole_m, y, yhat))
        return loaded

    train_rows = _load_split_rows("train")
    test_rows = _load_split_rows("test")
    if len(train_rows) != 44578 or len(test_rows) != 5572:
        raise AssertionError(f"Expected 44,578 train & 5,572 test rows, got {len(train_rows)} & {len(test_rows)}")

    # Primary single-metal-ion y > 0 test endpoints
    focus_elements = ("Ce", "La", "Gd", "Sm", "Ho", "Er", "Th", "Np")
    primary_test: dict[str, dict] = {}
    train_ionic: dict[str, dict] = {}
    for el in focus_elements:
        tr_sub = [(rf, y, yhat - y) for _, rf, _, sole_m, y, yhat in train_rows if sole_m == el]
        te_pos = [(rf, y, yhat - y) for _, rf, _, sole_m, y, yhat in test_rows if sole_m == el and y > 0.0]
        train_ionic[el] = cluster_bootstrap_stats(tr_sub)
        st_te = cluster_bootstrap_stats(te_pos)
        st_te["decision"] = decide_endpoint(el, st_te)
        primary_test[el] = st_te

    decidable_count = sum(
        1 for el in ("Ce", "La", "Ho", "Er") if primary_test[el]["decision"] not in ("Undecidable", "Unpredicted")
    )

    # Table S8b: Zero-gap (y == 0 eV) non-degenerate single-metal-ion test baseline (385 crystals, 339 clusters)
    nondeg_zero_ionic = [
        (rf, y, yhat - y)
        for _, rf, els, sole_m, y, yhat in test_rows
        if sole_m is not None and y == 0.0 and not (els & T1_DEGENERATE_14)
    ]
    nondeg_zero_stats = cluster_bootstrap_stats(nondeg_zero_ionic)

    return {
        "schema": "jarvis_alignn_optb88vdw_score_v1",
        "status": "PASS",
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "global_train_mae_ev": float(np.mean([abs(yhat - y) for *_, y, yhat in train_rows])),
        "global_test_mae_ev": float(np.mean([abs(yhat - y) for *_, y, yhat in test_rows])),
        "decidable_primary_endpoints": f"{decidable_count}/4",
        "train_single_metal_ion": train_ionic,
        "test_primary_positive_gap_single_metal_ion": primary_test,
        "test_zero_gap_nondegenerate_single_metal_ion_baseline": nondeg_zero_stats,
    }


def run_raw_inference(dataset_zip: Path, model_zip: Path, out_dir: Path, split: str = "test") -> int:
    """Run full-precision pretrained ALIGNN inference on official JARVIS 3D OptB88vdW positions."""
    import torch
    import dgl
    from alignn.models.alignn import ALIGNN, ALIGNNConfig
    from jarvis.core.atoms import Atoms
    from jarvis.core.graphs import Graph

    if sha256_file(dataset_zip) != EXPECTED_DATASET_SHA256:
        raise ValueError("JARVIS dataset zip SHA-256 mismatch")
    if sha256_file(model_zip) != EXPECTED_MODEL_ZIP_SHA256:
        raise ValueError("ALIGNN pretrained model zip SHA-256 mismatch")

    with zipfile.ZipFile(dataset_zip) as zf:
        records = [r for r in json.loads(zf.read("jdft_3d-8-18-2021.json")) if r.get("optb88vdw_bandgap") not in (None, "na")]
    positions = fold_positions(len(records))[split]

    with zipfile.ZipFile(model_zip) as zf:
        prefix = "jv_optb88vdw_bandgap_alignn/"
        cfg = json.loads(zf.read(prefix + "config.json"))
        ids = json.loads(zf.read(prefix + "ids_train_val_test.json"))
        if [records[i]["jid"] for i in positions] != ids[f"id_{split}"]:
            raise AssertionError(f"Position-to-JID order mismatch on {split}")
        weight = zf.read(prefix + "checkpoint_300.pt")
        if hashlib.sha256(weight).hexdigest() != EXPECTED_CKPT_SHA256:
            raise ValueError("checkpoint_300.pt SHA-256 mismatch")
        state = torch.load(io.BytesIO(weight), map_location="cpu", weights_only=False)
        net = ALIGNN(ALIGNNConfig(**cfg["model"]))
        net.load_state_dict(state["model"], strict=True)
        net.to("cpu").eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{split}_predictions.csv"
    rows = []
    with torch.no_grad():
        for start in range(0, len(positions), 8):
            chunk = positions[start : start + 8]
            graphs = [
                Graph.atom_dgl_multigraph(
                    Atoms.from_dict(records[i]["atoms"]),
                    cutoff=cfg["cutoff"],
                    max_neighbors=cfg["max_neighbors"],
                    atom_features=cfg["atom_features"],
                    use_canonize=cfg["use_canonize"],
                )
                for i in chunk
            ]
            g_b, l_b = zip(*graphs)
            preds = net([dgl.batch(g_b), dgl.batch(l_b)]).detach().cpu().numpy().reshape(-1)
            for pos, pred in zip(chunk, preds):
                y = float(records[pos]["optb88vdw_bandgap"])
                if not math.isfinite(float(pred)):
                    raise RuntimeError(f"Non-finite ALIGNN prediction at pos={pos}")
                rows.append([pos, records[pos]["jid"], y, float(pred)])

    with out_csv.open("w", encoding="utf-8", newline="\n") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["position", "jid", "target_ev", "prediction_ev"])
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out_csv}")
    return 0


def main() -> int:
    env_data = os.environ.get("ZENODO_DATA_DIR")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-only", action="store_true", help="Score archived JARVIS predictions from Zenodo data-dir")
    parser.add_argument("--run-inference", action="store_true", help="Run raw pretrained ALIGNN inference from Figshare zips")
    parser.add_argument("--data-dir", type=Path, default=Path(env_data) if env_data else None, help="Extracted Zenodo archive root")
    parser.add_argument("--dataset-zip", type=Path, default=None, help="Path to jdft_3d-8-18-2021.json.zip")
    parser.add_argument("--model-zip", type=Path, default=None, help="Path to jv_optb88vdw_bandgap_alignn.zip")
    parser.add_argument("--split", choices=["train", "test"], default="test", help="Split for --run-inference")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path for --score-only")
    args = parser.parse_args()

    if args.run_inference:
        if args.dataset_zip is None or args.model_zip is None or args.out_dir is None:
            parser.error("--run-inference requires --dataset-zip, --model-zip, and --out-dir")
        return run_raw_inference(args.dataset_zip, args.model_zip, args.out_dir, args.split)

    if args.data_dir is None:
        parser.error("Provide --score-only --data-dir <extracted_zenodo_archive> (or set ZENODO_DATA_DIR).")

    res = score_from_zenodo(args.data_dir)
    z0 = res["test_zero_gap_nondegenerate_single_metal_ion_baseline"]
    print(
        f"JARVIS ALIGNN SCORING: PASS | train MAE={res['global_train_mae_ev']:.4f} eV (N={res['n_train']:,}) | "
        f"test MAE={res['global_test_mae_ev']:.3f} eV (N={res['n_test']:,}) | decidable={res['decidable_primary_endpoints']}"
    )
    print(
        f"  Non-degenerate zero-gap ionic baseline (n={z0['n']}, k={z0['k']}): "
        f"MAE={z0['mae']:.3f} eV, signed bias={z0['bias']:+.3f} eV, 95% CI={z0['ci95']}"
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
