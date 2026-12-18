#!/usr/bin/env python3
"""Deterministic best-checkpoint inference driver for sealed CGCNN models.

Evaluates a sealed `model_best.pth.tar` checkpoint in deterministic order (`shuffle=False`)
without shuffle or target leakage, supporting both raw CIF directories and `.npz` neighbor
caches (`--nbr-cache`). Used for official Matbench `mp_gap` fold 0 test evaluation after all
training checkpoints are sealed (`amendment_032`).
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

RUNNER_DIR = Path(__file__).resolve().parent
if str(RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNER_DIR))

from cgcnn.data import CIFData, collate_pool  # noqa: E402
from cgcnn.model import CrystalGraphConvNet  # noqa: E402
from main import Normalizer  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modelpath", type=Path, help="Path to sealed model_best.pth.tar")
    parser.add_argument("cifpath", type=Path, help="Directory containing id_prop.csv and atom_init.json")
    parser.add_argument("--nbr-cache", type=Path, default=None, help="Optional .npz crystal graph cache")
    parser.add_argument("-b", "--batch-size", default=256, type=int, help="Mini-batch size (default: 256)")
    parser.add_argument("-j", "--workers", default=0, type=int, help="DataLoader workers (default: 0)")
    parser.add_argument("--disable-cuda", action="store_true", help="Force CPU evaluation")
    parser.add_argument("--out-csv", type=Path, default=Path("predictions.csv"), help="Output CSV path")
    args = parser.parse_args(argv)

    use_cuda = not args.disable_cuda and torch.cuda.is_available()
    checkpoint = torch.load(args.modelpath, map_location="cpu", weights_only=False)
    m_args = checkpoint["args"]

    dataset = CIFData(
        str(args.cifpath),
        shuffle=False,
        nbr_cache=str(args.nbr_cache) if args.nbr_cache else None,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate_pool,
        pin_memory=use_cuda,
    )

    structures, _, _ = dataset[0]
    model = CrystalGraphConvNet(
        structures[0].shape[-1],
        structures[1].shape[-1],
        atom_fea_len=int(m_args["atom_fea_len"]),
        n_conv=int(m_args["n_conv"]),
        h_fea_len=int(m_args["h_fea_len"]),
        n_h=int(m_args["n_h"]),
        classification=(m_args.get("task", "regression") == "classification"),
    )
    model.load_state_dict(checkpoint["state_dict"])
    if use_cuda:
        model.cuda()
    model.eval()

    normalizer = Normalizer(torch.zeros(2))
    normalizer.load_state_dict(checkpoint["normalizer"])

    rows = []
    with torch.inference_mode():
        for input_data, _, batch_ids in loader:
            if use_cuda:
                inp = (
                    input_data[0].cuda(non_blocking=True),
                    input_data[1].cuda(non_blocking=True),
                    input_data[2].cuda(non_blocking=True),
                    [c.cuda(non_blocking=True) for c in input_data[3]],
                )
            else:
                inp = input_data
            preds = normalizer.denorm(model(*inp).cpu()).reshape(-1).tolist()
            if not np.isfinite(preds).all():
                raise RuntimeError("Non-finite prediction encountered")
            for cid, p in zip(batch_ids, preds):
                rows.append({"id": cid, "prediction_ev": f"{float(p):.10f}"})

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_csv.with_name(f".{args.out_csv.name}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "prediction_ev"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, args.out_csv)
    print(f"Wrote {len(rows)} predictions to {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
