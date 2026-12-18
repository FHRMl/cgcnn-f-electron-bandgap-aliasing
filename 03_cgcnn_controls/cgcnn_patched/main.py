#!/usr/bin/env python3
"""Patched official CGCNN training runner (upstream txie-93/cgcnn@f42ab233c4ee0c416879d6bc2d22a264418413ad).

Preserves the exact upstream 3-layer CGCNN architecture, MSE loss on standardized training
targets, SGD optimizer, and MultiStepLR schedule while applying only the 5 minimal
engineering/governance patches documented in Supporting Information Table S4b note a:
  (1) PyTorch 2.x float/tensor scalar compatibility;
  (2) Explicit split-index loader (`shuffle=False`, `test_size == 0`, training-only Normalizer)
      strictly excluding held-out test entries during fitting and checkpoint selection;
  (3) Deterministic neighbor sorting at 1e-6 Angstrom distance ties (`cgcnn/data.py`);
  (4) Offline `.npz` crystal graph cache loading (`--nbr-cache`);
  (5) Emitting epoch-by-epoch (`epochs.csv`) and best-checkpoint deterministic prediction CSVs
      (`train_predictions.csv`, `val_predictions.csv`, `summary.json`) without altering loss,
      gradients, or weights.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
from random import sample
import shutil
import sys
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn import metrics
from torch.autograd import Variable
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader, Subset

RUNNER_DIR = Path(__file__).resolve().parent
if str(RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNER_DIR))

from cgcnn.data import CIFData, collate_pool, get_train_val_test_loader  # noqa: E402
from cgcnn.model import CrystalGraphConvNet  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Crystal Graph Convolutional Neural Networks')
    parser.add_argument('data_options', metavar='OPTIONS', nargs='+',
                        help='dataset options, started with the path to root dir, then other options')
    parser.add_argument('--task', choices=['regression', 'classification'],
                        default='regression', help='complete a regression or classification task (default: regression)')
    parser.add_argument('--disable-cuda', action='store_true', help='Disable CUDA')
    parser.add_argument('-j', '--workers', default=0, type=int, metavar='N',
                        help='number of data loading workers (default: 0)')
    parser.add_argument('--epochs', default=30, type=int, metavar='N',
                        help='number of total epochs to run (default: 30)')
    parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                        help='manual epoch number (useful on restarts)')
    parser.add_argument('-b', '--batch-size', default=256, type=int,
                        metavar='N', help='mini-batch size (default: 256)')
    parser.add_argument('--lr', '--learning-rate', default=0.01, type=float,
                        metavar='LR', help='initial learning rate (default: 0.01)')
    parser.add_argument('--lr-milestones', default=[100], nargs='+', type=int,
                        metavar='N', help='milestones for learning rate (default: [100])')
    parser.add_argument('--momentum', default=0.9, type=float, metavar='M', help='momentum')
    parser.add_argument('--weight-decay', '--wd', default=0, type=float,
                        metavar='W', help='weight decay (default: 0)')
    parser.add_argument('--print-freq', '-p', default=10, type=int,
                        metavar='N', help='print frequency (default: 10)')
    parser.add_argument('--resume', default='', type=str, metavar='PATH',
                        help='path to latest checkpoint (default: none)')
    train_group = parser.add_mutually_exclusive_group()
    train_group.add_argument('--train-ratio', default=None, type=float, metavar='N',
                             help='number of training data to be loaded (default none)')
    train_group.add_argument('--train-size', default=None, type=int, metavar='N',
                             help='number of training data to be loaded (default none)')
    valid_group = parser.add_mutually_exclusive_group()
    valid_group.add_argument('--val-ratio', default=0.1, type=float, metavar='N',
                             help='percentage of validation data to be loaded (default 0.1)')
    valid_group.add_argument('--val-size', default=None, type=int, metavar='N',
                             help='number of validation data to be loaded (default 1000)')
    test_group = parser.add_mutually_exclusive_group()
    test_group.add_argument('--test-ratio', default=0.1, type=float, metavar='N',
                            help='percentage of test data to be loaded (default 0.1)')
    test_group.add_argument('--test-size', default=0, type=int, metavar='N',
                            help='number of test data to be loaded (default 0 for strict held-out isolation)')
    parser.add_argument('--optim', default='SGD', type=str, metavar='SGD',
                        help='choose an optimizer, SGD or Adam, (default: SGD)')
    parser.add_argument('--atom-fea-len', default=64, type=int, metavar='N',
                        help='number of hidden atom features in conv layers')
    parser.add_argument('--h-fea-len', default=128, type=int, metavar='N',
                        help='number of hidden features after pooling')
    parser.add_argument('--n-conv', default=3, type=int, metavar='N',
                        help='number of conv layers')
    parser.add_argument('--n-h', default=1, type=int, metavar='N',
                        help='number of hidden layers after pooling')
    parser.add_argument('--seed', default=17, type=int, metavar='N',
                        help='random seed for reproducibility (default: 17)')
    parser.add_argument('--out-dir', default='.', type=str, metavar='PATH',
                        help='output directory for checkpoints, logs, and prediction CSVs')
    parser.add_argument('--nbr-cache', default=None, type=str, metavar='PATH',
                        help='optional path to pre-extracted .npz neighbor cache')
    return parser


args = None
best_mae_error = 1e10


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _collect_source_hashes() -> dict:
    tracked = [
        RUNNER_DIR / "main.py",
        RUNNER_DIR / "cgcnn" / "__init__.py",
        RUNNER_DIR / "cgcnn" / "data.py",
        RUNNER_DIR / "cgcnn" / "model.py",
    ]
    files = {p.relative_to(RUNNER_DIR).as_posix(): _sha256_file(p) for p in sorted(tracked)}
    agg = hashlib.sha256(
        "\n".join(f"{k}:{v}" for k, v in sorted(files.items())).encode("utf-8")
    ).hexdigest()
    return {"files": files, "closure_sha256": agg}


class _TeeLogger:
    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self._fh = log_path.open("a", encoding="utf-8", newline="\n")

    def log(self, msg: str) -> None:
        print(msg, flush=True)
        self._fh.write(msg + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def _write_json(path: Path, doc: dict) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_csv(path: Path, fieldnames: list, rows: list) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        if rows:
            w.writerows(rows)
    os.replace(tmp, path)


def main(argv=None) -> int:
    global args, best_mae_error
    parser = build_parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    args.cuda = not args.disable_cuda and torch.cuda.is_available()
    best_mae_error = 1e10 if args.task == 'regression' else 0.0

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = _TeeLogger(out_dir / "train.log")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.cuda:
        torch.cuda.manual_seed_all(args.seed)

    t_start = time.perf_counter()
    started_at = _now_iso()
    max_peak_mib = 0.0

    try:
        sources_initial = _collect_source_hashes()
        data_root = Path(args.data_options[0]).resolve()

        dataset = CIFData(*args.data_options, shuffle=False, nbr_cache=args.nbr_cache)
        total_size = len(dataset)
        test_size = args.test_size if args.test_size is not None else int(args.test_ratio * total_size)
        if test_size != 0:
            raise ValueError(
                f"Strict held-out governance requires test_size == 0 during training/selection; got {test_size}. "
                f"Use predict.py only after all checkpoints are sealed."
            )

        collate_fn = collate_pool
        train_loader, val_loader = get_train_val_test_loader(
            dataset=dataset,
            collate_fn=collate_fn,
            batch_size=args.batch_size,
            train_ratio=args.train_ratio,
            num_workers=args.workers,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            pin_memory=args.cuda,
            train_size=args.train_size,
            val_size=args.val_size,
            test_size=args.test_size,
            return_test=False,
        )

        train_size = len(train_loader.sampler)
        valid_size = len(val_loader.sampler)
        if train_size + valid_size != total_size:
            raise AssertionError(
                f"Expected train_size ({train_size}) + val_size ({valid_size}) == total_size ({total_size})"
            )

        # Patch (2): fit target Normalizer strictly on training indices range(train_size)
        if args.task == 'classification':
            normalizer = Normalizer(torch.zeros(2))
            normalizer.load_state_dict({'mean': 0., 'std': 1.})
        else:
            if train_size < 500:
                warnings.warn('Training split has fewer than 500 data points.')
                sample_data_list = [dataset[i] for i in range(train_size)]
            else:
                sample_data_list = [dataset[i] for i in sample(range(train_size), 500)]
            _, sample_target, _ = collate_pool(sample_data_list)
            normalizer = Normalizer(sample_target)

        structures, _, _ = dataset[0]
        orig_atom_fea_len = structures[0].shape[-1]
        nbr_fea_len = structures[1].shape[-1]
        model = CrystalGraphConvNet(
            orig_atom_fea_len,
            nbr_fea_len,
            atom_fea_len=args.atom_fea_len,
            n_conv=args.n_conv,
            h_fea_len=args.h_fea_len,
            n_h=args.n_h,
            classification=(args.task == 'classification'),
        )
        if args.cuda:
            model.cuda()

        criterion = nn.NLLLoss() if args.task == 'classification' else nn.MSELoss()
        if args.optim == 'SGD':
            optimizer = optim.SGD(
                model.parameters(), args.lr, momentum=args.momentum, weight_decay=args.weight_decay
            )
        elif args.optim == 'Adam':
            optimizer = optim.Adam(model.parameters(), args.lr, weight_decay=args.weight_decay)
        else:
            raise NameError('Only SGD or Adam is allowed as --optim')

        scheduler = MultiStepLR(optimizer, milestones=args.lr_milestones, gamma=0.1)

        if args.resume and os.path.isfile(args.resume):
            logger.log(f"=> loading checkpoint '{args.resume}'")
            checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
            args.start_epoch = checkpoint['epoch']
            best_mae_error = checkpoint['best_mae_error']
            model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            normalizer.load_state_dict(checkpoint['normalizer'])
            if 'scheduler' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler'])

        param_count = sum(p.numel() for p in model.parameters())
        device_str = "cuda:0" if args.cuda else "cpu"
        gpu_name = torch.cuda.get_device_name(0) if args.cuda else "cpu"

        _write_json(
            out_dir / "source_hashes.json",
            {
                "schema": "cgcnn_patched_source_hashes_v1",
                "generated_at": _now_iso(),
                "code": sources_initial,
                "data_files": {
                    "id_prop.csv": _sha256_file(data_root / "id_prop.csv"),
                    "atom_init.json": _sha256_file(data_root / "atom_init.json"),
                },
            },
        )
        _write_json(
            out_dir / "config.json",
            {
                "schema": "cgcnn_patched_config_v1",
                "generated_at": started_at,
                "seed": int(args.seed),
                "task": args.task,
                "epochs": int(args.epochs),
                "batch_size": int(args.batch_size),
                "optimizer": args.optim,
                "lr": float(args.lr),
                "momentum": float(args.momentum),
                "weight_decay": float(args.weight_decay),
                "lr_milestones": list(args.lr_milestones),
                "lr_gamma": 0.1,
                "loss": "NLLLoss" if args.task == "classification" else "MSELoss",
                "model_architecture": {
                    "orig_atom_fea_len": int(orig_atom_fea_len),
                    "nbr_fea_len": int(nbr_fea_len),
                    "atom_fea_len": int(args.atom_fea_len),
                    "h_fea_len": int(args.h_fea_len),
                    "n_conv": int(args.n_conv),
                    "n_h": int(args.n_h),
                    "parameter_count": int(param_count),
                },
                "split": {
                    "train_size": int(train_size),
                    "val_size": int(valid_size),
                    "test_size": 0,
                    "normalizer_fit_scope": f"range({train_size})_sample_{min(train_size, 500)}",
                    "normalizer_mean": float(normalizer.mean),
                    "normalizer_std": float(normalizer.std),
                },
                "test_evaluated": False,
                "device": device_str,
                "gpu_name": gpu_name,
                "torch_version": torch.__version__,
            },
        )

        epoch_cols = [
            "epoch", "lr", "train_loss", "train_mae_ev", "val_loss", "val_mae_ev",
            "best_val_mae_ev", "is_best", "epoch_seconds", "peak_cuda_allocated_mib",
        ]
        epoch_rows = []
        epochs_csv_path = out_dir / "epochs.csv"
        ckpt_path = out_dir / "checkpoint.pth.tar"
        best_path = out_dir / "model_best.pth.tar"

        for epoch in range(args.start_epoch, args.epochs):
            if args.cuda:
                torch.cuda.reset_peak_memory_stats()
            ep_t0 = time.perf_counter()
            current_lr = float(optimizer.param_groups[0]["lr"])

            train_loss, train_mae = train(train_loader, model, criterion, optimizer, epoch, normalizer, logger=logger)
            mae_error, val_loss = validate(val_loader, model, criterion, normalizer, logger=logger, return_loss=True)
            if mae_error != mae_error:
                raise RuntimeError("Exit due to NaN validation MAE")

            scheduler.step()

            if args.task == 'regression':
                is_best = mae_error < best_mae_error
                best_mae_error = min(mae_error, best_mae_error)
            else:
                is_best = mae_error > best_mae_error
                best_mae_error = max(mae_error, best_mae_error)

            save_checkpoint(
                {
                    'epoch': epoch + 1,
                    'state_dict': model.state_dict(),
                    'best_mae_error': best_mae_error,
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'normalizer': normalizer.state_dict(),
                    'args': vars(args),
                },
                is_best,
                filename=str(ckpt_path),
                best_filename=str(best_path),
            )

            ep_sec = time.perf_counter() - ep_t0
            peak_mib = float(torch.cuda.max_memory_allocated() / (2 ** 20)) if args.cuda else 0.0
            max_peak_mib = max(max_peak_mib, peak_mib)

            epoch_rows.append(
                {
                    "epoch": epoch + 1,
                    "lr": f"{current_lr:.8g}",
                    "train_loss": f"{float(train_loss):.8f}",
                    "train_mae_ev": f"{float(train_mae):.8f}",
                    "val_loss": f"{float(val_loss):.8f}",
                    "val_mae_ev": f"{float(mae_error):.8f}",
                    "best_val_mae_ev": f"{float(best_mae_error):.8f}",
                    "is_best": 1 if is_best else 0,
                    "epoch_seconds": f"{ep_sec:.3f}",
                    "peak_cuda_allocated_mib": f"{peak_mib:.2f}",
                }
            )
            _write_csv(epochs_csv_path, epoch_cols, epoch_rows)

        # Patch (5): deterministic reload evaluation of best validation-MAE checkpoint on train & val
        best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(best_checkpoint['state_dict'])
        normalizer.load_state_dict(best_checkpoint['normalizer'])

        train_eval_loader = DataLoader(
            Subset(dataset, list(range(0, train_size))),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            collate_fn=collate_fn,
            pin_memory=args.cuda,
        )
        val_eval_loader = DataLoader(
            Subset(dataset, list(range(train_size, train_size + valid_size))),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            collate_fn=collate_fn,
            pin_memory=args.cuda,
        )

        train_metrics, train_pred_rows = _evaluate_deterministic(train_eval_loader, model, normalizer, cuda=args.cuda)
        val_metrics, val_pred_rows = _evaluate_deterministic(val_eval_loader, model, normalizer, cuda=args.cuda)

        pred_cols = ["qmof_id", "target", "prediction", "error", "abs_error"]
        _write_csv(out_dir / "train_predictions.csv", pred_cols, train_pred_rows)
        _write_csv(out_dir / "val_predictions.csv", pred_cols, val_pred_rows)

        elapsed_sec = round(time.perf_counter() - t_start, 3)
        _write_json(
            out_dir / "summary.json",
            {
                "schema": "cgcnn_patched_run_summary_v1",
                "status": "passed",
                "seed": int(args.seed),
                "epochs_configured": int(args.epochs),
                "epochs_completed": len(epoch_rows),
                "best_epoch": int(best_checkpoint["epoch"]),
                "best_val_mae_ev": float(best_checkpoint["best_mae_error"]),
                "train_count": int(train_size),
                "val_count": int(valid_size),
                "test_count": 0,
                "test_evaluated": False,
                "reloaded_train_metrics": train_metrics,
                "reloaded_val_metrics": val_metrics,
                "normalizer_mean": float(normalizer.mean),
                "normalizer_std": float(normalizer.std),
                "parameter_count": int(param_count),
                "started_at": started_at,
                "completed_at": _now_iso(),
                "elapsed_seconds": elapsed_sec,
                "device": device_str,
                "gpu_name": gpu_name,
                "torch_version": torch.__version__,
                "peak_cuda_allocated_mib": round(max_peak_mib, 2),
                "source_hashes_initial_sha256": sources_initial["closure_sha256"],
            },
        )
        return 0
    finally:
        logger.close()


def _evaluate_deterministic(loader, model, normalizer, cuda=False):
    model.eval()
    preds, targets, cif_ids = [], [], []
    with torch.no_grad():
        for input_data, target, batch_cif_ids in loader:
            if cuda:
                input_var = (
                    input_data[0].cuda(non_blocking=True),
                    input_data[1].cuda(non_blocking=True),
                    input_data[2].cuda(non_blocking=True),
                    [crys_idx.cuda(non_blocking=True) for crys_idx in input_data[3]],
                )
            else:
                input_var = input_data
            output = model(*input_var)
            denormed = normalizer.denorm(output.data.cpu()).view(-1).tolist()
            preds.extend(denormed)
            targets.extend(target.view(-1).tolist())
            cif_ids.extend(batch_cif_ids)
    preds_arr = np.asarray(preds, dtype=np.float64)
    targets_arr = np.asarray(targets, dtype=np.float64)
    errs = preds_arr - targets_arr
    abs_errs = np.abs(errs)
    metrics_dict = {
        "n": int(len(preds_arr)),
        "mae_ev": float(np.mean(abs_errs)),
        "rmse_ev": float(math.sqrt(float(np.mean(errs ** 2)))),
        "medae_ev": float(np.median(abs_errs)),
    }
    rows = [
        {
            "qmof_id": qid,
            "target": f"{t:.10f}",
            "prediction": f"{p:.10f}",
            "error": f"{p - t:.10f}",
            "abs_error": f"{abs(p - t):.10f}",
        }
        for qid, t, p in zip(cif_ids, targets_arr, preds_arr)
    ]
    return metrics_dict, rows


def train(train_loader, model, criterion, optimizer, epoch, normalizer, logger=None):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    if args.task == 'regression':
        mae_errors = AverageMeter()
    else:
        accuracies = AverageMeter()
        precisions = AverageMeter()
        recalls = AverageMeter()
        fscores = AverageMeter()
        auc_scores = AverageMeter()

    model.train()
    end = time.time()
    for i, (input_data, target, _) in enumerate(train_loader):
        data_time.update(time.time() - end)
        if args.cuda:
            input_var = (
                Variable(input_data[0].cuda(non_blocking=True)),
                Variable(input_data[1].cuda(non_blocking=True)),
                input_data[2].cuda(non_blocking=True),
                [crys_idx.cuda(non_blocking=True) for crys_idx in input_data[3]],
            )
        else:
            input_var = (Variable(input_data[0]), Variable(input_data[1]), input_data[2], input_data[3])

        target_normed = normalizer.norm(target) if args.task == 'regression' else target.view(-1).long()
        target_var = Variable(target_normed.cuda(non_blocking=True)) if args.cuda else Variable(target_normed)

        output = model(*input_var)
        loss = criterion(output, target_var)

        if args.task == 'regression':
            mae_error = mae(normalizer.denorm(output.data.cpu()), target)
            losses.update(float(loss.item()), target.size(0))
            mae_errors.update(float(mae_error.item()), target.size(0))
        else:
            accuracy, precision, recall, fscore, auc_score = class_eval(output.data.cpu(), target)
            losses.update(float(loss.item()), target.size(0))
            accuracies.update(accuracy, target.size(0))
            precisions.update(precision, target.size(0))
            recalls.update(recall, target.size(0))
            fscores.update(fscore, target.size(0))
            auc_scores.update(auc_score, target.size(0))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0 and args.task == 'regression':
            msg = (
                f"Epoch: [{epoch}][{i}/{len(train_loader)}]\t"
                f"Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t"
                f"Loss {losses.val:.4f} ({losses.avg:.4f})\t"
                f"MAE {mae_errors.val:.3f} ({mae_errors.avg:.3f})"
            )
            if logger is not None:
                logger.log(msg)
            else:
                print(msg)

    return (losses.avg, mae_errors.avg) if args.task == 'regression' else (losses.avg, auc_scores.avg)


def validate(val_loader, model, criterion, normalizer, test=False, logger=None, return_loss=False):
    if test:
        raise ValueError("Test evaluation inside validate() is disabled; use predict.py on sealed checkpoints.")
    batch_time = AverageMeter()
    losses = AverageMeter()
    mae_errors = AverageMeter() if args.task == 'regression' else None
    auc_scores = None if args.task == 'regression' else AverageMeter()

    model.eval()
    end = time.time()
    for i, (input_data, target, _) in enumerate(val_loader):
        with torch.no_grad():
            if args.cuda:
                input_var = (
                    Variable(input_data[0].cuda(non_blocking=True)),
                    Variable(input_data[1].cuda(non_blocking=True)),
                    input_data[2].cuda(non_blocking=True),
                    [crys_idx.cuda(non_blocking=True) for crys_idx in input_data[3]],
                )
            else:
                input_var = (Variable(input_data[0]), Variable(input_data[1]), input_data[2], input_data[3])
            target_normed = normalizer.norm(target) if args.task == 'regression' else target.view(-1).long()
            target_var = Variable(target_normed.cuda(non_blocking=True)) if args.cuda else Variable(target_normed)
            output = model(*input_var)
            loss = criterion(output, target_var)

        if args.task == 'regression':
            mae_error = mae(normalizer.denorm(output.data.cpu()), target)
            losses.update(float(loss.item()), target.size(0))
            mae_errors.update(float(mae_error.item()), target.size(0))
        else:
            _, _, _, _, auc_score = class_eval(output.data.cpu(), target)
            losses.update(float(loss.item()), target.size(0))
            auc_scores.update(auc_score, target.size(0))

        batch_time.update(time.time() - end)
        end = time.time()

    if args.task == 'regression':
        msg = f" * MAE {mae_errors.avg:.3f}"
        if logger is not None:
            logger.log(msg)
        else:
            print(msg)
        return (mae_errors.avg, losses.avg) if return_loss else mae_errors.avg
    return (auc_scores.avg, losses.avg) if return_loss else auc_scores.avg


class Normalizer(object):
    """Normalize a Tensor and restore it later."""
    def __init__(self, tensor):
        self.mean = torch.mean(tensor)
        self.std = torch.std(tensor)

    def norm(self, tensor):
        return (tensor - self.mean) / self.std

    def denorm(self, normed_tensor):
        return normed_tensor * self.std + self.mean

    def state_dict(self):
        return {'mean': self.mean, 'std': self.std}

    def load_state_dict(self, state_dict):
        self.mean = state_dict['mean'].cpu() if torch.is_tensor(state_dict['mean']) else state_dict['mean']
        self.std = state_dict['std'].cpu() if torch.is_tensor(state_dict['std']) else state_dict['std']


def mae(prediction, target):
    return torch.mean(torch.abs(target - prediction))


def class_eval(prediction, target):
    prediction = np.exp(prediction.numpy())
    target = target.numpy()
    pred_label = np.argmax(prediction, axis=1)
    target_label = np.squeeze(target)
    if prediction.shape[1] == 2:
        precision, recall, fscore, _ = metrics.precision_recall_fscore_support(
            target_label, pred_label, average='binary'
        )
        auc_score = metrics.roc_auc_score(target_label, prediction[:, 1])
        accuracy = metrics.accuracy_score(target_label, pred_label)
    else:
        raise NotImplementedError
    return accuracy, precision, recall, fscore, auc_score


class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def save_checkpoint(state, is_best, filename='checkpoint.pth.tar', best_filename='model_best.pth.tar'):
    torch.save(state, filename)
    if is_best:
        shutil.copyfile(filename, best_filename)


if __name__ == '__main__':
    raise SystemExit(main())
