#!/usr/bin/env python3
"""
Master one-click reproduction & verification entrypoint across all four modules:
  1. Module 1 (01_feature_degeneracy): SHA-256 & collision verification of T1/T2/T3/B1/B2
  2. Module 2 (02_dft_and_divergence_diagnostics): PAW f-electron priors, 3-layer W1/bootstrap
     divergence across MP/JARVIS/OQMD/QMOF, and Ce(III)/Ce(IV) oxidation-state splits
  3. Module 3 (03_cgcnn_controls): Patched CGCNN config/parameter/isolation check, Matbench
     fold 0 SHA-256 split verification, and JARVIS-DFT pretrained ALIGNN scoring
  4. Module 4 (04_analysis_and_figures): 10,000-cluster bootstrap CIs, 18-model Matbench
     leaderboard screening, all 8 publication figures (600-DPI PNG + vector PDF + SVG),
     and all 28 manuscript & SI tables (Main Tables 1-3 + SI Tables S1-S11b).

Usage:
  python 04_analysis_and_figures/reproduce_all.py --data-dir /path/to/zenodo_archive_v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from bootstrap_and_stats import resolve_data_dir  # noqa: E402


def _run_step(name: str, cmd: list[str], cwd: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    elapsed = round(time.perf_counter() - t0, 3)
    if proc.returncode != 0:
        sys.stderr.write(f"\n[FAIL] {name} (exit={proc.returncode}, {elapsed}s)\n")
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise RuntimeError(f"Step failed: {name} (exit={proc.returncode})")
    print(f"[PASS] {name:<52} ({elapsed:>6.2f}s)")
    return {
        "step": name,
        "status": "PASS",
        "elapsed_seconds": elapsed,
        "stdout_tail": [ln for ln in proc.stdout.strip().splitlines()[-8:]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="End-to-end verification and reproduction of all figures, tables, and diagnostics."
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Path to extracted zenodo_archive_v1 directory (defaults to ZENODO_DATA_DIR env var).",
    )
    parser.add_argument(
        "--out-dir",
        default=str(HERE / "output"),
        help="Output directory for reproduced figures, tables, and receipts.",
    )
    parser.add_argument(
        "--n-resamples",
        type=int,
        default=10000,
        help="Resamples for 3-layer external divergence permutation/bootstrap checks (default: 10000).",
    )
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir = out_dir / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)

    py = sys.executable
    steps_spec = [
        (
            "Preregistrations: Git blob SHA-1 & SHA-256 parity",
            [py, str(REPO_ROOT / "preregistrations" / "verify_preregistrations.py")],
        ),
        (
            "Module 1: Feature table SHA-256 & degeneracy check",
            [py, str(REPO_ROOT / "01_feature_degeneracy" / "verify_feature_tables.py")],
        ),
        (
            "Module 2a: PAW f-electron pre-training diagnostic",
            [
                py,
                str(REPO_ROOT / "02_dft_and_divergence_diagnostics" / "paw_pretraining_diagnostic.py"),
                "--out-json",
                str(receipts_dir / "paw_diagnostic_receipt.json"),
            ],
        ),
        (
            "Module 2b: Three-layer band-gap divergence engine",
            [
                py,
                str(REPO_ROOT / "02_dft_and_divergence_diagnostics" / "stats_engine.py"),
                "--data-dir",
                str(data_dir),
                "--n-resamples",
                str(args.n_resamples),
                "--out-json",
                str(receipts_dir / "three_layer_divergence_receipt.json"),
            ],
        ),
        (
            "Module 2c: Ce(III)/Ce(IV) oxidation-state split",
            [
                py,
                str(REPO_ROOT / "02_dft_and_divergence_diagnostics" / "ce_oxidation_state_diagnostics.py"),
                "--data-dir",
                str(data_dir),
                "--out-json",
                str(receipts_dir / "ce_oxidation_receipt.json"),
            ],
        ),
        (
            "Module 3a: Patched CGCNN configs & test_D isolation",
            [
                py,
                str(REPO_ROOT / "03_cgcnn_controls" / "drivers" / "run_qmof_controls.py"),
                "--verify-configs",
            ],
        ),
        (
            "Module 3b: Matbench fold 0 SHA-256 inner split",
            [
                py,
                str(REPO_ROOT / "03_cgcnn_controls" / "drivers" / "run_matbench_fold0.py"),
                "--verify-split",
                "--data-dir",
                str(data_dir),
            ],
        ),
        (
            "Module 3c: JARVIS-DFT pretrained ALIGNN scoring",
            [
                py,
                str(REPO_ROOT / "03_cgcnn_controls" / "drivers" / "run_jarvis_alignn_eval.py"),
                "--score-only",
                "--data-dir",
                str(data_dir),
                "--out-json",
                str(receipts_dir / "jarvis_alignn_receipt.json"),
            ],
        ),
        (
            "Module 4a: 10,000-cluster bootstrap & 18-model check",
            [
                py,
                str(HERE / "bootstrap_and_stats.py"),
                "--data-dir",
                str(data_dir),
                "--out-json",
                str(receipts_dir / "headline_stats_receipt.json"),
            ],
        ),
        (
            "Module 4b: Main Figures 1-5, Fig 4b, Fig S1 & TOC",
            [
                py,
                str(HERE / "reproduce_main_figures.py"),
                "--data-dir",
                str(data_dir),
                "--out-dir",
                str(out_dir / "figures"),
            ],
        ),
        (
            "Module 4c: Main Tables 1-3 & SI Tables S1-S11b (28)",
            [
                py,
                str(HERE / "reproduce_tables.py"),
                "--data-dir",
                str(data_dir),
                "--out-dir",
                str(out_dir / "tables"),
            ],
        ),
    ]

    t_start = time.perf_counter()
    step_records = [_run_step(label, cmd, REPO_ROOT) for label, cmd in steps_spec]
    total_s = round(time.perf_counter() - t_start, 3)

    master_receipt = {
        "schema": "cgc_jcim_full_reproduction_receipt_v1",
        "status": "PASS",
        "qmof_test_d_evaluations_or_reads": 0,
        "total_steps": len(step_records),
        "total_elapsed_seconds": total_s,
        "steps": step_records,
    }
    receipt_path = out_dir / "reproduction_receipt.json"
    receipt_path.write_text(json.dumps(master_receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nALL {len(step_records)} REPRODUCTION STEPS PASSED in {total_s:.2f}s -> {receipt_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
