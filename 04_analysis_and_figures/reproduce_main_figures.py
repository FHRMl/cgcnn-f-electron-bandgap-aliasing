#!/usr/bin/env python3
"""
Reproduce all publication figures from the extracted Zenodo data archive:
  - Figure_1 (Two-sided mechanism: T1 92D collision, QMOF La/Ce gaps, shared output)
  - Figure_2 (Materials Project fold 0 paired T1 vs. T3 out-of-sample test MAE)
  - Figure_3 (QMOF 3-table comparison T1/T2/T3 & matched-capacity B1 vs. B2 control)
  - Figure_4 (Materials Project leaderboard biases & MP/QMOF Ce(III)/Ce(IV) split)
  - Figure_4b (Standalone oxidation-state split companion panel)
  - Figure_5 (Matbench mp_gap 18-submission signed-bias heatmap; all-caps MEGNet)
  - Figure_S1_diagnostic_scorecard (SI Figure S1 cross-database diagnostic scorecard)
  - TOC_graphic (ACS JCIM 3.25 x 1.75 in Table of Contents graphic)

Exports 600-DPI opaque-white PNGs, native vector PDFs (pdf.fonttype = 42), and
editable SVGs (svg.fonttype = "none") using pure Python stdlib + NumPy + Matplotlib + Pillow
(zero pandas or pymupdf dependency; zero QMOF test_D reads).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean
import sys
from typing import Any
import xml.etree.ElementTree as ET

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    Patch,
    PathPatch,
    Polygon,
    Rectangle,
)
from matplotlib.path import Path as MplPath
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from bootstrap_and_stats import (  # noqa: E402
    SEEDS_3,
    classify_single_metal_ion,
    read_csv_data,
    read_json_data,
    resolve_data_dir,
    sha256_file,
)

# Exact manuscript palette (v4 / v5)
PLUM, TEAL, NAVY, SAGE = "#9E476B", "#1E7C7A", "#2F5586", "#6C8EA4"
GRAY, LIGHT, MIST, INK = "#7F8C96", "#CBD4DC", "#EEF2F5", "#1F2933"
ARROW_TEAL = "#6BA3A1"

FONT = next(
    (
        candidate
        for candidate in ("Arial", "Helvetica", "DejaVu Sans")
        if any(face.name == candidate for face in font_manager.fontManager.ttflist)
    ),
    "DejaVu Sans",
)


def apply_manuscript_rcparams(legend_pt: float = 7.0, salt: str = "jcim-release-v1") -> None:
    mpl.rcParams.update(
        {
            "font.family": FONT,
            "font.size": 7.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": legend_pt,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "axes.edgecolor": INK,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "legend.frameon": False,
            "grid.color": LIGHT,
            "grid.linestyle": "--",
            "grid.alpha": 0.35,
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": salt,
            "savefig.dpi": 600,
            "savefig.transparent": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save_and_verify_trio(fig: plt.Figure, out_dir: Path, stem: str, dpi: int = 600) -> dict[str, Any]:
    size_inches = tuple(float(v) for v in fig.get_size_inches())
    png_dir = out_dir / "png_600dpi"
    pdf_dir = out_dir / "pdf_vector"
    svg_dir = out_dir / "svg_vector"

    exported: dict[str, str] = {}
    for ext, folder in (("png", png_dir), ("pdf", pdf_dir), ("svg", svg_dir)):
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / f"{stem}.{ext}"
        metadata = (
            {"CreationDate": None, "ModDate": None}
            if ext == "pdf"
            else {"Date": None}
            if ext == "svg"
            else None
        )
        fig.savefig(
            dest,
            format=ext,
            dpi=dpi,
            bbox_inches=None,
            transparent=False,
            facecolor="white",
            metadata=metadata,
        )
        exported[ext] = dest.as_posix()
    plt.close(fig)

    # Verify PNG geometry, 600 DPI, and opaque white background
    png_path = png_dir / f"{stem}.png"
    expected_px = tuple(np.rint(np.asarray(size_inches) * float(dpi)).astype(int).tolist())
    with Image.open(png_path) as img:
        if img.size != expected_px:
            raise AssertionError(f"{stem}.png size {img.size} != expected {expected_px}")
        got_dpi = img.info.get("dpi", (0, 0))
        if not np.allclose(got_dpi, [float(dpi), float(dpi)], atol=0.1):
            raise AssertionError(f"{stem}.png DPI {got_dpi} != {dpi}")
        if img.mode != "RGB" and img.getchannel("A").getextrema() != (255, 255):
            raise AssertionError(f"{stem}.png is not fully opaque")
        if tuple(img.getpixel((0, 0)))[:3] != (255, 255, 255):
            raise AssertionError(f"{stem}.png top-left pixel is not opaque white")

    # Verify SVG contains editable vector text nodes and zero embedded raster images
    svg_path = svg_dir / f"{stem}.svg"
    svg_root = ET.parse(svg_path).getroot()
    svg_texts = svg_root.findall(".//{*}text")
    svg_images = svg_root.findall(".//{*}image")
    if not svg_texts or svg_images:
        raise AssertionError(f"{stem}.svg failed vector check: texts={len(svg_texts)}, images={len(svg_images)}")

    # Verify PDF header
    pdf_path = pdf_dir / f"{stem}.pdf"
    pdf_bytes = pdf_path.read_bytes()
    if not pdf_bytes.startswith(b"%PDF-") or len(pdf_bytes) < 1024:
        raise AssertionError(f"{stem}.pdf invalid PDF output")

    return {
        "figure": stem,
        "size_inches": list(size_inches),
        "pixels_600dpi": list(expected_px),
        "svg_text_nodes": len(svg_texts),
        "files": {
            f"png_600dpi/{stem}.png": {"sha256": sha256_file(png_path), "bytes": png_path.stat().st_size},
            f"pdf_vector/{stem}.pdf": {"sha256": sha256_file(pdf_path), "bytes": pdf_path.stat().st_size},
            f"svg_vector/{stem}.svg": {"sha256": sha256_file(svg_path), "bytes": svg_path.stat().st_size},
        },
    }


# =============================================================================
# Figure 1: Two-sided mechanism (T1 92D collision, QMOF La/Ce gaps, shared output)
# =============================================================================


def build_figure_1(data_dir: Path, out_dir: Path) -> dict[str, Any]:
    apply_manuscript_rcparams(legend_pt=7.0, salt="manuscript-v4")
    receipt = read_json_data(data_dir, "predictions/qmof/amendment_030/input_receipt.json")["arms"]["T1"]
    assert [57, 58] in receipt["collision_groups_z"]
    evidence = read_json_data(data_dir, "predictions/qmof/amendment_030/amendment030_verdicts.json")[
        "paired_comparisons"
    ]

    members = [
        r
        for r in read_csv_data(data_dir, "splits_and_manifests/oxidation_states/qmof_materials.csv")
        if r["split"] == "train_D"
    ]
    train_targets = {
        r["qmof_id"]: float(r["target"])
        for r in read_csv_data(data_dir, "predictions/qmof/amendment_030/T1/seed17/train_predictions.csv")
    }
    by_el: dict[str, list[float]] = {"La": [], "Ce": []}
    for r in members:
        el = "La" if r["group"] == "La" else "Ce"
        by_el[el].append(train_targets[r["id"]])
    assert sum(len(v) for v in by_el.values()) == len(members)

    # Cross-check DFT metadata & signed biases
    dft_rows = {
        r["element"]: r
        for r in read_csv_data(data_dir, "metadata_and_features/dft_paw_metadata/element_dft_settings.csv")
    }
    assert "La" in dft_rows and "Ce" in dft_rows
    groups = [
        r
        for r in read_json_data(data_dir, "splits_and_manifests/oxidation_states/qmof.json")["groups"]
        if r["scope"] == "train_D"
    ]
    assert all(np.sign(float(r["T1_bias"])) == (-1 if r["group"] == "La" else 1) for r in groups)

    ce_drop = float(evidence["T1-T3"]["Ce_train"]["mean_delta_ev"])
    global_pair = {k: float(v["global_val"]["mean_delta_ev"]) for k, v in evidence.items()}
    spread = float(np.ptp([0.0, *global_pair.values()]) * 1000.0)
    bound = int(np.floor(spread)) + 1

    fig = plt.figure(figsize=(7.0, 2.3))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 7), ylim=(0, 2.3))
    ax.set_axis_off()

    def label(x, y, content, size=7.5, color=INK, weight="normal", ha="left"):
        return ax.text(x, y, content, fontsize=size, ha=ha, va="center", color=color, weight=weight)

    def box(x, y, w, h, fill, edge=LIGHT):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=0.045",
                linewidth=0.8,
                facecolor=fill,
                edgecolor=edge,
            )
        )

    def arrow(x1, y1, x2, y2, color=GRAY, scale=8, lw=1.0):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>",
                shrinkA=0,
                shrinkB=0,
                mutation_scale=scale,
                lw=lw,
                color=color,
            )
        )

    for x, width in [(0.06, 2.03), (2.30, 2.36), (4.88, 2.06)]:
        box(x, 0.43, width, 1.79, "white")
    for x1, x2 in [(2.11, 2.28), (4.68, 4.86)]:
        arrow(x1, 1.31, x2, 1.31, GRAY, 6.5, 0.8)
    for x, heading, sub in [
        (0.20, "Element features", "Original CGCNN table (T1)"),
        (2.44, "DFT band gaps", "La empty 4f   \u00b7   Ce valence 4f"),
        (5.02, "GNN prediction", "At fixed structural environment"),
    ]:
        label(x, 2.02, heading, 9, weight="bold")
        label(x, 1.80, sub)

    for el, y, col, bg in [("La", 1.37, NAVY, "#EDF2F8"), ("Ce", 0.93, PLUM, "#F7EDF1")]:
        box(0.23, y - 0.145, 0.44, 0.29, bg, edge=col)
        label(0.45, y, el, 9, col, "bold", "center")
        track = MplPath(
            [(0.67, y), (0.88, y), (0.98, 1.15), (1.13, 1.15)],
            [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4],
        )
        ax.add_patch(PathPatch(track, lw=1.15, edgecolor=col, facecolor="none"))
    arrow(1.12, 1.15, 1.33, 1.15, INK, 7)
    box(1.36, 0.91, 0.54, 0.48, MIST, SAGE)
    label(1.63, 1.15, f"{receipt['dimensions']}D", 9, INK, "bold", "center")
    label(1.075, 0.62, "Identical element encoding", ha="center")

    max_target = max(max(by_el["La"]), max(by_el["Ce"]))
    bins = np.arange(0, np.ceil(max_target * 4.0) / 4.0 + 0.251, 0.25)
    x0, x1, base, height = 2.48, 4.46, 0.86, 0.59
    xx = x0 + bins / bins[-1] * (x1 - x0)
    for el, color, tx in [("La", NAVY, 3.49), ("Ce", PLUM, 2.48)]:
        arr = np.asarray(by_el[el], dtype=float)
        counts = np.histogram(arr, bins=bins)[0]
        relative = counts / max(counts)
        half_steps = np.repeat(xx, 2)[1:-1]
        levels = np.repeat(relative, 2)
        ax.fill_between(half_steps, base, base + levels * height, color=color, alpha=0.14, linewidth=0)
        ax.plot(half_steps, base + levels * height, color=color, lw=1.0, solid_capstyle="butt")
        med = float(np.median(arr))
        label(tx, 1.57, f"{el} median  {med:.2f}", color=color, weight="bold")
    ax.plot([x0, x1], [base, base], color=GRAY, lw=0.6)
    for tick in (0, 2, 4):
        xt = x0 + tick / bins[-1] * (x1 - x0)
        ax.plot([xt, xt], [base - 0.035, base], color=GRAY, lw=0.6)
        label(xt, base - 0.12, str(tick), 7, ha="center")
    label(3.48, 0.56, "QMOF training PBE gap / eV", 7, ha="center")

    cx, mid = 5.44, 1.27
    ax.plot([5.1, 6.72], [mid, mid], color=SAGE, lw=0.8, ls=(0, (2, 2)))
    for y, el, direction, color in [(1.57, "La", "\u2212bias", NAVY), (0.64, "Ce", "+bias", PLUM)]:
        label(5.16, y, el, 8, color, "bold", "center")
        ax.plot(cx, y, "o", ms=3.2, color=color)
        arrow(cx, y, cx, mid + np.sign(y - mid) * 0.035, color, 7, 1.25)
        label(5.60, (y + mid) / 2.0, direction, 8, color)
    label(6.02, 1.15, "Shared output", 7)

    ax.add_patch(Rectangle((0.06, 0.05), 6.88, 0.27, fc=MIST, ec="none"))
    label(
        3.50,
        0.185,
        f"Ce training MAE falls by {ce_drop:.2f} eV (T1 \u2192 T3)     |     Global validation MAE shifts by <{bound} meV across tables",
        7.5,
        INK,
        "bold",
        "center",
    )
    return save_and_verify_trio(fig, out_dir, "Figure_1")


# =============================================================================
# Figure 2: Materials Project fold 0 paired T1 vs. T3 test MAE
# =============================================================================


def build_figure_2(data_dir: Path, out_dir: Path) -> dict[str, Any]:
    apply_manuscript_rcparams(legend_pt=7.0, salt="manuscript-v5-pack")
    seal = read_json_data(data_dir, "predictions/matbench_mp_gap/fold0/assessment.json")
    rows = [
        r
        for r in read_csv_data(data_dir, "predictions/matbench_mp_gap/fold0/paired_endpoint_predictions.csv")
        if r["split"] == "official_test"
    ]
    assert len({r["id"] for r in rows}) == len(rows) == int(seal["n_test"])

    elements = ["Ce", "La", "Gd", "Sm", "Np", "Th", "Ho", "Er"]
    by_el: dict[str, list[dict[str, str]]] = {el: [] for el in elements}
    for r in rows:
        el = classify_single_metal_ion(r["reduced_formula"])
        if el in by_el:
            if el in {"Ce", "La", "Gd", "Ho", "Er"} and r.get("ionic_element"):
                assert r["ionic_element"] == el
            by_el[el].append(r)

    frame: dict[str, dict[str, float]] = {}
    for el in elements:
        sub = by_el[el]
        t1_seed_maes = [
            float(np.mean([abs(float(r[f"T1/seed{s}"]) - float(r["target_ev"])) for r in sub]))
            for s in SEEDS_3
        ]
        t3_seed_maes = [
            float(np.mean([abs(float(r[f"T3/seed{s}"]) - float(r["target_ev"])) for r in sub]))
            for s in SEEDS_3
        ]
        t1_m = mean(t1_seed_maes)
        t3_m = mean(t3_seed_maes)
        frame[el] = {"T1": t1_m, "T3": t3_m, "T3_minus_T1": t3_m - t1_m}

    fig = plt.figure(figsize=(7.00, 3.25))
    y0, h = 0.190, 0.590
    ax = fig.add_axes([0.090, y0, 0.545, h])
    ax_tbl = fig.add_axes([0.655, y0, 0.320, h], sharey=ax)

    y = np.array([7.80, 6.95, 5.45, 4.60, 3.10, 2.25, 0.75, -0.10])
    ylim = (-0.75, 8.45)

    ax.set(ylim=ylim, xlim=(0.0, 1.40), xlabel="Test MAE (eV)")
    ax.set_xticks(np.arange(0.0, 1.41, 0.2))
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(False)

    ax_tbl.set(xlim=(0.0, 1.0), ylim=ylim)
    ax_tbl.axis("off")

    for yi, el in zip(y, elements):
        ax.text(-0.045, yi, el, ha="right", va="center", fontsize=8.0, color=INK, clip_on=False)

    for yi, el in zip(y, elements):
        t1, t3 = frame[el]["T1"], frame[el]["T3"]
        drop = t1 - t3
        if drop >= 0.05:
            head_len = 4.5 if drop >= 0.12 else 3.2
            head_wid = 2.4 if drop >= 0.12 else 1.9
            s_a = 3.8 if drop >= 0.12 else 3.0
            s_b = 4.4 if drop >= 0.12 else 3.6
            ax.add_patch(
                FancyArrowPatch(
                    (t1, yi),
                    (t3, yi),
                    arrowstyle=f"-|>,head_length={head_len},head_width={head_wid}",
                    lw=1.50,
                    color=ARROW_TEAL,
                    shrinkA=s_a,
                    shrinkB=s_b,
                    zorder=2,
                )
            )
        else:
            ax.plot([t1, t3], [yi, yi], color=LIGHT, lw=1.35, zorder=2)

    ax.scatter(
        [frame[el]["T1"] for el in elements],
        y,
        s=30,
        marker="o",
        color=PLUM,
        zorder=3,
        edgecolor="white",
        linewidth=0.5,
    )
    ax.scatter(
        [frame[el]["T3"] for el in elements],
        y,
        s=31,
        marker="D",
        color=TEAL,
        zorder=4,
        edgecolor="white",
        linewidth=0.5,
    )

    x_right = (0.25, 0.56, 0.94)
    x_hdr = (0.201, 0.511, 0.876)
    y_hdr = 8.70
    for xh, lbl, color in zip(x_hdr, ["T1 (eV)", "T3 (eV)", "T3 \u2212 T1 (eV)"], [PLUM, TEAL, INK]):
        ax_tbl.text(
            xh, y_hdr, lbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=color, clip_on=False
        )

    for yi, el in zip(y, elements):
        row = frame[el]
        dval = row["T3_minus_T1"]
        dcolor = TEAL if dval <= -0.05 else GRAY
        dweight = "semibold" if dval <= -0.15 else "normal"
        ax_tbl.text(x_right[0], yi, f"{row['T1']:.2f}", ha="right", va="center", fontsize=8.0, color=PLUM)
        ax_tbl.text(x_right[1], yi, f"{row['T3']:.2f}", ha="right", va="center", fontsize=8.0, color=TEAL)
        ax_tbl.text(
            x_right[2],
            yi,
            f"{dval:+.2f}".replace("-", "\u2212"),
            ha="right",
            va="center",
            fontsize=8.0,
            color=dcolor,
            fontweight=dweight,
        )

    fig.text(0.048, 0.925, "Materials Project  |  Fold 0", fontsize=9.2, fontweight="bold", color=INK)
    fig.text(
        0.048, 0.855, "Single-metal-ion test set  \u00b7  Ho/Er concordant control", fontsize=7.6, color=GRAY
    )

    leg = [
        Line2D([], [], marker="o", ms=5.2, color=PLUM, lw=0, label="T1 (original)"),
        Line2D([], [], marker="D", ms=5.0, color=TEAL, lw=0, label="T3 (degeneracy-free)"),
    ]
    fig.legend(
        handles=leg,
        loc="center left",
        bbox_to_anchor=(0.045, 0.052),
        ncol=2,
        fontsize=7.5,
        columnspacing=1.5,
        handletextpad=0.35,
        borderaxespad=0,
    )
    return save_and_verify_trio(fig, out_dir, "Figure_2")


# =============================================================================
# Figure 3: QMOF 3-table comparison & matched-parameter identity control
# =============================================================================


def build_figure_3(data_dir: Path, out_dir: Path) -> dict[str, Any]:
    apply_manuscript_rcparams(legend_pt=7.0, salt="manuscript-v5-pack")
    arms = ("T1", "T2", "T3")
    elements = ("Ce", "La", "Sm", "Gd", "Ho", "Er")
    colors = {"T1": PLUM, "T2": SAGE, "T3": TEAL}

    verdict = read_json_data(data_dir, "predictions/qmof/amendment_030/amendment030_verdicts.json")
    archived_rows = read_csv_data(data_dir, "predictions/qmof/amendment_030/amendment030_element_ratios.csv")
    archived = {(r["arm"], r["element"]): r for r in archived_rows}
    seeds = verdict["seeds"]

    metrics: dict[str, dict[str, Any]] = {}
    validation: dict[str, dict[str, Any]] = {}
    for arm in arms:
        metrics[arm] = {}
        for el in elements:
            row = archived[(arm, el)]
            vals = {str(s): float(row[f"train_mae_seed{s}_ev"]) for s in seeds}
            metrics[arm][el] = {"n": int(row["n_train"]), "by_seed_ev": vals, "mean_mae_ev": mean(vals.values())}
        by_seed = {}
        for s in seeds:
            run = read_json_data(data_dir, f"predictions/qmof/amendment_030/{arm}/seed{s}/summary.json")
            assert int(run["test_count"]) == 0 and int(run["outside_development_payloads_read"]) == 0
            by_seed[str(s)] = float(run["reloaded_val_metrics"]["mae_ev"])
        validation[arm] = {"by_seed_ev": by_seed, "mean_mae_ev": mean(by_seed.values())}

    comparisons = {}
    for arm in arms[:2]:
        rec = verdict["paired_comparisons"][f"{arm}-T3"]["global_val"]
        np.testing.assert_allclose(
            validation[arm]["mean_mae_ev"] - validation["T3"]["mean_mae_ev"],
            float(rec["mean_delta_ev"]),
            atol=1e-8,
        )
        comparisons[arm] = rec

    followup = read_json_data(data_dir, "predictions/qmof/amendment_031/exploratory_paired_followup.json")
    train_ce = followup["ce_development"]["train"]
    interval = train_ce["full_group_D"]
    b_seeds = followup["seeds"]
    ce_ids = [r["id"] for r in train_ce["materials"]]
    data = {qid: {"id": qid} for qid in ce_ids}
    for arm in ("B1", "B2"):
        for s in b_seeds:
            pmap = {
                r["qmof_id"]: r
                for r in read_csv_data(
                    data_dir, f"predictions/qmof/amendment_031/{arm}/f100/seed{s}/train_predictions.csv"
                )
            }
            for qid in ce_ids:
                row = pmap[qid]
                sample = data[qid]
                ref = float(row["target"])
                assert sample.setdefault("reference_ev", ref) == ref
                sample.setdefault(f"{arm}_by_seed_ev", {})[str(s)] = float(row["prediction"])
        for sample in data.values():
            sample[f"{arm}_mean_ev"] = mean(sample[f"{arm}_by_seed_ev"].values())

    fig = plt.figure(figsize=(7.0, 3.5))
    left = fig.add_axes([0.074, 0.235, 0.498, 0.565])
    right = fig.add_axes([0.676, 0.235, 0.306, 0.565])

    for ax_ref, letter, title in (
        (left, "a", "Feature-table comparison"),
        (right, "b", "Ce identity-code control"),
    ):
        pos = ax_ref.get_position()
        ax_ref.text(pos.x0 - 0.045, 0.932, letter, transform=fig.transFigure, weight="bold", size=10, va="center")
        fig.text(pos.x0, 0.932, title, weight="bold", size=9, va="center")

    x = np.arange(len(elements))
    for arm, offset in zip(arms, (-0.27, 0.0, 0.27)):
        rows = [metrics[arm][el] for el in elements]
        left.bar(
            x + offset,
            [r["mean_mae_ev"] for r in rows],
            width=0.235,
            color=colors[arm],
            alpha=0.86,
            zorder=2,
        )
        for j, s in enumerate(seeds):
            left.scatter(
                x + offset + (j - 1) * 0.063,
                [r["by_seed_ev"][str(s)] for r in rows],
                s=8,
                color=colors[arm],
                edgecolors="white",
                linewidths=0.35,
                alpha=0.90,
                zorder=4,
            )
    left.set(
        xlabel="Element in training structure",
        ylabel="Training MAE (eV)",
        xticks=x,
        xticklabels=elements,
        xlim=(-0.62, len(x) - 0.49),
        ylim=(0, 1.95),
        yticks=[0, 0.5, 1, 1.5],
    )
    fig.legend(
        [Patch(fc=colors[arm]) for arm in arms],
        ["T1  Original", "T2  QMOF", "T3  ESNet"],
        loc="center left",
        bbox_to_anchor=(0.073, 0.854),
        ncol=3,
        frameon=False,
        borderaxespad=0,
        handlelength=1,
        columnspacing=1.5,
        handletextpad=0.4,
    )

    x0 = 0.37
    left.text(
        x0, 0.970, "Global validation MAE (eV)", transform=left.transAxes, fontsize=7.5, fontweight="bold", va="top"
    )
    for j, arm in enumerate(arms):
        v = validation[arm]["mean_mae_ev"]
        left.text(
            x0 + j * 0.215, 0.868, f"{arm}  {v:.3f}", transform=left.transAxes, fontsize=7.1, color=colors[arm], va="top"
        )
    ci = left.inset_axes([x0 + 0.13, 0.52, 0.445, 0.23])
    ci.set_facecolor("none")
    ci.axvline(0, color="#4A5568", lw=0.65)
    for pos_y, arm in zip((1, 0), arms[:2]):
        rec = comparisons[arm]
        center = float(rec["mean_delta_ev"]) * 1000.0
        lo, hi = np.asarray(rec["combined_95_ev"], dtype=float) * 1000.0
        ci.errorbar(
            center, pos_y, xerr=[[center - lo], [hi - center]], color=colors[arm], fmt="o", ms=3, lw=0.9, capsize=2
        )
    ci.set(
        ylim=(-0.6, 1.6),
        xlim=(-11.5, 14),
        xticks=(-10, 0, 10),
        yticks=(1, 0),
        yticklabels=("T1 \u2212 T3", "T2 \u2212 T3"),
    )
    ci.tick_params(labelsize=7, axis="x", length=2, pad=1)
    ci.tick_params(labelsize=7, axis="y", length=0, pad=3)
    ci.set_xlabel("Paired \u0394MAE (meV)", fontsize=7, labelpad=1)
    ci.spines["left"].set_visible(False)
    max_abs = max(abs(float(c["mean_delta_ev"])) * 1000.0 for c in comparisons.values())
    left.text(
        x0,
        0.347,
        f"|\u0394| < {int(np.ceil(max_abs))} meV (95% CIs include 0)",
        transform=left.transAxes,
        fontsize=7.1,
        va="center",
    )

    pairs = list(data.values())
    refs = np.asarray([p["reference_ev"] for p in pairs], dtype=float)
    b1 = np.asarray([p["B1_mean_ev"] for p in pairs], dtype=float)
    b2 = np.asarray([p["B2_mean_ev"] for p in pairs], dtype=float)
    lo = min(0.0, float(b1.min()), float(b2.min())) - 0.18
    hi = max(float(refs.max()), float(b1.max()), float(b2.max())) + 0.22
    right.plot([lo, hi], [lo, hi], color=GRAY, linestyle="--", linewidth=0.8, zorder=1)
    right.vlines(refs, np.minimum(b1, b2), np.maximum(b1, b2), color=LIGHT, lw=0.75, zorder=2)
    right.scatter(refs, b1, s=14, facecolor=colors["T3"], edgecolors="white", linewidths=0.35, zorder=4)
    right.scatter(refs, b2, marker="D", s=15, facecolors="none", edgecolors=colors["T1"], linewidths=0.85, zorder=3)
    right.set(
        xlim=(lo, hi),
        ylim=(lo, hi),
        xticks=[0, 1, 2, 3],
        yticks=[0, 1, 2, 3],
        xlabel="Reference PBE band gap (eV)",
        ylabel="Predicted band gap (eV)",
    )
    fig.legend(
        [
            Line2D([], [], marker="o", ls="", ms=4, color=colors["T3"]),
            Line2D([], [], marker="D", ls="", ms=4, mfc="none", color=colors["T1"]),
        ],
        ["B1  Identity code", "B2  Null control"],
        loc="center left",
        bbox_to_anchor=(0.673, 0.854),
        ncol=2,
        frameon=False,
        borderaxespad=0,
        handlelength=0.8,
        handletextpad=0.35,
        columnspacing=0.9,
    )
    lo95, hi95 = interval["combined_95_ev"]
    fig.text(0.074, 0.052, "Bars show means across the three individual seeds (points).", fontsize=7)
    fig.text(0.676, 0.063, f"B2 \u2212 B1 MAE = {float(interval['mean_delta_ev']):.2f} eV", fontsize=7.5, fontweight="bold")
    fig.text(
        0.676,
        0.020,
        f"95% CI  {float(lo95):.2f}\u2013{float(hi95):.2f} eV   \u00b7   n = {int(interval['n_materials'])}",
        fontsize=7,
    )
    return save_and_verify_trio(fig, out_dir, "Figure_3")


# =============================================================================
# Figure 4 & Figure 4b: MP leaderboard biases & Ce(III)/Ce(IV) oxidation split
# =============================================================================


def _spread_by_gap(values: np.ndarray, width: float, step: float, neighbourhood: float) -> np.ndarray:
    x = np.zeros(len(values), dtype=float)
    slots = [0.0] + [s * k * step for k in range(1, int(width / step) + 1) for s in (-1, 1)]
    assigned: list[int] = []
    for i in np.argsort(values, kind="stable"):
        prior = [j for j in assigned if abs(values[j] - values[i]) < neighbourhood]
        best = min(slots, key=lambda p: (sum(abs(p - x[j]) < step * 0.95 for j in prior), abs(p)))
        x[i] = best
        assigned.append(i)
    return x


def _load_figure4_inputs(data_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    order = ["La", "Ce", "Sm", "Gd", "Th", "Np", "Ho", "Er"]
    el_rows = [
        r
        for r in read_csv_data(data_dir, "predictions/matbench_mp_gap/leaderboard_18models/elements.csv")
        if r["scope"] == "ionic_table6"
    ]
    sup_by_dir_el = {(r["directory"], r["element"]): r for r in el_rows}

    mp_rows: list[dict[str, Any]] = []
    for model, key in (("ALIGNN", "alignn"), ("CGCNN v2019", "cgcnnv2019")):
        orig_rows = {
            r["element"]: r
            for r in read_csv_data(
                data_dir, f"predictions/matbench_mp_gap/leaderboard_18models/matbench_{key}_element_mae.csv"
            )
            if r["layer"] == "iii"
        }
        for el in order:
            orig = orig_rows[el]
            sup = sup_by_dir_el[(f"matbench_v0.1_{key}", el)]
            bias = float(orig["signed_mean_pred_minus_label_ev"])
            assert math.isclose(bias, float(sup["bias"]), abs_tol=1e-6)
            mp_rows.append(
                {
                    "model": model,
                    "element": el,
                    "bias_eV": bias,
                    "CI95_lo_eV": float(sup["bias_lo"]),
                    "CI95_hi_eV": float(sup["bias_hi"]),
                    "n_materials": int(sup["n"]),
                }
            )

    # MP fold 0 single-metal-ion Ce(III)/Ce(IV) + La
    ce_ox_rows = read_csv_data(data_dir, "splits_and_manifests/oxidation_states/mp_ce_oxidation_states.csv")
    assert len(ce_ox_rows) == 260
    ce_fold0 = [r for r in ce_ox_rows if r.get("T1_pred", "").strip() != "" and r.get("T3_pred", "").strip() != ""]
    assert len(ce_fold0) == 63

    f0_test = {
        r["id"]: r
        for r in read_csv_data(data_dir, "predictions/matbench_mp_gap/fold0/paired_endpoint_predictions.csv")
        if r["split"] == "official_test"
    }
    f0_la = [r for r in f0_test.values() if r.get("ionic_element") == "La"]
    assert len(f0_la) == 75

    # Match ID column on ce_fold0
    id_key = "mp_id"
    if not {r["mp_id"] for r in ce_fold0}.issubset(set(f0_test)):
        for cand in ce_fold0[0].keys():
            if {r[cand] for r in ce_fold0}.issubset(set(f0_test)):
                id_key = cand
                break

    mp_combined: list[dict[str, Any]] = []
    for r in ce_fold0:
        mp_combined.append(
            {
                "id": str(r[id_key]),
                "group": r["assigned_state"],
                "label_eV": float(r["pbe_gap"]),
                "T1_eV": float(r["T1_pred"]),
                "T3_eV": float(r["T3_pred"]),
            }
        )
    for r in f0_la:
        mp_combined.append(
            {
                "id": str(r["id"]),
                "group": "La",
                "label_eV": float(r["target_ev"]),
                "T1_eV": mean(float(r[f"T1/seed{s}"]) for s in SEEDS_3),
                "T3_eV": mean(float(r[f"T3/seed{s}"]) for s in SEEDS_3),
            }
        )
    mp_combined.sort(key=lambda r: r["id"])

    # QMOF dev oxidation-state split (Ce: train_D + val_D; La: train_D)
    qmof_ox = {
        r["qmof_id"]: r
        for r in read_csv_data(data_dir, "splits_and_manifests/oxidation_states/table_a_ce_oxidation_split.csv")
    }
    qmof_members = [
        r
        for r in read_csv_data(data_dir, "splits_and_manifests/oxidation_states/qmof_materials.csv")
        if r["group"] != "La" or r["split"] == "train_D"
    ]
    preds_lookup: dict[tuple[str, int, str], dict[str, dict[str, str]]] = {}
    for arm in ("T1", "T3"):
        for s in SEEDS_3:
            for split, prefix in (("train_D", "train"), ("val_D", "val")):
                preds_lookup[(arm, s, split)] = {
                    r["qmof_id"]: r
                    for r in read_csv_data(
                        data_dir, f"predictions/qmof/amendment_030/{arm}/seed{s}/{prefix}_predictions.csv"
                    )
                }

    qmof_combined: list[dict[str, Any]] = []
    for r in qmof_members:
        qid = r["id"]
        sp = r["split"]
        if qid in qmof_ox:
            assert qmof_ox[qid]["formal_oxidation_state"] == r["group"]
        target_val = float(preds_lookup[("T1", 17, sp)][qid]["target"])
        t1_mean = mean(float(preds_lookup[("T1", s, sp)][qid]["prediction"]) for s in SEEDS_3)
        t3_mean = mean(float(preds_lookup[("T3", s, sp)][qid]["prediction"]) for s in SEEDS_3)
        qmof_combined.append(
            {
                "id": qid,
                "group": r["group"],
                "split": sp,
                "label_eV": target_val,
                "T1_eV": t1_mean,
                "T3_eV": t3_mean,
            }
        )
    qmof_combined.sort(key=lambda r: r["id"])
    return mp_rows, mp_combined, qmof_combined


def _plot_mp_leaderboard_bias(ax: plt.Axes, rows: list[dict[str, Any]]) -> None:
    order = ["La", "Ce", "Sm", "Gd", "Th", "Np", "Ho", "Er"]
    yloc = dict(zip(order, [7.45, 6.60, 5.35, 4.50, 3.25, 2.40, 1.15, 0.30]))
    bound = max(max(abs(r["CI95_lo_eV"]), abs(r["CI95_hi_eV"])) for r in rows) + 0.08
    ax.set(
        ylim=(-0.30, 8.05),
        xlim=(-bound, bound),
        xlabel="Mean signed error (prediction \u2212 reference, eV)",
    )
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_yticks(list(yloc.values()), list(yloc))
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)
    ax.axvline(0.0, lw=0.8, color="#4A5568")
    ax.axhline(0.5 * (yloc["Np"] + yloc["Ho"]), color=GRAY, lw=0.65, linestyle=(0, (3, 3)))
    dy = 0.145
    for r in rows:
        el = r["element"]
        alignn = r["model"] == "ALIGNN"
        tint = GRAY if el in ("Ho", "Er") else PLUM if el in ("Ce", "Gd", "Np") else NAVY
        bias = r["bias_eV"]
        ax.errorbar(
            bias,
            yloc[el] + (dy if alignn else -dy),
            xerr=[[bias - r["CI95_lo_eV"]], [r["CI95_hi_eV"] - bias]],
            color=tint,
            fmt="o" if alignn else "s",
            ms=3.8,
            mew=0.8,
            mfc=tint if alignn else "white",
            elinewidth=0.85,
            capsize=2.0,
        )
    ax.grid(axis="x")
    ax.set_axisbelow(True)


def _plot_valence_panel(
    ax: plt.Axes,
    records: list[dict[str, Any]],
    *,
    la_lane_label: str,
    right_header: str,
    header_fontsize: float = 7.2,
    lane_y_top: float = -0.058,
    lane_y_bot: float = -0.168,
    header_y: float = 1.048,
) -> None:
    groups = ["Ce(III)", "Ce(IV)", "La"]
    colors = [PLUM, SAGE, NAVY]
    pos = [0.00, 0.82, 1.64, 3.04, 4.08]
    x_div = 0.5 * (pos[2] + pos[3])

    ax.set(xlim=(-0.48, 4.78), ylim=(-0.28, 5.22), ylabel="Band gap (eV)")
    ax.set_yticks(np.arange(0, 6))
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.axvline(x_div, color=LIGHT, lw=0.75, linestyle=(0, (3, 3)))

    counts_by_group: dict[str, int] = {}
    for idx, (grp, col) in enumerate(zip(groups, colors)):
        g = [r for r in records if r["group"] == grp]
        values = np.asarray([r["label_eV"] for r in g], dtype=float)
        n_g = len(values)
        assert n_g > 0
        counts_by_group[grp] = n_g
        step = 0.030 if n_g > 60 else (0.045 if n_g > 20 else 0.076)
        xs = pos[idx] + _spread_by_gap(values, 0.25, step, 0.11)
        size = 6.5 if n_g > 60 else (8.5 if n_g > 20 else 11.0)
        ax.scatter(xs, values, s=size, color=col, alpha=0.62, linewidths=0, zorder=2)
        med = float(np.median(values))
        hw = 0.24
        ax.hlines(med, pos[idx] - hw, pos[idx] + hw, color="white", lw=2.7, zorder=4)
        ax.hlines(med, pos[idx] - hw, pos[idx] + hw, color=INK, lw=1.45, zorder=5)

    sub_ce3 = [r for r in records if r["group"] == "Ce(III)"]
    n_pred = len(sub_ce3)
    assert n_pred > 0
    for xpos, arm, col in zip(pos[3:], ("T1", "T3"), (PLUM, TEAL)):
        v = np.asarray([r[f"{arm}_eV"] for r in sub_ce3], dtype=float)
        step = 0.048 if n_pred > 20 else 0.076
        xs = xpos + _spread_by_gap(v, 0.23, step, 0.13)
        ax.vlines(xpos, float(np.min(v)), float(np.max(v)), color=col, lw=0.90, alpha=0.55, zorder=1)
        sz = 8.5 if n_pred > 20 else 11.0
        ax.scatter(xs, v, s=sz, color=col, marker="o", alpha=0.68, edgecolor="white", linewidth=0.25, zorder=3)
        med = float(np.median(v))
        hw = 0.24
        ax.hlines(med, xpos - hw, xpos + hw, color="white", lw=2.6, zorder=4)
        ax.hlines(med, xpos - hw, xpos + hw, color=INK, lw=1.38, zorder=5)

    ax.set_xticks([])
    top_labels = ["Ce(III)", "Ce(IV)", la_lane_label, "T1", "T3"]
    n_labels = [
        f"n = {counts_by_group['Ce(III)']}",
        f"n = {counts_by_group['Ce(IV)']}",
        f"n = {counts_by_group['La']}",
        f"n = {n_pred}",
        f"n = {n_pred}",
    ]
    for xpos, top_lbl, n_lbl in zip(pos, top_labels, n_labels):
        ax.text(
            xpos,
            lane_y_top,
            top_lbl,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=7.5,
            color=INK,
            clip_on=False,
        )
        ax.text(
            xpos,
            lane_y_bot,
            n_lbl,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=7.0,
            color=GRAY,
            clip_on=False,
        )

    ax.text(
        pos[1],
        header_y,
        "DFT reference",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=header_fontsize,
        color=INK,
        clip_on=False,
    )
    ax.text(
        0.5 * (pos[3] + pos[4]),
        header_y,
        right_header,
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=header_fontsize,
        color=INK,
        clip_on=False,
    )


def build_figure_4_and_4b(data_dir: Path, out_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    apply_manuscript_rcparams(legend_pt=7.5, salt="manuscript-v5")
    mp_rows, mp_f0, qmof_dev = _load_figure4_inputs(data_dir)

    # Composite Figure 4
    fig = plt.figure(figsize=(7.00, 4.98))
    ax_a = fig.add_axes([0.068, 0.104, 0.348, 0.722])
    ax_bi = fig.add_axes([0.496, 0.550, 0.484, 0.276])
    ax_bii = fig.add_axes([0.496, 0.104, 0.484, 0.276])

    y_title = 0.948
    for ax_ref, tag, title in (
        (ax_a, "a", "Materials Project leaderboard"),
        (ax_bi, "b", "Ce oxidation-state split and predictions"),
    ):
        x0 = ax_ref.get_position().x0
        fig.text(x0 - 0.044, y_title, tag, fontsize=10.0, fontweight="bold", va="baseline", color=INK)
        fig.text(x0, y_title, title, fontsize=9.0, fontweight="bold", va="baseline", color=INK)

    _plot_mp_leaderboard_bias(ax_a, mp_rows)
    handles = [
        Line2D([], [], marker="o", ms=4.0, color=INK, lw=0, label="ALIGNN"),
        Line2D([], [], marker="s", ms=4.0, color=INK, mfc="white", lw=0, label="CGCNN v2019"),
    ]
    ax_a.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(-0.030, 1.018),
        ncol=2,
        fontsize=7.5,
        handletextpad=0.30,
        columnspacing=1.05,
        borderaxespad=0,
    )

    ax_bi.text(
        0.0,
        1.168,
        "(i) Materials Project (fold 0 test, single-metal-ion)",
        transform=ax_bi.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color=INK,
        clip_on=False,
    )
    ax_bii.text(
        0.0,
        1.168,
        "(ii) QMOF (dev set)",
        transform=ax_bii.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color=INK,
        clip_on=False,
    )

    _plot_valence_panel(
        ax_bi,
        mp_f0,
        la_lane_label="La",
        right_header="Predicted on Ce(III)",
        lane_y_top=-0.058,
        lane_y_bot=-0.168,
        header_y=1.048,
    )
    _plot_valence_panel(
        ax_bii,
        qmof_dev,
        la_lane_label="La train",
        right_header="Predicted on Ce(III)",
        lane_y_top=-0.058,
        lane_y_bot=-0.168,
        header_y=1.048,
    )
    rec4 = save_and_verify_trio(fig, out_dir, "Figure_4")

    # Standalone Figure 4b
    fig4b = plt.figure(figsize=(7.00, 3.16))
    ax_i = fig4b.add_axes([0.064, 0.182, 0.428, 0.595])
    ax_ii = fig4b.add_axes([0.550, 0.182, 0.428, 0.595])
    for ax_ref, title in (
        (ax_i, "(i) Materials Project (fold 0 test, single-metal-ion)"),
        (ax_ii, "(ii) QMOF (dev set)"),
    ):
        fig4b.text(ax_ref.get_position().x0, 0.915, title, fontsize=8.3, fontweight="bold", va="baseline", color=INK)

    _plot_valence_panel(
        ax_i,
        mp_f0,
        la_lane_label="La",
        right_header="Predicted on Ce(III)",
        lane_y_top=-0.052,
        lane_y_bot=-0.148,
        header_y=1.045,
    )
    _plot_valence_panel(
        ax_ii,
        qmof_dev,
        la_lane_label="La train",
        right_header="Predicted on Ce(III)",
        lane_y_top=-0.052,
        lane_y_bot=-0.148,
        header_y=1.045,
    )
    rec4b = save_and_verify_trio(fig4b, out_dir, "Figure_4b")
    return rec4, rec4b


# =============================================================================
# Figure 5: Matbench mp_gap 18-model signed-bias heatmap (ALL-CAPS MEGNet!)
# =============================================================================


def build_figure_5(data_dir: Path, out_dir: Path) -> dict[str, Any]:
    apply_manuscript_rcparams(legend_pt=7.2, salt="manuscript-v5-fig5")
    t6_rows = read_csv_data(data_dir, "predictions/matbench_mp_gap/leaderboard_18models/table6_expanded.csv")
    sig_rows = {
        (r["directory"], r["model"]): r
        for r in read_csv_data(data_dir, "predictions/matbench_mp_gap/leaderboard_18models/signatures.csv")
        if r["scope"] == "ionic_table6"
    }
    if len(t6_rows) != 18:
        raise ValueError(f"Expected 18 complete submissions, got {len(t6_rows)}")

    elements = ["Ce", "La", "Gd", "Sm", "Np", "Th", "Ho", "Er"]
    group_map = {
        "colliding": "Degenerate-input GNNs",
        "graph_free": "Distinct-input GNNs",
        "composition": "Non-graph models",
        "structure_table": "Non-graph models",
        "uncertain": "Non-graph models",
        "constant": "Non-graph models",
    }
    group_specs = [
        ("Degenerate-input GNNs", PLUM),
        ("Distinct-input GNNs", TEAL),
        ("Non-graph models", GRAY),
    ]
    short_names = {
        "MegNet (kgcnn v2.1.0)": "MEGNet",
        "SchNet (kgcnn v2.1.0)": "SchNet",
        "DimeNet++ (kgcnn v2.1.0)": "DimeNet++",
        "Finder_v1.2 structure-based version": "FINDER (structure)",
        "Finder_v1.2 composition-only version": "FINDER (composition)",
        "MODNet (v0.1.10)": "MODNet v0.1.10",
        "MODNet (v0.1.12)": "MODNet v0.1.12",
    }

    models: list[dict[str, Any]] = []
    for row in t6_rows:
        srow = sig_rows[(row["directory"], row["model"])]
        cells = {}
        for el in elements:
            b, lo, hi = float(row[f"{el}_bias"]), float(row[f"{el}_bias_lo"]), float(row[f"{el}_bias_hi"])
            cells[el] = {"bias": b, "excludes_zero": bool(lo > 0.0 or hi < 0.0)}
        joint = all(
            cells[pos_el]["bias"] > 0.0 > cells[neg_el]["bias"]
            for pos_el, neg_el in zip(elements[:6:2], elements[1:6:2])
        )
        assert joint == (str(srow["all_three_sign"]).lower() == "true")
        disp = short_names.get(row["model"], row["model"])
        models.append(
            {
                "display_name": disp,
                "group": group_map[srow["group"]],
                "elements": cells,
                "all_three_sign": joint,
            }
        )

    size_inches = (4.50, 3.65)
    w_pt, h_pt = size_inches[0] * 72.0, size_inches[1] * 72.0
    fig = plt.figure(figsize=size_inches)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, w_pt)
    ax.set_ylim(h_pt, 0.0)
    ax.axis("off")

    def draw_text(x: float, y: float, text: str, size: float = 7.5, **kwargs):
        return ax.text(x, y, text, fontsize=size, va="center", **kwargs)

    def draw_block(x: float, y: float, w: float, h: float, color):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=color, linewidth=0.0))

    draw_text(10.0, 13.0, "Matbench signed bias", size=9.0, fontweight="bold", color=INK)
    centers = [136.0 + i * 17.4 + (i // 2) * 3.6 for i in range(8)]
    joint_x, header_y = 299.0, 31.0
    for x_pos, el in zip(centers, elements):
        draw_text(x_pos, header_y, el, size=7.5, ha="center", fontweight="bold", color=INK)
    draw_text(joint_x, header_y, "Joint", size=7.5, ha="center", fontweight="bold", color=INK)

    bound = int(math.ceil(max(abs(c["bias"]) for m in models for c in m["elements"].values())))
    cmap = LinearSegmentedColormap.from_list("signed_bias", [NAVY, "#F7F9FB", PLUM], N=256)
    norm = Normalize(-bound, bound)

    y = header_y
    for idx, (group_name, group_color) in enumerate(group_specs):
        members = [m for m in models if m["group"] == group_name]
        n_hit = sum(1 for m in members if m["all_three_sign"])
        draw_text(10.0, y, f"{group_name} ({n_hit}/{len(members)})", size=7.5, fontweight="bold", color=group_color)
        y += 10.0
        for m in members:
            draw_text(15.0, y, m["display_name"], size=7.2, color=INK)
            for x_pos, el in zip(centers, elements):
                cell = m["elements"][el]
                draw_block(x_pos - 8.1, y - 4.0, 16.2, 8.0, cmap(norm(cell["bias"])))
                if cell["excludes_zero"]:
                    dot_color = "white" if abs(cell["bias"]) > 0.65 * bound else INK
                    ax.plot(x_pos, y, marker="o", ms=2.3, color=dot_color, mew=0.0, ls="none")
            if m["all_three_sign"]:
                ax.plot(joint_x, y, marker="D", ms=3.9, color=PLUM, mew=0.0, ls="none")
            else:
                ax.plot(joint_x, y, marker="_", ms=4.2, color=LIGHT, mew=0.85, ls="none")
            y += 9.2
        if idx < len(group_specs) - 1:
            y += 2.8

    cbar_y = 240.0
    draw_text(10.0, cbar_y, "Bias (eV)", size=7.2, color=INK)
    cbar_x0, cbar_w, n_steps = 48.0, 90.0, 120
    step_w = cbar_w / n_steps
    for i in range(n_steps):
        draw_block(cbar_x0 + i * step_w, cbar_y - 3.2, step_w + 0.15, 6.4, cmap(i / (n_steps - 1)))
    for tick_x, tick_label in (
        (cbar_x0, f"\u2212{bound}"),
        (cbar_x0 + cbar_w / 2.0, "0"),
        (cbar_x0 + cbar_w, f"+{bound}"),
    ):
        draw_text(tick_x, 251.2, tick_label, size=7.2, ha="center", color=INK)

    ax.plot(168.0, 239.6, marker="o", ms=2.4, color=INK, mew=0.0, ls="none")
    draw_text(175.0, 239.6, "95% CI excludes zero", size=7.2, color=INK)
    ax.plot(168.0, 251.2, marker="D", ms=3.5, color=PLUM, mew=0.0, ls="none")
    draw_text(175.0, 251.2, "All three sign pairs match", size=7.2, color=INK)

    rec = save_and_verify_trio(fig, out_dir, "Figure_5")

    # Explicit verification that Figure 5 SVG displays ALL-CAPS 'MEGNet' and zero stale 'MegNet'
    svg_text = (out_dir / "svg_vector" / "Figure_5.svg").read_text(encoding="utf-8")
    if "MEGNet" not in svg_text or "MegNet" in svg_text:
        raise AssertionError("Figure_5 capitalization check failed: expected all-caps 'MEGNet' and zero 'MegNet'")
    rec["megnet_all_caps_verified"] = True
    return rec


# =============================================================================
# SI Figure S1: Cross-database diagnostic scorecard
# =============================================================================


def build_figure_s1(data_dir: Path, out_dir: Path) -> dict[str, Any]:
    apply_manuscript_rcparams(legend_pt=7.2, salt="manuscript-v5-fig-s-scorecard")
    ext_rows = [
        r
        for r in read_csv_data(
            data_dir, "metadata_and_features/external_divergence_3layer/prediction_vs_actual_by_layer.csv"
        )
        if str(r.get("included_in_hit_rate", "")).lower() == "true"
    ]
    ext_names = {
        "matbench_mp_gap": "Matbench",
        "jarvis_opt": "OptB88vdW",
        "jarvis_mbj": "TBmBJ",
        "oqmd": "OQMD",
    }
    external: dict[str, list[bool]] = {}
    for did, name in ext_names.items():
        sub = [r for r in ext_rows if r["dataset_id"] == did]
        external[name] = [r["match_status"] == "吻合" for r in sub]

    t6_rows = read_csv_data(data_dir, "predictions/matbench_mp_gap/leaderboard_18models/table6_expanded.csv")
    signs: list[bool] = []
    for row in t6_rows:
        if row["model"] in ("CGCNN v2019", "ALIGNN"):
            for el, exp_sgn in zip(("Ce", "La", "Gd", "Sm"), (1, -1, 1, -1)):
                signs.append(float(row[f"{el}_bias"]) * exp_sgn > 0.0)
    assert len(signs) == 8

    fold0 = read_json_data(data_dir, "predictions/matbench_mp_gap/fold0/assessment.json")
    fold = [bool(rec["passed"]) for rec in fold0["ionic_train"].values()]

    qm = read_json_data(data_dir, "predictions/qmof/amendment_030/amendment030_verdicts.json")
    element = [
        bool(rec["status"] == "满足")
        for arm_data in qm["arms"].values()
        for rec in arm_data["element_verdicts"].values()
        if rec["status"] in ("满足", "未满足")
    ]
    for comp in qm["paired_comparisons"].values():
        element.append(bool(comp["Ce_train"]["satisfied"]))

    first = read_json_data(data_dir, "predictions/qmof/amendment_031/completion_receipt.json")["run031"]
    controls = [
        bool(val["passed"] if "passed" in val else val["satisfied"])
        for key, val in first["first12"].items()
        if key.startswith(("A1_", "A2_", "A3_"))
    ]
    tiers = [v["passed"] for v in first["learning_curve"].values()]

    jar_assess = read_json_data(data_dir, "predictions/jarvis_dft/assessment.json")
    jar = [None for rec in jar_assess["primary"].values() if rec["decision"] != "不预测"]

    status_colors = {
        "Confirmed": TEAL,
        "Observed": NAVY,
        "Not confirmed": GRAY,
        "Not decidable": MIST,
    }

    def tally(label: str, endpoints: list[bool | None], exploratory: bool = False) -> dict[str, Any]:
        counts: Counter[str] = Counter()
        pos = "Observed" if exploratory else "Confirmed"
        for passed in endpoints:
            st = "Not decidable" if passed is None else (pos if passed else "Not confirmed")
            counts[st] += 1
        return {
            "label": label,
            "counts": dict(counts),
            "numerator": int(counts[pos]),
            "denominator": int(sum(counts.values())),
        }

    rows = [
        tally("External label splits", [x for v in external.values() for x in v], exploratory=True),
        tally("MP bias signs", signs, exploratory=True),
        tally("MP fold 0 training", fold, exploratory=True),
        tally("QMOF element criteria", element, exploratory=False),
        tally("QMOF identity controls", controls, exploratory=False),
        tally("QMOF learning tiers", tiers, exploratory=False),
        tally("JARVIS test fold", jar, exploratory=False),
    ]
    expected = [(26, 26), (8, 8), (4, 5), (14, 17), (3, 3), (3, 4), (0, 4)]
    if [(r["numerator"], r["denominator"]) for r in rows] != expected:
        raise AssertionError(f"Figure S1 scorecard tallies mismatch: {rows}")

    size_inches = (3.33, 3.55)
    w_pt, h_pt = size_inches[0] * 72.0, size_inches[1] * 72.0
    fig = plt.figure(figsize=size_inches)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, w_pt)
    ax.set_ylim(h_pt, 0.0)
    ax.axis("off")

    def draw_text(x: float, y: float, text: str, size: float = 7.5, **kwargs):
        return ax.text(x, y, text, fontsize=size, va="center", **kwargs)

    def draw_status_block(x: float, y: float, width: float, status: str) -> None:
        ax.add_patch(Rectangle((x, y - 3.0), width, 6.0, facecolor=status_colors[status], linewidth=0.0))
        if status == "Not decidable":
            span, step, pos = 3.4, 5.0, x + 1.0
            while pos + span <= x + width - 0.6:
                ax.plot([pos, pos + span], [y + 2.8, y - 2.8], lw=0.6, color=GRAY, solid_capstyle="butt")
                pos += step

    draw_text(10.0, 13.5, "Diagnostic outcomes", size=9.0, fontweight="bold", color=INK)
    draw_text(10.0, 31.5, "Exploratory", size=8.0, fontweight="bold", color=INK)
    draw_text(10.0, 125.0, "Pre-registered", size=8.0, fontweight="bold", color=INK)

    yslots = [47.0, 88.5, 104.0, 141.5, 157.0, 172.5, 188.0]
    bar_x0, bar_total_w, frac_x = 104.0, 84.0, 229.5

    for y, row in zip(yslots, rows):
        draw_text(10.0, y, row["label"], size=7.5, color=INK)
        cursor = bar_x0
        for st in status_colors:
            cnt = row["counts"].get(st, 0)
            if not cnt:
                continue
            seg_w = bar_total_w * cnt / row["denominator"]
            draw_status_block(cursor, y, seg_w, st)
            cursor += seg_w
        draw_text(frac_x, y, f"{row['numerator']}/{row['denominator']}", size=7.5, ha="right", color=INK)

    draw_text(
        15.0,
        61.0,
        f"Matbench {len(external['Matbench'])}  \u00b7  OQMD {len(external['OQMD'])}",
        size=7.2,
        color=INK,
    )
    draw_text(
        15.0,
        72.5,
        f"JARVIS  OptB88vdW {len(external['OptB88vdW'])}  \u00b7  TBmBJ {len(external['TBmBJ'])}",
        size=7.2,
        color=INK,
    )
    draw_text(10.0, 202.5, "0 of 4 JARVIS endpoints decidable", size=7.2, color=INK)

    for lx, ly, st in (
        (10.0, 225.5, "Observed"),
        (118.0, 225.5, "Confirmed"),
        (10.0, 240.5, "Not confirmed"),
        (118.0, 240.5, "Not decidable"),
    ):
        draw_status_block(lx, ly, 10.5, st)
        draw_text(lx + 14.5, ly, st, size=7.2, color=INK)

    return save_and_verify_trio(fig, out_dir, "Figure_S1_diagnostic_scorecard")


# =============================================================================
# TOC Graphic: Native vector ACS JCIM 3.25 x 1.75 in artwork
# =============================================================================


def build_toc_graphic(out_dir: Path) -> dict[str, Any]:
    apply_manuscript_rcparams(legend_pt=7.0, salt="manuscript-v5-pack")
    fig = plt.figure(figsize=(3.25, 1.75))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], xlim=(0.0, 325.0), ylim=(0.0, 175.0))
    ax.set_axis_off()

    card_bg, card_ec, banner_bg = "#F6F9FB", "#D3DCE4", "#F3F6FA"
    la_bg, ce_bg, slate, axis_gray = "#ECF2F8", "#F8ECF1", "#4A5A6A", "#8C9AA8"
    bar_dark, bar_light, node_blue = "#364656", "#D4DEE7", "#58708A"

    def rbox(x, y, w, h, fc, ec, lw=0.85, r=4.2, zorder=2):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={r}",
                facecolor=fc,
                edgecolor=ec,
                linewidth=lw,
                zorder=zorder,
            )
        )

    ax.text(67.0, 163.5, "Degenerate Atomic Input", ha="center", va="center", fontsize=7.4, fontweight="bold", color=INK)
    ax.text(
        233.5,
        163.5,
        "Split f-Electron DFT Conventions",
        ha="center",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color=INK,
    )

    rbox(6.0, 31.0, 122.0, 122.5, card_bg, card_ec, lw=0.75, r=5.0, zorder=1)
    rbox(13.0, 114.5, 28.0, 24.0, la_bg, NAVY, lw=1.00, r=4.2, zorder=3)
    ax.text(27.0, 126.5, "La", ha="center", va="center", fontsize=8.8, fontweight="bold", color=NAVY, zorder=4)
    ax.text(
        27.0,
        92.2,
        "same\ninput",
        ha="center",
        va="center",
        fontsize=5.7,
        fontweight="semibold",
        color=slate,
        linespacing=1.08,
        zorder=4,
    )
    rbox(13.0, 46.5, 28.0, 24.0, ce_bg, PLUM, lw=1.00, r=4.2, zorder=3)
    ax.text(27.0, 58.5, "Ce", ha="center", va="center", fontsize=8.8, fontweight="bold", color=PLUM, zorder=4)

    for (y_start, y_end, rad, col) in (
        (123.5, 108.5, -0.20, NAVY),
        (61.5, 76.5, 0.20, PLUM),
    ):
        ax.add_patch(
            FancyArrowPatch(
                (42.8, y_start),
                (56.8, y_end),
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>,head_length=3.1,head_width=2.0",
                color=col,
                lw=1.15,
                shrinkA=0,
                shrinkB=0,
                zorder=4,
            )
        )

    rbox(58.5, 46.5, 63.0, 92.0, "white", SAGE, lw=0.95, r=4.5, zorder=3)
    ax.text(90.0, 127.0, "Identical 92D", ha="center", va="center", fontsize=6.7, fontweight="bold", color=INK, zorder=4)

    pattern = [1, 0, 1, 1, 1, 0, 0, 1, 0]
    cell_w, cell_h, gap = 4.1, 8.8, 1.0
    total_bw = len(pattern) * cell_w + (len(pattern) - 1) * gap
    bx0, by0 = 90.0 - total_bw / 2.0, 109.2
    for idx, bit in enumerate(pattern):
        ax.add_patch(
            Rectangle(
                (bx0 + idx * (cell_w + gap), by0),
                cell_w,
                cell_h,
                facecolor=bar_dark if bit else bar_light,
                edgecolor="#7A8B9C",
                linewidth=0.45,
                zorder=4,
            )
        )

    nodes = {
        "top": (90.0, 97.2),
        "left": (76.2, 86.2),
        "right": (103.8, 86.2),
        "bl": (81.6, 73.8),
        "br": (98.4, 73.8),
    }
    for u, v in (
        ("top", "left"),
        ("top", "right"),
        ("left", "bl"),
        ("right", "br"),
        ("bl", "br"),
        ("top", "bl"),
        ("top", "br"),
        ("left", "right"),
    ):
        ax.plot([nodes[u][0], nodes[v][0]], [nodes[u][1], nodes[v][1]], color=SAGE, lw=0.85, zorder=4)
    for k, (nx, ny) in nodes.items():
        ax.add_patch(
            Circle(
                (nx, ny),
                radius=3.10 if k == "top" else 2.80,
                facecolor=TEAL if k == "top" else node_blue,
                edgecolor="white",
                linewidth=0.55,
                zorder=5,
            )
        )
    ax.text(90.0, 57.5, "Crystal GNN", ha="center", va="center", fontsize=6.3, fontweight="semibold", color=slate, zorder=4)

    y_mid = 92.25
    ax.add_patch(
        FancyArrowPatch(
            (130.0, y_mid),
            (146.2, y_mid),
            arrowstyle="-|>,head_length=4.0,head_width=2.5",
            color=INK,
            lw=1.40,
            shrinkA=0,
            shrinkB=0,
            zorder=5,
        )
    )

    rbox(148.0, 31.0, 171.0, 122.5, card_bg, card_ec, lw=0.75, r=5.0, zorder=1)
    x_ruler, y_0, y_3 = 161.5, 48.0, 136.5
    y_la = y_0 + (2.9 / 3.0) * (y_3 - y_0)
    y_ce = y_0 + (0.1 / 3.0) * (y_3 - y_0)
    y_sh = y_mid

    ax.plot([x_ruler, x_ruler], [y_0, y_3], color=axis_gray, lw=1.15, zorder=3)
    for yt in (y_0, y_3):
        ax.plot([x_ruler - 3.0, x_ruler + 3.0], [yt, yt], color=axis_gray, lw=1.05, zorder=3)
    ax.text(x_ruler, y_3 + 7.2, "3 eV", ha="center", va="center", fontsize=6.1, fontweight="semibold", color=slate, zorder=4)
    ax.text(x_ruler, y_0 - 7.5, "0 eV", ha="center", va="center", fontsize=6.1, fontweight="semibold", color=slate, zorder=4)

    x_col, x_box, box_w = 175.0, 217.5, 94.0
    ax.plot([x_ruler, x_box], [y_la, y_la], color=NAVY, lw=1.20, zorder=3)
    ax.plot([x_ruler, x_box], [y_sh, y_sh], color=INK, lw=1.15, ls=(0, (4.2, 2.8)), zorder=3)
    ax.plot([x_ruler, x_box], [y_ce, y_ce], color=PLUM, lw=1.20, zorder=3)

    ax.add_patch(Circle((x_col, y_la), radius=3.25, facecolor=NAVY, edgecolor="none", zorder=5))
    ax.add_patch(Circle((x_col, y_ce), radius=3.25, facecolor=PLUM, edgecolor="none", zorder=5))
    dm = 4.7
    ax.add_patch(
        Polygon(
            [(x_col, y_sh + dm), (x_col + dm, y_sh), (x_col, y_sh - dm), (x_col - dm, y_sh)],
            facecolor=INK,
            edgecolor="none",
            zorder=5,
        )
    )

    ax.add_patch(
        FancyArrowPatch(
            (x_col, y_la - 3.6),
            (x_col, y_sh + dm + 1.0),
            arrowstyle="-|>,head_length=3.8,head_width=2.4",
            color=NAVY,
            lw=1.45,
            shrinkA=0,
            shrinkB=0,
            zorder=4,
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (x_col, y_ce + 3.6),
            (x_col, y_sh - dm - 1.0),
            arrowstyle="-|>,head_length=3.8,head_width=2.4",
            color=PLUM,
            lw=1.45,
            shrinkA=0,
            shrinkB=0,
            zorder=4,
        )
    )
    ax.text(196.2, (y_la + y_sh) / 2.0, "\u2212bias", ha="center", va="center", fontsize=6.5, fontweight="bold", color=NAVY, zorder=4)
    ax.text(
        196.2,
        (y_ce + y_sh) / 2.0,
        "+bias\n(>1 eV)",
        ha="center",
        va="center",
        fontsize=6.4,
        fontweight="bold",
        color=PLUM,
        linespacing=1.12,
        zorder=4,
    )

    box_h, sh_h = 26.5, 21.6
    rbox(x_box, y_la - box_h / 2.0, box_w, box_h, la_bg, NAVY, lw=0.95, r=4.0, zorder=4)
    ax.text(x_box + box_w / 2.0, y_la + 4.8, "La DFT: 2.9 eV", ha="center", va="center", fontsize=6.7, fontweight="bold", color=NAVY, zorder=5)
    ax.text(x_box + box_w / 2.0, y_la - 5.4, "Empty / frozen 4f", ha="center", va="center", fontsize=6.0, color=slate, zorder=5)

    rbox(x_box, y_sh - sh_h / 2.0, box_w, sh_h, "white", INK, lw=0.95, r=4.0, zorder=4)
    ax.text(x_box + box_w / 2.0, y_sh, "Shared GNN output", ha="center", va="center", fontsize=6.7, fontweight="bold", color=INK, zorder=5)

    rbox(x_box, y_ce - box_h / 2.0, box_w, box_h, ce_bg, PLUM, lw=0.95, r=4.0, zorder=4)
    ax.text(x_box + box_w / 2.0, y_ce + 4.8, "Ce DFT: 0.1 eV", ha="center", va="center", fontsize=6.7, fontweight="bold", color=PLUM, zorder=5)
    ax.text(x_box + box_w / 2.0, y_ce - 5.4, "Valence 4f (PBE)", ha="center", va="center", fontsize=6.0, color=slate, zorder=5)

    rbox(6.0, 5.5, 313.0, 18.5, banner_bg, card_ec, lw=0.75, r=4.2, zorder=2)
    ax.text(
        162.5,
        14.75,
        ">1 eV element band-gap error  \u00b7  Hidden by global MAE (<4 meV shift)",
        ha="center",
        va="center",
        fontsize=6.3,
        fontweight="bold",
        color=PLUM,
        zorder=3,
    )
    return save_and_verify_trio(fig, out_dir, "TOC_graphic")


def reproduce_all_figures(data_dir: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = [
        build_figure_1(data_dir, out_dir),
        build_figure_2(data_dir, out_dir),
        build_figure_3(data_dir, out_dir),
    ]
    rec4, rec4b = build_figure_4_and_4b(data_dir, out_dir)
    records.extend(
        [
            rec4,
            rec4b,
            build_figure_5(data_dir, out_dir),
            build_figure_s1(data_dir, out_dir),
            build_toc_graphic(out_dir),
        ]
    )

    sha_lines: list[str] = []
    for rec in records:
        for rel_file, finfo in sorted(rec["files"].items()):
            sha_lines.append(f"{finfo['sha256']}  {rel_file}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    manifest = {
        "schema": "cgc_jcim_reproduced_figures_manifest_v1",
        "font_family": FONT,
        "dpi": 600,
        "pdf_fonttype": 42,
        "svg_fonttype": "none",
        "qmof_test_d_payloads_read": 0,
        "figures_count": len(records),
        "figures": {r["figure"]: r for r in records},
    }
    (out_dir / "figures_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce Main Figures 1-5, Figure 4b, SI Figure S1, and TOC graphic from Zenodo data."
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Path to extracted zenodo_archive_v1 directory (defaults to ZENODO_DATA_DIR env var).",
    )
    parser.add_argument(
        "--out-dir",
        default=str(HERE / "output" / "figures"),
        help="Output directory for generated png_600dpi/, pdf_vector/, and svg_vector/ figures.",
    )
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    out_dir = Path(args.out_dir).resolve()
    manifest = reproduce_all_figures(data_dir, out_dir)
    print(f"FIGURE REPRODUCTION: PASS ({manifest['figures_count']} figures rendered in PNG/PDF/SVG)")
    for fname, rec in manifest["figures"].items():
        print(f"  [OK] {fname:<32} | {rec['pixels_600dpi'][0]}x{rec['pixels_600dpi'][1]} px @ 600 DPI")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
