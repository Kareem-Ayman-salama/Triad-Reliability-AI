"""Generate publication-quality 300 DPI PNG + SVG figures for Phase 9.7 (fixing A-06 omissions!)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RES97 = PROJECT_ROOT / "results" / "phase_09_7"
RES96 = PROJECT_ROOT / "results" / "phase_09_6"
RES95 = PROJECT_ROOT / "results" / "phase_09_5"
FIG_DIR = PROJECT_ROOT / "figures" / "phase_09_7"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def fig01_8way_matched_roi_ablation() -> None:
    ab = pd.read_csv(RES97 / "matched_8way_roi_ablation.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.8))
    labels = [m.replace("_4464", "").replace("_8928", "").replace("_", "\n") for m in ab["model_id"]]
    x = np.arange(len(ab))
    colors = ["#7f8c8d", "#3498db", "#16a085", "#2980b9", "#1abc9c", "#2471a3", "#117864", "#d35400"]

    for ax, col, title, yl in [
        (axes[0], "bacc_cal", "A. Balanced Accuracy (Matched Frozen CV)", "BAcc (Higher Better)"),
        (axes[1], "auroc_cal", "B. Macro-AUROC (R01-Calibrated)", "Macro-AUROC (Higher Better)"),
        (axes[2], "nll_cal", "C. Negative Log-Likelihood (R01-Calibrated)", "NLL (Lower Better)"),
    ]:
        ax.bar(x, ab[col], color=colors, alpha=0.90)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.5)
        ax.set_title(title)
        ax.set_ylabel(yl)
        for xi, v in zip(x, ab[col]):
            ax.text(xi, v + (0.01 if col != "nll_cal" else 0.015), f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
        if col == "bacc_cal":
            ax.axhline(0.5402, color="#8e44ad", linestyle="--", linewidth=1.0, label="Header Geom (0.540)")
            ax.set_ylim(0.40, 0.72)
            ax.legend(fontsize=7.2, loc="upper left")
        elif col == "auroc_cal":
            ax.set_ylim(0.60, 0.88)
        else:
            ax.set_ylim(0.65, 1.05)

    fig.tight_layout()
    _save(fig, "fig01_matched_8way_roi_ablation")


def fig02_calibration_corrected_all_candidates() -> None:
    """Fixes Phase 9.5 A-06 omission: includes C04_STD, C05b, C02_GAP_STD, B05, P01, CL_Ridge!"""
    ab = pd.read_csv(RES97 / "matched_8way_roi_ablation.csv")
    cal95 = pd.read_csv(RES97 / "calibration_results_corrected_v2.csv")
    rows = []
    for mid, lbl in [
        ("B05", "B05\n(C01 MLP)"),
        ("P01", "P01\n(C01 Adapter)"),
        ("CL_Ridge_Classifier__paired_4464", "CL_Ridge\n(C01)"),
        ("C05b_ROI_GAP_STD_8928__Fixed_L2_LogReg", "C05b\n(P9.5 SKF)"),
    ]:
        r = cal95[(cal95["model_id"] == mid) & (cal95["calibration_state"] == "calibrated_R01")].iloc[0]
        rows.append({"label": lbl, "nll": r["nll"], "ece": r["ece_15"], "auroc": r["macro_auroc"]})
    for mid, lbl in [
        ("A1_256mm_Mid_GAP_4464", "A1: C01\n(Matched)"),
        ("A5_160mm_MotionROI_STD_4464", "A5: C04_STD\n(Matched)"),
        ("A7_160mm_MotionROI_GAP_STD_8928", "A7: C05b\n(Matched)"),
        ("A8_96_256mm_Mid_GAP_STD_8928", "A8: C02_96\n(Matched)"),
    ]:
        r = ab[ab["model_id"] == mid].iloc[0]
        rows.append({"label": lbl, "nll": r["nll_cal"], "ece": r["ece_15_cal"], "auroc": r["auroc_cal"]})

    df = pd.DataFrame(rows)
    x = np.arange(len(df))
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    axes[0].bar(x, df["nll"], color="#2980b9", alpha=0.90)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["label"], fontsize=7.6)
    axes[0].set_ylabel("R01-Calibrated NLL (Lower Better)")
    axes[0].set_title("A. Calibrated Log-Loss (Includes All Locked Candidates)")
    for xi, v in zip(x, df["nll"]):
        axes[0].text(xi, v + 0.015, f"{v:.3f}", ha="center", fontsize=7.4, fontweight="bold")
    axes[0].set_ylim(0.65, 1.08)

    axes[1].bar(x, df["ece"], color="#16a085", alpha=0.90)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df["label"], fontsize=7.6)
    axes[1].set_ylabel("R01-Calibrated ECE-15 (Lower Better)")
    axes[1].set_title("B. Calibrated ECE-15 (Fixes Phase 9.5 fig04 Omission)")
    for xi, v in zip(x, df["ece"]):
        axes[1].text(xi, v + 0.004, f"{v:.3f}", ha="center", fontsize=7.4, fontweight="bold")
    axes[1].set_ylim(0.0, 0.16)

    fig.tight_layout()
    _save(fig, "fig02_calibration_corrected_all_candidates")


def fig03_geometry_and_matched_perm_excess() -> None:
    geom = pd.read_csv(RES97 / "geometry_and_padding_sensitivity.csv")
    gp = geom[geom["target"].str.startswith("pathology") | geom["target"].str.startswith("clinical") | geom["target"].str.startswith("vendor")].copy()
    perm = pd.read_csv(RES96 / "audit_matched_c_permutations.csv")
    p1000 = perm[perm["alpha_ridge"] == 1000.0].copy()

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7), gridspec_kw={"width_ratios": [1.05, 1.15]})
    yp = np.arange(len(gp))[::-1]
    axes[0].barh(yp, gp["balanced_accuracy"], color="#8e44ad", alpha=0.86, height=0.62)
    axes[0].axvline(1 / 3, color="#333333", linestyle="--", linewidth=0.9, label="3-class chance (0.333)")
    axes[0].set_yticks(yp)
    axes[0].set_yticklabels(gp["target"].str.replace("_", " "), fontsize=8.0)
    axes[0].set_xlim(0.0, 1.02)
    axes[0].set_xlabel("Header-Only Balanced Accuracy (Zero Pixels)")
    axes[0].set_title("A. Acquisition Geometry Shortcuts (Header Only)")
    for y_i, v in zip(yp, gp["balanced_accuracy"]):
        axes[0].text(v + 0.015, y_i, f"{v:.3f}", va="center", fontsize=7.8, fontweight="bold")
    axes[0].legend(fontsize=7.6, loc="lower right")

    xr = np.arange(len(p1000))
    w = 0.27
    axes[1].bar(xr - w, p1000["unrest_null_mean"], width=w, color="#95a5a6", label="Unrestricted Null")
    axes[1].bar(xr, p1000["within_null_mean"], width=w, color="#e67e22", label="Within-Center Null (Site Shortcut)")
    axes[1].bar(xr + w, p1000["obs_bacc"], width=w, color="#16a085", label="Observed BAcc (α=1000)")
    axes[1].set_xticks(xr)
    axes[1].set_xticklabels([r.replace("_4464", "").replace("_8928", "").replace("_", "\n") for r in p1000["representation"]], fontsize=7.3)
    axes[1].set_ylim(0.25, 0.72)
    axes[1].set_ylabel("Balanced Accuracy")
    axes[1].set_title("B. Matched-α (1000) Descriptive Permutation Excess (1,000×)")
    axes[1].legend(fontsize=7.6, loc="upper left")

    fig.tight_layout()
    _save(fig, "fig03_geometry_and_matched_perm_excess")


def main() -> None:
    fig01_8way_matched_roi_ablation()
    fig02_calibration_corrected_all_candidates()
    fig03_geometry_and_matched_perm_excess()
    print(f"[P9.7 Figures] Saved 3 PNG+SVG pairs to {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
