"""Step 9 — Generate All 12 Publication-Quality Phase 10 Figures (300 DPI PNG + Vector SVG)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.calibration import compute_reliability_bins
from src.phase9_5.reliability import compute_predictive_entropy

RES10 = ROOT / "results" / "phase_10"
PRED_ROOT = ROOT / "data" / "processed" / "phase10_v3_1_predictions"
FIG10 = ROOT / "figures" / "phase_10"
FIG10.mkdir(parents=True, exist_ok=True)

# Accessible Okabe-Ito palette + clean publication typography
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "savefig.bbox": "tight",
})

SHORT_NAMES = {
    "C01_GAP_4464__FrozenCV_L2_LogReg": "C01 (256mm GAP)",
    "CL_Ridge_C01_4464": "CL_Ridge (C01)",
    "B05_Phase8_12ckpts": "B05 MLP (C01)",
    "P01_Phase9_12ckpts": "P01 Adapter (C01)",
    "A2_160mm_Mid_GAP_4464__FrozenCV_L2_LogReg": "A2 (Mid160 GAP)",
    "A4_160mm_Mid_STD_4464__FrozenCV_L2_LogReg": "A4 (Mid160 STD)",
    "A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg": "A6 (Mid160 GAP+STD)",
    "C04_ROI_STD_4464__FrozenCV_L2_LogReg": "C04 (Motion STD)",
    "C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg": "C05b (Motion GAP+STD)",
    "C02_96_GAP_STD_8928__FrozenCV_L2_LogReg": "C02 (96³ GAP+STD)",
    "Header_Geometry_Only__FrozenCV_L2_LogReg": "Header Geometry (5f)",
    "Metadata_Only_M05": "Metadata Only (M05)",
}

COLORS = {
    "DEV": "#555555",
    "TEST_SEEN": "#0072B2",
    "TEST_UNSEEN_VENDOR": "#D55E00",
    "EXT_ACDC_CORE": "#009E73",
    "OOD": "#CC79A7",
}
LABEL_MAP = {"NOR": 0, "DCM": 1, "HCM": 2}


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG10 / f"{stem}.png", dpi=300)
    fig.savefig(FIG10 / f"{stem}.svg")
    plt.close(fig)


def main() -> None:
    mf = pd.read_csv(ROOT / "FINAL_COHORT_MANIFEST.csv", keep_default_na=False)
    inc = mf[(mf["record_level"] == "INDIVIDUAL_PUBLIC_PID") & (mf["inclusion_status"] == "INCLUDED")].copy()
    ext = pd.read_csv(RES10 / "external_classification_results.csv")
    ext_cal = ext[ext["calibration_state"] == "calibrated_R01"].copy()
    cal = pd.read_csv(RES10 / "calibration_results.csv")
    comp = pd.read_csv(RES10 / "model_comparison.csv")
    vend = pd.read_csv(RES10 / "vendor_generalization.csv")
    sel = pd.read_csv(RES10 / "selective_prediction.csv")
    ood = pd.read_csv(RES10 / "ood_results.csv")
    stat = pd.read_csv(RES10 / "paired_statistical_results.csv")

    # Load private patient predictions for curves only (zero PIDs ever plotted!)
    pred_dfs = {
        part: pd.read_csv(PRED_ROOT / f"{part.lower()}_locked_predictions.csv")
        for part in ("TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE", "OOD_NOVEL_PATH")
    }
    ho_inc = {
        part: inc[inc["frozen_partition"] == part].sort_values("patient_id").reset_index(drop=True)
        for part in ("TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE", "OOD_NOVEL_PATH")
    }

    # --- Fig 1: Cohort distribution and study design ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    parts = ["DEV_SEEN_POOL", "TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE", "OOD_NOVEL_PATH"]
    core_classes = ["NOR", "DCM", "HCM"]
    x = np.arange(len(parts))
    bottom = np.zeros(len(parts))
    for cls, col in zip(["NOR", "DCM", "HCM", "OOD_OTHER"], ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]):
        vals = []
        for p in parts:
            sub = inc[inc["frozen_partition"] == p]
            if cls == "OOD_OTHER":
                vals.append(int((~sub["official_pathology"].isin(core_classes)).sum()))
            else:
                vals.append(int((sub["official_pathology"] == cls).sum()))
        axes[0].bar(x, vals, bottom=bottom, label=cls if cls != "OOD_OTHER" else "Novel OOD Path.", color=col)
        bottom += np.array(vals)
    for i, tot in enumerate(bottom):
        axes[0].text(i, tot + 3, f"n={int(tot)}", ha="center", fontweight="bold", fontsize=8.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["DEV\n(M&Ms)", "TEST_SEEN\n(M&Ms)", "UNSEEN_VEND\n(M&Ms)", "EXT_ACDC\n(ACDC)", "OOD_NOVEL\n(M&Ms+ACDC)"], fontsize=8)
    axes[0].set_ylabel("Patients (N)")
    axes[0].set_title("A. Frozen Cohort Partition & Pathology Distribution (N=470)")
    axes[0].legend(frameon=False, loc="upper right")

    # Vendor breakdown across partitions
    v_top = inc.groupby(["frozen_partition", "vendor_code"]).size().unstack(fill_value=0).reindex(parts)
    v_top.plot(kind="bar", stacked=True, ax=axes[1], colormap="tab10")
    axes[1].set_title("B. Scanner Vendor Composition Across Frozen Partitions")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Patients (N)")
    axes[1].set_xticklabels(["DEV", "TEST_SEEN", "UNSEEN_V", "EXT_ACDC", "OOD"], rotation=0)
    axes[1].legend(title="Vendor", frameon=False, fontsize=7.5, ncol=2)
    fig.tight_layout()
    _save(fig, "fig01_cohort_distribution_and_design")

    # --- Fig 2: External performance comparison (BAcc + 95% CI across 3 cohorts) ---
    order_m = comp.sort_values("acdc_bacc", ascending=True)["model_id"].tolist()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True)
    for ax, (part, title) in zip(axes, [
        ("TEST_SEEN", "TEST_SEEN (n=49)"),
        ("TEST_UNSEEN_VENDOR", "TEST_UNSEEN_VENDOR (n=54)"),
        ("EXT_ACDC_CORE", "EXT_ACDC_CORE (n=90)"),
    ]):
        sub = ext_cal[ext_cal["cohort"] == part].set_index("model_id").loc[order_m]
        y_pos = np.arange(len(order_m))
        bacc = sub["balanced_accuracy"].to_numpy()
        lo = bacc - sub["bacc_ci_low"].to_numpy()
        hi = sub["bacc_ci_high"].to_numpy() - bacc
        ax.barh(y_pos, bacc, xerr=[np.maximum(0, lo), np.maximum(0, hi)], color=COLORS[part], alpha=0.85, capsize=3, ecolor="#333333")
        ax.axvline(1 / 3, ls="--", color="#888888", lw=1, label="Chance (0.333)")
        for i, v in enumerate(bacc):
            ax.text(min(0.98, v + hi[i] + 0.015), i, f"{v:.3f}", va="center", fontsize=7.8)
        ax.set_xlim(0.0, 1.05)
        ax.set_title(title)
        ax.set_xlabel("Balanced Accuracy (95% CI)")
    axes[0].set_yticks(np.arange(len(order_m)))
    axes[0].set_yticklabels([SHORT_NAMES.get(m, m) for m in order_m])
    fig.suptitle("External Classification Performance Across All 12 Locked Models (DEV-Calibrated R01)", fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig02_external_performance_comparison")

    # --- Fig 3: Cross-vendor generalization ---
    key_models = [
        "C01_GAP_4464__FrozenCV_L2_LogReg",
        "B05_Phase8_12ckpts",
        "P01_Phase9_12ckpts",
        "A2_160mm_Mid_GAP_4464__FrozenCV_L2_LogReg",
        "A4_160mm_Mid_STD_4464__FrozenCV_L2_LogReg",
        "A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg",
        "C04_ROI_STD_4464__FrozenCV_L2_LogReg",
        "C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg",
        "C02_96_GAP_STD_8928__FrozenCV_L2_LogReg",
    ]
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    x = np.arange(len(key_models))
    w = 0.25
    sub_c = comp.set_index("model_id").loc[key_models]
    ax.bar(x - w, sub_c["ts_bacc"], w, label="TEST_SEEN (Seen Vendors, n=49)", color=COLORS["TEST_SEEN"])
    ax.bar(x, sub_c["uv_bacc"], w, label="TEST_UNSEEN_VENDOR (GE/Canon, n=54)", color=COLORS["TEST_UNSEEN_VENDOR"])
    ax.bar(x + w, sub_c["acdc_bacc"], w, label="EXT_ACDC_CORE (Dijon Siemens, n=90)", color=COLORS["EXT_ACDC_CORE"])
    ax.axhline(1 / 3, ls="--", color="#888", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_NAMES[m] for m in key_models], rotation=22, ha="right")
    ax.set_ylabel("Balanced Accuracy")
    ax.set_ylim(0.2, 0.95)
    ax.set_title("Cross-Vendor & External Cohort Generalization (Locked R01-Calibrated Models)")
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, "fig03_cross_vendor_generalization")

    # --- Fig 4: Static vs Motion ROI comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    cohorts_lbl = ["DEV (155)", "TEST_SEEN (49)", "UNSEEN_V (54)", "EXT_ACDC (90)"]
    x4 = np.arange(4)
    pairs_sm = [
        ("A4 (Mid160 STD)", "A4_160mm_Mid_STD_4464__FrozenCV_L2_LogReg", "C04 (Motion STD)", "C04_ROI_STD_4464__FrozenCV_L2_LogReg"),
        ("A6 (Mid160 GAP+STD)", "A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg", "C05b (Motion GAP+STD)", "C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg"),
    ]
    for ax, (ls, ms, lm, mm) in zip(axes, pairs_sm):
        rs = comp.set_index("model_id").loc[ms]
        rm = comp.set_index("model_id").loc[mm]
        vs = [rs["dev_bacc"], rs["ts_bacc"], rs["uv_bacc"], rs["acdc_bacc"]]
        vm = [rm["dev_bacc"], rm["ts_bacc"], rm["uv_bacc"], rm["acdc_bacc"]]
        ax.bar(x4 - 0.18, vs, 0.35, label=ls, color="#0072B2")
        ax.bar(x4 + 0.18, vm, 0.35, label=lm, color="#E69F00")
        for i in range(4):
            ax.text(i - 0.18, vs[i] + 0.012, f"{vs[i]:.3f}", ha="center", fontsize=8)
            ax.text(i + 0.18, vm[i] + 0.012, f"{vm[i]:.3f}", ha="center", fontsize=8)
        ax.set_xticks(x4)
        ax.set_xticklabels(cohorts_lbl)
        ax.set_ylim(0.25, 0.95)
        ax.set_ylabel("Balanced Accuracy")
        ax.set_title(f"Static 160mm vs Motion-Guided 160mm ({ls.split()[1]})")
        ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, "fig04_static_vs_motion_roi")

    # --- Fig 5: Representation & Resolution comparison (BAcc + NLL) ---
    rep_ms = [
        "C01_GAP_4464__FrozenCV_L2_LogReg",
        "A2_160mm_Mid_GAP_4464__FrozenCV_L2_LogReg",
        "A4_160mm_Mid_STD_4464__FrozenCV_L2_LogReg",
        "A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg",
        "C02_96_GAP_STD_8928__FrozenCV_L2_LogReg",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    xr = np.arange(len(rep_ms))
    sc = comp.set_index("model_id").loc[rep_ms]
    for metric, ax, title in [("bacc", axes[0], "A. Balanced Accuracy (Higher is Better)"), ("nll", axes[1], "B. Negative Log-Likelihood (Lower is Better)")]:
        for j, (pfx, lbl, col) in enumerate([("ts", "TEST_SEEN", COLORS["TEST_SEEN"]), ("uv", "UNSEEN_VEND", COLORS["TEST_UNSEEN_VENDOR"]), ("acdc", "EXT_ACDC", COLORS["EXT_ACDC_CORE"])]):
            ax.bar(xr + (j - 1) * 0.25, sc[f"{pfx}_{metric}"], 0.24, label=lbl, color=col)
        ax.set_xticks(xr)
        ax.set_xticklabels([SHORT_NAMES[m] for m in rep_ms], rotation=18, ha="right")
        ax.set_title(title)
        ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, "fig05_representation_and_resolution")

    # --- Fig 6: Confusion matrices (B05, P01, A2, A6 across 3 cohorts) ---
    cm_models = [
        "B05_Phase8_12ckpts",
        "P01_Phase9_12ckpts",
        "A2_160mm_Mid_GAP_4464__FrozenCV_L2_LogReg",
        "A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg",
    ]
    fig, axes = plt.subplots(len(cm_models), 3, figsize=(10.5, 11.5))
    for r_i, mname in enumerate(cm_models):
        for c_i, part in enumerate(("TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE")):
            ax = axes[r_i, c_i]
            row = ext_cal[(ext_cal["cohort"] == part) & (ext_cal["model_id"] == mname)].iloc[0]
            cm = np.asarray(json.loads(row["confusion_matrix"]), dtype=int)
            cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
            for ii in range(3):
                for jj in range(3):
                    ax.text(jj, ii, f"{cm[ii, jj]}\n({cm_norm[ii, jj]:.0%})", ha="center", va="center",
                            color="white" if cm_norm[ii, jj] > 0.55 else "black", fontsize=8)
            ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["NOR", "DCM", "HCM"])
            ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["NOR", "DCM", "HCM"])
            ax.grid(False)
            if r_i == 0:
                ax.set_title(part)
            if c_i == 0:
                ax.set_ylabel(f"{SHORT_NAMES[mname]}\nTrue")
            if r_i == len(cm_models) - 1:
                ax.set_xlabel("Predicted")
    fig.suptitle("Held-Out Confusion Matrices (Counts & Row-Normalized Recall)", fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig06_confusion_matrices")

    # --- Fig 7: Calibration reliability diagrams (3 cohorts, top models) ---
    cal_plot_ms = [
        ("B05_Phase8_12ckpts", "#E69F00"),
        ("P01_Phase9_12ckpts", "#CC79A7"),
        ("A2_160mm_Mid_GAP_4464__FrozenCV_L2_LogReg", "#0072B2"),
        ("A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg", "#009E73"),
        ("C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg", "#D55E00"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), sharex=True, sharey=True)
    for ax, part in zip(axes, ("TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE")):
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
        y = ho_inc[part]["official_pathology"].map(LABEL_MAP).to_numpy()
        pdf = pred_dfs[part]
        for mname, col in cal_plot_ms:
            sub = pdf[pdf["model_id"] == mname].set_index("patient_id").loc[ho_inc[part]["patient_id"]]
            p = sub[["prob_cal_NOR", "prob_cal_DCM", "prob_cal_HCM"]].to_numpy()
            rb = compute_reliability_bins(y, p, n_bins=10)
            xs = [c for c, cnt in zip(rb["bin_confidences"], rb["bin_counts"]) if cnt > 0]
            ys = [a for a, cnt in zip(rb["bin_accuracies"], rb["bin_counts"]) if cnt > 0]
            ece_v = float(ext_cal[(ext_cal["cohort"] == part) & (ext_cal["model_id"] == mname)]["ece_15"].iloc[0])
            ax.plot(xs, ys, marker="o", ms=4, color=col, label=f"{SHORT_NAMES[mname]} (ECE={ece_v:.3f})")
        ax.set_title(part)
        ax.set_xlabel("Mean Predicted Confidence")
        ax.legend(frameon=False, fontsize=7.2, loc="upper left")
    axes[0].set_ylabel("Empirical Accuracy")
    fig.suptitle("Reliability Diagrams Under Distribution Shift (DEV-Fitted R01 Calibration Only)", fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig07_calibration_reliability_diagrams")

    # --- Fig 8: Risk-Coverage Curves + Frozen DEV q20 operating points ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), sharey=True)
    for ax, part in zip(axes, ("TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE")):
        s_part = sel[sel["cohort"] == part]
        for mname, col in cal_plot_ms:
            cur = s_part[(s_part["model_id"] == mname) & (s_part["eval_type"] == "descriptive_coverage_curve")].sort_values("achieved_coverage")
            ax.plot(cur["achieved_coverage"], cur["selective_risk_error"], marker="o", ms=4, color=col, label=SHORT_NAMES[mname])
            op = s_part[(s_part["model_id"] == mname) & (s_part["threshold_name"] == "dev_q20_80cov")]
            if len(op) == 1 and np.isfinite(op["selective_risk_error"].iloc[0]):
                ax.scatter([op["achieved_coverage"].iloc[0]], [op["selective_risk_error"].iloc[0]], marker="*", s=110, color=col, edgecolor="black", zorder=5)
        ax.set_title(part)
        ax.set_xlabel("Coverage")
        ax.set_xlim(0.45, 1.03)
        ax.legend(frameon=False, fontsize=7.2)
    axes[0].set_ylabel("Selective Risk (Error Rate)")
    fig.suptitle("Risk-Coverage Curves (Stars = Frozen DEV q20 Operational Threshold)", fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig08_risk_coverage_curves")

    # --- Fig 9: Source-Matched OOD Detection Curves ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ood_pairs_plot = [
        ("ACDC_CORE_90_vs_ACDC_OOD_60", "EXT_ACDC_CORE", "ACDC", "A. ACDC Core (90) vs ACDC OOD (60)"),
        ("MNMS_ALL_ID_103_vs_MNMS_OOD_62", "MNMS_ALL", "M&Ms", "B. M&Ms Held-Out ID (103) vs M&Ms OOD (62)"),
    ]
    for ax, (pair_id, id_src, ood_ds, title) in zip(axes, ood_pairs_plot):
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ood_pids = ho_inc["OOD_NOVEL_PATH"][ho_inc["OOD_NOVEL_PATH"]["dataset"] == ood_ds]["patient_id"]
        for mname, col in cal_plot_ms:
            p_ood = pred_dfs["OOD_NOVEL_PATH"][pred_dfs["OOD_NOVEL_PATH"]["model_id"] == mname].set_index("patient_id").loc[ood_pids][["prob_cal_NOR", "prob_cal_DCM", "prob_cal_HCM"]].to_numpy()
            if id_src == "EXT_ACDC_CORE":
                id_pids = ho_inc["EXT_ACDC_CORE"]["patient_id"]
                p_id = pred_dfs["EXT_ACDC_CORE"][pred_dfs["EXT_ACDC_CORE"]["model_id"] == mname].set_index("patient_id").loc[id_pids][["prob_cal_NOR", "prob_cal_DCM", "prob_cal_HCM"]].to_numpy()
            else:
                p1 = pred_dfs["TEST_SEEN"][pred_dfs["TEST_SEEN"]["model_id"] == mname][["prob_cal_NOR", "prob_cal_DCM", "prob_cal_HCM"]].to_numpy()
                p2 = pred_dfs["TEST_UNSEEN_VENDOR"][pred_dfs["TEST_UNSEEN_VENDOR"]["model_id"] == mname][["prob_cal_NOR", "prob_cal_DCM", "prob_cal_HCM"]].to_numpy()
                p_id = np.vstack([p1, p2])
            s_id = compute_predictive_entropy(p_id)
            s_ood = compute_predictive_entropy(p_ood)
            yb = np.concatenate([np.zeros(len(s_id)), np.ones(len(s_ood))])
            sc_all = np.concatenate([s_id, s_ood])
            fpr, tpr, _ = roc_curve(yb, sc_all)
            auc_v = float(ood[(ood["pair_id"] == pair_id) & (ood["model_id"] == mname) & (ood["score_method"] == "predictive_entropy")]["ood_auroc"].iloc[0])
            ax.plot(fpr, tpr, color=col, lw=1.8, label=f"{SHORT_NAMES[mname]} (AUROC={auc_v:.3f})")
        ax.set_title(title)
        ax.set_xlabel("False Positive Rate (ID Rejected)")
        ax.set_ylabel("True Positive Rate (OOD Detected)")
        ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.suptitle("Source-Matched OOD Detection (Predictive Entropy on DEV-Calibrated Probabilities)", fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig09_ood_detection_curves")

    # --- Fig 10: Forest plot of paired ΔBAcc with 95% CIs ---
    keep_c = [
        "P01_vs_B05",
        "A2_Mid160_GAP_vs_C01_GAP",
        "A4_Mid160_STD_vs_A2_Mid160_GAP",
        "A6_Mid160_GAP_STD_vs_A2_Mid160_GAP",
        "C04_Motion_STD_vs_A4_Mid160_STD",
        "C05b_Motion_GAP_STD_vs_A6_Mid160_GAP_STD",
        "C02_96_GAP_STD_vs_C01_GAP",
        "A6_Mid160_GAP_STD_vs_Header_Geometry",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), sharey=True)
    for ax, part in zip(axes, ("TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE")):
        sub = stat[(stat["cohort"] == part) & (stat["contrast_id"].isin(keep_c))].set_index("contrast_id").loc[keep_c]
        yp = np.arange(len(keep_c))
        d = sub["delta_bacc"].to_numpy()
        lo = d - sub["bacc_ci95_low"].to_numpy()
        hi = sub["bacc_ci95_high"].to_numpy() - d
        cols = ["#D55E00" if c == "P01_vs_B05" else "#0072B2" for c in keep_c]
        ax.axvline(0.0, ls="--", color="#555", lw=1)
        for i in range(len(keep_c)):
            ax.errorbar(d[i], yp[i], xerr=[[max(0, lo[i])], [max(0, hi[i])]], fmt="o", color=cols[i], capsize=3, lw=1.6)
        ax.set_title(part)
        ax.set_xlabel("Paired Δ Balanced Accuracy (95% CI)")
    axes[0].set_yticks(np.arange(len(keep_c)))
    axes[0].set_yticklabels([f"[CONF] {c}" if c == "P01_vs_B05" else f"[EXP] {c}" for c in keep_c], fontsize=8)
    fig.suptitle("Paired Contrast Forest Plot (10,000 Stratified Bootstrap 95% CIs; Orange = Confirmatory)", fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig10_forest_plots_paired_cis")

    # --- Fig 11: Geometry & Metadata vs MRI Models ---
    gm_ms = [
        "Metadata_Only_M05",
        "Header_Geometry_Only__FrozenCV_L2_LogReg",
        "C01_GAP_4464__FrozenCV_L2_LogReg",
        "B05_Phase8_12ckpts",
        "A2_160mm_Mid_GAP_4464__FrozenCV_L2_LogReg",
        "A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg",
        "C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg",
        "C02_96_GAP_STD_8928__FrozenCV_L2_LogReg",
    ]
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    xg = np.arange(len(gm_ms))
    sg = comp.set_index("model_id").loc[gm_ms]
    for j, (colk, lbl, col) in enumerate([
        ("dev_bacc", "DEV_SEEN (155)", COLORS["DEV"]),
        ("ts_bacc", "TEST_SEEN (49)", COLORS["TEST_SEEN"]),
        ("uv_bacc", "UNSEEN_VEND (54)", COLORS["TEST_UNSEEN_VENDOR"]),
        ("acdc_bacc", "EXT_ACDC (90)", COLORS["EXT_ACDC_CORE"]),
    ]):
        ax.bar(xg + (j - 1.5) * 0.20, sg[colk], 0.19, label=lbl, color=col)
    ax.axhline(1 / 3, ls="--", color="#888", lw=1)
    ax.set_xticks(xg)
    ax.set_xticklabels([SHORT_NAMES[m] for m in gm_ms], rotation=20, ha="right")
    ax.set_ylabel("Balanced Accuracy")
    ax.set_ylim(0.2, 0.95)
    ax.set_title("Confounding Collapse Check: Metadata & Header Geometry vs Locked MRI Classifiers")
    ax.legend(frameon=False, ncol=4, loc="upper left")
    fig.tight_layout()
    _save(fig, "fig11_geometry_and_metadata_comparison")

    # --- Fig 12: DEV vs External Performance Slope / Generalization Degradation ---
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    xs = [0, 1, 2, 3]
    for mname in comp["model_id"].tolist():
        r = comp[comp["model_id"] == mname].iloc[0]
        ys = [r["dev_bacc"], r["ts_bacc"], r["uv_bacc"], r["acdc_bacc"]]
        lw = 2.4 if mname in ("A2_160mm_Mid_GAP_4464__FrozenCV_L2_LogReg", "A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg", "B05_Phase8_12ckpts", "P01_Phase9_12ckpts", "Header_Geometry_Only__FrozenCV_L2_LogReg") else 1.2
        ls = "--" if "Header" in mname or "Metadata" in mname else "-"
        ax.plot(xs, ys, marker="o", lw=lw, ls=ls, label=SHORT_NAMES[mname])
    ax.axhline(1 / 3, ls=":", color="#888")
    ax.set_xticks(xs)
    ax.set_xticklabels(["DEV_SEEN\n(n=155)", "TEST_SEEN\n(n=49)", "TEST_UNSEEN_V\n(n=54)", "EXT_ACDC\n(n=90)"])
    ax.set_ylabel("Balanced Accuracy")
    ax.set_ylim(0.25, 0.90)
    ax.set_title("Development vs Held-Out Generalization Trajectory Across All 12 Locked Models")
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8)
    fig.tight_layout()
    _save(fig, "fig12_dev_vs_external_shift")

    print(f"[Step9] Generated 12 figures (PNG 300 DPI + SVG) in {FIG10}", flush=True)


if __name__ == "__main__":
    main()
