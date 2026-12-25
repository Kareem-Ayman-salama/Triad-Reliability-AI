"""Publication-quality figure suite for Phase 10 (10 figures exported as PNG 300 DPI + SVG)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, confusion_matrix, precision_recall_curve, roc_curve

from src.evaluation.calibration import compute_reliability_bins
from src.evaluation.selective_prediction import compute_aurc_and_eaurc
from src.models.baselines import CLASS_NAMES, LABEL_TO_IDX

MODEL_COLORS = {
    "B04": "#5d8aa8",
    "B05": "#c0392b",
    "P01": "#1f618d",
    "A01": "#117a65",
}


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_p = out_dir / f"{stem}.png"
    svg_p = out_dir / f"{stem}.svg"
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    fig.savefig(svg_p, bbox_inches="tight")
    plt.close(fig)
    return [str(png_p), str(svg_p)]


def generate_phase10_figures(
    *,
    summary_df: pd.DataFrame,
    shift_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    patient_preds_df: pd.DataFrame,
    ood_df: pd.DataFrame,
    selective_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    figures_dir: str | Path,
) -> list[str]:
    """Generate all 10 Phase 10 publication figures (PNG 300 DPI + SVG)."""
    out_dir = Path(figures_dir)
    plt.rcParams.update({"font.size": 9.2, "axes.edgecolor": "#444444"})
    saved: list[str] = []

    cohorts = ["TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE"]
    models = ["B04", "B05", "P01", "A01"]

    # Fig 01: Model performance across cohorts (BAcc & Macro-AUROC, R01 calibrated)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), sharey=False)
    sub_s = summary_df[(summary_df["slice_name"] == "full_cohort") & (summary_df["calibration_mode"] == "calibrated_R01")]
    x = np.arange(len(cohorts))
    width = 0.19
    for ax, metric, title in [
        (axes[0], "ens_balanced_accuracy", "Balanced Accuracy Across Held-Out Cohorts (+R01)"),
        (axes[1], "ens_macro_auroc", "Macro-AUROC Across Held-Out Cohorts (+R01)"),
    ]:
        for idx, m in enumerate(models):
            vals, errs_lo, errs_hi = [], [], []
            for c in cohorts:
                row = sub_s[(sub_s["cohort"] == c) & (sub_s["model_id"] == m)].iloc[0]
                v = float(row[metric])
                vals.append(v)
                if metric == "ens_balanced_accuracy":
                    errs_lo.append(v - float(row["bacc_ci_low"]))
                    errs_hi.append(float(row["bacc_ci_high"]) - v)
                else:
                    errs_lo.append(v - float(row["auroc_ci_low"]))
                    errs_hi.append(float(row["auroc_ci_high"]) - v)
            ax.bar(
                x + (idx - 1.5) * width,
                vals,
                width=width,
                color=MODEL_COLORS[m],
                label=m,
                yerr=[errs_lo, errs_hi],
                capsize=3,
                alpha=0.9,
            )
        ax.axhline(1.0 / 3.0 if "accuracy" in metric else 0.5, ls="--", lw=1.0, color="#555555")
        ax.set_xticks(x)
        ax.set_xticklabels(cohorts, fontsize=8.5)
        ax.set_ylim(0.0, 1.0)
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8.5, ncol=2)
        ax.grid(axis="y", alpha=0.25)
    saved.extend(_save(fig, out_dir, "fig01_cohort_performance_comparison"))

    # Fig 02: External-validation confusion matrices (B05 vs P01 calibrated across 3 ID cohorts)
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 7.2))
    for r_i, m in enumerate(["B05", "P01"]):
        for c_i, c in enumerate(cohorts):
            ax = axes[r_i, c_i]
            p_sub = patient_preds_df[
                (patient_preds_df["frozen_partition"] == c)
                & (patient_preds_df["model_id"] == m)
                & (patient_preds_df["calibration_mode"] == "calibrated_R01")
            ]
            y_t = p_sub["official_pathology"].map(LABEL_TO_IDX).to_numpy(dtype=np.int64)
            y_p = p_sub["predicted_label"].map(LABEL_TO_IDX).to_numpy(dtype=np.int64)
            cm = confusion_matrix(y_t, y_p, labels=[0, 1, 2])
            cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
            for i in range(3):
                for j in range(3):
                    txt_c = "white" if cm_norm[i, j] > 0.55 else "black"
                    ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]*100:.0f}%)", ha="center", va="center", color=txt_c, fontsize=8.0)
            ax.set_xticks([0, 1, 2])
            ax.set_yticks([0, 1, 2])
            ax.set_xticklabels(CLASS_NAMES, fontsize=8)
            ax.set_yticklabels(CLASS_NAMES, fontsize=8)
            ax.set_title(f"{m} (+R01) | {c} (N={len(p_sub)})", fontsize=9)
            if c_i == 0:
                ax.set_ylabel("True Pathology")
            if r_i == 1:
                ax.set_xlabel("Predicted Pathology")
    fig.suptitle("Held-Out Confusion Matrices: B05 vs P01 (+R01)", fontsize=11)
    saved.extend(_save(fig, out_dir, "fig02_external_confusion_matrices"))

    # Fig 03: Generalization degradation relative to DEV_SEEN_POOL
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    sh_cal = shift_df[shift_df["calibration_mode"] == "calibrated_R01"]
    all_stages = ["DEV_SEEN_POOL", "TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE"]
    for ax, col_dev, col_ho, title in [
        (axes[0], "dev_ens_bacc", "cohort_ens_bacc", "Balanced Accuracy Trajectory Under Shift (+R01)"),
        (axes[1], "dev_ens_auroc", "cohort_ens_auroc", "Macro-AUROC Trajectory Under Shift (+R01)"),
    ]:
        for m in models:
            m_sub = sh_cal[sh_cal["model_id"] == m]
            dev_val = float(m_sub[col_dev].iloc[0])
            y_vals = [dev_val] + [float(m_sub[m_sub["cohort"] == c][col_ho].iloc[0]) for c in cohorts]
            ax.plot(range(len(all_stages)), y_vals, marker="o", lw=2.0, color=MODEL_COLORS[m], label=m)
        ax.set_xticks(range(len(all_stages)))
        ax.set_xticklabels(["DEV (3-seed OOF)", "TEST_SEEN", "UNSEEN_VENDOR", "EXT_ACDC"], fontsize=8.3)
        ax.set_ylim(0.35, 0.85)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8.5)
    saved.extend(_save(fig, out_dir, "fig03_generalization_degradation"))

    # Fig 04: Per-class F1 performance under distribution shift (+R01)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), sharey=True)
    pc_cal = per_class_df[(per_class_df["slice_name"] == "full_cohort") & (per_class_df["calibration_mode"] == "calibrated_R01")]
    for ax, cname in zip(axes, CLASS_NAMES):
        sub_c = pc_cal[pc_cal["class_name"] == cname]
        for idx, m in enumerate(models):
            vals = [float(sub_c[(sub_c["cohort"] == c) & (sub_c["model_id"] == m)]["f1_score"].iloc[0]) for c in cohorts]
            ax.bar(x + (idx - 1.5) * width, vals, width=width, color=MODEL_COLORS[m], label=m, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(["TEST_SEEN", "UNSEEN", "EXT_ACDC"], fontsize=8.2)
        ax.set_ylim(0.0, 0.9)
        ax.set_title(f"Class {cname} F1 Under Shift (+R01)")
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("F1-Score")
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    saved.extend(_save(fig, out_dir, "fig04_per_class_shift_performance"))

    # Fig 05: Multiclass macro-averaged OvR ROC & PR curves on EXT_ACDC_CORE (+R01)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    grid_fpr = np.linspace(0.0, 1.0, 200)
    grid_rec = np.linspace(0.0, 1.0, 200)
    for m in models:
        p_sub = patient_preds_df[
            (patient_preds_df["frozen_partition"] == "EXT_ACDC_CORE")
            & (patient_preds_df["model_id"] == m)
            & (patient_preds_df["calibration_mode"] == "calibrated_R01")
        ]
        y_t = p_sub["official_pathology"].map(LABEL_TO_IDX).to_numpy(dtype=np.int64)
        probs = p_sub[["probability_NOR", "probability_DCM", "probability_HCM"]].to_numpy(dtype=np.float64)
        tprs, precs, aurocs, auprcs = [], [], [], []
        for k in range(3):
            yb = (y_t == k).astype(np.int64)
            fpr, tpr, _ = roc_curve(yb, probs[:, k])
            tprs.append(np.interp(grid_fpr, fpr, tpr))
            aurocs.append(auc(fpr, tpr))
            pr, rc, _ = precision_recall_curve(yb, probs[:, k])
            rc_rev, pr_rev = rc[::-1], pr[::-1]
            precs.append(np.interp(grid_rec, rc_rev, pr_rev))
            auprcs.append(average_precision_score(yb, probs[:, k]))
        axes[0].plot(grid_fpr, np.mean(tprs, axis=0), lw=2.0, color=MODEL_COLORS[m], label=f"{m} (AUC={np.mean(aurocs):.3f})")
        axes[1].plot(grid_rec, np.mean(precs, axis=0), lw=2.0, color=MODEL_COLORS[m], label=f"{m} (AP={np.mean(auprcs):.3f})")
    axes[0].plot([0, 1], [0, 1], ls="--", color="#666666", lw=1)
    axes[0].set_title("EXT_ACDC_CORE Macro-Average OvR ROC (+R01)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(alpha=0.25)
    axes[1].set_title("EXT_ACDC_CORE Macro-Average PR (+R01)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(alpha=0.25)
    saved.extend(_save(fig, out_dir, "fig05_roc_pr_curves"))

    # Fig 06: Calibration reliability diagrams (Uncalibrated vs R01 across 3 held-out cohorts for B05 & P01)
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 7.0), sharex=True, sharey=True)
    for r_i, m in enumerate(["B05", "P01"]):
        for c_i, c in enumerate(cohorts):
            ax = axes[r_i, c_i]
            ax.plot([0, 1], [0, 1], ls="--", color="#555555", lw=1.0, label="Perfect")
            for mode, ls_style, col, lbl in [
                ("uncalibrated", "--", "#d35400", "Uncalibrated"),
                ("calibrated_R01", "-", "#1f618d", "+ R01"),
            ]:
                p_sub = patient_preds_df[
                    (patient_preds_df["frozen_partition"] == c)
                    & (patient_preds_df["model_id"] == m)
                    & (patient_preds_df["calibration_mode"] == mode)
                ]
                y_t = p_sub["official_pathology"].map(LABEL_TO_IDX).to_numpy(dtype=np.int64)
                probs = p_sub[["probability_NOR", "probability_DCM", "probability_HCM"]].to_numpy(dtype=np.float64)
                bins = compute_reliability_bins(y_t, probs, n_bins=10)
                confs = np.asarray(bins["bin_confidences"], dtype=np.float64)
                accs = np.asarray(bins["bin_accuracies"], dtype=np.float64)
                mask = np.isfinite(confs) & np.isfinite(accs)
                ax.plot(confs[mask], accs[mask], marker="o", ls=ls_style, color=col, lw=1.8, markersize=4.5, label=lbl)
            ax.set_title(f"{m} | {c}", fontsize=9)
            ax.grid(alpha=0.25)
            if r_i == 0 and c_i == 0:
                ax.legend(frameon=False, fontsize=8)
            if c_i == 0:
                ax.set_ylabel("Empirical Accuracy")
            if r_i == 1:
                ax.set_xlabel("Mean Confidence")
    fig.suptitle("Calibration Reliability Diagrams Under Distribution Shift (10 Bins)", fontsize=11)
    saved.extend(_save(fig, out_dir, "fig06_calibration_reliability_diagrams"))

    # Fig 07: OOD detection ROC curves (ACDC_CORE vs ACDC_OOD, and ALL_ID vs ALL_OOD, +R01 Entropy)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, id_parts, ood_ds, title in [
        (axes[0], ["EXT_ACDC_CORE"], ["ACDC"], "ACDC Same-Hospital Novel Pathology OOD (90 vs 60)"),
        (axes[1], ["TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE"], ["M&Ms", "ACDC"], "All Held-Out ID vs OOD (193 vs 122)"),
    ]:
        for m in models:
            sub_id = patient_preds_df[
                (patient_preds_df["frozen_partition"].isin(id_parts))
                & (patient_preds_df["model_id"] == m)
                & (patient_preds_df["calibration_mode"] == "calibrated_R01")
            ]
            sub_ood = patient_preds_df[
                (patient_preds_df["frozen_partition"] == "OOD_NOVEL_PATH")
                & (patient_preds_df["dataset"].isin(ood_ds))
                & (patient_preds_df["model_id"] == m)
                & (patient_preds_df["calibration_mode"] == "calibrated_R01")
            ]
            y_ood = np.concatenate([np.zeros(len(sub_id)), np.ones(len(sub_ood))])
            s_ent = np.concatenate([sub_id["predictive_entropy"].to_numpy(), sub_ood["predictive_entropy"].to_numpy()])
            fpr, tpr, _ = roc_curve(y_ood, s_ent)
            ax.plot(fpr, tpr, lw=2.0, color=MODEL_COLORS[m], label=f"{m} (+R01 Entropy, AUC={auc(fpr, tpr):.3f})")
        ax.plot([0, 1], [0, 1], ls="--", color="#666666", lw=1)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("False Positive Rate (ID Rejected)")
        ax.set_ylabel("True Positive Rate (OOD Detected)")
        ax.legend(frameon=False, fontsize=8.2)
        ax.grid(alpha=0.25)
    saved.extend(_save(fig, out_dir, "fig07_ood_detection_curves"))

    # Fig 08: Confidence distributions across ID correctness vs OOD (B05 +R01 vs P01 +R01)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), sharey=True)
    for ax, m in zip(axes, ["B05", "P01"]):
        id_sub = patient_preds_df[
            (patient_preds_df["frozen_partition"].isin(cohorts))
            & (patient_preds_df["model_id"] == m)
            & (patient_preds_df["calibration_mode"] == "calibrated_R01")
        ]
        ood_sub = patient_preds_df[
            (patient_preds_df["frozen_partition"] == "OOD_NOVEL_PATH")
            & (patient_preds_df["model_id"] == m)
            & (patient_preds_df["calibration_mode"] == "calibrated_R01")
        ]
        corr = id_sub[id_sub["is_correct"] == True]["max_probability"].to_numpy()
        incorr = id_sub[id_sub["is_correct"] == False]["max_probability"].to_numpy()
        ood_c = ood_sub["max_probability"].to_numpy()
        ax.boxplot([corr, incorr, ood_c], tick_labels=["ID Correct", "ID Incorrect", "OOD Novel"], showfliers=True)
        ax.set_title(f"{m} (+R01) Confidence Separation")
        ax.set_ylabel("Max Softmax Probability")
        ax.grid(axis="y", alpha=0.25)
    saved.extend(_save(fig, out_dir, "fig08_confidence_distributions"))

    # Fig 09: Risk-coverage curves across held-out cohorts (+R01)
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.2), sharey=True)
    for ax, c in zip(axes, cohorts):
        for m in models:
            p_sub = patient_preds_df[
                (patient_preds_df["frozen_partition"] == c)
                & (patient_preds_df["model_id"] == m)
                & (patient_preds_df["calibration_mode"] == "calibrated_R01")
            ]
            y_t = p_sub["official_pathology"].map(LABEL_TO_IDX).to_numpy(dtype=np.int64)
            probs = p_sub[["probability_NOR", "probability_DCM", "probability_HCM"]].to_numpy(dtype=np.float64)
            rc = compute_aurc_and_eaurc(y_t, probs)
            ax.plot(rc["coverages"], rc["risks"], lw=2.0, color=MODEL_COLORS[m], label=f"{m} (AURC={rc['aurc']:.3f})")
        ax.set_title(f"Risk-Coverage | {c} (+R01)")
        ax.set_xlabel("Coverage")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Selective Risk (Error Rate)")
    saved.extend(_save(fig, out_dir, "fig09_risk_coverage_curves"))

    # Fig 10: Paired performance differences with 95% bootstrap CIs (Primary P01 vs B05 + A01 vs B05)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    p_sub = paired_df[
        (paired_df["metric"] == "balanced_accuracy")
        & (paired_df["calibration_mode"] == "calibrated_R01")
        & (paired_df["comparison_id"].isin(["P01_vs_B05", "A01_vs_B05"]))
    ].copy()
    p_sub["label"] = p_sub["cohort"] + " | " + p_sub["comparison_id"]
    y_pos = np.arange(len(p_sub))
    pts = p_sub["point_diff"].to_numpy()
    lo = pts - p_sub["ci_low_95"].to_numpy()
    hi = p_sub["ci_high_95"].to_numpy() - pts
    cols = ["#1f618d" if "P01" in c else "#117a65" for c in p_sub["comparison_id"]]
    ax.errorbar(pts, y_pos, xerr=[lo, hi], fmt="o", color="#222222", ecolor="#555555", elinewidth=1.8, capsize=4)
    ax.scatter(pts, y_pos, c=cols, s=55, zorder=5)
    ax.axvline(0.0, ls="--", color="#c0392b", lw=1.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(p_sub["label"], fontsize=8.8)
    ax.set_xlabel("Paired Balanced Accuracy Difference (Candidate - B05, 95% Bootstrap CI)")
    ax.set_title("Paired Held-Out Comparisons vs B05 (+R01)")
    ax.grid(axis="x", alpha=0.25)
    saved.extend(_save(fig, out_dir, "fig10_paired_differences_forest"))

    return saved
