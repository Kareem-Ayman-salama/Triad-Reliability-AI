"""Publication-quality Phase 8 plotting utilities (PNG at 300 DPI + SVG)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from src.models.baselines import CLASS_NAMES, LABEL_TO_IDX

MODEL_ORDER = ["B01", "B02", "B03", "B04", "B05"]
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728"]


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_p = out_dir / f"{stem}.png"
    svg_p = out_dir / f"{stem}.svg"
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    fig.savefig(svg_p, bbox_inches="tight")
    plt.close(fig)
    return [str(png_p), str(svg_p)]


def generate_phase8_figures(
    *,
    summary_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    efficiency_df: pd.DataFrame,
    majority_metrics: dict[str, Any],
    perm_metrics: dict[str, Any],
    planned_p01_params: int,
    figures_dir: str | Path,
) -> list[str]:
    """Generate all 8 required Phase 8 figures directly from computed artifacts."""
    out_dir = Path(figures_dir)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#444444"})
    saved_paths: list[str] = []

    sdf = summary_df.set_index("model_id").loc[MODEL_ORDER].reset_index()

    # 1. Macro-F1 comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(MODEL_ORDER))
    means = sdf["macro_f1_mean"].to_numpy()
    err_lo = means - sdf["macro_f1_ci_low"].to_numpy()
    err_hi = sdf["macro_f1_ci_high"].to_numpy() - means
    bars = ax.bar(x, means, yerr=[err_lo, err_hi], capsize=4, color=COLORS, alpha=0.9)
    ax.axhline(majority_metrics["macro_f1"], color="#555555", linestyle="--", linewidth=1.2, label=f"Majority ref ({majority_metrics['macro_f1']:.3f})")
    ax.axhline(perm_metrics["macro_f1"], color="#999999", linestyle=":", linewidth=1.2, label=f"Label perm sanity ({perm_metrics['macro_f1']:.3f})")
    for b, val in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2.0, val + 0.025, f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, MODEL_ORDER)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Macro-F1 (OOF DEV_SEEN_POOL)")
    ax.set_title("Phase 8 Baseline Comparison — Macro-F1 (95% Pooled Bootstrap CI)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    saved_paths.extend(_save_fig(fig, out_dir, "fig01_baseline_macro_f1"))

    # 2. Balanced Accuracy comparison (primary metric)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    means_b = sdf["balanced_accuracy_mean"].to_numpy()
    err_lo_b = means_b - sdf["balanced_accuracy_ci_low"].to_numpy()
    err_hi_b = sdf["balanced_accuracy_ci_high"].to_numpy() - means_b
    bars = ax.bar(x, means_b, yerr=[err_lo_b, err_hi_b], capsize=4, color=COLORS, alpha=0.9)
    ax.axhline(majority_metrics["balanced_accuracy"], color="#555555", linestyle="--", linewidth=1.2, label=f"Majority ref ({majority_metrics['balanced_accuracy']:.3f})")
    ax.axhline(perm_metrics["balanced_accuracy"], color="#999999", linestyle=":", linewidth=1.2, label=f"Label perm sanity ({perm_metrics['balanced_accuracy']:.3f})")
    for b, val in zip(bars, means_b):
        ax.text(b.get_x() + b.get_width() / 2.0, val + 0.025, f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, MODEL_ORDER)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Balanced Accuracy (Primary Metric)")
    ax.set_title("Phase 8 Baseline Comparison — Balanced Accuracy (95% Bootstrap CI)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    saved_paths.extend(_save_fig(fig, out_dir, "fig02_baseline_balanced_accuracy"))

    # 3. Per-class F1 & Sensitivity comparison
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5), sharey=True)
    width = 0.25
    for ax_idx, (metric_col, title) in enumerate([("f1_score_mean", "Per-Class F1-Score"), ("sensitivity_mean", "Per-Class Sensitivity (Recall)")]):
        ax = axes[ax_idx]
        for c_i, cname in enumerate(CLASS_NAMES):
            sub = per_class_df[per_class_df["class_name"] == cname].set_index("model_id").loc[MODEL_ORDER]
            vals = sub[metric_col].to_numpy()
            ax.bar(x + (c_i - 1) * width, vals, width=width, label=cname, alpha=0.9)
        ax.set_xticks(x, MODEL_ORDER)
        ax.set_ylim(0.0, 1.0)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        if ax_idx == 0:
            ax.set_ylabel("Score")
            ax.legend(title="Class", fontsize=8)
    fig.suptitle("Phase 8 Per-Class Performance Across NOR, DCM, and HCM (Mean Across 3 Seeds)")
    fig.tight_layout()
    saved_paths.extend(_save_fig(fig, out_dir, "fig03_per_class_performance"))

    # Mean OOF predicted probabilities per patient across the 3 seeds for curve/CM plots
    prob_cols = ["probability_NOR", "probability_DCM", "probability_HCM"]

    # 4. Confusion matrices (row-normalized + counts, pooled across 3 seeds = 465 patient-seed preds per model)
    fig, axes = plt.subplots(1, 5, figsize=(16.5, 3.6))
    for ax, mid in zip(axes, MODEL_ORDER):
        sub = oof_df[oof_df["model_id"] == mid]
        y_t = sub["true_label"].map(LABEL_TO_IDX).to_numpy()
        y_p = sub["predicted_label"].map(LABEL_TO_IDX).to_numpy()
        cm = np.zeros((3, 3), dtype=np.int64)
        np.add.at(cm, (y_t, y_p), 1)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        for i in range(3):
            for j in range(3):
                color = "white" if cm_norm[i, j] > 0.5 else "black"
                ax.text(j, i, f"{cm_norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", color=color, fontsize=8)
        ax.set_xticks(range(3), CLASS_NAMES)
        ax.set_yticks(range(3), CLASS_NAMES)
        ax.set_title(mid)
        ax.set_xlabel("Predicted")
        if mid == MODEL_ORDER[0]:
            ax.set_ylabel("True Label")
    fig.suptitle("Phase 8 Pooled OOF Confusion Matrices (Counts Summed Across 3 Seeds, N=465)")
    fig.tight_layout()
    saved_paths.extend(_save_fig(fig, out_dir, "fig04_confusion_matrices"))

    # 5. Multiclass ROC curves (mean probability per patient across 3 seeds)
    fig, axes = plt.subplots(1, 5, figsize=(17.0, 3.8), sharex=True, sharey=True)
    for ax, mid in zip(axes, MODEL_ORDER):
        sub = oof_df[oof_df["model_id"] == mid].groupby("patient_id", sort=True).agg(
            {"true_label": "first", **{c: "mean" for c in prob_cols}}
        )
        y_t = sub["true_label"].map(LABEL_TO_IDX).to_numpy()
        probs = sub[prob_cols].to_numpy()
        aucs = []
        for k, cname in enumerate(CLASS_NAMES):
            fpr, tpr, _ = roc_curve((y_t == k).astype(int), probs[:, k])
            roc_auc = auc(fpr, tpr)
            aucs.append(roc_auc)
            ax.plot(fpr, tpr, linewidth=1.6, label=f"{cname} ({roc_auc:.2f})")
        ax.plot([0, 1], [0, 1], "--", color="#888888", linewidth=1.0)
        ax.set_title(f"{mid}\nMacro AUC={np.mean(aucs):.3f}")
        ax.set_xlabel("FPR")
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=7.5)
        if mid == MODEL_ORDER[0]:
            ax.set_ylabel("TPR")
    fig.suptitle("Phase 8 Multiclass One-vs-Rest ROC Curves (3-Seed Mean OOF Probabilities, N=155)")
    fig.tight_layout()
    saved_paths.extend(_save_fig(fig, out_dir, "fig05_multiclass_roc_curves"))

    # 6. Multiclass Precision-Recall curves
    fig, axes = plt.subplots(1, 5, figsize=(17.0, 3.8), sharex=True, sharey=True)
    for ax, mid in zip(axes, MODEL_ORDER):
        sub = oof_df[oof_df["model_id"] == mid].groupby("patient_id", sort=True).agg(
            {"true_label": "first", **{c: "mean" for c in prob_cols}}
        )
        y_t = sub["true_label"].map(LABEL_TO_IDX).to_numpy()
        probs = sub[prob_cols].to_numpy()
        auprcs = []
        for k, cname in enumerate(CLASS_NAMES):
            prec, rec, _ = precision_recall_curve((y_t == k).astype(int), probs[:, k])
            ap = auc(rec, prec)
            auprcs.append(ap)
            ax.plot(rec, prec, linewidth=1.6, label=f"{cname} ({ap:.2f})")
        ax.set_title(f"{mid}\nMacro AP={np.mean(auprcs):.3f}")
        ax.set_xlabel("Recall")
        ax.grid(alpha=0.25)
        ax.legend(loc="lower left", fontsize=7.5)
        if mid == MODEL_ORDER[0]:
            ax.set_ylabel("Precision")
    fig.suptitle("Phase 8 One-vs-Rest Precision-Recall Curves (3-Seed Mean OOF Probabilities, N=155)")
    fig.tight_layout()
    saved_paths.extend(_save_fig(fig, out_dir, "fig06_precision_recall_curves"))

    # 7. Training efficiency comparison
    edf = efficiency_df.set_index("model_id").loc[MODEL_ORDER].reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    bars0 = axes[0].bar(x, edf["mean_total_train_sec_per_outer_fold"], color=COLORS, alpha=0.9)
    axes[0].set_xticks(x, MODEL_ORDER)
    axes[0].set_ylabel("Mean Train Time / Outer Fold (s)")
    axes[0].set_title("Training Time (Includes 12-Run Inner CV + Refit)")
    axes[0].grid(axis="y", alpha=0.3)
    for b, v in zip(bars0, edf["mean_total_train_sec_per_outer_fold"]):
        axes[0].text(b.get_x() + b.get_width() / 2.0, v * 1.02, f"{v:.2f}s", ha="center", va="bottom", fontsize=8.5)

    bars1 = axes[1].bar(x, edf["mean_inference_ms_per_patient"], color=COLORS, alpha=0.9)
    axes[1].set_xticks(x, MODEL_ORDER)
    axes[1].set_ylabel("Inference Latency (ms / patient)")
    axes[1].set_title("Cached Feature Head Inference Latency (CPU FP32)")
    axes[1].grid(axis="y", alpha=0.3)
    for b, v in zip(bars1, edf["mean_inference_ms_per_patient"]):
        axes[1].text(b.get_x() + b.get_width() / 2.0, v * 1.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    fig.suptitle("Phase 8 Computational Efficiency Across Baselines B01–B05")
    fig.tight_layout()
    saved_paths.extend(_save_fig(fig, out_dir, "fig07_training_efficiency"))

    # 8. Trainable parameters comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    params = edf["trainable_params"].to_numpy()
    bars = ax.bar(x, params, color=COLORS, alpha=0.9)
    ax.set_yscale("log")
    ax.axhline(planned_p01_params, color="#222222", linestyle="--", linewidth=1.2, label=f"Planned P01 budget ({planned_p01_params:,})")
    ax.set_xticks(x, MODEL_ORDER)
    ax.set_ylabel("Trainable Parameters (Log Scale)")
    ax.set_title("Trainable Parameter Counts (Frozen Triad-SwinB = 18.64M Untrained)")
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, params):
        ax.text(b.get_x() + b.get_width() / 2.0, v * 1.12, f"{int(v):,}", ha="center", va="bottom", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=8.5)
    saved_paths.extend(_save_fig(fig, out_dir, "fig08_trainable_parameters"))

    return saved_paths
