"""Publication-quality figure generation for Phase 9 (PNG 300 DPI + SVG)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from src.evaluation.calibration import compute_reliability_bins
from src.models.baselines import CLASS_NAMES, LABEL_TO_IDX


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_p = out_dir / f"{stem}.png"
    svg_p = out_dir / f"{stem}.svg"
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    fig.savefig(svg_p, bbox_inches="tight")
    plt.close(fig)
    return [str(png_p), str(svg_p)]


def _draw_architecture_diagram(out_dir: Path) -> list[str]:
    fig, ax = plt.subplots(figsize=(11.5, 4.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    boxes = [
        (0.2, 1.3, 1.8, 1.8, "#e8eef5", "Frozen Triad\nSwinB-SimMIM\nED & ES Stages\n[48,96,192,384,768]"),
        (2.3, 1.3, 1.7, 1.8, "#dcebe2", "Per-Stage Shared\nLayerNorm_s(C_s)\n+ [ED, ES, ES-ED]\n-> 64-d Projections"),
        (4.3, 1.3, 1.8, 1.8, "#fce8d5", "Adaptive 3-Way\nPhase Gate w_phase\n(320-d Tokens)"),
        (6.4, 1.3, 1.7, 1.8, "#f7d9d9", "Adaptive 5-Way\nStage Gate w_stage\n(320-d Fused z)"),
        (8.4, 1.3, 1.8, 1.8, "#e6dff2", "Pre-LN Residual\nBottleneck (r=120)\nh = z + gamma*f(z)\nLinear(320, 3)"),
        (10.5, 1.3, 1.3, 1.8, "#f2efe4", "R01 Scaler\n(Inner-OOF T*)\nNOR/DCM/HCM\n(372,976 params)"),
    ]
    for x0, y0, w, h, color, txt in boxes:
        rect = patches.FancyBboxPatch(
            (x0, y0), w, h, boxstyle="round,pad=0.06,rounding_size=0.1",
            facecolor=color, edgecolor="#333333", linewidth=1.2,
        )
        ax.add_patch(rect)
        ax.text(x0 + w / 2.0, y0 + h / 2.0, txt, ha="center", va="center", fontsize=8.3)

    arrows = [(2.0, 2.3), (4.0, 4.3), (6.1, 6.4), (8.1, 8.4), (10.2, 10.5)]
    for x_start, x_end in arrows:
        ax.annotate("", xy=(x_end, 2.2), xytext=(x_start, 2.2), arrowprops=dict(arrowstyle="->", lw=1.4, color="#333333"))

    ax.set_title("P01 — Phase-Aware Multi-Scale Gated Residual Adapter Architecture (Frozen Triad-SwinB-SimMIM)", fontsize=10.5)
    return _save(fig, out_dir, "fig01_p01_architecture")


def generate_phase9_figures(
    *,
    phase8_summary_df: pd.DataFrame,
    phase9_summary_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    phase8_oof_df: pd.DataFrame,
    phase9_oof_df: pd.DataFrame,
    efficiency_df: pd.DataFrame,
    phase8_eff_df: pd.DataFrame,
    figures_dir: str | Path,
) -> list[str]:
    """Generate all 9 Phase 9 publication figures (PNG 300 DPI + SVG)."""
    out_dir = Path(figures_dir)
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#444444"})
    saved: list[str] = []

    saved.extend(_draw_architecture_diagram(out_dir))

    # 2. Baseline (B01-B05) vs P01 + P01+R01 comparison
    b_sub = phase8_summary_df.set_index("model_id").loc[["B01", "B02", "B03", "B04", "B05"]].reset_index()
    p01_raw = phase9_summary_df[(phase9_summary_df["model_id"] == "P01") & (phase9_summary_df["variant"] == "uncalibrated")].iloc[0]
    p01_cal = phase9_summary_df[(phase9_summary_df["model_id"] == "P01") & (phase9_summary_df["variant"] == "calibrated_R01")].iloc[0]

    labels_cmp = ["B01", "B02", "B03", "B04", "B05", "P01 (Raw)", "P01 (+R01)"]
    bacc_vals = list(b_sub["balanced_accuracy_mean"]) + [float(p01_raw["balanced_accuracy_mean"]), float(p01_cal["balanced_accuracy_mean"])]
    bacc_lo = list(b_sub["balanced_accuracy_mean"] - b_sub["balanced_accuracy_ci_low"]) + [
        float(p01_raw["balanced_accuracy_mean"] - p01_raw["balanced_accuracy_ci_low"]),
        float(p01_cal["balanced_accuracy_mean"] - p01_cal["balanced_accuracy_ci_low"]),
    ]
    bacc_hi = list(b_sub["balanced_accuracy_ci_high"] - b_sub["balanced_accuracy_mean"]) + [
        float(p01_raw["balanced_accuracy_ci_high"] - p01_raw["balanced_accuracy_mean"]),
        float(p01_cal["balanced_accuracy_ci_high"] - p01_cal["balanced_accuracy_mean"]),
    ]
    f1_vals = list(b_sub["macro_f1_mean"]) + [float(p01_raw["macro_f1_mean"]), float(p01_cal["macro_f1_mean"])]
    colors_cmp = ["#7f8c8d", "#7f8c8d", "#7f8c8d", "#5d8aa8", "#c0392b", "#1f618d", "#117a65"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    x = np.arange(len(labels_cmp))
    for ax, vals, title, ylbl in [
        (axes[0], bacc_vals, "Balanced Accuracy (Primary Metric, 95% CI)", "Balanced Accuracy"),
        (axes[1], f1_vals, "Macro-F1 (Mean Across 3 Seeds)", "Macro-F1"),
    ]:
        kwargs = {"yerr": [bacc_lo, bacc_hi], "capsize": 3.5} if title.startswith("Balanced") else {}
        bars = ax.bar(x, vals, color=colors_cmp, alpha=0.92, **kwargs)
        ax.set_xticks(x, labels_cmp, rotation=20, ha="right")
        ax.set_ylim(0.0, 0.85)
        ax.set_ylabel(ylbl)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Phase 9 Baselines (B01–B05) vs Proposed P01 (DEV_SEEN_POOL, N=155)")
    fig.tight_layout()
    saved.extend(_save(fig, out_dir, "fig02_baseline_vs_p01"))

    # 3. Controlled ablation comparison (P01, A01, A02, A03 + B05 ref)
    abl_order = ["P01", "A01", "A02", "A03"]
    p9_uncal = phase9_summary_df[phase9_summary_df["variant"] == "uncalibrated"].set_index("model_id").loc[abl_order]
    b05_row = phase8_summary_df.set_index("model_id").loc["B05"]
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    xa = np.arange(len(abl_order))
    w = 0.25
    ax.bar(xa - w, p9_uncal["balanced_accuracy_mean"], width=w, label="Balanced Accuracy", color="#1f618d")
    ax.bar(xa, p9_uncal["macro_f1_mean"], width=w, label="Macro-F1", color="#2e86c1")
    ax.bar(xa + w, p9_uncal["macro_auroc_mean"], width=w, label="Macro-AUROC", color="#117a65")
    ax.axhline(float(b05_row["balanced_accuracy_mean"]), color="#c0392b", linestyle="--", linewidth=1.1, label=f"B05 BAcc ({b05_row['balanced_accuracy_mean']:.3f})")
    ax.axhline(float(b05_row["macro_auroc_mean"]), color="#a93226", linestyle=":", linewidth=1.1, label=f"B05 AUROC ({b05_row['macro_auroc_mean']:.3f})")
    ax.set_xticks(xa, ["P01 (Full)", "A01 (No Gate)", "A02 (No Diff)", "A03 (Stage4)"])
    ax.set_ylim(0.0, 0.85)
    ax.set_ylabel("Score (Mean Across 3 Seeds)")
    ax.set_title("Phase 9 Controlled Ablations vs Full P01 and B05 Comparator")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    saved.extend(_save(fig, out_dir, "fig03_ablation_comparison"))

    # 4. Per-class performance (P01, A01-A03, plus B05 overlay line)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), sharey=True)
    for ax_i, (col, title) in enumerate([("f1_score_mean", "Per-Class F1-Score"), ("sensitivity_mean", "Per-Class Sensitivity")]):
        ax = axes[ax_i]
        for ci, cname in enumerate(CLASS_NAMES):
            sub = per_class_df[
                (per_class_df["class_name"] == cname) & (per_class_df["variant"] == "uncalibrated")
            ].set_index("model_id").loc[abl_order]
            ax.bar(xa + (ci - 1) * 0.25, sub[col], width=0.25, label=cname, alpha=0.9)
        ax.set_xticks(xa, abl_order)
        ax.set_ylim(0.0, 0.9)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        if ax_i == 0:
            ax.set_ylabel("Score")
            ax.legend(title="Class", fontsize=8)
    fig.suptitle("Phase 9 Per-Class F1 & Sensitivity Across NOR, DCM, and HCM (3-Seed Mean)")
    fig.tight_layout()
    saved.extend(_save(fig, out_dir, "fig04_per_class_performance"))

    # 5. Confusion matrices (B05 vs P01 vs A01-A03, pooled across 3 seeds N=465)
    cm_models = ["B05", "P01", "A01", "A02", "A03"]
    fig, axes = plt.subplots(1, 5, figsize=(16.5, 3.6))
    for ax, mid in zip(axes, cm_models):
        sub = phase8_oof_df[phase8_oof_df["model_id"] == "B05"] if mid == "B05" else phase9_oof_df[phase9_oof_df["model_id"] == mid]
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
        if mid == cm_models[0]:
            ax.set_ylabel("True Label")
    fig.suptitle("Phase 9 Pooled OOF Confusion Matrices (B05 vs P01 & Ablations, 3 Seeds N=465)")
    fig.tight_layout()
    saved.extend(_save(fig, out_dir, "fig05_confusion_matrices"))

    # 6. ROC and Precision-Recall curves (P01 vs B05 3-seed mean probabilities)
    pcols = ["probability_NOR", "probability_DCM", "probability_HCM"]
    p01_ens = phase9_oof_df[phase9_oof_df["model_id"] == "P01"].groupby("patient_id", sort=True).agg(
        {"true_label": "first", **{c: "mean" for c in pcols}}
    )
    b05_ens = phase8_oof_df[phase8_oof_df["model_id"] == "B05"].groupby("patient_id", sort=True).agg(
        {"true_label": "first", **{c: "mean" for c in pcols}}
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for k, cname in enumerate(CLASS_NAMES):
        yp = p01_ens["true_label"].map(LABEL_TO_IDX).to_numpy()
        yb = b05_ens["true_label"].map(LABEL_TO_IDX).to_numpy()
        fpr_p, tpr_p, _ = roc_curve((yp == k).astype(int), p01_ens[pcols[k]].to_numpy())
        fpr_b, tpr_b, _ = roc_curve((yb == k).astype(int), b05_ens[pcols[k]].to_numpy())
        axes[0].plot(fpr_p, tpr_p, linewidth=1.8, label=f"P01 {cname} ({auc(fpr_p, tpr_p):.2f})")
        axes[0].plot(fpr_b, tpr_b, linewidth=1.1, linestyle="--", label=f"B05 {cname} ({auc(fpr_b, tpr_b):.2f})")

        pr_p, rc_p, _ = precision_recall_curve((yp == k).astype(int), p01_ens[pcols[k]].to_numpy())
        pr_b, rc_b, _ = precision_recall_curve((yb == k).astype(int), b05_ens[pcols[k]].to_numpy())
        axes[1].plot(rc_p, pr_p, linewidth=1.8, label=f"P01 {cname} ({auc(rc_p, pr_p):.2f})")
        axes[1].plot(rc_b, pr_b, linewidth=1.1, linestyle="--", label=f"B05 {cname} ({auc(rc_b, pr_b):.2f})")

    axes[0].plot([0, 1], [0, 1], ":", color="#888888")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("One-vs-Rest ROC (P01 vs B05)")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(alpha=0.25)

    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("One-vs-Rest Precision-Recall (P01 vs B05)")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(alpha=0.25)
    fig.suptitle("Phase 9 3-Seed Mean OOF ROC and Precision-Recall Curves (DEV_SEEN_POOL, N=155)")
    fig.tight_layout()
    saved.extend(_save(fig, out_dir, "fig06_roc_pr_curves"))

    # 7. Gate distributions for P01 (phase weights & stage weights)
    p01_oof = phase9_oof_df[phase9_oof_df["model_id"] == "P01"]
    stage_cols = [f"stage_gate_{s}" for s in range(5)]
    ed_cols = [f"phase_gate_s{s}_ED" for s in range(5)]
    es_cols = [f"phase_gate_s{s}_ES" for s in range(5)]
    df_cols = [f"phase_gate_s{s}_DIFF" for s in range(5)]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    stage_means = [p01_oof[c].mean() for c in stage_cols]
    stage_stds = [p01_oof[c].std() for c in stage_cols]
    xs = np.arange(5)
    axes[0].bar(xs, stage_means, yerr=stage_stds, capsize=4, color="#2e86c1", alpha=0.9)
    axes[0].axhline(0.2, color="#444444", linestyle="--", linewidth=1.0, label="Uniform prior (0.20)")
    axes[0].set_xticks(xs, ["S0 (48)", "S1 (96)", "S2 (192)", "S3 (384)", "S4 (768)"])
    axes[0].set_ylim(0.0, 0.5)
    axes[0].set_ylabel("Stage Gate Weight")
    axes[0].set_title("P01 Learned Stage Gate Distribution")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    w_p = 0.25
    axes[1].bar(xs - w_p, [p01_oof[c].mean() for c in ed_cols], width=w_p, label="ED")
    axes[1].bar(xs, [p01_oof[c].mean() for c in es_cols], width=w_p, label="ES")
    axes[1].bar(xs + w_p, [p01_oof[c].mean() for c in df_cols], width=w_p, label="ES - ED")
    axes[1].axhline(1.0 / 3.0, color="#444444", linestyle="--", linewidth=1.0, label="Uniform (0.333)")
    axes[1].set_xticks(xs, [f"Stage {s}" for s in range(5)])
    axes[1].set_ylim(0.0, 0.65)
    axes[1].set_ylabel("Phase Gate Weight")
    axes[1].set_title("P01 Learned Phase Gate Distribution per Stage")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    fig.suptitle("Exploratory Gating Weights Across All P01 OOF Predictions (N=465)")
    fig.tight_layout()
    saved.extend(_save(fig, out_dir, "fig07_gate_distributions"))

    # 8. Reliability diagrams: B05 vs P01 uncalibrated vs P01 + R01
    cal_cols = ["cal_prob_NOR", "cal_prob_DCM", "cal_prob_HCM"]
    p01_cal_ens = phase9_oof_df[phase9_oof_df["model_id"] == "P01"].groupby("patient_id", sort=True).agg(
        {"true_label": "first", **{c: "mean" for c in cal_cols}}
    )
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration")
    for label_txt, ens_df, cols, marker, col_hex in [
        ("B05 (Uncalibrated)", b05_ens, pcols, "s", "#c0392b"),
        ("P01 (Uncalibrated)", p01_ens, pcols, "o", "#2980b9"),
        ("P01 (+R01 Inner-OOF T-Scaled)", p01_cal_ens, cal_cols, "^", "#117a65"),
    ]:
        bins = compute_reliability_bins(
            ens_df["true_label"].map(LABEL_TO_IDX).to_numpy(),
            ens_df[cols].to_numpy(),
            n_bins=10,
        )
        valid = [i for i, c in enumerate(bins["bin_counts"]) if c > 0]
        confs = [bins["bin_confidences"][i] for i in valid]
        accs = [bins["bin_accuracies"][i] for i in valid]
        ax.plot(confs, accs, marker=marker, linewidth=1.6, color=col_hex, label=label_txt)
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Phase 9 Reliability Diagram (3-Seed Mean OOF, N=155)")
    ax.set_xlim(0.25, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    saved.extend(_save(fig, out_dir, "fig08_reliability_diagrams"))

    # 9. Parameter count & CPU training efficiency comparison
    b04_b05 = phase8_eff_df[phase8_eff_df["model_id"].isin(["B04", "B05"])]
    comb_eff = pd.concat([b04_b05, efficiency_df], ignore_index=True)
    order_eff = ["B04", "B05", "P01", "A01", "A02", "A03"]
    edf = comb_eff.set_index("model_id").loc[order_eff].reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    xe = np.arange(len(order_eff))
    c_eff = ["#5d8aa8", "#c0392b", "#1f618d", "#16a085", "#d35400", "#7f8c8d"]
    b1 = axes[0].bar(xe, edf["trainable_params"], color=c_eff, alpha=0.92)
    axes[0].set_yscale("log")
    axes[0].set_xticks(xe, order_eff)
    axes[0].set_ylabel("Trainable Parameters (Log Scale)")
    axes[0].set_title("Trainable Parameter Matching (P01 vs B05 = 0.009%)")
    axes[0].grid(axis="y", alpha=0.3)
    for bar, v in zip(b1, edf["trainable_params"]):
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, v * 1.12, f"{int(v):,}", ha="center", va="bottom", fontsize=7.5)

    b2 = axes[1].bar(xe, edf["mean_total_train_sec_per_outer_fold"], color=c_eff, alpha=0.92)
    axes[1].set_xticks(xe, order_eff)
    axes[1].set_ylabel("Mean Train Time / Outer Fold (s)")
    axes[1].set_title("CPU FP32 Training Efficiency (12 Inner CV + Refit)")
    axes[1].grid(axis="y", alpha=0.3)
    for bar, v in zip(b2, edf["mean_total_train_sec_per_outer_fold"]):
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, v * 1.02, f"{v:.1f}s", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Phase 9 Parameter Capacity and Computational Efficiency")
    fig.tight_layout()
    saved.extend(_save(fig, out_dir, "fig09_efficiency_parameters"))

    return saved
