"""Generate publication-quality 300 DPI PNG + vector SVG figures for Phase 10.5 Q1 Strengthening."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RES_ROOT = PROJECT_ROOT / "results" / "phase_10_5"
P10_ROOT = PROJECT_ROOT / "results" / "phase_10"
FIG_DIR = PROJECT_ROOT / "figures" / "phase_10_5"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    }
)


def _save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def fig01_roi_mechanics_and_rescue() -> None:
    """Fig 1: Cardiac centroid shift across cohorts + per-patient rescues (Motion vs Static/Coarse)."""
    roi_sum = pd.read_csv(RES_ROOT / "wp1_mechanistic" / "roi_shift_and_geometry_summary.csv")
    rescue = pd.read_csv(RES_ROOT / "wp1_mechanistic" / "per_patient_rescue_analysis.csv")

    part_order = ["DEV_SEEN_POOL", "TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE", "OOD_NOVEL_PATH"]
    part_labels = ["DEV\n(n=155)", "TEST_SEEN\n(n=49)", "UNSEEN\nVENDOR\n(n=54)", "EXT_ACDC\n(n=90)", "OOD_NOVEL\n(n=122)"]
    sub = roi_sum[roi_sum["group_type"] == "partition"].set_index("group_value").loc[part_order]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # Panel A: Mean +/- IQR ROI shift & % > 30 mm
    ax = axes[0]
    x = np.arange(len(part_order))
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974"]
    bars = ax.bar(x, sub["shift_mean_mm"], color=colors, alpha=0.88, edgecolor="black", linewidth=0.6)
    ax.errorbar(
        x,
        sub["shift_median_mm"],
        yerr=[
            sub["shift_median_mm"] - sub["shift_iqr_low_mm"],
            sub["shift_iqr_high_mm"] - sub["shift_median_mm"],
        ],
        fmt="o",
        color="black",
        capsize=4,
        markersize=4,
        label="Median (IQR)",
    )
    for i, (b, pct) in enumerate(zip(bars, sub["pct_shift_gt_30mm"])):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 1.5,
            f"{b.get_height():.1f} mm\n({pct:.0f}% >30mm)",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold" if i == 2 else "normal",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(part_labels)
    ax.set_ylabel("Motion-Guided ROI Offset from Volume Center (mm)")
    ax.set_ylim(0, 56)
    ax.set_title("A. Mask-Free Cardiac Off-Centering Across Cohorts")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Per-patient Rescues vs Harms (C05b vs A6 Static & vs C01 Coarse)
    ax = axes[1]
    ev_parts = ["TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE"]
    ev_lbl = ["TEST_SEEN\n(n=49)", "UNSEEN VENDOR\n(n=54)", "EXT_ACDC\n(n=90)"]
    r_stat = rescue[rescue["comparison"] == "Motion_vs_Static_GAP_STD"].set_index("partition").loc[ev_parts]
    r_c01 = rescue[rescue["comparison"] == "Motion_vs_Coarse256"].set_index("partition").loc[ev_parts]

    xp = np.arange(len(ev_parts))
    w = 0.34
    ax.bar(xp - w / 2, r_stat["rescued_count"], width=w, color="#2A9D8F", label="Rescued (C05b vs Static A6)")
    ax.bar(xp - w / 2, -r_stat["harmed_count"], width=w, color="#E76F51", label="Harmed (C05b vs Static A6)")
    ax.bar(xp + w / 2, r_c01["rescued_count"], width=w, color="#264653", alpha=0.88, label="Rescued (C05b vs Coarse C01)")
    ax.bar(xp + w / 2, -r_c01["harmed_count"], width=w, color="#F4A261", alpha=0.90, label="Harmed (C05b vs Coarse C01)")
    ax.axhline(0, color="black", linewidth=0.9)

    for i in range(len(ev_parts)):
        net_s = int(r_stat["net_rescued"].iloc[i])
        net_c = int(r_c01["net_rescued"].iloc[i])
        ax.text(xp[i] - w / 2, r_stat["rescued_count"].iloc[i] + 1.0, f"Net\n+{net_s}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1D6F65")
        ax.text(xp[i] + w / 2, r_c01["rescued_count"].iloc[i] + 1.0, f"Net\n+{net_c}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#264653")

    ax.set_xticks(xp)
    ax.set_xticklabels(ev_lbl)
    ax.set_ylabel("Patients Rescued (+) / Harmed (-)")
    ax.set_ylim(-16, 52)
    ax.set_title("B. Per-Patient Classification Rescue by Motion ROI (C05b)")
    ax.legend(loc="upper left", frameon=False, fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    _save(fig, "fig01_roi_mechanics_and_rescue")


def fig02_unseen_vendor_shift_and_domain_dist() -> None:
    """Fig 2: Unseen-vendor DCM false-positive bias & feature-space centroid shift across cohorts."""
    vdec = pd.read_csv(RES_ROOT / "wp1_mechanistic" / "unseen_vendor_error_decomposition.csv")
    dshift = pd.read_csv(RES_ROOT / "wp1_mechanistic" / "feature_domain_shift_metrics.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # Panel A: DCM overprediction rate on Vendor C (GE, 0% true DCM) and Vendor D (Canon, 23.7% true DCM)
    ax = axes[0]
    models = [
        ("C01_GAP_4464__FrozenCV_L2_LogReg", "C01\n(Coarse)"),
        ("B05_Phase8_12ckpts", "B05\n(MLP)"),
        ("P01_Phase9_12ckpts", "P01\n(Adapter)"),
        ("A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg", "A6\n(Static160)"),
        ("C04_ROI_STD_4464__FrozenCV_L2_LogReg", "C04\n(Motion STD)"),
        ("C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg", "C05b\n(Motion GAP+STD)"),
    ]
    mids = [m[0] for m in models]
    mlbls = [m[1] for m in models]
    sub_c = vdec[(vdec["vendor_subset"] == "C") & (vdec["model_id"].isin(mids))].set_index("model_id").loc[mids]
    sub_d = vdec[(vdec["vendor_subset"] == "D") & (vdec["model_id"].isin(mids))].set_index("model_id").loc[mids]

    x = np.arange(len(models))
    w = 0.36
    ax.bar(x - w / 2, 100 * sub_c["pred_DCM_rate_minus_true_DCM_rate"], width=w, color="#E63946", alpha=0.85, label="Vendor C (Center 4, 0% true DCM)")
    ax.bar(x + w / 2, 100 * sub_d["pred_DCM_rate_minus_true_DCM_rate"], width=w, color="#457B9D", alpha=0.88, label="Vendor D (Center 5, 23.7% true DCM)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(mlbls, fontsize=8.3)
    ax.set_ylabel("Excess DCM Prediction Rate (Pred % - True %)")
    ax.set_title("A. Unseen-Vendor DCM Prior Collapse (n=54)")
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Feature-space centroid RMS z-shift from DEV
    ax = axes[1]
    reps = ["C01_GAP_4464", "A6_Mid160_GAP_STD_8928", "C05b_ROI_GAP_STD_8928", "C04_ROI_STD_4464"]
    rlbls = ["C01 (Coarse 256)", "A6 (Static 160)", "C05b (Motion GAP+STD)", "C04 (Motion STD)"]
    parts = ["TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE"]
    plbls = ["TEST_SEEN", "UNSEEN VENDOR", "EXT_ACDC"]
    rcolors = ["#8D99AE", "#E76F51", "#2A9D8F", "#264653"]

    xp = np.arange(len(parts))
    w = 0.19
    for idx, (r, rl, col) in enumerate(zip(reps, rlbls, rcolors)):
        sub = dshift[(dshift["representation"] == r) & (dshift["vendor_subset"] == "ALL")].set_index("partition").loc[parts]
        ax.bar(xp + (idx - 1.5) * w, sub["centroid_rms_z_shift"], width=w, color=col, label=rl)

    ax.set_xticks(xp)
    ax.set_xticklabels(plbls)
    ax.set_ylabel("Feature Centroid Shift from DEV (RMS z-score)")
    ax.set_title("B. Representation-Level Domain Shift Magnitude")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    _save(fig, "fig02_unseen_vendor_shift_and_domain_dist")


def fig03_exploratory_feature_space_ood() -> None:
    """Fig 3: Exploratory Post-Phase-10 OOD Dissociation (Softmax vs Mahalanobis vs Cosine-kNN vs PCA Residual)."""
    df_t = pd.read_csv(RES_ROOT / "wp2_feature_ood" / "feature_space_ood_results_triad.csv")
    cin_p = RES_ROOT / "wp2_feature_ood" / "feature_space_ood_results_cinema.csv"
    df = pd.concat([df_t, pd.read_csv(cin_p)], ignore_index=True) if cin_p.is_file() else df_t
    cin_sm_p = RES_ROOT / "wp4_cinema_j01" / "cinema_j01_softmax_ood_results.csv"
    if cin_sm_p.is_file():
        sm = pd.read_csv(cin_sm_p)
        sm = sm[
            (sm["model_id"] == "CineMA_motion192_GAP_STD__FrozenCV_L2_LogReg")
            & (sm["score_method"] == "Entropy")
        ].copy()
        if not sm.empty:
            sm["representation"] = "CineMA_motion192_GAP_STD"
            sm["ood_method"] = "Softmax_Entropy_R01_Ref"
            sm["auroc_ci_low"] = sm["auroc"]
            sm["auroc_ci_high"] = sm["auroc"]
            df = pd.concat([df, sm[["representation", "ood_method", "id_cohort", "ood_cohort", "auroc", "auroc_ci_low", "auroc_ci_high"]]], ignore_index=True)

    reps = ["C01_GAP_4464", "A6_Mid160_GAP_STD_8928", "C04_ROI_STD_4464", "C05b_ROI_GAP_STD_8928"]
    if "CineMA_motion192_GAP_STD" in df["representation"].unique():
        reps.append("CineMA_motion192_GAP_STD")
    short = {
        "C01_GAP_4464": "Triad\nC01",
        "A6_Mid160_GAP_STD_8928": "Triad\nA6 Static",
        "C04_ROI_STD_4464": "Triad\nC04 Motion",
        "C05b_ROI_GAP_STD_8928": "Triad\nC05b Motion",
        "CineMA_motion192_GAP_STD": "CineMA\nMotion192",
    }
    methods = [
        ("Softmax_Entropy_R01_Ref", "Softmax Entropy (R01)", "#8D99AE"),
        ("Mahalanobis_ClassCond", "Class-Cond. Mahalanobis", "#E76F51"),
        ("Cosine_kNN_10", "Cosine k-NN (k=10)", "#2A9D8F"),
        ("PCA_Subspace_Residual", "PCA Subspace Residual", "#264653"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5), sharey=True)
    panels = [
        (axes[0], "TEST_SEEN", "OOD_MNMS_62", "A. In-Domain Semantic OOD (M&Ms: TEST_SEEN vs OOD_MNMS)"),
        (axes[1], "EXT_ACDC_CORE", "OOD_ACDC_60", "B. External-Hospital OOD (ACDC: EXT_ACDC vs OOD_ACDC)"),
    ]
    x = np.arange(len(reps))
    w = 0.19
    for ax, id_c, ood_c, title in panels:
        sub = df[(df["id_cohort"] == id_c) & (df["ood_cohort"] == ood_c)]
        for mi, (mkey, mlbl, col) in enumerate(methods):
            vals, lo, hi = [], [], []
            for r in reps:
                row = sub[(sub["representation"] == r) & (sub["ood_method"] == mkey)]
                if row.empty:
                    vals.append(np.nan)
                    lo.append(0.0)
                    hi.append(0.0)
                else:
                    v = float(row["auroc"].iloc[0])
                    vals.append(v)
                    lo.append(max(0.0, v - float(row["auroc_ci_low"].iloc[0])))
                    hi.append(max(0.0, float(row["auroc_ci_high"].iloc[0]) - v))
            ax.bar(
                x + (mi - 1.5) * w,
                vals,
                width=w,
                color=col,
                label=mlbl,
                yerr=[lo, hi],
                capsize=2.5,
                error_kw={"lw": 0.8},
            )
        ax.axhline(0.5, color="black", linestyle="--", linewidth=0.9, alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([short[r] for r in reps])
        ax.set_ylim(0.20, 0.90)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("OOD Detection AUROC (with 95% Bootstrap CI)")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)

    fig.tight_layout()
    _save(fig, "fig03_exploratory_feature_space_ood")


def fig04_e04_limited_label_curves() -> None:
    """Fig 4: E04 Limited-Label Scarcity Curves (10%, 25%, 50%, 100% DEV labels)."""
    df_t = pd.read_csv(RES_ROOT / "wp3_limited_labels" / "e04_limited_label_summary_triad.csv")
    cin_p = RES_ROOT / "wp3_limited_labels" / "e04_limited_label_summary_cinema.csv"
    df = pd.concat([df_t, pd.read_csv(cin_p)], ignore_index=True) if cin_p.is_file() else df_t

    styles = [
        ("C01_GAP_4464", "Triad C01 (Coarse 256)", "#8D99AE", "--", "s"),
        ("A6_Mid160_GAP_STD_8928", "Triad A6 (Static 160)", "#E76F51", "-.", "^"),
        ("C04_ROI_STD_4464", "Triad C04 (Motion STD)", "#264653", "-", "o"),
        ("C05b_ROI_GAP_STD_8928", "Triad C05b (Motion GAP+STD)", "#2A9D8F", "-", "D"),
        ("CineMA_motion192_GAP_STD", "CineMA Motion192 (UKB 75k Ref)", "#7B2CBF", "-", "*"),
    ]
    cohorts = [
        ("DEV_SEEN_POOL_OOF", "A. DEV_SEEN_POOL (OOF, Confounded)"),
        ("TEST_SEEN", "B. TEST_SEEN (M&Ms Seen Vendors)"),
        ("TEST_UNSEEN_VENDOR", "C. TEST_UNSEEN_VENDOR (GE/Canon)"),
        ("EXT_ACDC_CORE", "D. EXT_ACDC_CORE (External Hospital)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2), sharex=True, sharey=True)
    for ax, (coh, title) in zip(axes.flat, cohorts):
        sub = df[df["cohort"] == coh]
        for rep, lbl, col, ls, mk in styles:
            rsub = sub[sub["representation"] == rep].sort_values("budget_pct")
            if rsub.empty:
                continue
            ax.plot(rsub["budget_pct"], rsub["bacc_mean"], color=col, linestyle=ls, marker=mk, markersize=6, linewidth=2.0, label=lbl)
            ax.fill_between(
                rsub["budget_pct"],
                rsub["bacc_mean"] - rsub["bacc_sd"],
                rsub["bacc_mean"] + rsub["bacc_sd"],
                color=col,
                alpha=0.14,
            )
        ax.axhline(1.0 / 3.0, color="gray", linestyle=":", linewidth=0.9)
        ax.set_title(title)
        ax.set_xticks([10, 25, 50, 100])
        ax.set_xticklabels(["10%\n(~12)", "25%\n(~29)", "50%\n(~58)", "100%\n(~116)"])
        ax.set_ylim(0.25, 0.85)
        ax.grid(alpha=0.25)

    axes[1, 0].set_xlabel("Labeled DEV Training Budget (% / patients per fold)")
    axes[1, 1].set_xlabel("Labeled DEV Training Budget (% / patients per fold)")
    axes[0, 0].set_ylabel("Balanced Accuracy (R01 Calibrated)")
    axes[1, 0].set_ylabel("Balanced Accuracy (R01 Calibrated)")
    axes[0, 0].legend(loc="lower right", frameon=True, framealpha=0.85, fontsize=8)

    fig.tight_layout()
    _save(fig, "fig04_e04_limited_label_curves")


def fig05_triad_vs_cinema_j01() -> None:
    """Fig 5: Head-to-Head Generalist Triad vs Domain-Specific Cardiac FM CineMA (J01)."""
    cin_cls_p = RES_ROOT / "wp4_cinema_j01" / "cinema_j01_classification_results.csv"
    if not cin_cls_p.is_file():
        return
    cin = pd.read_csv(cin_cls_p)
    cin = cin[cin["calibration_stage"] == "r01_calibrated"]
    p10 = pd.read_csv(P10_ROOT / "external_classification_results.csv")
    p10 = p10[p10["calibration_state"] == "calibrated_R01"]

    # Gather models to compare across TEST_SEEN, TEST_UNSEEN_VENDOR, EXT_ACDC_CORE
    rows = []
    triad_pick = [
        ("C01_GAP_4464__FrozenCV_L2_LogReg", "Triad C01\n(Coarse 256)"),
        ("A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg", "Triad A6\n(Static 160)"),
        ("C04_ROI_STD_4464__FrozenCV_L2_LogReg", "Triad C04\n(Motion STD)"),
        ("C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg", "Triad C05b\n(Motion GAP+STD)"),
    ]
    for mid, lbl in triad_pick:
        s = p10[p10["model_id"] == mid]
        for _, r in s.iterrows():
            rows.append(
                {
                    "label": lbl,
                    "partition": r["cohort"],
                    "bacc": float(r["balanced_accuracy"]),
                    "bacc_lo": float(r["bacc_ci_low"]),
                    "bacc_hi": float(r["bacc_ci_high"]),
                    "auroc": float(r["macro_auroc"]),
                    "ece": float(r["ece_15"]),
                }
            )
    cin_pick = [
        ("CineMA_motion192_GAP__FrozenCV_L2_LogReg", "CineMA Motion\n(GAP)"),
        ("CineMA_motion192_CLS_GAP__FrozenCV_L2_LogReg", "CineMA Motion\n(CLS+GAP)"),
        ("CineMA_motion192_GAP_STD__FrozenCV_L2_LogReg", "CineMA Motion\n(GAP+STD)"),
    ]
    for mid, lbl in cin_pick:
        s = cin[(cin["model_id"] == mid) & (cin["partition"] != "DEV_SEEN_POOL_OOF")]
        for _, r in s.iterrows():
            rows.append(
                {
                    "label": lbl,
                    "partition": r["partition"],
                    "bacc": float(r["balanced_accuracy"]),
                    "bacc_lo": float(r["bacc_ci_low"]),
                    "bacc_hi": float(r["bacc_ci_high"]),
                    "auroc": float(r["macro_auroc"]),
                    "ece": float(r["ece"]),
                }
            )
    df = pd.DataFrame(rows)
    labels = list(dict.fromkeys(df["label"].tolist()))
    parts = ["TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE"]
    p_cols = {"TEST_SEEN": "#457B9D", "TEST_UNSEEN_VENDOR": "#E76F51", "EXT_ACDC_CORE": "#2A9D8F"}
    p_lbls = {"TEST_SEEN": "TEST_SEEN (n=49)", "TEST_UNSEEN_VENDOR": "UNSEEN VENDOR (n=54)", "EXT_ACDC_CORE": "EXT_ACDC_CORE (n=90)"}

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    x = np.arange(len(labels))
    w = 0.25

    for pi, part in enumerate(parts):
        sub = df[df["partition"] == part].set_index("label").reindex(labels)
        axes[0].bar(
            x + (pi - 1) * w,
            sub["bacc"],
            width=w,
            color=p_cols[part],
            label=p_lbls[part],
            yerr=[np.maximum(0, sub["bacc"] - sub["bacc_lo"]), np.maximum(0, sub["bacc_hi"] - sub["bacc"])],
            capsize=2.5,
            error_kw={"lw": 0.8},
        )
        axes[1].bar(x + (pi - 1) * w, sub["auroc"], width=w, color=p_cols[part], label=p_lbls[part])

    axes[0].axhline(1 / 3, color="gray", linestyle="--", linewidth=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("Balanced Accuracy (95% Bootstrap CI)")
    axes[0].set_ylim(0.15, 0.95)
    axes[0].set_title("A. Generalist Triad (0 CMR Pretrain) vs CineMA (75k UKB CMR): BAcc")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].axhline(0.5, color="gray", linestyle="--", linewidth=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("Macro-AUROC (One-vs-Rest)")
    axes[1].set_ylim(0.45, 1.00)
    axes[1].set_title("B. Generalist Triad vs Domain-Specific CineMA: Macro-AUROC")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    _save(fig, "fig05_triad_vs_cinema_j01")


def main() -> None:
    fig01_roi_mechanics_and_rescue()
    fig02_unseen_vendor_shift_and_domain_dist()
    fig03_exploratory_feature_space_ood()
    fig04_e04_limited_label_curves()
    fig05_triad_vs_cinema_j01()
    files = sorted(FIG_DIR.glob("*"))
    print(f"Generated {len(files)} figure files under {FIG_DIR}:")
    for f in files:
        print(f"  {f.name} ({f.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
