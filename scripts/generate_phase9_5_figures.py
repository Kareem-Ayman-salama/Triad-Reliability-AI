"""Generate publication-quality 300 DPI PNG + SVG figures for Phase 9.5 under figures/phase_09_5/."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocessing import _reorient_and_map_zooms
from src.evaluation.calibration import compute_reliability_bins
from src.evaluation.metrics import CLASS_NAMES

LABEL_TO_INDEX = {c: i for i, c in enumerate(CLASS_NAMES)}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def make_fig01_confounding_and_probes(res_dir: Path, fig_dir: Path) -> None:
    manifest = pd.read_csv(PROJECT_ROOT / "FINAL_COHORT_MANIFEST.csv")
    dev = manifest[
        (manifest["record_level"] == "INDIVIDUAL_PUBLIC_PID")
        & (manifest["inclusion_status"] == "INCLUDED")
        & (manifest["frozen_partition"] == "DEV_SEEN_POOL")
    ]
    ct = pd.crosstab(dev["clinical_center"], dev["official_pathology"])[["NOR", "DCM", "HCM"]]
    probes = pd.read_csv(res_dir / "acquisition_probe_results.csv")
    meta = pd.read_csv(res_dir / "metadata_baselines.csv")
    sens = pd.read_csv(res_dir / "site_sensitivity_analysis.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Panel A: Site x Diagnosis Heatmap
    ax = axes[0]
    mat = ct.to_numpy(dtype=float)
    im = ax.imshow(mat, cmap="Blues", aspect="auto", vmin=0, vmax=34)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["NOR", "DCM", "HCM"], fontweight="bold")
    ax.set_yticks(range(3))
    ax.set_yticklabels(["Center 1\n(Siemens A, n=71)", "Center 2\n(Philips B, n=54)", "Center 3\n(Philips B, n=30)"])
    for i in range(3):
        for j in range(3):
            v = int(mat[i, j])
            ax.text(j, i, f"{v}", ha="center", va="center", fontsize=12, fontweight="bold", color="white" if v >= 18 else "#111111")
    ax.set_title("A. DEV_SEEN_POOL Site-Label Contingency\n(Cramér's V = 0.517, p < 0.0001)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Patients")

    # Panel B: Acquisition Probes vs Disease Classification & Permutation Controls
    ax = axes[1]
    p_center = probes[(probes["experiment"] == "E02_AcquisitionProbe") & (probes["target"] == "clinical_center_3class") & (probes["feature_set"] == "paired_4464")].iloc[0]
    p_vendor = probes[(probes["experiment"] == "E02_AcquisitionProbe") & (probes["target"] == "vendor_code_2class") & (probes["feature_set"] == "paired_4464")].iloc[0]
    p_dcm = probes[(probes["experiment"] == "E02_PathologyControlledSiteProbe") & (probes["subset"].str.startswith("DCM_only"))].iloc[0]
    p_hcm = probes[(probes["experiment"] == "E02_PathologyControlledSiteProbe") & (probes["subset"].str.startswith("HCM_only"))].iloc[0]
    p_unrest = probes[probes["experiment"] == "E02_PermutationControl_Unrestricted"].iloc[0]
    p_within = probes[probes["experiment"] == "E02_PermutationControl_WithinCenter"].iloc[0]
    m05 = meta[meta["model_id"] == "M05_Metadata_LogReg_Balanced"].iloc[0]
    c1_s = sens[sens["analysis"] == "E03_WithinCenter_Center1_3Class"].iloc[0]
    loco_s = sens[sens["analysis"] == "E03_LOCO_TrainPhilips_C2C3_TestSiemens_C1_3Class"].iloc[0]

    labels = [
        "Site Probe: Vendor (All 155)",
        "Site Probe: Center (All 155)",
        "DCM-only Site Probe (C1 vs C3)",
        "HCM-only Site Probe (C1 vs C2)",
        "Metadata-Only M05 (Zero Pixels)",
        "Unrestricted Perm. Null (Mean)",
        "Within-Center Perm. Null (Mean)",
        "Within-Center-1 Disease (3-Class)",
        "LOCO Philips→Siemens (3-Class)",
    ]
    vals = [
        p_vendor["balanced_accuracy"],
        p_center["balanced_accuracy"],
        p_dcm["balanced_accuracy"],
        p_hcm["balanced_accuracy"],
        m05["balanced_accuracy"],
        p_unrest["balanced_accuracy"],
        p_within["balanced_accuracy"],
        c1_s["balanced_accuracy"],
        loco_s["balanced_accuracy"],
    ]
    lows = [
        p_vendor["bacc_ci_low"],
        p_center["bacc_ci_low"],
        p_dcm["bacc_ci_low"],
        p_hcm["bacc_ci_low"],
        m05["bacc_ci_low"],
        p_unrest["bacc_ci_low"],
        p_within["bacc_ci_low"],
        c1_s["bacc_ci_low"],
        loco_s["bacc_ci_low"],
    ]
    highs = [
        p_vendor["bacc_ci_high"],
        p_center["bacc_ci_high"],
        p_dcm["bacc_ci_high"],
        p_hcm["bacc_ci_high"],
        m05["bacc_ci_high"],
        p_unrest["bacc_ci_high"],
        p_within["bacc_ci_high"],
        c1_s["bacc_ci_high"],
        loco_s["bacc_ci_high"],
    ]
    colors = ["#c0392b", "#c0392b", "#e67e22", "#e67e22", "#8e44ad", "#7f8c8d", "#95a5a6", "#2980b9", "#16a085"]

    y_pos = np.arange(len(labels))[::-1]
    err_lo = [max(0.0, v - l) for v, l in zip(vals, lows)]
    err_hi = [max(0.0, h - v) for v, h in zip(vals, highs)]
    ax.barh(y_pos, vals, xerr=[err_lo, err_hi], color=colors, alpha=0.88, capsize=3, height=0.65)
    ax.axvline(1 / 3, color="#333333", linestyle="--", linewidth=0.9, label="3-class chance (0.333)")
    ax.axvline(0.5260, color="#1f618d", linestyle=":", linewidth=1.2, label="Phase 8 B05 mean (0.526)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel("Balanced Accuracy (95% Bootstrap / Permutation Interval)")
    ax.set_title("B. Acquisition Confounding Probes & Generalization Sensitivity")
    for yp, v in zip(y_pos, vals):
        ax.text(min(v + 0.02, 0.96), yp, f"{v:.3f}", va="center", fontsize=8, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    _save_both(fig, fig_dir, "fig01_confounding_and_probes")


def make_fig02_model_landscape(res_dir: Path, fig_dir: Path) -> None:
    cal = pd.read_csv(res_dir / "calibration_results.csv")
    sub = cal[cal["calibration_state"] == "calibrated_R01"].copy()
    sub = sub.sort_values("balanced_accuracy", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    y_pos = np.arange(len(sub))
    colors = []
    for mid in sub["model_id"]:
        if "ORACLE_GT" in mid:
            colors.append("#27ae60")
        elif "Metadata" in mid:
            colors.append("#8e44ad")
        elif mid.startswith("P02") or mid.startswith("P03"):
            colors.append("#d35400")
        elif mid.startswith("CL_") or "Fixed_L2" in mid:
            colors.append("#2980b9")
        else:
            colors.append("#5d6d7e")

    err_lo = np.maximum(0.0, sub["balanced_accuracy"] - sub["bacc_ci_low"])
    err_hi = np.maximum(0.0, sub["bacc_ci_high"] - sub["balanced_accuracy"])
    ax.barh(y_pos, sub["balanced_accuracy"], xerr=[err_lo, err_hi], color=colors, alpha=0.88, capsize=3, height=0.66)
    ax.axvline(0.5397, color="#8e44ad", linestyle="--", linewidth=1.1, label="Metadata-Only M05 (0.540)")
    ax.axvline(1 / 3, color="#333333", linestyle=":", linewidth=0.9, label="Chance (0.333)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub["model_id"].str.replace("_NOT_DEPLOYABLE", " [ORACLE GT]", regex=False), fontsize=8.5)
    ax.set_xlim(0.25, 0.98)
    ax.set_xlabel("Pooled DEV_SEEN_POOL OOF Balanced Accuracy (10,000-Resample Stratified 95% CI)")
    ax.set_title("Phase 9.5 Full Model Landscape: Metadata vs Frozen Triad (Classical, Neural, ROI) vs Oracle Clinical Reference")
    for yp, (_, r) in zip(y_pos, sub.iterrows()):
        ax.text(
            min(r["bacc_ci_high"] + 0.012, 0.92),
            yp,
            f"BAcc={r['balanced_accuracy']:.3f} | AUC={r['macro_auroc']:.3f}",
            va="center",
            fontsize=7.8,
        )
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    _save_both(fig, fig_dir, "fig02_model_landscape")


def make_fig03_representation_and_roi_qc(res_dir: Path, fig_dir: Path) -> None:
    comp = pd.read_csv(res_dir / "preprocessing_comparison.csv")
    audit = pd.read_csv(res_dir / "c04_roi_audit.csv")

    fig = plt.figure(figsize=(13.0, 7.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1.0], hspace=0.38, wspace=0.25)

    # Panel A: Representation Comparison (LogReg vs MLP)
    ax_a = fig.add_subplot(gs[0, :2])
    reps = comp["representation_id"].unique().tolist()
    lr_vals = [float(comp[(comp["representation_id"] == r) & (comp["classifier"] == "Fixed_L2_LogReg")]["balanced_accuracy"].iloc[0]) for r in reps]
    mlp_vals = [float(comp[(comp["representation_id"] == r) & (comp["classifier"] == "Fixed_MLP_3seed")]["balanced_accuracy"].iloc[0]) for r in reps]
    x = np.arange(len(reps))
    w = 0.36
    ax_a.bar(x - w / 2, lr_vals, width=w, label="Fixed L2 LogReg", color="#2980b9", alpha=0.9)
    ax_a.bar(x + w / 2, mlp_vals, width=w, label="Fixed 3-Seed MLP", color="#e67e22", alpha=0.9)
    ax_a.axhline(0.5397, color="#8e44ad", linestyle="--", linewidth=1.0, label="Metadata M05 (0.540)")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([r.replace("_", "\n") for r in reps], fontsize=7.5)
    ax_a.set_ylim(0.30, 0.72)
    ax_a.set_ylabel("Balanced Accuracy")
    ax_a.set_title("A. Stage C Representation Comparison (DEV_SEEN_POOL)")
    ax_a.legend(fontsize=7.8, loc="upper right")

    # Panel B: Cardiac ROI Coverage Histogram (C04 Mask-Free vs Geometric Midpoint 160mm)
    ax_b = fig.add_subplot(gs[0, 2:])
    if "c04_min_heart_cov" in audit.columns:
        bins = np.linspace(0.5, 1.0, 26)
        ax_b.hist(audit["mid160_min_heart_cov"], bins=bins, alpha=0.55, color="#95a5a6", label=f"Midpoint 160mm (mean={audit['mid160_min_heart_cov'].mean():.3f})")
        ax_b.hist(audit["c04_min_heart_cov"], bins=bins, alpha=0.72, color="#16a085", label=f"C04 Cine-Motion ROI (mean={audit['c04_min_heart_cov'].mean():.3f})")
        ax_b.axvline(0.95, color="#c0392b", linestyle="--", linewidth=1.0, label="95% coverage threshold")
        ax_b.set_xlabel("Min(ED, ES) Ground-Truth Heart Volume Inside 160 mm Crop")
        ax_b.set_ylabel("Patients (N=155)")
        ax_b.set_title("B. Post-Hoc Cardiac ROI Coverage Audit (GT Never Used in Preprocessing)")
        ax_b.legend(fontsize=7.8, loc="upper left")

    # Panel C (bottom row): 4 representative patient mid-slice QC overlays
    raw_dir = PROJECT_ROOT / "data" / "raw" / "mnms_dev_raw"
    gt_dir = PROJECT_ROOT / "data" / "raw" / "mnms_dev_gt_audit_only"
    sample_rows = []
    for patho in ("DCM", "HCM", "NOR"):
        sub_p = audit[audit["official_pathology"] == patho]
        if not sub_p.empty:
            sample_rows.append(sub_p.iloc[0])
    # 4th panel: lowest-coverage patient for honest failure-mode transparency!
    if "c04_min_heart_cov" in audit.columns:
        sample_rows.append(audit.sort_values("c04_min_heart_cov", ascending=True).iloc[0])
    else:
        sample_rows.append(audit.iloc[-1])

    for col_i, rec in enumerate(sample_rows[:4]):
        ax_c = fig.add_subplot(gs[1, col_i])
        pid = str(rec["patient_id"])
        ed_i = int(rec["ed_frame_index"])
        im_r = nib.load(str(raw_dir / f"{pid}_sa.nii.gz"))
        zooms = tuple(float(z) for z in im_r.header.get_zooms()[:3])
        xfm = ornt_transform(io_orientation(im_r.affine), axcodes2ornt(("R", "A", "S")))
        ed_ras, ras_z = _reorient_and_map_zooms(np.asarray(im_r.dataobj[..., ed_i], dtype=np.float32), zooms, xfm)
        c_mm = json.loads(rec["center_ras_mm"])
        # Pick through-plane (coarsest spacing) mid-slice
        short_ax = int(np.argmax(ras_z))
        other_ax = [i for i in range(3) if i != short_ax]
        mid_k = int(round(c_mm[short_ax] / ras_z[short_ax]))
        mid_k = max(0, min(ed_ras.shape[short_ax] - 1, mid_k))
        sl_img = np.take(ed_ras, mid_k, axis=short_ax)
        p1, p99 = np.percentile(sl_img, [1, 99])
        ax_c.imshow(sl_img.T, cmap="gray", origin="lower", vmin=p1, vmax=max(p99, p1 + 1e-3), aspect="auto")

        gt_p = gt_dir / f"{pid}_sa_gt.nii.gz"
        if gt_p.is_file():
            im_g = nib.load(str(gt_p))
            gt_ras, _ = _reorient_and_map_zooms(np.asarray(im_g.dataobj[..., ed_i], dtype=np.float32), zooms, xfm)
            sl_gt = np.take(gt_ras, mid_k, axis=short_ax)
            ax_c.contour((sl_gt > 0.5).T, levels=[0.5], colors=["#2ecc71"], linewidths=1.2)

        # Draw 160 mm C04 crop box in pixel coords
        cx = c_mm[other_ax[0]] / ras_z[other_ax[0]]
        cy = c_mm[other_ax[1]] / ras_z[other_ax[1]]
        wx = 160.0 / ras_z[other_ax[0]]
        wy = 160.0 / ras_z[other_ax[1]]
        rect = patches.Rectangle((cx - wx / 2, cy - wy / 2), wx, wy, linewidth=1.6, edgecolor="#e74c3c", facecolor="none")
        ax_c.add_patch(rect)
        cov_txt = f"cov={rec['c04_min_heart_cov']:.2f}" if "c04_min_heart_cov" in rec else ""
        tag = "Lowest-Cov QC" if col_i == 3 else f"{rec['official_pathology']}"
        ax_c.set_title(f"{pid} ({tag})\n{cov_txt}", fontsize=8.5)
        ax_c.set_xticks([])
        ax_c.set_yticks([])

    _save_both(fig, fig_dir, "fig03_representation_and_roi_qc")


def make_fig04_calibration_and_reliability(res_dir: Path, fig_dir: Path) -> None:
    cal = pd.read_csv(res_dir / "calibration_results.csv")
    # Pick key deployable models for ECE bin sensitivity + before/after bar comparison
    key_models = [m for m in cal["model_id"].unique() if "ORACLE" not in m and "Metadata" not in m][:8]

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))

    # Panel A: Uncalibrated vs Calibrated R01 ECE & Adaptive ECE
    ax = axes[0]
    sub_u = cal[(cal["calibration_state"] == "uncalibrated") & (cal["model_id"].isin(key_models))].set_index("model_id").loc[key_models]
    sub_c = cal[(cal["calibration_state"] == "calibrated_R01") & (cal["model_id"].isin(key_models))].set_index("model_id").loc[key_models]
    x = np.arange(len(key_models))
    w = 0.26
    ax.bar(x - w, sub_u["ece_15"], width=w, color="#c0392b", alpha=0.85, label="Uncalibrated ECE (15 bins)")
    ax.bar(x, sub_c["ece_15"], width=w, color="#2980b9", alpha=0.90, label="R01 Calibrated ECE (15 bins)")
    ax.bar(x + w, sub_c["adaptive_ece_15"], width=w, color="#16a085", alpha=0.90, label="R01 Adaptive ECE (15 equal-mass)")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("__paired_4464", "").replace("_", "\n") for m in key_models], fontsize=7.2)
    ax.set_ylabel("Calibration Error (Lower is Better)")
    ax.set_title("A. Fair Calibration Comparison Across All Model Families")
    ax.legend(fontsize=8.0)

    # Panel B: ECE Bin Sensitivity (5, 10, 15, 20 bins) for calibrated models
    ax = axes[1]
    bins_x = [5, 10, 15, 20]
    for mid in key_models[:6]:
        r = sub_c.loc[mid]
        vals = [r["ece_5"], r["ece_10"], r["ece_15"], r["ece_20"]]
        ax.plot(bins_x, vals, marker="o", linewidth=1.8, label=mid.replace("__paired_4464", ""))
    ax.set_xticks(bins_x)
    ax.set_xlabel("Number of Equal-Width Confidence Bins")
    ax.set_ylabel("Calibrated ECE (R01)")
    ax.set_title("B. ECE Sensitivity Across Bin Counts (5, 10, 15, 20)")
    ax.legend(fontsize=7.6, loc="upper left")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    _save_both(fig, fig_dir, "fig04_calibration_and_reliability")


def make_fig05_selective_and_forest(res_dir: Path, fig_dir: Path) -> None:
    sel = pd.read_csv(res_dir / "selective_prediction.csv")
    stats = pd.read_csv(res_dir / "statistical_comparisons.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel A: Risk-Coverage Curves (calibrated MSP)
    ax = axes[0]
    sub_s = sel[(sel["calibration_state"] == "calibrated_R01") & (sel["score_mode"] == "msp")]
    pick = [m for m in ["B05", "P01", "P02_SharedPhase_LowRank_C01", "P03_MultiStat_CardiacROI_Adapter", "CL_L2_LogReg__paired_4464", "ORACLE_GT_Clin_L2_LogReg_NOT_DEPLOYABLE"] if m in sub_s["model_id"].unique()]
    for mid in pick:
        df_m = sub_s[sub_s["model_id"] == mid].sort_values("target_coverage", ascending=False)
        aurc = float(df_m["aurc"].iloc[0])
        lbl = mid.replace("_NOT_DEPLOYABLE", " [ORACLE]").replace("__paired_4464", "")
        ls = "--" if "ORACLE" in mid else "-"
        ax.plot(df_m["target_coverage"] * 100, df_m["selective_risk"], marker="o", linestyle=ls, linewidth=1.8, label=f"{lbl} (AURC={aurc:.3f})")
    ax.invert_xaxis()
    ax.set_xlabel("Retained Coverage (%)")
    ax.set_ylabel("Selective Risk (1 - Accuracy; Lower is Better)")
    ax.set_title("A. Risk-Coverage Curves (R01-Calibrated MSP)")
    ax.legend(fontsize=7.4, loc="lower left")
    ax.grid(alpha=0.25)

    # Panel B: Paired Bootstrap Difference Forest Plot (Delta BAcc)
    ax = axes[1]
    st_plot = stats[~stats["comparison_id"].str.contains("_Cal_vs_")].copy().reset_index(drop=True)
    y_pos = np.arange(len(st_plot))[::-1]
    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0)
    for yp, (_, r) in zip(y_pos, st_plot.iterrows()):
        d = r["delta_bacc"]
        lo = r["delta_bacc_ci_low"]
        hi = r["delta_bacc_ci_high"]
        sig = r["p_bacc_holm"] < 0.05
        col = "#27ae60" if (sig and d > 0) else ("#c0392b" if (sig and d < 0) else "#34495e")
        ax.errorbar(d, yp, xerr=[[max(0.0, d - lo)], [max(0.0, hi - d)]], fmt="o", color=col, capsize=3, markersize=5.5, linewidth=1.6)
        ax.text(hi + 0.012, yp, f"{d:+.3f} (p_H={r['p_bacc_holm']:.3f})", va="center", fontsize=7.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(st_plot["comparison_id"].str.replace("_", " "), fontsize=8.0)
    ax.set_xlim(-0.22, 0.56)
    ax.set_xlabel("Paired Δ Balanced Accuracy (95% Stratified Bootstrap CI, 10,000 Resamples)")
    ax.set_title("B. Paired Statistical Comparisons (Holm-Bonferroni Adjusted)")
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    _save_both(fig, fig_dir, "fig05_selective_and_forest")


def main() -> None:
    res_dir = PROJECT_ROOT / "results" / "phase_09_5"
    fig_dir = PROJECT_ROOT / "figures" / "phase_09_5"
    make_fig01_confounding_and_probes(res_dir, fig_dir)
    make_fig02_model_landscape(res_dir, fig_dir)
    make_fig03_representation_and_roi_qc(res_dir, fig_dir)
    make_fig04_calibration_and_reliability(res_dir, fig_dir)
    make_fig05_selective_and_forest(res_dir, fig_dir)
    print(f"[Figures] Saved 5 PNG+SVG figure pairs to {fig_dir}", flush=True)


if __name__ == "__main__":
    main()
