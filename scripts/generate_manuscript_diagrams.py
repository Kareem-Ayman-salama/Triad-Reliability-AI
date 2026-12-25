"""Generate two high-impact visual figures for Medical Image Analysis submission:
1. fig1_methodology_block_diagram.png/.svg — Clean academic end-to-end architecture & locked evaluation block diagram.
2. fig2_qualitative_cmr_roi_examples.png/.svg — De-identified real CMR slices comparing static 160 mm vs. mask-free 4D cine motion-guided ROI + motion energy heatmaps.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import zoom as ndi_zoom

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase9_5.representation import localize_cardiac_roi_mask_free

OUT_DIR = PROJECT_ROOT / "manuscript" / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#333333",
        "figure.dpi": 150,
    }
)


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str = "#FAFAFA",
    ec: str = "#222222",
    lw: float = 1.05,
    title_size: float = 8.0,
    body_size: float = 6.9,
    title_color: str = "#000000",
    ls: str = "-",
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=2,
    )
    ax.add_patch(patch)
    if body:
        # Place title cleanly near top with dedicated header divider line
        ty = y + h - 0.032
        ax.text(
            x + w / 2,
            ty,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=3,
        )
        ax.plot([x + 0.008, x + w - 0.008], [ty - 0.022, ty - 0.022], color="#CCCCCC", linewidth=0.6, zorder=3)
        ax.text(
            x + w / 2,
            y + (h - 0.056) / 2,
            body,
            ha="center",
            va="center",
            fontsize=body_size,
            color="#1A1A1A",
            linespacing=1.32,
            zorder=3,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            linespacing=1.25,
            zorder=3,
        )


def _arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = "#222222",
    lw: float = 1.05,
    ls: str = "-",
    rad: float = 0.0,
) -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5.0,head_width=2.8",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=4,
    )
    ax.add_patch(arr)


def generate_methodology_block_diagram() -> None:
    """Create a crisp, pure classic monochrome Elsevier MedIA architectural block diagram."""
    fig, ax = plt.subplots(figsize=(14.0, 6.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Stage headers (classic black/gray journal style)
    stages = [
        (0.010, 0.160, "1. RAW 4D CMR INPUT"),
        (0.194, 0.210, "2. MASK-FREE LOCALIZATION"),
        (0.428, 0.222, "3. FROZEN 3D FM ENCODERS"),
        (0.674, 0.152, "4. DEV-ONLY FITTING"),
        (0.848, 0.142, "5. LOCKED EVAL (v3.1)"),
    ]
    for sx, sw, slbl in stages:
        ax.add_patch(
            Rectangle((sx, 0.92), sw, 0.052, facecolor="#ECECEC", edgecolor="#222222", linewidth=0.9, zorder=1)
        )
        ax.text(sx + sw / 2, 0.946, slbl, ha="center", va="center", fontsize=7.4, fontweight="bold", color="#000000")

    # Clean vertical stage dividers
    for dx in [0.182, 0.416, 0.662, 0.837]:
        ax.plot([dx, dx], [0.055, 0.905], color="#CCCCCC", linestyle="--", linewidth=0.75, zorder=0)

    # --- STAGE 1 ---
    _box(
        ax, 0.012, 0.55, 0.156, 0.32,
        "Uncropped 4D Cine MRI",
        "I(x, y, z, t)\nM&Ms + ACDC (N = 470)\n940 ED/ES volumes\nZero GT masks used\n150/150 ACDC SHA parity",
        fc="#FFFFFF", ec="#000000", lw=1.35,
    )
    _box(
        ax, 0.012, 0.09, 0.156, 0.34,
        "Shortcut Controls",
        "Acquisition Metadata\n(Vendor + Center OHE)\n\nHeader Geometry (5f)\n(Spacing, FOV, Slices)\n\n940-Vol Voxel Dedup",
        fc="#F7F7F7", ec="#555555", ls="--",
    )

    # --- STAGE 2 ---
    _box(
        ax, 0.200, 0.56, 0.198, 0.32,
        "4D Motion-Guided ROI",
        "M(x,y,z) = 0.6·σ_t + 0.4·|ES−ED|\n12 mm Gaussian × Central Prior\nTop-5% Cardiac Centroid c_mm\n160 mm Crop (64³, 2.5 mm)\n(Zero extra encoder FLOPs)",
        fc="#F2F2F2", ec="#000000", lw=1.5,
    )
    _box(
        ax, 0.200, 0.28, 0.198, 0.21,
        "Static Centered Controls",
        "Geometric Volume Midpoint:\n• C01: 256 mm @ 64³ (4.0 mm)\n• A2/A4/A6: 160 mm @ 64³\n• C02: 256 mm @ 96³ (2.67 mm)",
        fc="#FFFFFF", ec="#666666", ls="--",
    )
    _box(
        ax, 0.200, 0.08, 0.198, 0.145,
        "CineMA Native Resampling",
        "Centroid c_mm → (1, 1, 10) mm\nCrop/Pad (192×192×16), [0.95, 99.5]%",
        fc="#F7F7F7", ec="#333333", lw=1.1,
    )

    # --- STAGE 3 ---
    _box(
        ax, 0.432, 0.55, 0.214, 0.33,
        "Frozen Triad-SwinB-SimMIM",
        "18.64M params (0 trainable)\n0 CMR pretrain (brain/breast/prostate)\n5 Stages: [48, 96, 192, 384, 768]\nDual-Phase [ED, ES, ES−ED]:\n• C04: SpatialStd (4,464-d)\n• C05b: GAP + SpatialStd (8,928-d)",
        fc="#F2F2F2", ec="#000000", lw=1.5,
    )
    _box(
        ax, 0.432, 0.31, 0.214, 0.18,
        "Confirmatory C01 Heads",
        "P01 Phase-Aware Adapter (372.8K)\nvs. Capacity-Matched MLP B05 (373.0K)\n(Falsified externally: Holm p ≥ 0.277)",
        fc="#FFFFFF", ec="#666666", ls="--",
    )
    _box(
        ax, 0.432, 0.08, 0.214, 0.18,
        "Frozen CineMA ConvViT (J01)",
        "89.49M params (0 trainable, MIT)\n74,916 UKB CMR (0% M&Ms/ACDC)\nDual-Phase [ED, ES, ES−ED]:\nGAP (2,304-d) | CLS+GAP | GAP+STD",
        fc="#F7F7F7", ec="#333333", lw=1.15,
    )

    # --- STAGE 4 ---
    _box(
        ax, 0.678, 0.51, 0.144, 0.37,
        "DEV Probe & R01",
        "DEV_SEEN_POOL\n(n = 155, 4 folds)\n\nNested L2 LogReg\n(3-fold inner CV)\n\nR01 Temp Scaling\n(inner-CV OOF NLL)\n\nE04: 10%–100% curve",
        fc="#FFFFFF", ec="#000000", lw=1.35,
    )
    _box(
        ax, 0.678, 0.08, 0.144, 0.36,
        "Exploratory R02 OOD",
        "Fitted strictly on DEV:\n• Class-Cond.\n  Mahalanobis\n• Cosine k-NN (k=10)\n• PCA Subspace\n  Residual\n\nDEV q80 / q95\noperating quantiles",
        fc="#F7F7F7", ec="#555555", ls="--",
    )

    # --- STAGE 5 ---
    _box(ax, 0.852, 0.70, 0.136, 0.18, "TEST_SEEN", "M&Ms Vendors A/B\nn = 49 (Internal)", fc="#FFFFFF", ec="#222222")
    _box(ax, 0.852, 0.49, 0.136, 0.18, "UNSEEN_VENDOR", "M&Ms Vendors C/D\nn = 54 (GE/Canon)", fc="#FFFFFF", ec="#222222")
    _box(ax, 0.852, 0.28, 0.136, 0.18, "EXT_ACDC_CORE", "Dijon Hospital\nn = 90 (30/30/30)", fc="#F2F2F2", ec="#000000", lw=1.5)
    _box(ax, 0.852, 0.08, 0.136, 0.17, "OOD_NOVEL_PATH", "62 M&Ms + 60 ACDC\nn = 122 (Unmodeled)", fc="#F7F7F7", ec="#444444")

    # --- Clean non-crossing arrows ---
    # Stage 1 -> Stage 2
    _arrow(ax, 0.170, 0.72, 0.197, 0.72, lw=1.3)
    _arrow(ax, 0.170, 0.64, 0.197, 0.39, color="#555555", ls="--")
    _arrow(ax, 0.170, 0.58, 0.197, 0.16, color="#333333")
    # Route centroid c_mm cleanly along left margin of Stage 2 (no text crossing!)
    ax.plot([0.200, 0.190, 0.190], [0.60, 0.60, 0.13], color="#111111", linestyle=":", linewidth=1.1, zorder=4)
    _arrow(ax, 0.190, 0.13, 0.198, 0.13, color="#111111", ls=":", lw=1.1)
    ax.text(0.188, 0.35, "c_mm", rotation=90, ha="right", va="center", fontsize=6.6, style="italic", color="#222222")

    # Stage 2 -> Stage 3
    _arrow(ax, 0.400, 0.72, 0.429, 0.72, lw=1.3)
    _arrow(ax, 0.400, 0.39, 0.429, 0.39, color="#555555", ls="--")
    _arrow(ax, 0.400, 0.44, 0.429, 0.62, color="#555555", ls="--")
    _arrow(ax, 0.400, 0.15, 0.429, 0.15, lw=1.2)

    # Stage 3 -> Stage 4
    _arrow(ax, 0.648, 0.72, 0.675, 0.72, lw=1.3)
    _arrow(ax, 0.648, 0.40, 0.675, 0.62, color="#555555", ls="--")
    _arrow(ax, 0.648, 0.19, 0.675, 0.56, lw=1.15)
    _arrow(ax, 0.648, 0.60, 0.675, 0.31, color="#555555", ls="--")
    _arrow(ax, 0.648, 0.15, 0.675, 0.21, color="#555555", ls="--")

    # Stage 4 -> Stage 5
    for y_t in [0.79, 0.58, 0.37]:
        _arrow(ax, 0.824, 0.68, 0.849, y_t, lw=1.2)
    _arrow(ax, 0.824, 0.24, 0.849, 0.165, color="#333333", lw=1.2)
    _arrow(ax, 0.824, 0.55, 0.849, 0.195, color="#666666", ls=":")

    # Footer note
    ax.text(
        0.50,
        0.022,
        "Cryptographic Governance: Zero GT masks, zero test-set refitting, zero test-set calibration/threshold tuning. All 12 Phase 10 models & CineMA probes serialized via SHA-256 prior to held-out inference (CPU FP32).",
        ha="center",
        va="center",
        fontsize=7.2,
        style="italic",
        color="#222222",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig1_methodology_block_diagram.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_DIR / "fig1_methodology_block_diagram.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved polished fig1_methodology_block_diagram.png/.svg")


def _crop_2d_square(img2d: np.ndarray, zooms_xy: tuple[float, float], center_mm_xy: tuple[float, float], fov_mm: float = 160.0, out_px: int = 64) -> np.ndarray:
    """Resample 2D slice to isotropic (fov_mm/out_px) mm and crop/pad out_px x out_px around center_mm_xy."""
    target_sp = fov_mm / out_px
    factors = [zooms_xy[0] / target_sp, zooms_xy[1] / target_sp]
    res = ndi_zoom(img2d.astype(np.float32), zoom=factors, order=1, mode="nearest")
    cx, cy = int(round(center_mm_xy[0] / target_sp)), int(round(center_mm_xy[1] / target_sp))
    out = np.zeros((out_px, out_px), dtype=np.float32)
    x0, y0 = cx - out_px // 2, cy - out_px // 2
    x1, y1 = x0 + out_px, y0 + out_px
    dx0, dy0 = max(0, -x0), max(0, -y0)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(res.shape[0], x1), min(res.shape[1], y1)
    dx1, dy1 = dx0 + max(0, sx1 - sx0), dy0 + max(0, sy1 - sy0)
    out[dx0:dx1, dy0:dy1] = res[sx0:sx1, sy0:sy1]
    return out


def generate_qualitative_cmr_figure() -> None:
    """Render de-identified real CMR mid-ventricular slices comparing Static 160 mm vs Motion-Guided 160 mm ROI."""
    manifest = pd.read_csv(PROJECT_ROOT / "FINAL_COHORT_MANIFEST.csv").set_index("patient_id")

    # Three rescued cases (ZERO raw patient IDs displayed on the figure!)
    cases = [
        {
            "pid": "A6A8H0",
            "path": PROJECT_ROOT / "data/raw/mnms_phase10_raw/TEST_UNSEEN_VENDOR/A6A8H0_sa.nii.gz",
            "row_title": "A. Unseen Vendor D (HCM)\nStatic A6: Wrong (p=0.10)\nMotion C05b: Rescued (p=0.36)",
        },
        {
            "pid": "patient108",
            "path": PROJECT_ROOT / "data/raw/acdc_phase10_raw/EXT_ACDC_CORE/patient108/patient108_4d.nii.gz",
            "row_title": "B. External ACDC (HCM)\nStatic A6: Wrong (p=0.09)\nMotion C05b: Rescued (p=0.53)",
        },
        {
            "pid": "patient065",
            "path": PROJECT_ROOT / "data/raw/acdc_phase10_raw/EXT_ACDC_CORE/patient065/patient065_4d.nii.gz",
            "row_title": "C. External ACDC (NOR)\nStatic A6: Wrong (p=0.33)\nMotion C05b: Rescued (p=0.47)",
        },
    ]

    fig, axes = plt.subplots(3, 4, figsize=(12.6, 8.9))
    col_titles = [
        "1. Raw Mid-Ventricular ED Slice\n(Static Red vs. Motion Green 160 mm Box)",
        "2. Mask-Free 4D Cine Motion\nEnergy Map M(x,y,z) (No GT Masks)",
        "3. Static Centered 160 mm\nInput Tensor (A6, 64×64)",
        "4. Motion-Guided 160 mm\nInput Tensor (C05b, 64×64)",
    ]

    for r_idx, c in enumerate(cases):
        pid = c["pid"]
        mrow = manifest.loc[pid]
        img = nib.load(str(c["path"]))
        data4d = np.asarray(img.get_fdata(dtype=np.float32))
        zooms_raw = tuple(float(z) for z in img.header.get_zooms()[:3])
        # Ensure through-plane slice axis is axis 2
        slice_ax = int(np.argmax(zooms_raw))
        if slice_ax != 2:
            order = [i for i in range(3) if i != slice_ax] + [slice_ax]
            data4d = np.transpose(data4d, (*order, 3))
            zooms = tuple(zooms_raw[i] for i in order)
        else:
            zooms = zooms_raw

        conv = str(mrow["frame_index_convention"]).lower()
        ed_idx = int(mrow["ed_frame_index"]) - 1 if ("1-based" in conv or "1_based" in conv) else int(mrow["ed_frame_index"])
        es_idx = int(mrow["es_frame_index"]) - 1 if ("1-based" in conv or "1_based" in conv) else int(mrow["es_frame_index"])

        ident_xfm = np.array([[0, 1], [1, 1], [2, 1]], dtype=np.float64)
        res = localize_cardiac_roi_mask_free(data4d=data4d, ed_idx=ed_idx, es_idx=es_idx, orig_zooms=zooms, xfm=ident_xfm)

        ed_3d = res["ed_ras"]
        mmap_3d = res["motion_map_ras"]
        c_vox = res["center_ras_vox"]
        c_mm = res["center_ras_mm"]
        mid_mm = res["geom_mid_mm"]
        shift_mm = float(res["shift_from_mid_mm"])

        # Pick mid-ventricular slice near cardiac centroid z
        z_sl = int(np.clip(round(c_vox[2]), 0, ed_3d.shape[2] - 1))
        ed_sl = ed_3d[:, :, z_sl]
        mm_sl = mmap_3d[:, :, z_sl]

        # Display percentile windowing for crisp cardiac contrast
        vmin, vmax = np.percentile(ed_sl, 2), np.percentile(ed_sl, 99)
        ed_disp = np.clip((ed_sl - vmin) / max(vmax - vmin, 1e-6), 0, 1)

        # Transpose for imshow (row=y, col=x) with physical aspect ratio
        aspect_xy = zooms[1] / zooms[0]
        H, W = ed_sl.shape[1], ed_sl.shape[0]
        mid_x, mid_y = ed_sl.shape[0] / 2.0, ed_sl.shape[1] / 2.0
        mot_x, mot_y = c_vox[0], c_vox[1]
        box_w = 160.0 / zooms[0]
        box_h = 160.0 / zooms[1]

        # Col 1: Raw ED + Static box (red dashed) + Motion box (bright green solid) + shift arrow
        ax0 = axes[r_idx, 0]
        ax0.imshow(ed_disp.T, cmap="gray", origin="lower", aspect=aspect_xy)
        ax0.add_patch(
            Rectangle((mid_x - box_w / 2, mid_y - box_h / 2), box_w, box_h, fill=False, edgecolor="#E63946", linewidth=1.7, linestyle="--", label="Static 160 mm")
        )
        ax0.add_patch(
            Rectangle((mot_x - box_w / 2, mot_y - box_h / 2), box_w, box_h, fill=False, edgecolor="#00E676", linewidth=1.9, linestyle="-", label="Motion 160 mm")
        )
        ax0.plot(mid_x, mid_y, "rx", markersize=6, markeredgewidth=1.5)
        ax0.plot(mot_x, mot_y, "+", color="#00E676", markersize=7, markeredgewidth=1.8)
        ax0.annotate(
            "",
            xy=(mot_x, mot_y),
            xytext=(mid_x, mid_y),
            arrowprops=dict(arrowstyle="->", color="#FFD166", lw=1.6),
        )
        ax0.text(
            0.03,
            0.95,
            f"Shift = {shift_mm:.1f} mm",
            transform=ax0.transAxes,
            ha="left",
            va="top",
            fontsize=8.2,
            fontweight="bold",
            color="#FFFFFF",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#000000", alpha=0.68, edgecolor="none"),
        )
        ax0.set_ylabel(c["row_title"], fontsize=8.4, fontweight="bold", labelpad=6)

        # Col 2: Motion energy heatmap overlay
        ax1 = axes[r_idx, 1]
        ax1.imshow(ed_disp.T, cmap="gray", origin="lower", aspect=aspect_xy)
        mm_norm = mm_sl / max(float(np.max(mm_sl)), 1e-6)
        alpha_m = np.clip((mm_norm - 0.15) / 0.85, 0.0, 0.78)
        ax1.imshow(mm_norm.T, cmap="inferno", origin="lower", aspect=aspect_xy, alpha=alpha_m.T)
        ax1.plot(mot_x, mot_y, "+", color="#00E676", markersize=8, markeredgewidth=2.0)

        # Col 3: Static centered 160 mm (64x64)
        static_crop = _crop_2d_square(ed_sl, (zooms[0], zooms[1]), (mid_mm[0], mid_mm[1]), 160.0, 64)
        sv0, sv1 = np.percentile(static_crop, 2), np.percentile(static_crop, 99.5)
        sc_disp = np.clip((static_crop - sv0) / max(sv1 - sv0, 1e-6), 0, 1)
        ax2 = axes[r_idx, 2]
        ax2.imshow(sc_disp.T, cmap="gray", origin="lower")
        ax2.axhline(32, color="#E63946", lw=0.6, ls=":", alpha=0.65)
        ax2.axvline(32, color="#E63946", lw=0.6, ls=":", alpha=0.65)

        # Col 4: Motion-guided 160 mm (64x64)
        mot_crop = _crop_2d_square(ed_sl, (zooms[0], zooms[1]), (c_mm[0], c_mm[1]), 160.0, 64)
        mv0, mv1 = np.percentile(mot_crop, 2), np.percentile(mot_crop, 99.5)
        mc_disp = np.clip((mot_crop - mv0) / max(mv1 - mv0, 1e-6), 0, 1)
        ax3 = axes[r_idx, 3]
        ax3.imshow(mc_disp.T, cmap="gray", origin="lower")
        ax3.axhline(32, color="#00E676", lw=0.7, ls=":", alpha=0.75)
        ax3.axvline(32, color="#00E676", lw=0.7, ls=":", alpha=0.75)

        for ax in axes[r_idx]:
            ax.set_xticks([])
            ax.set_yticks([])

    for j, ct in enumerate(col_titles):
        axes[0, j].set_title(ct, fontsize=8.8, fontweight="bold", pad=6)

    # Legend at top of col 0
    leg_handles = [
        mpatches.Patch(facecolor="none", edgecolor="#E63946", linestyle="--", linewidth=1.6, label="Static Centered 160 mm (A6)"),
        mpatches.Patch(facecolor="none", edgecolor="#00E676", linestyle="-", linewidth=1.8, label="Mask-Free Motion-Guided 160 mm (C05b)"),
    ]
    fig.legend(handles=leg_handles, loc="lower center", ncol=2, frameon=True, fontsize=8.8, bbox_to_anchor=(0.52, -0.015))
    fig.tight_layout(rect=[0, 0.025, 1, 1])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig2_qualitative_cmr_roi_examples.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_DIR / "fig2_qualitative_cmr_roi_examples.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved fig2_qualitative_cmr_roi_examples.png/.svg")


def main() -> None:
    generate_methodology_block_diagram()
    generate_qualitative_cmr_figure()


if __name__ == "__main__":
    main()
