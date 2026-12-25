"""Phase 10.5 WP1 — Mechanistic Explanation of DEV-to-External Reversal & Unseen-Vendor Shift.

Strictly diagnostic analysis over already-frozen Phase 10 predictions, shard ROI metadata,
and header geometry (ZERO retraining, ZERO model modification, ZERO GT masks, ZERO raw PIDs in public outputs).
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import compute_classification_and_calibration_metrics
from src.features.cache import _atomic_write_json

OUT_DIR = PROJECT_ROOT / "results" / "phase_10_5" / "wp1_mechanistic"
PRED_ROOT = PROJECT_ROOT / "data" / "processed" / "phase10_v3_1_predictions"
LABEL_MAP = {"NOR": 0, "DCM": 1, "HCM": 2}
INV_LABEL = {0: "NOR", 1: "DCM", 2: "HCM"}


def _parse_list(val: Any) -> list[float]:
    if isinstance(val, (list, tuple, np.ndarray)):
        return [float(x) for x in val]
    if isinstance(val, str):
        try:
            parsed = ast.literal_eval(val)
            if isinstance(parsed, (list, tuple)):
                return [float(x) for x in parsed]
        except Exception:
            pass
    return []


def collect_all_roi_mechanics(manifest_df: pd.DataFrame) -> pd.DataFrame:
    """Collect per-patient mask-free motion ROI shift & FOV geometry across all 470 patients."""
    rows: list[dict[str, Any]] = []

    # 1. DEV_SEEN_POOL shards (Phase 9.5)
    dev_shard_dir = PROJECT_ROOT / "data" / "processed" / "phase9_5_c04_c05_cache" / "shards"
    # Also load DEV header geometry if available
    dev_geom_candidates = [
        PROJECT_ROOT / "results" / "phase_09_7" / "dev_header_geometry_features.csv",
        PROJECT_ROOT / "results" / "phase_09_6" / "header_geometry_features.csv",
    ]
    dev_geom_map: dict[str, dict[str, Any]] = {}
    for gpath in dev_geom_candidates:
        if gpath.is_file():
            gdf = pd.read_csv(gpath)
            if "patient_id" in gdf.columns:
                for _, r in gdf.iterrows():
                    dev_geom_map[str(r["patient_id"])] = r.to_dict()
            break

    # 2. Phase 10 held-out raw acquisition manifest & header geometry
    p10_raw = pd.read_csv(PROJECT_ROOT / "results" / "phase_10" / "phase10_raw_acquisition_manifest.csv")
    p10_raw_map = {str(r["patient_id"]): r.to_dict() for _, r in p10_raw.iterrows()}
    p10_geom = pd.read_csv(
        PROJECT_ROOT / "data" / "processed" / "phase10_v3_1_caches" / "header_geom" / "phase10_heldout_header_geometry.csv"
    )
    p10_geom_map = {str(r["patient_id"]): r.to_dict() for _, r in p10_geom.iterrows()}

    part_to_shard_dir = {
        "DEV_SEEN_POOL": dev_shard_dir,
        "TEST_SEEN": PROJECT_ROOT / "data" / "processed" / "phase10_v3_1_caches" / "motion160_64_160" / "TEST_SEEN" / "shards",
        "TEST_UNSEEN_VENDOR": PROJECT_ROOT / "data" / "processed" / "phase10_v3_1_caches" / "motion160_64_160" / "TEST_UNSEEN_VENDOR" / "shards",
        "EXT_ACDC_CORE": PROJECT_ROOT / "data" / "processed" / "phase10_v3_1_caches" / "motion160_64_160" / "EXT_ACDC_CORE" / "shards",
        "OOD_NOVEL_PATH": PROJECT_ROOT / "data" / "processed" / "phase10_v3_1_caches" / "motion160_64_160" / "OOD_NOVEL_PATH" / "shards",
    }

    eligible = manifest_df[manifest_df["frozen_partition"].isin(part_to_shard_dir.keys())].copy()
    for _, row in eligible.iterrows():
        pid = str(row["patient_id"])
        part = str(row["frozen_partition"])
        sjson = part_to_shard_dir[part] / f"{pid}.json"
        if not sjson.is_file():
            raise FileNotFoundError(f"Missing motion160 shard JSON: {sjson}")
        meta = json.loads(sjson.read_text(encoding="utf-8"))
        if "roi_meta" in meta:
            rm = meta["roi_meta"]
            shift_mm = float(rm["shift_from_mid_mm"])
            fallback_used = bool(rm.get("fallback_used", False))
            center_ras = _parse_list(rm.get("center_ras_mm", []))
            orig_zooms = _parse_list(rm.get("orig_zooms_mm", []))
        else:
            shift_mm = float(meta["shift_from_mid_mm"])
            fallback_used = bool(meta.get("fallback_used", False))
            center_ras = _parse_list(meta.get("center_ras_mm", []))
            orig_zooms = _parse_list(p10_raw_map.get(pid, {}).get("orig_zooms_mm", []))

        g = dev_geom_map.get(pid, p10_geom_map.get(pid, {}))
        raw_shape = _parse_list(p10_raw_map.get(pid, {}).get("raw_shape", []))
        inplane_fov_x = float(g.get("inplane_fov_x_mm", np.nan))
        inplane_fov_y = float(g.get("inplane_fov_y_mm", np.nan))
        slab_thick = float(g.get("slab_thickness_mm", np.nan))
        n_slices = float(g.get("n_slices", raw_shape[2] if len(raw_shape) >= 3 else np.nan))
        if np.isnan(inplane_fov_x) and len(raw_shape) >= 3 and len(orig_zooms) >= 3:
            inplane_fov_x = float(raw_shape[0] * orig_zooms[0])
            inplane_fov_y = float(raw_shape[1] * orig_zooms[1])
            slab_thick = float(raw_shape[2] * orig_zooms[2])

        rows.append(
            {
                "patient_id": pid,
                "dataset": str(row["dataset"]),
                "frozen_partition": part,
                "vendor_code": str(row["vendor_code"]),
                "clinical_center": str(row["clinical_center"]),
                "official_pathology": str(row["official_pathology"]),
                "shift_from_mid_mm": shift_mm,
                "fallback_used": fallback_used,
                "center_ras_x_mm": center_ras[0] if len(center_ras) == 3 else np.nan,
                "center_ras_y_mm": center_ras[1] if len(center_ras) == 3 else np.nan,
                "center_ras_z_mm": center_ras[2] if len(center_ras) == 3 else np.nan,
                "inplane_zoom_mm": float(orig_zooms[0]) if len(orig_zooms) >= 2 else float(g.get("zoom_x_mm", np.nan)),
                "slice_thickness_mm": float(orig_zooms[2]) if len(orig_zooms) >= 3 else float(g.get("slice_spacing_mm", np.nan)),
                "inplane_fov_x_mm": inplane_fov_x,
                "inplane_fov_y_mm": inplane_fov_y,
                "slab_thickness_mm": slab_thick,
                "n_slices": n_slices,
            }
        )
    return pd.DataFrame(rows)


def compute_roi_partition_summary(roi_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize mask-free motion ROI shift & physical geometry by partition and dataset/vendor."""
    summaries = []
    groups = [("partition", "frozen_partition"), ("dataset", "dataset"), ("vendor", "vendor_code")]
    for gtype, gcol in groups:
        for gval, sub in roi_df.groupby(gcol, sort=True):
            s = sub["shift_from_mid_mm"].dropna().to_numpy(dtype=float)
            summaries.append(
                {
                    "group_type": gtype,
                    "group_value": str(gval),
                    "n_patients": int(len(sub)),
                    "shift_mean_mm": round(float(np.mean(s)), 3),
                    "shift_std_mm": round(float(np.std(s, ddof=1)), 3) if len(s) > 1 else 0.0,
                    "shift_median_mm": round(float(np.median(s)), 3),
                    "shift_iqr_low_mm": round(float(np.percentile(s, 25)), 3),
                    "shift_iqr_high_mm": round(float(np.percentile(s, 75)), 3),
                    "shift_max_mm": round(float(np.max(s)), 3),
                    "pct_shift_gt_20mm": round(float(100.0 * np.mean(s > 20.0)), 2),
                    "pct_shift_gt_30mm": round(float(100.0 * np.mean(s > 30.0)), 2),
                    "pct_shift_gt_40mm": round(float(100.0 * np.mean(s > 40.0)), 2),
                    "fallback_count": int(sub["fallback_used"].sum()),
                    "inplane_zoom_median_mm": round(float(sub["inplane_zoom_mm"].median()), 4)
                    if sub["inplane_zoom_mm"].notna().any()
                    else np.nan,
                    "slice_thickness_median_mm": round(float(sub["slice_thickness_mm"].median()), 3)
                    if sub["slice_thickness_mm"].notna().any()
                    else np.nan,
                    "slab_thickness_median_mm": round(float(sub["slab_thickness_mm"].median()), 2)
                    if sub["slab_thickness_mm"].notna().any()
                    else np.nan,
                    "inplane_fov_mean_mm": round(
                        float(0.5 * (sub["inplane_fov_x_mm"].mean() + sub["inplane_fov_y_mm"].mean())), 2
                    )
                    if sub["inplane_fov_x_mm"].notna().any()
                    else np.nan,
                }
            )
    return pd.DataFrame(summaries)


def compute_per_patient_rescue_analysis(roi_df: pd.DataFrame) -> pd.DataFrame:
    """Quantify net patient rescues (motion ROI vs static centered & coarse) and link to centroid shift."""
    pred_files = {
        "TEST_SEEN": PRED_ROOT / "test_seen_locked_predictions.csv",
        "TEST_UNSEEN_VENDOR": PRED_ROOT / "test_unseen_vendor_locked_predictions.csv",
        "EXT_ACDC_CORE": PRED_ROOT / "ext_acdc_core_locked_predictions.csv",
    }
    pairs = [
        ("C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg", "A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg", "Motion_vs_Static_GAP_STD"),
        ("C04_ROI_STD_4464__FrozenCV_L2_LogReg", "A4_160mm_Mid_STD_4464__FrozenCV_L2_LogReg", "Motion_vs_Static_STD"),
        ("C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg", "C01_GAP_4464__FrozenCV_L2_LogReg", "Motion_vs_Coarse256"),
    ]
    roi_idx = roi_df.set_index("patient_id")
    out_rows = []
    for part, pfile in pred_files.items():
        pdf = pd.read_csv(pfile)
        for m_new, m_ref, pair_label in pairs:
            d_new = pdf[pdf["model_id"] == m_new].set_index("patient_id")
            d_ref = pdf[pdf["model_id"] == m_ref].set_index("patient_id")
            common = d_new.index.intersection(d_ref.index)
            y_true = np.array([LABEL_MAP[str(roi_idx.loc[p, "official_pathology"])] for p in common], dtype=int)
            p_new = d_new.loc[common, ["prob_cal_NOR", "prob_cal_DCM", "prob_cal_HCM"]].to_numpy(dtype=float)
            p_ref = d_ref.loc[common, ["prob_cal_NOR", "prob_cal_DCM", "prob_cal_HCM"]].to_numpy(dtype=float)
            pred_new = np.argmax(p_new, axis=1)
            pred_ref = np.argmax(p_ref, axis=1)
            c_new = pred_new == y_true
            c_ref = pred_ref == y_true
            shifts = roi_idx.loc[common, "shift_from_mid_mm"].to_numpy(dtype=float)

            # Probability assigned to true class (continuous confidence gain)
            true_p_new = p_new[np.arange(len(common)), y_true]
            true_p_ref = p_ref[np.arange(len(common)), y_true]
            delta_true_p = true_p_new - true_p_ref

            rescued = c_new & (~c_ref)
            harmed = (~c_new) & c_ref
            both_ok = c_new & c_ref
            both_err = (~c_new) & (~c_ref)

            # High-shift vs low-shift subgroup accuracy delta (median split within partition)
            med_shift = float(np.median(shifts))
            hi = shifts >= med_shift
            lo = shifts < med_shift

            rho, p_rho = spearmanr(shifts, delta_true_p)
            mwu_p = np.nan
            if rescued.sum() >= 2 and harmed.sum() >= 2:
                _, mwu_p = mannwhitneyu(shifts[rescued], shifts[harmed], alternative="two-sided")

            # Per-class rescue breakdown
            class_rescues = {}
            for cname, cid in LABEL_MAP.items():
                m_c = y_true == cid
                class_rescues[f"net_rescue_{cname}"] = int((rescued & m_c).sum() - (harmed & m_c).sum())

            out_rows.append(
                {
                    "partition": part,
                    "comparison": pair_label,
                    "model_motion": m_new,
                    "model_reference": m_ref,
                    "n_patients": int(len(common)),
                    "rescued_count": int(rescued.sum()),
                    "harmed_count": int(harmed.sum()),
                    "net_rescued": int(rescued.sum() - harmed.sum()),
                    "both_correct": int(both_ok.sum()),
                    "both_wrong": int(both_err.sum()),
                    "mean_shift_rescued_mm": round(float(np.mean(shifts[rescued])), 2) if rescued.any() else np.nan,
                    "mean_shift_harmed_mm": round(float(np.mean(shifts[harmed])), 2) if harmed.any() else np.nan,
                    "mwu_shift_rescued_vs_harmed_p": round(float(mwu_p), 5) if not np.isnan(mwu_p) else np.nan,
                    "median_shift_split_mm": round(med_shift, 2),
                    "delta_acc_high_shift": round(float(c_new[hi].mean() - c_ref[hi].mean()), 4),
                    "delta_acc_low_shift": round(float(c_new[lo].mean() - c_ref[lo].mean()), 4),
                    "mean_delta_true_prob": round(float(np.mean(delta_true_p)), 4),
                    "spearman_shift_vs_delta_true_prob_rho": round(float(rho), 4),
                    "spearman_shift_vs_delta_true_prob_p": round(float(p_rho), 5),
                    **class_rescues,
                }
            )
    return pd.DataFrame(out_rows)


def compute_unseen_vendor_decomposition(roi_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Decompose TEST_UNSEEN_VENDOR (Canon vs GE) errors, DCM bias, calibration & class priors."""
    pdf = pd.read_csv(PRED_ROOT / "test_unseen_vendor_locked_predictions.csv")
    uv_meta = roi_df[roi_df["frozen_partition"] == "TEST_UNSEEN_VENDOR"].set_index("patient_id")

    key_models = [
        "C01_GAP_4464__FrozenCV_L2_LogReg",
        "B05_Phase8_12ckpts",
        "P01_Phase9_12ckpts",
        "A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg",
        "C04_ROI_STD_4464__FrozenCV_L2_LogReg",
        "C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg",
        "C02_96_GAP_STD_8928__FrozenCV_L2_LogReg",
    ]
    vendor_rows = []
    shift_rows = []

    # True class distribution by vendor
    for vcode, vsub in uv_meta.groupby("vendor_code", sort=True):
        vc = vsub["official_pathology"].value_counts().to_dict()
        shift_rows.append(
            {
                "vendor_code": str(vcode),
                "clinical_centers": ",".join(sorted(vsub["clinical_center"].unique())),
                "n_patients": int(len(vsub)),
                "true_NOR": int(vc.get("NOR", 0)),
                "true_DCM": int(vc.get("DCM", 0)),
                "true_HCM": int(vc.get("HCM", 0)),
                "mean_roi_shift_mm": round(float(vsub["shift_from_mid_mm"].mean()), 2),
                "median_inplane_zoom_mm": round(float(vsub["inplane_zoom_mm"].median()), 4),
                "median_slice_thickness_mm": round(float(vsub["slice_thickness_mm"].median()), 2),
                "median_slab_thickness_mm": round(float(vsub["slab_thickness_mm"].median()), 2),
            }
        )

    for m in key_models:
        sub = pdf[pdf["model_id"] == m].set_index("patient_id")
        for vlabel, vmask in [("ALL_UNSEEN", pd.Series(True, index=uv_meta.index))] + [
            (str(v), uv_meta["vendor_code"] == v) for v in sorted(uv_meta["vendor_code"].unique())
        ]:
            pids = uv_meta.index[vmask]
            y_true = np.array([LABEL_MAP[str(uv_meta.loc[p, "official_pathology"])] for p in pids], dtype=int)
            probs = sub.loc[pids, ["prob_cal_NOR", "prob_cal_DCM", "prob_cal_HCM"]].to_numpy(dtype=float)
            y_pred = np.argmax(probs, axis=1)
            met = compute_classification_and_calibration_metrics(y_true, probs)
            cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
            pred_counts = {INV_LABEL[i]: int((y_pred == i).sum()) for i in range(3)}
            true_counts = {INV_LABEL[i]: int((y_true == i).sum()) for i in range(3)}
            vendor_rows.append(
                {
                    "model_id": m,
                    "vendor_subset": vlabel,
                    "n_patients": int(len(pids)),
                    "balanced_accuracy": round(float(met["balanced_accuracy"]), 4),
                    "macro_f1": round(float(met["macro_f1"]), 4),
                    "macro_auroc": round(float(met["macro_auroc"]), 4),
                    "nll": round(float(met["nll"]), 4),
                    "ece": round(float(met["ece"]), 4),
                    "mean_max_prob": round(float(np.mean(np.max(probs, axis=1))), 4),
                    "mean_prob_NOR": round(float(probs[:, 0].mean()), 4),
                    "mean_prob_DCM": round(float(probs[:, 1].mean()), 4),
                    "mean_prob_HCM": round(float(probs[:, 2].mean()), 4),
                    "true_NOR": true_counts["NOR"],
                    "true_DCM": true_counts["DCM"],
                    "true_HCM": true_counts["HCM"],
                    "pred_NOR": pred_counts["NOR"],
                    "pred_DCM": pred_counts["DCM"],
                    "pred_HCM": pred_counts["HCM"],
                    "pred_DCM_rate_minus_true_DCM_rate": round(
                        float(pred_counts["DCM"] / len(pids) - true_counts["DCM"] / len(pids)), 4
                    ),
                    "cm_flat_NOR_DCM_HCM": json.dumps(cm.tolist()),
                }
            )
    return pd.DataFrame(vendor_rows), pd.DataFrame(shift_rows)


def compute_feature_domain_distance_shift() -> pd.DataFrame:
    """Measure feature-space domain shift (Euclidean centroid shift & Mahalanobis norm) from DEV across cohorts/vendors."""
    manifest = pd.read_csv(PROJECT_ROOT / "FINAL_COHORT_MANIFEST.csv").set_index("patient_id")
    rep_files = {
        "C01_GAP_4464": (
            PROJECT_ROOT / "data/processed/phase7_c01_dev_cache/dev_seen_pool_c01_features.npz",
            {
                "TEST_SEEN": PROJECT_ROOT / "data/processed/phase10_v3_1_caches/c01_64_256/TEST_SEEN/test_seen_c01_64_256_features.npz",
                "TEST_UNSEEN_VENDOR": PROJECT_ROOT / "data/processed/phase10_v3_1_caches/c01_64_256/TEST_UNSEEN_VENDOR/test_unseen_vendor_c01_64_256_features.npz",
                "EXT_ACDC_CORE": PROJECT_ROOT / "data/processed/phase10_v3_1_caches/c01_64_256/EXT_ACDC_CORE/ext_acdc_core_c01_64_256_features.npz",
            },
            "gap",
        ),
        "A6_Mid160_GAP_STD_8928": (
            PROJECT_ROOT / "data/processed/phase9_6_mid160_cache/dev_geometric_midpoint_64_160mm_features.npz",
            {
                "TEST_SEEN": PROJECT_ROOT / "data/processed/phase10_v3_1_caches/mid160_64_160/TEST_SEEN/test_seen_mid160_64_160_features.npz",
                "TEST_UNSEEN_VENDOR": PROJECT_ROOT / "data/processed/phase10_v3_1_caches/mid160_64_160/TEST_UNSEEN_VENDOR/test_unseen_vendor_mid160_64_160_features.npz",
                "EXT_ACDC_CORE": PROJECT_ROOT / "data/processed/phase10_v3_1_caches/mid160_64_160/EXT_ACDC_CORE/ext_acdc_core_mid160_64_160_features.npz",
            },
            "gap_std",
        ),
        "C05b_ROI_GAP_STD_8928": (
            PROJECT_ROOT / "data/processed/phase9_5_c04_c05_cache/dev_cine_motion_energy_shared_ed_es_64_160mm_features.npz",
            {
                "TEST_SEEN": PROJECT_ROOT / "data/processed/phase10_v3_1_caches/motion160_64_160/TEST_SEEN/test_seen_motion160_64_160_features.npz",
                "TEST_UNSEEN_VENDOR": PROJECT_ROOT / "data/processed/phase10_v3_1_caches/motion160_64_160/TEST_UNSEEN_VENDOR/test_unseen_vendor_motion160_64_160_features.npz",
                "EXT_ACDC_CORE": PROJECT_ROOT / "data/processed/phase10_v3_1_caches/motion160_64_160/EXT_ACDC_CORE/ext_acdc_core_motion160_64_160_features.npz",
            },
            "gap_std",
        ),
        "C04_ROI_STD_4464": (
            PROJECT_ROOT / "data/processed/phase9_5_c04_c05_cache/dev_cine_motion_energy_shared_ed_es_64_160mm_features.npz",
            {
                "TEST_SEEN": PROJECT_ROOT / "data/processed/phase10_v3_1_caches/motion160_64_160/TEST_SEEN/test_seen_motion160_64_160_features.npz",
                "TEST_UNSEEN_VENDOR": PROJECT_ROOT / "data/processed/phase10_v3_1_caches/motion160_64_160/TEST_UNSEEN_VENDOR/test_unseen_vendor_motion160_64_160_features.npz",
                "EXT_ACDC_CORE": PROJECT_ROOT / "data/processed/phase10_v3_1_caches/motion160_64_160/EXT_ACDC_CORE/ext_acdc_core_motion160_64_160_features.npz",
            },
            "std",
        ),
    }

    def _extract_x(npz_path: Path, mode: str) -> tuple[list[str], np.ndarray]:
        z = np.load(npz_path, allow_pickle=True)
        pids = [str(p) for p in z["patient_id"].tolist()]
        if mode == "gap":
            X = np.asarray(z["paired_4464"], dtype=np.float64)
        elif mode == "std":
            X = np.concatenate([z["ed_std_1488"], z["es_std_1488"], z["std_diff_1488"]], axis=1).astype(np.float64)
        elif mode == "gap_std":
            X = np.concatenate(
                [z["paired_4464"], z["ed_std_1488"], z["es_std_1488"], z["std_diff_1488"]], axis=1
            ).astype(np.float64)
        else:
            raise ValueError(mode)
        return pids, X

    rows = []
    for rep_name, (dev_p, part_map, mode) in rep_files.items():
        _, X_dev = _extract_x(dev_p, mode)
        mu = X_dev.mean(axis=0)
        sd = X_dev.std(axis=0)
        sd[sd < 1e-8] = 1.0
        Z_dev = (X_dev - mu) / sd
        # Normalized mean squared z-shift per dimension (dimension-independent!)
        dev_norm = np.sqrt(np.mean(Z_dev ** 2, axis=1))
        for part, ep in part_map.items():
            pids, X_ev = _extract_x(ep, mode)
            Z_ev = (X_ev - mu) / sd
            # Dimension-normalized centroid shift (RMS z-score of mean shift)
            mean_shift_rms = float(np.sqrt(np.mean(Z_ev.mean(axis=0) ** 2)))
            per_pt_rms = np.sqrt(np.mean(Z_ev ** 2, axis=1))
            rows.append(
                {
                    "representation": rep_name,
                    "partition": part,
                    "vendor_subset": "ALL",
                    "n_patients": int(len(pids)),
                    "feature_dim": int(X_dev.shape[1]),
                    "centroid_rms_z_shift": round(mean_shift_rms, 4),
                    "mean_sample_rms_z_norm": round(float(per_pt_rms.mean()), 4),
                    "dev_baseline_rms_z_norm": round(float(dev_norm.mean()), 4),
                    "shift_ratio_vs_dev": round(float(per_pt_rms.mean() / dev_norm.mean()), 4),
                }
            )
            if part == "TEST_UNSEEN_VENDOR":
                vendors = np.array([str(manifest.loc[p, "vendor_code"]) for p in pids])
                for vc in sorted(np.unique(vendors)):
                    m = vendors == vc
                    Zv = Z_ev[m]
                    pv = per_pt_rms[m]
                    rows.append(
                        {
                            "representation": rep_name,
                            "partition": part,
                            "vendor_subset": vc,
                            "n_patients": int(m.sum()),
                            "feature_dim": int(X_dev.shape[1]),
                            "centroid_rms_z_shift": round(float(np.sqrt(np.mean(Zv.mean(axis=0) ** 2))), 4),
                            "mean_sample_rms_z_norm": round(float(pv.mean()), 4),
                            "dev_baseline_rms_z_norm": round(float(dev_norm.mean()), 4),
                            "shift_ratio_vs_dev": round(float(pv.mean() / dev_norm.mean()), 4),
                        }
                    )
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_df = pd.read_csv(PROJECT_ROOT / "FINAL_COHORT_MANIFEST.csv")

    roi_df = collect_all_roi_mechanics(manifest_df)
    assert len(roi_df) == 470, f"Expected 470 eligible patients, got {len(roi_df)}"

    roi_summary = compute_roi_partition_summary(roi_df)
    rescue_df = compute_per_patient_rescue_analysis(roi_df)
    vendor_decomp_df, vendor_meta_df = compute_unseen_vendor_decomposition(roi_df)
    domain_shift_df = compute_feature_domain_distance_shift()

    # Save aggregate outputs only (zero raw patient IDs in public results/)
    roi_summary.to_csv(OUT_DIR / "roi_shift_and_geometry_summary.csv", index=False)
    rescue_df.to_csv(OUT_DIR / "per_patient_rescue_analysis.csv", index=False)
    vendor_decomp_df.to_csv(OUT_DIR / "unseen_vendor_error_decomposition.csv", index=False)
    vendor_meta_df.to_csv(OUT_DIR / "unseen_vendor_cohort_profile.csv", index=False)
    domain_shift_df.to_csv(OUT_DIR / "feature_domain_shift_metrics.csv", index=False)

    # Save private per-patient mechanics inside data/processed/ (excluded from review ZIP)
    priv_dir = PROJECT_ROOT / "data" / "processed" / "phase10_5_private"
    priv_dir.mkdir(parents=True, exist_ok=True)
    roi_df.to_csv(priv_dir / "all_470_roi_mechanics_private.csv", index=False)

    # Quick headline summary JSON
    mwu_uv_vs_dev = mannwhitneyu(
        roi_df[roi_df["frozen_partition"] == "TEST_UNSEEN_VENDOR"]["shift_from_mid_mm"],
        roi_df[roi_df["frozen_partition"] == "DEV_SEEN_POOL"]["shift_from_mid_mm"],
        alternative="two-sided",
    )
    mwu_acdc_vs_dev = mannwhitneyu(
        roi_df[roi_df["frozen_partition"] == "EXT_ACDC_CORE"]["shift_from_mid_mm"],
        roi_df[roi_df["frozen_partition"] == "DEV_SEEN_POOL"]["shift_from_mid_mm"],
        alternative="two-sided",
    )
    summary = {
        "n_total_patients": int(len(roi_df)),
        "shift_mwu_unseen_vendor_vs_dev_p": float(mwu_uv_vs_dev.pvalue),
        "shift_mwu_acdc_vs_dev_p": float(mwu_acdc_vs_dev.pvalue),
        "roi_summary_rows": int(len(roi_summary)),
        "rescue_rows": int(len(rescue_df)),
        "vendor_decomp_rows": int(len(vendor_decomp_df)),
    }
    _atomic_write_json(OUT_DIR / "wp1_mechanistic_summary.json", summary)

    print("=== WP1 MECHANISTIC SUMMARY ===")
    print(roi_summary[roi_summary["group_type"] == "partition"][
        ["group_value", "n_patients", "shift_mean_mm", "shift_median_mm", "shift_max_mm", "pct_shift_gt_30mm", "inplane_fov_mean_mm", "slab_thickness_median_mm"]
    ].to_string(index=False))
    print("\n=== PER-PATIENT RESCUE (Motion vs Static/Coarse) ===")
    print(rescue_df[["partition", "comparison", "rescued_count", "harmed_count", "net_rescued", "mean_shift_rescued_mm", "mean_shift_harmed_mm", "delta_acc_high_shift", "delta_acc_low_shift"]].to_string(index=False))
    print("\n=== UNSEEN VENDOR DECOMPOSITION (C05b, C04, A6, C01) ===")
    print(vendor_decomp_df[vendor_decomp_df["model_id"].str.contains("C05b|C04|A6|C01")][
        ["model_id", "vendor_subset", "n_patients", "balanced_accuracy", "macro_auroc", "ece", "pred_NOR", "pred_DCM", "pred_HCM", "pred_DCM_rate_minus_true_DCM_rate"]
    ].to_string(index=False))
    print("\n=== FEATURE DOMAIN SHIFT (Centroid RMS z-shift from DEV) ===")
    print(domain_shift_df[domain_shift_df["vendor_subset"] == "ALL"][
        ["representation", "partition", "centroid_rms_z_shift", "shift_ratio_vs_dev"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
