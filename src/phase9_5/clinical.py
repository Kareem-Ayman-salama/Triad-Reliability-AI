"""Stage D — Clinical Volumetric & Morphometric Feature Baselines (DEV_SEEN_POOL only).

STRICT SEPARATION:
- Condition 2 (ORACLE_GT_CLINICAL_REFERENCE): Computed from DEV_SEEN_POOL manual GT segmentation
  masks stored in strictly isolated `data/raw/mnms_dev_gt_audit_only/`. Explicitly labeled
  NOT DEPLOYABLE — serves purely as a physiological upper-bound reference to separate intrinsic
  anatomical/functional separability from foundation-model representation quality.
- Condition 1 (Inference-Time Automatic Segmentation): Audited transparently for public pretrained
  cardiac SAX segmentors, pretraining exposure, GT-crop dependency, and CPU feasibility.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.evaluation.calibration import TemperatureScaler
from src.evaluation.metrics import CLASS_NAMES, compute_classification_and_calibration_metrics

LABEL_TO_INDEX = {c: i for i, c in enumerate(CLASS_NAMES)}

HF_MNMS_BASE = "https://huggingface.co/datasets/zhuyinheng/mnms/resolve/main"
MYO_DENSITY_G_PER_ML = 1.05


def download_dev_gt_masks_audit_only(
    dev_df: pd.DataFrame,
    out_dir: Path,
    *,
    max_workers: int = 4,
    timeout_sec: float = 45.0,
) -> dict[str, Any]:
    """Download ONLY DEV_SEEN_POOL (155) _sa_gt.nii.gz files into isolated audit-only directory."""
    if not (dev_df["frozen_partition"] == "DEV_SEEN_POOL").all():
        raise PermissionError("GT audit download strictly restricted to DEV_SEEN_POOL patients.")
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = (
        dev_df[["patient_id", "official_challenge_split"]]
        .sort_values("patient_id")
        .to_dict(orient="records")
    )

    def _fetch_one(rec: dict[str, Any]) -> tuple[str, str, int]:
        pid = str(rec["patient_id"])
        split_sub = str(rec["official_challenge_split"]).strip()
        dst = out_dir / f"{pid}_sa_gt.nii.gz"
        if dst.is_file() and dst.stat().st_size > 512:
            return pid, "cached", int(dst.stat().st_size)
        url = f"{HF_MNMS_BASE}/{split_sub}/{pid}/{pid}_sa_gt.nii.gz"
        tmp = out_dir / f"{pid}_sa_gt.nii.gz.tmp"
        for attempt in range(4):
            try:
                req = Request(url, headers={"User-Agent": "Triad-Reliability-AI/Phase9.5-DevAudit"})
                with urlopen(req, timeout=timeout_sec) as resp:
                    data = resp.read()
                if len(data) < 256:
                    raise RuntimeError(f"Short download ({len(data)} bytes) for {pid}")
                tmp.write_bytes(data)
                tmp.replace(dst)
                return pid, "downloaded", len(data)
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return pid, "failed", 0

    t0 = time.perf_counter()
    downloaded, cached, total_bytes = 0, 0, 0
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_fetch_one, rec): str(rec["patient_id"]) for rec in recs}
        for i, fut in enumerate(as_completed(futs), start=1):
            pid = futs[fut]
            try:
                _, status, sz = fut.result()
                total_bytes += sz
                if status == "downloaded":
                    downloaded += 1
                else:
                    cached += 1
            except Exception as e:
                errors.append(f"{pid}: {e}")
            if i % 30 == 0 or i == len(recs):
                print(
                    f"[GT-Audit-DL] {i}/{len(recs)} | new={downloaded} cached={cached} "
                    f"| {total_bytes / (1024 * 1024):.2f} MiB | err={len(errors)}",
                    flush=True,
                )

    return {
        "expected_patients": len(recs),
        "downloaded": downloaded,
        "cached": cached,
        "errors": errors,
        "total_bytes": total_bytes,
        "wall_sec": round(time.perf_counter() - t0, 2),
        "out_dir": str(out_dir),
    }


def _mean_myo_wall_thickness_mm(myo_3d: np.ndarray, inplane_spacing_mm: tuple[float, float]) -> float:
    """Estimate mean 2D short-axis myocardial wall thickness (mm) via Euclidean distance transform skeleton."""
    # M&Ms short-axis stacks have two fine in-plane axes and one coarse slice axis.
    # Identify the slice axis (largest physical spacing) and compute 2D EDT per slice.
    thicknesses: list[float] = []
    n_slices = myo_3d.shape[2]
    for z in range(n_slices):
        sl = myo_3d[:, :, z]
        if int(sl.sum()) < 15:
            continue
        edt = distance_transform_edt(sl, sampling=inplane_spacing_mm)
        # Approximate local half-thickness by 85th–95th percentile ridge of EDT inside the ring
        vals = edt[sl]
        if vals.size > 0:
            # Mean thickness across ring centerline ≈ 2 * mean of top-30% EDT values inside wall
            ridge = vals[vals >= np.percentile(vals, 70.0)]
            if ridge.size > 0:
                thicknesses.append(float(2.0 * np.mean(ridge)))
    if not thicknesses:
        return 0.0
    return float(np.mean(thicknesses))


def extract_oracle_gt_clinical_features(
    dev_df: pd.DataFrame,
    gt_dir: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute exact physical cardiac clinical parameters from DEV_SEEN_POOL M&Ms GT masks.

    M&Ms official label convention (Campello et al., IEEE TMI 2021):
      0 = Background, 1 = Left Ventricle (LV) blood pool, 2 = Left Ventricular Myocardium (MYO),
      3 = Right Ventricle (RV) blood pool.
    Empirical verification (LVEDV > LVESV & RVEDV > RVESV & MYO-ED ≈ MYO-ES mass) is logged.
    """
    if not (dev_df["frozen_partition"] == "DEV_SEEN_POOL").all():
        raise PermissionError("Oracle GT feature extraction restricted to DEV_SEEN_POOL.")

    rows: list[dict[str, Any]] = []
    lv_gt_es_count = 0
    rv_gt_es_count = 0
    for rec in dev_df.sort_values("patient_id").to_dict(orient="records"):
        pid = str(rec["patient_id"])
        ed_i = int(rec["ed_frame_index"])
        es_i = int(rec["es_frame_index"])
        gt_p = gt_dir / f"{pid}_sa_gt.nii.gz"
        if not gt_p.is_file():
            raise FileNotFoundError(f"Missing DEV GT mask: {gt_p}")

        im = nib.load(str(gt_p))
        zooms = tuple(float(z) for z in im.header.get_zooms()[:3])
        vox_ml = (zooms[0] * zooms[1] * zooms[2]) / 1000.0  # mm^3 -> mL
        gt4d = np.asarray(im.dataobj)
        ed_m = np.rint(np.asarray(gt4d[..., ed_i], dtype=np.float32)).astype(np.int32)
        es_m = np.rint(np.asarray(gt4d[..., es_i], dtype=np.float32)).astype(np.int32)

        lvedv = float((ed_m == 1).sum()) * vox_ml
        lvesv = float((es_m == 1).sum()) * vox_ml
        lvef = float(100.0 * (lvedv - lvesv) / max(lvedv, 1e-6))

        myo_ed_ml = float((ed_m == 2).sum()) * vox_ml
        myo_es_ml = float((es_m == 2).sum()) * vox_ml
        myo_mass_ed_g = myo_ed_ml * MYO_DENSITY_G_PER_ML
        myo_mass_es_g = myo_es_ml * MYO_DENSITY_G_PER_ML

        rvedv = float((ed_m == 3).sum()) * vox_ml
        rvesv = float((es_m == 3).sum()) * vox_ml
        rvef = float(100.0 * (rvedv - rvesv) / max(rvedv, 1e-6))

        if lvedv > lvesv:
            lv_gt_es_count += 1
        if rvedv > rvesv:
            rv_gt_es_count += 1

        # Identify slice axis (max spacing) for 2D short-axis wall thickness
        slice_ax = int(np.argmax(zooms))
        ed_myo_bin = (ed_m == 2)
        es_myo_bin = (es_m == 2)
        if slice_ax != 2:
            ed_myo_bin = np.moveaxis(ed_myo_bin, slice_ax, 2)
            es_myo_bin = np.moveaxis(es_myo_bin, slice_ax, 2)
        inplane = tuple(zooms[i] for i in range(3) if i != slice_ax)
        myo_thick_ed_mm = _mean_myo_wall_thickness_mm(ed_myo_bin, (inplane[0], inplane[1]))
        myo_thick_es_mm = _mean_myo_wall_thickness_mm(es_myo_bin, (inplane[0], inplane[1]))

        rows.append(
            {
                "patient_id": pid,
                "cv_fold_4_dev": int(rec["cv_fold_4_dev"]),
                "official_pathology": str(rec["official_pathology"]),
                "clinical_center": str(rec["clinical_center"]),
                "vendor_code": str(rec["vendor_code"]),
                "LVEDV_ml": round(lvedv, 3),
                "LVESV_ml": round(lvesv, 3),
                "LVEF_pct": round(lvef, 3),
                "RVEDV_ml": round(rvedv, 3),
                "RVESV_ml": round(rvesv, 3),
                "RVEF_pct": round(rvef, 3),
                "MYO_mass_ED_g": round(myo_mass_ed_g, 3),
                "MYO_mass_ES_g": round(myo_mass_es_g, 3),
                "MYO_wall_thick_ED_mm": round(myo_thick_ed_mm, 3),
                "MYO_wall_thick_ES_mm": round(myo_thick_es_mm, 3),
                "LV_ES_ED_ratio": round(lvesv / max(lvedv, 1e-6), 5),
                "RV_ES_ED_ratio": round(rvesv / max(rvedv, 1e-6), 5),
                "MYO_to_LVEDV_ratio": round(myo_mass_ed_g / max(lvedv, 1e-6), 5),
                "LV_to_RV_EDV_ratio": round(lvedv / max(rvedv, 1e-6), 5),
            }
        )

    feat_df = pd.DataFrame(rows)
    by_class = (
        feat_df.groupby("official_pathology")[
            ["LVEDV_ml", "LVESV_ml", "LVEF_pct", "RVEDV_ml", "RVEF_pct", "MYO_mass_ED_g", "MYO_wall_thick_ED_mm"]
        ]
        .mean()
        .round(2)
        .to_dict(orient="index")
    )
    audit = {
        "label_convention": "M&Ms official: 1=LV cavity, 2=LV myocardium, 3=RV cavity",
        "n_patients": int(len(feat_df)),
        "lvedv_gt_lvesv_count": int(lv_gt_es_count),
        "rvedv_gt_rvesv_count": int(rv_gt_es_count),
        "class_means": by_class,
        "status": "ORACLE_GT_CLINICAL_REFERENCE — NOT DEPLOYABLE",
    }
    return feat_df, audit


CLINICAL_FEATURE_COLS = [
    "LVEDV_ml",
    "LVESV_ml",
    "LVEF_pct",
    "RVEDV_ml",
    "RVESV_ml",
    "RVEF_pct",
    "MYO_mass_ED_g",
    "MYO_mass_ES_g",
    "MYO_wall_thick_ED_mm",
    "MYO_wall_thick_ES_mm",
    "LV_ES_ED_ratio",
    "RV_ES_ED_ratio",
    "MYO_to_LVEDV_ratio",
    "LV_to_RV_EDV_ratio",
]


def evaluate_oracle_clinical_baselines(
    feat_df: pd.DataFrame,
    *,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate strictly labeled ORACLE_GT_CLINICAL_REFERENCE classifiers on frozen 4 folds + sensitivity slices."""
    X = feat_df[CLINICAL_FEATURE_COLS].to_numpy(dtype=np.float32)
    y = np.asarray([LABEL_TO_INDEX[str(lbl)] for lbl in feat_df["official_pathology"]], dtype=np.int64)
    folds = feat_df["cv_fold_4_dev"].to_numpy(dtype=np.int64)
    centers = feat_df["clinical_center"].astype(str).to_numpy()
    vendors = feat_df["vendor_code"].astype(str).to_numpy()
    pids = feat_df["patient_id"].astype(str).to_numpy()

    model_specs = [
        ("ORACLE_GT_Clin_L2_LogReg", "logreg", [0.01, 0.1, 1.0, 10.0]),
        ("ORACLE_GT_Clin_RBF_SVM", "svm", [0.1, 1.0, 10.0, 50.0]),
    ]

    summary_rows: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    sens_rows: list[dict[str, Any]] = []

    for model_id, mtype, c_grid in model_specs:
        oof_probs = np.zeros((len(y), 3), dtype=np.float64)
        oof_logits = np.zeros((len(y), 3), dtype=np.float64)
        oof_probs_cal = np.zeros((len(y), 3), dtype=np.float64)
        temps: list[float] = []

        for f in range(4):
            tr = folds != f
            va = folds == f
            X_tr, y_tr, X_va = X[tr], y[tr], X[va]
            skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + f)
            best_c = c_grid[0]
            best_sc = -1.0
            best_inner_logits = None
            for c_val in c_grid:
                in_preds = np.zeros(len(y_tr), dtype=np.int64)
                in_logits = np.zeros((len(y_tr), 3), dtype=np.float64)
                for itr, iva in skf.split(X_tr, y_tr):
                    sc = StandardScaler()
                    X_itr = sc.fit_transform(X_tr[itr])
                    X_iva = sc.transform(X_tr[iva])
                    if mtype == "logreg":
                        clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=2000, random_state=seed)
                        clf.fit(X_itr, y_tr[itr])
                        in_logits[iva] = clf.decision_function(X_iva)
                    else:
                        clf = SVC(C=c_val, kernel="rbf", gamma="scale", class_weight="balanced", probability=True, random_state=seed)
                        clf.fit(X_itr, y_tr[itr])
                        p_in = np.clip(clf.predict_proba(X_iva), 1e-7, 1.0)
                        in_logits[iva] = np.log(p_in)
                    in_preds[iva] = np.argmax(in_logits[iva], axis=1)
                score = float(compute_classification_and_calibration_metrics(y_tr, np.eye(3)[in_preds])["balanced_accuracy"])
                if score > best_sc:
                    best_sc = score
                    best_c = c_val
                    best_inner_logits = in_logits

            ts = TemperatureScaler()
            temps.append(float(ts.fit(best_inner_logits, y_tr)))
            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X_tr)
            X_va_s = sc.transform(X_va)
            if mtype == "logreg":
                clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=2000, random_state=seed)
                clf.fit(X_tr_s, y_tr)
                lg = clf.decision_function(X_va_s)
                pr = clf.predict_proba(X_va_s)
            else:
                clf = SVC(C=best_c, kernel="rbf", gamma="scale", class_weight="balanced", probability=True, random_state=seed)
                clf.fit(X_tr_s, y_tr)
                pr = clf.predict_proba(X_va_s)
                lg = np.log(np.clip(pr, 1e-7, 1.0))

            oof_logits[va] = lg
            oof_probs[va] = pr
            oof_probs_cal[va] = ts.predict_proba(lg)

        m_raw = compute_classification_and_calibration_metrics(y, oof_probs)
        m_cal = compute_classification_and_calibration_metrics(y, oof_probs_cal)
        summary_rows.append(
            {
                "model_id": model_id,
                "deployability_status": "ORACLE_GT_CLINICAL_REFERENCE_NOT_DEPLOYABLE",
                "n_features": len(CLINICAL_FEATURE_COLS),
                "balanced_accuracy": round(float(m_raw["balanced_accuracy"]), 6),
                "macro_f1": round(float(m_raw["macro_f1"]), 6),
                "accuracy": round(float(m_raw["accuracy"]), 6),
                "macro_auroc": round(float(m_raw["macro_auroc"]), 6),
                "nll_uncal": round(float(m_raw["nll"]), 6),
                "brier_uncal": round(float(m_raw["brier_score"]), 6),
                "ece_uncal": round(float(m_raw["ece"]), 6),
                "nll_cal": round(float(m_cal["nll"]), 6),
                "brier_cal": round(float(m_cal["brier_score"]), 6),
                "ece_cal": round(float(m_cal["ece"]), 6),
                "mean_temperature": round(float(np.mean(temps)), 4),
                "f1_NOR": round(float(m_raw["per_class"]["NOR"]["f1_score"]), 6),
                "f1_DCM": round(float(m_raw["per_class"]["DCM"]["f1_score"]), 6),
                "f1_HCM": round(float(m_raw["per_class"]["HCM"]["f1_score"]), 6),
            }
        )

        # Also evaluate within-Center-1 (3-class), within-Center-2 (binary HCM vs NOR), and LOCO Vendor B -> Center 1
        c1 = centers == "Center_1"
        m_c1 = compute_classification_and_calibration_metrics(y[c1], oof_probs[c1])
        sens_rows.append(
            {
                "model_id": model_id,
                "analysis": "OOF_subset_Center1_3class",
                "n_patients": int(c1.sum()),
                "balanced_accuracy": round(float(m_c1["balanced_accuracy"]), 6),
                "macro_f1": round(float(m_c1["macro_f1"]), 6),
                "macro_auroc": round(float(m_c1["macro_auroc"]), 6),
            }
        )
        c2 = centers == "Center_2"
        p_c2_hcm = oof_probs[c2, 2] / np.clip(oof_probs[c2, 0] + oof_probs[c2, 2], 1e-8, None)
        sens_rows.append(
            {
                "model_id": model_id,
                "analysis": "OOF_subset_Center2_binary_HCM_vs_NOR",
                "n_patients": int(c2.sum()),
                "balanced_accuracy": round(float(balanced_accuracy_score((y[c2] == 2).astype(int), (p_c2_hcm >= 0.5).astype(int))), 6),
                "macro_f1": float("nan"),
                "macro_auroc": float("nan"),
            }
        )
        # Strict LOCO: train on Vendor B (Center 2 + Center 3), evaluate on Center 1 (Vendor A)
        sc = StandardScaler()
        tr_b = vendors == "B"
        X_tr_b = sc.fit_transform(X[tr_b])
        X_te_a = sc.transform(X[c1])
        if mtype == "logreg":
            clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=seed).fit(X_tr_b, y[tr_b])
            p_loco = clf.predict_proba(X_te_a)
        else:
            clf = SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced", probability=True, random_state=seed).fit(X_tr_b, y[tr_b])
            p_loco = clf.predict_proba(X_te_a)
        m_loco = compute_classification_and_calibration_metrics(y[c1], p_loco)
        sens_rows.append(
            {
                "model_id": model_id,
                "analysis": "LOCO_Train_VendorB_Test_Center1_Siemens_3class",
                "n_patients": int(c1.sum()),
                "balanced_accuracy": round(float(m_loco["balanced_accuracy"]), 6),
                "macro_f1": round(float(m_loco["macro_f1"]), 6),
                "macro_auroc": round(float(m_loco["macro_auroc"]), 6),
            }
        )

        for i in range(len(y)):
            oof_rows.append(
                {
                    "patient_id": str(pids[i]),
                    "fold_id": int(folds[i]),
                    "seed": int(seed),
                    "model_id": model_id,
                    "true_label": CLASS_NAMES[int(y[i])],
                    "predicted_label": CLASS_NAMES[int(np.argmax(oof_probs[i]))],
                    "logit_NOR": float(oof_logits[i, 0]),
                    "logit_DCM": float(oof_logits[i, 1]),
                    "logit_HCM": float(oof_logits[i, 2]),
                    "probability_NOR": float(oof_probs[i, 0]),
                    "probability_DCM": float(oof_probs[i, 1]),
                    "probability_HCM": float(oof_probs[i, 2]),
                    "probability_cal_NOR": float(oof_probs_cal[i, 0]),
                    "probability_cal_DCM": float(oof_probs_cal[i, 1]),
                    "probability_cal_HCM": float(oof_probs_cal[i, 2]),
                }
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(oof_rows), pd.DataFrame(sens_rows)
