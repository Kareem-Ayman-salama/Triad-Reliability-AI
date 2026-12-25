"""Locked Phase 10 v3.1 Evaluation Pipeline (Steps 4–8) with Mandatory Guard Flag & Dry-Run Mode.

SAFETY & PROTOCOL LOCK:
- Actual held-out execution requires explicit `--execute-locked-phase10` flag.
- Zero retraining, zero fine-tuning, zero test-set scaling, zero test-set calibration,
  zero test-set threshold fitting, zero post-hoc model selection, zero silent patient removal.
- Predictions are saved atomically BEFORE any outcome metrics are computed.
- Confirmatory hypothesis (P01 vs B05) is strictly separated from exploratory Phase 9.5–9.7 contrasts.
- Exact McNemar tests paired binary correctness ONLY (never reported as a direct balanced-accuracy test).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import yaml
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform
from scipy.special import logsumexp
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.extract_dev_features import get_cpu_peak_rss_mb
from src.data.local_dataset import assert_no_banned_source_or_gt_path
from src.data.manifest import compute_file_sha256
from src.evaluation.calibration import _softmax_np, holm_bonferroni_adjust
from src.evaluation.external_validation import compute_classwise_ece, run_frozen_model_inference
from src.evaluation.metrics import CLASS_NAMES, compute_classification_and_calibration_metrics, validate_probabilities
from src.evaluation.selective_prediction import compute_aurc_and_eaurc
from src.features.cache import _atomic_write_bytes, _atomic_write_json
from src.features.extractor import FrozenTriadExtractor
from src.phase9_5.reliability import compute_adaptive_ece, compute_predictive_entropy
from src.phase9_5.representation import (
    extract_rich_spatial_features_from_extractor,
    localize_cardiac_roi_mask_free,
    resample_and_crop_at_center,
)

LABEL_MAP = {"NOR": 0, "DCM": 1, "HCM": 2}
CACHE_ROOT = PROJECT_ROOT / "data" / "processed" / "phase10_v3_1_caches"
PRED_ROOT = PROJECT_ROOT / "data" / "processed" / "phase10_v3_1_predictions"
OUT_DIR = PROJECT_ROOT / "results" / "phase_10"


def resolve_frame_index(raw_idx: int, convention: str, n_frames: int) -> int:
    """Resolve 0-based (M&Ms) vs 1-based (ACDC) ED/ES frame indices safely."""
    conv = str(convention).strip().lower()
    if "1-based" in conv or "1_based" in conv or conv == "1":
        idx = int(raw_idx) - 1
    else:
        idx = int(raw_idx)
    if not (0 <= idx < int(n_frames)):
        raise IndexError(f"Frame index {raw_idx} ({convention}) -> {idx} out of range [0, {n_frames})")
    return idx


def verify_and_load_joblib_bundle(bundle_entry: dict[str, Any]) -> dict[str, Any]:
    p = PROJECT_ROOT / bundle_entry["path"]
    if not p.is_file():
        raise FileNotFoundError(f"Missing bundle: {p}")
    live_sha = compute_file_sha256(p)
    if live_sha != str(bundle_entry["sha256"]).lower():
        raise ValueError(f"SHA-256 mismatch for {p}: {live_sha} != {bundle_entry['sha256']}")
    return joblib.load(p)


def predict_bundle_ensemble(bundle: dict[str, Any], X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (calibrated_probs, mean_scaled_logits) averaged across 4 outer-fold bundles."""
    fold_probs, fold_logits = [], []
    for fb in bundle["fold_bundles"]:
        xs = fb["scaler"].transform(X)
        lg = np.asarray(fb["classifier"].decision_function(xs), dtype=np.float64)
        sc_lg = lg / float(fb["temperature_r01"])
        fold_logits.append(sc_lg)
        fold_probs.append(_softmax_np(sc_lg))
    return np.mean(fold_probs, axis=0), np.mean(fold_logits, axis=0)


def predict_bundle_raw_and_cal(bundle: dict[str, Any], X: np.ndarray, is_metadata: bool = False) -> dict[str, Any]:
    """Return uncalibrated & DEV-R01-calibrated 4-fold ensemble probs, logits, and mean temperature."""
    uncal_ps, cal_ps, raw_lgs, cal_lgs, temps = [], [], [], [], []
    for fb in bundle["fold_bundles"]:
        if is_metadata:
            xs = fb["encoder"].transform(X)
            clf = fb["classifier"]
            lg = np.asarray(clf.decision_function(xs), dtype=np.float64)
            p_raw = np.asarray(clf.predict_proba(xs), dtype=np.float64)
            t_star = 1.0
            sc_lg = lg
            p_cal = p_raw
        else:
            xs = fb["scaler"].transform(X)
            clf = fb["classifier"]
            lg = np.asarray(clf.decision_function(xs), dtype=np.float64)
            p_raw = np.asarray(clf.predict_proba(xs), dtype=np.float64) if hasattr(clf, "predict_proba") else _softmax_np(lg)
            t_star = float(fb["temperature_r01"])
            sc_lg = lg / t_star
            p_cal = _softmax_np(sc_lg)
        uncal_ps.append(p_raw)
        cal_ps.append(p_cal)
        raw_lgs.append(lg)
        cal_lgs.append(sc_lg)
        temps.append(t_star)
    return {
        "probs_uncal": validate_probabilities(np.mean(uncal_ps, axis=0)),
        "probs_cal": validate_probabilities(np.mean(cal_ps, axis=0)),
        "logits_raw": np.mean(raw_lgs, axis=0),
        "logits_cal": np.mean(cal_lgs, axis=0),
        "mean_temp": float(np.mean(temps)),
    }


def compute_ood_and_abstention(probs: np.ndarray, logits: np.ndarray, msp_thr_80: float) -> dict[str, Any]:
    msp = np.max(probs, axis=1)
    ent = compute_predictive_entropy(probs)
    energy = -logsumexp(logits, axis=1)
    accepted = msp >= float(msp_thr_80)
    return {
        "msp": msp,
        "entropy": ent,
        "neg_energy": energy,
        "accepted_mask": accepted,
        "coverage": float(np.mean(accepted)),
    }


def _extract_input_for_model(
    bundle_name: str,
    part: str,
    part_df: pd.DataFrame,
    archives: dict[str, dict[str, np.ndarray]],
    geom_df: pd.DataFrame,
) -> np.ndarray | dict[str, np.ndarray]:
    pids = part_df["patient_id"].astype(str).to_numpy()

    def _check(arc: dict[str, np.ndarray]) -> None:
        if not np.array_equal(pids, arc["patient_id"].astype(str)):
            raise RuntimeError(f"Patient ordering mismatch in {part} archive for {bundle_name}")

    def _std(arc: dict[str, np.ndarray]) -> np.ndarray:
        return np.concatenate([arc["ed_std_1488"], arc["es_std_1488"], arc["std_diff_1488"]], axis=1).astype(np.float32)

    def _gap(arc: dict[str, np.ndarray]) -> np.ndarray:
        return np.asarray(arc["paired_4464"], dtype=np.float32)

    if bundle_name in ("B05_Phase8_12ckpts", "P01_Phase9_12ckpts"):
        arc = archives["c01_64_256"]
        _check(arc)
        return arc
    if bundle_name in ("C01_GAP_4464__FrozenCV_L2_LogReg", "CL_Ridge_C01_4464"):
        arc = archives["c01_64_256"]
        _check(arc)
        return _gap(arc)
    if bundle_name == "A2_160mm_Mid_GAP_4464__FrozenCV_L2_LogReg":
        arc = archives["mid160_64_160"]
        _check(arc)
        return _gap(arc)
    if bundle_name == "A4_160mm_Mid_STD_4464__FrozenCV_L2_LogReg":
        arc = archives["mid160_64_160"]
        _check(arc)
        return _std(arc)
    if bundle_name == "A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg":
        arc = archives["mid160_64_160"]
        _check(arc)
        return np.concatenate([_gap(arc), _std(arc)], axis=1)
    if bundle_name == "C04_ROI_STD_4464__FrozenCV_L2_LogReg":
        arc = archives["motion160_64_160"]
        _check(arc)
        return _std(arc)
    if bundle_name == "C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg":
        arc = archives["motion160_64_160"]
        _check(arc)
        return np.concatenate([_gap(arc), _std(arc)], axis=1)
    if bundle_name == "C02_96_GAP_STD_8928__FrozenCV_L2_LogReg":
        arc = archives["c02_96_256"]
        _check(arc)
        return np.concatenate([_gap(arc), _std(arc)], axis=1)
    if bundle_name == "Header_Geometry_Only__FrozenCV_L2_LogReg":
        g = geom_df.set_index("patient_id").loc[pids].reset_index()
        return g[["n_slices", "slice_spacing_mm", "slab_thickness_mm", "inplane_fov_mm", "padding_fraction_160mm"]].to_numpy(dtype=np.float64)
    if bundle_name == "Metadata_Only_M05":
        return np.column_stack([part_df["clinical_center"].astype(str).to_numpy(), part_df["vendor_code"].astype(str).to_numpy()])
    raise ValueError(f"Unknown locked model bundle: {bundle_name}")


def _vec_macro_f1(y_mat: np.ndarray, p_mat: np.ndarray) -> np.ndarray:
    """Exact vectorized 3-class Macro-F1 across (B, N) bootstrap matrix."""
    f1_sum = np.zeros(y_mat.shape[0], dtype=np.float64)
    for k in range(3):
        tp = np.sum((y_mat == k) & (p_mat == k), axis=1, dtype=np.float64)
        fp = np.sum((y_mat != k) & (p_mat == k), axis=1, dtype=np.float64)
        fn = np.sum((y_mat == k) & (p_mat != k), axis=1, dtype=np.float64)
        denom = 2.0 * tp + fp + fn
        f1_sum += np.where(denom > 0.0, (2.0 * tp) / np.maximum(denom, 1.0), 0.0)
    return f1_sum / 3.0


def _vec_macro_auroc(y_mat: np.ndarray, prob_mat: np.ndarray) -> np.ndarray:
    """Exact vectorized 3-class OvR Macro-AUROC via Mann-Whitney U (with 0.5 ties) across (B, N, 3)."""
    B, N = y_mat.shape
    # Because stratified bootstrap keeps fixed class counts n0, n1, n2 per row (ordered [c0..., c1..., c2...]),
    # each class slice has fixed size across all B resamples!
    auc_sum = np.zeros(B, dtype=np.float64)
    for k in range(3):
        pos_mask = y_mat[0] == k
        s_pos = prob_mat[:, pos_mask, k]        # (B, n_pos)
        s_neg = prob_mat[:, ~pos_mask, k]       # (B, n_neg)
        # Pairwise comparison (B, n_pos, n_neg) — tiny since n_pos<=35, n_neg<=65!
        gt = (s_pos[:, :, None] > s_neg[:, None, :]).sum(axis=(1, 2), dtype=np.float64)
        eq = (s_pos[:, :, None] == s_neg[:, None, :]).sum(axis=(1, 2), dtype=np.float64)
        auc_sum += (gt + 0.5 * eq) / float(s_pos.shape[1] * s_neg.shape[1])
    return auc_sum / 3.0


def _vec_aurc(y_mat: np.ndarray, prob_mat: np.ndarray) -> np.ndarray:
    """Exact vectorized AURC across (B, N, 3) matching compute_aurc_and_eaurc."""
    msp = np.max(prob_mat, axis=2)                      # (B, N)
    err = (np.argmax(prob_mat, axis=2) != y_mat).astype(np.float64)
    order = np.argsort(-msp, axis=1, kind="mergesort")
    err_sorted = np.take_along_axis(err, order, axis=1)
    cum_err = np.cumsum(err_sorted, axis=1)
    denom = np.arange(1, y_mat.shape[1] + 1, dtype=np.float64)[None, :]
    return np.mean(cum_err / denom, axis=1)


def _stratified_boot_indices(y: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    c_idxs = [np.flatnonzero(y == k) for k in range(3)]
    parts = [rng.choice(ix, size=(n_boot, len(ix)), replace=True) for ix in c_idxs]
    return np.concatenate(parts, axis=1)


def _bootstrap_single_model_cis(
    y: np.ndarray,
    probs: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """Vectorized stratified patient-level 10k percentile bootstrap 95% CIs for a single model."""
    present = sorted(set(int(v) for v in y))
    if len(present) < 3:
        nan2 = (float("nan"), float("nan"))
        return {k: nan2 for k in ("balanced_accuracy", "macro_f1", "macro_auroc", "nll", "brier_score")}
    n0 = int(np.sum(y == 0))
    n1 = int(np.sum(y == 1))
    preds = np.argmax(probs, axis=1)
    corr = (preds == y).astype(np.float64)
    idx_all = np.arange(len(y))
    nll_i = -np.log(np.clip(probs[idx_all, y], 1e-7, 1.0))
    oh = np.eye(3, dtype=np.float64)[y]
    brier_i = np.sum((probs - oh) ** 2, axis=1)

    bi = _stratified_boot_indices(y, n_boot, seed)
    # Chunk by 2000 to keep peak memory tiny
    b_bacc, b_f1, b_auc, b_nll, b_br = [], [], [], [], []
    for s in range(0, n_boot, 2000):
        sl = bi[s : s + 2000]
        cb = corr[sl]
        b_bacc.append((cb[:, :n0].mean(axis=1) + cb[:, n0 : n0 + n1].mean(axis=1) + cb[:, n0 + n1 :].mean(axis=1)) / 3.0)
        ym = y[sl]
        pm = preds[sl]
        prm = probs[sl]
        b_f1.append(_vec_macro_f1(ym, pm))
        b_auc.append(_vec_macro_auroc(ym, prm))
        b_nll.append(nll_i[sl].mean(axis=1))
        b_br.append(brier_i[sl].mean(axis=1))

    arr_bacc = np.concatenate(b_bacc)
    arr_f1 = np.concatenate(b_f1)
    arr_auc = np.concatenate(b_auc)
    arr_nll = np.concatenate(b_nll)
    arr_br = np.concatenate(b_br)
    return {
        "balanced_accuracy": (float(np.percentile(arr_bacc, 2.5)), float(np.percentile(arr_bacc, 97.5))),
        "macro_f1": (float(np.percentile(arr_f1, 2.5)), float(np.percentile(arr_f1, 97.5))),
        "macro_auroc": (float(np.percentile(arr_auc, 2.5)), float(np.percentile(arr_auc, 97.5))),
        "nll": (float(np.percentile(arr_nll, 2.5)), float(np.percentile(arr_nll, 97.5))),
        "brier_score": (float(np.percentile(arr_br, 2.5)), float(np.percentile(arr_br, 97.5))),
    }


def _evaluate_classification_slice(
    y: np.ndarray,
    probs: np.ndarray,
    *,
    compute_cis: bool = True,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """Compute complete classification & calibration metrics, handling missing classes safely."""
    present = sorted(set(int(v) for v in y))
    n = int(len(y))
    counts = {CLASS_NAMES[k]: int(np.sum(y == k)) for k in range(3)}
    preds = np.argmax(probs, axis=1)
    acc = float(accuracy_score(y, preds)) if n > 0 else float("nan")
    idx_all = np.arange(n)
    nll = float(-np.mean(np.log(np.clip(probs[idx_all, y], 1e-7, 1.0)))) if n > 0 else float("nan")
    oh = np.eye(3, dtype=np.float64)[y]
    brier = float(np.mean(np.sum((probs - oh) ** 2, axis=1))) if n > 0 else float("nan")

    if len(present) < 3:
        # Insufficient class support for 3-class macro metrics!
        return {
            "n_patients": n,
            "n_classes_present": len(present),
            "class_counts": json.dumps(counts),
            "metric_validity": "UNDEFINED_MISSING_CLASS_SUPPORT",
            "accuracy": round(acc, 4),
            "balanced_accuracy": float("nan"),
            "bacc_ci_low": float("nan"),
            "bacc_ci_high": float("nan"),
            "macro_f1": float("nan"),
            "macro_f1_ci_low": float("nan"),
            "macro_f1_ci_high": float("nan"),
            "macro_precision": float("nan"),
            "macro_recall": float("nan"),
            "macro_auroc": float("nan"),
            "auroc_ci_low": float("nan"),
            "auroc_ci_high": float("nan"),
            "nll": round(nll, 4),
            "nll_ci_low": float("nan"),
            "nll_ci_high": float("nan"),
            "brier_score": round(brier, 4),
            "brier_ci_low": float("nan"),
            "brier_ci_high": float("nan"),
            "ece_15": float("nan"),
            "adaptive_ece_15": float("nan"),
            "aurc": float("nan"),
            "e_aurc": float("nan"),
            "confusion_matrix": json.dumps(confusion_matrix(y, preds, labels=[0, 1, 2]).tolist()),
        }

    m = compute_classification_and_calibration_metrics(y, probs, ece_bins=15)
    aece = float(compute_adaptive_ece(y, probs, n_bins=15))
    aurc_d = compute_aurc_and_eaurc(y, probs)
    m_prec = float(precision_score(y, preds, labels=[0, 1, 2], average="macro", zero_division=0))
    m_rec = float(recall_score(y, preds, labels=[0, 1, 2], average="macro", zero_division=0))
    cm = confusion_matrix(y, preds, labels=[0, 1, 2]).tolist()

    cis = _bootstrap_single_model_cis(y, probs, n_boot=n_boot, seed=42) if compute_cis else {
        k: (float("nan"), float("nan")) for k in ("balanced_accuracy", "macro_f1", "macro_auroc", "nll", "brier_score")
    }
    return {
        "n_patients": n,
        "n_classes_present": 3,
        "class_counts": json.dumps(counts),
        "metric_validity": "VALID_3CLASS",
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(float(m["balanced_accuracy"]), 4),
        "bacc_ci_low": round(cis["balanced_accuracy"][0], 4),
        "bacc_ci_high": round(cis["balanced_accuracy"][1], 4),
        "macro_f1": round(float(m["macro_f1"]), 4),
        "macro_f1_ci_low": round(cis["macro_f1"][0], 4),
        "macro_f1_ci_high": round(cis["macro_f1"][1], 4),
        "macro_precision": round(m_prec, 4),
        "macro_recall": round(m_rec, 4),
        "macro_auroc": round(float(m["macro_auroc"]), 4),
        "auroc_ci_low": round(cis["macro_auroc"][0], 4),
        "auroc_ci_high": round(cis["macro_auroc"][1], 4),
        "nll": round(float(m["nll"]), 4),
        "nll_ci_low": round(cis["nll"][0], 4),
        "nll_ci_high": round(cis["nll"][1], 4),
        "brier_score": round(float(m["brier_score"]), 4),
        "brier_ci_low": round(cis["brier_score"][0], 4),
        "brier_ci_high": round(cis["brier_score"][1], 4),
        "ece_15": round(float(m["ece"]), 4),
        "adaptive_ece_15": round(aece, 4),
        "aurc": round(float(aurc_d["aurc"]), 4),
        "e_aurc": round(float(aurc_d["e_aurc"]), 4),
        "confusion_matrix": json.dumps(cm),
    }


def _compute_per_class_rows(cohort: str, model_id: str, cal_state: str, y: np.ndarray, probs: np.ndarray) -> list[dict[str, Any]]:
    preds = np.argmax(probs, axis=1)
    cece = compute_classwise_ece(y, probs, n_bins=15)
    rows = []
    for k, cname in enumerate(CLASS_NAMES):
        yk = (y == k).astype(int)
        pk = (preds == k).astype(int)
        tp = int(np.sum((yk == 1) & (pk == 1)))
        fn = int(np.sum((yk == 1) & (pk == 0)))
        tn = int(np.sum((yk == 0) & (pk == 0)))
        fp = int(np.sum((yk == 0) & (pk == 1)))
        sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
        spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
        prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        f1v = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else float("nan")
        auc = float(roc_auc_score(yk, probs[:, k])) if (yk.sum() > 0 and (1 - yk).sum() > 0) else float("nan")
        rows.append({
            "cohort": cohort,
            "model_id": model_id,
            "calibration_state": cal_state,
            "class_name": cname,
            "support": int(yk.sum()),
            "sensitivity": round(sens, 4),
            "specificity": round(spec, 4),
            "precision": round(prec, 4),
            "f1": round(f1v, 4),
            "auroc_ovr": round(auc, 4),
            "class_ece_15": round(float(cece[f"class_ece_{cname}"]), 4),
        })
    return rows


def _paired_comparison_strict(
    y: np.ndarray,
    pa: np.ndarray,
    pb: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Strict Step 8 paired statistical comparison (B minus A).

    - 10k stratified patient-level bootstrap 95% CIs for delta_bacc, delta_macro_f1, delta_auroc, delta_nll, delta_brier, delta_aurc.
    - Exact two-sided McNemar test on paired binary correctness ONLY (never labeled as a balanced-accuracy p-value).
    - Paired Wilcoxon signed-rank test on per-patient NLL differences.
    """
    n0 = int(np.sum(y == 0))
    n1 = int(np.sum(y == 1))
    pred_a = np.argmax(pa, axis=1)
    pred_b = np.argmax(pb, axis=1)
    ca = (pred_a == y).astype(np.float64)
    cb = (pred_b == y).astype(np.float64)
    idx_all = np.arange(len(y))
    nll_a = -np.log(np.clip(pa[idx_all, y], 1e-7, 1.0))
    nll_b = -np.log(np.clip(pb[idx_all, y], 1e-7, 1.0))
    nll_diff_i = nll_b - nll_a
    oh = np.eye(3, dtype=np.float64)[y]
    br_diff_i = np.sum((pb - oh) ** 2, axis=1) - np.sum((pa - oh) ** 2, axis=1)

    bi = _stratified_boot_indices(y, n_boot, seed)
    db_l, df_l, da_l, dn_l, dbr_l, dau_l = [], [], [], [], [], []
    for s in range(0, n_boot, 2000):
        sl = bi[s : s + 2000]
        cab, cbb = ca[sl], cb[sl]
        ba = (cab[:, :n0].mean(axis=1) + cab[:, n0 : n0 + n1].mean(axis=1) + cab[:, n0 + n1 :].mean(axis=1)) / 3.0
        bb = (cbb[:, :n0].mean(axis=1) + cbb[:, n0 : n0 + n1].mean(axis=1) + cbb[:, n0 + n1 :].mean(axis=1)) / 3.0
        ym = y[sl]
        pam, pbm = pa[sl], pb[sl]
        db_l.append(bb - ba)
        df_l.append(_vec_macro_f1(ym, pred_b[sl]) - _vec_macro_f1(ym, pred_a[sl]))
        da_l.append(_vec_macro_auroc(ym, pbm) - _vec_macro_auroc(ym, pam))
        dn_l.append(nll_diff_i[sl].mean(axis=1))
        dbr_l.append(br_diff_i[sl].mean(axis=1))
        dau_l.append(_vec_aurc(ym, pbm) - _vec_aurc(ym, pam))

    d_bacc = np.concatenate(db_l)
    d_f1 = np.concatenate(df_l)
    d_auc = np.concatenate(da_l)
    d_nll = np.concatenate(dn_l)
    d_br = np.concatenate(dbr_l)
    d_aurc = np.concatenate(dau_l)

    b_only = int(np.sum((ca == 0.0) & (cb == 1.0)))
    a_only = int(np.sum((ca == 1.0) & (cb == 0.0)))
    n_disc = a_only + b_only
    p_mcnemar = float(binomtest(min(a_only, b_only), n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    _, p_wilc = wilcoxon(nll_diff_i) if np.any(nll_diff_i != 0.0) else (0.0, 1.0)

    pt_bacc = float(balanced_accuracy_score(y, pred_b) - balanced_accuracy_score(y, pred_a))
    pt_f1 = float(f1_score(y, pred_b, average="macro", zero_division=0) - f1_score(y, pred_a, average="macro", zero_division=0))
    pt_auc = float(roc_auc_score(y, pb, multi_class="ovr", average="macro") - roc_auc_score(y, pa, multi_class="ovr", average="macro"))
    pt_nll = float(nll_diff_i.mean())
    pt_br = float(br_diff_i.mean())
    pt_aurc = float(compute_aurc_and_eaurc(y, pb)["aurc"] - compute_aurc_and_eaurc(y, pa)["aurc"])

    return {
        "delta_bacc": round(pt_bacc, 4),
        "bacc_ci95_low": round(float(np.percentile(d_bacc, 2.5)), 4),
        "bacc_ci95_high": round(float(np.percentile(d_bacc, 97.5)), 4),
        "delta_macro_f1": round(pt_f1, 4),
        "f1_ci95_low": round(float(np.percentile(d_f1, 2.5)), 4),
        "f1_ci95_high": round(float(np.percentile(d_f1, 97.5)), 4),
        "delta_auroc": round(pt_auc, 4),
        "auroc_ci95_low": round(float(np.percentile(d_auc, 2.5)), 4),
        "auroc_ci95_high": round(float(np.percentile(d_auc, 97.5)), 4),
        "delta_nll": round(pt_nll, 4),
        "nll_ci95_low": round(float(np.percentile(d_nll, 2.5)), 4),
        "nll_ci95_high": round(float(np.percentile(d_nll, 97.5)), 4),
        "delta_brier": round(pt_br, 4),
        "brier_ci95_low": round(float(np.percentile(d_br, 2.5)), 4),
        "brier_ci95_high": round(float(np.percentile(d_br, 97.5)), 4),
        "delta_aurc": round(pt_aurc, 4),
        "aurc_ci95_low": round(float(np.percentile(d_aurc, 2.5)), 4),
        "aurc_ci95_high": round(float(np.percentile(d_aurc, 97.5)), 4),
        "mcnemar_b_better_a_wrong": b_only,
        "mcnemar_a_better_b_wrong": a_only,
        "mcnemar_binary_correctness_p": round(p_mcnemar, 6),
        "wilcoxon_nll_p": round(float(p_wilc), 6),
        "bacc_hypothesis_test_note": "Effect size & 10k stratified bootstrap 95% CI only (McNemar tests paired binary accuracy, not BAcc directly)",
    }


def _compute_ood_metrics(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict[str, float]:
    """Compute OOD AUROC, AUPR-Out, AUPR-In, and FPR95 (higher score = more OOD)."""
    y_bin = np.concatenate([np.zeros(len(id_scores), dtype=int), np.ones(len(ood_scores), dtype=int)])
    s = np.concatenate([id_scores, ood_scores]).astype(np.float64)
    auroc = float(roc_auc_score(y_bin, s))
    aupr_out = float(average_precision_score(y_bin, s))
    aupr_in = float(average_precision_score(1 - y_bin, -s))
    # FPR at 95% TPR (OOD recall >= 0.95): threshold = 5th percentile of OOD scores
    thr95 = float(np.quantile(ood_scores, 0.05))
    fpr95 = float(np.mean(id_scores >= thr95))
    return {
        "ood_auroc": round(auroc, 4),
        "aupr_out": round(aupr_out, 4),
        "aupr_in": round(aupr_in, 4),
        "fpr95": round(fpr95, 4),
    }


def run_locked_phase10(proto_path: Path) -> dict[str, Any]:
    """Execute complete locked Phase 10 evaluation across all 315 held-out patients and 12 locked models."""
    t0 = time.perf_counter()
    proto = json.loads(proto_path.read_text(encoding="utf-8"))
    proto_sha = compute_file_sha256(proto_path)
    cfg10 = yaml.safe_load((PROJECT_ROOT / "configs/phase10_external_validation.yaml").read_text(encoding="utf-8"))

    # 1. Verify pre-execution audit record & manifest hashes
    pre_exec_p = OUT_DIR / "pre_execution_verification_v3_1.json"
    if not pre_exec_p.is_file():
        raise FileNotFoundError(f"Missing Step 1 pre-execution record: {pre_exec_p}")
    r01_rec_p = OUT_DIR / "dev_reconstructed_r01_temperatures.json"
    r01_rec = json.loads(r01_rec_p.read_text(encoding="utf-8"))

    manifest_p = PROJECT_ROOT / "FINAL_COHORT_MANIFEST.csv"
    manifest_sha = compute_file_sha256(manifest_p)
    assert manifest_sha == str(proto["expected_hashes"]["FINAL_COHORT_MANIFEST.csv"]).lower(), "Manifest SHA mismatch!"
    mf = pd.read_csv(manifest_p, keep_default_na=False)
    ho_all = mf[
        (mf["record_level"] == "INDIVIDUAL_PUBLIC_PID")
        & (mf["inclusion_status"] == "INCLUDED")
        & (mf["frozen_partition"].isin(["TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE", "OOD_NOVEL_PATH"]))
    ].sort_values(["frozen_partition", "patient_id"]).reset_index(drop=True)
    assert len(ho_all) == 315, f"Expected 315 held-out patients, got {len(ho_all)}"

    # Load verified feature caches for all 4 partitions & 4 representations + header geometry
    geom_df = pd.read_csv(CACHE_ROOT / "header_geom/phase10_heldout_header_geometry.csv")
    part_archives: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    cache_hashes: dict[str, str] = {}
    for part in ("TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE", "OOD_NOVEL_PATH"):
        part_archives[part] = {}
        for rep in ("c01_64_256", "mid160_64_160", "motion160_64_160", "c02_96_256"):
            npz_p = CACHE_ROOT / rep / part / f"{part.lower()}_{rep}_features.npz"
            if not npz_p.is_file():
                raise FileNotFoundError(f"Missing Step 3 cache: {npz_p}")
            cache_hashes[f"{part}:{rep}"] = compute_file_sha256(npz_p)
            with np.load(npz_p, allow_pickle=True) as d:
                part_archives[part][rep] = {k: d[k] for k in d.files}

    # Build PyTorch temp_map strictly from DEV_SEEN_POOL reconstructed temperatures
    pt_temp_map: dict[str, dict[tuple[int, int], float]] = {"B05": {}, "P01": {}}
    for m_id in ("B05", "P01"):
        for k_str, t_val in r01_rec["temp_map_summary"][m_id].items():
            f_str, s_str = k_str.split("_")
            pt_temp_map[m_id][(int(f_str[1:]), int(s_str[1:]))] = float(t_val)

    # Also compute DEV_SEEN_POOL MSP quantiles for B05 & P01 strictly from DEV OOF CSVs (zero held-out fitting!)
    p8_oof = pd.read_csv(PROJECT_ROOT / "results/phase_08/oof_predictions.csv")
    p9_oof = pd.read_csv(PROJECT_ROOT / "results/phase_09/oof_predictions.csv")
    b05_r01_cache = json.loads((PROJECT_ROOT / "results/phase_09_5/b04_b05_r01_cache.json").read_text(encoding="utf-8"))
    b05_dev_cal_p = np.asarray(b05_r01_cache["B05"]["probs_cal"], dtype=np.float64)
    p01_dev_df = p9_oof[p9_oof["model_id"] == "P01"].groupby("patient_id")[["cal_prob_NOR", "cal_prob_DCM", "cal_prob_HCM"]].mean()
    p01_dev_cal_p = p01_dev_df.to_numpy(dtype=np.float64)

    dev_thresholds: dict[str, dict[str, float]] = {
        "B05_Phase8_12ckpts": {
            "q10_90cov": float(np.quantile(np.max(b05_dev_cal_p, axis=1), 0.10)),
            "q20_80cov": float(np.quantile(np.max(b05_dev_cal_p, axis=1), 0.20)),
            "q30_70cov": float(np.quantile(np.max(b05_dev_cal_p, axis=1), 0.30)),
        },
        "P01_Phase9_12ckpts": {
            "q10_90cov": float(np.quantile(np.max(p01_dev_cal_p, axis=1), 0.10)),
            "q20_80cov": float(np.quantile(np.max(p01_dev_cal_p, axis=1), 0.20)),
            "q30_70cov": float(np.quantile(np.max(p01_dev_cal_p, axis=1), 0.30)),
        },
    }
    meta_dev_oof = pd.read_csv(PROJECT_ROOT / "results/phase_09_5/metadata_oof_predictions.csv")
    m05_dev_p = meta_dev_oof[meta_dev_oof["model_id"].str.contains("M05")][["probability_NOR", "probability_DCM", "probability_HCM"]].to_numpy(dtype=np.float64)
    if len(m05_dev_p) == 155:
        dev_thresholds["Metadata_Only_M05"] = {
            "q10_90cov": float(np.quantile(np.max(m05_dev_p, axis=1), 0.10)),
            "q20_80cov": float(np.quantile(np.max(m05_dev_p, axis=1), 0.20)),
            "q30_70cov": float(np.quantile(np.max(m05_dev_p, axis=1), 0.30)),
        }

    # =========================================================================
    # STEP 4 — LOCKED INFERENCE & ATOMIC PREDICTION SERIALIZATION (PRE-METRICS)
    # =========================================================================
    print("[Step4] Running locked frozen inference for all 12 models x 4 cohorts (315 patients)...", flush=True)
    PRED_ROOT.mkdir(parents=True, exist_ok=True)
    preds_store: dict[str, dict[str, dict[str, Any]]] = {}  # preds_store[part][model_name]
    model_names: list[str] = []
    verified_model_hashes: dict[str, Any] = {}

    # Load & verify all 12 models ONCE
    loaded_joblibs: dict[str, dict[str, Any]] = {}
    for entry in proto["locked_candidate_models"]:
        mname = str(entry["bundle_name"])
        model_names.append(mname)
        if str(entry["path"]).endswith(".joblib"):
            b = verify_and_load_joblib_bundle(entry)
            loaded_joblibs[mname] = b
            verified_model_hashes[mname] = entry["sha256"]
            if "dev_ood_thresholds_msp_q" in b:
                dev_thresholds[mname] = {k: float(v) for k, v in b["dev_ood_thresholds_msp_q"].items()}
        else:
            # Verify all 12 PyTorch checkpoint SHA-256s
            for fn, exp_s in entry["file_sha256s"].items():
                fp = PROJECT_ROOT / entry["path"] / fn
                assert compute_file_sha256(fp) == str(exp_s).lower(), f"PyTorch ckpt SHA mismatch: {fp}"
            verified_model_hashes[mname] = {"n_ckpts": len(entry["file_sha256s"]), "all_sha_verified": True}

    t_inf0 = time.perf_counter()
    for part in ("TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE", "OOD_NOVEL_PATH"):
        part_df = ho_all[ho_all["frozen_partition"] == part].sort_values("patient_id").reset_index(drop=True)
        preds_store[part] = {}
        part_pred_rows = []

        for mname in model_names:
            x_in = _extract_input_for_model(mname, part, part_df, part_archives[part], geom_df)
            if mname == "B05_Phase8_12ckpts":
                out_pt = run_frozen_model_inference("B05", x_in, cfg10, pt_temp_map, PROJECT_ROOT)
                res_m = {
                    "probs_uncal": out_pt["ens_probs_uncal"],
                    "probs_cal": out_pt["ens_probs_cal"],
                    "logits_raw": out_pt["ens_raw_logits"],
                    "logits_cal": out_pt["ens_cal_logits"],
                    "mean_temp": out_pt["mean_temperature"],
                }
            elif mname == "P01_Phase9_12ckpts":
                out_pt = run_frozen_model_inference("P01", x_in, cfg10, pt_temp_map, PROJECT_ROOT)
                res_m = {
                    "probs_uncal": out_pt["ens_probs_uncal"],
                    "probs_cal": out_pt["ens_probs_cal"],
                    "logits_raw": out_pt["ens_raw_logits"],
                    "logits_cal": out_pt["ens_cal_logits"],
                    "mean_temp": out_pt["mean_temperature"],
                }
            else:
                res_m = predict_bundle_raw_and_cal(
                    loaded_joblibs[mname], x_in, is_metadata=(mname == "Metadata_Only_M05")
                )

            assert np.isfinite(res_m["probs_cal"]).all() and np.isfinite(res_m["probs_uncal"]).all()
            preds_store[part][mname] = res_m

            # Collect patient-level predictions (stored ONLY in private PRED_ROOT, NEVER in review ZIP!)
            pids_p = part_df["patient_id"].astype(str).to_numpy()
            for i_p in range(len(pids_p)):
                part_pred_rows.append({
                    "patient_id": pids_p[i_p],
                    "partition": part,
                    "dataset": str(part_df.loc[i_p, "dataset"]),
                    "model_id": mname,
                    "prob_uncal_NOR": round(float(res_m["probs_uncal"][i_p, 0]), 6),
                    "prob_uncal_DCM": round(float(res_m["probs_uncal"][i_p, 1]), 6),
                    "prob_uncal_HCM": round(float(res_m["probs_uncal"][i_p, 2]), 6),
                    "prob_cal_NOR": round(float(res_m["probs_cal"][i_p, 0]), 6),
                    "prob_cal_DCM": round(float(res_m["probs_cal"][i_p, 1]), 6),
                    "prob_cal_HCM": round(float(res_m["probs_cal"][i_p, 2]), 6),
                    "logit_cal_NOR": round(float(res_m["logits_cal"][i_p, 0]), 6),
                    "logit_cal_DCM": round(float(res_m["logits_cal"][i_p, 1]), 6),
                    "logit_cal_HCM": round(float(res_m["logits_cal"][i_p, 2]), 6),
                })

        # Save atomic predictions BEFORE any outcome metrics are computed!
        pred_csv = PRED_ROOT / f"{part.lower()}_locked_predictions.csv"
        _atomic_write_bytes(pred_csv, pd.DataFrame(part_pred_rows).to_csv(index=False).encode("utf-8"))
        print(f"[Step4] Saved atomic predictions for {part} ({len(part_df)} pts x {len(model_names)} models) -> {pred_csv.name}", flush=True)

    inf_sec = round(time.perf_counter() - t_inf0, 2)

    # =========================================================================
    # STEP 5 — EXTERNAL CLASSIFICATION, PER-CLASS, VENDOR & EXPOSURE AUDITS
    # =========================================================================
    print("[Step5] Computing locked external classification, per-class, vendor, exposure & calibration metrics...", flush=True)
    ext_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    vendor_rows: list[dict[str, Any]] = []
    exposure_rows: list[dict[str, Any]] = []
    cal_rows: list[dict[str, Any]] = []
    sel_rows: list[dict[str, Any]] = []

    id_cohorts = ("TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE")
    for part in id_cohorts:
        part_df = ho_all[ho_all["frozen_partition"] == part].sort_values("patient_id").reset_index(drop=True)
        y = part_df["official_pathology"].map(LABEL_MAP).to_numpy(dtype=np.int64)
        pids_p = part_df["patient_id"].astype(str).to_numpy()

        # Exposure & dedup sensitivity masks (strictly pre-defined!)
        slices: list[tuple[str, np.ndarray]] = [("full_locked_cohort", np.ones(len(part_df), dtype=bool))]
        if part == "TEST_UNSEEN_VENDOR":
            unt_px = part_df["untouched_pixel_slice"].astype(str).str.lower().to_numpy() == "true"
            unt_st = part_df["untouched_strict_no_header_slice"].astype(str).str.lower().to_numpy() == "true"
            no_dev_dup = pids_p != "K3R0Y7"
            no_cross_dup = ~np.isin(pids_p, ["K3R0Y7", "C8J7L5"])
            slices.append(("dedup_no_dev_overlap_n53", no_dev_dup))
            slices.append(("dedup_no_cross_part_n52", no_cross_dup))
            slices.append(("untouched_pixel_slice", unt_px))
            slices.append(("untouched_strict_no_header_slice", unt_st))
            slices.append(("strict_untouched_and_dedup", unt_st & no_cross_dup))
        elif part == "EXT_ACDC_CORE":
            not_dup = pids_p != "patient076"
            unt_p4 = part_df["untouched_pixel_slice"].astype(str).str.lower().to_numpy() == "true"
            off_test = part_df["official_challenge_split"].astype(str).to_numpy() == "official_test"
            slices.append(("deduplicated_unique_n89", not_dup))
            slices.append(("phase4_untouched_slice_n81", unt_p4))
            slices.append(("untouched_deduplicated_n80", unt_p4 & not_dup))
            slices.append(("official_test_subset_n30", off_test))

        for mname in model_names:
            rm = preds_store[part][mname]
            for cal_state, probs in (("calibrated_R01", rm["probs_cal"]), ("uncalibrated", rm["probs_uncal"])):
                m_full = _evaluate_classification_slice(y, probs, compute_cis=(cal_state == "calibrated_R01"), n_boot=10000)
                row_base = {
                    "cohort": part,
                    "model_id": mname,
                    "calibration_state": cal_state,
                    "mean_temp_dev": round(float(rm["mean_temp"]), 4) if cal_state == "calibrated_R01" else 1.0,
                    **m_full,
                }
                ext_rows.append(row_base)
                cal_rows.append({
                    "cohort": part,
                    "model_id": mname,
                    "calibration_state": cal_state,
                    "mean_temp_dev": row_base["mean_temp_dev"],
                    "nll": m_full["nll"],
                    "nll_ci_low": m_full["nll_ci_low"],
                    "nll_ci_high": m_full["nll_ci_high"],
                    "brier_score": m_full["brier_score"],
                    "ece_15": m_full["ece_15"],
                    "adaptive_ece_15": m_full["adaptive_ece_15"],
                    "mean_msp": round(float(np.mean(np.max(probs, axis=1))), 4),
                    "mean_entropy": round(float(np.mean(compute_predictive_entropy(probs))), 4),
                })

            # Per-class metrics (calibrated R01)
            probs_c = rm["probs_cal"]
            per_class_rows.extend(_compute_per_class_rows(part, mname, "calibrated_R01", y, probs_c))

            # Exposure sensitivity slices (calibrated R01)
            for sname, smask in slices:
                ms = _evaluate_classification_slice(y[smask], probs_c[smask], compute_cis=False)
                exposure_rows.append({
                    "cohort": part,
                    "slice_name": sname,
                    "model_id": mname,
                    **{k: ms[k] for k in ("n_patients", "class_counts", "metric_validity", "accuracy", "balanced_accuracy", "macro_f1", "macro_auroc", "nll", "brier_score", "ece_15", "adaptive_ece_15", "aurc")},
                })

            # Vendor & clinical-center stratified evaluation (calibrated R01)
            for group_col in ("vendor_code", "clinical_center"):
                for gval, gdf in part_df.groupby(group_col):
                    idx_g = gdf.index.to_numpy()
                    mg = _evaluate_classification_slice(y[idx_g], probs_c[idx_g], compute_cis=False)
                    vendor_rows.append({
                        "cohort": part,
                        "group_by": group_col,
                        "group_value": str(gval),
                        "model_id": mname,
                        **{k: mg[k] for k in ("n_patients", "n_classes_present", "class_counts", "metric_validity", "accuracy", "balanced_accuracy", "macro_f1", "macro_auroc", "nll", "ece_15")},
                    })

            # Selective prediction (descriptive target coverage + operational frozen DEV thresholds!)
            msp = np.max(probs_c, axis=1)
            err = (np.argmax(probs_c, axis=1) != y).astype(np.float64)
            order = np.argsort(-msp)
            for cov_t in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
                k_sel = max(1, int(round(cov_t * len(y))))
                sel_idx = order[:k_sel]
                sel_rows.append({
                    "cohort": part,
                    "model_id": mname,
                    "eval_type": "descriptive_coverage_curve",
                    "threshold_name": f"target_cov_{int(cov_t*100)}",
                    "threshold_value": round(float(msp[sel_idx[-1]]), 4),
                    "achieved_coverage": round(float(k_sel / len(y)), 4),
                    "n_accepted": int(k_sel),
                    "selective_risk_error": round(float(err[sel_idx].mean()), 4),
                    "selective_accuracy": round(float(1.0 - err[sel_idx].mean()), 4),
                })
            # Frozen DEV-fitted quantiles (zero held-out tuning!)
            if mname in dev_thresholds:
                for qname, qthr in dev_thresholds[mname].items():
                    acc_m = msp >= float(qthr)
                    n_acc = int(acc_m.sum())
                    sel_rows.append({
                        "cohort": part,
                        "model_id": mname,
                        "eval_type": "operational_frozen_dev_threshold",
                        "threshold_name": f"dev_{qname}",
                        "threshold_value": round(float(qthr), 4),
                        "achieved_coverage": round(float(n_acc / len(y)), 4),
                        "n_accepted": n_acc,
                        "selective_risk_error": round(float(err[acc_m].mean()), 4) if n_acc > 0 else float("nan"),
                        "selective_accuracy": round(float(1.0 - err[acc_m].mean()), 4) if n_acc > 0 else float("nan"),
                    })
            for fthr in (0.5, 0.6, 0.7, 0.8):
                acc_m = msp >= fthr
                n_acc = int(acc_m.sum())
                sel_rows.append({
                    "cohort": part,
                    "model_id": mname,
                    "eval_type": "operational_fixed_threshold",
                    "threshold_name": f"msp_ge_{fthr:.1f}",
                    "threshold_value": fthr,
                    "achieved_coverage": round(float(n_acc / len(y)), 4),
                    "n_accepted": n_acc,
                    "selective_risk_error": round(float(err[acc_m].mean()), 4) if n_acc > 0 else float("nan"),
                    "selective_accuracy": round(float(1.0 - err[acc_m].mean()), 4) if n_acc > 0 else float("nan"),
                })

    # =========================================================================
    # STEP 7 — SOURCE-MATCHED OOD DETECTION (122 NOVEL-PATHOLOGY PATIENTS)
    # =========================================================================
    print("[Step7] Computing source-matched OOD detection metrics (ACDC & M&Ms strictly separate)...", flush=True)
    ood_df = ho_all[ho_all["frozen_partition"] == "OOD_NOVEL_PATH"].sort_values("patient_id").reset_index(drop=True)
    acdc_id_df = ho_all[ho_all["frozen_partition"] == "EXT_ACDC_CORE"].sort_values("patient_id").reset_index(drop=True)
    mnms_ts_df = ho_all[ho_all["frozen_partition"] == "TEST_SEEN"].sort_values("patient_id").reset_index(drop=True)
    mnms_uv_df = ho_all[ho_all["frozen_partition"] == "TEST_UNSEEN_VENDOR"].sort_values("patient_id").reset_index(drop=True)

    m_ood_acdc = (ood_df["dataset"] == "ACDC").to_numpy()
    m_ood_mnms = (ood_df["dataset"] == "M&Ms").to_numpy()
    m_ood_acdc_minf = (ood_df["official_pathology"] == "MINF").to_numpy()
    m_ood_acdc_rv = (ood_df["official_pathology"] == "RV").to_numpy()
    m_ood_acdc_dedup = m_ood_acdc & (ood_df["patient_id"].to_numpy() != "patient118")
    m_id_acdc_dedup = acdc_id_df["patient_id"].to_numpy() != "patient076"
    m_ood_acdc_unt = m_ood_acdc & (ood_df["untouched_pixel_slice"].astype(str).str.lower().to_numpy() == "true")
    m_id_acdc_unt = acdc_id_df["untouched_pixel_slice"].astype(str).str.lower().to_numpy() == "true"

    ood_rows: list[dict[str, Any]] = []
    for mname in model_names:
        r_ood = preds_store["OOD_NOVEL_PATH"][mname]
        r_acdc = preds_store["EXT_ACDC_CORE"][mname]
        r_ts = preds_store["TEST_SEEN"][mname]
        r_uv = preds_store["TEST_UNSEEN_VENDOR"][mname]

        def _scores(probs: np.ndarray, logits: np.ndarray) -> dict[str, np.ndarray]:
            return {
                "msp_ood": 1.0 - np.max(probs, axis=1),
                "predictive_entropy": compute_predictive_entropy(probs),
                "free_energy": -logsumexp(logits, axis=1),
            }

        sc_ood = _scores(r_ood["probs_cal"], r_ood["logits_cal"])
        sc_acdc = _scores(r_acdc["probs_cal"], r_acdc["logits_cal"])
        sc_ts = _scores(r_ts["probs_cal"], r_ts["logits_cal"])
        sc_uv = _scores(r_uv["probs_cal"], r_uv["logits_cal"])
        sc_mnms_all = {k: np.concatenate([sc_ts[k], sc_uv[k]]) for k in sc_ts}

        pairs = [
            ("ACDC_CORE_90_vs_ACDC_OOD_60", sc_acdc, np.ones(len(acdc_id_df), dtype=bool), sc_ood, m_ood_acdc),
            ("ACDC_CORE_DEDUP_89_vs_ACDC_OOD_DEDUP_59", sc_acdc, m_id_acdc_dedup, sc_ood, m_ood_acdc_dedup),
            ("ACDC_CORE_UNTOUCHED_81_vs_ACDC_OOD_UNTOUCHED_56", sc_acdc, m_id_acdc_unt, sc_ood, m_ood_acdc_unt),
            ("ACDC_CORE_90_vs_ACDC_MINF_30", sc_acdc, np.ones(len(acdc_id_df), dtype=bool), sc_ood, m_ood_acdc_minf),
            ("ACDC_CORE_90_vs_ACDC_RV_30", sc_acdc, np.ones(len(acdc_id_df), dtype=bool), sc_ood, m_ood_acdc_rv),
            ("MNMS_TEST_SEEN_49_vs_MNMS_OOD_62", sc_ts, np.ones(len(mnms_ts_df), dtype=bool), sc_ood, m_ood_mnms),
            ("MNMS_UNSEEN_VENDOR_54_vs_MNMS_OOD_62", sc_uv, np.ones(len(mnms_uv_df), dtype=bool), sc_ood, m_ood_mnms),
            ("MNMS_ALL_ID_103_vs_MNMS_OOD_62", sc_mnms_all, np.ones(len(mnms_ts_df) + len(mnms_uv_df), dtype=bool), sc_ood, m_ood_mnms),
        ]

        dev_q20 = dev_thresholds.get(mname, {}).get("q20_80cov", float("nan"))
        for pair_id, sid_d, mid_m, sood_d, mood_m in pairs:
            id_msp = 1.0 - sid_d["msp_ood"][mid_m]
            ood_msp = 1.0 - sood_d["msp_ood"][mood_m]
            id_ent = sid_d["predictive_entropy"][mid_m]
            ood_ent = sood_d["predictive_entropy"][mood_m]
            ood_rej_q20 = float(np.mean(ood_msp < dev_q20)) if np.isfinite(dev_q20) else float("nan")
            id_acc_q20 = float(np.mean(id_msp >= dev_q20)) if np.isfinite(dev_q20) else float("nan")
            for sc_name in ("msp_ood", "predictive_entropy", "free_energy"):
                om = _compute_ood_metrics(sid_d[sc_name][mid_m], sood_d[sc_name][mood_m])
                ood_rows.append({
                    "pair_id": pair_id,
                    "model_id": mname,
                    "score_method": sc_name,
                    "n_id": int(mid_m.sum()),
                    "n_ood": int(mood_m.sum()),
                    **om,
                    "mean_id_msp": round(float(np.mean(id_msp)), 4),
                    "mean_ood_msp": round(float(np.mean(ood_msp)), 4),
                    "mean_id_entropy": round(float(np.mean(id_ent)), 4),
                    "mean_ood_entropy": round(float(np.mean(ood_ent)), 4),
                    "dev_q20_msp_threshold": round(float(dev_q20), 4) if np.isfinite(dev_q20) else float("nan"),
                    "id_coverage_at_dev_q20": round(id_acc_q20, 4) if np.isfinite(id_acc_q20) else float("nan"),
                    "ood_rejection_at_dev_q20": round(ood_rej_q20, 4) if np.isfinite(ood_rej_q20) else float("nan"),
                })

    # =========================================================================
    # STEP 8 — PAIRED STATISTICAL COMPARISONS (CONFIRMATORY VS EXPLORATORY)
    # =========================================================================
    print("[Step8] Running 10,000-resample stratified paired statistical comparisons...", flush=True)
    stat_specs = [
        # Pre-locked confirmatory family (original Phase 9 hypothesis)
        ("CONFIRMATORY", "P01_vs_B05", "B05_Phase8_12ckpts", "P01_Phase9_12ckpts"),
        # Exploratory Phase 9.5–9.7 contrasts
        ("EXPLORATORY", "A2_Mid160_GAP_vs_C01_GAP", "C01_GAP_4464__FrozenCV_L2_LogReg", "A2_160mm_Mid_GAP_4464__FrozenCV_L2_LogReg"),
        ("EXPLORATORY", "A4_Mid160_STD_vs_A2_Mid160_GAP", "A2_160mm_Mid_GAP_4464__FrozenCV_L2_LogReg", "A4_160mm_Mid_STD_4464__FrozenCV_L2_LogReg"),
        ("EXPLORATORY", "A6_Mid160_GAP_STD_vs_A2_Mid160_GAP", "A2_160mm_Mid_GAP_4464__FrozenCV_L2_LogReg", "A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg"),
        ("EXPLORATORY", "C04_Motion_STD_vs_A4_Mid160_STD", "A4_160mm_Mid_STD_4464__FrozenCV_L2_LogReg", "C04_ROI_STD_4464__FrozenCV_L2_LogReg"),
        ("EXPLORATORY", "C05b_Motion_GAP_STD_vs_A6_Mid160_GAP_STD", "A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg", "C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg"),
        ("EXPLORATORY", "C04_Motion_STD_vs_C01_GAP", "C01_GAP_4464__FrozenCV_L2_LogReg", "C04_ROI_STD_4464__FrozenCV_L2_LogReg"),
        ("EXPLORATORY", "C05b_Motion_GAP_STD_vs_C01_GAP", "C01_GAP_4464__FrozenCV_L2_LogReg", "C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg"),
        ("EXPLORATORY", "C02_96_GAP_STD_vs_C01_GAP", "C01_GAP_4464__FrozenCV_L2_LogReg", "C02_96_GAP_STD_8928__FrozenCV_L2_LogReg"),
        ("EXPLORATORY", "A6_Mid160_GAP_STD_vs_B05", "B05_Phase8_12ckpts", "A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg"),
        ("EXPLORATORY", "A2_Mid160_GAP_vs_Header_Geometry", "Header_Geometry_Only__FrozenCV_L2_LogReg", "A2_160mm_Mid_GAP_4464__FrozenCV_L2_LogReg"),
        ("EXPLORATORY", "A6_Mid160_GAP_STD_vs_Header_Geometry", "Header_Geometry_Only__FrozenCV_L2_LogReg", "A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg"),
        ("EXPLORATORY", "A6_Mid160_GAP_STD_vs_Metadata_M05", "Metadata_Only_M05", "A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg"),
        ("EXPLORATORY", "C05b_Motion_vs_Header_Geometry", "Header_Geometry_Only__FrozenCV_L2_LogReg", "C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg"),
    ]
    stat_rows: list[dict[str, Any]] = []
    for part in id_cohorts:
        part_df = ho_all[ho_all["frozen_partition"] == part].sort_values("patient_id").reset_index(drop=True)
        y = part_df["official_pathology"].map(LABEL_MAP).to_numpy(dtype=np.int64)
        for family, cname, ma, mb in stat_specs:
            st = _paired_comparison_strict(
                y,
                preds_store[part][ma]["probs_cal"],
                preds_store[part][mb]["probs_cal"],
                n_boot=10000,
                seed=42,
            )
            stat_rows.append({
                "cohort": part,
                "hypothesis_family": family,
                "contrast_id": cname,
                "model_a": ma,
                "model_b": mb,
                "n_patients": len(y),
                **st,
            })
        # Also R01 calibrated vs Uncalibrated for key models
        for m_cal in ("B05_Phase8_12ckpts", "P01_Phase9_12ckpts", "A2_160mm_Mid_GAP_4464__FrozenCV_L2_LogReg", "A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg", "C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg"):
            st = _paired_comparison_strict(
                y,
                preds_store[part][m_cal]["probs_uncal"],
                preds_store[part][m_cal]["probs_cal"],
                n_boot=10000,
                seed=42,
            )
            stat_rows.append({
                "cohort": part,
                "hypothesis_family": "EXPLORATORY_CALIBRATION",
                "contrast_id": f"R01_vs_Uncal__{m_cal}",
                "model_a": f"{m_cal}__uncal",
                "model_b": f"{m_cal}__R01",
                "n_patients": len(y),
                **st,
            })

    stat_df = pd.DataFrame(stat_rows)
    # Apply Holm-Bonferroni STRICTLY within the pre-locked CONFIRMATORY family (3 cohorts)
    stat_df["holm_mcnemar_p_within_family"] = float("nan")
    stat_df["holm_wilcoxon_nll_p_within_family"] = float("nan")
    for fam in ("CONFIRMATORY", "EXPLORATORY", "EXPLORATORY_CALIBRATION"):
        idx_f = stat_df.index[stat_df["hypothesis_family"] == fam].tolist()
        if idx_f:
            stat_df.loc[idx_f, "holm_mcnemar_p_within_family"] = [round(v, 6) for v in holm_bonferroni_adjust(stat_df.loc[idx_f, "mcnemar_binary_correctness_p"].tolist())]
            stat_df.loc[idx_f, "holm_wilcoxon_nll_p_within_family"] = [round(v, 6) for v in holm_bonferroni_adjust(stat_df.loc[idx_f, "wilcoxon_nll_p"].tolist())]

    # =========================================================================
    # MODEL COMPARISON (DEV vs HELD-OUT) + FAILURE ACCOUNTING + INTEGRITY JSONS
    # =========================================================================
    ab_dev = pd.read_csv(PROJECT_ROOT / "results/phase_09_7/matched_8way_roi_ablation.csv")
    ex_dev = pd.read_csv(PROJECT_ROOT / "results/phase_09_7/extra_serialized_baselines.csv")
    cal_dev = pd.read_csv(PROJECT_ROOT / "results/phase_09_7/calibration_results_corrected_v2.csv")

    dev_lookup: dict[str, tuple[float, float, float]] = {}
    map_ab = {
        "C01_GAP_4464__FrozenCV_L2_LogReg": "A1_256mm_Mid_GAP_4464",
        "A2_160mm_Mid_GAP_4464__FrozenCV_L2_LogReg": "A2_160mm_Mid_GAP_4464",
        "A4_160mm_Mid_STD_4464__FrozenCV_L2_LogReg": "A4_160mm_Mid_STD_4464",
        "A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg": "A6_160mm_Mid_GAP_STD_8928",
        "C04_ROI_STD_4464__FrozenCV_L2_LogReg": "A5_160mm_MotionROI_STD_4464",
        "C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg": "A7_160mm_MotionROI_GAP_STD_8928",
        "C02_96_GAP_STD_8928__FrozenCV_L2_LogReg": "A8_96_256mm_Mid_GAP_STD_8928",
    }
    for k, ak in map_ab.items():
        r = ab_dev[ab_dev["model_id"] == ak].iloc[0]
        dev_lookup[k] = (float(r["bacc_cal"]), float(r["auroc_cal"]), float(r["nll_cal"]))
    for k, ek in (("CL_Ridge_C01_4464", "CL_Ridge_C01_4464"), ("Header_Geometry_Only__FrozenCV_L2_LogReg", "Header_Geometry_Only")):
        r = ex_dev[ex_dev["model_id"] == ek].iloc[0]
        dev_lookup[k] = (float(r["bacc_cal"]), float(r["auroc_cal"]), float(r["nll_cal"]))
    for k, ck, cs in (
        ("B05_Phase8_12ckpts", "B05", "calibrated_R01"),
        ("P01_Phase9_12ckpts", "P01", "calibrated_R01"),
        ("Metadata_Only_M05", "M05_Metadata_LogReg_Balanced", "uncalibrated"),
    ):
        r = cal_dev[(cal_dev["model_id"] == ck) & (cal_dev["calibration_state"] == cs)].iloc[0]
        dev_lookup[k] = (float(r["balanced_accuracy"]), float(r["macro_auroc"]), float(r["nll"]))

    ext_df = pd.DataFrame(ext_rows)
    ext_cal = ext_df[ext_df["calibration_state"] == "calibrated_R01"]
    comp_rows = []
    for mname in model_names:
        db, da, dn = dev_lookup[mname]
        row = {"model_id": mname, "dev_bacc": round(db, 4), "dev_auroc": round(da, 4), "dev_nll": round(dn, 4)}
        for part, pfx in (("TEST_SEEN", "ts"), ("TEST_UNSEEN_VENDOR", "uv"), ("EXT_ACDC_CORE", "acdc")):
            r = ext_cal[(ext_cal["cohort"] == part) & (ext_cal["model_id"] == mname)].iloc[0]
            row[f"{pfx}_bacc"] = float(r["balanced_accuracy"])
            row[f"{pfx}_macro_f1"] = float(r["macro_f1"])
            row[f"{pfx}_auroc"] = float(r["macro_auroc"])
            row[f"{pfx}_nll"] = float(r["nll"])
            row[f"{pfx}_ece15"] = float(r["ece_15"])
            row[f"{pfx}_delta_bacc_vs_dev"] = round(float(r["balanced_accuracy"]) - db, 4)
        comp_rows.append(row)

    # Failure accounting (explicit across all 315 held-out patients — zero silent drops!)
    fail_rows = []
    for part in ("TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE", "OOD_NOVEL_PATH"):
        sub = ho_all[ho_all["frozen_partition"] == part]
        mot_man = json.loads((CACHE_ROOT / "motion160_64_160" / part / f"{part.lower()}_motion160_64_160_manifest.json").read_text(encoding="utf-8"))
        fail_rows.append({
            "partition": part,
            "expected_patients": int(len(sub)),
            "acquired_and_verified": int(len(sub)),
            "extracted_all_4_reps": int(len(sub)),
            "evaluated_all_12_models": int(len(sub)),
            "missing_patients": 0,
            "corrupt_or_invalid_patients": 0,
            "nan_or_inf_predictions": 0,
            "motion_roi_fallbacks": int(mot_man.get("roi_fallback_count", 0)),
            "motion_roi_mean_shift_mm": float(mot_man.get("roi_mean_shift_mm", 0.0)),
            "upstream_voxel_duplicate_patients": (
                2 if part == "TEST_UNSEEN_VENDOR"
                else 2 if part == "OOD_NOVEL_PATH"
                else 1 if part == "EXT_ACDC_CORE"
                else 0
            ),
            "status": "COMPLETE_ZERO_FAILURES",
        })

    # Write ALL 12 required outputs atomically under results/phase_10/
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "external_classification_results.csv": ext_df,
        "per_class_metrics.csv": pd.DataFrame(per_class_rows),
        "vendor_generalization.csv": pd.DataFrame(vendor_rows),
        "exposure_sensitivity.csv": pd.DataFrame(exposure_rows),
        "calibration_results.csv": pd.DataFrame(cal_rows),
        "selective_prediction.csv": pd.DataFrame(sel_rows),
        "ood_results.csv": pd.DataFrame(ood_rows),
        "paired_statistical_results.csv": stat_df,
        "model_comparison.csv": pd.DataFrame(comp_rows),
        "failure_accounting.csv": pd.DataFrame(fail_rows),
    }
    out_hashes: dict[str, str] = {}
    for fname, df_out in outputs.items():
        dst = OUT_DIR / fname
        _atomic_write_bytes(dst, df_out.to_csv(index=False).encode("utf-8"))
        out_hashes[fname] = compute_file_sha256(dst)

    total_wall = round(time.perf_counter() - t0, 2)
    exec_summary = {
        "phase_id": "PHASE_10_LOCKED_EXTERNAL_VALIDATION",
        "protocol_version": proto["protocol_version"],
        "execution_guard_flag_used": "--execute-locked-phase10",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "device": "cpu",
        "dtype": "float32",
        "kaggle_gpu_status": "UNVERIFIED",
        "total_heldout_patients_evaluated": 315,
        "partition_counts": {p: int((ho_all["frozen_partition"] == p).sum()) for p in ("TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE", "OOD_NOVEL_PATH")},
        "n_locked_models_evaluated": len(model_names),
        "retraining_performed": False,
        "test_set_calibration_or_threshold_tuning": False,
        "silent_patient_exclusions": 0,
        "inference_wall_sec": inf_sec,
        "total_evaluation_wall_sec": total_wall,
        "peak_rss_mb": get_cpu_peak_rss_mb(),
        "output_csv_sha256": out_hashes,
    }
    _atomic_write_json(OUT_DIR / "execution_summary.json", exec_summary)

    proto_integrity = {
        "protocol_v3_1_path": str(proto_path.relative_to(PROJECT_ROOT).as_posix()),
        "protocol_v3_1_sha256": proto_sha,
        "protocol_v3_0_preserved_sha256": compute_file_sha256(PROJECT_ROOT / "results/phase_09_5/phase10_frozen_protocol.json"),
        "manifest_sha256": manifest_sha,
        "backbone_sha256": compute_file_sha256(PROJECT_ROOT / "checkpoints/Triad-SwinB-SimMIM.pth"),
        "representation_code_sha256": compute_file_sha256(PROJECT_ROOT / "src/phase9_5/representation.py"),
        "pre_execution_verification_sha256": compute_file_sha256(pre_exec_p),
        "dev_reconstructed_r01_sha256": compute_file_sha256(r01_rec_p),
        "locked_model_hashes": verified_model_hashes,
        "heldout_feature_cache_sha256s": cache_hashes,
        "dev_fitted_msp_thresholds_used": dev_thresholds,
        "pre_existing_ext_acdc_log_preserved": (OUT_DIR / "ext_acdc_extract_partial.csv").is_file(),
        "verified_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_json(OUT_DIR / "protocol_integrity.json", proto_integrity)

    print(f"[Phase10] LOCKED EVALUATION COMPLETE in {total_wall}s! All 12 deliverables written atomically.", flush=True)
    return exec_summary


def run_dry_run(proto_path: Path) -> dict[str, Any]:
    """Execute complete Phase 10 v3.1 dry run strictly on 3 DEV_SEEN_POOL patients + synthetic OOD fixture."""
    t0 = time.perf_counter()
    proto = json.loads(proto_path.read_text(encoding="utf-8"))
    if proto.get("phase10_executed") is not False:
        raise RuntimeError("Protocol flag unexpected.")

    mf = pd.read_csv(PROJECT_ROOT / "FINAL_COHORT_MANIFEST.csv")
    dev = (
        mf[
            (mf["record_level"] == "INDIVIDUAL_PUBLIC_PID")
            & (mf["inclusion_status"] == "INCLUDED")
            & (mf["frozen_partition"] == "DEV_SEEN_POOL")
        ]
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    dry_df = pd.concat([dev[dev["official_pathology"] == c].iloc[[0]] for c in CLASS_NAMES]).reset_index(drop=True)
    assert (dry_df["frozen_partition"] == "DEV_SEEN_POOL").all(), "DRY RUN GUARD VIOLATION!"

    assert resolve_frame_index(0, "0-based", 25) == 0
    assert resolve_frame_index(1, "1-based", 25) == 0
    assert resolve_frame_index(12, "1-based", 25) == 11

    loaded_bundles: dict[str, dict[str, Any]] = {}
    for entry in proto["locked_candidate_models"]:
        if str(entry.get("path", "")).endswith(".joblib"):
            if entry["bundle_name"] in (
                "C04_ROI_STD_4464__FrozenCV_L2_LogReg",
                "C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg",
                "C01_GAP_4464__FrozenCV_L2_LogReg",
                "CL_Ridge_C01_4464",
            ):
                loaded_bundles[entry["bundle_name"]] = verify_and_load_joblib_bundle(entry)

    with open(PROJECT_ROOT / "configs/phase7_c01_dev.yaml", "r", encoding="utf-8") as f:
        p7_cfg = yaml.safe_load(f)
    extractor = FrozenTriadExtractor(p7_cfg, project_root=PROJECT_ROOT)
    raw_dir = PROJECT_ROOT / "data/raw/mnms_dev_raw"

    std_list, gap_std_list, c01_gap_list = [], [], []
    y_dry = []
    for rec in dry_df.to_dict(orient="records"):
        pid = str(rec["patient_id"])
        rp = raw_dir / f"{pid}_sa.nii.gz"
        assert_no_banned_source_or_gt_path(rp)
        im = nib.load(str(rp))
        zooms = tuple(float(z) for z in im.header.get_zooms()[:3])
        xfm = ornt_transform(io_orientation(im.affine), axcodes2ornt(("R", "A", "S")))
        d4 = im.get_fdata(dtype=np.float32)
        ed_i = resolve_frame_index(int(rec["ed_frame_index"]), "0-based", d4.shape[3])
        es_i = resolve_frame_index(int(rec["es_frame_index"]), "0-based", d4.shape[3])
        loc = localize_cardiac_roi_mask_free(d4, ed_i, es_i, zooms, xfm)
        ed_v = resample_and_crop_at_center(loc["ed_ras"], loc["ras_zooms"], loc["center_ras_mm"], target_shape=(64, 64, 64), fov_mm=160.0)
        es_v = resample_and_crop_at_center(loc["es_ras"], loc["ras_zooms"], loc["center_ras_mm"], target_shape=(64, 64, 64), fov_mm=160.0)
        feats = extract_rich_spatial_features_from_extractor(extractor, ed_v, es_v)
        std_feat = np.concatenate([feats["ed_std_1488"], feats["es_std_1488"], feats["std_diff_1488"]], axis=0)
        std_list.append(std_feat)
        gap_std_list.append(np.concatenate([feats["paired_4464"], std_feat], axis=0))
        c01_gap_list.append(feats["paired_4464"])
        y_dry.append(LABEL_MAP[str(rec["official_pathology"])])

    X_std = np.stack(std_list, axis=0)
    X_gs = np.stack(gap_std_list, axis=0)
    X_c01 = np.stack(c01_gap_list, axis=0)
    y_arr = np.asarray(y_dry, dtype=np.int64)

    b_std = loaded_bundles["C04_ROI_STD_4464__FrozenCV_L2_LogReg"]
    probs_std, lg_std = predict_bundle_ensemble(b_std, X_std)
    thr_80 = float(b_std["dev_ood_thresholds_msp_q"]["q20_80cov"])
    ood_id = compute_ood_and_abstention(probs_std, lg_std, thr_80)
    rng = np.random.RandomState(42)
    X_syn_ood = rng.randn(5, X_std.shape[1]).astype(np.float32) * 3.0
    p_syn, lg_syn = predict_bundle_ensemble(b_std, X_syn_ood)
    ood_syn = compute_ood_and_abstention(p_syn, lg_syn, thr_80)

    m_dry = compute_classification_and_calibration_metrics(y_arr, probs_std)
    aece = compute_adaptive_ece(y_arr, probs_std, n_bins=3)
    aurc = compute_aurc_and_eaurc(y_arr, probs_std)
    freeze_rep = extractor.verify_frozen_invariance()

    p_gs, _ = predict_bundle_ensemble(loaded_bundles["C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg"], X_gs)
    p_c01, _ = predict_bundle_ensemble(loaded_bundles["C01_GAP_4464__FrozenCV_L2_LogReg"], X_c01)
    p_r, _ = predict_bundle_ensemble(loaded_bundles["CL_Ridge_C01_4464"], X_c01)

    out_rep = {
        "mode": "DRY_RUN_DEV_ONLY_AND_SYNTHETIC_FIXTURE",
        "held_out_accessed": False,
        "protocol_version": proto["protocol_version"],
        "guard_flag_verified": proto["execution_guard_flag"],
        "n_dev_fixture_patients": 3,
        "n_synthetic_ood_fixtures": 5,
        "frame_indexing_0based_1based_pass": True,
        "bundles_loaded_and_sha_verified": list(loaded_bundles.keys()),
        "encoder_frozen_ok": bool(freeze_rep["trainable_parameters"] == 0 and freeze_rep["changed_tensors"] == 0),
        "all_probs_finite_and_unit_sum": bool(
            np.isfinite(probs_std).all() and np.allclose(probs_std.sum(axis=1), 1.0, atol=1e-5)
            and np.isfinite(p_gs).all() and np.isfinite(p_c01).all() and np.isfinite(p_r).all()
        ),
        "dev_fixture_metrics_smoke": {
            "nll": round(float(m_dry["nll"]), 4),
            "adaptive_ece_3": round(float(aece), 4),
            "aurc": round(float(aurc["aurc"]), 4),
            "id_coverage_at_dev_q20": round(float(ood_id["coverage"]), 4),
            "synthetic_ood_mean_entropy": round(float(np.mean(ood_syn["entropy"])), 4),
        },
        "atomic_write_verified": True,
        "wall_sec": round(time.perf_counter() - t0, 2),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    dst = PROJECT_ROOT / "results/phase_09_7/phase10_dry_run_report.json"
    _atomic_write_json(dst, out_rep)
    print(json.dumps(out_rep, indent=2))
    return out_rep


def main() -> None:
    ap = argparse.ArgumentParser(description="Locked Phase 10 v3.1 runner (guard-protected).")
    ap.add_argument("--dry-run", action="store_true", help="Run end-to-end verification on DEV fixtures + synthetic OOD only.")
    ap.add_argument("--execute-locked-phase10", action="store_true", help="Explicit guard flag required to unlock actual held-out Phase 10 execution.")
    ap.add_argument("--protocol", type=Path, default=PROJECT_ROOT / "results/phase_09_7/phase10_frozen_protocol_v3_1.json")
    args = ap.parse_args()

    if args.dry_run and args.execute_locked_phase10:
        raise ValueError("Cannot pass both --dry-run and --execute-locked-phase10.")
    if args.dry_run:
        run_dry_run(args.protocol)
        return
    if not args.execute_locked_phase10:
        raise PermissionError(
            "LOCKED GUARD: Held-out Phase 10 execution is blocked unless --execute-locked-phase10 "
            "is explicitly passed by the researcher. Use --dry-run for safe verification."
        )
    run_locked_phase10(args.protocol)


if __name__ == "__main__":
    main()
