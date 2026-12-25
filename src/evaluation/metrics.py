"""Classification, calibration, bootstrap CI, and paired statistical metrics for Phase 8."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import binomtest, rankdata
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.models.baselines import CLASS_NAMES


def validate_probabilities(probs: np.ndarray) -> np.ndarray:
    """Validate finite probability matrix with unit row sums in [0, 1]."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(CLASS_NAMES):
        raise ValueError(f"Expected probs shape (N, {len(CLASS_NAMES)}), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Probabilities contain NaN or Inf.")
    if (arr < -1e-6).any() or (arr > 1.0 + 1e-6).any():
        raise ValueError("Probabilities fall outside [0, 1].")
    row_sums = arr.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-4):
        raise ValueError(f"Probability rows must sum to 1.0 (min={row_sums.min()}, max={row_sums.max()})")
    return np.clip(arr, 0.0, 1.0)


def compute_nll(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Compute multiclass negative log-likelihood."""
    p = np.clip(probs, 1e-7, 1.0)
    idx = np.arange(len(y_true))
    return float(-np.mean(np.log(p[idx, y_true])))


def compute_brier_score(y_true: np.ndarray, probs: np.ndarray, num_classes: int = 3) -> float:
    """Compute multiclass Brier score sum_k (p_k - y_k)^2 averaged over patients."""
    y_onehot = np.eye(num_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Compute top-label Expected Calibration Error across equal-width confidence bins."""
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == y_true).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc_b = float(correct[mask].mean())
            conf_b = float(conf[mask].mean())
            ece += (cnt / n) * abs(acc_b - conf_b)
    return float(ece)


def _fast_binary_auroc(y_bin: np.ndarray, scores: np.ndarray) -> float:
    """Exact tie-aware binary AUROC matching sklearn.metrics.roc_auc_score."""
    pos = int(y_bin.sum())
    neg = int(len(y_bin) - pos)
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = rankdata(scores, method="average")
    pos_rank_sum = float(ranks[y_bin == 1].sum())
    return float((pos_rank_sum - pos * (pos + 1) / 2.0) / (pos * neg))


def _fast_macro_auroc(y_true: np.ndarray, probs: np.ndarray, num_classes: int = 3) -> float:
    vals = [_fast_binary_auroc((y_true == k).astype(np.int64), probs[:, k]) for k in range(num_classes)]
    valid = [v for v in vals if np.isfinite(v)]
    return float(np.mean(valid)) if len(valid) == num_classes else float("nan")


def compute_classification_and_calibration_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    class_names: tuple[str, ...] = CLASS_NAMES,
    ece_bins: int = 15,
) -> dict[str, Any]:
    """Compute patient-level primary, calibration, and per-class metrics."""
    y = np.asarray(y_true, dtype=np.int64)
    p = validate_probabilities(probs)
    preds = np.argmax(p, axis=1)
    k_list = list(range(len(class_names)))

    bacc = float(balanced_accuracy_score(y, preds))
    macro_f1 = float(f1_score(y, preds, labels=k_list, average="macro", zero_division=0))
    acc = float(accuracy_score(y, preds))
    mcc = float(matthews_corrcoef(y, preds))
    cm = confusion_matrix(y, preds, labels=k_list)

    per_class: dict[str, dict[str, float | int]] = {}
    prec, rec, f1_arr, sup_arr = precision_recall_fscore_support(
        y, preds, labels=k_list, zero_division=0
    )
    auroc_vals: list[float] = []
    auprc_vals: list[float] = []
    for idx, cname in enumerate(class_names):
        y_bin = (y == idx).astype(np.int64)
        tp = int(cm[idx, idx])
        fn = int(cm[idx, :].sum() - tp)
        fp = int(cm[:, idx].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

        if 0 < int(y_bin.sum()) < len(y_bin):
            auc_c = float(roc_auc_score(y_bin, p[:, idx]))
            ap_c = float(average_precision_score(y_bin, p[:, idx]))
        else:
            auc_c = float("nan")
            ap_c = float("nan")
        auroc_vals.append(auc_c)
        auprc_vals.append(ap_c)

        per_class[cname] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "sensitivity": sens,
            "specificity": spec,
            "f1_score": float(f1_arr[idx]),
            "auroc": auc_c,
            "auprc": ap_c,
            "support": int(sup_arr[idx]),
        }

    macro_auroc = float(np.mean(auroc_vals)) if all(np.isfinite(auroc_vals)) else float("nan")
    macro_auprc = float(np.mean(auprc_vals)) if all(np.isfinite(auprc_vals)) else float("nan")

    return {
        "n_patients": int(len(y)),
        "balanced_accuracy": bacc,
        "macro_f1": macro_f1,
        "accuracy": acc,
        "macro_auroc": macro_auroc,
        "macro_auprc": macro_auprc,
        "mcc": mcc,
        "nll": compute_nll(y, p),
        "brier_score": compute_brier_score(y, p, num_classes=len(class_names)),
        "ece": compute_ece(y, p, n_bins=ece_bins),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def _bootstrap_metric_bundle(y: np.ndarray, p: np.ndarray, ece_bins: int = 15) -> dict[str, float]:
    """Lightweight fast metric evaluation used inside bootstrap loops."""
    preds = np.argmax(p, axis=1)
    cm = np.zeros((3, 3), dtype=np.int64)
    np.add.at(cm, (y, preds), 1)
    tp = np.diag(cm).astype(np.float64)
    actual = cm.sum(axis=1).astype(np.float64)
    predicted = cm.sum(axis=0).astype(np.float64)
    recalls = np.where(actual > 0, tp / np.maximum(actual, 1.0), 0.0)
    f1s = np.where((2 * tp + (predicted - tp) + (actual - tp)) > 0, (2.0 * tp) / np.maximum(predicted + actual, 1.0), 0.0)

    return {
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "accuracy": float(np.mean(preds == y)),
        "macro_auroc": _fast_macro_auroc(y, p, num_classes=3),
        "nll": compute_nll(y, p),
        "brier_score": compute_brier_score(y, p, num_classes=3),
        "ece": compute_ece(y, p, n_bins=ece_bins),
    }


def bootstrap_patient_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    n_resamples: int = 10000,
    seed: int = 42,
    ece_bins: int = 15,
) -> dict[str, dict[str, float]]:
    """Stratified patient-level bootstrap 95% confidence intervals."""
    y = np.asarray(y_true, dtype=np.int64)
    p = validate_probabilities(probs)
    rng = np.random.RandomState(seed)

    class_indices = [np.flatnonzero(y == k) for k in range(len(CLASS_NAMES))]
    point = compute_classification_and_calibration_metrics(y, p, ece_bins=ece_bins)

    metric_names = (
        "balanced_accuracy",
        "macro_f1",
        "accuracy",
        "macro_auroc",
        "nll",
        "brier_score",
        "ece",
    )
    samples: dict[str, list[float]] = {m: [] for m in metric_names}

    for _ in range(int(n_resamples)):
        boot_idx = np.concatenate(
            [rng.choice(idxs, size=len(idxs), replace=True) for idxs in class_indices]
        )
        res = _bootstrap_metric_bundle(y[boot_idx], p[boot_idx], ece_bins=ece_bins)
        for m in metric_names:
            samples[m].append(res[m])

    summary: dict[str, dict[str, float]] = {}
    for m in metric_names:
        arr = np.asarray(samples[m], dtype=np.float64)
        summary[m] = {
            "point": float(point[m]),
            "boot_mean": float(np.mean(arr)),
            "boot_std": float(np.std(arr, ddof=1)),
            "ci_low_95": float(np.percentile(arr, 2.5)),
            "ci_high_95": float(np.percentile(arr, 97.5)),
        }
    return summary


def paired_model_comparison(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired stratified patient-level bootstrap difference (B - A) and McNemar exact test."""
    y = np.asarray(y_true, dtype=np.int64)
    pa = validate_probabilities(probs_a)
    pb = validate_probabilities(probs_b)
    rng = np.random.RandomState(seed)

    class_indices = [np.flatnonzero(y == k) for k in range(len(CLASS_NAMES))]
    pt_a = _bootstrap_metric_bundle(y, pa)
    pt_b = _bootstrap_metric_bundle(y, pb)

    deltas: dict[str, list[float]] = {"balanced_accuracy": [], "macro_f1": [], "macro_auroc": []}
    for _ in range(int(n_resamples)):
        boot_idx = np.concatenate(
            [rng.choice(idxs, size=len(idxs), replace=True) for idxs in class_indices]
        )
        ra = _bootstrap_metric_bundle(y[boot_idx], pa[boot_idx])
        rb = _bootstrap_metric_bundle(y[boot_idx], pb[boot_idx])
        for m in deltas:
            deltas[m].append(rb[m] - ra[m])

    # Exact McNemar test on paired binary patient-level correctness
    ca = np.argmax(pa, axis=1) == y
    cb = np.argmax(pb, axis=1) == y
    n01 = int(np.sum((~ca) & cb))  # A wrong, B right
    n10 = int(np.sum(ca & (~cb)))  # A right, B wrong
    n_disc = n01 + n10
    mcnemar_p = float(binomtest(min(n01, n10), n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0

    out: dict[str, Any] = {
        "mcnemar_b_better_a_wrong": n01,
        "mcnemar_a_better_b_wrong": n10,
        "mcnemar_p_value": mcnemar_p,
    }
    for m, diff_list in deltas.items():
        arr = np.asarray(diff_list, dtype=np.float64)
        # Two-sided paired bootstrap p-value testing delta != 0 around empirical distribution
        p_pos = float(np.mean(arr >= 0.0))
        p_neg = float(np.mean(arr <= 0.0))
        p_val = float(min(1.0, 2.0 * min(p_pos, p_neg)))
        out[m] = {
            "point_diff": float(pt_b[m] - pt_a[m]),
            "ci_low_95": float(np.percentile(arr, 2.5)),
            "ci_high_95": float(np.percentile(arr, 97.5)),
            "p_value": p_val,
        }
    return out
