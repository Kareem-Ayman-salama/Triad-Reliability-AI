"""Out-of-distribution scoring, dev-fitted thresholding, and paired OOD AUROC comparison."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def compute_ood_scores(probs: np.ndarray, logits_eff: np.ndarray) -> dict[str, np.ndarray]:
    """Compute OOD scores where higher values strictly indicate stronger OOD evidence."""
    p = np.asarray(probs, dtype=np.float64)
    z = np.asarray(logits_eff, dtype=np.float64)
    if p.ndim != 2 or z.ndim != 2 or p.shape != z.shape:
        raise ValueError(f"Mismatched probs {p.shape} and logits {z.shape}")
    if not (np.isfinite(p).all() and np.isfinite(z).all()):
        raise ValueError("Non-finite probabilities or logits passed to compute_ood_scores.")

    p_clip = np.clip(p, 1e-12, 1.0)
    msp_ood = 1.0 - np.max(p_clip, axis=1)
    predictive_entropy = -np.sum(p_clip * np.log(p_clip), axis=1)
    neg_energy_ood = -logsumexp(z, axis=1)
    return {
        "msp_ood": msp_ood.astype(np.float64),
        "predictive_entropy": predictive_entropy.astype(np.float64),
        "neg_energy_ood": neg_energy_ood.astype(np.float64),
    }


def fit_dev_ood_thresholds(
    dev_scores: np.ndarray,
    id_accept_targets: tuple[float, ...] = (0.90, 0.95),
) -> dict[float, float]:
    """Fit OOD score cutoffs strictly on development ID scores to accept `target` fraction of dev ID."""
    arr = np.asarray(dev_scores, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0 or not np.isfinite(arr).all():
        raise ValueError("Invalid development OOD score array.")
    return {float(t): float(np.quantile(arr, float(t))) for t in id_accept_targets}


def compute_fpr_at_tpr(y_ood: np.ndarray, scores: np.ndarray, target_tpr: float = 0.95) -> float:
    """Compute minimum false-positive rate achieved at sensitivity >= target_tpr."""
    fpr, tpr, _ = roc_curve(y_ood, scores, pos_label=1)
    valid = np.flatnonzero(tpr >= float(target_tpr))
    if valid.size == 0:
        return 1.0
    return float(fpr[valid[0]])


def evaluate_ood_pair(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    dev_thresholds: dict[float, float],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate AUROC, AUPRC, FPR@95%TPR, 95% stratified bootstrap CI, and dev-threshold rates."""
    s_id = np.asarray(id_scores, dtype=np.float64)
    s_ood = np.asarray(ood_scores, dtype=np.float64)
    y = np.concatenate([np.zeros(len(s_id), dtype=np.int64), np.ones(len(s_ood), dtype=np.int64)])
    s = np.concatenate([s_id, s_ood])

    auroc = float(roc_auc_score(y, s))
    auprc = float(average_precision_score(y, s))
    fpr95 = compute_fpr_at_tpr(y, s, target_tpr=0.95)

    rng = np.random.RandomState(int(seed))
    boot_auc = np.empty(int(n_resamples), dtype=np.float64)
    boot_ap = np.empty(int(n_resamples), dtype=np.float64)
    n_id = len(s_id)
    n_ood = len(s_ood)
    y_boot = np.concatenate([np.zeros(n_id, dtype=np.int64), np.ones(n_ood, dtype=np.int64)])
    for i in range(int(n_resamples)):
        idx_id = rng.randint(0, n_id, size=n_id)
        idx_ood = rng.randint(0, n_ood, size=n_ood)
        s_b = np.concatenate([s_id[idx_id], s_ood[idx_ood]])
        boot_auc[i] = roc_auc_score(y_boot, s_b)
        boot_ap[i] = average_precision_score(y_boot, s_b)

    thresh_metrics: list[dict[str, float]] = []
    for target_acc, thr_val in sorted(dev_thresholds.items()):
        id_accept = float(np.mean(s_id <= thr_val))
        ood_reject = float(np.mean(s_ood > thr_val))
        thresh_metrics.append(
            {
                "dev_id_accept_target": float(target_acc),
                "threshold_val": float(thr_val),
                "id_acceptance_rate": id_accept,
                "ood_rejection_rate": ood_reject,
            }
        )

    return {
        "n_id": int(n_id),
        "n_ood": int(n_ood),
        "ood_auroc": auroc,
        "ood_auroc_ci_low": float(np.percentile(boot_auc, 2.5)),
        "ood_auroc_ci_high": float(np.percentile(boot_auc, 97.5)),
        "ood_auprc": auprc,
        "ood_auprc_ci_low": float(np.percentile(boot_ap, 2.5)),
        "ood_auprc_ci_high": float(np.percentile(boot_ap, 97.5)),
        "fpr_at_95_tpr": fpr95,
        "id_score_mean": float(np.mean(s_id)),
        "id_score_std": float(np.std(s_id, ddof=1)) if n_id > 1 else 0.0,
        "ood_score_mean": float(np.mean(s_ood)),
        "ood_score_std": float(np.std(s_ood, ddof=1)) if n_ood > 1 else 0.0,
        "threshold_results": thresh_metrics,
    }


def paired_ood_auroc_comparison(
    id_scores_a: np.ndarray,
    ood_scores_a: np.ndarray,
    id_scores_b: np.ndarray,
    ood_scores_b: np.ndarray,
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired stratified patient-level bootstrap test for OOD AUROC difference (B - A)."""
    sa_id, sa_ood = np.asarray(id_scores_a, dtype=np.float64), np.asarray(ood_scores_a, dtype=np.float64)
    sb_id, sb_ood = np.asarray(id_scores_b, dtype=np.float64), np.asarray(ood_scores_b, dtype=np.float64)
    if len(sa_id) != len(sb_id) or len(sa_ood) != len(sb_ood):
        raise ValueError("Paired OOD comparison requires identical ID and OOD cohort sizes.")

    y = np.concatenate([np.zeros(len(sa_id), dtype=np.int64), np.ones(len(sa_ood), dtype=np.int64)])
    pt_a = float(roc_auc_score(y, np.concatenate([sa_id, sa_ood])))
    pt_b = float(roc_auc_score(y, np.concatenate([sb_id, sb_ood])))

    rng = np.random.RandomState(int(seed))
    diffs = np.empty(int(n_resamples), dtype=np.float64)
    n_id, n_ood = len(sa_id), len(sa_ood)
    for i in range(int(n_resamples)):
        idx_id = rng.randint(0, n_id, size=n_id)
        idx_ood = rng.randint(0, n_ood, size=n_ood)
        auc_a = roc_auc_score(y, np.concatenate([sa_id[idx_id], sa_ood[idx_ood]]))
        auc_b = roc_auc_score(y, np.concatenate([sb_id[idx_id], sb_ood[idx_ood]]))
        diffs[i] = auc_b - auc_a

    p_pos = float(np.mean(diffs >= 0.0))
    p_neg = float(np.mean(diffs <= 0.0))
    return {
        "point_diff": float(pt_b - pt_a),
        "ci_low_95": float(np.percentile(diffs, 2.5)),
        "ci_high_95": float(np.percentile(diffs, 97.5)),
        "p_value": float(min(1.0, 2.0 * min(p_pos, p_neg))),
    }
