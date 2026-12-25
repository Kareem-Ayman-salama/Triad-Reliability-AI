"""Selective prediction, risk-coverage curve, AURC, E-AURC, and dev-threshold evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score


def compute_aurc_and_eaurc(y_true: np.ndarray, probs: np.ndarray, confidence: np.ndarray | None = None) -> dict[str, Any]:
    """Compute sorted risk-coverage curve, AURC, oracle AURC, and Excess AURC (E-AURC)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    conf = np.max(p, axis=1) if confidence is None else np.asarray(confidence, dtype=np.float64)
    preds = np.argmax(p, axis=1)
    errors = (preds != y).astype(np.float64)
    n = len(y)
    if n < 2:
        raise ValueError("Need at least 2 patients to compute AURC.")

    order = np.argsort(-conf, kind="mergesort")
    sorted_err = errors[order]
    cum_err = np.cumsum(sorted_err)
    k_vals = np.arange(1, n + 1, dtype=np.float64)
    coverages = k_vals / float(n)
    risks = cum_err / k_vals
    accs = 1.0 - risks

    # Normalized Area Under Risk-Coverage curve following Geifman & El-Yaniv:
    # (1/N) * sum_{k=1..N} risk(k/N)  (note: integral over [1/N, 1] scaled consistently)
    aurc = float(np.mean(risks))

    # Oracle AURC: sort exact zero-error cases first, 1-error cases last
    n_err = int(errors.sum())
    oracle_err = np.concatenate([np.zeros(n - n_err, dtype=np.float64), np.ones(n_err, dtype=np.float64)])
    oracle_risks = np.cumsum(oracle_err) / k_vals
    oracle_aurc = float(np.mean(oracle_risks))
    e_aurc = float(max(0.0, aurc - oracle_aurc))

    return {
        "coverages": coverages,
        "risks": risks,
        "accuracies": accs,
        "aurc": aurc,
        "oracle_aurc": oracle_aurc,
        "e_aurc": e_aurc,
        "full_coverage_risk": float(np.mean(errors)),
        "full_coverage_accuracy": float(1.0 - np.mean(errors)),
    }


def fit_dev_confidence_quantiles(
    dev_probs: np.ndarray,
    target_coverages: tuple[float, ...] = (0.70, 0.80),
) -> dict[float, float]:
    """Fit confidence cutoffs strictly on development OOF max probabilities for target coverage."""
    conf = np.max(np.asarray(dev_probs, dtype=np.float64), axis=1)
    return {float(cov): float(np.quantile(conf, 1.0 - float(cov))) for cov in target_coverages}


def _safe_bacc(y_sub: np.ndarray, pred_sub: np.ndarray) -> float:
    if len(y_sub) == 0:
        return float("nan")
    present = np.unique(y_sub)
    if len(present) < 2:
        return float(np.mean(pred_sub == y_sub))
    return float(balanced_accuracy_score(y_sub, pred_sub))


def evaluate_selective_prediction(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    dev_conf_thresholds: dict[float, float],
    target_coverages: tuple[float, ...] = (0.50, 0.60, 0.70, 0.80, 0.90, 1.00),
    fixed_thresholds: tuple[float, ...] = (0.50, 0.60, 0.70, 0.80),
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute AURC, E-AURC (+ 95% bootstrap CI), target-coverage slices, and fixed/dev threshold metrics."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    conf = np.max(p, axis=1)
    preds = np.argmax(p, axis=1)
    n = len(y)

    rc = compute_aurc_and_eaurc(y, p, conf)
    rng = np.random.RandomState(int(seed))
    class_idxs = [np.flatnonzero(y == k) for k in np.unique(y)]
    boot_aurc = np.empty(int(n_resamples), dtype=np.float64)
    boot_eaurc = np.empty(int(n_resamples), dtype=np.float64)
    for i in range(int(n_resamples)):
        b_idx = np.concatenate([rng.choice(idxs, size=len(idxs), replace=True) for idxs in class_idxs])
        res_b = compute_aurc_and_eaurc(y[b_idx], p[b_idx], conf[b_idx])
        boot_aurc[i] = res_b["aurc"]
        boot_eaurc[i] = res_b["e_aurc"]

    order = np.argsort(-conf, kind="mergesort")
    coverage_rows: list[dict[str, Any]] = []
    for cov in target_coverages:
        k = max(1, min(n, int(round(float(cov) * n))))
        sel = order[:k]
        acc = float(np.mean(preds[sel] == y[sel]))
        err = float(1.0 - acc)
        coverage_rows.append(
            {
                "operating_mode": "target_coverage",
                "setting": f"cov_{cov:.2f}",
                "threshold_val": float(conf[sel[-1]]),
                "n_accepted": int(k),
                "coverage": float(k / float(n)),
                "rejection_rate": float(1.0 - (k / float(n))),
                "selective_risk": err,
                "selective_accuracy": acc,
                "selective_bacc": _safe_bacc(y[sel], preds[sel]),
            }
        )

    for thr in fixed_thresholds:
        mask = conf >= float(thr)
        cnt = int(mask.sum())
        cov_act = float(cnt / float(n))
        acc = float(np.mean(preds[mask] == y[mask])) if cnt > 0 else float("nan")
        err = float(1.0 - acc) if cnt > 0 else float("nan")
        coverage_rows.append(
            {
                "operating_mode": "fixed_conf_threshold",
                "setting": f"conf>={thr:.2f}",
                "threshold_val": float(thr),
                "n_accepted": cnt,
                "coverage": cov_act,
                "rejection_rate": float(1.0 - cov_act),
                "selective_risk": err,
                "selective_accuracy": acc,
                "selective_bacc": _safe_bacc(y[mask], preds[mask]),
            }
        )

    for dev_cov, thr_val in sorted(dev_conf_thresholds.items()):
        mask = conf >= float(thr_val)
        cnt = int(mask.sum())
        cov_act = float(cnt / float(n))
        acc = float(np.mean(preds[mask] == y[mask])) if cnt > 0 else float("nan")
        err = float(1.0 - acc) if cnt > 0 else float("nan")
        coverage_rows.append(
            {
                "operating_mode": "dev_fitted_coverage_threshold",
                "setting": f"dev_cov_{dev_cov:.2f}",
                "threshold_val": float(thr_val),
                "n_accepted": cnt,
                "coverage": cov_act,
                "rejection_rate": float(1.0 - cov_act),
                "selective_risk": err,
                "selective_accuracy": acc,
                "selective_bacc": _safe_bacc(y[mask], preds[mask]),
            }
        )

    return {
        "n_patients": int(n),
        "aurc": float(rc["aurc"]),
        "aurc_ci_low": float(np.percentile(boot_aurc, 2.5)),
        "aurc_ci_high": float(np.percentile(boot_aurc, 97.5)),
        "oracle_aurc": float(rc["oracle_aurc"]),
        "e_aurc": float(rc["e_aurc"]),
        "e_aurc_ci_low": float(np.percentile(boot_eaurc, 2.5)),
        "e_aurc_ci_high": float(np.percentile(boot_eaurc, 97.5)),
        "full_coverage_risk": float(rc["full_coverage_risk"]),
        "full_coverage_accuracy": float(rc["full_coverage_accuracy"]),
        "operating_points": coverage_rows,
        "curve": {
            "coverages": rc["coverages"],
            "risks": rc["risks"],
            "accuracies": rc["accuracies"],
        },
    }
