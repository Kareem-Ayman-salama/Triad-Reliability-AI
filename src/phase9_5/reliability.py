"""Stage F & H — Comprehensive Calibration, Adaptive ECE, Selective Prediction, and Statistical Comparisons."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from src.evaluation.calibration import TemperatureScaler, holm_bonferroni_adjust
from src.evaluation.metrics import (
    CLASS_NAMES,
    bootstrap_patient_ci,
    compute_brier_score,
    compute_classification_and_calibration_metrics,
    compute_ece,
    compute_nll,
    paired_model_comparison,
    validate_probabilities,
)
from src.evaluation.selective_prediction import compute_aurc_and_eaurc


def compute_adaptive_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Compute equal-mass (quantile-binned) Adaptive Expected Calibration Error (AECE)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = validate_probabilities(probs)
    conf = np.max(p, axis=1)
    correct = (np.argmax(p, axis=1) == y).astype(np.float64)
    order = np.argsort(conf, kind="mergesort")
    conf_s = conf[order]
    corr_s = correct[order]
    n = len(y)
    splits = np.array_split(np.arange(n), min(int(n_bins), n))
    aece = 0.0
    for idx in splits:
        if idx.size == 0:
            continue
        aece += (idx.size / float(n)) * abs(float(corr_s[idx].mean()) - float(conf_s[idx].mean()))
    return float(aece)


def compute_predictive_entropy(probs: np.ndarray) -> np.ndarray:
    """Compute Shannon predictive entropy H(p) = -sum_k p_k log(p_k) (in nats)."""
    p = np.clip(validate_probabilities(probs), 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def compute_selective_prediction_suite(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    coverages: tuple[float, ...] = (1.0, 0.95, 0.90, 0.80, 0.70, 0.60, 0.50),
    score_mode: str = "msp",
) -> dict[str, Any]:
    """Compute AURC, E-AURC, and selective risk / balanced accuracy across target coverages.

    score_mode:
      - 'msp': confidence = max_k p_k (higher = more confident)
      - 'neg_entropy': confidence = -H(p) (higher = lower entropy = more confident)
    """
    y = np.asarray(y_true, dtype=np.int64)
    p = validate_probabilities(probs)
    preds = np.argmax(p, axis=1)
    correct = (preds == y).astype(np.float64)
    if score_mode == "msp":
        conf = np.max(p, axis=1)
    elif score_mode == "neg_entropy":
        conf = -compute_predictive_entropy(p)
    else:
        raise ValueError(f"Unknown score_mode: {score_mode}")

    aurc_res = compute_aurc_and_eaurc(y, p, conf)
    n = len(y)
    order = np.argsort(-conf, kind="mergesort")

    cov_rows: list[dict[str, Any]] = []
    for cov in coverages:
        k = max(1, int(round(float(cov) * n)))
        sel = order[:k]
        acc_sel = float(correct[sel].mean())
        risk_sel = float(1.0 - acc_sel)
        # Balanced accuracy on retained subset (average recall over classes present in retained subset)
        recalls = []
        for c_idx in range(len(CLASS_NAMES)):
            m_c = y[sel] == c_idx
            if int(m_c.sum()) > 0:
                recalls.append(float((preds[sel][m_c] == c_idx).mean()))
        bacc_sel = float(np.mean(recalls)) if recalls else float("nan")
        cov_rows.append(
            {
                "target_coverage": float(cov),
                "retained_n": int(k),
                "actual_coverage": round(k / float(n), 6),
                "selective_risk": round(risk_sel, 6),
                "selective_accuracy": round(acc_sel, 6),
                "selective_bacc": round(bacc_sel, 6),
            }
        )

    return {
        "score_mode": score_mode,
        "aurc": round(float(aurc_res["aurc"]), 6),
        "optimal_aurc": round(float(aurc_res["oracle_aurc"]), 6),
        "e_aurc": round(float(aurc_res["e_aurc"]), 6),
        "mean_msp": round(float(np.max(p, axis=1).mean()), 6),
        "mean_entropy": round(float(compute_predictive_entropy(p).mean()), 6),
        "coverage_table": cov_rows,
    }


def evaluate_model_calibration_row(
    model_id: str,
    calibration_state: str,
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    temperature: float | None = None,
    ece_bin_list: tuple[int, ...] = (5, 10, 15, 20),
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute complete classification + calibration + ECE sensitivity + Adaptive ECE + bootstrap CIs."""
    m = compute_classification_and_calibration_metrics(y_true, probs, ece_bins=15)
    ci = bootstrap_patient_ci(y_true, probs, n_resamples=n_boot, seed=seed, ece_bins=15)
    ent = compute_predictive_entropy(probs)
    msp = np.max(probs, axis=1)
    row = {
        "model_id": model_id,
        "calibration_state": calibration_state,
        "temperature_mean": round(float(temperature), 5) if temperature is not None and np.isfinite(temperature) else float("nan"),
        "balanced_accuracy": round(float(m["balanced_accuracy"]), 6),
        "bacc_ci_low": round(float(ci["balanced_accuracy"]["ci_low_95"]), 6),
        "bacc_ci_high": round(float(ci["balanced_accuracy"]["ci_high_95"]), 6),
        "macro_f1": round(float(m["macro_f1"]), 6),
        "macro_f1_ci_low": round(float(ci["macro_f1"]["ci_low_95"]), 6),
        "macro_f1_ci_high": round(float(ci["macro_f1"]["ci_high_95"]), 6),
        "macro_auroc": round(float(m["macro_auroc"]), 6),
        "auroc_ci_low": round(float(ci["macro_auroc"]["ci_low_95"]), 6),
        "auroc_ci_high": round(float(ci["macro_auroc"]["ci_high_95"]), 6),
        "nll": round(float(m["nll"]), 6),
        "nll_ci_low": round(float(ci["nll"]["ci_low_95"]), 6),
        "nll_ci_high": round(float(ci["nll"]["ci_high_95"]), 6),
        "brier_score": round(float(m["brier_score"]), 6),
        "brier_ci_low": round(float(ci["brier_score"]["ci_low_95"]), 6),
        "brier_ci_high": round(float(ci["brier_score"]["ci_high_95"]), 6),
        "ece_15": round(float(m["ece"]), 6),
        "ece_15_ci_low": round(float(ci["ece"]["ci_low_95"]), 6),
        "ece_15_ci_high": round(float(ci["ece"]["ci_high_95"]), 6),
        "adaptive_ece_15": round(compute_adaptive_ece(y_true, probs, n_bins=15), 6),
        "mean_msp": round(float(msp.mean()), 6),
        "mean_entropy": round(float(ent.mean()), 6),
        "f1_NOR": round(float(m["per_class"]["NOR"]["f1_score"]), 6),
        "f1_DCM": round(float(m["per_class"]["DCM"]["f1_score"]), 6),
        "f1_HCM": round(float(m["per_class"]["HCM"]["f1_score"]), 6),
    }
    for nb in ece_bin_list:
        row[f"ece_{nb}"] = round(compute_ece(y_true, probs, n_bins=int(nb)), 6)
    return row


def run_paired_statistical_comparisons(
    y_true: np.ndarray,
    model_probs: dict[str, np.ndarray],
    pairs: list[tuple[str, str, str]],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> pd.DataFrame:
    """Run patient-level 10,000-resample paired bootstrap comparisons + McNemar + Holm–Bonferroni."""
    rows: list[dict[str, Any]] = []
    raw_p_bacc: list[float] = []
    raw_p_nll: list[float] = []

    for comp_name, model_a, model_b in pairs:
        pa = validate_probabilities(model_probs[model_a])
        pb = validate_probabilities(model_probs[model_b])
        # paired_model_comparison(y, first, second) computes (second - first), so pass (pb, pa) for (model_a - model_b)
        cmp = paired_model_comparison(y_true, pb, pa, n_resamples=n_boot, seed=seed)

        # Also paired NLL and Brier difference (A - B; negative means A is better calibrated)
        rng = np.random.RandomState(seed)
        c_idxs = [np.flatnonzero(y_true == k) for k in range(len(CLASS_NAMES))]
        nll_diffs = np.empty(n_boot, dtype=np.float64)
        brier_diffs = np.empty(n_boot, dtype=np.float64)
        for i in range(n_boot):
            bi = np.concatenate([rng.choice(idxs, size=len(idxs), replace=True) for idxs in c_idxs])
            nll_diffs[i] = compute_nll(y_true[bi], pa[bi]) - compute_nll(y_true[bi], pb[bi])
            brier_diffs[i] = compute_brier_score(y_true[bi], pa[bi]) - compute_brier_score(y_true[bi], pb[bi])

        obs_nll_diff = compute_nll(y_true, pa) - compute_nll(y_true, pb)
        obs_brier_diff = compute_brier_score(y_true, pa) - compute_brier_score(y_true, pb)
        p_nll = float(2.0 * min(np.mean(nll_diffs <= 0.0), np.mean(nll_diffs >= 0.0)))
        p_nll = min(1.0, max(p_nll, 1.0 / (n_boot + 1)))

        raw_p_bacc.append(float(cmp["balanced_accuracy"]["p_value"]))
        raw_p_nll.append(p_nll)

        rows.append(
            {
                "comparison_id": comp_name,
                "model_a": model_a,
                "model_b": model_b,
                "n_patients": int(len(y_true)),
                "n_bootstrap": int(n_boot),
                "delta_bacc": round(float(cmp["balanced_accuracy"]["point_diff"]), 6),
                "delta_bacc_ci_low": round(float(cmp["balanced_accuracy"]["ci_low_95"]), 6),
                "delta_bacc_ci_high": round(float(cmp["balanced_accuracy"]["ci_high_95"]), 6),
                "p_bacc_raw": round(float(cmp["balanced_accuracy"]["p_value"]), 6),
                "delta_macro_f1": round(float(cmp["macro_f1"]["point_diff"]), 6),
                "delta_macro_f1_ci_low": round(float(cmp["macro_f1"]["ci_low_95"]), 6),
                "delta_macro_f1_ci_high": round(float(cmp["macro_f1"]["ci_high_95"]), 6),
                "delta_auroc": round(float(cmp["macro_auroc"]["point_diff"]), 6),
                "delta_auroc_ci_low": round(float(cmp["macro_auroc"]["ci_low_95"]), 6),
                "delta_auroc_ci_high": round(float(cmp["macro_auroc"]["ci_high_95"]), 6),
                "delta_nll": round(float(obs_nll_diff), 6),
                "delta_nll_ci_low": round(float(np.percentile(nll_diffs, 2.5)), 6),
                "delta_nll_ci_high": round(float(np.percentile(nll_diffs, 97.5)), 6),
                "p_nll_raw": round(p_nll, 6),
                "delta_brier": round(float(obs_brier_diff), 6),
                "delta_brier_ci_low": round(float(np.percentile(brier_diffs, 2.5)), 6),
                "delta_brier_ci_high": round(float(np.percentile(brier_diffs, 97.5)), 6),
                "mcnemar_n_a_only": int(cmp["mcnemar_b_better_a_wrong"]),
                "mcnemar_n_b_only": int(cmp["mcnemar_a_better_b_wrong"]),
                "mcnemar_p_exact": round(float(cmp["mcnemar_p_value"]), 6),
            }
        )

    adj_bacc = holm_bonferroni_adjust(raw_p_bacc)
    adj_nll = holm_bonferroni_adjust(raw_p_nll)
    for row, pb_adj, pn_adj in zip(rows, adj_bacc, adj_nll):
        row["p_bacc_holm"] = round(float(pb_adj), 6)
        row["p_nll_holm"] = round(float(pn_adj), 6)

    return pd.DataFrame(rows)
