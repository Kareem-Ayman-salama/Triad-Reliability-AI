"""Stage B — Strong low-cost classical ML baselines on frozen C01 cached features."""

from __future__ import annotations

import json
import time
import tracemalloc
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from src.evaluation.calibration import TemperatureScaler, _softmax_np
from src.evaluation.metrics import (
    bootstrap_patient_ci,
    compute_classification_and_calibration_metrics,
)
from src.models.baselines import CLASS_NAMES
from src.training.cross_validation import get_inner_fold_splits, get_outer_fold_indices


def extract_classical_feature_sets(archive: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return verified DEV_SEEN_POOL C01 feature representations."""
    ed = np.asarray(archive["ed_concat_1488"], dtype=np.float32)
    es = np.asarray(archive["es_concat_1488"], dtype=np.float32)
    ed_es = np.concatenate([ed, es], axis=1)
    paired = np.asarray(archive["paired_4464"], dtype=np.float32)
    return {
        "ed_1488": ed,
        "es_1488": es,
        "ed_es_2976": ed_es,
        "paired_4464": paired,
    }


def _model_decision_scores(clf: Any, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (logits_or_scores, probabilities) of shape (N, 3) cleanly."""
    if hasattr(clf, "predict_proba"):
        probs = np.asarray(clf.predict_proba(x), dtype=np.float64)
        if hasattr(clf, "decision_function"):
            scores = np.asarray(clf.decision_function(x), dtype=np.float64)
        else:
            scores = np.log(np.clip(probs, 1e-7, 1.0))
        return scores, probs
    scores = np.asarray(clf.decision_function(x), dtype=np.float64)
    probs = _softmax_np(scores)
    return scores, probs


def _build_and_fit_classical(
    family: str,
    hp: dict[str, Any],
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    seed: int = 42,
) -> tuple[Any, Any, Any, int]:
    """Fit StandardScaler (+ optional PCA) + classifier strictly on training fold."""
    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    pca = None
    if "pca_n" in hp:
        n_comp = min(int(hp["pca_n"]), x_tr_s.shape[0] - 1, x_tr_s.shape[1])
        pca = PCA(n_components=n_comp, random_state=seed)
        x_tr_s = pca.fit_transform(x_tr_s)

    if family == "L2_LogReg":
        clf = LogisticRegression(C=float(hp["C"]), class_weight="balanced", max_iter=1500, random_state=seed)
    elif family == "ElasticNet_LogReg":
        clf = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            l1_ratio=float(hp["l1_ratio"]),
            C=float(hp["C"]),
            class_weight="balanced",
            max_iter=400,
            tol=1e-3,
            random_state=seed,
        )
    elif family == "Linear_SVM":
        clf = LinearSVC(C=float(hp["C"]), class_weight="balanced", max_iter=3000, dual="auto", random_state=seed)
    elif family == "RBF_SVM":
        clf = SVC(
            C=float(hp["C"]),
            gamma=hp["gamma"],
            kernel="rbf",
            class_weight="balanced",
            probability=False,
            random_state=seed,
        )
    elif family == "Ridge_Classifier":
        clf = RidgeClassifier(alpha=float(hp["alpha"]), class_weight="balanced", random_state=seed)
    elif family == "PCA_LogReg":
        clf = LogisticRegression(C=float(hp["C"]), class_weight="balanced", max_iter=1500, random_state=seed)
    elif family == "PCA_RBF_SVM":
        clf = SVC(
            C=float(hp["C"]),
            gamma=hp["gamma"],
            kernel="rbf",
            class_weight="balanced",
            probability=False,
            random_state=seed,
        )
    elif family == "Shrinkage_LDA":
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=hp["shrinkage"])
    else:
        raise ValueError(f"Unknown classical family: {family}")

    clf.fit(x_tr_s, y_tr)
    d_eff = x_tr_s.shape[1]
    complexity = int(d_eff * 3 + 3) if not hasattr(clf, "support_") else int(len(clf.support_) * d_eff)
    return scaler, pca, clf, complexity


def _transform_and_score(
    scaler: StandardScaler,
    pca: PCA | None,
    clf: Any,
    x_eval: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    x_s = scaler.transform(x_eval)
    if pca is not None:
        x_s = pca.transform(x_s)
    return _model_decision_scores(clf, x_s)


def run_stage_b_classical_baselines(
    dataset: dict[str, Any],
    *,
    ece_bins: int = 15,
    n_boot: int = 10000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all 8 classical baseline families across verified C01 representations with nested CV & inner-OOF calibration."""
    pids = dataset["patient_ids"]
    y = dataset["labels"]
    folds = dataset["folds"]
    feat_sets = extract_classical_feature_sets(dataset["archive"])

    # Compact, predefined hyperparameter grids (train-fold inner CV ONLY)
    model_grids: dict[str, list[dict[str, Any]]] = {
        "L2_LogReg": [{"C": c} for c in (1e-4, 1e-3, 1e-2, 1e-1, 1.0)],
        "ElasticNet_LogReg": [{"C": c, "l1_ratio": r} for c in (0.01, 0.1, 1.0) for r in (0.2, 0.5)],
        "Linear_SVM": [{"C": c} for c in (1e-4, 1e-3, 1e-2, 1e-1)],
        "RBF_SVM": [{"C": c, "gamma": "scale"} for c in (0.1, 0.5, 1.0, 3.0, 10.0)],
        "Ridge_Classifier": [{"alpha": a} for a in (10.0, 100.0, 1000.0, 10000.0)],
        "PCA_LogReg": [{"pca_n": k, "C": c} for k in (16, 32, 64) for c in (0.01, 0.1, 1.0)],
        "PCA_RBF_SVM": [{"pca_n": k, "C": c, "gamma": "scale"} for k in (16, 32, 64) for c in (0.5, 1.0, 3.0)],
        "Shrinkage_LDA": [{"shrinkage": "auto"}],
    }

    # Evaluate all 8 families on paired_4464, plus fast L2_LogReg & RBF_SVM & Ridge & PCA_LogReg across ED, ES, ED+ES
    run_specs: list[tuple[str, str]] = []
    for fam in model_grids:
        run_specs.append((fam, "paired_4464"))
    for rep in ("ed_1488", "es_1488", "ed_es_2976"):
        for fam in ("L2_LogReg", "RBF_SVM", "Ridge_Classifier", "PCA_LogReg", "Shrinkage_LDA"):
            run_specs.append((fam, rep))

    summary_rows: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    n = len(y)

    for family, rep_name in run_specs:
        x_all = feat_sets[rep_name]
        grid = model_grids[family]
        model_id = f"CL_{family}__{rep_name}"

        oof_scores = np.zeros((n, 3), dtype=np.float64)
        oof_probs_raw = np.zeros((n, 3), dtype=np.float64)
        oof_probs_cal = np.zeros((n, 3), dtype=np.float64)
        temps: list[float] = []
        complexities: list[int] = []
        chosen_hps: list[dict[str, Any]] = []

        tracemalloc.start()
        t_train0 = time.perf_counter()
        infer_sec_tot = 0.0

        for f in (0, 1, 2, 3):
            tr_idx, val_idx = get_outer_fold_indices(folds, f, patient_ids=pids)
            inner_splits = get_inner_fold_splits(folds, f, patient_ids=pids)

            best_hp = grid[0]
            best_bacc = -1.0
            best_in_scores = None
            best_in_labels = None

            for hp in grid:
                bacc_list = []
                in_sc_parts = []
                in_lbl_parts = []
                for _, in_tr, in_val in inner_splits:
                    sc_i, pca_i, clf_i, _ = _build_and_fit_classical(family, hp, x_all[in_tr], y[in_tr], seed=seed)
                    s_va, p_va = _transform_and_score(sc_i, pca_i, clf_i, x_all[in_val])
                    bacc_list.append(balanced_accuracy_score(y[in_val], np.argmax(p_va, axis=1)))
                    in_sc_parts.append(s_va)
                    in_lbl_parts.append(y[in_val])
                mean_b = float(np.mean(bacc_list))
                if mean_b > best_bacc:
                    best_bacc = mean_b
                    best_hp = hp
                    best_in_scores = np.concatenate(in_sc_parts, axis=0)
                    best_in_labels = np.concatenate(in_lbl_parts, axis=0)

            chosen_hps.append(best_hp)

            # Fit TemperatureScaler strictly on inner-OOF decision scores (zero outer_val leakage!)
            t_scaler = TemperatureScaler(min_temp=0.05, max_temp=10.0)
            t_star = float(t_scaler.fit(best_in_scores, best_in_labels))
            temps.append(t_star)

            # Refit on outer training fold and evaluate on outer val
            sc_o, pca_o, clf_o, comp = _build_and_fit_classical(family, best_hp, x_all[tr_idx], y[tr_idx], seed=seed)
            complexities.append(comp)
            t_i0 = time.perf_counter()
            val_sc, val_p_raw = _transform_and_score(sc_o, pca_o, clf_o, x_all[val_idx])
            infer_sec_tot += time.perf_counter() - t_i0
            val_p_cal = t_scaler.predict_proba(val_sc)

            oof_scores[val_idx] = val_sc
            oof_probs_raw[val_idx] = val_p_raw
            oof_probs_cal[val_idx] = val_p_cal

        train_sec = time.perf_counter() - t_train0
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        m_raw = compute_classification_and_calibration_metrics(y, oof_probs_raw, ece_bins=ece_bins)
        m_cal = compute_classification_and_calibration_metrics(y, oof_probs_cal, ece_bins=ece_bins)
        ci_cal = bootstrap_patient_ci(y, oof_probs_cal, n_resamples=n_boot, seed=seed, ece_bins=ece_bins)

        summary_rows.append(
            {
                "model_id": model_id,
                "family": family,
                "representation": rep_name,
                "input_dim": int(x_all.shape[1]),
                "mean_complexity": int(round(float(np.mean(complexities)))),
                "mean_temperature": float(np.mean(temps)),
                "balanced_accuracy": float(m_raw["balanced_accuracy"]),
                "bacc_ci_low": float(ci_cal["balanced_accuracy"]["ci_low_95"]),
                "bacc_ci_high": float(ci_cal["balanced_accuracy"]["ci_high_95"]),
                "macro_f1": float(m_raw["macro_f1"]),
                "macro_f1_ci_low": float(ci_cal["macro_f1"]["ci_low_95"]),
                "macro_f1_ci_high": float(ci_cal["macro_f1"]["ci_high_95"]),
                "accuracy": float(m_raw["accuracy"]),
                "macro_auroc": float(m_raw["macro_auroc"]),
                "auroc_ci_low": float(ci_cal["macro_auroc"]["ci_low_95"]),
                "auroc_ci_high": float(ci_cal["macro_auroc"]["ci_high_95"]),
                "macro_auprc": float(m_raw["macro_auprc"]),
                "nll_raw": float(m_raw["nll"]),
                "brier_raw": float(m_raw["brier_score"]),
                "ece_raw": float(m_raw["ece"]),
                "nll_cal": float(m_cal["nll"]),
                "brier_cal": float(m_cal["brier_score"]),
                "ece_cal": float(m_cal["ece"]),
                "train_sec": round(train_sec, 4),
                "infer_ms_per_patient": round((infer_sec_tot / n) * 1000.0, 4),
                "peak_python_mb": round(peak_mem / (1024 * 1024), 2),
                "selected_hyperparams": json.dumps(chosen_hps),
            }
        )

        preds = np.argmax(oof_probs_cal, axis=1)
        for i in range(n):
            oof_rows.append(
                {
                    "patient_id": str(pids[i]),
                    "fold_id": int(folds[i]),
                    "model_id": model_id,
                    "family": family,
                    "representation": rep_name,
                    "true_label_idx": int(y[i]),
                    "true_label": CLASS_NAMES[int(y[i])],
                    "predicted_label_idx": int(preds[i]),
                    "predicted_label": CLASS_NAMES[int(preds[i])],
                    "score_NOR": float(oof_scores[i, 0]),
                    "score_DCM": float(oof_scores[i, 1]),
                    "score_HCM": float(oof_scores[i, 2]),
                    "prob_raw_NOR": float(oof_probs_raw[i, 0]),
                    "prob_raw_DCM": float(oof_probs_raw[i, 1]),
                    "prob_raw_HCM": float(oof_probs_raw[i, 2]),
                    "prob_cal_NOR": float(oof_probs_cal[i, 0]),
                    "prob_cal_DCM": float(oof_probs_cal[i, 1]),
                    "prob_cal_HCM": float(oof_probs_cal[i, 2]),
                }
            )
        print(
            f"[StageB] {model_id:32s} | BAcc={m_raw['balanced_accuracy']:.4f} "
            f"F1={m_raw['macro_f1']:.4f} AUROC={m_raw['macro_auroc']:.4f} "
            f"ECE_cal={m_cal['ece']:.4f} ({train_sec:.1f}s)",
            flush=True,
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(oof_rows)
