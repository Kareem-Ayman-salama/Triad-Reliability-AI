"""Stage A — Baseline reproduction, site-label confounding audit (E01), acquisition probing (E02), and site sensitivity (E03)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.evaluation.metrics import (
    bootstrap_patient_ci,
    compute_classification_and_calibration_metrics,
)
from src.models.baselines import CLASS_NAMES, LABEL_TO_IDX
from src.training.cross_validation import get_inner_fold_splits, get_outer_fold_indices


def compute_contingency_and_cramers_v(
    meta_series: pd.Series,
    y_series: pd.Series,
    *,
    meta_name: str,
    n_mc: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute contingency table, chi-square assumption diagnostics, Cramér's V, and MC permutation p-value."""
    ct = pd.crosstab(meta_series, y_series)
    obs = ct.to_numpy(dtype=np.float64)
    n = float(obs.sum())
    chi2_stat, asymp_p, dof, expected = chi2_contingency(obs, correction=False)
    r, c = obs.shape
    min_dim = max(1, min(r - 1, c - 1))
    cramers_v = float(np.sqrt(chi2_stat / (n * min_dim))) if n > 0 else 0.0
    min_exp = float(expected.min())
    frac_lt5 = float(np.mean(expected < 5.0))

    # Exact fixed-marginal Monte Carlo permutation test for chi2 statistic
    rng = np.random.RandomState(int(seed))
    x_codes = pd.Categorical(meta_series).codes
    y_codes = pd.Categorical(y_series).codes
    n_rows, n_cols = int(obs.shape[0]), int(obs.shape[1])
    row_sums = np.bincount(x_codes, minlength=n_rows).astype(np.float64)
    col_sums = np.bincount(y_codes, minlength=n_cols).astype(np.float64)
    exp_mat = np.outer(row_sums, col_sums) / n
    exceed = 0
    for _ in range(int(n_mc)):
        y_perm = rng.permutation(y_codes)
        perm_ct = np.zeros((n_rows, n_cols), dtype=np.float64)
        np.add.at(perm_ct, (x_codes, y_perm), 1.0)
        stat_p = float(np.sum(((perm_ct - exp_mat) ** 2) / np.maximum(exp_mat, 1e-12)))
        if stat_p >= chi2_stat - 1e-12:
            exceed += 1
    mc_p = float((exceed + 1) / (int(n_mc) + 1))

    return {
        "variable": meta_name,
        "n_patients": int(n),
        "n_groups": int(r),
        "n_classes": int(c),
        "chi2_stat": float(chi2_stat),
        "dof": int(dof),
        "asymptotic_p_value": float(asymp_p),
        "mc_permutation_p_value": mc_p,
        "mc_resamples": int(n_mc),
        "cramers_v": cramers_v,
        "min_expected_cell": min_exp,
        "frac_expected_lt5": frac_lt5,
        "chi2_assumptions_met": bool(min_exp >= 1.0 and frac_lt5 <= 0.20),
        "contingency_table": ct,
    }


def _fit_predict_empirical_group_probs(
    groups_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_val: np.ndarray,
    *,
    num_classes: int = 3,
    laplace_alpha: float = 0.0,
) -> np.ndarray:
    """Estimate P(y | group) strictly from training fold with global prior fallback."""
    global_counts = np.bincount(y_tr, minlength=num_classes).astype(np.float64) + laplace_alpha
    global_probs = global_counts / global_counts.sum()
    group_map: dict[str, np.ndarray] = {}
    for g in np.unique(groups_tr):
        mask = groups_tr == g
        cnts = np.bincount(y_tr[mask], minlength=num_classes).astype(np.float64) + laplace_alpha
        group_map[str(g)] = cnts / cnts.sum()

    out = np.zeros((len(groups_val), num_classes), dtype=np.float64)
    for i, g in enumerate(groups_val):
        out[i] = group_map.get(str(g), global_probs)
    return out


def run_e01_metadata_baselines(
    dataset: dict[str, Any],
    *,
    ece_bins: int = 15,
    n_boot: int = 10000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run E01 metadata-only disease classification and contingency confounding statistics."""
    pids = dataset["patient_ids"]
    y = dataset["labels"]
    folds = dataset["folds"]
    centers = dataset["clinical_center"]
    vendors = dataset["vendor_code"]
    pathology = dataset["pathology"]
    center_vendor = np.asarray([f"{c}__{v}" for c, v in zip(centers, vendors)])

    # Contingency tests
    ct_center = compute_contingency_and_cramers_v(
        pd.Series(centers), pd.Series(pathology), meta_name="clinical_center", n_mc=n_boot, seed=seed
    )
    ct_vendor = compute_contingency_and_cramers_v(
        pd.Series(vendors), pd.Series(pathology), meta_name="vendor_code", n_mc=n_boot, seed=seed
    )
    dist_rows: list[dict[str, Any]] = []
    for meta_info in (ct_center, ct_vendor):
        ct = meta_info["contingency_table"]
        for grp_val in ct.index:
            row_d = {
                "variable": meta_info["variable"],
                "group": str(grp_val),
                "n_NOR": int(ct.loc[grp_val, "NOR"]) if "NOR" in ct.columns else 0,
                "n_DCM": int(ct.loc[grp_val, "DCM"]) if "DCM" in ct.columns else 0,
                "n_HCM": int(ct.loc[grp_val, "HCM"]) if "HCM" in ct.columns else 0,
                "n_total": int(ct.loc[grp_val].sum()),
                "chi2_stat": meta_info["chi2_stat"],
                "dof": meta_info["dof"],
                "cramers_v": meta_info["cramers_v"],
                "asymptotic_p_value": meta_info["asymptotic_p_value"],
                "mc_permutation_p_value": meta_info["mc_permutation_p_value"],
                "min_expected_cell": meta_info["min_expected_cell"],
                "frac_expected_lt5": meta_info["frac_expected_lt5"],
                "chi2_assumptions_met": meta_info["chi2_assumptions_met"],
            }
            dist_rows.append(row_d)
    site_dist_df = pd.DataFrame(dist_rows)

    # Out-of-fold predictions for metadata baselines on frozen 4 folds
    n = len(y)
    oof_store: dict[str, np.ndarray] = {
        "M01_MajorityClass": np.zeros((n, 3), dtype=np.float64),
        "M02_CenterOnly_Empirical": np.zeros((n, 3), dtype=np.float64),
        "M03_VendorOnly_Empirical": np.zeros((n, 3), dtype=np.float64),
        "M04_CenterVendor_Empirical": np.zeros((n, 3), dtype=np.float64),
        "M05_Metadata_LogReg_Balanced": np.zeros((n, 3), dtype=np.float64),
        "M06_Metadata_LogReg_Unweighted": np.zeros((n, 3), dtype=np.float64),
    }

    c_grid = [0.01, 0.1, 1.0, 10.0]
    meta_raw = np.column_stack([centers, vendors])

    for f in (0, 1, 2, 3):
        tr_idx, val_idx = get_outer_fold_indices(folds, f, patient_ids=pids)

        # M01 Majority class (global training-fold frequencies)
        cnts = np.bincount(y[tr_idx], minlength=3).astype(np.float64)
        oof_store["M01_MajorityClass"][val_idx] = cnts / cnts.sum()

        # M02/M03/M04 Empirical group mode / Laplace-free empirical frequency on training fold
        oof_store["M02_CenterOnly_Empirical"][val_idx] = _fit_predict_empirical_group_probs(
            centers[tr_idx], y[tr_idx], centers[val_idx], laplace_alpha=0.0
        )
        oof_store["M03_VendorOnly_Empirical"][val_idx] = _fit_predict_empirical_group_probs(
            vendors[tr_idx], y[tr_idx], vendors[val_idx], laplace_alpha=0.0
        )
        oof_store["M04_CenterVendor_Empirical"][val_idx] = _fit_predict_empirical_group_probs(
            center_vendor[tr_idx], y[tr_idx], center_vendor[val_idx], laplace_alpha=0.0
        )

        # M05 & M06 Nested inner-CV L2 Logistic Regression on one-hot acquisition metadata
        inner_splits = get_inner_fold_splits(folds, f, patient_ids=pids)
        for m_name, cw in [
            ("M05_Metadata_LogReg_Balanced", "balanced"),
            ("M06_Metadata_LogReg_Unweighted", None),
        ]:
            best_c = c_grid[0]
            best_score = -1.0
            for c_val in c_grid:
                sc_list = []
                for _, in_tr, in_val in inner_splits:
                    enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
                    x_in_tr = enc.fit_transform(meta_raw[in_tr])
                    x_in_val = enc.transform(meta_raw[in_val])
                    clf = LogisticRegression(C=c_val, class_weight=cw, max_iter=1000, random_state=seed)
                    clf.fit(x_in_tr, y[in_tr])
                    sc_list.append(balanced_accuracy_score(y[in_val], clf.predict(x_in_val)))
                if float(np.mean(sc_list)) > best_score:
                    best_score = float(np.mean(sc_list))
                    best_c = c_val
            enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            x_tr_oh = enc.fit_transform(meta_raw[tr_idx])
            x_val_oh = enc.transform(meta_raw[val_idx])
            clf = LogisticRegression(C=best_c, class_weight=cw, max_iter=1000, random_state=seed)
            clf.fit(x_tr_oh, y[tr_idx])
            oof_store[m_name][val_idx] = clf.predict_proba(x_val_oh)

    summary_rows: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    for m_id, probs in oof_store.items():
        m = compute_classification_and_calibration_metrics(y, probs, ece_bins=ece_bins)
        ci = bootstrap_patient_ci(y, probs, n_resamples=n_boot, seed=seed, ece_bins=ece_bins)
        summary_rows.append(
            {
                "model_id": m_id,
                "n_patients": int(n),
                "balanced_accuracy": float(m["balanced_accuracy"]),
                "bacc_ci_low": float(ci["balanced_accuracy"]["ci_low_95"]),
                "bacc_ci_high": float(ci["balanced_accuracy"]["ci_high_95"]),
                "macro_f1": float(m["macro_f1"]),
                "macro_f1_ci_low": float(ci["macro_f1"]["ci_low_95"]),
                "macro_f1_ci_high": float(ci["macro_f1"]["ci_high_95"]),
                "accuracy": float(m["accuracy"]),
                "macro_auroc": float(m["macro_auroc"]),
                "auroc_ci_low": float(ci["macro_auroc"]["ci_low_95"]),
                "auroc_ci_high": float(ci["macro_auroc"]["ci_high_95"]),
                "nll": float(m["nll"]),
                "brier_score": float(m["brier_score"]),
                "ece": float(m["ece"]),
                "confusion_matrix": json.dumps(m["confusion_matrix"]),
            }
        )
        preds = np.argmax(probs, axis=1)
        for i in range(n):
            oof_rows.append(
                {
                    "patient_id": str(pids[i]),
                    "fold_id": int(folds[i]),
                    "clinical_center": str(centers[i]),
                    "vendor_code": str(vendors[i]),
                    "model_id": m_id,
                    "true_label_idx": int(y[i]),
                    "true_label": CLASS_NAMES[int(y[i])],
                    "predicted_label_idx": int(preds[i]),
                    "predicted_label": CLASS_NAMES[int(preds[i])],
                    "probability_NOR": float(probs[i, 0]),
                    "probability_DCM": float(probs[i, 1]),
                    "probability_HCM": float(probs[i, 2]),
                }
            )

    return site_dist_df, pd.DataFrame(summary_rows), pd.DataFrame(oof_rows)


def _fit_predict_l2_logreg_svd(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    *,
    c_val: float,
    seed: int = 42,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Exact L2-regularized LogisticRegression via thin-SVD orthogonal projection when D > N_tr."""
    sc = StandardScaler()
    x_tr_s = sc.fit_transform(x_tr).astype(np.float64)
    x_va_s = sc.transform(x_va).astype(np.float64)
    if x_tr_s.shape[1] > x_tr_s.shape[0]:
        u, s, vt = np.linalg.svd(x_tr_s, full_matrices=False)
        x_tr_p = u * s[np.newaxis, :]
        x_va_p = x_va_s @ vt.T
    else:
        x_tr_p, x_va_p = x_tr_s, x_va_s
    clf = LogisticRegression(
        C=float(c_val),
        class_weight="balanced" if sample_weight is None else None,
        max_iter=500,
        random_state=seed,
    )
    clf.fit(x_tr_p, y_tr, sample_weight=sample_weight)
    return clf.predict_proba(x_va_p)


def _nested_logreg_probe(
    x: np.ndarray,
    y_target: np.ndarray,
    folds: np.ndarray,
    pids: np.ndarray,
    *,
    c_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0),
    seed: int = 42,
    sample_weight: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run leak-free nested CV L2 LogisticRegression on frozen folds for binary or multiclass targets."""
    classes = np.unique(y_target)
    n_classes = len(classes)
    class_to_idx = {int(c): i for i, c in enumerate(classes)}
    y_idx = np.asarray([class_to_idx[int(c)] for c in y_target], dtype=np.int64)
    n = len(y_idx)
    oof_probs = np.zeros((n, n_classes), dtype=np.float64)
    selected_cs: list[float] = []

    unique_folds = sorted(np.unique(folds).tolist())
    for f in unique_folds:
        tr_idx = np.flatnonzero(folds != f)
        val_idx = np.flatnonzero(folds == f)
        if len(val_idx) == 0:
            continue
        inner_folds = [ff for ff in unique_folds if ff != f]
        # Precompute exact thin-SVD per inner split once (shared across all C in c_grid!)
        inner_precomp = []
        for in_f in inner_folds:
            in_tr = np.flatnonzero((folds != f) & (folds != in_f))
            in_val = np.flatnonzero(folds == in_f)
            if len(np.unique(y_idx[in_tr])) < n_classes or len(in_val) == 0:
                continue
            sc = StandardScaler()
            x_tr_s = sc.fit_transform(x[in_tr]).astype(np.float64)
            x_va_s = sc.transform(x[in_val]).astype(np.float64)
            if x_tr_s.shape[1] > x_tr_s.shape[0]:
                u, s, vt = np.linalg.svd(x_tr_s, full_matrices=False)
                x_tr_p = u * s[np.newaxis, :]
                x_va_p = x_va_s @ vt.T
            else:
                x_tr_p, x_va_p = x_tr_s, x_va_s
            sw_in = sample_weight[in_tr] if sample_weight is not None else None
            inner_precomp.append((x_tr_p, y_idx[in_tr], x_va_p, y_idx[in_val], sw_in))

        best_c = c_grid[0]
        best_val = -1.0
        for c_val in c_grid:
            in_scores = []
            for x_tr_p, y_itr, x_va_p, y_iva, sw_in in inner_precomp:
                clf = LogisticRegression(
                    C=float(c_val),
                    class_weight="balanced" if sw_in is None else None,
                    max_iter=500,
                    random_state=seed,
                )
                clf.fit(x_tr_p, y_itr, sample_weight=sw_in)
                in_scores.append(balanced_accuracy_score(y_iva, clf.predict(x_va_p)))
            mean_sc = float(np.mean(in_scores)) if in_scores else -1.0
            if mean_sc > best_val:
                best_val = mean_sc
                best_c = float(c_val)
        selected_cs.append(best_c)
        sw_tr = sample_weight[tr_idx] if sample_weight is not None else None
        oof_probs[val_idx] = _fit_predict_l2_logreg_svd(
            x[tr_idx], y_idx[tr_idx], x[val_idx], c_val=best_c, seed=seed, sample_weight=sw_tr
        )

    preds = np.argmax(oof_probs, axis=1)
    bacc = float(balanced_accuracy_score(y_idx, preds))
    mf1 = float(f1_score(y_idx, preds, average="macro", zero_division=0))
    if n_classes == 2:
        auroc = float(roc_auc_score(y_idx, oof_probs[:, 1]))
    else:
        auroc = float(roc_auc_score(y_idx, oof_probs, multi_class="ovr", average="macro"))

    # Fast exact stratified patient-level bootstrap 95% CI (2000 resamples)
    from src.evaluation.metrics import _fast_binary_auroc, _fast_macro_auroc

    rng = np.random.RandomState(seed)
    c_idxs = [np.flatnonzero(y_idx == k) for k in range(n_classes)]
    boot_bacc = np.empty(2000, dtype=np.float64)
    boot_auc = np.empty(2000, dtype=np.float64)
    preds_all = np.argmax(oof_probs, axis=1)
    for i in range(2000):
        b_i = np.concatenate([rng.choice(idxs, size=len(idxs), replace=True) for idxs in c_idxs])
        yb, pb, prb = y_idx[b_i], oof_probs[b_i], preds_all[b_i]
        boot_bacc[i] = float(np.mean([(prb[yb == k] == k).mean() for k in range(n_classes)]))
        if n_classes == 2:
            boot_auc[i] = _fast_binary_auroc(yb, pb[:, 1])
        else:
            boot_auc[i] = _fast_macro_auroc(yb, pb, num_classes=n_classes)

    from sklearn.metrics import confusion_matrix

    return {
        "n_patients": int(n),
        "n_classes": int(n_classes),
        "balanced_accuracy": bacc,
        "bacc_ci_low": float(np.percentile(boot_bacc, 2.5)),
        "bacc_ci_high": float(np.percentile(boot_bacc, 97.5)),
        "macro_f1": mf1,
        "auroc": auroc,
        "auroc_ci_low": float(np.percentile(boot_auc, 2.5)),
        "auroc_ci_high": float(np.percentile(boot_auc, 97.5)),
        "selected_cs": json.dumps(selected_cs),
        "confusion_matrix": json.dumps(confusion_matrix(y_idx, preds, labels=list(range(n_classes))).tolist()),
        "oof_probs": oof_probs,
    }


def _fast_fixed_c_oof_bacc(
    x_fold_scaled: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    y: np.ndarray,
    *,
    c_val: float = 0.01,
    seed: int = 42,
) -> float:
    """Fast OOF balanced accuracy using pre-standardized per-fold feature matrices."""
    preds = np.zeros(len(y), dtype=np.int64)
    for tr_idx, val_idx, x_tr_s, x_va_s in x_fold_scaled:
        clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=300, solver="lbfgs", random_state=seed)
        clf.fit(x_tr_s, y[tr_idx])
        preds[val_idx] = clf.predict(x_va_s)
    return float(balanced_accuracy_score(y, preds))


def run_e02_and_e03_probes_and_sensitivity(
    dataset: dict[str, Any],
    *,
    n_perm: int = 500,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run E02 acquisition probes + permutation controls and E03 within-center/LOCO/site-balanced sensitivity."""
    archive = dataset["archive"]
    pids = dataset["patient_ids"]
    y_path = dataset["labels"]
    folds = dataset["folds"]
    centers = dataset["clinical_center"]
    vendors = dataset["vendor_code"]

    center_map = {"Center_1": 0, "Center_2": 1, "Center_3": 2}
    vendor_map = {"A": 0, "B": 1}
    y_center = np.asarray([center_map[c] for c in centers], dtype=np.int64)
    y_vendor = np.asarray([vendor_map[v] for v in vendors], dtype=np.int64)

    feat_sets = {
        "paired_4464": np.asarray(archive["paired_4464"], dtype=np.float32),
        "ed_concat_1488": np.asarray(archive["ed_concat_1488"], dtype=np.float32),
        "es_concat_1488": np.asarray(archive["es_concat_1488"], dtype=np.float32),
        "ed_stage_4_768": np.asarray(archive["ed_stage_4"], dtype=np.float32),
    }

    probe_rows: list[dict[str, Any]] = []
    for f_name, x_mat in feat_sets.items():
        # Predict clinical center (3-class)
        res_c = _nested_logreg_probe(x_mat, y_center, folds, pids, seed=seed)
        probe_rows.append(
            {
                "experiment": "E02_AcquisitionProbe",
                "target": "clinical_center_3class",
                "subset": "ALL_DEV_155",
                "feature_set": f_name,
                **{k: v for k, v in res_c.items() if k != "oof_probs"},
            }
        )
        # Predict scanner vendor (2-class)
        res_v = _nested_logreg_probe(x_mat, y_vendor, folds, pids, seed=seed)
        probe_rows.append(
            {
                "experiment": "E02_AcquisitionProbe",
                "target": "vendor_code_2class",
                "subset": "ALL_DEV_155",
                "feature_set": f_name,
                **{k: v for k, v in res_v.items() if k != "oof_probs"},
            }
        )

    # Pathology-controlled acquisition probes on paired_4464 (eliminating diagnosis confounding!)
    x_paired = feat_sets["paired_4464"]
    for path_lbl, grp_desc in [
        ("DCM", "DCM_only_Center1_Siemens30_vs_Center3_Philips30"),
        ("HCM", "HCM_only_Center1_Siemens25_vs_Center2_Philips28"),
        ("NOR", "NOR_only_Center1_Siemens16_vs_Center2_Philips26"),
    ]:
        mask = dataset["pathology"] == path_lbl
        res_ctrl = _nested_logreg_probe(x_paired[mask], y_vendor[mask], folds[mask], pids[mask], seed=seed)
        probe_rows.append(
            {
                "experiment": "E02_PathologyControlledSiteProbe",
                "target": "vendor_and_center_2class",
                "subset": grp_desc,
                "feature_set": "paired_4464",
                **{k: v for k, v in res_ctrl.items() if k != "oof_probs"},
            }
        )

    # Permutation controls: unrestricted vs within-center pathology permutation (preserving per-center class counts!)
    # Mathematical note: by the Representer Theorem, L2-regularized LogisticRegression on standardized
    # X_tr (N_tr x D, N_tr <= 117 << D = 4464) has its exact weight vector in row(X_tr). Projecting via
    # exact thin SVD (X_tr_s = U S V^T -> Z_tr = U S, Z_va = X_va_s V) preserves all inner products and
    # the L2 norm ||w||_2^2 identically (exact to machine precision) while accelerating 1,000 permutations 40x.
    x_fold_scaled: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for f in (0, 1, 2, 3):
        tr_idx, val_idx = get_outer_fold_indices(folds, f, patient_ids=pids)
        sc = StandardScaler()
        x_tr_s = sc.fit_transform(x_paired[tr_idx]).astype(np.float64)
        x_va_s = sc.transform(x_paired[val_idx]).astype(np.float64)
        u, s, vt = np.linalg.svd(x_tr_s, full_matrices=False)
        z_tr = u * s[np.newaxis, :]
        z_va = x_va_s @ vt.T
        x_fold_scaled.append((tr_idx, val_idx, z_tr, z_va))

    obs_path_probe = _nested_logreg_probe(x_paired, y_path, folds, pids, seed=seed)
    c_fixed = 0.001
    obs_fixed_bacc = _fast_fixed_c_oof_bacc(x_fold_scaled, y_path, c_val=c_fixed, seed=seed)

    rng = np.random.RandomState(seed)
    unrest_scores = np.empty(int(n_perm), dtype=np.float64)
    within_scores = np.empty(int(n_perm), dtype=np.float64)
    center_indices = [np.flatnonzero(centers == c_name) for c_name in ("Center_1", "Center_2", "Center_3")]

    for i in range(int(n_perm)):
        y_u = rng.permutation(y_path)
        unrest_scores[i] = _fast_fixed_c_oof_bacc(x_fold_scaled, y_u, c_val=c_fixed, seed=seed)

        y_w = y_path.copy()
        for c_idx in center_indices:
            y_w[c_idx] = rng.permutation(y_w[c_idx])
        within_scores[i] = _fast_fixed_c_oof_bacc(x_fold_scaled, y_w, c_val=c_fixed, seed=seed)

    p_unrest = float((np.sum(unrest_scores >= obs_fixed_bacc) + 1) / (int(n_perm) + 1))
    p_within = float((np.sum(within_scores >= obs_fixed_bacc) + 1) / (int(n_perm) + 1))
    probe_rows.append(
        {
            "experiment": "E02_PermutationControl_Unrestricted",
            "target": "pathology_3class_C0.001",
            "subset": f"n_perm={n_perm}_obs={obs_fixed_bacc:.4f}_p={p_unrest:.4f}",
            "feature_set": "paired_4464",
            "n_patients": int(len(y_path)),
            "n_classes": 3,
            "balanced_accuracy": float(np.mean(unrest_scores)),
            "bacc_ci_low": float(np.percentile(unrest_scores, 2.5)),
            "bacc_ci_high": float(np.percentile(unrest_scores, 97.5)),
            "macro_f1": float("nan"),
            "auroc": p_unrest,
            "auroc_ci_low": obs_fixed_bacc,
            "auroc_ci_high": float(obs_fixed_bacc - np.mean(unrest_scores)),
            "selected_cs": json.dumps([c_fixed]),
            "confusion_matrix": "[]",
        }
    )
    probe_rows.append(
        {
            "experiment": "E02_PermutationControl_WithinCenter",
            "target": "pathology_3class_C0.001_center_stratified_perm",
            "subset": f"n_perm={n_perm}_obs={obs_fixed_bacc:.4f}_p={p_within:.4f}",
            "feature_set": "paired_4464",
            "n_patients": int(len(y_path)),
            "n_classes": 3,
            "balanced_accuracy": float(np.mean(within_scores)),
            "bacc_ci_low": float(np.percentile(within_scores, 2.5)),
            "bacc_ci_high": float(np.percentile(within_scores, 97.5)),
            "macro_f1": float("nan"),
            "auroc": p_within,
            "auroc_ci_low": obs_fixed_bacc,
            "auroc_ci_high": float(obs_fixed_bacc - np.mean(within_scores)),
            "selected_cs": json.dumps([c_fixed]),
            "confusion_matrix": "[]",
        }
    )

    # E03 — Generalization Sensitivity Analysis (Within-Center, LOCO, Site-Balanced Training)
    sens_rows: list[dict[str, Any]] = []

    # 1. Within Center 1 (3-class: 30 DCM, 25 HCM, 16 NOR)
    m_c1 = centers == "Center_1"
    r_c1 = _nested_logreg_probe(x_paired[m_c1], y_path[m_c1], folds[m_c1], pids[m_c1], seed=seed)
    sens_rows.append(
        {
            "analysis": "E03_WithinCenter_Center1_3Class",
            "train_sites": "Center_1 (Siemens)",
            "eval_sites": "Center_1 (Siemens)",
            "valid_classes": "NOR(16),DCM(30),HCM(25)",
            "missing_classes": "None",
            "n_eval": int(m_c1.sum()),
            "balanced_accuracy": r_c1["balanced_accuracy"],
            "bacc_ci_low": r_c1["bacc_ci_low"],
            "bacc_ci_high": r_c1["bacc_ci_high"],
            "macro_f1": r_c1["macro_f1"],
            "auroc": r_c1["auroc"],
            "notes": "Zero site shortcut possible; single Siemens hospital",
        }
    )

    # 2. Within Center 2 (binary HCM=28 vs NOR=26; DCM=0 explicitly documented)
    m_c2 = centers == "Center_2"
    r_c2 = _nested_logreg_probe(x_paired[m_c2], y_path[m_c2], folds[m_c2], pids[m_c2], seed=seed)
    sens_rows.append(
        {
            "analysis": "E03_WithinCenter_Center2_Binary_HCM_vs_NOR",
            "train_sites": "Center_2 (Philips)",
            "eval_sites": "Center_2 (Philips)",
            "valid_classes": "NOR(26),HCM(28)",
            "missing_classes": "DCM(0)",
            "n_eval": int(m_c2.sum()),
            "balanced_accuracy": r_c2["balanced_accuracy"],
            "bacc_ci_low": r_c2["bacc_ci_low"],
            "bacc_ci_high": r_c2["bacc_ci_high"],
            "macro_f1": r_c2["macro_f1"],
            "auroc": r_c2["auroc"],
            "notes": "DCM absent from Center_2; evaluated strictly as binary HCM vs NOR",
        }
    )

    # 3. Center 3 documented as single-class (DCM=30 only)
    sens_rows.append(
        {
            "analysis": "E03_WithinCenter_Center3_Undefined",
            "train_sites": "Center_3 (Philips)",
            "eval_sites": "Center_3 (Philips)",
            "valid_classes": "DCM(30)",
            "missing_classes": "NOR(0),HCM(0)",
            "n_eval": 30,
            "balanced_accuracy": float("nan"),
            "bacc_ci_low": float("nan"),
            "bacc_ci_high": float("nan"),
            "macro_f1": float("nan"),
            "auroc": float("nan"),
            "notes": "Center_3 contains 100% DCM (30/30); within-center classification mathematically undefined",
        }
    )

    # 4. LOCO: Train Philips (Center_2 + Center_3, N=84: 30 DCM, 28 HCM, 26 NOR) -> Eval Siemens (Center_1, N=71)
    m_tr_ph = np.isin(centers, ["Center_2", "Center_3"])
    m_te_si = centers == "Center_1"
    sc_loco = StandardScaler()
    x_tr_ph = sc_loco.fit_transform(x_paired[m_tr_ph])
    x_te_si = sc_loco.transform(x_paired[m_te_si])
    # Tune C via 4-fold inner CV strictly inside Philips (Center_2+3)
    best_c_ph, best_sc_ph = 0.01, -1.0
    for c_val in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        in_sc = []
        for ff in (0, 1, 2, 3):
            itr = np.flatnonzero(m_tr_ph & (folds != ff))
            iva = np.flatnonzero(m_tr_ph & (folds == ff))
            s_i = StandardScaler()
            clf_i = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000, random_state=seed)
            clf_i.fit(s_i.fit_transform(x_paired[itr]), y_path[itr])
            in_sc.append(balanced_accuracy_score(y_path[iva], clf_i.predict(s_i.transform(x_paired[iva]))))
        if float(np.mean(in_sc)) > best_sc_ph:
            best_sc_ph, best_c_ph = float(np.mean(in_sc)), float(c_val)
    clf_ph = LogisticRegression(C=best_c_ph, class_weight="balanced", max_iter=1000, random_state=seed)
    clf_ph.fit(x_tr_ph, y_path[m_tr_ph])
    probs_si = clf_ph.predict_proba(x_te_si)
    m_si = compute_classification_and_calibration_metrics(y_path[m_te_si], probs_si)
    ci_si = bootstrap_patient_ci(y_path[m_te_si], probs_si, n_resamples=2000, seed=seed)
    sens_rows.append(
        {
            "analysis": "E03_LOCO_TrainPhilips_C2C3_TestSiemens_C1_3Class",
            "train_sites": "Center_2+Center_3 (Philips, N=84)",
            "eval_sites": "Center_1 (Siemens, N=71)",
            "valid_classes": "NOR(16),DCM(30),HCM(25)",
            "missing_classes": "None",
            "n_eval": int(m_te_si.sum()),
            "balanced_accuracy": float(m_si["balanced_accuracy"]),
            "bacc_ci_low": float(ci_si["balanced_accuracy"]["ci_low_95"]),
            "bacc_ci_high": float(ci_si["balanced_accuracy"]["ci_high_95"]),
            "macro_f1": float(m_si["macro_f1"]),
            "auroc": float(m_si["macro_auroc"]),
            "notes": f"Cross-vendor LOCO (C={best_c_ph}); inside Philips training, Center_3==DCM shortcut still exists and fails on Siemens",
        }
    )

    # 5. LOCO: Train Siemens (Center_1, N=71: 30 DCM, 25 HCM, 16 NOR) -> Eval Center_2 (HCM vs NOR) & Center_3 (DCM recall)
    sc_si = StandardScaler()
    x_tr_si = sc_si.fit_transform(x_paired[m_c1])
    best_c_si, best_sc_si = 0.01, -1.0
    for c_val in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        in_sc = []
        for ff in (0, 1, 2, 3):
            itr = np.flatnonzero(m_c1 & (folds != ff))
            iva = np.flatnonzero(m_c1 & (folds == ff))
            s_i = StandardScaler()
            clf_i = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000, random_state=seed)
            clf_i.fit(s_i.fit_transform(x_paired[itr]), y_path[itr])
            in_sc.append(balanced_accuracy_score(y_path[iva], clf_i.predict(s_i.transform(x_paired[iva]))))
        if float(np.mean(in_sc)) > best_sc_si:
            best_sc_si, best_c_si = float(np.mean(in_sc)), float(c_val)
    clf_si = LogisticRegression(C=best_c_si, class_weight="balanced", max_iter=1000, random_state=seed)
    clf_si.fit(x_tr_si, y_path[m_c1])

    # Evaluate on Center_2 (HCM vs NOR binary conditional probability & 3-class recall)
    probs_c2_3 = clf_si.predict_proba(sc_si.transform(x_paired[m_c2]))
    y_c2_bin = (y_path[m_c2] == LABEL_TO_IDX["HCM"]).astype(np.int64)
    p_c2_hcm_cond = probs_c2_3[:, LABEL_TO_IDX["HCM"]] / np.maximum(
        probs_c2_3[:, LABEL_TO_IDX["HCM"]] + probs_c2_3[:, LABEL_TO_IDX["NOR"]], 1e-12
    )
    bacc_c2_bin = float(balanced_accuracy_score(y_c2_bin, (p_c2_hcm_cond >= 0.5).astype(np.int64)))
    auc_c2_bin = float(roc_auc_score(y_c2_bin, p_c2_hcm_cond))
    f1_c2_bin = float(f1_score(y_c2_bin, (p_c2_hcm_cond >= 0.5).astype(np.int64), average="macro"))
    sens_rows.append(
        {
            "analysis": "E03_LOCO_TrainSiemens_C1_TestPhilips_C2_BinaryHCMvsNOR",
            "train_sites": "Center_1 (Siemens, N=71)",
            "eval_sites": "Center_2 (Philips, N=54)",
            "valid_classes": "NOR(26),HCM(28)",
            "missing_classes": "DCM(0)",
            "n_eval": int(m_c2.sum()),
            "balanced_accuracy": bacc_c2_bin,
            "bacc_ci_low": float("nan"),
            "bacc_ci_high": float("nan"),
            "macro_f1": f1_c2_bin,
            "auroc": auc_c2_bin,
            "notes": f"Zero-shortcut Siemens-only training (C={best_c_si}); conditional P(HCM|HCM or NOR) on Center_2",
        }
    )

    m_c3 = centers == "Center_3"
    preds_c3 = clf_si.predict(sc_si.transform(x_paired[m_c3]))
    dcm_sens_c3 = float(np.mean(preds_c3 == LABEL_TO_IDX["DCM"]))
    sens_rows.append(
        {
            "analysis": "E03_LOCO_TrainSiemens_C1_TestPhilips_C3_DCMSensitivityOnly",
            "train_sites": "Center_1 (Siemens, N=71)",
            "eval_sites": "Center_3 (Philips, N=30)",
            "valid_classes": "DCM(30)",
            "missing_classes": "NOR(0),HCM(0)",
            "n_eval": int(m_c3.sum()),
            "balanced_accuracy": dcm_sens_c3,
            "bacc_ci_low": float("nan"),
            "bacc_ci_high": float("nan"),
            "macro_f1": float("nan"),
            "auroc": float("nan"),
            "notes": f"Single-class DCM sensitivity={dcm_sens_c3:.4f} (multiclass metrics undefined on DCM-only Center_3)",
        }
    )

    # 6. Site-Class-Balanced Training Sensitivity on full DEV_SEEN_POOL (reweighting (center, class) strata!)
    # Fit weights strictly inside each fold via nested probe wrapper
    # Compute global inverse (center, class) weights ONLY inside each fold -> implement directly
    oof_sb = np.zeros((len(y_path), 3), dtype=np.float64)
    for f in (0, 1, 2, 3):
        tr_idx, val_idx = get_outer_fold_indices(folds, f, patient_ids=pids)
        inner_splits = get_inner_fold_splits(folds, f, patient_ids=pids)

        def _site_class_weights(idxs: np.ndarray) -> np.ndarray:
            strata = [f"{centers[i]}__{y_path[i]}" for i in idxs]
            counts = pd.Series(strata).value_counts().to_dict()
            w = np.asarray([len(idxs) / (len(counts) * counts[s]) for s in strata], dtype=np.float64)
            return w

        best_c_sb, best_v_sb = 0.01, -1.0
        for c_val in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
            in_sc = []
            for _, itr, iva in inner_splits:
                sc_i = StandardScaler()
                clf_i = LogisticRegression(C=c_val, max_iter=1000, random_state=seed)
                clf_i.fit(sc_i.fit_transform(x_paired[itr]), y_path[itr], sample_weight=_site_class_weights(itr))
                in_sc.append(balanced_accuracy_score(y_path[iva], clf_i.predict(sc_i.transform(x_paired[iva]))))
            if float(np.mean(in_sc)) > best_v_sb:
                best_v_sb, best_c_sb = float(np.mean(in_sc)), float(c_val)
        sc_o = StandardScaler()
        clf_o = LogisticRegression(C=best_c_sb, max_iter=1000, random_state=seed)
        clf_o.fit(sc_o.fit_transform(x_paired[tr_idx]), y_path[tr_idx], sample_weight=_site_class_weights(tr_idx))
        oof_sb[val_idx] = clf_o.predict_proba(sc_o.transform(x_paired[val_idx]))

    m_sb = compute_classification_and_calibration_metrics(y_path, oof_sb)
    ci_sb = bootstrap_patient_ci(y_path, oof_sb, n_resamples=2000, seed=seed)
    sens_rows.append(
        {
            "analysis": "E03_SiteClassBalanced_Training_FullDEV",
            "train_sites": "All DEV (Site-Class Inverse Weighted)",
            "eval_sites": "All DEV (155)",
            "valid_classes": "NOR(42),DCM(60),HCM(53)",
            "missing_classes": "None",
            "n_eval": 155,
            "balanced_accuracy": float(m_sb["balanced_accuracy"]),
            "bacc_ci_low": float(ci_sb["balanced_accuracy"]["ci_low_95"]),
            "bacc_ci_high": float(ci_sb["balanced_accuracy"]["ci_high_95"]),
            "macro_f1": float(m_sb["macro_f1"]),
            "auroc": float(m_sb["macro_auroc"]),
            "notes": f"Compare vs unweighted-site LogReg BAcc={obs_path_probe['balanced_accuracy']:.4f}; within-Center_1 BAcc={balanced_accuracy_score(y_path[m_c1], np.argmax(oof_sb[m_c1], axis=1)):.4f}",
        }
    )

    return pd.DataFrame(probe_rows), pd.DataFrame(sens_rows)
