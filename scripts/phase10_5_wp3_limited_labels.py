"""Phase 10.5 WP3 — Limited-Label Scarcity Curve (E04: 10%, 25%, 50%, 100%).

Evaluates label efficiency of frozen Triad representations (C01, A6, C04, C05b) — and
optionally CineMA once extracted — across stratified labeled training fractions
(10%, 25%, 50%, 100% of each DEV_SEEN_POOL training fold, 3 deterministic sub-draws x 4 folds).

STRICT ZERO LEAKAGE:
- Stratified subsampling, StandardScaler, inner-CV L2 C selection, and R01 temperature scaling
  are fitted EXCLUSIVELY inside each limited DEV training subset.
- Evaluated on DEV_SEEN_POOL OOF + locked TEST_SEEN, TEST_UNSEEN_VENDOR, EXT_ACDC_CORE.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.calibration import _softmax_np
from src.evaluation.metrics import compute_classification_and_calibration_metrics
from src.features.cache import _atomic_write_json

OUT_DIR = PROJECT_ROOT / "results" / "phase_10_5" / "wp3_limited_labels"
LABEL_MAP = {"NOR": 0, "DCM": 1, "HCM": 2}
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
BUDGETS = [0.10, 0.25, 0.50, 1.00]
SUBDRAW_SEEDS = [42, 101, 2026]


def extract_features_from_npz(npz_path: Path, mode: str) -> tuple[list[str], np.ndarray]:
    z = np.load(npz_path, allow_pickle=True)
    pids = [str(p) for p in z["patient_id"].tolist()]
    if mode == "gap":
        X = np.asarray(z["paired_4464"], dtype=np.float64)
    elif mode == "std":
        X = np.concatenate([z["ed_std_1488"], z["es_std_1488"], z["std_diff_1488"]], axis=1).astype(np.float64)
    elif mode == "gap_std":
        X = np.concatenate([z["paired_4464"], z["ed_std_1488"], z["es_std_1488"], z["std_diff_1488"]], axis=1).astype(
            np.float64
        )
    elif mode == "cinema_gap":
        X = np.asarray(z["paired_gap"], dtype=np.float64)
    elif mode == "cinema_gap_std":
        X = np.asarray(z["paired_gap_std"], dtype=np.float64)
    else:
        raise ValueError(mode)
    return pids, X


def fit_temperature_nll(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing multiclass NLL (strictly on inner-CV OOF logits)."""
    def _loss(log_t: np.ndarray) -> float:
        t = float(np.exp(np.clip(log_t[0], -3.0, 3.0)))
        p = _softmax_np(logits / t)
        p_true = np.clip(p[np.arange(len(y_true)), y_true], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize(_loss, x0=np.array([0.0]), method="L-BFGS-B", bounds=[(-2.5, 2.5)])
    return float(np.exp(np.clip(res.x[0], -2.5, 2.5)))


def stratified_subsample_indices(y: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """Deterministic stratified subsample guaranteeing >= 2 samples per class when possible."""
    if frac >= 0.999:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    chosen = []
    for c in sorted(np.unique(y)):
        idx_c = np.where(y == c)[0]
        n_c = max(2, int(round(len(idx_c) * frac)))
        n_c = min(n_c, len(idx_c))
        chosen.append(rng.choice(idx_c, size=n_c, replace=False))
    return np.sort(np.concatenate(chosen))


def fit_nested_logreg_with_r01(X_tr: np.ndarray, y_tr: np.ndarray, seed: int) -> dict[str, Any]:
    """Fit StandardScaler + inner-CV L2 LogReg + inner-CV R01 temperature strictly on X_tr."""
    min_class = int(np.min(np.bincount(y_tr)))
    n_splits = min(3, max(2, min_class))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(skf.split(X_tr, y_tr))

    best_c = C_GRID[0]
    best_bacc = -1.0
    best_oof_logits = None

    for c_val in C_GRID:
        oof_lg = np.zeros((len(y_tr), 3), dtype=np.float64)
        for itr, iva in splits:
            sc = StandardScaler().fit(X_tr[itr])
            clf = LogisticRegression(
                C=c_val, class_weight="balanced", max_iter=1000, solver="lbfgs", random_state=seed
            )
            clf.fit(sc.transform(X_tr[itr]), y_tr[itr])
            oof_lg[iva] = clf.decision_function(sc.transform(X_tr[iva]))
        bacc = float(balanced_accuracy_score(y_tr, np.argmax(oof_lg, axis=1)))
        if bacc > best_bacc + 1e-12:
            best_bacc = bacc
            best_c = c_val
            best_oof_logits = oof_lg

    t_star = fit_temperature_nll(best_oof_logits, y_tr)
    scaler_full = StandardScaler().fit(X_tr)
    clf_full = LogisticRegression(
        C=best_c, class_weight="balanced", max_iter=1000, solver="lbfgs", random_state=seed
    )
    clf_full.fit(scaler_full.transform(X_tr), y_tr)
    return {"scaler": scaler_full, "clf": clf_full, "best_c": best_c, "temperature": t_star}


def run_wp3_for_representations(rep_specs: list[dict[str, Any]], out_suffix: str = "") -> pd.DataFrame:
    manifest = pd.read_csv(PROJECT_ROOT / "FINAL_COHORT_MANIFEST.csv").set_index("patient_id")
    dev_sub = manifest[manifest["frozen_partition"] == "DEV_SEEN_POOL"]

    per_draw_rows = []
    for spec in rep_specs:
        rep_name = spec["name"]
        mode = spec["mode"]
        dev_pids, X_dev = extract_features_from_npz(Path(spec["dev_npz"]), mode)
        y_dev = np.array([LABEL_MAP[str(dev_sub.loc[p, "official_pathology"])] for p in dev_pids], dtype=int)
        folds = np.array([int(dev_sub.loc[p, "cv_fold_4_dev"]) for p in dev_pids], dtype=int)

        ext_data = {}
        for part in ["TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE"]:
            epids, Xe = extract_features_from_npz(Path(spec["heldout_npz"][part]), mode)
            ye = np.array([LABEL_MAP[str(manifest.loc[p, "official_pathology"])] for p in epids], dtype=int)
            ext_data[part] = (Xe, ye)

        for budget in BUDGETS:
            seeds_here = [SUBDRAW_SEEDS[0]] if budget >= 0.999 else SUBDRAW_SEEDS
            for s_idx, seed in enumerate(seeds_here):
                dev_oof_probs = np.zeros((len(y_dev), 3), dtype=np.float64)
                ext_fold_probs = {part: [] for part in ext_data}
                n_train_list = []

                for f in sorted(np.unique(folds)):
                    tr_idx = np.where(folds != f)[0]
                    va_idx = np.where(folds == f)[0]
                    sub_rel = stratified_subsample_indices(y_dev[tr_idx], budget, seed=seed + int(f) * 17)
                    sub_idx = tr_idx[sub_rel]
                    n_train_list.append(len(sub_idx))

                    fitted = fit_nested_logreg_with_r01(X_dev[sub_idx], y_dev[sub_idx], seed=seed + int(f))
                    sc, clf, t_star = fitted["scaler"], fitted["clf"], fitted["temperature"]

                    lg_va = clf.decision_function(sc.transform(X_dev[va_idx]))
                    dev_oof_probs[va_idx] = _softmax_np(lg_va / t_star)

                    for part, (Xe, _) in ext_data.items():
                        lg_e = clf.decision_function(sc.transform(Xe))
                        ext_fold_probs[part].append(_softmax_np(lg_e / t_star))

                mean_n_train = float(np.mean(n_train_list))
                # Evaluate DEV OOF and each external cohort (4-fold ensemble)
                eval_sets = [("DEV_SEEN_POOL_OOF", y_dev, dev_oof_probs)] + [
                    (part, ext_data[part][1], np.mean(ext_fold_probs[part], axis=0)) for part in ext_data
                ]
                for cname, y_true, probs in eval_sets:
                    met = compute_classification_and_calibration_metrics(y_true, probs)
                    per_draw_rows.append(
                        {
                            "representation": rep_name,
                            "budget_frac": budget,
                            "budget_pct": int(round(budget * 100)),
                            "mean_n_train_per_fold": round(mean_n_train, 1),
                            "subdraw_seed": seed,
                            "cohort": cname,
                            "balanced_accuracy": round(float(met["balanced_accuracy"]), 4),
                            "macro_f1": round(float(met["macro_f1"]), 4),
                            "macro_auroc": round(float(met["macro_auroc"]), 4),
                            "nll": round(float(met["nll"]), 4),
                            "ece": round(float(met["ece"]), 4),
                        }
                    )

    df_draws = pd.DataFrame(per_draw_rows)
    df_agg = (
        df_draws.groupby(["representation", "budget_frac", "budget_pct", "cohort"], as_index=False)
        .agg(
            mean_n_train_per_fold=("mean_n_train_per_fold", "mean"),
            n_subdraws=("subdraw_seed", "count"),
            bacc_mean=("balanced_accuracy", "mean"),
            bacc_sd=("balanced_accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_auroc_mean=("macro_auroc", "mean"),
            macro_auroc_sd=("macro_auroc", "std"),
            nll_mean=("nll", "mean"),
            ece_mean=("ece", "mean"),
        )
        .fillna(0.0)
    )
    for c in ["bacc_mean", "bacc_sd", "macro_f1_mean", "macro_auroc_mean", "macro_auroc_sd", "nll_mean", "ece_mean"]:
        df_agg[c] = df_agg[c].round(4)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_draws.to_csv(OUT_DIR / f"e04_limited_label_per_draw{out_suffix}.csv", index=False)
    df_agg.to_csv(OUT_DIR / f"e04_limited_label_summary{out_suffix}.csv", index=False)
    return df_agg


def main() -> None:
    t0 = time.perf_counter()
    c_root = PROJECT_ROOT / "data" / "processed" / "phase10_v3_1_caches"
    rep_specs = [
        {
            "name": "C01_GAP_4464",
            "mode": "gap",
            "dev_npz": PROJECT_ROOT / "data/processed/phase7_c01_dev_cache/dev_seen_pool_c01_features.npz",
            "heldout_npz": {
                "TEST_SEEN": c_root / "c01_64_256/TEST_SEEN/test_seen_c01_64_256_features.npz",
                "TEST_UNSEEN_VENDOR": c_root / "c01_64_256/TEST_UNSEEN_VENDOR/test_unseen_vendor_c01_64_256_features.npz",
                "EXT_ACDC_CORE": c_root / "c01_64_256/EXT_ACDC_CORE/ext_acdc_core_c01_64_256_features.npz",
            },
        },
        {
            "name": "A6_Mid160_GAP_STD_8928",
            "mode": "gap_std",
            "dev_npz": PROJECT_ROOT / "data/processed/phase9_6_mid160_cache/dev_geometric_midpoint_64_160mm_features.npz",
            "heldout_npz": {
                "TEST_SEEN": c_root / "mid160_64_160/TEST_SEEN/test_seen_mid160_64_160_features.npz",
                "TEST_UNSEEN_VENDOR": c_root / "mid160_64_160/TEST_UNSEEN_VENDOR/test_unseen_vendor_mid160_64_160_features.npz",
                "EXT_ACDC_CORE": c_root / "mid160_64_160/EXT_ACDC_CORE/ext_acdc_core_mid160_64_160_features.npz",
            },
        },
        {
            "name": "C04_ROI_STD_4464",
            "mode": "std",
            "dev_npz": PROJECT_ROOT / "data/processed/phase9_5_c04_c05_cache/dev_cine_motion_energy_shared_ed_es_64_160mm_features.npz",
            "heldout_npz": {
                "TEST_SEEN": c_root / "motion160_64_160/TEST_SEEN/test_seen_motion160_64_160_features.npz",
                "TEST_UNSEEN_VENDOR": c_root / "motion160_64_160/TEST_UNSEEN_VENDOR/test_unseen_vendor_motion160_64_160_features.npz",
                "EXT_ACDC_CORE": c_root / "motion160_64_160/EXT_ACDC_CORE/ext_acdc_core_motion160_64_160_features.npz",
            },
        },
        {
            "name": "C05b_ROI_GAP_STD_8928",
            "mode": "gap_std",
            "dev_npz": PROJECT_ROOT / "data/processed/phase9_5_c04_c05_cache/dev_cine_motion_energy_shared_ed_es_64_160mm_features.npz",
            "heldout_npz": {
                "TEST_SEEN": c_root / "motion160_64_160/TEST_SEEN/test_seen_motion160_64_160_features.npz",
                "TEST_UNSEEN_VENDOR": c_root / "motion160_64_160/TEST_UNSEEN_VENDOR/test_unseen_vendor_motion160_64_160_features.npz",
                "EXT_ACDC_CORE": c_root / "motion160_64_160/EXT_ACDC_CORE/ext_acdc_core_motion160_64_160_features.npz",
            },
        },
    ]
    df_agg = run_wp3_for_representations(rep_specs, out_suffix="_triad")
    elapsed = round(time.perf_counter() - t0, 2)
    _atomic_write_json(OUT_DIR / "wp3_triad_execution_summary.json", {"elapsed_sec": elapsed, "n_rows": int(len(df_agg))})

    print(f"=== WP3 E04 LIMITED-LABEL SCARCITY CURVE COMPLETE ({elapsed}s) ===")
    for c in ["DEV_SEEN_POOL_OOF", "TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE"]:
        print(f"\n--- {c} ---")
        sub = df_agg[df_agg["cohort"] == c].pivot(index="representation", columns="budget_pct", values="bacc_mean")
        print(sub.to_string())


if __name__ == "__main__":
    main()
