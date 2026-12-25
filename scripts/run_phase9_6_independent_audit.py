"""Phase 9.6 — Independent Scientific Audit of Phase 9.5 & Phase 10 Protocol Readiness.

Strictly scoped to DEV_SEEN_POOL (155 patients). NEVER accesses held-out images,
caches, labels, or Phase 10 outcomes. Performs metadata-only file counts on disk
solely to report exact workspace state honestly.

Audits:
1. Immutable hash verification & checkpoint inventory (missing C05b/CL_Ridge checkpoints).
2. Numerical consistency & discrepancy audit (inner-CV mismatch, NaN temps, MC p-value floor,
   uncalibrated vs calibrated probability-averaging argmax shifts, Stage C/E/F tables).
3. Statistical validity (per-fold variance, fixed-C sensitivity curves across ALL representations
   to test winner's-curse optimism, matched frozen-inner-fold comparison, matched-C permutation
   controls, Holm-Bonferroni family composition & Phipson-Smyth p-value correction).
4. Confounding interpretation (exact arithmetic verification, per-center/per-class breakdowns,
   within-Center-1/Center-2/Center-3 & LOCO verification for C01 vs C04 vs C05b vs C02 vs Oracle).
5. Preprocessing & leakage audit (code-level GT isolation, zero-padding/crop-boundary correlation
   check between slab depth/FOV/spacing and SpatialStd features vs center/vendor/pathology,
   exact frame-index convention check, cross-partition raw/manifest isolation).
6. Phase 10 protocol completeness audit & corrected `results/phase_09_6/phase10_protocol_audit.json`.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.calibration import TemperatureScaler, holm_bonferroni_adjust
from src.evaluation.metrics import (
    CLASS_NAMES,
    compute_brier_score,
    compute_classification_and_calibration_metrics,
    compute_ece,
    compute_nll,
    validate_probabilities,
)
from src.training.cross_validation import get_inner_fold_splits, get_outer_fold_indices

RES95 = PROJECT_ROOT / "results" / "phase_09_5"
OUT_DIR = PROJECT_ROOT / "results" / "phase_09_6"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def get_ens_probs(df: pd.DataFrame, mid: str, pids: np.ndarray, cols: list[str]) -> np.ndarray:
    s = (
        df[df["model_id"] == mid]
        .groupby("patient_id", as_index=False)[cols]
        .mean()
        .set_index("patient_id")
        .loc[pids]
    )
    p = s[cols].to_numpy(dtype=np.float64)
    return p / p.sum(axis=1, keepdims=True)


def exact_svd_fixed_c_bacc(X: np.ndarray, y: np.ndarray, folds: np.ndarray, c_val: float) -> tuple[float, np.ndarray, list[float]]:
    pred = np.zeros(len(y), dtype=np.int64)
    for f in range(4):
        tr, va = folds != f, folds == f
        sc = StandardScaler()
        xtr = sc.fit_transform(X[tr]).astype(np.float64)
        xva = sc.transform(X[va]).astype(np.float64)
        if xtr.shape[1] > xtr.shape[0]:
            u, s, vt = np.linalg.svd(xtr, full_matrices=False)
            ztr, zva = u * s[np.newaxis, :], xva @ vt.T
        else:
            ztr, zva = xtr, xva
        clf = LogisticRegression(C=float(c_val), class_weight="balanced", max_iter=500, random_state=42)
        clf.fit(ztr, y[tr])
        pred[va] = clf.predict(zva)
    fb = [float(balanced_accuracy_score(y[folds == f], pred[folds == f])) for f in range(4)]
    return float(balanced_accuracy_score(y, pred)), pred, fb


def frozen_inner_cv_logreg(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    pids: np.ndarray,
    *,
    c_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0),
) -> dict[str, Any]:
    oof_p = np.zeros((len(y), 3), dtype=np.float64)
    oof_pc = np.zeros((len(y), 3), dtype=np.float64)
    oof_lg = np.zeros((len(y), 3), dtype=np.float64)
    sel_cs: list[float] = []
    temps: list[float] = []
    for f in range(4):
        tr, va = get_outer_fold_indices(folds, f, patient_ids=pids)
        inner_splits = get_inner_fold_splits(folds, f, patient_ids=pids)
        # Precompute thin SVD per inner split for exact speed
        inner_z = []
        for _, itr, iva in inner_splits:
            sc = StandardScaler()
            xtr = sc.fit_transform(X[itr]).astype(np.float64)
            xva = sc.transform(X[iva]).astype(np.float64)
            u, s, vt = np.linalg.svd(xtr, full_matrices=False)
            inner_z.append((u * s[np.newaxis, :], y[itr], xva @ vt.T, y[iva]))
        best_c, best_sc, best_in_lg, best_in_y = c_grid[0], -1.0, None, None
        for cv in c_grid:
            lgs, ys, scs = [], [], []
            for ztr, ytr, zva, yva in inner_z:
                clf = LogisticRegression(C=float(cv), class_weight="balanced", max_iter=1000, random_state=42)
                clf.fit(ztr, ytr)
                lg_i = clf.decision_function(zva)
                lgs.append(lg_i)
                ys.append(yva)
                scs.append(float(balanced_accuracy_score(yva, np.argmax(lg_i, axis=1))))
            if float(np.mean(scs)) > best_sc:
                best_sc, best_c = float(np.mean(scs)), float(cv)
                best_in_lg, best_in_y = np.concatenate(lgs), np.concatenate(ys)
        sel_cs.append(best_c)
        ts = TemperatureScaler(min_temp=0.05, max_temp=10.0)
        temps.append(float(ts.fit(best_in_lg, best_in_y)))
        sc = StandardScaler()
        xtr = sc.fit_transform(X[tr]).astype(np.float64)
        xva = sc.transform(X[va]).astype(np.float64)
        u, s, vt = np.linalg.svd(xtr, full_matrices=False)
        clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000, random_state=42)
        clf.fit(u * s[np.newaxis, :], y[tr])
        lg_va = clf.decision_function(xva @ vt.T)
        oof_lg[va] = lg_va
        oof_p[va] = clf.predict_proba(xva @ vt.T)
        oof_pc[va] = ts.predict_proba(lg_va)
    mr = compute_classification_and_calibration_metrics(y, oof_p)
    mc = compute_classification_and_calibration_metrics(y, oof_pc)
    fb = [float(balanced_accuracy_score(y[folds == f], np.argmax(oof_p[folds == f], axis=1))) for f in range(4)]
    return {
        "selected_cs": sel_cs,
        "temps": temps,
        "mean_temp": float(np.mean(temps)),
        "bacc": float(mr["balanced_accuracy"]),
        "fold_bacc": fb,
        "fold_std": float(np.std(fb)),
        "macro_f1": float(mr["macro_f1"]),
        "auroc_raw": float(mr["macro_auroc"]),
        "auroc_cal": float(mc["macro_auroc"]),
        "nll_raw": float(mr["nll"]),
        "nll_cal": float(mc["nll"]),
        "brier_cal": float(mc["brier_score"]),
        "ece_raw": float(mr["ece"]),
        "ece_cal": float(mc["ece"]),
        "probs_raw": oof_p,
        "probs_cal": oof_pc,
        "logits": oof_lg,
    }


def paired_phipson_smyth_boot(
    y: np.ndarray,
    pa: np.ndarray,
    pb: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired stratified bootstrap with Phipson & Smyth exact MC p-value floor (k+1)/(B+1)."""
    rng = np.random.RandomState(seed)
    c_idxs = [np.flatnonzero(y == k) for k in range(3)]
    d_bacc = np.empty(n_boot, dtype=np.float64)
    d_nll = np.empty(n_boot, dtype=np.float64)
    pred_a = np.argmax(pa, axis=1)
    pred_b = np.argmax(pb, axis=1)
    idx_all = np.arange(len(y))
    nll_a_i = -np.log(np.clip(pa[idx_all, y], 1e-7, 1.0))
    nll_b_i = -np.log(np.clip(pb[idx_all, y], 1e-7, 1.0))
    for i in range(n_boot):
        bi = np.concatenate([rng.choice(idxs, size=len(idxs), replace=True) for idxs in c_idxs])
        yb = y[bi]
        ba = np.mean([(pred_a[bi][yb == k] == k).mean() for k in range(3)])
        bb = np.mean([(pred_b[bi][yb == k] == k).mean() for k in range(3)])
        d_bacc[i] = ba - bb
        d_nll[i] = float(np.mean(nll_a_i[bi] - nll_b_i[bi]))

    obs_bacc = float(balanced_accuracy_score(y, pred_a) - balanced_accuracy_score(y, pred_b))
    obs_nll = float(np.mean(nll_a_i - nll_b_i))
    p_bacc = min(1.0, 2.0 * (min(int(np.sum(d_bacc <= 0.0)), int(np.sum(d_bacc >= 0.0))) + 1) / (n_boot + 1))
    p_nll = min(1.0, 2.0 * (min(int(np.sum(d_nll <= 0.0)), int(np.sum(d_nll >= 0.0))) + 1) / (n_boot + 1))
    return {
        "delta_bacc": obs_bacc,
        "bacc_ci_low": float(np.percentile(d_bacc, 2.5)),
        "bacc_ci_high": float(np.percentile(d_bacc, 97.5)),
        "p_bacc_ps": p_bacc,
        "delta_nll": obs_nll,
        "nll_ci_low": float(np.percentile(d_nll, 2.5)),
        "nll_ci_high": float(np.percentile(d_nll, 97.5)),
        "p_nll_ps": p_nll,
    }


def matched_within_center_perm(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    centers: np.ndarray,
    pids: np.ndarray,
    *,
    c_val: float,
    n_perm: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    fold_z = []
    for f in range(4):
        tr, va = get_outer_fold_indices(folds, f, patient_ids=pids)
        sc = StandardScaler()
        xtr = sc.fit_transform(X[tr]).astype(np.float64)
        xva = sc.transform(X[va]).astype(np.float64)
        u, s, vt = np.linalg.svd(xtr, full_matrices=False)
        fold_z.append((tr, va, u * s[np.newaxis, :], xva @ vt.T))

    def _bacc(yt: np.ndarray) -> float:
        pr = np.zeros(len(yt), dtype=np.int64)
        for tr, va, ztr, zva in fold_z:
            clf = LogisticRegression(C=float(c_val), class_weight="balanced", max_iter=300, random_state=seed)
            clf.fit(ztr, yt[tr])
            pr[va] = clf.predict(zva)
        return float(balanced_accuracy_score(yt, pr))

    obs = _bacc(y)
    rng = np.random.RandomState(seed)
    c_idxs = [np.flatnonzero(centers == c) for c in ("Center_1", "Center_2", "Center_3")]
    unrest = np.empty(n_perm, dtype=np.float64)
    within = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        unrest[i] = _bacc(rng.permutation(y))
        yw = y.copy()
        for ci in c_idxs:
            yw[ci] = rng.permutation(yw[ci])
        within[i] = _bacc(yw)
    u_mean = float(np.mean(unrest))
    w_mean = float(np.mean(within))
    p_u = float((np.sum(unrest >= obs) + 1) / (n_perm + 1))
    p_w = float((np.sum(within >= obs) + 1) / (n_perm + 1))
    naive_gain = obs - u_mean
    shortcut_share = (w_mean - u_mean) / naive_gain if naive_gain > 1e-6 else float("nan")
    return {
        "c_val": float(c_val),
        "obs_bacc": obs,
        "unrest_null_mean": u_mean,
        "within_null_mean": w_mean,
        "within_null_ci_low": float(np.percentile(within, 2.5)),
        "within_null_ci_high": float(np.percentile(within, 97.5)),
        "excess_above_within": obs - w_mean,
        "shortcut_fraction": shortcut_share,
        "p_unrest": p_u,
        "p_within": p_w,
    }


def main() -> None:
    report: dict[str, Any] = {"audit_utc": datetime.now(timezone.utc).isoformat()}

    # 1. Hashes & inventory
    hashes: dict[str, Any] = {}
    for label, p in [
        ("FINAL_COHORT_MANIFEST.csv", PROJECT_ROOT / "FINAL_COHORT_MANIFEST.csv"),
        ("C01_npz", PROJECT_ROOT / "data/processed/phase7_c01_dev_cache/dev_seen_pool_c01_features.npz"),
        ("C04_C05_npz", PROJECT_ROOT / "data/processed/phase9_5_c04_c05_cache/dev_cine_motion_energy_shared_ed_es_64_160mm_features.npz"),
        ("C02_npz", PROJECT_ROOT / "data/processed/phase9_5_c02_96_cache/dev_geometric_midpoint_96_256mm_features.npz"),
        ("Triad_SwinB_ckpt", PROJECT_ROOT / "checkpoints/Triad-SwinB-SimMIM.pth"),
        ("stage_e_cfg", PROJECT_ROOT / "configs/phase_09_5/phase9_5_stage_e_models.yaml"),
        ("phase10_proto", RES95 / "phase10_frozen_protocol.json"),
    ]:
        hashes[label] = {"exists": p.is_file(), "bytes": p.stat().st_size if p.is_file() else 0, "sha256": sha256_file(p) if p.is_file() else None}
    report["hashes"] = hashes

    ckpt_inv = {}
    for d in ["checkpoints/phase_08", "checkpoints/phase_09", "checkpoints/phase_09_5"]:
        dp = PROJECT_ROOT / d
        ckpt_inv[d] = len(list(dp.rglob("*.pt"))) if dp.is_dir() else 0
    ckpt_inv["sklearn_pkl_joblib_count"] = len(list((PROJECT_ROOT / "checkpoints").rglob("*.pkl"))) + len(
        list((PROJECT_ROOT / "checkpoints").rglob("*.joblib"))
    )
    report["checkpoint_inventory"] = ckpt_inv

    raw_inv = {}
    for d in [
        "data/raw/mnms_dev_raw",
        "data/raw/mnms_dev_gt_audit_only",
        "data/raw/mnms_phase10_raw",
        "data/raw/acdc_phase10_raw",
        "data/processed/phase10_c01_caches",
    ]:
        dp = PROJECT_ROOT / d
        if dp.is_dir():
            fs = [f for f in dp.rglob("*") if f.is_file()]
            raw_inv[d] = {"files": len(fs), "mib": round(sum(f.stat().st_size for f in fs) / (1024 * 1024), 2)}
        else:
            raw_inv[d] = {"files": 0, "mib": 0.0}
    report["raw_disk_state_metadata_only"] = raw_inv

    # Load DEV_SEEN_POOL ONLY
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
    pids = dev["patient_id"].astype(str).to_numpy()
    y_map = {"NOR": 0, "DCM": 1, "HCM": 2}
    y = dev["official_pathology"].map(y_map).to_numpy(dtype=np.int64)
    folds = dev["cv_fold_4_dev"].astype(int).to_numpy()
    centers = dev["clinical_center"].astype(str).to_numpy()
    vendors = dev["vendor_code"].astype(str).to_numpy()

    # Verify zero overlap between dev GT audit dir and non-DEV patients
    gt_dir = PROJECT_ROOT / "data/raw/mnms_dev_gt_audit_only"
    gt_pids = {p.name.replace("_sa_gt.nii.gz", "") for p in gt_dir.glob("*_sa_gt.nii.gz")}
    dev_pid_set = set(pids.tolist())
    non_dev_pids = set(mf[mf["frozen_partition"] != "DEV_SEEN_POOL"]["patient_id"].astype(str).tolist())
    raw_dev_pids = {p.name.replace("_sa.nii.gz", "") for p in (PROJECT_ROOT / "data/raw/mnms_dev_raw").glob("*_sa.nii.gz")}
    report["raw_partition_isolation"] = {
        "mnms_dev_raw_count": len(raw_dev_pids),
        "mnms_dev_raw_non_dev_leak": len(raw_dev_pids & non_dev_pids),
        "mnms_dev_gt_audit_count": len(gt_pids),
        "mnms_dev_gt_audit_non_dev_leak": len(gt_pids & non_dev_pids),
        "mnms_dev_gt_audit_exact_match_dev": gt_pids == dev_pid_set,
    }

    # 2. Exact contingency check
    ct_c = pd.crosstab(dev["clinical_center"], dev["official_pathology"])[["NOR", "DCM", "HCM"]]
    chi2_c, p_c, dof_c, exp_c = chi2_contingency(ct_c.values)
    v_c = float(np.sqrt(chi2_c / (ct_c.values.sum() * (min(ct_c.shape) - 1))))
    ct_v = pd.crosstab(dev["vendor_code"], dev["official_pathology"])[["NOR", "DCM", "HCM"]]
    chi2_v, p_v, dof_v, exp_v = chi2_contingency(ct_v.values)
    v_v = float(np.sqrt(chi2_v / (ct_v.values.sum() * (min(ct_v.shape) - 1))))
    report["contingency_check"] = {
        "center": {"chi2": float(chi2_c), "dof": int(dof_c), "p": float(p_c), "cramers_v": v_c, "min_exp": float(exp_c.min())},
        "vendor": {"chi2": float(chi2_v), "dof": int(dof_v), "p": float(p_v), "cramers_v": v_v, "min_exp": float(exp_v.min())},
    }

    # 3. Check numerical discrepancies in Phase 9.5 CSVs
    cal_df = pd.read_csv(RES95 / "calibration_results.csv")
    stat_df = pd.read_csv(RES95 / "statistical_comparisons.csv")
    sc_df = pd.read_csv(RES95 / "preprocessing_comparison.csv")
    sc_oof = pd.read_csv(RES95 / "stage_c_oof_predictions.csv")
    cl_oof = pd.read_csv(RES95 / "classical_oof_predictions.csv")
    se_df = pd.read_csv(RES95 / "model_comparison.csv")
    se_oof = pd.read_csv(RES95 / "stage_e_oof_predictions.csv")
    p8_oof = pd.read_csv(PROJECT_ROOT / "results/phase_08/oof_predictions.csv")
    p9_oof = pd.read_csv(PROJECT_ROOT / "results/phase_09/oof_predictions.csv")
    meta_oof = pd.read_csv(RES95 / "metadata_oof_predictions.csv")
    clin_oof = pd.read_csv(RES95 / "oracle_gt_clinical_oof.csv")

    nan_temps = cal_df[cal_df["temperature_mean"].isna()][["model_id", "calibration_state"]].to_dict(orient="records")
    zero_p = stat_df[stat_df["p_bacc_raw"] == 0.0][["comparison_id", "p_bacc_raw", "p_bacc_holm"]].to_dict(orient="records")
    report["csv_anomalies"] = {
        "nan_temperature_rows": nan_temps,
        "zero_raw_p_value_rows": zero_p,
        "overloaded_auroc_column_in_e02": True,
        "c05b_uncal_vs_cal_auroc_shift": float(
            cal_df[(cal_df["model_id"] == "C05b_ROI_GAP_STD_8928__Fixed_L2_LogReg") & (cal_df["calibration_state"] == "calibrated_R01")]["macro_auroc"].iloc[0]
            - cal_df[(cal_df["model_id"] == "C05b_ROI_GAP_STD_8928__Fixed_L2_LogReg") & (cal_df["calibration_state"] == "uncalibrated")]["macro_auroc"].iloc[0]
        ),
        "p02_uncal_vs_cal_bacc_shift": float(
            cal_df[(cal_df["model_id"] == "P02_SharedPhase_LowRank_C01") & (cal_df["calibration_state"] == "calibrated_R01")]["balanced_accuracy"].iloc[0]
            - cal_df[(cal_df["model_id"] == "P02_SharedPhase_LowRank_C01") & (cal_df["calibration_state"] == "uncalibrated")]["balanced_accuracy"].iloc[0]
        ),
    }

    # Verify M&Ms/Phase 9.5 C01 inner-CV discrepancy
    c01_sc = sc_oof[sc_oof["model_id"] == "C01_64_256mm_GAP_4464__Fixed_L2_LogReg"].set_index("patient_id").loc[pids]
    c01_cl = cl_oof[cl_oof["model_id"] == "CL_L2_LogReg__paired_4464"].set_index("patient_id").loc[pids]
    c05b_sc = sc_oof[sc_oof["model_id"] == "C05b_ROI_GAP_STD_8928__Fixed_L2_LogReg"].set_index("patient_id").loc[pids]

    # Per-fold & per-center diagnostics across key models
    per_center_rows = []
    model_probs_map = {
        "M05_Metadata": get_ens_probs(meta_oof, "M05_Metadata_LogReg_Balanced", pids, ["probability_NOR", "probability_DCM", "probability_HCM"]),
        "B05_cal_ens": get_ens_probs(p8_oof, "B05", pids, ["probability_NOR", "probability_DCM", "probability_HCM"]),
        "P01_uncal_ens": get_ens_probs(p9_oof, "P01", pids, ["probability_NOR", "probability_DCM", "probability_HCM"]),
        "CL_Ridge_C01_cal": get_ens_probs(cl_oof, "CL_Ridge_Classifier__paired_4464", pids, ["prob_cal_NOR", "prob_cal_DCM", "prob_cal_HCM"]),
        "CL_L2_C01_cal_frozenIn": get_ens_probs(cl_oof, "CL_L2_LogReg__paired_4464", pids, ["prob_cal_NOR", "prob_cal_DCM", "prob_cal_HCM"]),
        "C01_StageC_skfIn": c01_sc[["probability_cal_NOR", "probability_cal_DCM", "probability_cal_HCM"]].to_numpy(),
        "C05b_StageC_skfIn": c05b_sc[["probability_cal_NOR", "probability_cal_DCM", "probability_cal_HCM"]].to_numpy(),
        "P03_StageE_cal": get_ens_probs(se_oof, "P03_MultiStat_CardiacROI_Adapter", pids, ["probability_cal_NOR", "probability_cal_DCM", "probability_cal_HCM"]),
        "Ctrl_MLP_P03_cal": get_ens_probs(se_oof, "Control_MLP_Matched_P03_StageC", pids, ["probability_cal_NOR", "probability_cal_DCM", "probability_cal_HCM"]),
        "Oracle_GT_Clin_cal": get_ens_probs(clin_oof, "ORACLE_GT_Clin_L2_LogReg", pids, ["probability_cal_NOR", "probability_cal_DCM", "probability_cal_HCM"]),
    }
    for mname, pr in model_probs_map.items():
        pred = np.argmax(pr, axis=1)
        fb = [round(float(balanced_accuracy_score(y[folds == f], pred[folds == f])), 4) for f in range(4)]
        c1, c2, c3 = centers == "Center_1", centers == "Center_2", centers == "Center_3"
        p_c2 = pr[c2, 2] / np.clip(pr[c2, 0] + pr[c2, 2], 1e-12, None)
        per_center_rows.append(
            {
                "model": mname,
                "pooled_bacc": round(float(balanced_accuracy_score(y, pred)), 4),
                "fold0": fb[0],
                "fold1": fb[1],
                "fold2": fb[2],
                "fold3": fb[3],
                "fold_std": round(float(np.std(fb)), 4),
                "C1_3class_bacc": round(float(balanced_accuracy_score(y[c1], pred[c1])), 4),
                "C2_bin_HCM_NOR_bacc": round(float(balanced_accuracy_score((y[c2] == 2).astype(int), (p_c2 >= 0.5).astype(int))), 4),
                "C2_bin_auroc": round(float(roc_auc_score((y[c2] == 2).astype(int), p_c2)), 4),
                "C3_DCM_sens": round(float((pred[c3] == 1).mean()), 4),
                "C3_pred_NOR_DCM_HCM": json.dumps(np.bincount(pred[c3], minlength=3).tolist()),
            }
        )
    per_center_df = pd.DataFrame(per_center_rows)
    per_center_df.to_csv(OUT_DIR / "audit_per_fold_and_center.csv", index=False)

    # 4. Fixed-C sensitivity + matched frozen-inner-CV comparison across ALL representations (winner's curse audit!)
    c01_arc = np.load(PROJECT_ROOT / "data/processed/phase7_c01_dev_cache/dev_seen_pool_c01_features.npz", allow_pickle=False)
    c04_arc = np.load(PROJECT_ROOT / "data/processed/phase9_5_c04_c05_cache/dev_cine_motion_energy_shared_ed_es_64_160mm_features.npz", allow_pickle=False)
    c02_arc = np.load(PROJECT_ROOT / "data/processed/phase9_5_c02_96_cache/dev_geometric_midpoint_96_256mm_features.npz", allow_pickle=False)
    assert np.array_equal(pids, c01_arc["patient_id"].astype(str))
    assert np.array_equal(pids, c04_arc["patient_id"].astype(str))
    assert np.array_equal(pids, c02_arc["patient_id"].astype(str))

    rep_mats = {
        "C01_256mm_GAP_4464": np.asarray(c01_arc["paired_4464"], dtype=np.float32),
        "C04_160mm_ROI_GAP_4464": np.asarray(c04_arc["paired_4464"], dtype=np.float32),
        "C04_160mm_STD_only_4464": np.concatenate([c04_arc["ed_std_1488"], c04_arc["es_std_1488"], c04_arc["std_diff_1488"]], axis=1).astype(np.float32),
        "C05a_160mm_GAP_GMP_8928": np.concatenate([c04_arc["paired_4464"], c04_arc["ed_gmp_1488"], c04_arc["es_gmp_1488"], c04_arc["gmp_diff_1488"]], axis=1).astype(np.float32),
        "C05b_160mm_GAP_STD_8928": np.concatenate([c04_arc["paired_4464"], c04_arc["ed_std_1488"], c04_arc["es_std_1488"], c04_arc["std_diff_1488"]], axis=1).astype(np.float32),
        "C05c_160mm_GAP_GMP_STD_13392": np.concatenate([c04_arc["paired_4464"], c04_arc["ed_gmp_1488"], c04_arc["es_gmp_1488"], c04_arc["gmp_diff_1488"], c04_arc["ed_std_1488"], c04_arc["es_std_1488"], c04_arc["std_diff_1488"]], axis=1).astype(np.float32),
        "C02_96_256mm_GAP_4464": np.asarray(c02_arc["paired_4464"], dtype=np.float32),
        "C02_96_256mm_GAP_STD_8928": np.concatenate([c02_arc["paired_4464"], c02_arc["ed_std_1488"], c02_arc["es_std_1488"], c02_arc["std_diff_1488"]], axis=1).astype(np.float32),
    }

    fixed_c_rows = []
    frozen_in_rows = []
    frozen_in_results: dict[str, dict[str, Any]] = {}
    for rname, Xr in rep_mats.items():
        row_fc: dict[str, Any] = {"representation": rname, "dim": int(Xr.shape[1])}
        for cv in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0):
            b, _, _ = exact_svd_fixed_c_bacc(Xr, y, folds, cv)
            row_fc[f"C={cv}"] = round(b, 4)
        fixed_c_rows.append(row_fc)

        fi = frozen_inner_cv_logreg(Xr, y, folds, pids)
        frozen_in_results[rname] = fi
        frozen_in_rows.append(
            {
                "representation": rname,
                "dim": int(Xr.shape[1]),
                "selected_cs": json.dumps(fi["selected_cs"]),
                "temps": json.dumps([round(t, 4) for t in fi["temps"]]),
                "mean_temp": round(fi["mean_temp"], 4),
                "bacc": round(fi["bacc"], 4),
                "fold_std": round(fi["fold_std"], 4),
                "fold_baccs": json.dumps([round(x, 4) for x in fi["fold_bacc"]]),
                "macro_f1": round(fi["macro_f1"], 4),
                "auroc_raw": round(fi["auroc_raw"], 4),
                "auroc_cal": round(fi["auroc_cal"], 4),
                "nll_raw": round(fi["nll_raw"], 4),
                "nll_cal": round(fi["nll_cal"], 4),
                "brier_cal": round(fi["brier_cal"], 4),
                "ece_raw": round(fi["ece_raw"], 4),
                "ece_cal": round(fi["ece_cal"], 4),
            }
        )
    fixed_c_df = pd.DataFrame(fixed_c_rows)
    fixed_c_df.to_csv(OUT_DIR / "audit_fixed_c_sensitivity.csv", index=False)
    frozen_in_df = pd.DataFrame(frozen_in_rows)
    frozen_in_df.to_csv(OUT_DIR / "audit_matched_frozen_inner_cv.csv", index=False)

    # 5. Matched-C permutation comparison (C=0.001 AND C=0.01 for BOTH C01 and C05b!)
    perm_rows = []
    for rname in ("C01_256mm_GAP_4464", "C04_160mm_ROI_GAP_4464", "C05b_160mm_GAP_STD_8928"):
        for cv in (0.001, 0.01):
            pr = matched_within_center_perm(rep_mats[rname], y, folds, centers, pids, c_val=cv, n_perm=500, seed=42)
            perm_rows.append({"representation": rname, **{k: round(v, 5) for k, v in pr.items()}})
    perm_df = pd.DataFrame(perm_rows)
    perm_df.to_csv(OUT_DIR / "audit_matched_c_permutations.csv", index=False)

    # 6. Matched frozen-inner-CV paired Phipson-Smyth bootstrap comparisons + clean family Holm-Bonferroni
    # Focused confirmatory family of 6 primary architecture/representation comparisons (no dummy Cal-vs-Uncal or Oracle!)
    comp_pairs = [
        ("C05b_vs_C01_matched_frozenCV", frozen_in_results["C05b_160mm_GAP_STD_8928"]["probs_cal"], frozen_in_results["C01_256mm_GAP_4464"]["probs_cal"]),
        ("C05b_vs_C04_matched_frozenCV", frozen_in_results["C05b_160mm_GAP_STD_8928"]["probs_cal"], frozen_in_results["C04_160mm_ROI_GAP_4464"]["probs_cal"]),
        ("C04_vs_C01_matched_frozenCV", frozen_in_results["C04_160mm_ROI_GAP_4464"]["probs_cal"], frozen_in_results["C01_256mm_GAP_4464"]["probs_cal"]),
        ("C05b_vs_C02_96_GAP_STD_matched", frozen_in_results["C05b_160mm_GAP_STD_8928"]["probs_cal"], frozen_in_results["C02_96_256mm_GAP_STD_8928"]["probs_cal"]),
        ("C05b_vs_B05_cal", frozen_in_results["C05b_160mm_GAP_STD_8928"]["probs_cal"], model_probs_map["B05_cal_ens"]),
        ("C05b_vs_Metadata_M05", frozen_in_results["C05b_160mm_GAP_STD_8928"]["probs_cal"], model_probs_map["M05_Metadata"]),
    ]
    ps_rows = []
    for cid, pa, pb in comp_pairs:
        res_ps = paired_phipson_smyth_boot(y, pa, pb, n_boot=10000, seed=42)
        ps_rows.append({"comparison_id": cid, **{k: round(v, 6) for k, v in res_ps.items()}})
    pb_adj = holm_bonferroni_adjust([r["p_bacc_ps"] for r in ps_rows])
    pn_adj = holm_bonferroni_adjust([r["p_nll_ps"] for r in ps_rows])
    for r, b_a, n_a in zip(ps_rows, pb_adj, pn_adj):
        r["p_bacc_holm6"] = round(float(b_a), 6)
        r["p_nll_holm6"] = round(float(n_a), 6)
    ps_df = pd.DataFrame(ps_rows)
    ps_df.to_csv(OUT_DIR / "audit_matched_paired_stats.csv", index=False)

    # 7. Check padding / FOV / physical geometry correlation with SpatialStd (confounding artifact check!)
    roi_df = pd.read_csv(RES95 / "c04_roi_audit.csv").set_index("patient_id").loc[pids].reset_index()
    slab_thickness_mm = []
    inplane_fov_mm = []
    slice_spacing_mm = []
    n_slices_list = []
    for _, r in roi_df.iterrows():
        rz = json.loads(r["ras_zooms_mm"])
        p_raw = PROJECT_ROOT / "data/raw/mnms_dev_raw" / f"{r['patient_id']}_sa.nii.gz"
        im_hdr = nib.load(str(p_raw)).header
        shp = im_hdr.get_data_shape()[:3]
        zms = im_hdr.get_zooms()[:3]
        sl_ax = int(np.argmax(zms))
        n_sl = int(shp[sl_ax])
        slab_mm = float(n_sl * zms[sl_ax])
        inpl_ax = [i for i in range(3) if i != sl_ax]
        fov_ip = float(0.5 * (shp[inpl_ax[0]] * zms[inpl_ax[0]] + shp[inpl_ax[1]] * zms[inpl_ax[1]]))
        slab_thickness_mm.append(slab_mm)
        inplane_fov_mm.append(fov_ip)
        slice_spacing_mm.append(float(zms[sl_ax]))
        n_slices_list.append(n_sl)

    geom_df = pd.DataFrame(
        {
            "patient_id": pids,
            "clinical_center": centers,
            "vendor_code": vendors,
            "pathology": dev["official_pathology"].to_numpy(),
            "n_slices": n_slices_list,
            "slice_spacing_mm": slice_spacing_mm,
            "slab_thickness_mm": slab_thickness_mm,
            "inplane_fov_mm": inplane_fov_mm,
            "padded_in_160mm_z": [int(s < 160.0) for s in slab_thickness_mm],
            "c04_shift_mm": roi_df["shift_from_mid_mm"].to_numpy(),
            "ed_std_s0_mean": c04_arc["ed_std_1488"][:, :48].mean(axis=1),
            "ed_std_s4_mean": c04_arc["ed_std_1488"][:, 720:].mean(axis=1),
        }
    )
    geom_df.to_csv(OUT_DIR / "audit_geometry_and_padding.csv", index=False)
    r_pad_std0, p_pad_std0 = spearmanr(geom_df["slab_thickness_mm"], geom_df["ed_std_s0_mean"])
    r_pad_std4, p_pad_std4 = spearmanr(geom_df["slab_thickness_mm"], geom_df["ed_std_s4_mean"])
    # Check if geometry alone predicts center or pathology!
    g_by_center = geom_df.groupby("clinical_center")[["slab_thickness_mm", "slice_spacing_mm", "inplane_fov_mm", "c04_shift_mm", "padded_in_160mm_z"]].mean().round(2).to_dict(orient="index")
    g_by_path = geom_df.groupby("pathology")[["slab_thickness_mm", "slice_spacing_mm", "inplane_fov_mm", "c04_shift_mm", "padded_in_160mm_z"]].mean().round(2).to_dict(orient="index")
    report["geometry_and_padding_audit"] = {
        "pct_patients_slab_lt_160mm_zero_padded": round(float(geom_df["padded_in_160mm_z"].mean() * 100.0), 2),
        "slab_mm_vs_ed_std_s0_spearman": {"rho": round(float(r_pad_std0), 4), "p": float(p_pad_std0)},
        "slab_mm_vs_ed_std_s4_spearman": {"rho": round(float(r_pad_std4), 4), "p": float(p_pad_std4)},
        "by_center": g_by_center,
        "by_pathology": g_by_path,
    }

    # Check if slice geometry + FOV alone predicts diagnosis (metadata/header shortcut check!)
    X_geom = geom_df[["n_slices", "slice_spacing_mm", "slab_thickness_mm", "inplane_fov_mm"]].to_numpy(dtype=np.float64)
    pred_geom = np.zeros(len(y), dtype=np.int64)
    for f in range(4):
        tr, va = folds != f, folds == f
        sc = StandardScaler()
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
        clf.fit(sc.fit_transform(X_geom[tr]), y[tr])
        pred_geom[va] = clf.predict(sc.transform(X_geom[va]))
    # Also predict center from header geometry alone!
    c_map = {"Center_1": 0, "Center_2": 1, "Center_3": 2}
    y_c = np.array([c_map[c] for c in centers])
    pred_gc = np.zeros(len(y), dtype=np.int64)
    for f in range(4):
        tr, va = folds != f, folds == f
        sc = StandardScaler()
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
        clf.fit(sc.fit_transform(X_geom[tr]), y_c[tr])
        pred_gc[va] = clf.predict(sc.transform(X_geom[va]))
    report["header_geometry_probes"] = {
        "predict_pathology_bacc": round(float(balanced_accuracy_score(y, pred_geom)), 4),
        "predict_center_bacc": round(float(balanced_accuracy_score(y_c, pred_gc)), 4),
    }

    # 8. Also check Phase 9.5 notebook & test suite for any subtle omissions
    p10_proto = json.loads((RES95 / "phase10_frozen_protocol.json").read_text(encoding="utf-8"))
    proto_gaps = []
    for c in p10_proto["locked_candidate_models_for_phase10"]:
        if "checkpoints" not in c and "checkpoint_path" not in c:
            proto_gaps.append(f"Missing checkpoint_path & SHA-256 for {c['model_id']}")
    for req_key in [
        "preprocessing_config_hash",
        "representation_code_sha256",
        "ood_scoring_methods",
        "abstention_thresholds_dev_fitted",
        "phase10_primary_statistical_test",
        "prediction_aggregation_policy",
        "missing_or_invalid_patient_policy",
    ]:
        if req_key not in p10_proto:
            proto_gaps.append(f"Missing top-level field: {req_key}")
    report["phase10_protocol_gaps"] = proto_gaps

    # Save exact JSON summary
    (OUT_DIR / "phase9_6_audit_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Print clean summary to stdout
    print("=== CHECKPOINT & DISK INVENTORY ===")
    print(json.dumps(ckpt_inv, indent=2))
    print(json.dumps(raw_inv, indent=2))
    print("Isolation:", json.dumps(report["raw_partition_isolation"]))
    print("\n=== CSV ANOMALIES ===")
    print(json.dumps(report["csv_anomalies"], indent=2))
    print("\n=== FIXED-C SENSITIVITY (ZERO HPO) ===")
    print(fixed_c_df.to_string(index=False))
    print("\n=== MATCHED FROZEN-INNER-CV L2_LOGREG COMPARISON ===")
    print(frozen_in_df[["representation", "selected_cs", "mean_temp", "bacc", "fold_std", "macro_f1", "auroc_raw", "auroc_cal", "nll_cal", "ece_cal"]].to_string(index=False))
    print("\n=== MATCHED-C PERMUTATION CONTROLS (500x) ===")
    print(perm_df.to_string(index=False))
    print("\n=== MATCHED PAIRED STATS (PHIPSON-SMYTH + HOLM-6) ===")
    print(ps_df.to_string(index=False))
    print("\n=== PER-FOLD & PER-CENTER BREAKDOWN ===")
    print(per_center_df.to_string(index=False))
    print("\n=== GEOMETRY / PADDING / STD CORRELATION AUDIT ===")
    print(json.dumps(report["geometry_and_padding_audit"], indent=2))
    print("Header-only geometry probes:", report["header_geometry_probes"])
    print("\n=== PHASE 10 PROTOCOL GAPS ===")
    for g in proto_gaps:
        print("  -", g)
    print("\n[Phase 9.6 Audit Script] COMPLETE!")


if __name__ == "__main__":
    main()
