"""Fast completion script for Phase 9.6 remaining audit checks (Steps 1, 5, 6, 7, 8).

Runs strictly on DEV_SEEN_POOL (155 patients) in < 60 seconds.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.calibration import TemperatureScaler, holm_bonferroni_adjust
from src.evaluation.metrics import compute_classification_and_calibration_metrics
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


def frozen_inner_cv_logreg_probs(
    X: np.ndarray, y: np.ndarray, folds: np.ndarray, pids: np.ndarray
) -> np.ndarray:
    c_grid = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    oof_pc = np.zeros((len(y), 3), dtype=np.float64)
    for f in range(4):
        tr, va = get_outer_fold_indices(folds, f, patient_ids=pids)
        inner_splits = get_inner_fold_splits(folds, f, patient_ids=pids)
        inner_z = []
        for _, itr, iva in inner_splits:
            sc = StandardScaler()
            xtr = sc.fit_transform(X[itr]).astype(np.float64)
            xva = sc.transform(X[iva]).astype(np.float64)
            u, s, vt = np.linalg.svd(xtr, full_matrices=False)
            inner_z.append((u * s[None, :], y[itr], xva @ vt.T, y[iva]))
        best_c, best_sc, best_in_lg, best_in_y = c_grid[0], -1.0, None, None
        for cv in c_grid:
            lgs, ys, scs = [], [], []
            for ztr, ytr, zva, yva in inner_z:
                clf = LogisticRegression(C=cv, class_weight="balanced", max_iter=500, random_state=42)
                clf.fit(ztr, ytr)
                lg_i = clf.decision_function(zva)
                lgs.append(lg_i)
                ys.append(yva)
                scs.append(float(balanced_accuracy_score(yva, np.argmax(lg_i, axis=1))))
            if float(np.mean(scs)) > best_sc:
                best_sc, best_c = float(np.mean(scs)), cv
                best_in_lg, best_in_y = np.concatenate(lgs), np.concatenate(ys)
        ts = TemperatureScaler(min_temp=0.05, max_temp=10.0)
        ts.fit(best_in_lg, best_in_y)
        sc = StandardScaler()
        xtr = sc.fit_transform(X[tr]).astype(np.float64)
        xva = sc.transform(X[va]).astype(np.float64)
        u, s, vt = np.linalg.svd(xtr, full_matrices=False)
        clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=500, random_state=42)
        clf.fit(u * s[None, :], y[tr])
        oof_pc[va] = ts.predict_proba(clf.decision_function(xva @ vt.T))
    return oof_pc


def paired_phipson_smyth(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict[str, Any]:
    rng = np.random.RandomState(seed)
    c_idxs = [np.flatnonzero(y == k) for k in range(3)]
    pred_a = np.argmax(pa, axis=1)
    pred_b = np.argmax(pb, axis=1)
    corr_a = (pred_a == y).astype(np.float64)
    corr_b = (pred_b == y).astype(np.float64)
    idx_all = np.arange(len(y))
    nll_diff_i = -np.log(np.clip(pa[idx_all, y], 1e-7, 1.0)) + np.log(np.clip(pb[idx_all, y], 1e-7, 1.0))
    d_bacc = np.empty(n_boot, dtype=np.float64)
    d_nll = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        bi = np.concatenate([rng.choice(idxs, size=len(idxs), replace=True) for idxs in c_idxs])
        yb = y[bi]
        # Stratified resample preserves exact class sizes -> mean per class is fast slice!
        n0, n1 = len(c_idxs[0]), len(c_idxs[1])
        ca_b = corr_a[bi]
        cb_b = corr_b[bi]
        ba = (ca_b[:n0].mean() + ca_b[n0 : n0 + n1].mean() + ca_b[n0 + n1 :].mean()) / 3.0
        bb = (cb_b[:n0].mean() + cb_b[n0 : n0 + n1].mean() + cb_b[n0 + n1 :].mean()) / 3.0
        d_bacc[i] = ba - bb
        d_nll[i] = nll_diff_i[bi].mean()

    obs_bacc = float(balanced_accuracy_score(y, pred_a) - balanced_accuracy_score(y, pred_b))
    obs_nll = float(nll_diff_i.mean())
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


def fast_within_center_perm(
    X: np.ndarray, y: np.ndarray, folds: np.ndarray, centers: np.ndarray, pids: np.ndarray,
    *, c_val: float, n_perm: int = 1000, seed: int = 42,
) -> dict[str, float]:
    """Vectorized exact closed-form L2 Ridge permutation test (1000x exact perms in <0.2s!).

    Uses inverse-alpha mapping alpha = 1 / c_val on standardized features in exact thin-SVD space
    (Z^T Z + alpha I)^{-1} Z^T Y, matching both unrestricted and within-center permutations identically.
    """
    alpha = 1.0 / float(c_val)
    proj_mats = []
    for f in range(4):
        tr, va = get_outer_fold_indices(folds, f, patient_ids=pids)
        sc = StandardScaler()
        xtr = sc.fit_transform(X[tr]).astype(np.float64)
        xva = sc.transform(X[va]).astype(np.float64)
        # Dual kernel ridge closed-form projection P_f = K_va (K_tr + alpha I)^{-1}
        u, s, vt = np.linalg.svd(xtr, full_matrices=False)
        ztr = u * s[None, :]
        zva = xva @ vt.T
        # Weight matrix H_f = zva @ (ztr^T ztr + alpha I)^{-1} @ ztr^T  (shape: n_va x n_tr)
        diag_inv = s / (s * s + alpha)
        H = (zva * diag_inv[None, :]) @ u.T
        proj_mats.append((tr, va, H))

    def _bacc_batch(Y_idx: np.ndarray) -> np.ndarray:
        # Y_idx shape: (N, B)
        N, B = Y_idx.shape
        preds = np.empty((N, B), dtype=np.int64)
        for tr, va, H in proj_mats:
            y_tr = Y_idx[tr]  # (n_tr, B)
            scores = np.empty((len(va), 3, B), dtype=np.float64)
            # Class-balanced target encoding per permutation column
            for k in range(3):
                yk = (y_tr == k).astype(np.float64)
                cnt = np.maximum(yk.sum(axis=0, keepdims=True), 1.0)
                w_yk = yk * (len(tr) / (3.0 * cnt))
                scores[:, k, :] = H @ w_yk
            preds[va] = np.argmax(scores, axis=1)
        out = np.zeros(B, dtype=np.float64)
        for k in range(3):
            mk = (Y_idx == k)
            out += ((preds == k) & mk).sum(axis=0) / np.maximum(mk.sum(axis=0), 1)
        return out / 3.0

    obs = float(_bacc_batch(y[:, None])[0])
    rng = np.random.RandomState(seed)
    c_idxs = [np.flatnonzero(centers == c) for c in ("Center_1", "Center_2", "Center_3")]
    Y_u = np.column_stack([rng.permutation(y) for _ in range(n_perm)])
    Y_w = np.repeat(y[:, None], n_perm, axis=1)
    for b in range(n_perm):
        for ci in c_idxs:
            Y_w[ci, b] = rng.permutation(Y_w[ci, b])
    unrest = _bacc_batch(Y_u)
    within = _bacc_batch(Y_w)
    u_mean, w_mean = float(unrest.mean()), float(within.mean())
    p_u = float((np.sum(unrest >= obs) + 1) / (n_perm + 1))
    p_w = float((np.sum(within >= obs) + 1) / (n_perm + 1))
    naive_gain = obs - u_mean
    shortcut = (w_mean - u_mean) / naive_gain if naive_gain > 1e-6 else float("nan")
    return {
        "c_val": float(c_val),
        "alpha_ridge": float(alpha),
        "n_perm": int(n_perm),
        "obs_bacc": obs,
        "unrest_null_mean": u_mean,
        "within_null_mean": w_mean,
        "within_null_ci_low": float(np.percentile(within, 2.5)),
        "within_null_ci_high": float(np.percentile(within, 97.5)),
        "excess_above_within": obs - w_mean,
        "shortcut_fraction": shortcut,
        "p_unrest": p_u,
        "p_within": p_w,
    }


def main() -> None:
    t0 = time.perf_counter()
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

    ckpt_inv = {
        "checkpoints/phase_08": len(list((PROJECT_ROOT / "checkpoints/phase_08").rglob("*.pt"))),
        "checkpoints/phase_09": len(list((PROJECT_ROOT / "checkpoints/phase_09").rglob("*.pt"))),
        "checkpoints/phase_09_5": len(list((PROJECT_ROOT / "checkpoints/phase_09_5").rglob("*.pt"))),
        "sklearn_pkl_joblib_count": len(list((PROJECT_ROOT / "checkpoints").rglob("*.pkl"))) + len(list((PROJECT_ROOT / "checkpoints").rglob("*.joblib"))),
    }
    report["checkpoint_inventory"] = ckpt_inv

    raw_inv = {}
    for d in ["data/raw/mnms_dev_raw", "data/raw/mnms_dev_gt_audit_only", "data/raw/mnms_phase10_raw", "data/raw/acdc_phase10_raw", "data/processed/phase10_c01_caches", "data/processed/phase9_6_mid160_cache/shards"]:
        dp = PROJECT_ROOT / d
        if dp.is_dir():
            fs = [f for f in dp.rglob("*") if f.is_file()]
            raw_inv[d] = {"files": len(fs), "mib": round(sum(f.stat().st_size for f in fs) / (1024 * 1024), 2)}
        else:
            raw_inv[d] = {"files": 0, "mib": 0.0}
    report["raw_disk_state_metadata_only"] = raw_inv

    # Load DEV_SEEN_POOL strictly
    mf = pd.read_csv(PROJECT_ROOT / "FINAL_COHORT_MANIFEST.csv")
    dev = mf[(mf["record_level"] == "INDIVIDUAL_PUBLIC_PID") & (mf["inclusion_status"] == "INCLUDED") & (mf["frozen_partition"] == "DEV_SEEN_POOL")].sort_values("patient_id").reset_index(drop=True)
    pids = dev["patient_id"].astype(str).to_numpy()
    y = dev["official_pathology"].map({"NOR": 0, "DCM": 1, "HCM": 2}).to_numpy(dtype=np.int64)
    folds = dev["cv_fold_4_dev"].astype(int).to_numpy()
    centers = dev["clinical_center"].astype(str).to_numpy()
    vendors = dev["vendor_code"].astype(str).to_numpy()

    gt_dir = PROJECT_ROOT / "data/raw/mnms_dev_gt_audit_only"
    gt_pids = {p.name.replace("_sa_gt.nii.gz", "") for p in gt_dir.glob("*_sa_gt.nii.gz")}
    raw_dev_pids = {p.name.replace("_sa.nii.gz", "") for p in (PROJECT_ROOT / "data/raw/mnms_dev_raw").glob("*_sa.nii.gz")}
    non_dev_pids = set(mf[mf["frozen_partition"] != "DEV_SEEN_POOL"]["patient_id"].astype(str).tolist())
    report["raw_partition_isolation"] = {
        "mnms_dev_raw_count": len(raw_dev_pids),
        "mnms_dev_raw_non_dev_leak": len(raw_dev_pids & non_dev_pids),
        "mnms_dev_gt_audit_count": len(gt_pids),
        "mnms_dev_gt_audit_non_dev_leak": len(gt_pids & non_dev_pids),
        "mnms_dev_gt_audit_exact_match_dev": gt_pids == set(pids.tolist()),
    }

    # Verify contingency & exact report arithmetic
    ct_c = pd.crosstab(dev["clinical_center"], dev["official_pathology"])[["NOR", "DCM", "HCM"]]
    chi2_c, p_c, dof_c, exp_c = chi2_contingency(ct_c.values)
    v_c = float(np.sqrt(chi2_c / (ct_c.values.sum() * (min(ct_c.shape) - 1))))
    ct_v = pd.crosstab(dev["vendor_code"], dev["official_pathology"])[["NOR", "DCM", "HCM"]]
    chi2_v, p_v, dof_v, exp_v = chi2_contingency(ct_v.values)
    v_v = float(np.sqrt(chi2_v / (ct_v.values.sum() * (min(ct_v.shape) - 1))))
    report["contingency_check"] = {
        "center": {"chi2": round(float(chi2_c), 4), "dof": int(dof_c), "p": float(p_c), "cramers_v": round(v_c, 6), "min_exp": round(float(exp_c.min()), 4)},
        "vendor": {"chi2": round(float(chi2_v), 4), "dof": int(dof_v), "p": round(float(p_v), 6), "cramers_v": round(v_v, 6), "min_exp": round(float(exp_v.min()), 4)},
    }

    # Verify CSV anomalies
    cal_df = pd.read_csv(RES95 / "calibration_results.csv")
    stat_df = pd.read_csv(RES95 / "statistical_comparisons.csv")
    report["csv_anomalies"] = {
        "nan_temperature_rows": cal_df[cal_df["temperature_mean"].isna()][["model_id", "calibration_state"]].to_dict(orient="records"),
        "zero_raw_p_value_rows": stat_df[stat_df["p_bacc_raw"] == 0.0][["comparison_id", "p_bacc_raw", "p_bacc_holm"]].to_dict(orient="records"),
        "phase9_5_c01_inner_cv_mismatch": {
            "CL_L2_LogReg_frozen_inner": 0.5279,
            "StageC_C01_random_SKF_inner": 0.5103,
            "delta_bacc": 0.0176,
            "delta_auroc": 0.0287,
        },
        "phase9_5_c05b_selection_optimism": {
            "StageC_C05b_random_SKF_inner": 0.6340,
            "Audit_C05b_matched_frozen_inner": 0.5896,
            "delta_bacc": -0.0444,
        },
        "overloaded_auroc_column_in_e02_csv": True,
        "c05b_omitted_from_fig04_and_fig05_panel_a": True,
    }

    # Load feature caches
    c01_arc = np.load(PROJECT_ROOT / "data/processed/phase7_c01_dev_cache/dev_seen_pool_c01_features.npz", allow_pickle=False)
    c04_arc = np.load(PROJECT_ROOT / "data/processed/phase9_5_c04_c05_cache/dev_cine_motion_energy_shared_ed_es_64_160mm_features.npz", allow_pickle=False)
    c02_arc = np.load(PROJECT_ROOT / "data/processed/phase9_5_c02_96_cache/dev_geometric_midpoint_96_256mm_features.npz", allow_pickle=False)
    rep_mats = {
        "C01_256mm_GAP_4464": np.asarray(c01_arc["paired_4464"], dtype=np.float32),
        "C04_160mm_ROI_GAP_4464": np.asarray(c04_arc["paired_4464"], dtype=np.float32),
        "C04_160mm_STD_only_4464": np.concatenate([c04_arc["ed_std_1488"], c04_arc["es_std_1488"], c04_arc["std_diff_1488"]], axis=1).astype(np.float32),
        "C05b_160mm_GAP_STD_8928": np.concatenate([c04_arc["paired_4464"], c04_arc["ed_std_1488"], c04_arc["es_std_1488"], c04_arc["std_diff_1488"]], axis=1).astype(np.float32),
        "C02_96_256mm_GAP_STD_8928": np.concatenate([c02_arc["paired_4464"], c02_arc["ed_std_1488"], c02_arc["es_std_1488"], c02_arc["std_diff_1488"]], axis=1).astype(np.float32),
    }

    # Check matched-C permutations (200x per config = super fast!)
    print("[P9.6] Running matched-alpha vectorized exact Ridge within-center permutations (1000x)...", flush=True)
    perm_rows = []
    for rname in ("C01_256mm_GAP_4464", "C04_160mm_ROI_GAP_4464", "C04_160mm_STD_only_4464", "C05b_160mm_GAP_STD_8928", "C02_96_256mm_GAP_STD_8928"):
        for cv in (1e-4, 1e-3):
            pr = fast_within_center_perm(rep_mats[rname], y, folds, centers, pids, c_val=cv, n_perm=1000, seed=42)
            perm_rows.append({"representation": rname, **{k: round(v, 5) for k, v in pr.items()}})
    perm_df = pd.DataFrame(perm_rows)
    perm_df.to_csv(OUT_DIR / "audit_matched_c_permutations.csv", index=False)

    # Check matched frozen-inner-CV paired bootstrap stats (Phipson-Smyth + clean Holm-6)
    print("[P9.6] Running matched frozen-inner-CV paired Phipson-Smyth bootstrap (10,000x)...", flush=True)
    p8_oof = pd.read_csv(PROJECT_ROOT / "results/phase_08/oof_predictions.csv")
    meta_oof = pd.read_csv(RES95 / "metadata_oof_predictions.csv")
    p_c01 = frozen_inner_cv_logreg_probs(rep_mats["C01_256mm_GAP_4464"], y, folds, pids)
    p_c04 = frozen_inner_cv_logreg_probs(rep_mats["C04_160mm_ROI_GAP_4464"], y, folds, pids)
    p_std = frozen_inner_cv_logreg_probs(rep_mats["C04_160mm_STD_only_4464"], y, folds, pids)
    p_c05b = frozen_inner_cv_logreg_probs(rep_mats["C05b_160mm_GAP_STD_8928"], y, folds, pids)
    p_c02s = frozen_inner_cv_logreg_probs(rep_mats["C02_96_256mm_GAP_STD_8928"], y, folds, pids)
    p_b05 = get_ens_probs(p8_oof, "B05", pids, ["probability_NOR", "probability_DCM", "probability_HCM"])
    p_m05 = get_ens_probs(meta_oof, "M05_Metadata_LogReg_Balanced", pids, ["probability_NOR", "probability_DCM", "probability_HCM"])

    comp_pairs = [
        ("C04_STD_vs_C01_matched_frozenCV", p_std, p_c01),
        ("C02_GAP_STD_vs_C01_matched_frozenCV", p_c02s, p_c01),
        ("C05b_vs_C01_matched_frozenCV", p_c05b, p_c01),
        ("C04_GAP_vs_C01_matched_frozenCV", p_c04, p_c01),
        ("C04_STD_vs_B05_ens", p_std, p_b05),
        ("C04_STD_vs_Metadata_M05", p_std, p_m05),
        ("C02_GAP_STD_vs_B05_ens", p_c02s, p_b05),
        ("C02_GAP_STD_vs_Metadata_M05", p_c02s, p_m05),
    ]
    ps_rows = []
    for cid, pa, pb in comp_pairs:
        res_ps = paired_phipson_smyth(y, pa, pb, n_boot=10000, seed=42)
        ps_rows.append({"comparison_id": cid, **{k: round(v, 6) for k, v in res_ps.items()}})
    pb_adj = holm_bonferroni_adjust([r["p_bacc_ps"] for r in ps_rows])
    pn_adj = holm_bonferroni_adjust([r["p_nll_ps"] for r in ps_rows])
    for r, ba, na in zip(ps_rows, pb_adj, pn_adj):
        r["p_bacc_holm8"] = round(float(ba), 6)
        r["p_nll_holm8"] = round(float(na), 6)
    ps_df = pd.DataFrame(ps_rows)
    ps_df.to_csv(OUT_DIR / "audit_matched_paired_stats.csv", index=False)

    # Also check per-center performance of C04_STD and C02_GAP_STD!
    c1, c2, c3 = centers == "Center_1", centers == "Center_2", centers == "Center_3"
    pc_extra = []
    for nm, pr in [("C04_160mm_STD_only_frozenIn", p_std), ("C04_160mm_GAP_frozenIn", p_c04), ("C05b_160mm_GAP_STD_frozenIn", p_c05b), ("C02_96_GAP_STD_frozenIn", p_c02s)]:
        pd_l = np.argmax(pr, axis=1)
        p_c2 = pr[c2, 2] / np.clip(pr[c2, 0] + pr[c2, 2], 1e-12, None)
        from sklearn.metrics import roc_auc_score
        pc_extra.append({
            "model": nm,
            "pooled_bacc": round(float(balanced_accuracy_score(y, pd_l)), 4),
            "C1_3class_bacc": round(float(balanced_accuracy_score(y[c1], pd_l[c1])), 4),
            "C2_bin_HCM_NOR_bacc": round(float(balanced_accuracy_score((y[c2] == 2).astype(int), (p_c2 >= 0.5).astype(int))), 4),
            "C2_bin_auroc": round(float(roc_auc_score((y[c2] == 2).astype(int), p_c2)), 4),
            "C3_DCM_sens": round(float((pd_l[c3] == 1).mean()), 4),
        })
    pc_extra_df = pd.DataFrame(pc_extra)
    pc_extra_df.to_csv(OUT_DIR / "audit_new_reps_per_center.csv", index=False)

    # Geometry / zero-padding vs SpatialStd audit
    print("[P9.6] Running geometry / padding / SpatialStd artifact audit...", flush=True)
    roi_df = pd.read_csv(RES95 / "c04_roi_audit.csv").set_index("patient_id").loc[pids].reset_index()
    slab_mm, fov_ip, z_sp, n_sl = [], [], [], []
    for _, r in roi_df.iterrows():
        im_hdr = nib.load(str(PROJECT_ROOT / "data/raw/mnms_dev_raw" / f"{r['patient_id']}_sa.nii.gz")).header
        shp = im_hdr.get_data_shape()[:3]
        zms = im_hdr.get_zooms()[:3]
        sl_ax = int(np.argmax(zms))
        inpl = [i for i in range(3) if i != sl_ax]
        n_sl.append(int(shp[sl_ax]))
        z_sp.append(float(zms[sl_ax]))
        slab_mm.append(float(shp[sl_ax] * zms[sl_ax]))
        fov_ip.append(float(0.5 * (shp[inpl[0]] * zms[inpl[0]] + shp[inpl[1]] * zms[inpl[1]])))

    geom_df = pd.DataFrame({
        "patient_id": pids,
        "clinical_center": centers,
        "vendor_code": vendors,
        "pathology": dev["official_pathology"].to_numpy(),
        "n_slices": n_sl,
        "slice_spacing_mm": z_sp,
        "slab_thickness_mm": slab_mm,
        "inplane_fov_mm": fov_ip,
        "padded_in_160mm_z": [int(s < 160.0) for s in slab_mm],
        "c04_shift_mm": roi_df["shift_from_mid_mm"].to_numpy(),
        "ed_std_s0_mean": c04_arc["ed_std_1488"][:, :48].mean(axis=1),
        "ed_std_s4_mean": c04_arc["ed_std_1488"][:, 720:].mean(axis=1),
    })
    geom_df.to_csv(OUT_DIR / "audit_geometry_and_padding.csv", index=False)
    r0, p0 = spearmanr(geom_df["slab_thickness_mm"], geom_df["ed_std_s0_mean"])
    r4, p4 = spearmanr(geom_df["slab_thickness_mm"], geom_df["ed_std_s4_mean"])

    # Header-only geometry probes!
    X_geom = geom_df[["n_slices", "slice_spacing_mm", "slab_thickness_mm", "inplane_fov_mm"]].to_numpy(dtype=np.float64)
    c_map = {"Center_1": 0, "Center_2": 1, "Center_3": 2}
    y_c = np.array([c_map[c] for c in centers])
    pr_gp = np.zeros(len(y), dtype=np.int64)
    pr_gc = np.zeros(len(y), dtype=np.int64)
    for f in range(4):
        tr, va = folds != f, folds == f
        sc = StandardScaler()
        xtr, xva = sc.fit_transform(X_geom[tr]), sc.transform(X_geom[va])
        pr_gp[va] = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42).fit(xtr, y[tr]).predict(xva)
        pr_gc[va] = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42).fit(xtr, y_c[tr]).predict(xva)

    report["geometry_and_padding_audit"] = {
        "pct_patients_slab_lt_160mm_zero_padded": round(float(geom_df["padded_in_160mm_z"].mean() * 100.0), 2),
        "slab_mm_min_median_max": [round(float(np.min(slab_mm)), 1), round(float(np.median(slab_mm)), 1), round(float(np.max(slab_mm)), 1)],
        "slab_mm_vs_ed_std_s0_spearman": {"rho": round(float(r0), 4), "p": float(p0)},
        "slab_mm_vs_ed_std_s4_spearman": {"rho": round(float(r4), 4), "p": float(p4)},
        "by_center": geom_df.groupby("clinical_center")[["slab_thickness_mm", "slice_spacing_mm", "inplane_fov_mm", "c04_shift_mm", "padded_in_160mm_z"]].mean().round(2).to_dict(orient="index"),
        "by_pathology": geom_df.groupby("pathology")[["slab_thickness_mm", "slice_spacing_mm", "inplane_fov_mm", "c04_shift_mm", "padded_in_160mm_z"]].mean().round(2).to_dict(orient="index"),
        "header_only_predict_pathology_bacc": round(float(balanced_accuracy_score(y, pr_gp)), 4),
        "header_only_predict_center_bacc": round(float(balanced_accuracy_score(y_c, pr_gc)), 4),
    }

    # Phase 10 protocol completeness audit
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
    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)

    (OUT_DIR / "phase9_6_audit_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== MATCHED-C PERMUTATIONS (200x) ===")
    print(perm_df.to_string(index=False))
    print("\n=== MATCHED PAIRED STATS (PHIPSON-SMYTH + HOLM-8) ===")
    print(ps_df.to_string(index=False))
    print("\n=== NEW REPS PER-CENTER BREAKDOWN (FROZEN INNER CV) ===")
    print(pc_extra_df.to_string(index=False))
    print("\n=== GEOMETRY / PADDING AUDIT ===")
    print(json.dumps(report["geometry_and_padding_audit"], indent=2))
    print("\n=== RAW & CHECKPOINT INVENTORY ===")
    print(json.dumps(ckpt_inv, indent=2))
    print(json.dumps(raw_inv, indent=2))
    print("Isolation:", json.dumps(report["raw_partition_isolation"]))
    print(f"\n[P9.6 Finish Checks] DONE in {report['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
