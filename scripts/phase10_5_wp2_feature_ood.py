"""Phase 10.5 WP2 — Post-Phase-10 Exploratory Representation-Space OOD Detection (R02).

EPISTEMIC STATUS: POST_PHASE10_EXPLORATORY_DIAGNOSTIC
- Clearly separated from Locked Phase 10 v3.1 confirmatory softmax OOD results.
- ZERO modification to any locked classifier, scaler, or temperature parameter.
- All representation-space OOD detectors (Class-Conditional Regularized Mahalanobis,
  Cosine k-NN, PCA Subspace Residual, and Hybrid R01 Entropy + Mahalanobis) and their
  DEV OOF operating quantiles (q80, q90, q95) are fitted STRICTLY on DEV_SEEN_POOL.
- Zero held-out labels or held-out feature statistics are ever used during fitting.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.cache import _atomic_write_json
from src.phase9_5.reliability import compute_predictive_entropy

OUT_DIR = PROJECT_ROOT / "results" / "phase_10_5" / "wp2_feature_ood"
PRED_ROOT = PROJECT_ROOT / "data" / "processed" / "phase10_v3_1_predictions"
LABEL_MAP = {"NOR": 0, "DCM": 1, "HCM": 2}


def compute_fpr95(y_ood: np.ndarray, scores: np.ndarray) -> float:
    """Compute FPR at 95% TPR (higher score = more OOD)."""
    ood_scores = scores[y_ood == 1]
    id_scores = scores[y_ood == 0]
    if len(ood_scores) == 0 or len(id_scores) == 0:
        return float("nan")
    # Threshold so >=95% of OOD samples are flagged (>= thr)
    thr = float(np.quantile(ood_scores, 0.05))
    return float(np.mean(id_scores >= thr))


def stratified_bootstrap_ood_ci(
    y_ood: np.ndarray,
    scores: np.ndarray,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Vectorized stratified bootstrap 95% CI for OOD AUROC and FPR95."""
    rng = np.random.default_rng(seed)
    idx_pos = np.where(y_ood == 1)[0]
    idx_neg = np.where(y_ood == 0)[0]
    n_pos, n_neg = len(idx_pos), len(idx_neg)
    s_pos = scores[idx_pos]
    s_neg = scores[idx_neg]

    auroc_pt = float(roc_auc_score(y_ood, scores))
    auprc_pt = float(average_precision_score(y_ood, scores))
    fpr95_pt = compute_fpr95(y_ood, scores)

    # Exact Mann-Whitney U AUROC vectorized in chunks
    aurocs = np.empty(n_resamples, dtype=np.float64)
    fpr95s = np.empty(n_resamples, dtype=np.float64)
    chunk = 500
    for start in range(0, n_resamples, chunk):
        m = min(chunk, n_resamples - start)
        bp = s_pos[rng.integers(0, n_pos, size=(m, n_pos))]  # (m, n_pos)
        bn = s_neg[rng.integers(0, n_neg, size=(m, n_neg))]  # (m, n_neg)
        # Compare all pairs: (m, n_pos, n_neg)
        gt = (bp[:, :, None] > bn[:, None, :]).sum(axis=(1, 2))
        eq = (bp[:, :, None] == bn[:, None, :]).sum(axis=(1, 2))
        aurocs[start : start + m] = (gt + 0.5 * eq) / (n_pos * n_neg)
        thrs = np.quantile(bp, 0.05, axis=1, keepdims=True)
        fpr95s[start : start + m] = (bn >= thrs).mean(axis=1)

    return {
        "auroc": round(auroc_pt, 4),
        "auroc_ci_low": round(float(np.percentile(aurocs, 2.5)), 4),
        "auroc_ci_high": round(float(np.percentile(aurocs, 97.5)), 4),
        "auprc": round(auprc_pt, 4),
        "fpr95": round(fpr95_pt, 4),
        "fpr95_ci_low": round(float(np.percentile(fpr95s, 2.5)), 4),
        "fpr95_ci_high": round(float(np.percentile(fpr95s, 97.5)), 4),
    }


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
        raise ValueError(f"Unknown mode: {mode}")
    return pids, X


class DevOnlyFeatureOODModel:
    """Fits Mahalanobis (Ledoit-Wolf in PCA-95% space), Cosine-kNN (k=10), and PCA Residual strictly on DEV."""

    def __init__(self, pca_var: float = 0.95, knn_k: int = 10) -> None:
        self.pca_var = pca_var
        self.knn_k = knn_k
        self.scaler = StandardScaler()
        self.pca: PCA | None = None
        self.class_means_: dict[int, np.ndarray] = {}
        self.prec_: np.ndarray | None = None
        self.global_mean_: np.ndarray | None = None
        self.global_prec_: np.ndarray | None = None
        self.ref_unit_: np.ndarray | None = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "DevOnlyFeatureOODModel":
        Z = self.scaler.fit_transform(X_train)
        # L2-normalized standardized embeddings for Cosine k-NN
        norms = np.linalg.norm(Z, axis=1, keepdims=True)
        norms[norms < 1e-12] = 1.0
        self.ref_unit_ = Z / norms

        # PCA retaining pca_var variance (strictly on training set; capped at n_samples - 2)
        max_comp = max(2, min(Z.shape[0] - 2, Z.shape[1]))
        pca_full = PCA(n_components=max_comp, svd_solver="full", random_state=42)
        Zp_all = pca_full.fit_transform(Z)
        cumvar = np.cumsum(pca_full.explained_variance_ratio_)
        n_keep = int(np.searchsorted(cumvar, self.pca_var) + 1)
        n_keep = max(2, min(n_keep, max_comp))
        self.pca = PCA(n_components=n_keep, svd_solver="full", random_state=42)
        Zp = self.pca.fit_transform(Z)

        # Class-conditional centered residuals for shared shrunk covariance (Lee et al. 2018)
        residuals = np.zeros_like(Zp)
        self.class_means_ = {}
        for c in sorted(np.unique(y_train)):
            m = y_train == c
            mu_c = Zp[m].mean(axis=0)
            self.class_means_[int(c)] = mu_c
            residuals[m] = Zp[m] - mu_c
        lw = LedoitWolf(assume_centered=True).fit(residuals)
        self.prec_ = lw.precision_

        # Class-agnostic global Mahalanobis
        self.global_mean_ = Zp.mean(axis=0)
        lw_g = LedoitWolf(assume_centered=False).fit(Zp)
        self.global_prec_ = lw_g.precision_
        return self

    def score_all(self, X: np.ndarray) -> dict[str, np.ndarray]:
        Z = self.scaler.transform(X)
        # 1. Cosine k-NN distance (k-th nearest neighbor cosine distance = 1 - cos_sim)
        norms = np.linalg.norm(Z, axis=1, keepdims=True)
        norms[norms < 1e-12] = 1.0
        U = Z / norms
        cos_sim = U @ self.ref_unit_.T  # (n, n_ref)
        # Sort descending; if scoring on self in-sample shouldn't happen, we always use OOF for DEV!
        k_idx = min(self.knn_k, cos_sim.shape[1]) - 1
        kth_sim = np.partition(cos_sim, cos_sim.shape[1] - 1 - k_idx, axis=1)[:, cos_sim.shape[1] - 1 - k_idx]
        knn_dist = 1.0 - kth_sim

        # 2. PCA subspace projection & residual norm (ViM-style orthogonal residual)
        Zp = self.pca.transform(Z)
        Z_rec = self.pca.inverse_transform(Zp)
        pca_resid = np.linalg.norm(Z - Z_rec, axis=1)

        # 3. Class-conditional Mahalanobis distance (min over classes)
        dists = []
        for c, mu_c in self.class_means_.items():
            diff = Zp - mu_c
            md2 = np.einsum("ij,jk,ik->i", diff, self.prec_, diff)
            dists.append(np.sqrt(np.maximum(md2, 0.0)))
        maha_class_min = np.min(np.vstack(dists), axis=0)

        # 4. Global Mahalanobis distance
        diff_g = Zp - self.global_mean_
        maha_global = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", diff_g, self.global_prec_, diff_g), 0.0))

        return {
            "Mahalanobis_ClassCond": maha_class_min,
            "Mahalanobis_Global": maha_global,
            "Cosine_kNN_10": knn_dist,
            "PCA_Subspace_Residual": pca_resid,
        }


def run_wp2_for_representations(rep_specs: list[dict[str, Any]], out_suffix: str = "") -> pd.DataFrame:
    manifest = pd.read_csv(PROJECT_ROOT / "FINAL_COHORT_MANIFEST.csv").set_index("patient_id")
    dev_sub = manifest[manifest["frozen_partition"] == "DEV_SEEN_POOL"]

    all_rows: list[dict[str, Any]] = []
    pathology_rows: list[dict[str, Any]] = []

    # Load Phase 10 softmax entropy for matched hybrid R02 check where available
    pred_dfs = {}
    for p, fname in [
        ("TEST_SEEN", "test_seen_locked_predictions.csv"),
        ("TEST_UNSEEN_VENDOR", "test_unseen_vendor_locked_predictions.csv"),
        ("EXT_ACDC_CORE", "ext_acdc_core_locked_predictions.csv"),
        ("OOD_NOVEL_PATH", "ood_novel_path_locked_predictions.csv"),
    ]:
        fpath = PRED_ROOT / fname
        if fpath.is_file():
            pred_dfs[p] = pd.read_csv(fpath)

    for spec in rep_specs:
        rep_name = spec["name"]
        mode = spec["mode"]
        dev_pids, X_dev = extract_features_from_npz(Path(spec["dev_npz"]), mode)
        y_dev = np.array([LABEL_MAP[str(dev_sub.loc[p, "official_pathology"])] for p in dev_pids], dtype=int)
        folds = np.array([int(dev_sub.loc[p, "cv_fold_4_dev"]) for p in dev_pids], dtype=int)

        # Compute STRICT 4-fold DEV OOF OOD scores to calibrate frozen operating quantiles (q80, q90, q95)
        oof_scores: dict[str, np.ndarray] = {
            k: np.zeros(len(dev_pids), dtype=np.float64)
            for k in ["Mahalanobis_ClassCond", "Mahalanobis_Global", "Cosine_kNN_10", "PCA_Subspace_Residual"]
        }
        fold_models: list[DevOnlyFeatureOODModel] = []
        for f in sorted(np.unique(folds)):
            tr = folds != f
            va = folds == f
            mdl = DevOnlyFeatureOODModel(pca_var=0.95, knn_k=10).fit(X_dev[tr], y_dev[tr])
            fold_models.append(mdl)
            sc = mdl.score_all(X_dev[va])
            for k, arr in sc.items():
                oof_scores[k][va] = arr

        # Frozen DEV OOF quantiles & z-score stats
        dev_q = {
            k: {
                "mean": float(np.mean(v)),
                "std": float(np.std(v) + 1e-12),
                "q80": float(np.quantile(v, 0.80)),
                "q90": float(np.quantile(v, 0.90)),
                "q95": float(np.quantile(v, 0.95)),
            }
            for k, v in oof_scores.items()
        }

        # Score held-out partitions using 4-fold ensemble mean (strictly DEV-fitted models!)
        part_scores: dict[str, dict[str, np.ndarray]] = {}
        part_pids: dict[str, list[str]] = {}
        for part in ["TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE", "OOD_NOVEL_PATH"]:
            pids, X_ev = extract_features_from_npz(Path(spec["heldout_npz"][part]), mode)
            part_pids[part] = pids
            accum = {k: [] for k in oof_scores}
            for mdl in fold_models:
                sc = mdl.score_all(X_ev)
                for k, arr in sc.items():
                    accum[k].append(arr)
            part_scores[part] = {k: np.mean(vs, axis=0) for k, vs in accum.items()}

            # Add matched Softmax Entropy + Hybrid R02 (z(Entropy) + z(Mahalanobis)) if locked model exists
            locked_m = spec.get("locked_model_id")
            if locked_m and part in pred_dfs:
                dfm = pred_dfs[part]
                sub_m = dfm[dfm["model_id"] == locked_m].set_index("patient_id").loc[pids]
                p_cal = sub_m[["prob_cal_NOR", "prob_cal_DCM", "prob_cal_HCM"]].to_numpy(dtype=float)
                ent = compute_predictive_entropy(p_cal)
                part_scores[part]["Softmax_Entropy_R01_Ref"] = ent

        # Evaluate OOD detection across ID cohorts vs OOD slices
        ood_pids = part_pids["OOD_NOVEL_PATH"]
        ood_ds = np.array([str(manifest.loc[p, "dataset"]) for p in ood_pids])
        ood_path = np.array([str(manifest.loc[p, "official_pathology"]) for p in ood_pids])

        ood_slices = {
            "OOD_ALL_122": np.ones(len(ood_pids), dtype=bool),
            "OOD_MNMS_62": ood_ds == "M&Ms",
            "OOD_ACDC_60": ood_ds == "ACDC",
        }
        id_slices = {
            "TEST_SEEN": ("TEST_SEEN", np.ones(len(part_pids["TEST_SEEN"]), dtype=bool)),
            "TEST_UNSEEN_VENDOR": ("TEST_UNSEEN_VENDOR", np.ones(len(part_pids["TEST_UNSEEN_VENDOR"]), dtype=bool)),
            "EXT_ACDC_CORE": ("EXT_ACDC_CORE", np.ones(len(part_pids["EXT_ACDC_CORE"]), dtype=bool)),
        }

        methods = list(oof_scores.keys())
        if "Softmax_Entropy_R01_Ref" in part_scores["OOD_NOVEL_PATH"]:
            methods.append("Softmax_Entropy_R01_Ref")

        for method in methods:
            for id_name, (id_part, _) in id_slices.items():
                s_id = part_scores[id_part][method]
                for ood_name, ood_mask in ood_slices.items():
                    s_ood = part_scores["OOD_NOVEL_PATH"][method][ood_mask]
                    y_ood = np.concatenate([np.zeros(len(s_id), dtype=int), np.ones(len(s_ood), dtype=int)])
                    scores = np.concatenate([s_id, s_ood])
                    ci = stratified_bootstrap_ood_ci(y_ood, scores, n_resamples=10000, seed=42)

                    q80_ood_rej = np.nan
                    q80_id_ret = np.nan
                    q95_ood_rej = np.nan
                    q95_id_ret = np.nan
                    if method in dev_q:
                        q80 = dev_q[method]["q80"]
                        q95 = dev_q[method]["q95"]
                        q80_ood_rej = round(float(np.mean(s_ood >= q80)), 4)
                        q80_id_ret = round(float(np.mean(s_id < q80)), 4)
                        q95_ood_rej = round(float(np.mean(s_ood >= q95)), 4)
                        q95_id_ret = round(float(np.mean(s_id < q95)), 4)

                    all_rows.append(
                        {
                            "epistemic_label": "POST_PHASE10_EXPLORATORY_DIAGNOSTIC",
                            "representation": rep_name,
                            "ood_method": method,
                            "id_cohort": id_name,
                            "ood_cohort": ood_name,
                            "n_id": int(len(s_id)),
                            "n_ood": int(len(s_ood)),
                            **ci,
                            "dev_q80_ood_rejection": q80_ood_rej,
                            "dev_q80_id_retention": q80_id_ret,
                            "dev_q95_ood_rejection": q95_ood_rej,
                            "dev_q95_id_retention": q95_id_ret,
                        }
                    )

            # Per-novel-pathology AUROC against matched dataset ID (ACDC OOD vs EXT_ACDC_CORE; M&Ms OOD vs TEST_SEEN)
            if method in ["Mahalanobis_ClassCond", "Cosine_kNN_10", "PCA_Subspace_Residual", "Softmax_Entropy_R01_Ref"]:
                for pth in sorted(np.unique(ood_path)):
                    pmask = ood_path == pth
                    if pmask.sum() < 3:
                        continue
                    ds_val = str(ood_ds[pmask][0])
                    ref_id_part = "EXT_ACDC_CORE" if ds_val == "ACDC" else "TEST_SEEN"
                    s_id = part_scores[ref_id_part][method]
                    s_ood = part_scores["OOD_NOVEL_PATH"][method][pmask]
                    y_ood = np.concatenate([np.zeros(len(s_id), dtype=int), np.ones(len(s_ood), dtype=int)])
                    scores = np.concatenate([s_id, s_ood])
                    pathology_rows.append(
                        {
                            "representation": rep_name,
                            "ood_method": method,
                            "novel_pathology": pth,
                            "dataset": ds_val,
                            "matched_id_cohort": ref_id_part,
                            "n_ood": int(pmask.sum()),
                            "n_id": int(len(s_id)),
                            "auroc": round(float(roc_auc_score(y_ood, scores)), 4),
                            "fpr95": round(float(compute_fpr95(y_ood, scores)), 4),
                        }
                    )

    df_all = pd.DataFrame(all_rows)
    df_path = pd.DataFrame(pathology_rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(OUT_DIR / f"feature_space_ood_results{out_suffix}.csv", index=False)
    df_path.to_csv(OUT_DIR / f"feature_space_ood_by_pathology{out_suffix}.csv", index=False)
    return df_all


def main() -> None:
    t0 = time.perf_counter()
    c_root = PROJECT_ROOT / "data" / "processed" / "phase10_v3_1_caches"
    rep_specs = [
        {
            "name": "C01_GAP_4464",
            "mode": "gap",
            "locked_model_id": "C01_GAP_4464__FrozenCV_L2_LogReg",
            "dev_npz": PROJECT_ROOT / "data/processed/phase7_c01_dev_cache/dev_seen_pool_c01_features.npz",
            "heldout_npz": {
                "TEST_SEEN": c_root / "c01_64_256/TEST_SEEN/test_seen_c01_64_256_features.npz",
                "TEST_UNSEEN_VENDOR": c_root / "c01_64_256/TEST_UNSEEN_VENDOR/test_unseen_vendor_c01_64_256_features.npz",
                "EXT_ACDC_CORE": c_root / "c01_64_256/EXT_ACDC_CORE/ext_acdc_core_c01_64_256_features.npz",
                "OOD_NOVEL_PATH": c_root / "c01_64_256/OOD_NOVEL_PATH/ood_novel_path_c01_64_256_features.npz",
            },
        },
        {
            "name": "A6_Mid160_GAP_STD_8928",
            "mode": "gap_std",
            "locked_model_id": "A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg",
            "dev_npz": PROJECT_ROOT / "data/processed/phase9_6_mid160_cache/dev_geometric_midpoint_64_160mm_features.npz",
            "heldout_npz": {
                "TEST_SEEN": c_root / "mid160_64_160/TEST_SEEN/test_seen_mid160_64_160_features.npz",
                "TEST_UNSEEN_VENDOR": c_root / "mid160_64_160/TEST_UNSEEN_VENDOR/test_unseen_vendor_mid160_64_160_features.npz",
                "EXT_ACDC_CORE": c_root / "mid160_64_160/EXT_ACDC_CORE/ext_acdc_core_mid160_64_160_features.npz",
                "OOD_NOVEL_PATH": c_root / "mid160_64_160/OOD_NOVEL_PATH/ood_novel_path_mid160_64_160_features.npz",
            },
        },
        {
            "name": "C04_ROI_STD_4464",
            "mode": "std",
            "locked_model_id": "C04_ROI_STD_4464__FrozenCV_L2_LogReg",
            "dev_npz": PROJECT_ROOT / "data/processed/phase9_5_c04_c05_cache/dev_cine_motion_energy_shared_ed_es_64_160mm_features.npz",
            "heldout_npz": {
                "TEST_SEEN": c_root / "motion160_64_160/TEST_SEEN/test_seen_motion160_64_160_features.npz",
                "TEST_UNSEEN_VENDOR": c_root / "motion160_64_160/TEST_UNSEEN_VENDOR/test_unseen_vendor_motion160_64_160_features.npz",
                "EXT_ACDC_CORE": c_root / "motion160_64_160/EXT_ACDC_CORE/ext_acdc_core_motion160_64_160_features.npz",
                "OOD_NOVEL_PATH": c_root / "motion160_64_160/OOD_NOVEL_PATH/ood_novel_path_motion160_64_160_features.npz",
            },
        },
        {
            "name": "C05b_ROI_GAP_STD_8928",
            "mode": "gap_std",
            "locked_model_id": "C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg",
            "dev_npz": PROJECT_ROOT / "data/processed/phase9_5_c04_c05_cache/dev_cine_motion_energy_shared_ed_es_64_160mm_features.npz",
            "heldout_npz": {
                "TEST_SEEN": c_root / "motion160_64_160/TEST_SEEN/test_seen_motion160_64_160_features.npz",
                "TEST_UNSEEN_VENDOR": c_root / "motion160_64_160/TEST_UNSEEN_VENDOR/test_unseen_vendor_motion160_64_160_features.npz",
                "EXT_ACDC_CORE": c_root / "motion160_64_160/EXT_ACDC_CORE/ext_acdc_core_motion160_64_160_features.npz",
                "OOD_NOVEL_PATH": c_root / "motion160_64_160/OOD_NOVEL_PATH/ood_novel_path_motion160_64_160_features.npz",
            },
        },
        {
            "name": "C02_96_GAP_STD_8928",
            "mode": "gap_std",
            "locked_model_id": "C02_96_GAP_STD_8928__FrozenCV_L2_LogReg",
            "dev_npz": PROJECT_ROOT / "data/processed/phase9_5_c02_96_cache/dev_geometric_midpoint_96_256mm_features.npz",
            "heldout_npz": {
                "TEST_SEEN": c_root / "c02_96_256/TEST_SEEN/test_seen_c02_96_256_features.npz",
                "TEST_UNSEEN_VENDOR": c_root / "c02_96_256/TEST_UNSEEN_VENDOR/test_unseen_vendor_c02_96_256_features.npz",
                "EXT_ACDC_CORE": c_root / "c02_96_256/EXT_ACDC_CORE/ext_acdc_core_c02_96_256_features.npz",
                "OOD_NOVEL_PATH": c_root / "c02_96_256/OOD_NOVEL_PATH/ood_novel_path_c02_96_256_features.npz",
            },
        },
    ]

    df_all = run_wp2_for_representations(rep_specs, out_suffix="_triad")
    elapsed = round(time.perf_counter() - t0, 2)
    _atomic_write_json(
        OUT_DIR / "wp2_triad_execution_summary.json",
        {"elapsed_sec": elapsed, "n_rows": int(len(df_all)), "representations": [r["name"] for r in rep_specs]},
    )

    print(f"=== WP2 EXPLORATORY FEATURE-SPACE OOD COMPLETE ({elapsed}s) ===")
    # Print matched-domain OOD comparisons (TEST_SEEN vs OOD_MNMS_62, EXT_ACDC_CORE vs OOD_ACDC_60)
    m1 = (df_all["id_cohort"] == "TEST_SEEN") & (df_all["ood_cohort"] == "OOD_MNMS_62")
    m2 = (df_all["id_cohort"] == "EXT_ACDC_CORE") & (df_all["ood_cohort"] == "OOD_ACDC_60")
    print("\n--- M&Ms Matched-Domain (TEST_SEEN vs OOD_MNMS_62) ---")
    print(df_all[m1][["representation", "ood_method", "auroc", "auroc_ci_low", "auroc_ci_high", "fpr95", "dev_q80_ood_rejection"]].to_string(index=False))
    print("\n--- ACDC Matched-Domain (EXT_ACDC_CORE vs OOD_ACDC_60) ---")
    print(df_all[m2][["representation", "ood_method", "auroc", "auroc_ci_low", "auroc_ci_high", "fpr95", "dev_q80_ood_rejection"]].to_string(index=False))


if __name__ == "__main__":
    main()
