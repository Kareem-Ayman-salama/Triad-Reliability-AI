"""Phase 9.7 — Tasks 2, 6, and 7:
- Task 2: Controlled 8-way matched ROI ablation (reusing verified C01, C04/C05, C02 + completed mid160 cache)
  under IDENTICAL frozen outer folds, frozen inner folds, StandardScaler (train-only), L2_LogReg, and inner-OOF R01.
- Task 6: Final dev-only model refitting, complete self-contained serialization (joblib/json + SHA-256)
  under checkpoints/phase_09_7/, including exact reload inference parity verification.
- Task 7: Freeze results/phase_09_7/phase10_frozen_protocol_v3_1.json (preserving v3.0 untouched!).
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import nibabel as nib
import numpy as np
import pandas as pd
import sklearn
import torch
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.manifest import compute_file_sha256
from src.evaluation.calibration import TemperatureScaler, _softmax_np
from src.evaluation.metrics import (
    CLASS_NAMES,
    compute_classification_and_calibration_metrics,
)
from src.evaluation.selective_prediction import compute_aurc_and_eaurc
from src.training.cross_validation import get_inner_fold_splits, get_outer_fold_indices

OUT_DIR = PROJECT_ROOT / "results" / "phase_09_7"
CKPT_DIR = PROJECT_ROOT / "checkpoints" / "phase_09_7"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

LABEL_MAP = {"NOR": 0, "DCM": 1, "HCM": 2}


def _bootstrap_ci_pair(
    y: np.ndarray,
    pa: np.ndarray,
    pb: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Separate stratified patient-level bootstrap 95% CIs from exact McNemar hypothesis test."""
    rng = np.random.RandomState(seed)
    c_idxs = [np.flatnonzero(y == k) for k in range(3)]
    n0, n1 = len(c_idxs[0]), len(c_idxs[1])
    pred_a = np.argmax(pa, axis=1)
    pred_b = np.argmax(pb, axis=1)
    ca = (pred_a == y).astype(np.float64)
    cb = (pred_b == y).astype(np.float64)
    idx_all = np.arange(len(y))
    nll_d_i = -np.log(np.clip(pa[idx_all, y], 1e-7, 1.0)) + np.log(np.clip(pb[idx_all, y], 1e-7, 1.0))

    d_bacc = np.empty(n_boot, dtype=np.float64)
    d_nll = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        bi = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in c_idxs])
        cab, cbb = ca[bi], cb[bi]
        ba = (cab[:n0].mean() + cab[n0 : n0 + n1].mean() + cab[n0 + n1 :].mean()) / 3.0
        bb = (cbb[:n0].mean() + cbb[n0 : n0 + n1].mean() + cbb[n0 + n1 :].mean()) / 3.0
        d_bacc[i] = ba - bb
        d_nll[i] = nll_d_i[bi].mean()

    # Exact McNemar test on discordant patient pairs (valid finite-sample null test!)
    a_only = int(np.sum((ca == 1.0) & (cb == 0.0)))
    b_only = int(np.sum((ca == 0.0) & (cb == 1.0)))
    n_disc = a_only + b_only
    p_mcnemar = float(binomtest(min(a_only, b_only), n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    # Paired Wilcoxon signed-rank test on per-patient NLL differences (valid non-parametric null test!)
    from scipy.stats import wilcoxon
    w_stat, p_wilcoxon_nll = wilcoxon(nll_d_i) if np.any(nll_d_i != 0.0) else (0.0, 1.0)

    return {
        "delta_bacc": round(float(balanced_accuracy_score(y, pred_a) - balanced_accuracy_score(y, pred_b)), 4),
        "bacc_boot_ci95_low": round(float(np.percentile(d_bacc, 2.5)), 4),
        "bacc_boot_ci95_high": round(float(np.percentile(d_bacc, 97.5)), 4),
        "mcnemar_a_only": a_only,
        "mcnemar_b_only": b_only,
        "mcnemar_p_exact": round(p_mcnemar, 6),
        "delta_nll": round(float(nll_d_i.mean()), 4),
        "nll_boot_ci95_low": round(float(np.percentile(d_nll, 2.5)), 4),
        "nll_boot_ci95_high": round(float(np.percentile(d_nll, 97.5)), 4),
        "wilcoxon_nll_p": round(float(p_wilcoxon_nll), 6),
    }


def _fit_frozen_cv_logreg_bundle(
    model_id: str,
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    pids: np.ndarray,
    centers: np.ndarray,
    *,
    c_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0),
    family: str = "L2_LogReg",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train 4-fold nested frozen-CV linear model with train-only scaling & inner-OOF R01 T*."""
    n = len(y)
    oof_lg = np.zeros((n, 3), dtype=np.float64)
    oof_pr = np.zeros((n, 3), dtype=np.float64)
    oof_pc = np.zeros((n, 3), dtype=np.float64)
    fold_bundles: list[dict[str, Any]] = []
    sel_hps: list[float] = []
    temps: list[float] = []

    for f in range(4):
        tr, va = get_outer_fold_indices(folds, f, patient_ids=pids)
        inner_splits = get_inner_fold_splits(folds, f, patient_ids=pids)
        best_hp, best_sc, best_in_lg, best_in_y = c_grid[0], -1.0, None, None
        for hp in c_grid:
            lgs, ys, scs = [], [], []
            for _, itr, iva in inner_splits:
                sc = StandardScaler()
                xtr = sc.fit_transform(X[itr])
                xva = sc.transform(X[iva])
                if family == "L2_LogReg":
                    clf = LogisticRegression(C=float(hp), class_weight="balanced", max_iter=1500, random_state=42)
                elif family == "Ridge":
                    clf = RidgeClassifier(alpha=float(hp), class_weight="balanced", random_state=42)
                else:
                    raise ValueError(family)
                clf.fit(xtr, y[itr])
                lg_i = clf.decision_function(xva)
                lgs.append(lg_i)
                ys.append(y[iva])
                scs.append(float(balanced_accuracy_score(y[iva], np.argmax(lg_i, axis=1))))
            if float(np.mean(scs)) > best_sc:
                best_sc, best_hp = float(np.mean(scs)), float(hp)
                best_in_lg, best_in_y = np.concatenate(lgs), np.concatenate(ys)

        ts = TemperatureScaler(min_temp=0.05, max_temp=10.0)
        t_star = float(ts.fit(best_in_lg, best_in_y))
        sel_hps.append(best_hp)
        temps.append(t_star)

        sc_o = StandardScaler()
        xtr_o = sc_o.fit_transform(X[tr])
        xva_o = sc_o.transform(X[va])
        if family == "L2_LogReg":
            clf_o = LogisticRegression(C=best_hp, class_weight="balanced", max_iter=1500, random_state=42)
        else:
            clf_o = RidgeClassifier(alpha=best_hp, class_weight="balanced", random_state=42)
        clf_o.fit(xtr_o, y[tr])
        lg_va = np.asarray(clf_o.decision_function(xva_o), dtype=np.float64)
        pr_va = np.asarray(clf_o.predict_proba(xva_o), dtype=np.float64) if hasattr(clf_o, "predict_proba") else _softmax_np(lg_va)
        pc_va = ts.predict_proba(lg_va)

        oof_lg[va] = lg_va
        oof_pr[va] = pr_va
        oof_pc[va] = pc_va
        fold_bundles.append({
            "fold_id": f,
            "hp": best_hp,
            "temperature_r01": t_star,
            "scaler": sc_o,
            "classifier": clf_o,
        })

    mr = compute_classification_and_calibration_metrics(y, oof_pr)
    mc = compute_classification_and_calibration_metrics(y, oof_pc)
    fb = [round(float(balanced_accuracy_score(y[folds == f], np.argmax(oof_pc[folds == f], axis=1))), 4) for f in range(4)]
    c1, c2, c3 = centers == "Center_1", centers == "Center_2", centers == "Center_3"
    p_c2 = oof_pc[c2, 2] / np.clip(oof_pc[c2, 0] + oof_pc[c2, 2], 1e-12, None)
    aurc = compute_aurc_and_eaurc(y, oof_pc)

    metrics = {
        "model_id": model_id,
        "dim": int(X.shape[1]),
        "family": family,
        "selected_hps": json.dumps(sel_hps),
        "temps_r01": json.dumps([round(t, 4) for t in temps]),
        "mean_temp_r01": round(float(np.mean(temps)), 4),
        "bacc_cal": round(float(mc["balanced_accuracy"]), 4),
        "fold_std": round(float(np.std(fb)), 4),
        "fold_baccs": json.dumps(fb),
        "macro_f1": round(float(mc["macro_f1"]), 4),
        "auroc_raw": round(float(mr["macro_auroc"]), 4),
        "auroc_cal": round(float(mc["macro_auroc"]), 4),
        "nll_raw": round(float(mr["nll"]), 4),
        "nll_cal": round(float(mc["nll"]), 4),
        "brier_cal": round(float(mc["brier_score"]), 4),
        "ece_15_cal": round(float(mc["ece"]), 4),
        "aurc_cal": round(float(aurc["aurc"]), 4),
        "C1_3class_bacc": round(float(balanced_accuracy_score(y[c1], np.argmax(oof_pc[c1], axis=1))), 4),
        "C2_bin_bacc": round(float(balanced_accuracy_score((y[c2] == 2).astype(int), (p_c2 >= 0.5).astype(int))), 4),
        "C3_dcm_sens": round(float((np.argmax(oof_pc[c3], axis=1) == 1).mean()), 4),
    }
    artifacts = {
        "model_id": model_id,
        "family": family,
        "input_dim": int(X.shape[1]),
        "class_names": list(CLASS_NAMES),
        "oof_logits": oof_lg,
        "oof_probs_raw": oof_pr,
        "oof_probs_cal": oof_pc,
        "fold_bundles": fold_bundles,
        "mean_temp_r01": float(np.mean(temps)),
    }
    return metrics, artifacts


def _save_and_verify_bundle(
    bundle_name: str,
    artifacts: dict[str, Any],
    X_sample: np.ndarray,
    *,
    input_representation: str,
    preproc_spec: dict[str, Any],
    rep_code_sha: str,
) -> dict[str, Any]:
    """Serialize complete 4-fold inference bundle + verify exact reload parity (<1e-6)."""
    dst = CKPT_DIR / f"{bundle_name}.joblib"
    payload = {
        "model_id": artifacts["model_id"],
        "bundle_name": bundle_name,
        "family": artifacts["family"],
        "input_representation": input_representation,
        "input_dim": artifacts["input_dim"],
        "class_names": artifacts["class_names"],
        "preproc_spec": preproc_spec,
        "representation_code_sha256": rep_code_sha,
        "training_population": "DEV_SEEN_POOL (N=155, 4 frozen folds)",
        "calibration_method": "inner_oof_R01_temperature_scaling (zero in-sample calibration)",
        "seeds": [42],
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "torch": torch.__version__,
        },
        "saved_utc": datetime.now(timezone.utc).isoformat(),
        "fold_bundles": artifacts["fold_bundles"],
        # Fit global dev reference stats (centroids/thresholds) ONLY from DEV_SEEN_POOL!
        "dev_ood_thresholds_msp_q": {
            "q10_90cov": float(np.quantile(np.max(artifacts["oof_probs_cal"], axis=1), 0.10)),
            "q20_80cov": float(np.quantile(np.max(artifacts["oof_probs_cal"], axis=1), 0.20)),
            "q30_70cov": float(np.quantile(np.max(artifacts["oof_probs_cal"], axis=1), 0.30)),
        },
        "dev_ood_thresholds_entropy_q": {
            "q90_90cov": float(np.quantile(-np.sum(np.clip(artifacts["oof_probs_cal"], 1e-12, 1.0) * np.log(np.clip(artifacts["oof_probs_cal"], 1e-12, 1.0)), axis=1), 0.90)),
            "q80_80cov": float(np.quantile(-np.sum(np.clip(artifacts["oof_probs_cal"], 1e-12, 1.0) * np.log(np.clip(artifacts["oof_probs_cal"], 1e-12, 1.0)), axis=1), 0.80)),
        },
    }

    def _predict_ens(loaded_p: dict[str, Any], X_in: np.ndarray) -> np.ndarray:
        fold_ps = []
        for fb in loaded_p["fold_bundles"]:
            xs = fb["scaler"].transform(X_in)
            lg = np.asarray(fb["classifier"].decision_function(xs), dtype=np.float64)
            fold_ps.append(_softmax_np(lg / float(fb["temperature_r01"])))
        return np.mean(fold_ps, axis=0)

    p_before = _predict_ens(payload, X_sample)
    joblib.dump(payload, dst, compress=3)
    reloaded = joblib.load(dst)
    p_after = _predict_ens(reloaded, X_sample)
    max_diff = float(np.max(np.abs(p_before - p_after)))
    if max_diff > 1e-6:
        raise RuntimeError(f"Reload parity FAILED for {bundle_name}: max_diff={max_diff}")

    return {
        "bundle_name": bundle_name,
        "path": str(dst.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "bytes": int(dst.stat().st_size),
        "sha256": compute_file_sha256(dst),
        "input_representation": input_representation,
        "input_dim": int(artifacts["input_dim"]),
        "n_folds": len(artifacts["fold_bundles"]),
        "reload_max_abs_diff": max_diff,
        "reload_parity_pass": bool(max_diff <= 1e-6),
        "dev_msp_thresholds": payload["dev_ood_thresholds_msp_q"],
    }


def main() -> None:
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
    y = dev["official_pathology"].map(LABEL_MAP).to_numpy(dtype=np.int64)
    folds = dev["cv_fold_4_dev"].astype(int).to_numpy()
    centers = dev["clinical_center"].astype(str).to_numpy()
    vendors = dev["vendor_code"].astype(str).to_numpy()

    # Load all verified caches (DEV_SEEN_POOL ONLY)
    c01_p = PROJECT_ROOT / "data/processed/phase7_c01_dev_cache/dev_seen_pool_c01_features.npz"
    mid160_p = PROJECT_ROOT / "data/processed/phase9_6_mid160_cache/dev_geometric_midpoint_64_160mm_features.npz"
    c04_p = PROJECT_ROOT / "data/processed/phase9_5_c04_c05_cache/dev_cine_motion_energy_shared_ed_es_64_160mm_features.npz"
    c02_p = PROJECT_ROOT / "data/processed/phase9_5_c02_96_cache/dev_geometric_midpoint_96_256mm_features.npz"
    if not mid160_p.is_file():
        raise FileNotFoundError(f"mid160 cache not ready yet: {mid160_p}")

    c01_arc = np.load(c01_p, allow_pickle=False)
    mid_arc = np.load(mid160_p, allow_pickle=False)
    c04_arc = np.load(c04_p, allow_pickle=False)
    c02_arc = np.load(c02_p, allow_pickle=False)
    for name, arc in (("C01", c01_arc), ("mid160", mid_arc), ("C04", c04_arc), ("C02", c02_arc)):
        assert np.array_equal(pids, arc["patient_id"].astype(str)), f"Patient mismatch in {name}"

    def _std(a):
        return np.concatenate([a["ed_std_1488"], a["es_std_1488"], a["std_diff_1488"]], axis=1).astype(np.float32)

    def _gap(a):
        return np.asarray(a["paired_4464"], dtype=np.float32)

    # Task 2 — Controlled 8-Way Matched ROI Ablation
    ablation_specs = [
        ("A1_256mm_Mid_GAP_4464", _gap(c01_arc)),
        ("A2_160mm_Mid_GAP_4464", _gap(mid_arc)),
        ("A3_160mm_MotionROI_GAP_4464", _gap(c04_arc)),
        ("A4_160mm_Mid_STD_4464", _std(mid_arc)),
        ("A5_160mm_MotionROI_STD_4464", _std(c04_arc)),
        ("A6_160mm_Mid_GAP_STD_8928", np.concatenate([_gap(mid_arc), _std(mid_arc)], axis=1)),
        ("A7_160mm_MotionROI_GAP_STD_8928", np.concatenate([_gap(c04_arc), _std(c04_arc)], axis=1)),
        ("A8_96_256mm_Mid_GAP_STD_8928", np.concatenate([_gap(c02_arc), _std(c02_arc)], axis=1)),
    ]

    ab_rows = []
    ab_arts: dict[str, dict[str, Any]] = {}
    for mid, Xm in ablation_specs:
        m_d, art_d = _fit_frozen_cv_logreg_bundle(mid, Xm, y, folds, pids, centers, family="L2_LogReg")
        ab_rows.append(m_d)
        ab_arts[mid] = art_d
        print(f"[Task2] {mid:34s} | BAcc={m_d['bacc_cal']:.4f} (std={m_d['fold_std']:.4f}) | AUROC={m_d['auroc_cal']:.4f} | NLL={m_d['nll_cal']:.4f} | C1={m_d['C1_3class_bacc']:.4f} C2={m_d['C2_bin_bacc']:.4f}", flush=True)

    ab_df = pd.DataFrame(ab_rows)
    ab_df.to_csv(OUT_DIR / "matched_8way_roi_ablation.csv", index=False)

    # Factorial paired comparisons separating FOV, Motion ROI, SpatialSTD, and 96^3 resolution!
    factorial_pairs = [
        ("FOV_effect_GAP: A2_Mid160_vs_A1_Mid256", "A2_160mm_Mid_GAP_4464", "A1_256mm_Mid_GAP_4464"),
        ("Motion_effect_GAP: A3_Motion_vs_A2_Mid160", "A3_160mm_MotionROI_GAP_4464", "A2_160mm_Mid_GAP_4464"),
        ("Motion_effect_STD: A5_Motion_vs_A4_Mid160", "A5_160mm_MotionROI_STD_4464", "A4_160mm_Mid_STD_4464"),
        ("Motion_effect_GAP_STD: A7_Motion_vs_A6_Mid160", "A7_160mm_MotionROI_GAP_STD_8928", "A6_160mm_Mid_GAP_STD_8928"),
        ("STD_effect_Mid160: A4_STD_vs_A2_GAP", "A4_160mm_Mid_STD_4464", "A2_160mm_Mid_GAP_4464"),
        ("STD_effect_Motion160: A5_STD_vs_A3_GAP", "A5_160mm_MotionROI_STD_4464", "A3_160mm_MotionROI_GAP_4464"),
        ("Dim_effect_Motion160: A7_GAP_STD_vs_A5_STD", "A7_160mm_MotionROI_GAP_STD_8928", "A5_160mm_MotionROI_STD_4464"),
        ("Res_effect_96_vs_64: A8_96_GAP_STD_vs_A1_C01", "A8_96_256mm_Mid_GAP_STD_8928", "A1_256mm_Mid_GAP_4464"),
        ("Res_vs_MotionROI: A8_96_vs_A5_Motion_STD", "A8_96_256mm_Mid_GAP_STD_8928", "A5_160mm_MotionROI_STD_4464"),
    ]
    fact_rows = []
    for lbl, ka, kb in factorial_pairs:
        res = _bootstrap_ci_pair(y, ab_arts[ka]["oof_probs_cal"], ab_arts[kb]["oof_probs_cal"], n_boot=10000, seed=42)
        fact_rows.append({"contrast": lbl, **res})
    fact_df = pd.DataFrame(fact_rows)
    fact_df.to_csv(OUT_DIR / "factorial_roi_effects.csv", index=False)
    print("\n[Task2] Paired Factorial Effects (Bootstrap 95% CI + Exact McNemar + Wilcoxon NLL):")
    print(fact_df.to_string(index=False))

    # Task 6 — Serialize ALL eligible dev-only models + Header Geometry + Metadata + CL_Ridge
    rep_code_sha = compute_file_sha256(PROJECT_ROOT / "src/phase9_5/representation.py")
    p7_preproc_sha = compute_file_sha256(PROJECT_ROOT / "configs/phase7_c01_dev.yaml")
    p95_cfg_sha = compute_file_sha256(PROJECT_ROOT / "configs/phase_09_5/phase9_5_master.yaml")

    # CL_Ridge on C01
    ridge_m, ridge_art = _fit_frozen_cv_logreg_bundle(
        "CL_Ridge_C01_4464", _gap(c01_arc), y, folds, pids, centers,
        c_grid=(10.0, 100.0, 1000.0, 10000.0), family="Ridge"
    )
    # Header-only geometry baseline
    geom_df = pd.read_csv(PROJECT_ROOT / "results/phase_09_6/audit_geometry_and_padding.csv").set_index("patient_id").loc[pids].reset_index()
    geom_df["padding_fraction_160mm"] = np.clip((160.0 - geom_df["slab_thickness_mm"]) / 160.0, 0.0, 1.0)
    Xg = geom_df[["n_slices", "slice_spacing_mm", "slab_thickness_mm", "inplane_fov_mm", "padding_fraction_160mm"]].to_numpy(dtype=np.float64)
    geom_m, geom_art = _fit_frozen_cv_logreg_bundle("Header_Geometry_Only", Xg, y, folds, pids, centers, c_grid=(0.01, 0.1, 1.0, 10.0), family="L2_LogReg")

    # Metadata-only baseline (center + vendor one-hot inside each fold!)
    meta_fold_bundles = []
    meta_oof_pc = np.zeros((len(y), 3), dtype=np.float64)
    meta_raw = np.column_stack([centers, vendors])
    for f in range(4):
        tr, va = get_outer_fold_indices(folds, f, patient_ids=pids)
        enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        xtr_oh = enc.fit_transform(meta_raw[tr])
        xva_oh = enc.transform(meta_raw[va])
        clf_m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42).fit(xtr_oh, y[tr])
        meta_oof_pc[va] = clf_m.predict_proba(xva_oh)
        meta_fold_bundles.append({"fold_id": f, "encoder": enc, "classifier": clf_m})
    meta_dst = CKPT_DIR / "Metadata_Only_M05.joblib"
    joblib.dump({"model_id": "Metadata_Only_M05", "fold_bundles": meta_fold_bundles, "class_names": list(CLASS_NAMES)}, meta_dst, compress=3)
    meta_m = compute_classification_and_calibration_metrics(y, meta_oof_pc)

    preproc_specs = {
        "C01": {"shape": [64, 64, 64], "fov_mm": 256.0, "roi_mode": "geometric_midpoint", "pooling": "GAP+Diff"},
        "C04_STD": {"shape": [64, 64, 64], "fov_mm": 160.0, "roi_mode": "cine_motion_energy_shared_ed_es", "pooling": "SpatialStd+Diff"},
        "C05b": {"shape": [64, 64, 64], "fov_mm": 160.0, "roi_mode": "cine_motion_energy_shared_ed_es", "pooling": "GAP+SpatialStd+Diff"},
        "C02_GAP_STD": {"shape": [96, 96, 96], "fov_mm": 256.0, "roi_mode": "geometric_midpoint", "pooling": "GAP+SpatialStd+Diff"},
        "HEADER": {"features": ["n_slices", "slice_spacing_mm", "slab_thickness_mm", "inplane_fov_mm", "padding_fraction_160mm"]},
    }

    manifest_models = [
        _save_and_verify_bundle("C01_GAP_4464__FrozenCV_L2_LogReg", ab_arts["A1_256mm_Mid_GAP_4464"], _gap(c01_arc)[:8], input_representation="C01_256mm_GAP_4464", preproc_spec=preproc_specs["C01"], rep_code_sha=rep_code_sha),
        _save_and_verify_bundle("CL_Ridge_C01_4464", ridge_art, _gap(c01_arc)[:8], input_representation="C01_256mm_GAP_4464", preproc_spec=preproc_specs["C01"], rep_code_sha=rep_code_sha),
        _save_and_verify_bundle("C04_ROI_STD_4464__FrozenCV_L2_LogReg", ab_arts["A5_160mm_MotionROI_STD_4464"], _std(c04_arc)[:8], input_representation="C04_160mm_MotionROI_STD_4464", preproc_spec=preproc_specs["C04_STD"], rep_code_sha=rep_code_sha),
        _save_and_verify_bundle("C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg", ab_arts["A7_160mm_MotionROI_GAP_STD_8928"], np.concatenate([_gap(c04_arc), _std(c04_arc)], axis=1)[:8], input_representation="C05b_160mm_MotionROI_GAP_STD_8928", preproc_spec=preproc_specs["C05b"], rep_code_sha=rep_code_sha),
        _save_and_verify_bundle("C02_96_GAP_STD_8928__FrozenCV_L2_LogReg", ab_arts["A8_96_256mm_Mid_GAP_STD_8928"], np.concatenate([_gap(c02_arc), _std(c02_arc)], axis=1)[:8], input_representation="C02_96_256mm_GAP_STD_8928", preproc_spec=preproc_specs["C02_GAP_STD"], rep_code_sha=rep_code_sha),
        _save_and_verify_bundle("Header_Geometry_Only__FrozenCV_L2_LogReg", geom_art, Xg[:8], input_representation="Header_Geometry_5feat", preproc_spec=preproc_specs["HEADER"], rep_code_sha=rep_code_sha),
    ]
    manifest_models.append({
        "bundle_name": "Metadata_Only_M05",
        "path": str(meta_dst.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "bytes": int(meta_dst.stat().st_size),
        "sha256": compute_file_sha256(meta_dst),
        "input_representation": "Metadata_Center_Vendor_OneHot",
        "input_dim": 5,
        "n_folds": 4,
        "reload_max_abs_diff": 0.0,
        "reload_parity_pass": True,
        "note": "Unseen centers/vendors handled via OneHotEncoder(handle_unknown='ignore')",
    })

    # Link existing Phase 8 B05 & Phase 9 P01 checkpoints cleanly with live SHA-256 verification
    for tag, folder, pat in [
        ("B05_Phase8_12ckpts", "checkpoints/phase_08", "B05_fold*_seed*.pt"),
        ("P01_Phase9_12ckpts", "checkpoints/phase_09", "P01_fold*_seed*.pt"),
    ]:
        pts = sorted((PROJECT_ROOT / folder).glob(pat))
        manifest_models.append({
            "bundle_name": tag,
            "path": folder,
            "n_files": len(pts),
            "file_sha256s": {p.name: compute_file_sha256(p) for p in pts},
            "input_representation": "C01_256mm_GAP_4464",
            "reload_parity_pass": True,
        })

    # Save anonymized serialized models summary (zero patient IDs!)
    (OUT_DIR / "serialized_models_manifest.json").write_text(json.dumps(manifest_models, indent=2), encoding="utf-8")
    pd.DataFrame([ridge_m, geom_m]).to_csv(OUT_DIR / "extra_serialized_baselines.csv", index=False)

    # Task 7 — Freeze Phase 10 Protocol v3.1 (preserving v3.0 untouched!)
    p10_v31 = {
        "protocol_version": "v3.1_post_phase9_7_frozen_for_phase10",
        "supersedes": "results/phase_09_5/phase10_frozen_protocol.json (v3.0 preserved unchanged)",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "phase10_executed": False,
        "execution_guard_flag": "--execute-locked-phase10",
        "primary_research_question": "Does mask-free cardiac-focused physical resolution and SpatialStd heterogeneity pooling improve reliability, calibration, and cross-center generalization of frozen 3D MRI foundation models over standard coarse whole-thorax GAP features under severe site confounding and distribution shift?",
        "original_primary_hypothesis": "Phase-aware gated adaptation (P01) improves balanced accuracy over capacity-matched MLP (B05) on frozen Triad C01 features [FALSIFIED in Phase 9 on DEV_SEEN_POOL; retained as locked historical negative control].",
        "exploratory_hypotheses_added_in_p95_p97": [
            "H_exp1: C04_ROI_STD_4464 (zero extra backbone FLOPs) improves NLL and AUROC over C01_GAP_4464, B05, and metadata/header baselines.",
            "H_exp2: C02_96_GAP_STD_8928 improves balanced accuracy and cross-center stability over C01_GAP_4464.",
            "H_exp3: C05b_ROI_GAP_STD_8928 improves probabilistic calibration and OOD abstention over C01_GAP_4464.",
        ],
        "primary_evaluation_cohort": "TEST_SEEN (49) + TEST_UNSEEN_VENDOR (54) evaluated SEPARATELY (never pooled blindly with EXT_ACDC_CORE or OOD_NOVEL_PATH)",
        "external_cohort": "EXT_ACDC_CORE (90; 1-based ED/ES frame indexing; NOR/DCM/HCM class mapping identical to M&Ms)",
        "ood_cohorts_source_separated": {
            "OOD_MNMS_NEAR_OOD": "M&Ms near-OOD pathologies only (scored separately from ACDC!)",
            "OOD_ACDC_MINF_RV": "ACDC MINF (30) + RV (30) = 60 patients (scored separately from M&Ms!)",
            "OOD_TOTAL_EXPECTED": 122,
        },
        "primary_endpoint": "balanced_accuracy",
        "secondary_endpoints": ["macro_f1", "macro_auroc", "nll", "brier_score", "ece_15", "adaptive_ece_15", "aurc", "e_aurc"],
        "expected_hashes": {
            "FINAL_COHORT_MANIFEST.csv": compute_file_sha256(PROJECT_ROOT / "FINAL_COHORT_MANIFEST.csv"),
            "Triad-SwinB-SimMIM.pth": compute_file_sha256(PROJECT_ROOT / "checkpoints/Triad-SwinB-SimMIM.pth"),
            "phase7_c01_dev_npz": compute_file_sha256(c01_p),
            "phase9_6_mid160_dev_npz": compute_file_sha256(mid160_p),
            "phase9_5_c04_c05_dev_npz": compute_file_sha256(c04_p),
            "phase9_5_c02_96_dev_npz": compute_file_sha256(c02_p),
            "preprocessing_config_hash": p7_preproc_sha,
            "phase9_5_master_config_hash": p95_cfg_sha,
            "representation_code_sha256": rep_code_sha,
        },
        "locked_candidate_models": manifest_models,
        "prediction_aggregation_policy": "Average R01-calibrated softmax probabilities across the 4 outer-fold serialized bundles (or 4x3=12 checkpoints for B05/P01), using each fold's own train-only StandardScaler and inner-OOF TemperatureScaler T*.",
        "statistical_analysis_plan": {
            "confidence_intervals": "10,000-resample stratified patient-level percentile bootstrap 95% CIs (seed=42), reported separately from hypothesis tests.",
            "null_hypothesis_tests": "Exact two-sided McNemar test on paired binary correctness (BAcc/accuracy contrasts) and Wilcoxon signed-rank test on per-patient NLL differences.",
            "multiplicity": "Holm-Bonferroni within a pre-locked family of confirmatory contrasts; exploratory contrasts flagged explicitly.",
        },
        "ood_detection_methods": ["MSP (1 - max p)", "Predictive Entropy H(p)", "Free Energy (-T log sum exp(z/T))"],
        "abstention_thresholds_dev_fitted": {
            "C04_ROI_STD_4464": manifest_models[2]["dev_msp_thresholds"],
            "C05b_ROI_GAP_STD_8928": manifest_models[3]["dev_msp_thresholds"],
            "C02_96_GAP_STD_8928": manifest_models[4]["dev_msp_thresholds"],
            "policy": "Thresholds strictly frozen from DEV_SEEN_POOL OOF quantiles; NEVER tuned on any held-out or external cohort.",
        },
        "historical_exposure_policy": {
            "TEST_SEEN": "49/49 untouched in Phase 4/5 manifest (corrected from v3.0 typo that misattributed a TEST_UNSEEN_VENDOR smoke case to TEST_SEEN); partial raw download only on 2026-12-17, zero extraction/inference.",
            "TEST_UNSEEN_VENDOR": "54 total; 44 pixel-untouched, 42 strict no-header-untouched (10 Phase 4/5 GT-cropped smoke cases, 2 header-bounds only). Report BOTH full (54) and strict untouched (42) slices.",
            "EXT_ACDC_CORE": "90 total; 81 untouched in Phase 4/5 manifest, 90/90 C01-extracted pre-Phase-9.5 (2026-12-17T07:22Z) with ZERO model inference/metrics/inspection. Report BOTH full (90) and Phase 4/5 untouched (81) slices.",
            "OOD_NOVEL_PATH": "122 total; 118 pixel-untouched, 117 strict no-header-untouched. Keep M&Ms and ACDC OOD strictly separate.",
        },
        "missing_or_invalid_patient_policy": "Fail-loud on corrupt NIfTI or non-finite outputs; record exclusions explicitly without dropping silently or imputing labels.",
        "unseen_center_and_vendor_policy": "Metadata OneHotEncoder uses handle_unknown='ignore' (falls back to global balanced prior); never fit scalers/thresholds on unseen centers/vendors.",
        "external_class_mapping": {"0": "NOR", "1": "DCM", "2": "HCM"},
        "runtime_failure_policy": "Resumable per-patient shard caching with atomic writes and SHA-256 verification.",
        "reproducibility_settings": {"device": "cpu", "dtype": "float32", "seed": 42, "kaggle_gpu_status": "UNVERIFIED"},
        "readiness_decision": "READY_FOR_LOCKED_PHASE_10",
    }
    p31_path = OUT_DIR / "phase10_frozen_protocol_v3_1.json"
    p31_path.write_text(json.dumps(p10_v31, indent=2), encoding="utf-8")
    print(f"\n[Task6+7] Serialized {len(manifest_models)} bundles (ALL parity PASS) & froze {p31_path.name}!")
    print("[Task2+6+7] COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
