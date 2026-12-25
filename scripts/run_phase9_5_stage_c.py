"""Stage C — Image Representation Improvement (C01 vs C02 vs C04 vs C05) on DEV_SEEN_POOL (155 patients).

1. Runs a 6-patient CPU pilot for C04/C05 (64^3, 160 mm automatic cine-motion ROI + spatial pooling)
   AND C02 (96^3, 256 mm geometric midpoint) to record exact per-patient CPU runtime & feasibility.
2. Runs full resumable 155-patient extraction for C04 + C05 (in a single encoder pass).
3. Runs full resumable 155-patient extraction for C02 (96^3) if pilot projects <= 40 min wall time
   (otherwise records measured pilot timing & blocker transparently).
4. Independently audits C04 cardiac ROI coverage against isolated DEV_SEEN_POOL GT masks
   (data/raw/mnms_dev_gt_audit_only) — GT masks NEVER touch preprocessing or feature extraction!
5. Evaluates all completed representations with TWO fixed classifiers (L2_LogReg and B05-architecture MLP)
   on the identical 4 frozen outer folds (seed=42 for LogReg; seeds 42,101,2026 for MLP) and writes:
   - results/phase_09_5/c04_roi_audit.csv
   - results/phase_09_5/preprocessing_comparison.csv
   - results/phase_09_5/stage_c_oof_predictions.csv
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.calibration import TemperatureScaler
from src.evaluation.metrics import CLASS_NAMES, compute_classification_and_calibration_metrics
from src.phase9_5.representation import audit_roi_cardiac_coverage_with_gt, extract_c04_c05_dev_cache

LABEL_TO_INDEX = {c: i for i, c in enumerate(CLASS_NAMES)}


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class FixedMLPHead(nn.Module):
    """B05-style 2-layer MLP head (input_dim -> h -> h//2 -> 3) with LayerNorm + GELU + Dropout."""

    def __init__(self, in_dim: int, hidden: int = 80, dropout: float = 0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _eval_fixed_logreg(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    pids: np.ndarray,
    *,
    rep_id: str,
    seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    c_grid = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    n = len(y)
    oof_probs = np.zeros((n, 3), dtype=np.float64)
    oof_logits = np.zeros((n, 3), dtype=np.float64)
    oof_probs_cal = np.zeros((n, 3), dtype=np.float64)
    temps = []
    t0 = time.perf_counter()

    for f in range(4):
        tr = folds != f
        va = folds == f
        X_tr, y_tr, X_va = X[tr], y[tr], X[va]
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + f)
        best_c, best_sc, best_in_lg = c_grid[0], -1.0, None
        for c_val in c_grid:
            in_lg = np.zeros((len(y_tr), 3), dtype=np.float64)
            for itr, iva in skf.split(X_tr, y_tr):
                sc = StandardScaler()
                clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1500, random_state=seed)
                clf.fit(sc.fit_transform(X_tr[itr]), y_tr[itr])
                in_lg[iva] = clf.decision_function(sc.transform(X_tr[iva]))
            sc_bacc = float(compute_classification_and_calibration_metrics(y_tr, np.eye(3)[np.argmax(in_lg, axis=1)])["balanced_accuracy"])
            if sc_bacc > best_sc:
                best_sc, best_c, best_in_lg = sc_bacc, c_val, in_lg

        ts = TemperatureScaler()
        temps.append(float(ts.fit(best_in_lg, y_tr)))
        sc = StandardScaler()
        clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1500, random_state=seed)
        clf.fit(sc.fit_transform(X_tr), y_tr)
        lg = clf.decision_function(sc.transform(X_va))
        pr = clf.predict_proba(sc.transform(X_va))
        oof_logits[va] = lg
        oof_probs[va] = pr
        oof_probs_cal[va] = ts.predict_proba(lg)

    m = compute_classification_and_calibration_metrics(y, oof_probs)
    mc = compute_classification_and_calibration_metrics(y, oof_probs_cal)
    summary = {
        "representation_id": rep_id,
        "classifier": "Fixed_L2_LogReg",
        "feature_dim": int(X.shape[1]),
        "n_seeds": 1,
        "balanced_accuracy": round(float(m["balanced_accuracy"]), 6),
        "bacc_std": 0.0,
        "macro_f1": round(float(m["macro_f1"]), 6),
        "macro_auroc": round(float(m["macro_auroc"]), 6),
        "nll_uncal": round(float(m["nll"]), 6),
        "ece_uncal": round(float(m["ece"]), 6),
        "nll_cal": round(float(mc["nll"]), 6),
        "ece_cal": round(float(mc["ece"]), 6),
        "f1_NOR": round(float(m["per_class"]["NOR"]["f1_score"]), 6),
        "f1_DCM": round(float(m["per_class"]["DCM"]["f1_score"]), 6),
        "f1_HCM": round(float(m["per_class"]["HCM"]["f1_score"]), 6),
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }
    oof_rows = []
    for i in range(n):
        oof_rows.append(
            {
                "patient_id": str(pids[i]),
                "fold_id": int(folds[i]),
                "seed": int(seed),
                "model_id": f"{rep_id}__Fixed_L2_LogReg",
                "true_label": CLASS_NAMES[int(y[i])],
                "predicted_label": CLASS_NAMES[int(np.argmax(oof_probs[i]))],
                "logit_NOR": float(oof_logits[i, 0]),
                "logit_DCM": float(oof_logits[i, 1]),
                "logit_HCM": float(oof_logits[i, 2]),
                "probability_NOR": float(oof_probs[i, 0]),
                "probability_DCM": float(oof_probs[i, 1]),
                "probability_HCM": float(oof_probs[i, 2]),
                "probability_cal_NOR": float(oof_probs_cal[i, 0]),
                "probability_cal_DCM": float(oof_probs_cal[i, 1]),
                "probability_cal_HCM": float(oof_probs_cal[i, 2]),
            }
        )
    return summary, oof_rows


def _train_single_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray | None,
    *,
    lr: float,
    wd: float,
    dropout: float,
    seed: int,
    max_epochs: int = 80,
    patience: int = 12,
) -> tuple[np.ndarray, int]:
    _set_seed(seed)
    counts = np.bincount(y_tr, minlength=3).astype(np.float32)
    weights = torch.tensor(len(y_tr) / (3.0 * np.maximum(counts, 1.0)), dtype=torch.float32)
    hidden = 80 if X_tr.shape[1] <= 5000 else 48
    model = FixedMLPHead(X_tr.shape[1], hidden=hidden, dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    crit = nn.CrossEntropyLoss(weight=weights)

    xt = torch.from_numpy(X_tr.astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.int64))
    xv = torch.from_numpy(X_va.astype(np.float32))

    best_loss = float("inf")
    best_ep = max_epochs
    best_state = None
    no_imp = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        opt.zero_grad()
        loss = crit(model(xt), yt)
        loss.backward()
        opt.step()
        if y_va is not None:
            model.eval()
            with torch.no_grad():
                v_loss = float(crit(model(xv), torch.from_numpy(y_va.astype(np.int64))).item())
            if v_loss < best_loss - 1e-4:
                best_loss = v_loss
                best_ep = ep
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(xv).numpy().astype(np.float64)
    return logits, best_ep


def _eval_fixed_mlp(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    pids: np.ndarray,
    *,
    rep_id: str,
    seeds: tuple[int, ...] = (42, 101, 2026),
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    hp_grid = [
        {"lr": 1e-3, "wd": 1e-2, "dropout": 0.4},
        {"lr": 5e-4, "wd": 5e-2, "dropout": 0.4},
        {"lr": 5e-4, "wd": 1e-1, "dropout": 0.5},
    ]
    n = len(y)
    t0 = time.perf_counter()
    seed_metrics = []
    ens_probs = np.zeros((n, 3), dtype=np.float64)
    ens_probs_cal = np.zeros((n, 3), dtype=np.float64)
    oof_rows: list[dict[str, Any]] = []

    for seed in seeds:
        oof_lg = np.zeros((n, 3), dtype=np.float64)
        oof_pr = np.zeros((n, 3), dtype=np.float64)
        oof_pc = np.zeros((n, 3), dtype=np.float64)
        for f in range(4):
            tr = folds != f
            va = folds == f
            X_tr, y_tr, X_va = X[tr], y[tr], X[va]
            skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + f)
            best_hp, best_sc, best_ep, best_in_lg = hp_grid[0], -1.0, 35, None
            for hp in hp_grid:
                in_lg = np.zeros((len(y_tr), 3), dtype=np.float64)
                eps = []
                for itr, iva in skf.split(X_tr, y_tr):
                    sc = StandardScaler()
                    lg_i, ep_i = _train_single_mlp(
                        sc.fit_transform(X_tr[itr]),
                        y_tr[itr],
                        sc.transform(X_tr[iva]),
                        y_tr[iva],
                        lr=hp["lr"],
                        wd=hp["wd"],
                        dropout=hp["dropout"],
                        seed=seed + f,
                    )
                    in_lg[iva] = lg_i
                    eps.append(ep_i)
                sc_b = float(compute_classification_and_calibration_metrics(y_tr, np.eye(3)[np.argmax(in_lg, axis=1)])["balanced_accuracy"])
                if sc_b > best_sc:
                    best_sc, best_hp, best_ep, best_in_lg = sc_b, hp, int(round(float(np.mean(eps)))), in_lg

            ts = TemperatureScaler()
            ts.fit(best_in_lg, y_tr)
            sc = StandardScaler()
            lg_va, _ = _train_single_mlp(
                sc.fit_transform(X_tr),
                y_tr,
                sc.transform(X_va),
                None,
                lr=best_hp["lr"],
                wd=best_hp["wd"],
                dropout=best_hp["dropout"],
                seed=seed + f,
                max_epochs=max(10, best_ep),
            )
            e = np.exp(lg_va - np.max(lg_va, axis=1, keepdims=True))
            pr_va = e / np.sum(e, axis=1, keepdims=True)
            oof_lg[va] = lg_va
            oof_pr[va] = pr_va
            oof_pc[va] = ts.predict_proba(lg_va)

        ens_probs += oof_pr / len(seeds)
        ens_probs_cal += oof_pc / len(seeds)
        seed_metrics.append(compute_classification_and_calibration_metrics(y, oof_pr))
        for i in range(n):
            oof_rows.append(
                {
                    "patient_id": str(pids[i]),
                    "fold_id": int(folds[i]),
                    "seed": int(seed),
                    "model_id": f"{rep_id}__Fixed_MLP",
                    "true_label": CLASS_NAMES[int(y[i])],
                    "predicted_label": CLASS_NAMES[int(np.argmax(oof_pr[i]))],
                    "logit_NOR": float(oof_lg[i, 0]),
                    "logit_DCM": float(oof_lg[i, 1]),
                    "logit_HCM": float(oof_lg[i, 2]),
                    "probability_NOR": float(oof_pr[i, 0]),
                    "probability_DCM": float(oof_pr[i, 1]),
                    "probability_HCM": float(oof_pr[i, 2]),
                    "probability_cal_NOR": float(oof_pc[i, 0]),
                    "probability_cal_DCM": float(oof_pc[i, 1]),
                    "probability_cal_HCM": float(oof_pc[i, 2]),
                }
            )

    m_ens = compute_classification_and_calibration_metrics(y, ens_probs)
    mc_ens = compute_classification_and_calibration_metrics(y, ens_probs_cal)
    baccs = [float(x["balanced_accuracy"]) for x in seed_metrics]
    summary = {
        "representation_id": rep_id,
        "classifier": "Fixed_MLP_3seed",
        "feature_dim": int(X.shape[1]),
        "n_seeds": len(seeds),
        "balanced_accuracy": round(float(np.mean(baccs)), 6),
        "bacc_std": round(float(np.std(baccs)), 6),
        "macro_f1": round(float(np.mean([x["macro_f1"] for x in seed_metrics])), 6),
        "macro_auroc": round(float(np.mean([x["macro_auroc"] for x in seed_metrics])), 6),
        "nll_uncal": round(float(m_ens["nll"]), 6),
        "ece_uncal": round(float(m_ens["ece"]), 6),
        "nll_cal": round(float(mc_ens["nll"]), 6),
        "ece_cal": round(float(mc_ens["ece"]), 6),
        "f1_NOR": round(float(m_ens["per_class"]["NOR"]["f1_score"]), 6),
        "f1_DCM": round(float(m_ens["per_class"]["DCM"]["f1_score"]), 6),
        "f1_HCM": round(float(m_ens["per_class"]["HCM"]["f1_score"]), 6),
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "ens_balanced_accuracy": round(float(m_ens["balanced_accuracy"]), 6),
    }
    return summary, oof_rows


def main() -> None:
    res_dir = PROJECT_ROOT / "results" / "phase_09_5"
    res_dir.mkdir(parents=True, exist_ok=True)
    with open(PROJECT_ROOT / "configs" / "phase7_c01_dev.yaml", "r", encoding="utf-8") as f:
        p7_cfg = yaml.safe_load(f)
    manifest_df = pd.read_csv(PROJECT_ROOT / "FINAL_COHORT_MANIFEST.csv")
    dev_df = (
        manifest_df[
            (manifest_df["record_level"] == "INDIVIDUAL_PUBLIC_PID")
            & (manifest_df["inclusion_status"] == "INCLUDED")
            & (manifest_df["frozen_partition"] == "DEV_SEEN_POOL")
        ]
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    raw_dir = PROJECT_ROOT / "data" / "raw" / "mnms_dev_raw"
    gt_dir = PROJECT_ROOT / "data" / "raw" / "mnms_dev_gt_audit_only"

    # 1. Pilot timing for C02 (96^3, 256 mm) on 6 patients to test CPU feasibility cleanly
    print("[StageC] Step 1: 6-patient CPU timing pilot for C02 (96^3, 256 mm)...", flush=True)
    c02_cache_dir = PROJECT_ROOT / "data" / "processed" / "phase9_5_c02_96_cache"
    _, c02_pilot_df, c02_pilot_meta = extract_c04_c05_dev_cache(
        manifest_df,
        p7_cfg,
        raw_dev_dir=raw_dir,
        cache_dir=c02_cache_dir,
        project_root=PROJECT_ROOT,
        target_shape=(96, 96, 96),
        fov_mm=256.0,
        roi_mode="geometric_midpoint",
        limit=6,
        resume=True,
    )
    mean_c02_s = float((c02_pilot_df["preproc_sec"] + c02_pilot_df["extract_sec"]).mean())
    proj_c02_min = (mean_c02_s * 155.0) / 60.0
    print(f"[StageC] C02 96^3 pilot: {mean_c02_s:.2f} s/patient -> projected 155-pt = {proj_c02_min:.1f} min", flush=True)

    # 2. Full 155-patient resumable extraction for C04 (160 mm automatic cine-motion ROI) + C05 (spatial pooling)
    print("[StageC] Step 2: Full 155-patient extraction for C04 + C05 (64^3, 160 mm ROI)...", flush=True)
    c04_cache_dir = PROJECT_ROOT / "data" / "processed" / "phase9_5_c04_c05_cache"
    c04_npz, c04_roi_df, c04_meta = extract_c04_c05_dev_cache(
        manifest_df,
        p7_cfg,
        raw_dev_dir=raw_dir,
        cache_dir=c04_cache_dir,
        project_root=PROJECT_ROOT,
        target_shape=(64, 64, 64),
        fov_mm=160.0,
        roi_mode="cine_motion_energy_shared_ed_es",
        limit=None,
        resume=True,
    )

    # 3. Full 155-patient C02 (96^3) extraction if CPU budget feasible (<= 45 min projected)
    c02_full_completed = False
    c02_npz = None
    c02_meta = c02_pilot_meta
    if proj_c02_min <= 45.0:
        print(f"[StageC] Step 3: C02 96^3 is CPU-feasible ({proj_c02_min:.1f} min) — running full 155 patients...", flush=True)
        c02_npz, _, c02_meta = extract_c04_c05_dev_cache(
            manifest_df,
            p7_cfg,
            raw_dev_dir=raw_dir,
            cache_dir=c02_cache_dir,
            project_root=PROJECT_ROOT,
            target_shape=(96, 96, 96),
            fov_mm=256.0,
            roi_mode="geometric_midpoint",
            limit=None,
            resume=True,
        )
        c02_full_completed = True
    else:
        print(f"[StageC] Step 3: C02 96^3 projected {proj_c02_min:.1f} min (>45 min CPU cap) — pilot-only recorded.", flush=True)

    # 4. Independent post-hoc cardiac ROI coverage audit against isolated DEV GT masks (if present)
    cov_rows = []
    if gt_dir.is_dir():
        for rec in c04_roi_df.to_dict(orient="records"):
            pid = str(rec["patient_id"])
            gt_p = gt_dir / f"{pid}_sa_gt.nii.gz"
            if gt_p.is_file():
                c_mm = json.loads(rec["center_ras_mm"])
                cov_c04 = audit_roi_cardiac_coverage_with_gt(
                    gt_p, int(rec["ed_frame_index"]), int(rec["es_frame_index"]), c_mm, fov_mm=160.0, target_shape=(64, 64, 64)
                )
                # Compare against geometric midpoint at 160 mm and C01 256 mm
                im_gt = nib.load(str(gt_p))
                zooms = tuple(float(z) for z in im_gt.header.get_zooms()[:3])
                from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform
                from src.data.preprocessing import _reorient_and_map_zooms
                xfm = ornt_transform(io_orientation(im_gt.affine), axcodes2ornt(("R", "A", "S")))
                ed_ras_gt, ras_z = _reorient_and_map_zooms(np.asarray(im_gt.dataobj[..., int(rec["ed_frame_index"])], dtype=np.float32), zooms, xfm)
                mid_mm = [float(ed_ras_gt.shape[i]) * float(ras_z[i]) / 2.0 for i in range(3)]
                cov_mid160 = audit_roi_cardiac_coverage_with_gt(
                    gt_p, int(rec["ed_frame_index"]), int(rec["es_frame_index"]), mid_mm, fov_mm=160.0, target_shape=(64, 64, 64)
                )
                cov_c01 = audit_roi_cardiac_coverage_with_gt(
                    gt_p, int(rec["ed_frame_index"]), int(rec["es_frame_index"]), mid_mm, fov_mm=256.0, target_shape=(64, 64, 64)
                )
                cov_rows.append(
                    {
                        **rec,
                        "c04_ed_heart_cov": cov_c04["ed_heart_coverage"],
                        "c04_es_heart_cov": cov_c04["es_heart_coverage"],
                        "c04_min_heart_cov": cov_c04["min_phase_coverage"],
                        "mid160_min_heart_cov": cov_mid160["min_phase_coverage"],
                        "c01_256_min_heart_cov": cov_c01["min_phase_coverage"],
                    }
                )
    if cov_rows:
        audit_df = pd.DataFrame(cov_rows)
    else:
        audit_df = c04_roi_df
    audit_df.to_csv(res_dir / "c04_roi_audit.csv", index=False)

    # 5. Fixed-classifier head-to-head comparison across C01, C02 (if full), C04, and C05 variants
    print("[StageC] Step 5: Running fixed-classifier comparisons across C01 / C04 / C05 / C02...", flush=True)
    c01_arc = np.load(PROJECT_ROOT / "data" / "processed" / "phase7_c01_dev_cache" / "dev_seen_pool_c01_features.npz", allow_pickle=False)
    c04_arc = np.load(c04_npz, allow_pickle=False)

    pids = np.asarray([str(x) for x in c01_arc["patient_id"]])
    assert np.array_equal(pids, np.asarray([str(x) for x in c04_arc["patient_id"]])), "Patient alignment mismatch!"
    y = np.asarray([LABEL_TO_INDEX[str(x)] for x in c01_arc["official_pathology"]], dtype=np.int64)
    folds = np.asarray(c01_arc["cv_fold_4_dev"], dtype=np.int64)

    reps: dict[str, np.ndarray] = {
        "C01_64_256mm_GAP_4464": np.asarray(c01_arc["paired_4464"], dtype=np.float32),
        "C04_64_160mm_ROI_GAP_4464": np.asarray(c04_arc["paired_4464"], dtype=np.float32),
        "C05a_ROI_GAP_GMP_8928": np.concatenate(
            [c04_arc["paired_4464"], c04_arc["ed_gmp_1488"], c04_arc["es_gmp_1488"], c04_arc["gmp_diff_1488"]], axis=1
        ).astype(np.float32),
        "C05b_ROI_GAP_STD_8928": np.concatenate(
            [c04_arc["paired_4464"], c04_arc["ed_std_1488"], c04_arc["es_std_1488"], c04_arc["std_diff_1488"]], axis=1
        ).astype(np.float32),
        "C05c_ROI_GAP_GMP_STD_13392": np.concatenate(
            [
                c04_arc["paired_4464"],
                c04_arc["ed_gmp_1488"],
                c04_arc["es_gmp_1488"],
                c04_arc["gmp_diff_1488"],
                c04_arc["ed_std_1488"],
                c04_arc["es_std_1488"],
                c04_arc["std_diff_1488"],
            ],
            axis=1,
        ).astype(np.float32),
        "C05d_ROI_OctantS4_18432": np.concatenate(
            [c04_arc["ed_octant_s4_6144"], c04_arc["es_octant_s4_6144"], c04_arc["octant_s4_diff_6144"]], axis=1
        ).astype(np.float32),
    }

    if c02_full_completed and c02_npz is not None:
        c02_arc = np.load(c02_npz, allow_pickle=False)
        assert np.array_equal(pids, np.asarray([str(x) for x in c02_arc["patient_id"]]))
        reps["C02_96_256mm_GAP_4464"] = np.asarray(c02_arc["paired_4464"], dtype=np.float32)
        reps["C02_96_256mm_GAP_GMP_STD_13392"] = np.concatenate(
            [
                c02_arc["paired_4464"],
                c02_arc["ed_gmp_1488"],
                c02_arc["es_gmp_1488"],
                c02_arc["gmp_diff_1488"],
                c02_arc["ed_std_1488"],
                c02_arc["es_std_1488"],
                c02_arc["std_diff_1488"],
            ],
            axis=1,
        ).astype(np.float32)

    comp_rows: list[dict[str, Any]] = []
    oof_rows_all: list[dict[str, Any]] = []
    for rep_id, X_rep in reps.items():
        s_lr, o_lr = _eval_fixed_logreg(X_rep, y, folds, pids, rep_id=rep_id, seed=42)
        comp_rows.append(s_lr)
        oof_rows_all.extend(o_lr)
        s_mlp, o_mlp = _eval_fixed_mlp(X_rep, y, folds, pids, rep_id=rep_id, seeds=(42, 101, 2026))
        comp_rows.append(s_mlp)
        oof_rows_all.extend(o_mlp)
        print(
            f"[StageC] {rep_id:32s} | LogReg BAcc={s_lr['balanced_accuracy']:.4f} | MLP BAcc={s_mlp['balanced_accuracy']:.4f} (ens={s_mlp['ens_balanced_accuracy']:.4f})",
            flush=True,
        )

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(res_dir / "preprocessing_comparison.csv", index=False)
    pd.DataFrame(oof_rows_all).to_csv(res_dir / "stage_c_oof_predictions.csv", index=False)

    stage_c_meta = {
        "c02_pilot_mean_sec_per_patient": round(mean_c02_s, 3),
        "c02_projected_155_min": round(proj_c02_min, 2),
        "c02_full_completed": c02_full_completed,
        "c02_meta": c02_meta,
        "c04_c05_meta": c04_meta,
        "c04_roi_audit_summary": (
            {
                "n_audited": int(len(audit_df)),
                "c04_mean_min_cov": round(float(audit_df["c04_min_heart_cov"].mean()), 5),
                "c04_min_min_cov": round(float(audit_df["c04_min_heart_cov"].min()), 5),
                "c04_pct_ge_0_95": round(float((audit_df["c04_min_heart_cov"] >= 0.95).mean() * 100.0), 2),
                "mid160_mean_min_cov": round(float(audit_df["mid160_min_heart_cov"].mean()), 5),
                "c01_256_mean_min_cov": round(float(audit_df["c01_256_min_heart_cov"].mean()), 5),
                "fallback_count": int(audit_df["fallback_used"].sum()),
                "mean_shift_mm": round(float(audit_df["shift_from_mid_mm"].mean()), 2),
            }
            if "c04_min_heart_cov" in audit_df.columns
            else {"n_audited": 0}
        ),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    (res_dir / "stage_c_metadata.json").write_text(json.dumps(stage_c_meta, indent=2), encoding="utf-8")
    print("[StageC] COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
