"""Stages E, F, H — Controlled Proposed Models (P02, P03 + matched controls), Fair Calibration, Selective Prediction & Statistics.

Strictly operates on DEV_SEEN_POOL (155 patients) ONLY. Zero held-out access.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import balanced_accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.calibration import TemperatureScaler, _softmax_np
from src.evaluation.metrics import CLASS_NAMES, compute_classification_and_calibration_metrics
from src.models.baselines import extract_model_features
from src.phase9_5.improved_models import (
    MatchedCapacityMLP,
    P02SharedPhaseLowRankAdapter,
    P03MultiStatSharedPhaseAdapter,
    count_trainable_parameters,
    run_controlled_nested_cv_model,
)
from src.phase9_5.reliability import (
    compute_selective_prediction_suite,
    evaluate_model_calibration_row,
    run_paired_statistical_comparisons,
)
from src.training.cross_validation import (
    get_inner_fold_splits,
    get_outer_fold_indices,
    load_and_verify_dev_dataset,
    load_phase8_config,
)
from src.training.trainer import apply_scaler, train_single_split

LABEL_TO_INDEX = {c: i for i, c in enumerate(CLASS_NAMES)}


def _load_oof_ensemble_probs(
    oof_df: pd.DataFrame,
    model_id: str,
    pids: np.ndarray,
    *,
    prob_cols: tuple[str, str, str] = ("probability_NOR", "probability_DCM", "probability_HCM"),
    logit_cols: tuple[str, str, str] = ("logit_NOR", "logit_DCM", "logit_HCM"),
) -> tuple[np.ndarray, np.ndarray | None]:
    sub = oof_df[oof_df["model_id"] == model_id].copy()
    if sub.empty:
        raise KeyError(f"Model {model_id} not found in OOF DataFrame.")
    sub = sub.groupby("patient_id", as_index=False)[list(prob_cols)].mean()
    sub = sub.set_index("patient_id").loc[pids].reset_index()
    probs = sub[list(prob_cols)].to_numpy(dtype=np.float64)
    probs = probs / np.sum(probs, axis=1, keepdims=True)
    logits = None
    if all(c in oof_df.columns for c in logit_cols):
        sub_l = oof_df[oof_df["model_id"] == model_id].groupby("patient_id", as_index=False)[list(logit_cols)].mean()
        sub_l = sub_l.set_index("patient_id").loc[pids].reset_index()
        logits = sub_l[list(logit_cols)].to_numpy(dtype=np.float64)
    return probs, logits


def _reconstruct_b04_b05_inner_oof_calibrated(
    cfg8: dict[str, Any],
    dataset: dict[str, Any],
    phase8_oof: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """Reconstruct exact leak-free inner-OOF R01 calibrated DEV predictions for B04 and B05."""
    pids = dataset["patient_ids"]
    folds = dataset["folds"]
    labels = dataset["labels"]
    lr_grid = [float(v) for v in cfg8["training"]["hyperparameter_grid"]["lr"]]
    wd_grid = [float(v) for v in cfg8["training"]["hyperparameter_grid"]["weight_decay"]]
    hp_grid = list(product(lr_grid, wd_grid))
    seeds = [int(s) for s in cfg8["experiment"]["seeds"]]
    logs_dir = PROJECT_ROOT / "results" / "phase_08" / "run_logs"

    out: dict[str, dict[str, Any]] = {}
    for model_id in ("B04", "B05"):
        x_all = extract_model_features(model_id, dataset["archive"])
        sub_oof = phase8_oof[phase8_oof["model_id"] == model_id].copy()
        cal_probs_per_seed = []
        temps_all = []
        for seed in seeds:
            oof_cal_s = np.zeros((len(pids), 3), dtype=np.float64)
            s_df = sub_oof[sub_oof["seed"] == seed].set_index("patient_id").loc[pids].reset_index()
            s_logits = s_df[["logit_NOR", "logit_DCM", "logit_HCM"]].to_numpy(dtype=np.float64)
            for f in range(4):
                tr_idx, val_idx = get_outer_fold_indices(folds, f, patient_ids=pids)
                inner_splits = get_inner_fold_splits(folds, f, patient_ids=pids)
                log_p = logs_dir / f"{model_id}_fold{f}_seed{seed}.json"
                log_d = json.loads(log_p.read_text(encoding="utf-8"))
                best_lr = float(log_d["best_hyperparams"]["lr"])
                best_wd = float(log_d["best_hyperparams"]["weight_decay"])

                in_logits_parts, in_labels_parts = [], []
                for inner_f, in_tr, in_val in inner_splits:
                    # Fit scaler on in_tr only
                    mean = x_all[in_tr].mean(axis=0, keepdims=True)
                    std = x_all[in_tr].std(axis=0, keepdims=True)
                    std = np.where(std < 1e-6, 1.0, std)
                    x_itr_s = (x_all[in_tr] - mean) / std
                    x_iva_s = (x_all[in_val] - mean) / std
                    res = train_single_split(
                        model_id=model_id,
                        x_train=x_itr_s,
                        y_train=labels[in_tr],
                        x_val=x_iva_s,
                        y_val=labels[in_val],
                        lr=best_lr,
                        weight_decay=best_wd,
                        config=cfg8,
                        seed=seed + f * 100 + inner_f,
                    )
                    in_logits_parts.append(np.asarray(res["val_logits"], dtype=np.float64))
                    in_labels_parts.append(labels[in_val])

                ts = TemperatureScaler(min_temp=0.05, max_temp=10.0)
                t_star = float(ts.fit(np.concatenate(in_logits_parts, axis=0), np.concatenate(in_labels_parts, axis=0)))
                temps_all.append(t_star)
                oof_cal_s[val_idx] = ts.predict_proba(s_logits[val_idx])
            cal_probs_per_seed.append(oof_cal_s)
        out[model_id] = {
            "probs_cal": np.mean(cal_probs_per_seed, axis=0),
            "mean_temp": float(np.mean(temps_all)),
        }
    return out


def _cross_fitted_temp_scale_oof(
    logits: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Leak-free fold-cross-fitted Temperature Scaling when only outer-fold logits exist."""
    probs_cal = np.zeros((len(y), 3), dtype=np.float64)
    temps = []
    for f in range(4):
        tr = folds != f
        va = folds == f
        ts = TemperatureScaler(min_temp=0.05, max_temp=10.0)
        temps.append(float(ts.fit(logits[tr], y[tr])))
        probs_cal[va] = ts.predict_proba(logits[va])
    return probs_cal, float(np.mean(temps))


def main() -> None:
    res_dir = PROJECT_ROOT / "results" / "phase_09_5"
    ckpt_dir = PROJECT_ROOT / "checkpoints" / "phase_09_5"
    cfg_dir = PROJECT_ROOT / "configs" / "phase_09_5"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir.mkdir(parents=True, exist_ok=True)

    cfg8 = load_phase8_config(PROJECT_ROOT / "configs" / "phase8_baselines.yaml")
    dataset = load_and_verify_dev_dataset(cfg8, PROJECT_ROOT)
    pids = dataset["patient_ids"]
    y = dataset["labels"]
    folds = dataset["folds"]
    centers = dataset["clinical_center"]

    # Load C01 & Stage C caches
    x_c01 = np.asarray(dataset["archive"]["paired_4464"], dtype=np.float32)
    stage_c_df = pd.read_csv(res_dir / "preprocessing_comparison.csv")
    c04_meta_all = json.loads((res_dir / "stage_c_metadata.json").read_text(encoding="utf-8"))
    c04_npz = Path(c04_meta_all["c04_c05_meta"]["npz_path"])
    c04_arc = np.load(c04_npz, allow_pickle=False)
    assert np.array_equal(pids, np.asarray([str(x) for x in c04_arc["patient_id"]]))

    # Choose best Stage C non-C01 representation cleanly from preprocessing_comparison.csv
    non_c01 = stage_c_df[~stage_c_df["representation_id"].str.startswith("C01")].copy()
    best_sc_row = non_c01.sort_values("balanced_accuracy", ascending=False).iloc[0]
    best_rep_id = str(best_sc_row["representation_id"])
    print(f"[StageE] Best Stage C representation selected for P03: {best_rep_id} (BAcc={best_sc_row['balanced_accuracy']:.4f})", flush=True)

    # Assemble Stage C feature tensor for P03 (always multi-stat blocks of 4464-d)
    if best_rep_id.startswith("C02") and c04_meta_all.get("c02_full_completed"):
        c02_arc = np.load(Path(c04_meta_all["c02_meta"]["npz_path"]), allow_pickle=False)
        if "GMP_STD" in best_rep_id:
            x_stage_c = np.concatenate(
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
            p03_n_stats = 3
        else:
            x_stage_c = np.asarray(c02_arc["paired_4464"], dtype=np.float32)
            p03_n_stats = 1
    else:
        if "GAP_GMP_STD" in best_rep_id:
            x_stage_c = np.concatenate(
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
            ).astype(np.float32)
            p03_n_stats = 3
        elif "GAP_GMP" in best_rep_id:
            x_stage_c = np.concatenate(
                [c04_arc["paired_4464"], c04_arc["ed_gmp_1488"], c04_arc["es_gmp_1488"], c04_arc["gmp_diff_1488"]],
                axis=1,
            ).astype(np.float32)
            p03_n_stats = 2
        elif "GAP_STD" in best_rep_id:
            x_stage_c = np.concatenate(
                [c04_arc["paired_4464"], c04_arc["ed_std_1488"], c04_arc["es_std_1488"], c04_arc["std_diff_1488"]],
                axis=1,
            ).astype(np.float32)
            p03_n_stats = 2
        else:
            # Default: C04 ROI GAP + GMP (2 stats = 8928-d) or C04 GAP (1 stat = 4464-d)
            x_stage_c = np.asarray(c04_arc["paired_4464"], dtype=np.float32)
            p03_n_stats = 1
            if "Octant" in best_rep_id:
                # Use GAP + GMP + Std for structured multi-stat adapter P03
                x_stage_c = np.concatenate(
                    [
                        c04_arc["paired_4464"],
                        c04_arc["ed_gmp_1488"],
                        c04_arc["es_gmp_1488"],
                        c04_arc["gmp_diff_1488"],
                    ],
                    axis=1,
                ).astype(np.float32)
                p03_n_stats = 2

    # Compute exact parameter counts BEFORE training and match controls within <5%
    p02_probe = P02SharedPhaseLowRankAdapter()
    p02_params = count_trainable_parameters(p02_probe)
    # Match MatchedCapacityMLP(in_dim=4464, hidden1=h1, hidden2=32) to p02_params
    h1_c01 = max(8, int(round((p02_params - 2 * 4464 - 3 * 33) / (4464 + 33))))
    ctrl_p02_params = count_trainable_parameters(MatchedCapacityMLP(4464, hidden1=h1_c01, hidden2=32))

    p03_probe = P03MultiStatSharedPhaseAdapter(n_stats=p03_n_stats)
    p03_params = count_trainable_parameters(p03_probe)
    in_d_c = int(x_stage_c.shape[1])
    h1_sc = max(6, int(round((p03_params - 2 * in_d_c - 3 * 33) / (in_d_c + 33))))
    ctrl_p03_params = count_trainable_parameters(MatchedCapacityMLP(in_d_c, hidden1=h1_sc, hidden2=32))

    hp_grid = [
        {"lr": 1e-3, "weight_decay": 1e-2, "dropout": 0.45, "label_smoothing": 0.0},
        {"lr": 5e-4, "weight_decay": 5e-2, "dropout": 0.45, "label_smoothing": 0.05},
        {"lr": 5e-4, "weight_decay": 1e-1, "dropout": 0.55, "label_smoothing": 0.05},
        {"lr": 2e-4, "weight_decay": 1e-1, "dropout": 0.50, "label_smoothing": 0.0},
    ]

    stage_e_cfg = {
        "locked_before_outer_eval_utc": datetime.now(timezone.utc).isoformat(),
        "allowed_partition": "DEV_SEEN_POOL",
        "folds": [0, 1, 2, 3],
        "seeds": [42, 101, 2026],
        "hp_grid": hp_grid,
        "models": {
            "P02_SharedPhase_LowRank_C01": {
                "input_representation": "C01_paired_4464",
                "input_dim": 4464,
                "trainable_params": p02_params,
                "matched_control": "Control_MLP_Matched_P02_C01",
            },
            "Control_MLP_Matched_P02_C01": {
                "input_representation": "C01_paired_4464",
                "input_dim": 4464,
                "hidden1": h1_c01,
                "hidden2": 32,
                "trainable_params": ctrl_p02_params,
                "param_diff_pct": round(100.0 * abs(ctrl_p02_params - p02_params) / p02_params, 2),
            },
            "P03_MultiStat_CardiacROI_Adapter": {
                "input_representation": best_rep_id,
                "n_stats": p03_n_stats,
                "input_dim": in_d_c,
                "trainable_params": p03_params,
                "matched_control": "Control_MLP_Matched_P03_StageC",
            },
            "Control_MLP_Matched_P03_StageC": {
                "input_representation": best_rep_id,
                "input_dim": in_d_c,
                "hidden1": h1_sc,
                "hidden2": 32,
                "trainable_params": ctrl_p03_params,
                "param_diff_pct": round(100.0 * abs(ctrl_p03_params - p03_params) / p03_params, 2),
            },
        },
    }
    stage_e_cfg_path = cfg_dir / "phase9_5_stage_e_models.yaml"
    stage_e_cfg_text = yaml.safe_dump(stage_e_cfg, sort_keys=False)
    stage_e_cfg_path.write_text(stage_e_cfg_text, encoding="utf-8")
    stage_e_cfg_sha = hashlib.sha256(stage_e_cfg_text.encode("utf-8")).hexdigest()
    print(f"[StageE] Locked config {stage_e_cfg_path.name} (SHA256={stage_e_cfg_sha[:12]}...)", flush=True)
    print(
        f"[StageE] Params: P02={p02_params} vs Ctrl={ctrl_p02_params} | P03={p03_params} vs Ctrl={ctrl_p03_params}",
        flush=True,
    )

    # Train all 4 controlled Stage E models
    stage_e_specs = [
        ("P02_SharedPhase_LowRank_C01", lambda dropout: P02SharedPhaseLowRankAdapter(dropout=dropout), x_c01),
        ("Control_MLP_Matched_P02_C01", lambda dropout: MatchedCapacityMLP(4464, hidden1=h1_c01, hidden2=32, dropout=dropout), x_c01),
        ("P03_MultiStat_CardiacROI_Adapter", lambda dropout: P03MultiStatSharedPhaseAdapter(n_stats=p03_n_stats, dropout=dropout), x_stage_c),
        ("Control_MLP_Matched_P03_StageC", lambda dropout: MatchedCapacityMLP(in_d_c, hidden1=h1_sc, hidden2=32, dropout=dropout), x_stage_c),
    ]

    e_summaries: list[dict[str, Any]] = []
    e_oof_rows: list[dict[str, Any]] = []
    e_probs: dict[str, dict[str, np.ndarray]] = {}
    for mid, factory, x_mat in stage_e_specs:
        s_d, o_r, ens_raw, ens_cal = run_controlled_nested_cv_model(
            mid, factory, x_mat, y, folds, pids, hp_grid=hp_grid, seeds=(42, 101, 2026), ckpt_dir=ckpt_dir
        )
        # Also record within-Center-1 BAcc
        c1 = centers == "Center_1"
        s_d["within_center1_bacc"] = round(float(balanced_accuracy_score(y[c1], np.argmax(ens_raw[c1], axis=1))), 6)
        e_summaries.append(s_d)
        e_oof_rows.extend(o_r)
        e_probs[mid] = {"raw": ens_raw, "cal": ens_cal, "temp": float(s_d["mean_temperature"])}
        print(
            f"[StageE] {mid:34s} | params={s_d['trainable_params']:6d} | meanBAcc={s_d['mean_seed_bacc']:.4f} "
            f"| ensBAcc={s_d['ens_balanced_accuracy']:.4f} | C1_BAcc={s_d['within_center1_bacc']:.4f} "
            f"| ECE={s_d['ens_ece_uncal']:.4f}->{s_d['ens_ece_cal']:.4f}",
            flush=True,
        )

    pd.DataFrame(e_summaries).to_csv(res_dir / "model_comparison.csv", index=False)
    pd.DataFrame(e_oof_rows).to_csv(res_dir / "stage_e_oof_predictions.csv", index=False)

    # =========================================================================
    # STAGE F — Fair Calibration & Selective Prediction Across ALL Key Models
    # =========================================================================
    print("[StageF] Reconstructing B04/B05 inner-OOF R01 & compiling full reliability suite...", flush=True)
    p8_oof = pd.read_csv(PROJECT_ROOT / "results" / "phase_08" / "oof_predictions.csv")
    p9_oof = pd.read_csv(PROJECT_ROOT / "results" / "phase_09" / "oof_predictions.csv")
    cl_df = pd.read_csv(res_dir / "classical_baselines.csv")
    cl_oof = pd.read_csv(res_dir / "classical_oof_predictions.csv")
    meta_oof = pd.read_csv(res_dir / "metadata_oof_predictions.csv")
    clin_oof = pd.read_csv(res_dir / "oracle_gt_clinical_oof.csv")

    b04_b05_cal = _reconstruct_b04_b05_inner_oof_calibrated(cfg8, dataset, p8_oof)

    # Identify top classical model on C01 paired_4464 (and overall best classical)
    best_cl_row = cl_df.sort_values("balanced_accuracy", ascending=False).iloc[0]
    best_cl_id = str(best_cl_row["model_id"])
    l2_cl_id = "CL_L2_LogReg__paired_4464"

    # Assemble unified probability dictionary (aligned strictly to `pids`)
    model_registry: list[tuple[str, np.ndarray, np.ndarray, float]] = []

    # B04 & B05 (Phase 8)
    for m_id in ("B04", "B05"):
        p_raw, _ = _load_oof_ensemble_probs(p8_oof, m_id, pids)
        model_registry.append((m_id, p_raw, b04_b05_cal[m_id]["probs_cal"], b04_b05_cal[m_id]["mean_temp"]))

    # P01 & A01 (Phase 9)
    for m_id in ("P01", "A01"):
        p_raw, _ = _load_oof_ensemble_probs(p9_oof, m_id, pids)
        p_cal, _ = _load_oof_ensemble_probs(p9_oof, f"{m_id}_R01", pids)
        t_val = 1.9222 if m_id == "P01" else 1.9654
        model_registry.append((m_id, p_raw, p_cal, t_val))

    # Classical baselines (best overall + L2_LogReg paired_4464)
    cl_ids = list(dict.fromkeys([best_cl_id, l2_cl_id]))
    for cid in cl_ids:
        sub_c = cl_oof[cl_oof["model_id"] == cid].set_index("patient_id").loc[pids].reset_index()
        p_raw = sub_c[["prob_raw_NOR", "prob_raw_DCM", "prob_raw_HCM"]].to_numpy(dtype=np.float64)
        p_cal = sub_c[["prob_cal_NOR", "prob_cal_DCM", "prob_cal_HCM"]].to_numpy(dtype=np.float64)
        t_c = float(cl_df.loc[cl_df["model_id"] == cid, "mean_temperature"].iloc[0])
        model_registry.append((cid, p_raw, p_cal, t_c))

    # Stage E models
    for mid in [s[0] for s in stage_e_specs]:
        model_registry.append((mid, e_probs[mid]["raw"], e_probs[mid]["cal"], e_probs[mid]["temp"]))

    # Best Stage C fixed LogReg model (if distinct)
    sc_oof = pd.read_csv(res_dir / "stage_c_oof_predictions.csv")
    sc_lr_best = stage_c_df[stage_c_df["classifier"] == "Fixed_L2_LogReg"].sort_values("balanced_accuracy", ascending=False).iloc[0]
    sc_lr_mid = f"{sc_lr_best['representation_id']}__Fixed_L2_LogReg"
    sub_sc = sc_oof[sc_oof["model_id"] == sc_lr_mid].set_index("patient_id").loc[pids].reset_index()
    model_registry.append(
        (
            sc_lr_mid,
            sub_sc[["probability_NOR", "probability_DCM", "probability_HCM"]].to_numpy(dtype=np.float64),
            sub_sc[["probability_cal_NOR", "probability_cal_DCM", "probability_cal_HCM"]].to_numpy(dtype=np.float64),
            float("nan"),
        )
    )

    # Metadata baseline (M05) & Oracle Clinical Reference (clearly labeled!)
    sub_m05 = meta_oof[meta_oof["model_id"] == "M05_Metadata_LogReg_Balanced"].set_index("patient_id").loc[pids].reset_index()
    p_m05 = sub_m05[["probability_NOR", "probability_DCM", "probability_HCM"]].to_numpy(dtype=np.float64)
    p_m05_cal, t_m05 = _cross_fitted_temp_scale_oof(np.log(np.clip(p_m05, 1e-7, 1.0)), y, folds)
    model_registry.append(("M05_Metadata_LogReg_Balanced", p_m05, p_m05_cal, t_m05))

    sub_clin = clin_oof[clin_oof["model_id"] == "ORACLE_GT_Clin_L2_LogReg"].set_index("patient_id").loc[pids].reset_index()
    p_clin_raw = sub_clin[["probability_NOR", "probability_DCM", "probability_HCM"]].to_numpy(dtype=np.float64)
    p_clin_cal = sub_clin[["probability_cal_NOR", "probability_cal_DCM", "probability_cal_HCM"]].to_numpy(dtype=np.float64)
    model_registry.append(("ORACLE_GT_Clin_L2_LogReg_NOT_DEPLOYABLE", p_clin_raw, p_clin_cal, float("nan")))

    cal_rows: list[dict[str, Any]] = []
    sel_rows: list[dict[str, Any]] = []
    probs_for_stats: dict[str, np.ndarray] = {}

    for mid, p_raw, p_cal, t_mean in model_registry:
        cal_rows.append(evaluate_model_calibration_row(mid, "uncalibrated", y, p_raw, temperature=1.0, n_boot=10000, seed=42))
        cal_rows.append(evaluate_model_calibration_row(mid, "calibrated_R01", y, p_cal, temperature=t_mean, n_boot=10000, seed=42))
        probs_for_stats[f"{mid}__uncal"] = p_raw
        probs_for_stats[f"{mid}__cal"] = p_cal

        for state_lbl, p_use in (("uncalibrated", p_raw), ("calibrated_R01", p_cal)):
            for smode in ("msp", "neg_entropy"):
                sp = compute_selective_prediction_suite(y, p_use, score_mode=smode)
                for cr in sp["coverage_table"]:
                    sel_rows.append(
                        {
                            "model_id": mid,
                            "calibration_state": state_lbl,
                            "score_mode": smode,
                            "aurc": sp["aurc"],
                            "optimal_aurc": sp["optimal_aurc"],
                            "e_aurc": sp["e_aurc"],
                            "mean_msp": sp["mean_msp"],
                            "mean_entropy": sp["mean_entropy"],
                            **cr,
                        }
                    )

    cal_df = pd.DataFrame(cal_rows)
    sel_df = pd.DataFrame(sel_rows)
    cal_df.to_csv(res_dir / "calibration_results.csv", index=False)
    sel_df.to_csv(res_dir / "selective_prediction.csv", index=False)

    # =========================================================================
    # STAGE H — 10,000-Resample Paired Statistical Comparisons + Holm-Bonferroni
    # =========================================================================
    print("[StageH] Running 10,000-resample paired statistical comparisons & Holm-Bonferroni...", flush=True)
    pairs = [
        ("B05_vs_Metadata_M05", "B05__cal", "M05_Metadata_LogReg_Balanced__uncal"),
        ("P01_vs_B05", "P01__cal", "B05__cal"),
        ("BestClassical_vs_B05", f"{best_cl_id}__cal", "B05__cal"),
        ("P02_vs_B05", "P02_SharedPhase_LowRank_C01__cal", "B05__cal"),
        ("P02_vs_MatchedControlMLP", "P02_SharedPhase_LowRank_C01__cal", "Control_MLP_Matched_P02_C01__cal"),
        ("P02_vs_P01", "P02_SharedPhase_LowRank_C01__cal", "P01__cal"),
        ("P03_vs_B05", "P03_MultiStat_CardiacROI_Adapter__cal", "B05__cal"),
        ("P03_vs_MatchedControlStageC", "P03_MultiStat_CardiacROI_Adapter__cal", "Control_MLP_Matched_P03_StageC__cal"),
        ("BestStageCLogReg_vs_C01LogReg", f"{sc_lr_mid}__cal", f"{l2_cl_id}__cal"),
        ("P03_vs_Metadata_M05", "P03_MultiStat_CardiacROI_Adapter__cal", "M05_Metadata_LogReg_Balanced__uncal"),
        ("OracleGTClinical_vs_B05", "ORACLE_GT_Clin_L2_LogReg_NOT_DEPLOYABLE__cal", "B05__cal"),
        ("B05_Cal_vs_B05_Uncal", "B05__cal", "B05__uncal"),
        ("P01_Cal_vs_P01_Uncal", "P01__cal", "P01__uncal"),
        ("P02_Cal_vs_P02_Uncal", "P02_SharedPhase_LowRank_C01__cal", "P02_SharedPhase_LowRank_C01__uncal"),
        ("P03_Cal_vs_P03_Uncal", "P03_MultiStat_CardiacROI_Adapter__cal", "P03_MultiStat_CardiacROI_Adapter__uncal"),
    ]
    stat_df = run_paired_statistical_comparisons(y, probs_for_stats, pairs, n_boot=10000, seed=42)
    stat_df.to_csv(res_dir / "statistical_comparisons.csv", index=False)

    print("\n=== STAGE F CALIBRATION SUMMARY (calibrated_R01) ===")
    print(
        cal_df[cal_df["calibration_state"] == "calibrated_R01"][
            ["model_id", "balanced_accuracy", "macro_f1", "macro_auroc", "nll", "brier_score", "ece_15", "adaptive_ece_15"]
        ].to_string(index=False)
    )
    print("\n=== STAGE H PAIRED STATISTICAL COMPARISONS ===")
    print(
        stat_df[
            ["comparison_id", "delta_bacc", "delta_bacc_ci_low", "delta_bacc_ci_high", "p_bacc_raw", "p_bacc_holm", "delta_nll", "p_nll_holm"]
        ].to_string(index=False)
    )
    print("[StageEFH] COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
