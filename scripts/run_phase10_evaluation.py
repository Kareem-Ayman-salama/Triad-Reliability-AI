"""End-to-end Phase 10 frozen external validation, domain shift, calibration, OOD, and selective prediction runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.manifest import compute_file_sha256, compute_preproc_config_sha256  # noqa: E402
from src.evaluation.calibration import holm_bonferroni_adjust  # noqa: E402
from src.evaluation.external_validation import (  # noqa: E402
    compute_classwise_ece,
    paired_metric_comparison_extended,
    reconstruct_baseline_r01_temperatures,
    run_frozen_model_inference,
    verify_all_phase10_checkpoints,
)
from src.evaluation.metrics import (  # noqa: E402
    bootstrap_patient_ci,
    compute_classification_and_calibration_metrics,
)
from src.evaluation.ood_detection import (  # noqa: E402
    compute_ood_scores,
    evaluate_ood_pair,
    fit_dev_ood_thresholds,
    paired_ood_auroc_comparison,
)
from src.evaluation.plotting_phase10 import generate_phase10_figures  # noqa: E402
from src.evaluation.selective_prediction import (  # noqa: E402
    evaluate_selective_prediction,
    fit_dev_confidence_quantiles,
)
from src.features.cache import _atomic_write_bytes  # noqa: E402
from src.models.baselines import CLASS_NAMES, LABEL_TO_IDX  # noqa: E402


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    _atomic_write_bytes(path, df.to_csv(index=False).encode("utf-8"))


def _resolve(path_arg: str | Path, root: Path) -> Path:
    p = Path(path_arg)
    return p if p.is_absolute() else (root / p)


def _load_and_verify_partition_archive(
    partition: str,
    manifest_df: pd.DataFrame,
    config: dict[str, Any],
    project_root: Path,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    c_cfg = config["cache"]
    part_info = c_cfg["partition_filenames"][partition]
    part_dir = _resolve(c_cfg["base_dir"], project_root) / partition
    npz_path = part_dir / part_info["npz"]
    json_path = part_dir / part_info["manifest"]
    if not npz_path.is_file() or not json_path.is_file():
        raise FileNotFoundError(f"Missing Phase 10 feature cache for {partition} under {part_dir}")

    meta = json.loads(json_path.read_text(encoding="utf-8"))
    if compute_file_sha256(npz_path) != str(meta["features_npz_sha256"]):
        raise ValueError(f"Feature archive SHA-256 mismatch for {partition}")
    if str(meta["checkpoint_sha256"]) != str(config["model"]["expected_checkpoint_sha256"]).lower():
        raise ValueError(f"Triad checkpoint SHA-256 mismatch in {partition} manifest")
    if str(meta["preproc_config_sha256"]) != compute_preproc_config_sha256(config):
        raise ValueError(f"Preprocessing config SHA-256 mismatch in {partition} manifest")
    if str(meta["cohort_manifest_sha256"]) != str(config["manifest"]["expected_sha256"]).lower():
        raise ValueError(f"Cohort manifest SHA-256 mismatch in {partition} manifest")

    sub_df = (
        manifest_df[
            (manifest_df["record_level"] == "INDIVIDUAL_PUBLIC_PID")
            & (manifest_df["inclusion_status"] == "INCLUDED")
            & (manifest_df["frozen_partition"] == partition)
        ]
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    archive: dict[str, np.ndarray] = {}
    with np.load(npz_path, allow_pickle=False) as data:
        for k in data.files:
            arr = np.asarray(data[k])
            if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
                raise ValueError(f"Non-finite values in {partition} archive array {k}")
            archive[k] = arr

    if [str(x) for x in archive["patient_id"].tolist()] != sub_df["patient_id"].astype(str).tolist():
        raise ValueError(f"Patient ordering mismatch in {partition} cache vs FINAL_COHORT_MANIFEST.csv")
    return archive, sub_df


def _build_dev_reference_predictions(
    config: dict[str, Any],
    recon_payload: dict[str, Any],
    project_root: Path,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Construct DEV_SEEN_POOL seed-level and 3-seed ensemble probs/logits without held-out data."""
    seeds = [int(s) for s in config["experiment"]["seeds"]]
    p9_oof = pd.read_csv(_resolve(config["inputs"]["phase9_oof"], project_root))
    out: dict[tuple[str, str], dict[str, Any]] = {}

    for model_id in ("B04", "B05"):
        df_m = pd.DataFrame(recon_payload["dev_oof_calibrated_records"][model_id])
        for mode in ("uncalibrated", "calibrated_R01"):
            prefix_p = "prob_uncal_" if mode == "uncalibrated" else "prob_cal_"
            prefix_z = "raw_logit_" if mode == "uncalibrated" else "cal_logit_"
            seed_probs: dict[int, np.ndarray] = {}
            seed_logits: dict[int, np.ndarray] = {}
            y_ref: np.ndarray | None = None
            pids_ref: list[str] | None = None
            for s in seeds:
                sub = df_m[df_m["seed"] == s].sort_values("patient_id")
                y_s = sub["true_label_idx"].to_numpy(dtype=np.int64)
                p_s = sub[[f"{prefix_p}NOR", f"{prefix_p}DCM", f"{prefix_p}HCM"]].to_numpy(dtype=np.float64)
                z_s = sub[[f"{prefix_z}NOR", f"{prefix_z}DCM", f"{prefix_z}HCM"]].to_numpy(dtype=np.float64)
                if y_ref is None:
                    y_ref = y_s
                    pids_ref = sub["patient_id"].astype(str).tolist()
                seed_probs[s] = p_s
                seed_logits[s] = z_s
            ens_probs = np.mean(np.stack([seed_probs[s] for s in seeds], axis=0), axis=0)
            ens_logits = np.mean(np.stack([seed_logits[s] for s in seeds], axis=0), axis=0)
            out[(model_id, mode)] = {
                "patient_ids": pids_ref,
                "y_true": y_ref,
                "seed_probs": seed_probs,
                "ens_probs": ens_probs,
                "ens_logits": ens_logits,
            }

    for model_id in ("P01", "A01"):
        df_m = p9_oof[p9_oof["model_id"] == model_id].copy()
        for mode in ("uncalibrated", "calibrated_R01"):
            seed_probs = {}
            seed_logits = {}
            y_ref = None
            pids_ref = None
            for s in seeds:
                sub = df_m[df_m["seed"] == s].sort_values("patient_id")
                y_s = sub["true_label_idx"].to_numpy(dtype=np.int64)
                if mode == "uncalibrated":
                    p_s = sub[["probability_NOR", "probability_DCM", "probability_HCM"]].to_numpy(dtype=np.float64)
                    z_s = sub[["logit_NOR", "logit_DCM", "logit_HCM"]].to_numpy(dtype=np.float64)
                else:
                    p_s = sub[["cal_prob_NOR", "cal_prob_DCM", "cal_prob_HCM"]].to_numpy(dtype=np.float64)
                    t_vec = sub["temperature_R01"].to_numpy(dtype=np.float64)[:, None]
                    z_s = sub[["logit_NOR", "logit_DCM", "logit_HCM"]].to_numpy(dtype=np.float64) / t_vec
                if y_ref is None:
                    y_ref = y_s
                    pids_ref = sub["patient_id"].astype(str).tolist()
                seed_probs[s] = p_s
                seed_logits[s] = z_s
            ens_probs = np.mean(np.stack([seed_probs[s] for s in seeds], axis=0), axis=0)
            ens_logits = np.mean(np.stack([seed_logits[s] for s in seeds], axis=0), axis=0)
            out[(model_id, mode)] = {
                "patient_ids": pids_ref,
                "y_true": y_ref,
                "seed_probs": seed_probs,
                "ens_probs": ens_probs,
                "ens_logits": ens_logits,
            }
    return out


def run_phase10_evaluation(
    *,
    config_path: str | Path = "configs/phase10_external_validation.yaml",
    project_root: Path = ROOT,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg_p = _resolve(config_path, project_root)
    config = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
    cfg_sha = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()

    results_dir = _resolve(config["outputs"]["results_dir"], project_root)
    figures_dir = _resolve(config["outputs"]["figures_dir"], project_root)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify immutable manifest & Step 1/3 prerequisite integrity artifacts
    manifest_path = _resolve(config["manifest"]["path"], project_root)
    if compute_file_sha256(manifest_path) != str(config["manifest"]["expected_sha256"]).lower():
        raise ValueError("FINAL_COHORT_MANIFEST.csv SHA-256 mismatch.")
    manifest_df = pd.read_csv(manifest_path, keep_default_na=False)
    for req_pre in ("cohort_integrity_summary.csv", "historical_exposure_analysis.csv", "feature_extraction_summary.csv"):
        if not (results_dir / req_pre).is_file():
            raise FileNotFoundError(f"Missing prerequisite Phase 10 artifact: {results_dir / req_pre}")

    # 2. Verify all 48 Phase 8/9 checkpoints
    print("[Phase10 Eval] Verifying all 48 locked checkpoints (B04, B05, P01, A01)...", flush=True)
    verified_ckpts = verify_all_phase10_checkpoints(config, project_root)

    # 3. Deterministically reconstruct R01 temperatures for B04/B05 strictly from DEV_SEEN_POOL
    print("[Phase10 Eval] Reconstructing B04/B05 R01 temperatures strictly on DEV_SEEN_POOL...", flush=True)
    recon_payload, temp_map = reconstruct_baseline_r01_temperatures(
        config,
        project_root,
        save_json_path=results_dir / "dev_r01_calibration_reconstruction.json",
    )
    dev_refs = _build_dev_reference_predictions(config, recon_payload, project_root)

    # 4. Fit OOD and Selective thresholds STRICTLY on DEV_SEEN_POOL OOF ensemble scores
    ood_targets = tuple(float(t) for t in config["ood_detection"]["dev_id_acceptance_targets"])
    sel_targets = tuple(float(t) for t in config["selective_prediction"]["dev_coverage_targets"])
    target_coverages = tuple(float(t) for t in config["selective_prediction"]["target_coverages"])
    fixed_conf_thrs = tuple(float(t) for t in config["selective_prediction"]["fixed_confidence_thresholds"])
    ece_bins = int(config["experiment"]["ece_bins"])
    n_boot = int(config["experiment"]["bootstrap_resamples"])
    b_seed = int(config["experiment"]["bootstrap_seed"])
    seeds = [int(s) for s in config["experiment"]["seeds"]]
    models_list = list(config["candidates"].keys())  # ["B04", "B05", "P01", "A01"]

    dev_ood_thresholds: dict[tuple[str, str], dict[str, dict[float, float]]] = {}
    dev_conf_thresholds: dict[tuple[str, str], dict[float, float]] = {}
    for m_id in models_list:
        for mode in ("uncalibrated", "calibrated_R01"):
            ref = dev_refs[(m_id, mode)]
            sc = compute_ood_scores(ref["ens_probs"], ref["ens_logits"])
            dev_ood_thresholds[(m_id, mode)] = {
                s_name: fit_dev_ood_thresholds(s_vals, ood_targets) for s_name, s_vals in sc.items()
            }
            dev_conf_thresholds[(m_id, mode)] = fit_dev_confidence_quantiles(ref["ens_probs"], sel_targets)

    # 5. Load verified Phase 10 held-out caches & run frozen inference
    heldout_parts = list(config["manifest"]["allowed_heldout_partitions"])
    id_cohorts = ["TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE"]
    caches: dict[str, tuple[dict[str, np.ndarray], pd.DataFrame]] = {}
    for part in heldout_parts:
        caches[part] = _load_and_verify_partition_archive(part, manifest_df, config, project_root)

    inference_store: dict[tuple[str, str], dict[str, Any]] = {}
    pred_rows: list[dict[str, Any]] = []
    for part in heldout_parts:
        archive, meta_df = caches[part]
        for m_id in models_list:
            inf = run_frozen_model_inference(m_id, archive, config, temp_map, project_root)
            inference_store[(part, m_id)] = inf

            for mode in ("uncalibrated", "calibrated_R01"):
                probs = inf["ens_probs_uncal"] if mode == "uncalibrated" else inf["ens_probs_cal"]
                logits = inf["ens_raw_logits"] if mode == "uncalibrated" else inf["ens_cal_logits"]
                ood_sc = compute_ood_scores(probs, logits)
                pred_idx = np.argmax(probs, axis=1)
                max_p = np.max(probs, axis=1)
                for i, rec in enumerate(meta_df.to_dict(orient="records")):
                    true_path = str(rec["official_pathology"])
                    pred_lbl = CLASS_NAMES[int(pred_idx[i])]
                    is_id = part in id_cohorts
                    pred_rows.append(
                        {
                            "patient_id": str(rec["patient_id"]),
                            "dataset": str(rec["dataset"]),
                            "frozen_partition": part,
                            "official_challenge_split": str(rec["official_challenge_split"]),
                            "vendor_code": str(rec["vendor_code"]),
                            "clinical_center": str(rec["clinical_center"]),
                            "official_pathology": true_path,
                            "exposure_history": str(rec["exposure_history"]),
                            "phase4_sample_exposed": str(rec["phase4_sample_exposed"]).lower() == "true",
                            "untouched_pixel_slice": str(rec["untouched_pixel_slice"]).lower() == "true",
                            "untouched_strict_no_header_slice": str(rec["untouched_strict_no_header_slice"]).lower() == "true",
                            "model_id": m_id,
                            "calibration_mode": mode,
                            "mean_temperature_r01": float(inf["mean_temperature"]) if mode == "calibrated_R01" else 1.0,
                            "predicted_label": pred_lbl,
                            "is_correct": bool(pred_lbl == true_path) if is_id else False,
                            "probability_NOR": float(probs[i, 0]),
                            "probability_DCM": float(probs[i, 1]),
                            "probability_HCM": float(probs[i, 2]),
                            "max_probability": float(max_p[i]),
                            "mean_logit_NOR": float(logits[i, 0]),
                            "mean_logit_DCM": float(logits[i, 1]),
                            "mean_logit_HCM": float(logits[i, 2]),
                            "msp_ood": float(ood_sc["msp_ood"][i]),
                            "predictive_entropy": float(ood_sc["predictive_entropy"][i]),
                            "neg_energy_ood": float(ood_sc["neg_energy_ood"][i]),
                        }
                    )

    patient_preds_df = pd.DataFrame(pred_rows)
    if len(patient_preds_df) != 315 * len(models_list) * 2:
        raise ValueError(f"Expected 2520 prediction rows, got {len(patient_preds_df)}")

    # 6. Classification Metrics (per-seed & ensemble, full & untouched sensitivity slices)
    ext_seed_rows: list[dict[str, Any]] = []
    ext_summary_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    cal_rows: list[dict[str, Any]] = []
    shift_rows: list[dict[str, Any]] = []
    sel_rows: list[dict[str, Any]] = []

    # First append DEV_SEEN_POOL calibration baseline rows
    for m_id in models_list:
        for mode in ("uncalibrated", "calibrated_R01"):
            ref = dev_refs[(m_id, mode)]
            y_dev = ref["y_true"]
            seed_m_list = [
                compute_classification_and_calibration_metrics(y_dev, ref["seed_probs"][s], ece_bins=ece_bins)
                for s in seeds
            ]
            ens_m = compute_classification_and_calibration_metrics(y_dev, ref["ens_probs"], ece_bins=ece_bins)
            c_ece = compute_classwise_ece(y_dev, ref["ens_probs"], n_bins=ece_bins)
            mean_t = float(np.mean(list(temp_map[m_id].values()))) if mode == "calibrated_R01" else 1.0
            cal_rows.append(
                {
                    "cohort": "DEV_SEEN_POOL",
                    "slice_name": "dev_3seed_oof",
                    "n_patients": int(len(y_dev)),
                    "model_id": m_id,
                    "calibration_mode": mode,
                    "mean_temperature_r01": mean_t,
                    "seed_mean_nll": float(np.mean([r["nll"] for r in seed_m_list])),
                    "seed_mean_brier": float(np.mean([r["brier_score"] for r in seed_m_list])),
                    "seed_mean_ece": float(np.mean([r["ece"] for r in seed_m_list])),
                    "ens_nll": float(ens_m["nll"]),
                    "ens_brier_score": float(ens_m["brier_score"]),
                    "ens_ece": float(ens_m["ece"]),
                    **c_ece,
                }
            )

    dedup_exclusions = set(config["manifest"].get("known_upstream_duplicate_exclusions_for_dedup_slice", []))

    for part in id_cohorts:
        _, meta_df = caches[part]
        y_full = np.asarray([LABEL_TO_IDX[p] for p in meta_df["official_pathology"]], dtype=np.int64)
        is_dedup = (~meta_df["patient_id"].astype(str).isin(dedup_exclusions)).to_numpy()
        is_untouched_strict = (meta_df["untouched_strict_no_header_slice"].astype(str).str.lower() == "true").to_numpy()
        slices: list[tuple[str, np.ndarray]] = [
            ("full_cohort", np.ones(len(meta_df), dtype=bool)),
            ("untouched_pixel_slice", (meta_df["untouched_pixel_slice"].astype(str).str.lower() == "true").to_numpy()),
            ("untouched_strict_no_header_slice", is_untouched_strict),
        ]
        if part == "EXT_ACDC_CORE":
            slices.append(("official_test_n30", (meta_df["official_challenge_split"] == "official_test").to_numpy()))
        if not is_dedup.all():
            slices.append(("deduplicated_unique", is_dedup))
            slices.append(("untouched_deduplicated", is_dedup & is_untouched_strict))

        for m_id in models_list:
            inf = inference_store[(part, m_id)]
            mean_t = float(inf["mean_temperature"])
            for mode in ("uncalibrated", "calibrated_R01"):
                s_probs_dict = inf["seed_probs_uncal"] if mode == "uncalibrated" else inf["seed_probs_cal"]
                ens_probs_full = inf["ens_probs_uncal"] if mode == "uncalibrated" else inf["ens_probs_cal"]

                # Per-seed results on full cohort
                seed_metrics: list[dict[str, Any]] = []
                for s in seeds:
                    sm = compute_classification_and_calibration_metrics(y_full, s_probs_dict[s], ece_bins=ece_bins)
                    seed_metrics.append(sm)
                    ext_seed_rows.append(
                        {
                            "cohort": part,
                            "model_id": m_id,
                            "calibration_mode": mode,
                            "seed": s,
                            "n_patients": int(len(y_full)),
                            "balanced_accuracy": float(sm["balanced_accuracy"]),
                            "macro_f1": float(sm["macro_f1"]),
                            "accuracy": float(sm["accuracy"]),
                            "macro_auroc": float(sm["macro_auroc"]),
                            "macro_auprc": float(sm["macro_auprc"]),
                            "mcc": float(sm["mcc"]),
                            "nll": float(sm["nll"]),
                            "brier_score": float(sm["brier_score"]),
                            "ece": float(sm["ece"]),
                        }
                    )

                for slice_name, mask in slices:
                    y_sl = y_full[mask]
                    p_sl = ens_probs_full[mask]
                    ens_m = compute_classification_and_calibration_metrics(y_sl, p_sl, ece_bins=ece_bins)
                    boot = bootstrap_patient_ci(y_sl, p_sl, n_resamples=n_boot, seed=b_seed, ece_bins=ece_bins)

                    # Seed mean & std on same slice
                    sl_seed_vals = [
                        compute_classification_and_calibration_metrics(y_sl, s_probs_dict[s][mask], ece_bins=ece_bins)
                        for s in seeds
                    ]

                    row_sum = {
                        "cohort": part,
                        "slice_name": slice_name,
                        "n_patients": int(len(y_sl)),
                        "model_id": m_id,
                        "calibration_mode": mode,
                        "trainable_params": int(config["candidates"][m_id]["trainable_params"]),
                        "mean_temperature_r01": mean_t if mode == "calibrated_R01" else 1.0,
                        "seed_bacc_mean": float(np.mean([r["balanced_accuracy"] for r in sl_seed_vals])),
                        "seed_bacc_std": float(np.std([r["balanced_accuracy"] for r in sl_seed_vals], ddof=1)),
                        "seed_macro_f1_mean": float(np.mean([r["macro_f1"] for r in sl_seed_vals])),
                        "seed_macro_f1_std": float(np.std([r["macro_f1"] for r in sl_seed_vals], ddof=1)),
                        "seed_macro_auroc_mean": float(np.mean([r["macro_auroc"] for r in sl_seed_vals])),
                        "seed_macro_auroc_std": float(np.std([r["macro_auroc"] for r in sl_seed_vals], ddof=1)),
                        "ens_balanced_accuracy": float(ens_m["balanced_accuracy"]),
                        "bacc_ci_low": float(boot["balanced_accuracy"]["ci_low_95"]),
                        "bacc_ci_high": float(boot["balanced_accuracy"]["ci_high_95"]),
                        "ens_macro_f1": float(ens_m["macro_f1"]),
                        "macro_f1_ci_low": float(boot["macro_f1"]["ci_low_95"]),
                        "macro_f1_ci_high": float(boot["macro_f1"]["ci_high_95"]),
                        "ens_accuracy": float(ens_m["accuracy"]),
                        "ens_macro_auroc": float(ens_m["macro_auroc"]),
                        "auroc_ci_low": float(boot["macro_auroc"]["ci_low_95"]),
                        "auroc_ci_high": float(boot["macro_auroc"]["ci_high_95"]),
                        "ens_macro_auprc": float(ens_m["macro_auprc"]),
                        "ens_mcc": float(ens_m["mcc"]),
                        "ens_nll": float(ens_m["nll"]),
                        "nll_ci_low": float(boot["nll"]["ci_low_95"]),
                        "nll_ci_high": float(boot["nll"]["ci_high_95"]),
                        "ens_brier_score": float(ens_m["brier_score"]),
                        "ens_ece": float(ens_m["ece"]),
                        "ece_ci_low": float(boot["ece"]["ci_low_95"]),
                        "ece_ci_high": float(boot["ece"]["ci_high_95"]),
                        "confusion_matrix": json.dumps(ens_m["confusion_matrix"]),
                    }
                    ext_summary_rows.append(row_sum)

                    if slice_name in ("full_cohort", "untouched_strict_no_header_slice"):
                        c_ece = compute_classwise_ece(y_sl, p_sl, n_bins=ece_bins)
                        cal_rows.append(
                            {
                                "cohort": part,
                                "slice_name": slice_name,
                                "n_patients": int(len(y_sl)),
                                "model_id": m_id,
                                "calibration_mode": mode,
                                "mean_temperature_r01": mean_t if mode == "calibrated_R01" else 1.0,
                                "seed_mean_nll": float(np.mean([r["nll"] for r in sl_seed_vals])),
                                "seed_mean_brier": float(np.mean([r["brier_score"] for r in sl_seed_vals])),
                                "seed_mean_ece": float(np.mean([r["ece"] for r in sl_seed_vals])),
                                "ens_nll": float(ens_m["nll"]),
                                "ens_brier_score": float(ens_m["brier_score"]),
                                "ens_ece": float(ens_m["ece"]),
                                **c_ece,
                            }
                        )

                    for cname, pc in ens_m["per_class"].items():
                        per_class_rows.append(
                            {
                                "cohort": part,
                                "slice_name": slice_name,
                                "model_id": m_id,
                                "calibration_mode": mode,
                                "class_name": cname,
                                **pc,
                            }
                        )

                # Domain shift delta vs DEV_SEEN_POOL (full cohort)
                dev_ref = dev_refs[(m_id, mode)]
                y_d = dev_ref["y_true"]
                dev_ens_m = compute_classification_and_calibration_metrics(y_d, dev_ref["ens_probs"], ece_bins=ece_bins)
                dev_seed_m = [
                    compute_classification_and_calibration_metrics(y_d, dev_ref["seed_probs"][s], ece_bins=ece_bins)
                    for s in seeds
                ]
                co_full_m = compute_classification_and_calibration_metrics(y_full, ens_probs_full, ece_bins=ece_bins)
                shift_rows.append(
                    {
                        "cohort": part,
                        "model_id": m_id,
                        "calibration_mode": mode,
                        "dev_n": int(len(y_d)),
                        "cohort_n": int(len(y_full)),
                        "dev_seed_bacc_mean": float(np.mean([r["balanced_accuracy"] for r in dev_seed_m])),
                        "cohort_seed_bacc_mean": float(np.mean([r["balanced_accuracy"] for r in seed_metrics])),
                        "delta_seed_bacc": float(np.mean([r["balanced_accuracy"] for r in seed_metrics]) - np.mean([r["balanced_accuracy"] for r in dev_seed_m])),
                        "dev_ens_bacc": float(dev_ens_m["balanced_accuracy"]),
                        "cohort_ens_bacc": float(co_full_m["balanced_accuracy"]),
                        "delta_ens_bacc": float(co_full_m["balanced_accuracy"] - dev_ens_m["balanced_accuracy"]),
                        "dev_ens_macro_f1": float(dev_ens_m["macro_f1"]),
                        "cohort_ens_macro_f1": float(co_full_m["macro_f1"]),
                        "delta_ens_macro_f1": float(co_full_m["macro_f1"] - dev_ens_m["macro_f1"]),
                        "dev_ens_auroc": float(dev_ens_m["macro_auroc"]),
                        "cohort_ens_auroc": float(co_full_m["macro_auroc"]),
                        "delta_ens_auroc": float(co_full_m["macro_auroc"] - dev_ens_m["macro_auroc"]),
                        "dev_ens_nll": float(dev_ens_m["nll"]),
                        "cohort_ens_nll": float(co_full_m["nll"]),
                        "delta_ens_nll": float(co_full_m["nll"] - dev_ens_m["nll"]),
                        "dev_ens_ece": float(dev_ens_m["ece"]),
                        "cohort_ens_ece": float(co_full_m["ece"]),
                        "delta_ens_ece": float(co_full_m["ece"] - dev_ens_m["ece"]),
                        "aggregation_note": config["prediction_policy"]["dev_vs_heldout_amendment_note"],
                    }
                )

                # Selective prediction on full ID cohort
                sel_res = evaluate_selective_prediction(
                    y_full,
                    ens_probs_full,
                    dev_conf_thresholds=dev_conf_thresholds[(m_id, mode)],
                    target_coverages=target_coverages,
                    fixed_thresholds=fixed_conf_thrs,
                    n_resamples=n_boot,
                    seed=b_seed,
                )
                for op in sel_res["operating_points"]:
                    sel_rows.append(
                        {
                            "cohort": part,
                            "model_id": m_id,
                            "calibration_mode": mode,
                            "n_patients": int(len(y_full)),
                            "aurc": float(sel_res["aurc"]),
                            "aurc_ci_low": float(sel_res["aurc_ci_low"]),
                            "aurc_ci_high": float(sel_res["aurc_ci_high"]),
                            "oracle_aurc": float(sel_res["oracle_aurc"]),
                            "e_aurc": float(sel_res["e_aurc"]),
                            "e_aurc_ci_low": float(sel_res["e_aurc_ci_low"]),
                            "e_aurc_ci_high": float(sel_res["e_aurc_ci_high"]),
                            **op,
                        }
                    )

    # 7. OOD Detection Evaluation across source-matched & sensitivity pairs
    ood_rows: list[dict[str, Any]] = []
    ood_scores_by_pair: dict[tuple[str, str, str, str], tuple[np.ndarray, np.ndarray]] = {}
    for m_id in models_list:
        for mode in ("uncalibrated", "calibrated_R01"):
            sub_m = patient_preds_df[(patient_preds_df["model_id"] == m_id) & (patient_preds_df["calibration_mode"] == mode)]
            pair_defs = [
                ("MNM_TEST_SEEN_VS_MNM_OOD", sub_m[sub_m["frozen_partition"] == "TEST_SEEN"], sub_m[(sub_m["frozen_partition"] == "OOD_NOVEL_PATH") & (sub_m["dataset"] == "M&Ms")]),
                ("MNM_ALL_ID_VS_MNM_OOD", sub_m[sub_m["frozen_partition"].isin(["TEST_SEEN", "TEST_UNSEEN_VENDOR"])], sub_m[(sub_m["frozen_partition"] == "OOD_NOVEL_PATH") & (sub_m["dataset"] == "M&Ms")]),
                ("ACDC_CORE_VS_ACDC_OOD", sub_m[sub_m["frozen_partition"] == "EXT_ACDC_CORE"], sub_m[(sub_m["frozen_partition"] == "OOD_NOVEL_PATH") & (sub_m["dataset"] == "ACDC")]),
                ("ALL_HELDOUT_ID_VS_ALL_OOD", sub_m[sub_m["frozen_partition"].isin(id_cohorts)], sub_m[sub_m["frozen_partition"] == "OOD_NOVEL_PATH"]),
                ("ACDC_UNTOUCHED_81_VS_56", sub_m[(sub_m["frozen_partition"] == "EXT_ACDC_CORE") & (sub_m["untouched_strict_no_header_slice"])], sub_m[(sub_m["frozen_partition"] == "OOD_NOVEL_PATH") & (sub_m["dataset"] == "ACDC") & (sub_m["untouched_strict_no_header_slice"])]),
                ("MNM_UNTOUCHED_91_VS_61", sub_m[(sub_m["frozen_partition"].isin(["TEST_SEEN", "TEST_UNSEEN_VENDOR"])) & (sub_m["untouched_strict_no_header_slice"])], sub_m[(sub_m["frozen_partition"] == "OOD_NOVEL_PATH") & (sub_m["dataset"] == "M&Ms") & (sub_m["untouched_strict_no_header_slice"])]),
                ("ACDC_CORE_DEDUP_89_VS_59", sub_m[(sub_m["frozen_partition"] == "EXT_ACDC_CORE") & (~sub_m["patient_id"].isin(dedup_exclusions))], sub_m[(sub_m["frozen_partition"] == "OOD_NOVEL_PATH") & (sub_m["dataset"] == "ACDC") & (~sub_m["patient_id"].isin(dedup_exclusions))]),
            ]
            for pair_id, df_id, df_ood in pair_defs:
                for score_name in ("msp_ood", "predictive_entropy", "neg_energy_ood"):
                    s_id = df_id[score_name].to_numpy(dtype=np.float64)
                    s_ood = df_ood[score_name].to_numpy(dtype=np.float64)
                    ood_scores_by_pair[(pair_id, m_id, mode, score_name)] = (s_id, s_ood)
                    res_o = evaluate_ood_pair(
                        s_id,
                        s_ood,
                        dev_ood_thresholds[(m_id, mode)][score_name],
                        n_resamples=n_boot,
                        seed=b_seed,
                    )
                    thr95 = next(t for t in res_o["threshold_results"] if abs(t["dev_id_accept_target"] - 0.95) < 1e-6)
                    thr90 = next(t for t in res_o["threshold_results"] if abs(t["dev_id_accept_target"] - 0.90) < 1e-6)
                    ood_rows.append(
                        {
                            "pair_id": pair_id,
                            "model_id": m_id,
                            "calibration_mode": mode,
                            "score_name": score_name,
                            "n_id": res_o["n_id"],
                            "n_ood": res_o["n_ood"],
                            "ood_auroc": res_o["ood_auroc"],
                            "ood_auroc_ci_low": res_o["ood_auroc_ci_low"],
                            "ood_auroc_ci_high": res_o["ood_auroc_ci_high"],
                            "ood_auprc": res_o["ood_auprc"],
                            "fpr_at_95_tpr": res_o["fpr_at_95_tpr"],
                            "id_score_mean": res_o["id_score_mean"],
                            "ood_score_mean": res_o["ood_score_mean"],
                            "dev90_threshold": thr90["threshold_val"],
                            "dev90_id_accept_rate": thr90["id_acceptance_rate"],
                            "dev90_ood_reject_rate": thr90["ood_rejection_rate"],
                            "dev95_threshold": thr95["threshold_val"],
                            "dev95_id_accept_rate": thr95["id_acceptance_rate"],
                            "dev95_ood_reject_rate": thr95["ood_rejection_rate"],
                        }
                    )

    # 8. Paired Statistical Comparisons with Holm-Bonferroni correction across secondary tests
    paired_rows: list[dict[str, Any]] = []
    for part in id_cohorts:
        _, meta_df = caches[part]
        y_full = np.asarray([LABEL_TO_IDX[p] for p in meta_df["official_pathology"]], dtype=np.int64)
        for mode in ("uncalibrated", "calibrated_R01"):
            k_prob = "ens_probs_uncal" if mode == "uncalibrated" else "ens_probs_cal"
            for comp_id, tier, m_a, m_b in [
                ("P01_vs_B05", "Primary", "B05", "P01"),
                ("A01_vs_B05", "Secondary", "B05", "A01"),
                ("P01_vs_B04", "Secondary", "B04", "P01"),
            ]:
                cmp_res = paired_metric_comparison_extended(
                    y_full,
                    inference_store[(part, m_a)][k_prob],
                    inference_store[(part, m_b)][k_prob],
                    n_resamples=n_boot,
                    seed=b_seed,
                    ece_bins=ece_bins,
                )
                for m_name, vals in cmp_res["metrics"].items():
                    paired_rows.append(
                        {
                            "cohort": part,
                            "calibration_mode": mode,
                            "comparison_id": comp_id,
                            "tier": tier,
                            "model_a": m_a,
                            "model_b": m_b,
                            "metric": m_name,
                            **vals,
                            "mcnemar_b_better_a_wrong": cmp_res["mcnemar_b_better_a_wrong"],
                            "mcnemar_a_better_b_wrong": cmp_res["mcnemar_a_better_b_wrong"],
                            "mcnemar_p_value": cmp_res["mcnemar_p_value"],
                        }
                    )

        # R01 vs Uncalibrated per model
        for m_id in models_list:
            cmp_cal = paired_metric_comparison_extended(
                y_full,
                inference_store[(part, m_id)]["ens_probs_uncal"],
                inference_store[(part, m_id)]["ens_probs_cal"],
                n_resamples=n_boot,
                seed=b_seed,
                ece_bins=ece_bins,
            )
            for m_name, vals in cmp_cal["metrics"].items():
                paired_rows.append(
                    {
                        "cohort": part,
                        "calibration_mode": "R01_vs_Uncalibrated",
                        "comparison_id": f"{m_id}_R01_vs_Uncal",
                        "tier": "Secondary",
                        "model_a": f"{m_id}_uncal",
                        "model_b": f"{m_id}_R01",
                        "metric": m_name,
                        **vals,
                        "mcnemar_b_better_a_wrong": cmp_cal["mcnemar_b_better_a_wrong"],
                        "mcnemar_a_better_b_wrong": cmp_cal["mcnemar_a_better_b_wrong"],
                        "mcnemar_p_value": cmp_cal["mcnemar_p_value"],
                    }
                )

    paired_df = pd.DataFrame(paired_rows)
    # Apply Holm-Bonferroni per (calibration_mode, metric) family across secondary tests, plus primary raw p
    paired_df["holm_p_value"] = paired_df["p_value"].astype(float)
    sec_mask = paired_df["tier"] == "Secondary"
    for (cal_m, met), grp in paired_df[sec_mask].groupby(["calibration_mode", "metric"]):
        adj = holm_bonferroni_adjust(grp["p_value"].tolist())
        paired_df.loc[grp.index, "holm_p_value"] = adj

    # Paired OOD P01 vs B05 summary check stored in execution JSON
    ood_cmp_summary: dict[str, Any] = {}
    for pair_id in ("ACDC_CORE_VS_ACDC_OOD", "ALL_HELDOUT_ID_VS_ALL_OOD"):
        for sc_name in ("predictive_entropy", "msp_ood"):
            b_id, b_ood = ood_scores_by_pair[(pair_id, "B05", "calibrated_R01", sc_name)]
            p_id, p_ood = ood_scores_by_pair[(pair_id, "P01", "calibrated_R01", sc_name)]
            ood_cmp_summary[f"{pair_id}__{sc_name}__P01_vs_B05_R01"] = paired_ood_auroc_comparison(
                b_id, b_ood, p_id, p_ood, n_resamples=n_boot, seed=b_seed
            )

    # 9. Save CSV tables
    ext_seed_df = pd.DataFrame(ext_seed_rows)
    ext_summary_df = pd.DataFrame(ext_summary_rows)
    shift_df = pd.DataFrame(shift_rows)
    cal_df = pd.DataFrame(cal_rows)
    ood_df = pd.DataFrame(ood_rows)
    sel_df = pd.DataFrame(sel_rows)
    per_class_df = pd.DataFrame(per_class_rows)

    _write_csv(ext_seed_df, results_dir / "external_validation_results.csv")
    _write_csv(ext_summary_df, results_dir / "external_validation_summary.csv")
    _write_csv(patient_preds_df, results_dir / "patient_predictions.csv")
    _write_csv(shift_df, results_dir / "domain_shift_analysis.csv")
    _write_csv(cal_df, results_dir / "calibration_results.csv")
    _write_csv(ood_df, results_dir / "ood_detection_results.csv")
    _write_csv(sel_df, results_dir / "selective_prediction_results.csv")
    _write_csv(per_class_df, results_dir / "per_class_metrics.csv")
    _write_csv(paired_df, results_dir / "paired_statistical_comparison.csv")

    # 10. Generate all 10 publication figures (PNG 300 DPI + SVG)
    print("[Phase10 Eval] Generating 10 publication figures (PNG 300 DPI + SVG)...", flush=True)
    fig_files = generate_phase10_figures(
        summary_df=ext_summary_df,
        shift_df=shift_df,
        per_class_df=per_class_df,
        patient_preds_df=patient_preds_df,
        ood_df=ood_df,
        selective_df=sel_df,
        paired_df=paired_df,
        figures_dir=figures_dir,
    )

    elapsed = round(time.perf_counter() - t0, 4)

    # Assess scientific outcome strictly against pre-registered primary endpoint P01 vs B05 (+R01)
    p01_vs_b05_cal = paired_df[
        (paired_df["comparison_id"] == "P01_vs_B05")
        & (paired_df["calibration_mode"] == "calibrated_R01")
        & (paired_df["metric"] == "balanced_accuracy")
    ].set_index("cohort")

    exec_summary = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "phase_id": config["experiment"]["phase_id"],
        "protocol_version": config["experiment"]["protocol_version"],
        "config_sha256": cfg_sha,
        "manifest_sha256": str(config["manifest"]["expected_sha256"]).lower(),
        "dev_features_npz_sha256": str(config["inputs"]["expected_dev_features_npz_sha256"]).lower(),
        "kaggle_gpu_status": config["experiment"]["kaggle_gpu_status"],
        "verified_checkpoints_count": sum(len(v) for v in verified_ckpts.values()),
        "r01_reconstruction_max_inner_bacc_diff": recon_payload["max_inner_bacc_diff"],
        "r01_reconstruction_max_inner_nll_diff": recon_payload["max_inner_nll_diff"],
        "mean_temperatures_r01": recon_payload["mean_temperatures"],
        "patient_prediction_rows": int(len(patient_preds_df)),
        "unique_heldout_patients": int(patient_preds_df["patient_id"].nunique()),
        "known_upstream_duplicate_exclusions": sorted(dedup_exclusions),
        "cross_partition_duplicates_count": 0,
        "figure_files_generated": len(fig_files),
        "p01_vs_b05_calibrated_bacc_by_cohort": {
            c: {
                "delta": round(float(p01_vs_b05_cal.loc[c, "point_diff"]), 4),
                "ci95": [round(float(p01_vs_b05_cal.loc[c, "ci_low_95"]), 4), round(float(p01_vs_b05_cal.loc[c, "ci_high_95"]), 4)],
                "p_value": round(float(p01_vs_b05_cal.loc[c, "p_value"]), 4),
            }
            for c in id_cohorts
        },
        "ood_p01_vs_b05_calibrated": ood_cmp_summary,
        "total_eval_wall_sec": elapsed,
    }
    _atomic_write_bytes(
        results_dir / "phase10_execution_summary.json",
        json.dumps(exec_summary, indent=2).encode("utf-8"),
    )
    print(f"[Phase10 Eval] COMPLETED in {elapsed}s.", flush=True)
    return exec_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Phase 10 external validation evaluation.")
    parser.add_argument("--config", default="configs/phase10_external_validation.yaml")
    args = parser.parse_args()
    summary = run_phase10_evaluation(config_path=args.config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
