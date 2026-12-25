"""Artifact completeness, immutable hashes, patient accounting, and metric parity tests for Phase 10."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.manifest import compute_file_sha256
from src.evaluation.metrics import compute_classification_and_calibration_metrics
from src.models.baselines import LABEL_TO_IDX

ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = ROOT / "configs" / "phase10_external_validation.yaml"

REQUIRED_RESULTS = (
    "cohort_integrity_summary.csv",
    "historical_exposure_analysis.csv",
    "feature_extraction_summary.csv",
    "external_validation_results.csv",
    "external_validation_summary.csv",
    "patient_predictions.csv",
    "domain_shift_analysis.csv",
    "calibration_results.csv",
    "ood_detection_results.csv",
    "selective_prediction_results.csv",
    "per_class_metrics.csv",
    "paired_statistical_comparison.csv",
    "phase10_execution_summary.json",
)

REQUIRED_FIG_STEMS = (
    "fig01_cohort_performance_comparison",
    "fig02_external_confusion_matrices",
    "fig03_generalization_degradation",
    "fig04_per_class_shift_performance",
    "fig05_roc_pr_curves",
    "fig06_calibration_reliability_diagrams",
    "fig07_ood_detection_curves",
    "fig08_confidence_distributions",
    "fig09_risk_coverage_curves",
    "fig10_paired_differences_forest",
)


def test_p10_art_01_required_files_figures_and_immutable_hashes() -> None:
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    results_dir = ROOT / cfg["outputs"]["results_dir"]
    figures_dir = ROOT / cfg["outputs"]["figures_dir"]

    for fname in REQUIRED_RESULTS:
        p = results_dir / fname
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty Phase 10 result: {p}"

    for stem in REQUIRED_FIG_STEMS:
        for ext in (".png", ".svg"):
            fp = figures_dir / f"{stem}{ext}"
            assert fp.is_file() and fp.stat().st_size > 0, f"Missing or empty Phase 10 figure: {fp}"

    # Immutable Phase 5 & Phase 7 hashes remain intact
    assert compute_file_sha256(ROOT / cfg["manifest"]["path"]) == str(cfg["manifest"]["expected_sha256"]).lower()
    assert compute_file_sha256(ROOT / cfg["inputs"]["dev_features_npz"]) == str(
        cfg["inputs"]["expected_dev_features_npz_sha256"]
    ).lower()

    # Zero forbidden _gt files in Phase 10 raw folders
    for raw_key in ("mnms_raw_dir", "acdc_raw_dir"):
        raw_d = ROOT / cfg["data_acquisition"][raw_key]
        assert list(raw_d.rglob("*_gt.nii*")) == []


def test_p10_art_02_patient_accounting_exposure_and_metric_parity() -> None:
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    results_dir = ROOT / cfg["outputs"]["results_dir"]
    man_df = pd.read_csv(ROOT / cfg["manifest"]["path"], keep_default_na=False)

    dev_pids = set(man_df[man_df["frozen_partition"] == "DEV_SEEN_POOL"]["patient_id"].astype(str))
    preds_df = pd.read_csv(results_dir / "patient_predictions.csv", keep_default_na=False)
    sum_df = pd.read_csv(results_dir / "external_validation_summary.csv")
    feat_df = pd.read_csv(results_dir / "feature_extraction_summary.csv")
    integ_df = pd.read_csv(results_dir / "cohort_integrity_summary.csv")
    exec_json = json.loads((results_dir / "phase10_execution_summary.json").read_text(encoding="utf-8"))

    assert exec_json["kaggle_gpu_status"] == "UNVERIFIED"
    assert len(preds_df) == 315 * 4 * 2
    assert preds_df["patient_id"].nunique() == 315
    assert set(preds_df["patient_id"].astype(str)) & dev_pids == set()

    assert int(feat_df["valid_patients"].sum()) == 315
    assert int(feat_df["valid_volumes"].sum()) == 630
    assert (feat_df["nan_or_inf_count"] == 0).all()
    assert (integ_df["raw_sha256_duplicates"] == 0).all()
    assert (integ_df["within_patient_ed_eq_es_duplicates"] == 0).all()
    assert (integ_df["cross_partition_duplicates"] == 0).all()
    assert (integ_df["dev_vs_heldout_duplicates"] == 0).all()
    assert (integ_df["cross_dataset_duplicates"] == 0).all()

    # Ensure OOD_NOVEL_PATH is isolated out of classification summaries
    assert set(sum_df["cohort"].unique()) == {"TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE"}
    dedup_rows = sum_df[(sum_df["cohort"] == "EXT_ACDC_CORE") & (sum_df["slice_name"] == "deduplicated_unique")]
    assert len(dedup_rows) == 8 and (dedup_rows["n_patients"] == 89).all()

    ood_df = pd.read_csv(results_dir / "ood_detection_results.csv")
    assert "ACDC_CORE_DEDUP_89_VS_59" in set(ood_df["pair_id"].unique())

    # Recompute metrics from patient_predictions.csv and confirm exact parity with external_validation_summary.csv
    p_cols = ["probability_NOR", "probability_DCM", "probability_HCM"]
    p_mat = preds_df[p_cols].to_numpy(dtype=np.float64)
    assert np.allclose(p_mat.sum(axis=1), 1.0, atol=1e-4)

    for cohort in ("TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE"):
        for m_id in ("B04", "B05", "P01", "A01"):
            for mode in ("uncalibrated", "calibrated_R01"):
                p_sub = preds_df[
                    (preds_df["frozen_partition"] == cohort)
                    & (preds_df["model_id"] == m_id)
                    & (preds_df["calibration_mode"] == mode)
                ]
                y_t = np.asarray([LABEL_TO_IDX[x] for x in p_sub["official_pathology"]], dtype=np.int64)
                probs = p_sub[p_cols].to_numpy(dtype=np.float64)
                recomp = compute_classification_and_calibration_metrics(y_t, probs, ece_bins=15)

                s_row = sum_df[
                    (sum_df["cohort"] == cohort)
                    & (sum_df["slice_name"] == "full_cohort")
                    & (sum_df["model_id"] == m_id)
                    & (sum_df["calibration_mode"] == mode)
                ].iloc[0]
                assert abs(float(s_row["ens_balanced_accuracy"]) - float(recomp["balanced_accuracy"])) < 1e-6
                assert abs(float(s_row["ens_macro_f1"]) - float(recomp["macro_f1"])) < 1e-6
                assert abs(float(s_row["ens_nll"]) - float(recomp["nll"])) < 1e-6
                assert abs(float(s_row["ens_ece"]) - float(recomp["ece"])) < 1e-6
