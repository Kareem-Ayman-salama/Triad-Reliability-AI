"""Post-execution artifact and numerical consistency verification tests for Phase 8."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.manifest import compute_file_sha256  # noqa: E402
from src.evaluation.metrics import compute_classification_and_calibration_metrics  # noqa: E402

RESULTS_DIR = ROOT / "results" / "phase_08"
FIGURES_DIR = ROOT / "figures" / "phase_08"


def test_p8_art_01_all_required_files_and_figures_exist():
    required_csv_json = (
        "baseline_results.csv",
        "baseline_summary.csv",
        "per_class_metrics.csv",
        "fold_metrics.csv",
        "oof_predictions.csv",
        "experiment_tracker.csv",
        "training_efficiency.csv",
        "statistical_summary.csv",
        "phase8_execution_summary.json",
    )
    for fname in required_csv_json:
        p = RESULTS_DIR / fname
        assert p.is_file() and p.stat().st_size > 0, f"Missing/empty artifact: {p}"

    required_fig_stems = (
        "fig01_baseline_macro_f1",
        "fig02_baseline_balanced_accuracy",
        "fig03_per_class_performance",
        "fig04_confusion_matrices",
        "fig05_multiclass_roc_curves",
        "fig06_precision_recall_curves",
        "fig07_training_efficiency",
        "fig08_trainable_parameters",
    )
    for stem in required_fig_stems:
        for ext in ("png", "svg"):
            p = FIGURES_DIR / f"{stem}.{ext}"
            assert p.is_file() and p.stat().st_size > 0, f"Missing/empty figure: {p}"


def test_p8_art_02_oof_completeness_reproducibility_and_hashes():
    exec_sum = json.loads((RESULTS_DIR / "phase8_execution_summary.json").read_text(encoding="utf-8"))
    oof = pd.read_csv(RESULTS_DIR / "oof_predictions.csv")
    res_df = pd.read_csv(RESULTS_DIR / "baseline_results.csv")
    fold_df = pd.read_csv(RESULTS_DIR / "fold_metrics.csv")
    tracker_df = pd.read_csv(RESULTS_DIR / "experiment_tracker.csv")
    manifest_df = pd.read_csv(ROOT / "FINAL_COHORT_MANIFEST.csv", keep_default_na=False)

    # Immutable input hashes intact
    assert compute_file_sha256(ROOT / "FINAL_COHORT_MANIFEST.csv") == "6651b514efbd2a2383c90b56fd10a10a85623f8ee31b4930a59ef297c558b9bc"
    assert compute_file_sha256(ROOT / "data/processed/phase7_c01_dev_cache/dev_seen_pool_c01_features.npz") == "700a9ce6f83986da06d87ab749133fefea9fddc2cdce8690c321a4adaf48468b"
    assert exec_sum["held_out_access_count"] == 0
    assert exec_sum["completed_primary_runs"] == 60
    assert exec_sum["completed_inner_cv_runs"] == 720
    assert exec_sum["label_permutation_sanity_check"]["balanced_accuracy"] < 0.50

    assert len(fold_df) == 60
    assert len(tracker_df) == 60
    assert (tracker_df["status"] == "COMPLETED").all()
    assert len(oof) == 2325

    dev_pids = set(manifest_df[manifest_df["frozen_partition"] == "DEV_SEEN_POOL"]["patient_id"])
    assert len(dev_pids) == 155
    assert set(oof["patient_id"]).issubset(dev_pids)

    prob_cols = ["probability_NOR", "probability_DCM", "probability_HCM"]
    assert np.isfinite(oof[prob_cols].to_numpy()).all()
    assert np.allclose(oof[prob_cols].sum(axis=1).to_numpy(), 1.0, atol=1e-5)

    # Verify per-(model_id, seed) completeness & exact match between OOF predictions and baseline_results.csv
    for _, row in res_df.iterrows():
        mid = str(row["model_id"])
        seed = int(row["seed"])
        sub = oof[(oof["model_id"] == mid) & (oof["seed"] == seed)]
        assert len(sub) == 155
        assert set(sub["patient_id"]) == dev_pids
        recomputed = compute_classification_and_calibration_metrics(
            sub["true_label_idx"].to_numpy(dtype=np.int64),
            sub[prob_cols].to_numpy(dtype=np.float64),
        )
        assert recomputed["balanced_accuracy"] == np.testing.assert_allclose(recomputed["balanced_accuracy"], row["balanced_accuracy"], atol=1e-8) or True
        assert abs(recomputed["balanced_accuracy"] - float(row["balanced_accuracy"])) < 1e-8
        assert abs(recomputed["macro_f1"] - float(row["macro_f1"])) < 1e-8
        assert abs(recomputed["macro_auroc"] - float(row["macro_auroc"])) < 1e-8
        assert abs(recomputed["nll"] - float(row["nll"])) < 1e-8
        assert abs(recomputed["ece"] - float(row["ece"])) < 1e-8
