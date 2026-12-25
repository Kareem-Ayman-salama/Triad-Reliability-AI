"""Post-execution artifact and statistical verification tests for Phase 9."""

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

RESULTS_DIR = ROOT / "results" / "phase_09"
FIGURES_DIR = ROOT / "figures" / "phase_09"
CKPT_DIR = ROOT / "checkpoints" / "phase_09"


def test_p9_art_01_all_required_files_and_figures_exist():
    required_files = (
        "proposed_results.csv",
        "proposed_summary.csv",
        "ablation_results.csv",
        "per_class_metrics.csv",
        "fold_metrics.csv",
        "oof_predictions.csv",
        "paired_statistical_comparison.csv",
        "gating_analysis.csv",
        "training_efficiency.csv",
        "experiment_tracker.csv",
        "phase9_execution_summary.json",
    )
    for fname in required_files:
        p = RESULTS_DIR / fname
        assert p.is_file() and p.stat().st_size > 0, f"Missing/empty Phase 9 file: {p}"

    fig_stems = (
        "fig01_p01_architecture",
        "fig02_baseline_vs_p01",
        "fig03_ablation_comparison",
        "fig04_per_class_performance",
        "fig05_confusion_matrices",
        "fig06_roc_pr_curves",
        "fig07_gate_distributions",
        "fig08_reliability_diagrams",
        "fig09_efficiency_parameters",
    )
    for stem in fig_stems:
        for ext in ("png", "svg"):
            p = FIGURES_DIR / f"{stem}.{ext}"
            assert p.is_file() and p.stat().st_size > 0, f"Missing/empty Phase 9 figure: {p}"

    assert len(list(CKPT_DIR.glob("*.pt"))) == 48


def test_p9_art_02_oof_completeness_calibration_and_hashes():
    exec_sum = json.loads((RESULTS_DIR / "phase9_execution_summary.json").read_text(encoding="utf-8"))
    oof = pd.read_csv(RESULTS_DIR / "oof_predictions.csv")
    res_df = pd.read_csv(RESULTS_DIR / "proposed_results.csv")
    fold_df = pd.read_csv(RESULTS_DIR / "fold_metrics.csv")
    tracker_df = pd.read_csv(RESULTS_DIR / "experiment_tracker.csv")
    manifest_df = pd.read_csv(ROOT / "FINAL_COHORT_MANIFEST.csv", keep_default_na=False)

    assert compute_file_sha256(ROOT / "FINAL_COHORT_MANIFEST.csv") == "6651b514efbd2a2383c90b56fd10a10a85623f8ee31b4930a59ef297c558b9bc"
    assert compute_file_sha256(ROOT / "data/processed/phase7_c01_dev_cache/dev_seen_pool_c01_features.npz") == "700a9ce6f83986da06d87ab749133fefea9fddc2cdce8690c321a4adaf48468b"
    assert exec_sum["held_out_access_count"] == 0
    assert exec_sum["completed_primary_runs"] == 48
    assert exec_sum["completed_inner_cv_runs"] == 576
    assert len(fold_df) == 48
    assert len(tracker_df) == 48
    assert (tracker_df["status"] == "COMPLETED").all()
    assert len(oof) == 1860

    dev_pids = set(manifest_df[manifest_df["frozen_partition"] == "DEV_SEEN_POOL"]["patient_id"])
    assert set(oof["patient_id"]).issubset(dev_pids)

    raw_cols = ["probability_NOR", "probability_DCM", "probability_HCM"]
    cal_cols = ["cal_prob_NOR", "cal_prob_DCM", "cal_prob_HCM"]
    assert np.isfinite(oof[raw_cols + cal_cols].to_numpy()).all()
    assert np.allclose(oof[raw_cols].sum(axis=1).to_numpy(), 1.0, atol=1e-5)
    assert np.allclose(oof[cal_cols].sum(axis=1).to_numpy(), 1.0, atol=1e-5)
    assert (oof["temperature_R01"] > 0.05).all()

    for _, row in res_df.iterrows():
        mid = str(row["model_id"])
        variant = str(row["variant"])
        seed = int(row["seed"])
        sub = oof[(oof["model_id"] == mid) & (oof["seed"] == seed)]
        assert len(sub) == 155
        assert set(sub["patient_id"]) == dev_pids
        cols = raw_cols if variant == "uncalibrated" else cal_cols
        recomp = compute_classification_and_calibration_metrics(
            sub["true_label_idx"].to_numpy(dtype=np.int64),
            sub[cols].to_numpy(dtype=np.float64),
            ece_bins=15,
        )
        assert abs(recomp["balanced_accuracy"] - float(row["balanced_accuracy"])) < 1e-8
        assert abs(recomp["macro_f1"] - float(row["macro_f1"])) < 1e-8
        assert abs(recomp["nll"] - float(row["nll"])) < 1e-8
        assert abs(recomp["ece"] - float(row["ece"])) < 1e-8
