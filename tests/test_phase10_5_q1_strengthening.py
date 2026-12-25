"""Phase 10.5 Q1 Strengthening — Behavioral & Integrity Test Suite."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RES_10_5 = PROJECT_ROOT / "results" / "phase_10_5"
RES_10 = PROJECT_ROOT / "results" / "phase_10"


def test_locked_phase10_untouched() -> None:
    """Confirm locked Phase 10 v3.1 outputs remain intact and unmodified."""
    p10_cls = pd.read_csv(RES_10 / "external_classification_results.csv")
    c05b = p10_cls[
        (p10_cls["model_id"] == "C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg")
        & (p10_cls["cohort"] == "EXT_ACDC_CORE")
        & (p10_cls["calibration_state"] == "calibrated_R01")
    ]
    assert len(c05b) == 1
    assert abs(float(c05b["balanced_accuracy"].iloc[0]) - 0.6667) < 1e-4


def test_wp1_mechanistic_completeness_and_no_pid_leaks() -> None:
    """Verify WP1 accounted for all 470 eligible patients and exposed zero raw PIDs in public tables."""
    summ = json.loads((RES_10_5 / "wp1_mechanistic" / "wp1_mechanistic_summary.json").read_text(encoding="utf-8"))
    assert summ["n_total_patients"] == 470
    roi_df = pd.read_csv(RES_10_5 / "wp1_mechanistic" / "roi_shift_and_geometry_summary.csv")
    parts = roi_df[roi_df["group_type"] == "partition"]
    assert int(parts["n_patients"].sum()) == 470
    assert "patient_id" not in roi_df.columns
    rescue = pd.read_csv(RES_10_5 / "wp1_mechanistic" / "per_patient_rescue_analysis.csv")
    acdc_stat = rescue[(rescue["partition"] == "EXT_ACDC_CORE") & (rescue["comparison"] == "Motion_vs_Static_GAP_STD")]
    assert int(acdc_stat["net_rescued"].iloc[0]) == 23


def test_wp2_feature_ood_epistemic_label_and_validity() -> None:
    """Verify WP2 exploratory feature-space OOD metrics are finite, bounded [0,1], and properly labeled."""
    df = pd.read_csv(RES_10_5 / "wp2_feature_ood" / "feature_space_ood_results_triad.csv")
    assert (df["epistemic_label"] == "POST_PHASE10_EXPLORATORY_DIAGNOSTIC").all()
    assert np.isfinite(df["auroc"]).all()
    assert ((df["auroc"] >= 0.0) & (df["auroc"] <= 1.0)).all()
    assert ((df["auroc_ci_low"] <= df["auroc"]) & (df["auroc"] <= df["auroc_ci_high"])).all()


def test_wp3_e04_limited_label_curves_complete() -> None:
    """Verify E04 limited-label curves cover 10%, 25%, 50%, 100% across all 4 evaluation cohorts."""
    df = pd.read_csv(RES_10_5 / "wp3_limited_labels" / "e04_limited_label_summary_triad.csv")
    assert set(df["budget_pct"].unique()) == {10, 25, 50, 100}
    assert set(df["cohort"].unique()) == {"DEV_SEEN_POOL_OOF", "TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE"}
    assert np.isfinite(df["bacc_mean"]).all()


def test_wp4_cinema_j01_checkpoint_and_outputs() -> None:
    """Verify CineMA J01 checkpoint SHA-256, frozen probe results, and paired stats against Triad."""
    summ_path = RES_10_5 / "wp4_cinema_j01" / "wp4_cinema_execution_summary.json"
    assert summ_path.is_file(), "WP4 CineMA summary missing"
    summ = json.loads(summ_path.read_text(encoding="utf-8"))
    assert summ["checkpoint_sha256"] == "a841b7e9300d60ea8feb73e3a7d8c60ddedc1d1d49ec1049ebfcfa337c5d5590"

    cls_df = pd.read_csv(RES_10_5 / "wp4_cinema_j01" / "cinema_j01_classification_results.csv")
    assert {"DEV_SEEN_POOL_OOF", "TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE"}.issubset(set(cls_df["partition"]))
    assert np.isfinite(cls_df["balanced_accuracy"]).all()
    assert np.isfinite(cls_df["macro_auroc"]).all()

    pair_df = pd.read_csv(RES_10_5 / "wp4_cinema_j01" / "cinema_vs_triad_paired_stats.csv")
    assert len(pair_df) >= 6
    assert "mcnemar_p_holm" in pair_df.columns
    assert "wilcoxon_nll_p_holm" in pair_df.columns


def test_phase10_5_figures_exist() -> None:
    """Verify all 5 Phase 10.5 publication figures exist as both PNG and SVG."""
    fig_dir = PROJECT_ROOT / "figures" / "phase_10_5"
    for name in [
        "fig01_roi_mechanics_and_rescue",
        "fig02_unseen_vendor_shift_and_domain_dist",
        "fig03_exploratory_feature_space_ood",
        "fig04_e04_limited_label_curves",
        "fig05_triad_vs_cinema_j01",
    ]:
        assert (fig_dir / f"{name}.png").is_file()
        assert (fig_dir / f"{name}.svg").is_file()
