"""Phase 9.7 behavioral verification & regression tests (zero held-out access)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RES97 = PROJECT_ROOT / "results" / "phase_09_7"
CKPT97 = PROJECT_ROOT / "checkpoints" / "phase_09_7"


def test_p97_01_v3_0_preserved_and_v3_1_frozen() -> None:
    v30 = PROJECT_ROOT / "results/phase_09_5/phase10_frozen_protocol.json"
    v31 = RES97 / "phase10_frozen_protocol_v3_1.json"
    assert v30.is_file() and v31.is_file()
    d30 = json.loads(v30.read_text(encoding="utf-8"))
    d31 = json.loads(v31.read_text(encoding="utf-8"))
    assert d30["protocol_version"] == "v3.0_post_phase9_5_frozen_for_phase10"
    assert d31["protocol_version"] == "v3.1_post_phase9_7_frozen_for_phase10"
    assert d31["phase10_executed"] is False
    assert d31["execution_guard_flag"] == "--execute-locked-phase10"
    for key in [
        "primary_research_question",
        "original_primary_hypothesis",
        "exploratory_hypotheses_added_in_p95_p97",
        "expected_hashes",
        "locked_candidate_models",
        "prediction_aggregation_policy",
        "statistical_analysis_plan",
        "ood_detection_methods",
        "abstention_thresholds_dev_fitted",
        "historical_exposure_policy",
        "missing_or_invalid_patient_policy",
        "unseen_center_and_vendor_policy",
        "external_class_mapping",
        "runtime_failure_policy",
    ]:
        assert key in d31, f"Missing v3.1 field: {key}"


def test_p97_02_locked_phase10_runner_blocks_without_flag() -> None:
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts/run_phase10_locked_v3_1.py")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "LOCKED GUARD" in (proc.stderr + proc.stdout)


def test_p97_03_frame_index_0based_and_1based() -> None:
    from scripts.run_phase10_locked_v3_1 import resolve_frame_index

    assert resolve_frame_index(0, "0-based", 20) == 0
    assert resolve_frame_index(19, "0-based", 20) == 19
    assert resolve_frame_index(1, "1-based", 20) == 0
    assert resolve_frame_index(20, "1-based", 20) == 19
    with pytest.raises(IndexError):
        resolve_frame_index(0, "1-based", 20)
    with pytest.raises(IndexError):
        resolve_frame_index(21, "1-based", 20)


def test_p97_04_all_serialized_bundles_verified_and_reload_parity() -> None:
    man = json.loads((RES97 / "serialized_models_manifest.json").read_text(encoding="utf-8"))
    assert len(man) >= 8
    for entry in man:
        assert entry["reload_parity_pass"] is True
        if str(entry.get("path", "")).endswith(".joblib"):
            p = PROJECT_ROOT / entry["path"]
            assert p.is_file()
            b = joblib.load(p)
            assert len(b["fold_bundles"]) == 4


def test_p97_05_matched_8way_ablation_complete() -> None:
    ab = pd.read_csv(RES97 / "matched_8way_roi_ablation.csv")
    assert len(ab) == 8
    for col in ["bacc_cal", "auroc_cal", "nll_cal", "ece_15_cal", "C1_3class_bacc", "C2_bin_bacc", "C3_dcm_sens"]:
        assert np.isfinite(ab[col]).all()


def test_p97_06_exposure_audit_and_no_phase10_outputs() -> None:
    exp = pd.read_csv(RES97 / "historical_exposure_audit.csv")
    assert set(exp["partition"]) == {"DEV_SEEN_POOL", "TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE", "OOD_NOVEL_PATH"}
    ho = exp[exp["partition"] != "DEV_SEEN_POOL"]
    assert (ho["model_inference_executed"] == "NO").all()
    assert (ho["metric_computation_executed"] == "NO").all()
    p10_dir = PROJECT_ROOT / "results/phase_10"
    if p10_dir.is_dir():
        p10_files = [p.name for p in p10_dir.rglob("*") if p.is_file()]
        # Only the pre-Phase-9.5 extraction timing/integrity CSV may exist (zero predictions/metrics/outcomes).
        assert set(p10_files) <= {"ext_acdc_extract_partial.csv"}, f"Unexpected files in results/phase_10: {p10_files}"
        if "ext_acdc_extract_partial.csv" in p10_files:
            df10 = pd.read_csv(p10_dir / "ext_acdc_extract_partial.csv")
            forbidden = {"true_label", "predicted_label", "balanced_accuracy", "macro_f1", "auroc", "nll", "ece_15", "patient_id"}
            assert not (set(df10.columns) & forbidden)
    fig10_dir = PROJECT_ROOT / "figures/phase_10"
    assert not fig10_dir.exists() or len(list(fig10_dir.glob("*"))) == 0


def test_p97_07_dry_run_report_verified() -> None:
    dr = json.loads((RES97 / "phase10_dry_run_report.json").read_text(encoding="utf-8"))
    assert dr["held_out_accessed"] is False
    assert dr["encoder_frozen_ok"] is True
    assert dr["all_probs_finite_and_unit_sum"] is True
    assert dr["frame_indexing_0based_1based_pass"] is True
    assert dr["atomic_write_verified"] is True


def test_p97_08_corrected_csvs_and_rv_outlier_preserved() -> None:
    cal = pd.read_csv(RES97 / "calibration_results_corrected_v2.csv")
    assert "temperature_policy" in cal.columns and cal["temperature_policy"].notna().all()
    pr = pd.read_csv(RES97 / "acquisition_probes_corrected_v2.csv")
    assert "permutation_p_value" in pr.columns and "auroc_corrected" in pr.columns
    perm_rows = pr[pr["experiment"].str.contains("Permutation")]
    assert perm_rows["auroc_corrected"].isna().all()
    assert perm_rows["permutation_p_value"].notna().all()
    rv = json.loads((RES97 / "rv_outlier_audit_anonymized.json").read_text(encoding="utf-8"))
    assert len(rv) == 1 and rv[0]["RVEF_pct"] < 0.0 and "patient_id" not in rv[0]


def test_p97_09_privacy_check_zero_patient_ids_in_phase9_7_aggregates() -> None:
    mf = pd.read_csv(PROJECT_ROOT / "FINAL_COHORT_MANIFEST.csv")
    all_pids = set(mf[mf["record_level"] == "INDIVIDUAL_PUBLIC_PID"]["patient_id"].astype(str).tolist())
    # Spot-check every file under results/phase_09_7/ (no raw patient IDs allowed!)
    leaks = []
    for p in RES97.glob("*"):
        if p.is_file() and p.suffix in (".csv", ".json", ".md"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            hits = [pid for pid in all_pids if len(pid) >= 6 and pid in txt]
            if hits:
                leaks.append((p.name, len(hits)))
    assert not leaks, f"Patient IDs found in Phase 9.7 aggregate files: {leaks}"
