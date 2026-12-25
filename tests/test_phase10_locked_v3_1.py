"""Step 10 — Behavioral Verification Tests for Locked Phase 10 v3.1 External Validation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES10 = ROOT / "results" / "phase_10"
FIG10 = ROOT / "figures" / "phase_10"
CACHE_ROOT = ROOT / "data" / "processed" / "phase10_v3_1_caches"
PRED_ROOT = ROOT / "data" / "processed" / "phase10_v3_1_predictions"


def test_p10_01_locked_guard_enforced_without_flag() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_phase10_locked_v3_1.py")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "LOCKED GUARD" in (proc.stderr + proc.stdout)


def test_p10_02_protocol_integrity_and_zero_retraining() -> None:
    ex = json.loads((RES10 / "execution_summary.json").read_text(encoding="utf-8"))
    pi = json.loads((RES10 / "protocol_integrity.json").read_text(encoding="utf-8"))
    assert ex["retraining_performed"] is False
    assert ex["test_set_calibration_or_threshold_tuning"] is False
    assert ex["silent_patient_exclusions"] == 0
    assert ex["total_heldout_patients_evaluated"] == 315
    assert ex["n_locked_models_evaluated"] == 12
    assert pi["pre_existing_ext_acdc_log_preserved"] is True
    assert len(pi["heldout_feature_cache_sha256s"]) == 16  # 4 partitions x 4 reps


def test_p10_03_patient_level_isolation_and_zero_gt_leakage() -> None:
    mf = pd.read_csv(ROOT / "FINAL_COHORT_MANIFEST.csv", keep_default_na=False)
    dev_pids = set(mf[mf["frozen_partition"] == "DEV_SEEN_POOL"]["patient_id"])
    for part in ("TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE", "OOD_NOVEL_PATH"):
        df = pd.read_csv(PRED_ROOT / f"{part.lower()}_locked_predictions.csv")
        assert not (set(df["patient_id"]) & dev_pids), f"DEV overlap in {part}!"
    for raw_d in (ROOT / "data/raw/mnms_phase10_raw", ROOT / "data/raw/acdc_phase10_raw"):
        assert len(list(raw_d.rglob("*_gt.nii*"))) == 0


def test_p10_04_feature_cache_integrity_and_finite() -> None:
    for part, exp_n in (("TEST_SEEN", 49), ("TEST_UNSEEN_VENDOR", 54), ("EXT_ACDC_CORE", 90), ("OOD_NOVEL_PATH", 122)):
        for rep in ("c01_64_256", "mid160_64_160", "motion160_64_160", "c02_96_256"):
            man = json.loads((CACHE_ROOT / rep / part / f"{part.lower()}_{rep}_manifest.json").read_text(encoding="utf-8"))
            assert man["patient_count"] == exp_n
            assert man["reload_max_abs_diff"] == 0.0
            assert man["nan_or_inf_count"] == 0


def test_p10_05_prediction_reproducibility_and_class_mapping() -> None:
    from scripts.run_phase10_locked_v3_1 import predict_bundle_raw_and_cal, verify_and_load_joblib_bundle

    proto = json.loads((ROOT / "results/phase_09_7/phase10_frozen_protocol_v3_1.json").read_text(encoding="utf-8"))
    entry = next(e for e in proto["locked_candidate_models"] if e["bundle_name"] == "A2_160mm_Mid_GAP_4464__FrozenCV_L2_LogReg")
    bundle = verify_and_load_joblib_bundle(entry)
    assert bundle["class_names"] == ["NOR", "DCM", "HCM"]
    with np.load(CACHE_ROOT / "mid160_64_160/TEST_SEEN/test_seen_mid160_64_160_features.npz", allow_pickle=True) as d:
        X = np.asarray(d["paired_4464"], dtype=np.float32)
        pids = d["patient_id"].astype(str)
    res = predict_bundle_raw_and_cal(bundle, X)
    saved = pd.read_csv(PRED_ROOT / "test_seen_locked_predictions.csv")
    sub = saved[saved["model_id"] == "A2_160mm_Mid_GAP_4464__FrozenCV_L2_LogReg"].set_index("patient_id").loc[pids]
    p_saved = sub[["prob_cal_NOR", "prob_cal_DCM", "prob_cal_HCM"]].to_numpy(dtype=np.float64)
    assert np.max(np.abs(res["probs_cal"] - p_saved)) < 1e-5
    assert np.allclose(res["probs_cal"].sum(axis=1), 1.0, atol=1e-6)


def test_p10_06_frozen_dev_thresholds_enforced() -> None:
    pi = json.loads((RES10 / "protocol_integrity.json").read_text(encoding="utf-8"))
    sel = pd.read_csv(RES10 / "selective_prediction.csv")
    op = sel[sel["eval_type"] == "operational_frozen_dev_threshold"]
    assert len(op) > 0
    # Verify exact same DEV threshold is used across all 3 cohorts (zero test-set retuning!)
    for (m, tname), g in op.groupby(["model_id", "threshold_name"]):
        assert g["threshold_value"].nunique() == 1, f"Threshold changed across cohorts for {m}/{tname}!"
        qkey = tname.replace("dev_", "")
        expected = round(float(pi["dev_fitted_msp_thresholds_used"][m][qkey]), 4)
        assert abs(float(g["threshold_value"].iloc[0]) - expected) <= 1e-4


def test_p10_07_statistical_and_missing_class_handling() -> None:
    from scripts.run_phase10_locked_v3_1 import _evaluate_classification_slice

    # Verify missing class support yields UNDEFINED rather than fake multiclass BAcc
    y_miss = np.array([0, 0, 1, 1], dtype=np.int64)
    p_miss = np.array([[0.7, 0.2, 0.1], [0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.1, 0.8, 0.1]], dtype=np.float64)
    r_miss = _evaluate_classification_slice(y_miss, p_miss, compute_cis=False)
    assert r_miss["metric_validity"] == "UNDEFINED_MISSING_CLASS_SUPPORT"
    assert np.isnan(r_miss["balanced_accuracy"])

    stat = pd.read_csv(RES10 / "paired_statistical_results.csv")
    conf = stat[stat["hypothesis_family"] == "CONFIRMATORY"]
    assert len(conf) == 3  # P01 vs B05 across 3 cohorts
    assert "mcnemar_binary_correctness_p" in stat.columns
    assert "wilcoxon_nll_p" in stat.columns
    assert "holm_mcnemar_p_within_family" in stat.columns


def test_p10_08_all_12_required_csv_json_and_12_figures_present() -> None:
    req_files = [
        "external_classification_results.csv",
        "per_class_metrics.csv",
        "vendor_generalization.csv",
        "exposure_sensitivity.csv",
        "calibration_results.csv",
        "selective_prediction.csv",
        "ood_results.csv",
        "paired_statistical_results.csv",
        "model_comparison.csv",
        "failure_accounting.csv",
        "execution_summary.json",
        "protocol_integrity.json",
    ]
    for fn in req_files:
        assert (RES10 / fn).is_file(), f"Missing deliverable: {fn}"
    pngs = list(FIG10.glob("fig*.png"))
    svgs = list(FIG10.glob("fig*.svg"))
    assert len(pngs) == 12 and len(svgs) == 12


def test_p10_09_aggregate_deliverables_zero_patient_ids() -> None:
    mf = pd.read_csv(ROOT / "FINAL_COHORT_MANIFEST.csv", keep_default_na=False)
    all_pids = {str(x) for x in mf[mf["record_level"] == "INDIVIDUAL_PUBLIC_PID"]["patient_id"] if len(str(x)) >= 6}
    agg_files = [
        "external_classification_results.csv",
        "per_class_metrics.csv",
        "vendor_generalization.csv",
        "exposure_sensitivity.csv",
        "calibration_results.csv",
        "selective_prediction.csv",
        "ood_results.csv",
        "paired_statistical_results.csv",
        "model_comparison.csv",
        "failure_accounting.csv",
        "execution_summary.json",
        "protocol_integrity.json",
    ]
    leaks = []
    for fn in agg_files:
        txt = (RES10 / fn).read_text(encoding="utf-8", errors="ignore")
        hits = [pid for pid in all_pids if pid in txt]
        if hits:
            leaks.append((fn, len(hits)))
    assert not leaks, f"Patient IDs found in Phase 10 aggregate files: {leaks}"
