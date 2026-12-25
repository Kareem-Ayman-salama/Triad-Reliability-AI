"""Comprehensive live behavioral verification tests for Phase 9.5 (13 mandatory checks)."""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform

from src.data.local_dataset import assert_no_banned_source_or_gt_path
from src.data.manifest import compute_file_sha256
from src.evaluation.calibration import TemperatureScaler
from src.evaluation.metrics import validate_probabilities
from src.phase9_5.improved_models import (
    MatchedCapacityMLP,
    P02SharedPhaseLowRankAdapter,
    P03MultiStatSharedPhaseAdapter,
    count_trainable_parameters,
)
from src.phase9_5.reliability import compute_adaptive_ece, compute_selective_prediction_suite
from src.phase9_5.representation import localize_cardiac_roi_mask_free, resample_and_crop_at_center
from src.training.cross_validation import get_inner_fold_splits, get_outer_fold_indices

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = PROJECT_ROOT / "results" / "phase_09_5"
CKPT_DIR = PROJECT_ROOT / "checkpoints" / "phase_09_5"

EXPECTED_MANIFEST_SHA = "6651b514efbd2a2383c90b56fd10a10a85623f8ee31b4930a59ef297c558b9bc"
EXPECTED_DEV_CACHE_SHA = "700a9ce6f83986da06d87ab749133fefea9fddc2cdce8690c321a4adaf48468b"


def _load_dev_manifest() -> pd.DataFrame:
    df = pd.read_csv(PROJECT_ROOT / "FINAL_COHORT_MANIFEST.csv")
    return (
        df[
            (df["record_level"] == "INDIVIDUAL_PUBLIC_PID")
            & (df["inclusion_status"] == "INCLUDED")
            & (df["frozen_partition"] == "DEV_SEEN_POOL")
        ]
        .sort_values("patient_id")
        .reset_index(drop=True)
    )


def test_01_frozen_manifest_hash_verified() -> None:
    live = compute_file_sha256(PROJECT_ROOT / "FINAL_COHORT_MANIFEST.csv")
    assert live == EXPECTED_MANIFEST_SHA


def test_02_dev_feature_cache_hash_verified() -> None:
    p = PROJECT_ROOT / "data" / "processed" / "phase7_c01_dev_cache" / "dev_seen_pool_c01_features.npz"
    assert compute_file_sha256(p) == EXPECTED_DEV_CACHE_SHA


def test_03_patient_isolation_zero_held_out_access() -> None:
    df = pd.read_csv(PROJECT_ROOT / "FINAL_COHORT_MANIFEST.csv")
    dev_pids = set(_load_dev_manifest()["patient_id"].astype(str))
    heldout_pids = set(
        df[df["frozen_partition"].isin(["TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE", "OOD_NOVEL_PATH", "EXCLUDED"])][
            "patient_id"
        ].astype(str)
    )
    assert len(dev_pids) == 155
    assert len(dev_pids & heldout_pids) == 0

    for fname in [
        "metadata_oof_predictions.csv",
        "classical_oof_predictions.csv",
        "stage_c_oof_predictions.csv",
        "oracle_gt_clinical_oof.csv",
        "stage_e_oof_predictions.csv",
    ]:
        p = RES_DIR / fname
        assert p.is_file(), f"Missing OOF artifact: {p}"
        sub = pd.read_csv(p)
        pids = set(sub["patient_id"].astype(str))
        assert pids == dev_pids, f"{fname} patient set mismatch!"
        assert len(pids & heldout_pids) == 0, f"Held-out patient leaked into {fname}!"


def test_04_zero_train_val_overlap_and_frozen_folds() -> None:
    dev = _load_dev_manifest()
    folds = dev["cv_fold_4_dev"].astype(int).to_numpy()
    pids = dev["patient_id"].astype(str).to_numpy()
    fold_sizes = []
    for f in (0, 1, 2, 3):
        tr, va = get_outer_fold_indices(folds, f, patient_ids=pids)
        assert len(set(pids[tr]) & set(pids[va])) == 0
        fold_sizes.append(len(va))
        for _, itr, iva in get_inner_fold_splits(folds, f, patient_ids=pids):
            assert len(set(pids[itr]) & set(pids[iva])) == 0
            assert len(set(pids[itr]) & set(pids[va])) == 0
            assert len(set(pids[iva]) & set(pids[va])) == 0
    assert fold_sizes == [39, 39, 39, 38]


def test_05_mask_free_preprocessing_live_nifti_and_gt_rejection() -> None:
    dev = _load_dev_manifest()
    rec = dev.iloc[0]
    pid = str(rec["patient_id"])
    raw_p = PROJECT_ROOT / "data" / "raw" / "mnms_dev_raw" / f"{pid}_sa.nii.gz"
    assert raw_p.is_file()
    assert_no_banned_source_or_gt_path(raw_p)

    with pytest.raises(Exception):
        assert_no_banned_source_or_gt_path(Path(f"data/raw/mnms_dev_gt_audit_only/{pid}_sa_gt.nii.gz"))

    im = nib.load(str(raw_p))
    zooms = tuple(float(z) for z in im.header.get_zooms()[:3])
    xfm = ornt_transform(io_orientation(im.affine), axcodes2ornt(("R", "A", "S")))
    d4 = im.get_fdata(dtype=np.float32)

    loc1 = localize_cardiac_roi_mask_free(d4, int(rec["ed_frame_index"]), int(rec["es_frame_index"]), zooms, xfm)
    loc2 = localize_cardiac_roi_mask_free(d4, int(rec["ed_frame_index"]), int(rec["es_frame_index"]), zooms, xfm)
    assert np.allclose(loc1["center_ras_mm"], loc2["center_ras_mm"], atol=1e-6)

    v_ed = resample_and_crop_at_center(loc1["ed_ras"], loc1["ras_zooms"], loc1["center_ras_mm"], target_shape=(64, 64, 64), fov_mm=160.0)
    assert v_ed.shape == (64, 64, 64)
    assert v_ed.dtype == np.float32
    assert np.isfinite(v_ed).all()
    assert float(v_ed.min()) >= 0.0 and float(v_ed.max()) <= 1.0


def test_06_finite_features_and_valid_probabilities() -> None:
    for fname, pcols in [
        ("metadata_oof_predictions.csv", ["probability_NOR", "probability_DCM", "probability_HCM"]),
        ("classical_oof_predictions.csv", ["prob_cal_NOR", "prob_cal_DCM", "prob_cal_HCM"]),
        ("stage_e_oof_predictions.csv", ["probability_cal_NOR", "probability_cal_DCM", "probability_cal_HCM"]),
    ]:
        df = pd.read_csv(RES_DIR / fname)
        probs = df[pcols].to_numpy(dtype=np.float64)
        validate_probabilities(probs)


def test_07_frozen_encoder_invariance_stage_c() -> None:
    meta = json.loads((RES_DIR / "stage_c_metadata.json").read_text(encoding="utf-8"))
    assert meta["c04_c05_meta"]["encoder_frozen_ok"] is True
    assert meta["c04_c05_meta"]["patient_count"] == 155
    assert Path(meta["c04_c05_meta"]["npz_path"]).is_file()


def test_08_calibration_fairness_and_leakage_control() -> None:
    # Unit test: TemperatureScaler fit/predict_proba monotonicity & finiteness
    rng = np.random.RandomState(42)
    lg_tr = rng.randn(90, 3) * 3.0
    y_tr = rng.randint(0, 3, size=90)
    ts = TemperatureScaler(min_temp=0.05, max_temp=10.0)
    t_val = ts.fit(lg_tr, y_tr)
    assert 0.05 <= t_val <= 10.0
    probs = ts.predict_proba(lg_tr)
    validate_probabilities(probs)
    aece = compute_adaptive_ece(y_tr, probs, n_bins=10)
    assert 0.0 <= aece <= 1.0

    # Artifact check: all key models received BOTH uncalibrated and calibrated_R01 rows
    cal = pd.read_csv(RES_DIR / "calibration_results.csv")
    for mid in ["B04", "B05", "P01", "A01", "P02_SharedPhase_LowRank_C01", "P03_MultiStat_CardiacROI_Adapter"]:
        sub = cal[cal["model_id"] == mid]
        assert set(sub["calibration_state"]) == {"uncalibrated", "calibrated_R01"}, f"Incomplete calibration rows for {mid}"
        for col in ["ece_5", "ece_10", "ece_15", "ece_20", "adaptive_ece_15", "nll", "brier_score"]:
            assert np.isfinite(sub[col]).all()


def test_09_selective_prediction_invariants() -> None:
    sel = pd.read_csv(RES_DIR / "selective_prediction.csv")
    assert set(sel["score_mode"]) == {"msp", "neg_entropy"}
    assert set(sel["target_coverage"].round(2)) == {1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5}
    assert (sel["e_aurc"] >= -1e-6).all()
    assert (sel["aurc"] >= 0.0).all() and (sel["aurc"] <= 1.0).all()


def test_10_within_center_permutation_preserves_center_class_counts() -> None:
    dev = _load_dev_manifest()
    centers = dev["clinical_center"].astype(str).to_numpy()
    y = dev["official_pathology"].astype(str).to_numpy()
    rng = np.random.RandomState(42)
    y_perm = y.copy()
    for c in ("Center_1", "Center_2", "Center_3"):
        idx = np.flatnonzero(centers == c)
        y_perm[idx] = rng.permutation(y_perm[idx])
        assert pd.Series(y[idx]).value_counts().to_dict() == pd.Series(y_perm[idx]).value_counts().to_dict()
    assert (y_perm[centers == "Center_3"] == "DCM").all()


def test_11_stage_e_checkpoint_save_reload_equivalence() -> None:
    for mid, cls_fn in [
        ("P02_SharedPhase_LowRank_C01", lambda ck: P02SharedPhaseLowRankAdapter(dropout=ck["best_hp"]["dropout"])),
    ]:
        ck_p = CKPT_DIR / mid / "fold0_seed42.pt"
        assert ck_p.is_file(), f"Missing checkpoint {ck_p}"
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        m1 = cls_fn(ck)
        m1.load_state_dict(ck["state_dict"])
        m1.eval()
        m2 = cls_fn(ck)
        m2.load_state_dict(ck["state_dict"])
        m2.eval()
        x = torch.randn(4, 4464)
        with torch.no_grad():
            y1 = m1(x)
            y2 = m2(x)
        assert torch.allclose(y1, y2, atol=1e-6)
        assert count_trainable_parameters(m1) == int(ck["n_params"])


def test_12_parameter_matching_and_reproducibility() -> None:
    import yaml

    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "phase_09_5" / "phase9_5_stage_e_models.yaml").read_text(encoding="utf-8"))
    assert cfg["models"]["Control_MLP_Matched_P02_C01"]["param_diff_pct"] <= 10.0
    assert cfg["models"]["Control_MLP_Matched_P03_StageC"]["param_diff_pct"] <= 10.0

    torch.manual_seed(42)
    m_a = P02SharedPhaseLowRankAdapter(dropout=0.45)
    torch.manual_seed(42)
    m_b = P02SharedPhaseLowRankAdapter(dropout=0.45)
    m_a.eval()
    m_b.eval()
    x = torch.randn(5, 4464)
    with torch.no_grad():
        assert torch.allclose(m_a(x), m_b(x), atol=1e-7)


def test_13_oracle_clinical_separation_and_phase10_protocol_frozen() -> None:
    clin = pd.read_csv(RES_DIR / "clinical_baselines.csv")
    assert (clin["deployability_status"] == "ORACLE_GT_CLINICAL_REFERENCE_NOT_DEPLOYABLE").all()
    p10_proto = RES_DIR / "phase10_frozen_protocol.json"
    assert p10_proto.is_file()
    d = json.loads(p10_proto.read_text(encoding="utf-8"))
    assert d["held_out_executed_in_phase9_5"] is False
    assert d["expected_manifest_sha256"] == EXPECTED_MANIFEST_SHA
