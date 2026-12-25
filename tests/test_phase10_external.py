"""Behavioral tests for Phase 10 protocol locks, R01 reconstruction, OOD/selective math, and ACDC 3D preprocessing."""

from __future__ import annotations

import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml

from src.data.preprocessing import preprocess_patient_ed_es_pair_3d
from src.evaluation.external_validation import (
    reconstruct_baseline_r01_temperatures,
    verify_all_phase10_checkpoints,
)
from src.evaluation.ood_detection import compute_ood_scores, fit_dev_ood_thresholds
from src.evaluation.selective_prediction import compute_aurc_and_eaurc, fit_dev_confidence_quantiles

ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = ROOT / "configs" / "phase10_external_validation.yaml"


def test_p10_01_protocol_lock_and_checkpoint_hashes() -> None:
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    assert cfg["experiment"]["protocol_version"] == "v2.2.1_phase10_dedup_amendment"
    assert cfg["experiment"]["primary_metric"] == "balanced_accuracy"
    assert cfg["experiment"]["kaggle_gpu_status"] == "UNVERIFIED"
    assert cfg["calibration"]["allow_heldout_fitting"] is False
    verified = verify_all_phase10_checkpoints(cfg, ROOT)
    assert set(verified.keys()) == {"B04", "B05", "P01", "A01"}
    assert sum(len(v) for v in verified.values()) == 48


def test_p10_02_baseline_r01_reconstruction_zero_leakage() -> None:
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    ckpt_b05 = ROOT / cfg["candidates"]["B05"]["checkpoints"][0]["path"]
    mtime_before = os.path.getmtime(ckpt_b05)

    payload, temp_map = reconstruct_baseline_r01_temperatures(cfg, ROOT, save_json_path=None)
    assert os.path.getmtime(ckpt_b05) == mtime_before
    assert payload["max_inner_bacc_diff"] < 1e-6
    assert payload["max_inner_nll_diff"] < 1e-6
    assert len(temp_map["B04"]) == 12
    assert len(temp_map["B05"]) == 12
    for m_id in ("B04", "B05", "P01", "A01"):
        for t_val in temp_map[m_id].values():
            assert 0.05 <= t_val <= 10.0


def test_p10_03_ood_score_direction_and_selective_math() -> None:
    # Case 0: confident logits -> ID; Case 1: flat uncertain logits -> higher OOD score
    logits = np.array([[5.0, -2.0, -2.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    exps = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exps / np.sum(exps, axis=1, keepdims=True)
    sc = compute_ood_scores(probs, logits)
    assert sc["msp_ood"][1] > sc["msp_ood"][0]
    assert sc["predictive_entropy"][1] > sc["predictive_entropy"][0]
    assert sc["neg_energy_ood"][1] > sc["neg_energy_ood"][0]

    dev_thrs = fit_dev_ood_thresholds(np.linspace(0.0, 1.0, 101), (0.90, 0.95))
    assert np.isclose(dev_thrs[0.90], 0.90)
    assert np.isclose(dev_thrs[0.95], 0.95)

    y_true = np.array([0, 0, 1, 2], dtype=np.int64)
    p_sel = np.array(
        [
            [0.90, 0.05, 0.05],  # correct, highest conf
            [0.80, 0.10, 0.10],  # correct
            [0.10, 0.70, 0.20],  # correct
            [0.60, 0.20, 0.20],  # wrong, lowest conf
        ],
        dtype=np.float64,
    )
    rc = compute_aurc_and_eaurc(y_true, p_sel)
    assert rc["aurc"] >= rc["oracle_aurc"] - 1e-12
    assert np.isclose(rc["e_aurc"], 0.0, atol=1e-12)
    q = fit_dev_confidence_quantiles(p_sel, (0.75,))
    assert 0.60 <= q[0.75] <= 0.70


def test_p10_04_acdc_3d_zoom_preserving_preprocessing(tmp_path: Path) -> None:
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    acdc_dir = ROOT / "data" / "raw" / "acdc_phase10_raw" / "EXT_ACDC_CORE" / "patient001"
    ed_p = acdc_dir / "patient001_frame01.nii.gz"
    es_p = acdc_dir / "patient001_frame12.nii.gz"
    if not (ed_p.is_file() and es_p.is_file()):
        # Fallback synthetic unit-sform 3D NIfTIs mirroring CREATIS ACDC header behavior
        aff = np.eye(4, dtype=np.float64)
        ed_arr = np.random.RandomState(42).uniform(10.0, 200.0, size=(32, 32, 10)).astype(np.float32)
        es_arr = (ed_arr * 0.8 + 5.0).astype(np.float32)
        ed_im = nib.Nifti1Image(ed_arr, aff)
        es_im = nib.Nifti1Image(es_arr, aff)
        ed_im.header.set_zooms((1.5, 1.5, 10.0))
        es_im.header.set_zooms((1.5, 1.5, 10.0))
        ed_p = tmp_path / "patient999_frame01.nii.gz"
        es_p = tmp_path / "patient999_frame12.nii.gz"
        nib.save(ed_im, str(ed_p))
        nib.save(es_im, str(es_p))

    res = preprocess_patient_ed_es_pair_3d(ed_p, es_p, 1, 12, cfg)
    assert res["ed_volume"].shape == (64, 64, 64)
    assert res["es_volume"].shape == (64, 64, 64)
    assert np.isfinite(res["ed_volume"]).all() and np.isfinite(res["es_volume"]).all()
    assert res["orig_zooms"][2] > 4.0  # must preserve slice thickness rather than overwritten 1.0!

    with pytest.raises(ValueError, match="forbidden"):
        preprocess_patient_ed_es_pair_3d(tmp_path / "patient001_frame01_gt.nii.gz", es_p, 1, 12, cfg)
