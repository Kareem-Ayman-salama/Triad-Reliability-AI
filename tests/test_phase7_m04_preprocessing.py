"""Acceptance tests for Module 4 (M04: src/data/preprocessing.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.manifest import load_dev_manifest, load_phase7_config  # noqa: E402
from src.data.preprocessing import (  # noqa: E402
    InvalidVolumeError,
    load_ras_preserving_zooms,
    mask_free_preprocess_volume,
    preprocess_patient_ed_es,
)

CFG_PATH = ROOT / "configs" / "phase7_c01_dev.yaml"
REF_CSV = ROOT / "results" / "phase_07" / "dev_155_raw_acquisition_manifest.csv"


def test_m04_01_spies_zero_gt_opens_and_rejects_gt_paths():
    cfg = load_phase7_config(CFG_PATH)
    df, _ = load_dev_manifest(CFG_PATH, project_root=ROOT, verify_sha256=True)
    row = df[df["patient_id"] == "A2N8V0"].iloc[0]
    raw_path = ROOT / cfg["data_acquisition"]["raw_output_dir"] / f"{row['patient_id']}_sa.nii.gz"

    opened: list[str] = []

    def spy_loader(p: str):
        opened.append(p)
        return nib.load(p)

    out = preprocess_patient_ed_es(
        raw_path, int(row["ed_frame_index"]), int(row["es_frame_index"]), cfg, loader=spy_loader
    )
    assert len(opened) == 1
    assert all("_gt" not in p for p in opened)
    assert out["ed_volume"].shape == (64, 64, 64)

    with pytest.raises(ValueError):
        load_ras_preserving_zooms(raw_path.parent / "A2N8V0_sa_gt.nii.gz", 0)
    with pytest.raises(ValueError):
        preprocess_patient_ed_es(raw_path.parent / "A2N8V0_sa_gt.nii.gz", 0, 9, cfg)


def test_m04_02_single_load_bit_exact_and_matches_reference_voxel_hashes():
    cfg = load_phase7_config(CFG_PATH)
    df, _ = load_dev_manifest(CFG_PATH, project_root=ROOT, verify_sha256=True)
    ref = pd.read_csv(REF_CSV).set_index("patient_id")

    for pid, expected_ras_zooms in (
        ("A2N8V0", (1.4167, 9.6, 1.4167)),
        ("A3B7E5", (10.0, 1.1824, 1.1824)),
    ):
        row = df[df["patient_id"] == pid].iloc[0]
        raw_path = ROOT / cfg["data_acquisition"]["raw_output_dir"] / f"{pid}_sa.nii.gz"
        ed_i, es_i = int(row["ed_frame_index"]), int(row["es_frame_index"])

        res = preprocess_patient_ed_es(raw_path, ed_i, es_i, cfg)
        ved_ras, z_ed, sha_ed = load_ras_preserving_zooms(raw_path, ed_i)
        ves_ras, _, sha_es = load_ras_preserving_zooms(raw_path, es_i)
        ed_sep = mask_free_preprocess_volume(ved_ras, z_ed, target_shape=(64, 64, 64), fov_mm=256.0)
        es_sep = mask_free_preprocess_volume(ves_ras, z_ed, target_shape=(64, 64, 64), fov_mm=256.0)

        assert res["ras_zooms"] == pytest.approx(expected_ras_zooms, rel=1e-3)
        assert res["ed_raw_voxel_sha256"] == sha_ed == ref.loc[pid, "ed_voxel_sha256"]
        assert res["es_raw_voxel_sha256"] == sha_es == ref.loc[pid, "es_voxel_sha256"]
        assert float(np.max(np.abs(res["ed_volume"] - ed_sep))) == 0.0
        assert float(np.max(np.abs(res["es_volume"] - es_sep))) == 0.0

        for vol in (res["ed_volume"], res["es_volume"]):
            assert vol.shape == (64, 64, 64)
            assert vol.dtype == np.float32
            assert np.isfinite(vol).all()
            assert 0.0 <= float(vol.min()) <= float(vol.max()) <= 1.0
            assert float(vol.std()) > 0.05


def test_m04_03_rejects_empty_constant_nan_and_bad_indices(tmp_path: Path):
    cfg = load_phase7_config(CFG_PATH)
    raw_path = ROOT / cfg["data_acquisition"]["raw_output_dir"] / "A2N8V0_sa.nii.gz"

    zero_vol = np.zeros((32, 32, 8), dtype=np.float32)
    const_vol = np.full((32, 32, 8), 42.0, dtype=np.float32)
    nan_vol = np.full((32, 32, 8), np.nan, dtype=np.float32)

    for bad in (zero_vol, const_vol, nan_vol):
        with pytest.raises(InvalidVolumeError):
            mask_free_preprocess_volume(bad, (1.5, 1.5, 10.0), reject_empty_or_constant=True)

    with pytest.raises(ValueError):
        preprocess_patient_ed_es(raw_path, 5, 5, cfg)

    with pytest.raises(IndexError):
        preprocess_patient_ed_es(raw_path, 0, 999, cfg)

    # Synthetic 4D file with identical frames -> raises InvalidVolumeError
    arr4d = np.random.RandomState(0).rand(16, 16, 4, 3).astype(np.float32) + 1.0
    arr4d[..., 1] = arr4d[..., 0]
    syn = tmp_path / "SAME_sa.nii.gz"
    nib.save(nib.Nifti1Image(arr4d, np.eye(4)), str(syn))
    with pytest.raises(InvalidVolumeError):
        preprocess_patient_ed_es(syn, 0, 1, cfg)
