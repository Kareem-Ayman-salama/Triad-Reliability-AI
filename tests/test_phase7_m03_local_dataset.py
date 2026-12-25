"""Acceptance tests for Module 3 (M03: src/data/local_dataset.py)."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.local_dataset import (  # noqa: E402
    assert_no_banned_source_or_gt_path,
    resolve_local_dev_files,
)
from src.data.manifest import load_dev_manifest, load_phase7_config  # noqa: E402

CFG_PATH = ROOT / "configs" / "phase7_c01_dev.yaml"
REF_CSV = ROOT / "results" / "phase_07" / "dev_155_raw_acquisition_manifest.csv"


def test_m03_01_resolves_all_155_local_dev_files_matching_reference_hashes():
    cfg = load_phase7_config(CFG_PATH)
    df, _ = load_dev_manifest(CFG_PATH, project_root=ROOT, verify_sha256=True)

    resolved_df, summary = resolve_local_dev_files(
        df,
        cfg,
        project_root=ROOT,
        verify_headers=True,
        compute_sha256=True,
        reference_manifest_csv=REF_CSV,
        strict=True,
    )

    assert len(resolved_df) == 155
    assert summary["expected_patients"] == 155
    assert summary["verified_patients"] == 155
    assert summary["total_bytes"] == 3864441642
    assert summary["duplicate_raw_sha256"] == {}
    assert summary["unexpected_files"] == []
    assert summary["gt_files"] == []
    assert summary["tmp_files"] == []
    assert summary["errors"] == []
    assert (resolved_df["status"] == "VERIFIED_OK").all()


def test_m03_02_rejects_gt_mask_paths_and_banned_cropped_mirrors():
    cfg = load_phase7_config(CFG_PATH)
    banned = cfg["data_acquisition"]["banned_cropped_mirrors"]

    with pytest.raises(ValueError):
        assert_no_banned_source_or_gt_path("data/raw/mnms_dev_raw/A0S9V9_sa_gt.nii.gz", banned)

    with pytest.raises(ValueError):
        assert_no_banned_source_or_gt_path("viennh2012/cardiac_cine_mnms", banned)

    with pytest.raises(ValueError):
        assert_no_banned_source_or_gt_path("mathpluscode/ACDC", banned)

    with pytest.raises(ValueError):
        assert_no_banned_source_or_gt_path("data/raw/mnms_sample/A0S9V9_sa.nii.gz", banned)


def test_m03_03_rejects_missing_and_unexpected_heldout_files(tmp_path: Path):
    cfg = load_phase7_config(CFG_PATH)
    df, _ = load_dev_manifest(CFG_PATH, project_root=ROOT, verify_sha256=True)
    sub_df = df.iloc[:1].copy()
    pid = str(sub_df.iloc[0]["patient_id"])

    raw_dir = tmp_path / cfg["data_acquisition"]["raw_output_dir"]
    raw_dir.mkdir(parents=True)

    # Missing file -> strict mode raises
    with pytest.raises((FileNotFoundError, ValueError)):
        resolve_local_dev_files(
            sub_df, cfg, project_root=tmp_path, verify_headers=False, compute_sha256=False, strict=True
        )

    # Valid copied real file + an unexpected held-out filename -> raises ValueError
    src_file = ROOT / "data" / "raw" / "mnms_dev_raw" / f"{pid}_sa.nii.gz"
    shutil.copy2(src_file, raw_dir / f"{pid}_sa.nii.gz")
    shutil.copy2(src_file, raw_dir / "HELD_OUT_PID_sa.nii.gz")

    with pytest.raises(ValueError):
        resolve_local_dev_files(
            sub_df, cfg, project_root=tmp_path, verify_headers=True, compute_sha256=False, strict=True
        )
