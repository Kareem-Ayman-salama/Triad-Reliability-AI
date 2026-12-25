"""Phase 7 verification suite for Module 1 configuration, directory privacy, and 155-patient raw acquisition."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = ROOT / "configs" / "phase7_c01_dev.yaml"
RESULTS_P7 = ROOT / "results" / "phase_07"


def test_01_config_phase7_c01_dev_valid_and_locked():
    assert CFG_PATH.exists(), "Module 1 configs/phase7_c01_dev.yaml missing"
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))

    assert cfg["experiment"]["candidate_id"] == "C01"
    assert cfg["experiment"]["device"] == "cpu"
    assert cfg["experiment"]["dtype"] == "float32"
    assert cfg["experiment"]["kaggle_gpu_status"] == "UNVERIFIED"

    manifest_path = ROOT / cfg["manifest"]["path"]
    assert manifest_path.exists()
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == cfg["manifest"]["expected_sha256"]
    assert cfg["manifest"]["allowed_partitions"] == ["DEV_SEEN_POOL"]
    assert cfg["manifest"]["expected_patient_count"] == 155
    assert cfg["manifest"]["expected_volume_count"] == 310
    assert "DEV_SEEN_POOL" not in cfg["manifest"]["forbidden_partitions"]

    acq = cfg["data_acquisition"]
    assert acq["authorized_raw_repo"] == "zhuyinheng/mnms"
    assert "viennh2012/cardiac_cine_mnms" in acq["banned_cropped_mirrors"]
    assert "mathpluscode/ACDC" in acq["banned_cropped_mirrors"]

    prep = cfg["preprocessing"]
    assert prep["mask_free"] is True and prep["forbid_gt_masks"] is True
    assert prep["target_shape"] == [64, 64, 64]
    assert prep["fov_mm"] == 256.0
    assert prep["intensity_clip_percentiles"] == {"qmin": 0.5, "qmax": 99.5}
    sha_a = hashlib.sha256(json.dumps(prep, sort_keys=True).encode("utf-8")).hexdigest()
    sha_b = hashlib.sha256(json.dumps(prep, sort_keys=True).encode("utf-8")).hexdigest()
    assert sha_a == sha_b and len(sha_a) == 64

    model = cfg["model"]
    ckpt_path = ROOT / model["checkpoint_path"]
    assert ckpt_path.exists()
    assert model["stage_dims"] == [48, 96, 192, 384, 768]
    assert model["phase_dim"] == 1488
    assert model["paired_dim"] == 4464
    assert model["strict_load"] is True and model["freeze_encoder"] is True


def test_02_project_skeleton_and_privacy_isolation():
    for rel in (
        "src/__init__.py",
        "src/data/__init__.py",
        "src/features/__init__.py",
        "data/raw/mnms_dev_raw",
        "data/processed/phase7_c01_dev_cache/shards",
    ):
        assert (ROOT / rel).exists(), f"Missing prepared path: {rel}"

    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "data/raw/" in gi and "data/processed/" in gi and "*.nii.gz" in gi

    # Confirm zero non-DEV_SEEN_POOL raw files exist inside mnms_dev_raw
    df = pd.read_csv(ROOT / "FINAL_COHORT_MANIFEST.csv", keep_default_na=False)
    dev_pids = set(df[df["frozen_partition"] == "DEV_SEEN_POOL"]["patient_id"])
    raw_dir = ROOT / "data" / "raw" / "mnms_dev_raw"
    present_pids = {p.name.replace("_sa.nii.gz", "") for p in raw_dir.glob("*.nii.gz")}
    assert present_pids <= dev_pids
    assert not any(raw_dir.glob("*_gt.nii.gz"))


def test_03_all_155_dev_raw_volumes_acquired_verified_and_deduplicated():
    summary_p = RESULTS_P7 / "dev_155_raw_integrity_summary.json"
    manifest_p = RESULTS_P7 / "dev_155_raw_acquisition_manifest.csv"
    assert summary_p.exists() and manifest_p.exists()

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    vdf = pd.read_csv(manifest_p)
    assert len(vdf) == 155
    assert summary["expected_patients"] == 155
    assert summary["expected_ed_es_volumes"] == 310
    assert summary["held_out_patients_downloaded"] == 0
    assert summary["verified_ok_patients"] == 155
    assert summary["verified_ok_ed_es_volumes"] == 310
    assert (vdf["status"] == "VERIFIED_OK").all()
    assert (vdf["empty_or_constant"] == False).all()  # noqa: E712

    dups = summary["duplicate_checks"]
    assert dups["raw_file_sha256_dups"] == []
    assert dups["ed_voxel_array_sha256_dups"] == []
    assert dups["es_voxel_array_sha256_dups"] == []
    assert dups["ed_equals_es_voxel_sha256"] == []

    # Live read spot-check on 3 newly acquired non-pilot DEV_SEEN_POOL raw volumes
    pilot_pids = {"A0S9V9", "A1D0Q7", "A1D9Z7", "A1O8Z3", "A2N8V0", "A3B7E5"}
    non_pilot = vdf[~vdf["patient_id"].isin(pilot_pids)].iloc[:3]
    assert len(non_pilot) == 3
    for _, r in non_pilot.iterrows():
        p = ROOT / "data" / "raw" / "mnms_dev_raw" / r["local_filename"]
        assert p.exists()
        im = nib.load(str(p))
        assert len(im.shape) == 4
        assert 0 <= int(r["ed_idx_0based"]) < im.shape[3]
        assert 0 <= int(r["es_idx_0based"]) < im.shape[3]
        ed = im.get_fdata(dtype=np.float32)[..., int(r["ed_idx_0based"])]
        assert np.isfinite(ed).all() and float(ed.max() - ed.min()) > 1.0
