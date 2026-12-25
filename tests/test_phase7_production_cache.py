"""Production Phase 7 verification tests for the 155-patient DEV_SEEN_POOL feature cache."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.manifest import compute_preproc_config_sha256, load_dev_manifest, load_phase7_config  # noqa: E402
from src.features.cache import STAGE_DIMS, Phase7FeatureCache  # noqa: E402

CFG_PATH = ROOT / "configs" / "phase7_c01_dev.yaml"
SUMMARY_PATH = ROOT / "results" / "phase_07" / "phase7_dev_extraction_summary.json"
PER_PATIENT_CSV = ROOT / "results" / "phase_07" / "phase7_dev_extraction_per_patient.csv"
PILOT_NPZ = ROOT / "results" / "phase_06" / "dev_pilot_c01_features.npz"


def test_prod_01_all_155_patients_and_310_volumes_verified():
    assert SUMMARY_PATH.is_file()
    assert PER_PATIENT_CSV.is_file()

    cfg = load_phase7_config(CFG_PATH)
    manifest_df, manifest_meta = load_dev_manifest(CFG_PATH, project_root=ROOT, verify_sha256=True)
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    per_pt = pd.read_csv(PER_PATIENT_CSV)

    assert summary["valid_patients_cached"] == 155
    assert summary["valid_ed_es_volumes"] == 310
    assert summary["invalid_or_missing_count"] == 0
    assert summary["held_out_unexpected_files"] == []
    assert summary["checkpoint_sha256"] == cfg["model"]["expected_checkpoint_sha256"]
    assert summary["preproc_config_sha256"] == compute_preproc_config_sha256(cfg)
    assert summary["cohort_manifest_sha256"] == manifest_meta["manifest_sha256"]
    assert summary["encoder_invariance"]["trainable_parameters"] == 0
    assert summary["encoder_invariance"]["changed_tensors"] == 0
    assert summary["encoder_invariance"]["encoder_max_weight_delta"] == 0.0
    assert summary["reload_verification"]["reload_max_abs_diff"] == 0.0
    assert summary["reload_verification"]["nan_or_inf_count"] == 0

    dups = summary["duplicate_checks"]
    assert dups["raw_file_sha256_dups"] == []
    assert dups["ed_voxel_array_sha256_dups"] == []
    assert dups["es_voxel_array_sha256_dups"] == []
    assert dups["ed_equals_es_voxel_sha256"] == []

    assert len(per_pt) == 155
    assert per_pt["patient_id"].tolist() == manifest_df["patient_id"].tolist()
    assert (per_pt["status"] != "INVALID").all()


def test_prod_02_archive_reload_shapes_hashes_and_pilot_equivalence():
    cfg = load_phase7_config(CFG_PATH)
    manifest_df, manifest_meta = load_dev_manifest(CFG_PATH, project_root=ROOT, verify_sha256=True)
    cache_cfg = cfg["cache"]
    cache = Phase7FeatureCache(
        ROOT / cache_cfg["cache_dir"],
        shards_subdir=cache_cfg["shards_subdir"],
        merged_filename=cache_cfg["merged_filename"],
        manifest_filename=cache_cfg["manifest_filename"],
    )

    verify_info = cache.verify_merged_archive(
        expected_checkpoint_sha256=cfg["model"]["expected_checkpoint_sha256"],
        expected_preproc_sha256=manifest_meta["preproc_config_sha256"],
        expected_manifest_sha256=manifest_meta["manifest_sha256"],
    )
    assert verify_info["patient_count"] == 155
    assert verify_info["reload_max_abs_diff"] == 0.0
    assert verify_info["nan_or_inf_count"] == 0

    merged_meta = json.loads(cache.merged_manifest_path.read_text(encoding="utf-8"))
    assert hashlib.sha256(cache.merged_npz_path.read_bytes()).hexdigest() == merged_meta["features_npz_sha256"]

    with np.load(cache.merged_npz_path, allow_pickle=False) as prod, np.load(
        PILOT_NPZ, allow_pickle=False
    ) as pilot:
        assert prod["patient_id"].tolist() == manifest_df["patient_id"].tolist()
        assert set(prod["frozen_partition"].tolist()) == {"DEV_SEEN_POOL"}
        for idx, dim in enumerate(STAGE_DIMS):
            assert prod[f"ed_stage_{idx}"].shape == (155, dim)
            assert prod[f"es_stage_{idx}"].shape == (155, dim)
        assert prod["ed_concat_1488"].shape == (155, 1488)
        assert prod["es_concat_1488"].shape == (155, 1488)
        assert prod["phase_diff_1488"].shape == (155, 1488)
        assert prod["paired_4464"].shape == (155, 4464)

        for key in ("ed_concat_1488", "es_concat_1488", "phase_diff_1488", "paired_4464"):
            assert prod[key].dtype == np.float32
            assert np.isfinite(prod[key]).all()

        # Verify all 6 Phase 6 pilot cases re-extracted identically
        prod_idx = {pid: i for i, pid in enumerate(prod["patient_id"].tolist())}
        for i, pid in enumerate(pilot["patient_id"].tolist()):
            j = prod_idx[pid]
            diff = float(np.max(np.abs(prod["paired_4464"][j] - pilot["paired_4464"][i])))
            assert diff < 1e-5, f"Pilot mismatch for {pid}: {diff}"
