"""Acceptance tests for Module 5 (M05: src/features/cache.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.manifest import compute_preproc_config_sha256, load_phase7_config  # noqa: E402
from src.features.cache import STAGE_DIMS, Phase7FeatureCache  # noqa: E402

CFG_PATH = ROOT / "configs" / "phase7_c01_dev.yaml"


def _dummy_features(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.RandomState(seed)
    ed_stages = [rng.randn(d).astype(np.float32) for d in STAGE_DIMS]
    es_stages = [rng.randn(d).astype(np.float32) for d in STAGE_DIMS]
    ed_cat = np.concatenate(ed_stages, axis=0).astype(np.float32)
    es_cat = np.concatenate(es_stages, axis=0).astype(np.float32)
    diff = (es_cat - ed_cat).astype(np.float32)
    paired = np.concatenate([ed_cat, es_cat, diff], axis=0).astype(np.float32)

    out = {f"ed_stage_{i}": ed_stages[i] for i in range(5)}
    out.update({f"es_stage_{i}": es_stages[i] for i in range(5)})
    out["ed_concat_1488"] = ed_cat
    out["es_concat_1488"] = es_cat
    out["phase_diff_1488"] = diff
    out["paired_4464"] = paired
    return out


def _dummy_meta(
    pid: str,
    *,
    ckpt_sha: str,
    preproc_sha: str,
    manifest_sha: str,
    raw_sha: str,
    ed_vox_sha: str,
    es_vox_sha: str,
) -> dict:
    return {
        "patient_id": pid,
        "dataset": "M&Ms",
        "frozen_partition": "DEV_SEEN_POOL",
        "vendor_code": "A",
        "clinical_center": "Center_1",
        "official_pathology": "DCM",
        "cv_fold_4_dev": 0,
        "raw_source": "zhuyinheng/mnms",
        "ed_frame_index": 0,
        "es_frame_index": 9,
        "raw_file_sha256": raw_sha,
        "ed_raw_voxel_sha256": ed_vox_sha,
        "es_raw_voxel_sha256": es_vox_sha,
        "checkpoint_sha256": ckpt_sha,
        "preproc_config_sha256": preproc_sha,
        "cohort_manifest_sha256": manifest_sha,
    }


def test_m05_01_atomic_shard_merge_reload_and_resume_skip(tmp_path: Path):
    cfg = load_phase7_config(CFG_PATH)
    ckpt_sha = cfg["model"]["expected_checkpoint_sha256"]
    preproc_sha = compute_preproc_config_sha256(cfg)
    manifest_sha = cfg["manifest"]["expected_sha256"]

    cache = Phase7FeatureCache(tmp_path / "cache")
    f1 = _dummy_features(1)
    f2 = _dummy_features(2)
    m1 = _dummy_meta(
        "P001", ckpt_sha=ckpt_sha, preproc_sha=preproc_sha, manifest_sha=manifest_sha,
        raw_sha="raw1", ed_vox_sha="ed1", es_vox_sha="es1"
    )
    m2 = _dummy_meta(
        "P002", ckpt_sha=ckpt_sha, preproc_sha=preproc_sha, manifest_sha=manifest_sha,
        raw_sha="raw2", ed_vox_sha="ed2", es_vox_sha="es2"
    )
    cache.save_patient_shard(m1, f1)
    cache.save_patient_shard(m2, f2)

    ok1, reason1 = cache.verify_patient_shard(
        "P001",
        expected_checkpoint_sha256=ckpt_sha,
        expected_preproc_sha256=preproc_sha,
        expected_manifest_sha256=manifest_sha,
        expected_raw_file_sha256="raw1",
    )
    assert ok1 is True and reason1 == "OK"

    # Stale preprocessing config hash must NOT pass resume verification
    ok_stale, reason_stale = cache.verify_patient_shard(
        "P001",
        expected_checkpoint_sha256=ckpt_sha,
        expected_preproc_sha256="stale_hash",
        expected_manifest_sha256=manifest_sha,
    )
    assert ok_stale is False and reason_stale == "preproc_config_sha256_mismatch"

    merged_meta = cache.merge_and_verify(
        ["P001", "P002"],
        expected_checkpoint_sha256=ckpt_sha,
        expected_preproc_sha256=preproc_sha,
        expected_manifest_sha256=manifest_sha,
        config=cfg,
        fail_on_duplicate=True,
    )
    assert merged_meta["patient_count"] == 2
    assert merged_meta["reload_verification"]["reload_max_abs_diff"] == 0.0
    assert merged_meta["reload_verification"]["nan_or_inf_count"] == 0


def test_m05_02_catches_tamper_nan_and_cross_patient_voxel_duplicate(tmp_path: Path):
    cfg = load_phase7_config(CFG_PATH)
    ckpt_sha = cfg["model"]["expected_checkpoint_sha256"]
    preproc_sha = compute_preproc_config_sha256(cfg)
    manifest_sha = cfg["manifest"]["expected_sha256"]

    cache = Phase7FeatureCache(tmp_path / "cache")
    f1 = _dummy_features(10)
    m1 = _dummy_meta(
        "P001", ckpt_sha=ckpt_sha, preproc_sha=preproc_sha, manifest_sha=manifest_sha,
        raw_sha="raw1", ed_vox_sha="same_ed_voxel", es_vox_sha="es1"
    )
    cache.save_patient_shard(m1, f1)

    # Corrupt 1 byte inside shard npz -> verify_patient_shard must fail
    shard_npz = cache.shards_dir / "P001.npz"
    raw_bytes = bytearray(shard_npz.read_bytes())
    raw_bytes[-5] ^= 0xFF
    shard_npz.write_bytes(bytes(raw_bytes))
    ok_tamper, reason_tamper = cache.verify_patient_shard(
        "P001",
        expected_checkpoint_sha256=ckpt_sha,
        expected_preproc_sha256=preproc_sha,
        expected_manifest_sha256=manifest_sha,
    )
    assert ok_tamper is False and reason_tamper == "shard_npz_sha256_mismatch"

    # Re-save clean P001 + P002 sharing identical ED voxel hash -> merge must catch duplicate
    cache.save_patient_shard(m1, f1)
    f2 = _dummy_features(11)
    m2 = _dummy_meta(
        "P002", ckpt_sha=ckpt_sha, preproc_sha=preproc_sha, manifest_sha=manifest_sha,
        raw_sha="raw2", ed_vox_sha="same_ed_voxel", es_vox_sha="es2"
    )
    cache.save_patient_shard(m2, f2)
    with pytest.raises(ValueError):
        cache.merge_and_verify(
            ["P001", "P002"],
            expected_checkpoint_sha256=ckpt_sha,
            expected_preproc_sha256=preproc_sha,
            expected_manifest_sha256=manifest_sha,
            config=cfg,
            fail_on_duplicate=True,
        )

    # NaN injection rejected on save
    bad_f = _dummy_features(12)
    bad_f["ed_stage_0"][0] = np.nan
    bad_m = _dummy_meta(
        "P003", ckpt_sha=ckpt_sha, preproc_sha=preproc_sha, manifest_sha=manifest_sha,
        raw_sha="raw3", ed_vox_sha="ed3", es_vox_sha="es3"
    )
    with pytest.raises(ValueError):
        cache.save_patient_shard(bad_m, bad_f)
