"""Phase 6 verification tests for the development-only CPU C01 end-to-end pilot."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results" / "phase_06"
MANIFEST_PATH = ROOT / "FINAL_COHORT_MANIFEST.csv"


def test_phase6_artifacts_exist():
    for fname in (
        "phase6_dev_pilot_metrics.json",
        "phase6_dev_pilot_per_patient.csv",
        "dev_pilot_c01_features.npz",
        "dev_pilot_c01_manifest.json",
    ):
        p = RESULTS_DIR / fname
        assert p.exists(), f"Missing Phase 6 evidence file: {p}"
        assert p.stat().st_size > 0


def test_phase6_dev_isolation_and_manifest_hashes():
    metrics = json.loads((RESULTS_DIR / "phase6_dev_pilot_metrics.json").read_text(encoding="utf-8"))
    cache_meta = json.loads((RESULTS_DIR / "dev_pilot_c01_manifest.json").read_text(encoding="utf-8"))
    df = pd.read_csv(MANIFEST_PATH, keep_default_na=False)
    live_manifest_sha = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()

    scope = metrics["scope_and_isolation"]
    assert scope["held_out_test_opened"] is False
    assert scope["gt_masks_opened_count"] == 0
    assert scope["partitions_used"] == ["DEV_SEEN_POOL"]
    assert scope["checkpoint_sha256_match"] is True
    assert scope["manifest_sha256_match"] is True
    assert scope["checkpoint_strict_load"] == "<All keys matched successfully>"
    assert scope["n_patients"] == 6
    assert scope["n_volumes_3d"] == 12

    assert cache_meta["cohort_manifest_sha256"] == live_manifest_sha
    assert cache_meta["frozen_partitions_included"] == ["DEV_SEEN_POOL"]
    sub = df[df["patient_id"].isin(cache_meta["patient_ids"])]
    assert len(sub) == 6
    assert (sub["frozen_partition"] == "DEV_SEEN_POOL").all()
    assert (sub["frame_index_convention"] == "0-based").all()


def test_phase6_feature_cache_reload_and_numerical_invariants():
    metrics = json.loads((RESULTS_DIR / "phase6_dev_pilot_metrics.json").read_text(encoding="utf-8"))
    cache_meta = json.loads((RESULTS_DIR / "dev_pilot_c01_manifest.json").read_text(encoding="utf-8"))
    npz_path = RESULTS_DIR / cache_meta["features_npz_file"]
    assert hashlib.sha256(npz_path.read_bytes()).hexdigest() == cache_meta["features_npz_sha256"]

    stage_dims = [48, 96, 192, 384, 768]
    with np.load(npz_path) as data:
        pids = data["patient_id"].tolist()
        assert pids == cache_meta["patient_ids"]
        ed_stages = [data[f"ed_stage_{s}"] for s in range(5)]
        es_stages = [data[f"es_stage_{s}"] for s in range(5)]
        for s_idx, dim in enumerate(stage_dims):
            assert ed_stages[s_idx].shape == (6, dim)
            assert es_stages[s_idx].shape == (6, dim)
            assert ed_stages[s_idx].dtype == np.float32
            assert es_stages[s_idx].dtype == np.float32

        ed_concat = data["ed_concat_1488"]
        es_concat = data["es_concat_1488"]
        paired = data["paired_4464"]
        assert ed_concat.shape == (6, 1488) and es_concat.shape == (6, 1488)
        assert paired.shape == (6, 4464)
        for arr in (ed_concat, es_concat, paired):
            assert arr.dtype == np.float32
            assert np.isfinite(arr).all()

        assert float(np.max(np.abs(np.concatenate(ed_stages, axis=1) - ed_concat))) == 0.0
        assert float(np.max(np.abs(np.concatenate(es_stages, axis=1) - es_concat))) == 0.0
        expected_paired = np.concatenate([ed_concat, es_concat, es_concat - ed_concat], axis=1)
        assert float(np.max(np.abs(expected_paired - paired))) == 0.0
        for i in range(6):
            assert float(np.max(np.abs(es_concat[i] - ed_concat[i]))) > 1e-4

    num = metrics["numerical_validity"]
    assert num["preprocessed_nan_or_inf_count"] == 0
    assert num["features_nan_or_inf_count"] == 0
    assert num["max_swinvit_pool_vs_head_diff"] == 0.0
    assert num["encoder_max_weight_delta"] == 0.0
    assert num["reload_max_abs_diff_all_float_arrays"] == 0.0

    timings = metrics["measured_timings_sec"]
    assert timings["load_and_mask_free_preproc_total_sec"] > 0.0
    assert timings["feature_extract_6patients_12vols_sec"] > 0.0
    assert timings["feature_serialization_sec"] > 0.0
    assert timings["reload_and_sha256_verify_sec"] > 0.0
    assert metrics["memory_mb"]["cpu_peak_rss_mb"] > 0.0
