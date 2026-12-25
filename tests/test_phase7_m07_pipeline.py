"""Integration acceptance tests for Module 7 (M07: scripts/extract_dev_features.py)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = sys.executable
SCRIPT_PATH = ROOT / "scripts" / "extract_dev_features.py"
CFG_PATH = ROOT / "configs" / "phase7_c01_dev.yaml"


def test_m07_01_two_patient_cold_and_resume_integration(tmp_path: Path):
    cache_dir = tmp_path / "cache"
    summary_p = tmp_path / "summary.json"
    csv_p = tmp_path / "per_patient.csv"

    # 1. Cold 2-patient end-to-end execution
    cmd_cold = [
        PYTHON_EXE,
        str(SCRIPT_PATH),
        "--config",
        str(CFG_PATH),
        "--no-resume",
        "--limit",
        "2",
        "--cache-dir",
        str(cache_dir),
        "--summary-out",
        str(summary_p),
        "--per-patient-csv",
        str(csv_p),
    ]
    proc_cold = subprocess.run(cmd_cold, cwd=str(ROOT), capture_output=True, text=True, check=False)
    assert proc_cold.returncode == 0, f"STDERR:\n{proc_cold.stderr}\nSTDOUT:\n{proc_cold.stdout}"

    s_cold = json.loads(summary_p.read_text(encoding="utf-8"))
    assert s_cold["valid_patients_cached"] == 2
    assert s_cold["valid_ed_es_volumes"] == 4
    assert s_cold["extracted_count"] == 2
    assert s_cold["resumed_skipped_count"] == 0
    assert s_cold["invalid_or_missing_count"] == 0
    assert s_cold["encoder_invariance"]["trainable_parameters"] == 0
    assert s_cold["encoder_invariance"]["changed_tensors"] == 0
    assert s_cold["encoder_invariance"]["encoder_max_weight_delta"] == 0.0
    assert s_cold["reload_verification"]["reload_max_abs_diff"] == 0.0
    assert s_cold["reload_verification"]["nan_or_inf_count"] == 0
    assert s_cold["cpu_peak_rss_mb"] > 100.0
    assert s_cold["duplicate_checks"]["raw_file_sha256_dups"] == []
    assert s_cold["duplicate_checks"]["ed_voxel_array_sha256_dups"] == []
    assert s_cold["duplicate_checks"]["es_voxel_array_sha256_dups"] == []
    assert s_cold["duplicate_checks"]["ed_equals_es_voxel_sha256"] == []
    assert s_cold["pilot_cross_check"]["compared_patients"] == ["A0S9V9", "A1D0Q7"]
    assert s_cold["pilot_cross_check"]["max_abs_diff"] < 1e-5

    merged_npz = Path(s_cold["merged_npz_path"])
    assert merged_npz.is_file()
    with np.load(merged_npz, allow_pickle=False) as data:
        assert data["patient_id"].tolist() == ["A0S9V9", "A1D0Q7"]
        assert data["ed_concat_1488"].shape == (2, 1488)
        assert data["paired_4464"].shape == (2, 4464)

    # 2. Resume run must verify existing shards and skip both patients without re-extracting
    summary_res = tmp_path / "summary_resume.json"
    csv_res = tmp_path / "per_patient_resume.csv"
    cmd_res = [
        PYTHON_EXE,
        str(SCRIPT_PATH),
        "--config",
        str(CFG_PATH),
        "--resume",
        "--limit",
        "2",
        "--cache-dir",
        str(cache_dir),
        "--summary-out",
        str(summary_res),
        "--per-patient-csv",
        str(csv_res),
    ]
    proc_res = subprocess.run(cmd_res, cwd=str(ROOT), capture_output=True, text=True, check=False)
    assert proc_res.returncode == 0, f"STDERR:\n{proc_res.stderr}\nSTDOUT:\n{proc_res.stdout}"

    s_res = json.loads(summary_res.read_text(encoding="utf-8"))
    assert s_res["valid_patients_cached"] == 2
    assert s_res["extracted_count"] == 0
    assert s_res["resumed_skipped_count"] == 2
    assert s_res["reload_verification"]["reload_max_abs_diff"] == 0.0
    df_res = pd.read_csv(csv_res)
    assert (df_res["status"] == "RESUMED_SKIP").all()
