"""Acceptance tests for student-authored Module 2 (M02: src/data/manifest.py)."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CFG_PATH = ROOT / "configs" / "phase7_c01_dev.yaml"
EXPECTED_MANIFEST_SHA256 = "6651b514efbd2a2383c90b56fd10a10a85623f8ee31b4930a59ef297c558b9bc"
EXPECTED_PREPROC_SHA256 = "d539176b71ae32bbb98257de209dbfde04d33f837b1a0076dc6e6a15aba9900b"


def _require_manifest_module():
    target = ROOT / "src" / "data" / "manifest.py"
    if not target.exists():
        pytest.fail("Student module src/data/manifest.py is not yet implemented (M02 pending).")
    mod = importlib.import_module("src.data.manifest")
    return importlib.reload(mod)


def _write_temp_cfg_and_csv(
    tmp_path: Path,
    rows: list[dict],
    *,
    expected_patient_count: int | None = None,
    allowed_partitions: list[str] | None = None,
    expected_sha256_override: str | None = None,
) -> Path:
    base_cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    csv_path = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    csv_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()

    n_pts = len(rows) if expected_patient_count is None else expected_patient_count
    base_cfg["manifest"]["path"] = "manifest.csv"
    base_cfg["manifest"]["expected_sha256"] = expected_sha256_override or csv_sha
    base_cfg["manifest"]["expected_patient_count"] = n_pts
    base_cfg["manifest"]["expected_volume_count"] = n_pts * 2
    if allowed_partitions is not None:
        base_cfg["manifest"]["allowed_partitions"] = allowed_partitions

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(base_cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def _sample_row(
    *,
    patient_id: str = "P001",
    ed: int = 0,
    es: int = 10,
    convention: str = "0-based",
    partition: str = "DEV_SEEN_POOL",
) -> dict:
    return {
        "record_level": "INDIVIDUAL_PUBLIC_PID",
        "dataset": "M&Ms",
        "patient_id": patient_id,
        "frozen_partition": partition,
        "inclusion_status": "INCLUDED",
        "cv_fold_4_dev": 0,
        "official_challenge_split": "Training/Labeled",
        "vendor_code": "A",
        "vendor_name": "Siemens",
        "clinical_center": "Center_1",
        "official_pathology": "DCM",
        "is_core_3class_nor_dcm_hcm": True,
        "is_near_or_novel_ood_pathology": False,
        "has_ed_es_seg_masks": True,
        "ed_frame_index": ed,
        "es_frame_index": es,
        "frame_index_convention": convention,
        "phase4_sample_exposed": False,
        "exposure_history": "",
        "untouched_pixel_slice": True,
        "untouched_strict_no_header_slice": True,
        "raw_source": "zhuyinheng/mnms",
        "label_provenance": "UB M&Ms OpenDataset",
        "exclusion_or_caveat_reason": "",
        "manifest_version": "v1.0_phase5_remediation_frozen",
    }


def test_m02_01_load_config_and_canonical_preproc_sha256():
    m = _require_manifest_module()
    cfg = m.load_phase7_config(CFG_PATH)
    assert isinstance(cfg, dict)
    assert cfg["experiment"]["candidate_id"] == "C01"
    assert cfg["experiment"]["device"] == "cpu"
    assert cfg["experiment"]["dtype"] == "float32"

    preproc_sha = m.compute_preproc_config_sha256(cfg)
    assert preproc_sha == EXPECTED_PREPROC_SHA256
    assert preproc_sha == hashlib.sha256(
        json.dumps(cfg["preprocessing"], sort_keys=True).encode("utf-8")
    ).hexdigest()


def test_m02_02_load_real_dev_manifest_155_patients_and_isolation():
    m = _require_manifest_module()
    df, meta = m.load_dev_manifest(CFG_PATH, project_root=ROOT, verify_sha256=True)

    assert isinstance(df, pd.DataFrame)
    assert isinstance(meta, dict)
    assert len(df) == 155
    assert df["patient_id"].nunique() == 155
    assert df["patient_id"].tolist() == sorted(df["patient_id"].tolist())

    required_cols = {
        "patient_id",
        "dataset",
        "frozen_partition",
        "vendor_code",
        "clinical_center",
        "official_pathology",
        "cv_fold_4_dev",
        "ed_frame_index",
        "es_frame_index",
        "frame_index_convention",
        "raw_source",
    }
    assert required_cols.issubset(df.columns)

    assert set(df["frozen_partition"]) == {"DEV_SEEN_POOL"}
    assert set(df["dataset"]) == {"M&Ms"}
    assert set(df["frame_index_convention"]) == {"0-based"}
    if "record_level" in df.columns:
        assert "RESTRICTED_CHALLENGE_PLACEHOLDER" not in set(df["record_level"])
    if "inclusion_status" in df.columns:
        assert "EXCLUDED" not in set(df["inclusion_status"])

    assert pd.api.types.is_integer_dtype(df["ed_frame_index"])
    assert pd.api.types.is_integer_dtype(df["es_frame_index"])
    assert pd.api.types.is_integer_dtype(df["cv_fold_4_dev"])
    assert (df["ed_frame_index"] >= 0).all()
    assert (df["es_frame_index"] >= 0).all()
    assert set(df["cv_fold_4_dev"]).issubset({0, 1, 2, 3})
    assert (df["ed_frame_index"] != df["es_frame_index"]).all()
    assert int((df["ed_frame_index"] > df["es_frame_index"]).sum()) == 79

    assert meta["manifest_sha256"] == EXPECTED_MANIFEST_SHA256
    assert meta["preproc_config_sha256"] == EXPECTED_PREPROC_SHA256
    assert meta["allowed_partitions"] == ["DEV_SEEN_POOL"]
    assert meta["patient_count"] == 155
    assert meta["volume_count"] == 310


def test_m02_03_rejects_tampered_manifest_sha256(tmp_path: Path):
    m = _require_manifest_module()
    tampered_csv = tmp_path / "manifest.csv"
    tampered_csv.write_bytes((ROOT / "FINAL_COHORT_MANIFEST.csv").read_bytes() + b"\n")

    base_cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    base_cfg["manifest"]["path"] = "manifest.csv"
    base_cfg["manifest"]["expected_sha256"] = EXPECTED_MANIFEST_SHA256
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(base_cfg, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError):
        m.load_dev_manifest(cfg_path, project_root=tmp_path, verify_sha256=True)


def test_m02_04_rejects_forbidden_partition_in_config(tmp_path: Path):
    m = _require_manifest_module()
    cfg_path = _write_temp_cfg_and_csv(
        tmp_path,
        [_sample_row(patient_id="P001")],
        allowed_partitions=["DEV_SEEN_POOL", "TEST_SEEN"],
    )
    with pytest.raises(ValueError):
        cfg = m.load_phase7_config(cfg_path)
        m.load_dev_manifest(cfg_path, project_root=tmp_path, verify_sha256=True)
        assert "TEST_SEEN" not in cfg["manifest"]["allowed_partitions"]


def test_m02_05_rejects_duplicate_patient_id(tmp_path: Path):
    m = _require_manifest_module()
    cfg_path = _write_temp_cfg_and_csv(
        tmp_path,
        [_sample_row(patient_id="DUP01", ed=0, es=8), _sample_row(patient_id="DUP01", ed=1, es=9)],
        expected_patient_count=2,
    )
    with pytest.raises(ValueError):
        m.load_dev_manifest(cfg_path, project_root=tmp_path, verify_sha256=True)


def test_m02_06_rejects_equal_or_negative_ed_es_indices(tmp_path: Path):
    m = _require_manifest_module()
    cfg_equal = _write_temp_cfg_and_csv(
        tmp_path,
        [_sample_row(patient_id="EQ01", ed=5, es=5)],
        expected_patient_count=1,
    )
    with pytest.raises(ValueError):
        m.load_dev_manifest(cfg_equal, project_root=tmp_path, verify_sha256=True)

    neg_dir = tmp_path / "neg"
    neg_dir.mkdir()
    cfg_neg = _write_temp_cfg_and_csv(
        neg_dir,
        [_sample_row(patient_id="NEG01", ed=-1, es=8)],
        expected_patient_count=1,
    )
    with pytest.raises(ValueError):
        m.load_dev_manifest(cfg_neg, project_root=neg_dir, verify_sha256=True)


def test_m02_07_rejects_wrong_frame_convention_or_count_mismatch(tmp_path: Path):
    m = _require_manifest_module()
    cfg_conv = _write_temp_cfg_and_csv(
        tmp_path,
        [_sample_row(patient_id="CONV01", convention="1-based")],
        expected_patient_count=1,
    )
    with pytest.raises(ValueError):
        m.load_dev_manifest(cfg_conv, project_root=tmp_path, verify_sha256=True)

    cnt_dir = tmp_path / "cnt"
    cnt_dir.mkdir()
    cfg_cnt = _write_temp_cfg_and_csv(
        cnt_dir,
        [_sample_row(patient_id="ONLY1", convention="0-based")],
        expected_patient_count=155,
    )
    with pytest.raises(ValueError):
        m.load_dev_manifest(cfg_cnt, project_root=cnt_dir, verify_sha256=True)
