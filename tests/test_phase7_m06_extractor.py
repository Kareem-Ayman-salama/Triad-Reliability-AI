"""Acceptance tests for Module 6 (M06: src/features/extractor.py)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.manifest import load_dev_manifest, load_phase7_config  # noqa: E402
from src.data.preprocessing import preprocess_patient_ed_es  # noqa: E402
from src.features.cache import STAGE_DIMS  # noqa: E402
from src.features.extractor import FrozenTriadExtractor  # noqa: E402

CFG_PATH = ROOT / "configs" / "phase7_c01_dev.yaml"
PILOT_NPZ = ROOT / "results" / "phase_06" / "dev_pilot_c01_features.npz"


def test_m06_01_rejects_tampered_checkpoint_sha256():
    cfg = copy.deepcopy(load_phase7_config(CFG_PATH))
    cfg["model"]["expected_checkpoint_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        FrozenTriadExtractor(cfg, project_root=ROOT)


def test_m06_02_strict_load_pool_equivalence_pilot_match_and_invariance():
    cfg = load_phase7_config(CFG_PATH)
    df, _ = load_dev_manifest(CFG_PATH, project_root=ROOT, verify_sha256=True)
    extractor = FrozenTriadExtractor(cfg, project_root=ROOT)
    assert extractor.load_message == "<All keys matched successfully>"

    row = df[df["patient_id"] == "A0S9V9"].iloc[0]
    raw_path = ROOT / cfg["data_acquisition"]["raw_output_dir"] / "A0S9V9_sa.nii.gz"
    prep = preprocess_patient_ed_es(
        raw_path, int(row["ed_frame_index"]), int(row["es_frame_index"]), cfg
    )

    pool_diff = extractor.verify_pool_matches_triad_head(prep["ed_volume"])
    assert pool_diff == 0.0

    feats = extractor.extract_patient_ed_es(prep["ed_volume"], prep["es_volume"])
    for idx, dim in enumerate(STAGE_DIMS):
        assert feats[f"ed_stage_{idx}"].shape == (dim,)
        assert feats[f"es_stage_{idx}"].shape == (dim,)
    assert feats["ed_concat_1488"].shape == (1488,)
    assert feats["es_concat_1488"].shape == (1488,)
    assert feats["phase_diff_1488"].shape == (1488,)
    assert feats["paired_4464"].shape == (4464,)
    assert float(np.max(np.abs(feats["es_concat_1488"] - feats["ed_concat_1488"]))) > 1e-4

    # Agreement with verified Phase 6 pilot feature cache for A0S9V9
    with np.load(PILOT_NPZ, allow_pickle=False) as pilot:
        pids = pilot["patient_id"].tolist()
        pos = pids.index("A0S9V9")
        pilot_paired = pilot["paired_4464"][pos]
    diff_vs_pilot = float(np.max(np.abs(feats["paired_4464"] - pilot_paired)))
    assert diff_vs_pilot < 1e-5

    inv = extractor.verify_frozen_invariance()
    assert inv["trainable_parameters"] == 0
    assert inv["non_none_grad_count"] == 0
    assert inv["changed_tensors"] == 0
    assert inv["encoder_max_weight_delta"] == 0.0
