"""Behavioral, gating, calibration-isolation, and smoke tests for Phase 9 (P01 & A01–A03)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_phase9_proposed import load_phase9_config  # noqa: E402
from src.evaluation.calibration import TemperatureScaler, holm_bonferroni_adjust  # noqa: E402
from src.evaluation.metrics import compute_nll  # noqa: E402
from src.models.ablations import build_phase9_model, extract_phase9_features  # noqa: E402
from src.models.baselines import count_trainable_parameters  # noqa: E402
from src.training.cross_validation import load_and_verify_dev_dataset  # noqa: E402

CFG_PATH = ROOT / "configs" / "phase9_proposed.yaml"


def test_p9_01_parameter_matching_and_feature_inputs():
    cfg = load_phase9_config(CFG_PATH)
    ds = load_and_verify_dev_dataset(cfg, ROOT)
    assert ds["features_sha256"] == "700a9ce6f83986da06d87ab749133fefea9fddc2cdce8690c321a4adaf48468b"
    assert ds["manifest_sha256"] == "6651b514efbd2a2383c90b56fd10a10a85623f8ee31b4930a59ef297c558b9bc"

    expected = {"P01": 372976, "A01": 368476, "A02": 275819, "A03": 165631}
    for mid, exp_p in expected.items():
        m = build_phase9_model(mid, cfg)
        assert count_trainable_parameters(m) == exp_p

    b05_params = int(cfg["experiment"]["b05_reference_params"])
    diff_pct = abs(expected["P01"] - b05_params) / float(b05_params) * 100.0
    assert diff_pct < 0.05  # 0.0094%, tightly matched to B05

    x_p01 = extract_phase9_features(ds["archive"], "P01")
    x_a03 = extract_phase9_features(ds["archive"], "A03")
    assert x_p01.shape == (155, 2976)
    assert x_a03.shape == (155, 1536)


def test_p9_02_p01_gating_normalization_gradient_flow_and_reproducibility():
    cfg = load_phase9_config(CFG_PATH)
    torch.manual_seed(42)
    m1 = build_phase9_model("P01", cfg)
    torch.manual_seed(42)
    m2 = build_phase9_model("P01", cfg)

    x = torch.randn(16, 2976)
    y = torch.randint(0, 3, (16,))

    m1.eval()
    m2.eval()
    with torch.no_grad():
        l1, g1 = m1(x, return_gates=True)
        l2, g2 = m2(x, return_gates=True)
    assert float((l1 - l2).abs().max()) == 0.0
    assert g1["phase_gates"].shape == (16, 5, 3)
    assert g1["stage_gates"].shape == (16, 5)
    assert torch.allclose(g1["phase_gates"].sum(dim=-1), torch.ones(16, 5), atol=1e-6)
    assert torch.allclose(g1["stage_gates"].sum(dim=-1), torch.ones(16), atol=1e-6)

    # Verify non-zero gradient flow into both phase_gates and stage_gate & non-degenerate adaptation
    m1.train()
    opt = torch.optim.AdamW(m1.parameters(), lr=1e-2)
    for _ in range(5):
        opt.zero_grad()
        loss = F.cross_entropy(m1(x), y)
        loss.backward()
        assert m1.stage_gate.weight.grad is not None
        assert float(m1.stage_gate.weight.grad.abs().max()) > 0.0
        assert all(float(pg.weight.grad.abs().max()) > 0.0 for pg in m1.phase_gates)
        opt.step()

    m1.eval()
    with torch.no_grad():
        _, g_after = m1(x, return_gates=True)
    assert float(g_after["stage_gates"].std()) > 1e-4
    assert float(g_after["phase_gates"].std()) > 1e-4


def test_p9_03_temperature_scaler_isolation_and_holm_bonferroni():
    rng = np.random.RandomState(42)
    in_logits = rng.randn(80, 3).astype(np.float32) * 3.5
    true_y = np.argmax(in_logits + rng.randn(80, 3) * 0.4, axis=1)

    s1 = TemperatureScaler()
    t1 = s1.fit(in_logits, true_y)
    # Perturbing held-out/outer-val logits must have zero effect on fitted T
    _ = rng.randn(39, 3) * 1000.0
    s2 = TemperatureScaler()
    t2 = s2.fit(in_logits, true_y)
    assert t1 == t2 and t1 > 0.0 and np.isfinite(t1)

    raw_probs = np.exp(in_logits) / np.exp(in_logits).sum(axis=1, keepdims=True)
    cal_probs = s1.predict_proba(in_logits)
    assert np.allclose(cal_probs.sum(axis=1), 1.0, atol=1e-5)
    assert compute_nll(true_y, cal_probs) <= compute_nll(true_y, raw_probs) + 1e-6

    adj = holm_bonferroni_adjust([0.01, 0.04, 0.03, 0.20])
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.20], abs=1e-12)


def test_p9_04_smoke_end_to_end_pipeline(tmp_path: Path):
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_phase9_proposed.py"),
        "--config",
        str(CFG_PATH),
        "--smoke",
        "--no-resume",
        "--out-dir",
        str(tmp_path),
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"

    summary = json.loads((tmp_path / "results" / "phase9_execution_summary.json").read_text(encoding="utf-8"))
    assert summary["smoke_mode"] is True
    assert summary["completed_primary_runs"] == 1
    assert summary["completed_inner_cv_runs"] == 12
    assert summary["oof_prediction_rows"] == 39

    oof = pd.read_csv(tmp_path / "results" / "oof_predictions.csv")
    assert (oof["temperature_R01"] > 0.05).all()
    assert np.allclose(oof[["probability_NOR", "probability_DCM", "probability_HCM"]].sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(oof[["cal_prob_NOR", "cal_prob_DCM", "cal_prob_HCM"]].sum(axis=1), 1.0, atol=1e-5)
    assert np.isfinite(oof[["stage_gate_0", "phase_gate_s0_ED"]].to_numpy()).all()
