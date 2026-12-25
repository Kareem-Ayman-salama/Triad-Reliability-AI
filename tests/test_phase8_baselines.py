"""Behavioral and leakage-prevention tests for Phase 8 baseline experiments."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    log_loss,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import compute_classification_and_calibration_metrics  # noqa: E402
from src.models.baselines import (  # noqa: E402
    build_baseline_model,
    count_trainable_parameters,
    extract_model_features,
)
from src.training.cross_validation import (  # noqa: E402
    get_inner_fold_splits,
    get_outer_fold_indices,
    load_and_verify_dev_dataset,
    load_phase8_config,
)
from src.training.trainer import (  # noqa: E402
    compute_inverse_class_weights,
    evaluate_model_inference,
    fit_train_scaler,
    train_single_split,
)

CFG_PATH = ROOT / "configs" / "phase8_baselines.yaml"


def test_p8_01_dataset_hashes_folds_and_zero_heldout_exposure():
    cfg = load_phase8_config(CFG_PATH)
    ds = load_and_verify_dev_dataset(cfg, ROOT)

    assert len(ds["patient_ids"]) == 155
    assert ds["features_sha256"] == "700a9ce6f83986da06d87ab749133fefea9fddc2cdce8690c321a4adaf48468b"
    assert ds["manifest_sha256"] == "6651b514efbd2a2383c90b56fd10a10a85623f8ee31b4930a59ef297c558b9bc"

    folds = ds["folds"]
    counts = {int(f): int((folds == f).sum()) for f in range(4)}
    assert counts == {0: 39, 1: 39, 2: 39, 3: 38}

    # Check strict outer and inner patient-level disjointness across every fold
    pids = ds["patient_ids"]
    for outer_f in range(4):
        tr_idx, va_idx = get_outer_fold_indices(folds, outer_f, patient_ids=pids)
        assert len(tr_idx) + len(va_idx) == 155
        inner_splits = get_inner_fold_splits(folds, outer_f, patient_ids=pids)
        assert len(inner_splits) == 3
        inner_val_union = set()
        for _, in_tr, in_va in inner_splits:
            assert len(set(in_tr.tolist()) & set(va_idx.tolist())) == 0
            assert len(set(in_va.tolist()) & set(va_idx.tolist())) == 0
            inner_val_union.update(in_va.tolist())
        assert inner_val_union == set(tr_idx.tolist())


def test_p8_02_baseline_architectures_distinct_and_parameter_matched():
    cfg = load_phase8_config(CFG_PATH)
    expected = {"B01": 3843, "B02": 3843, "B03": 7683, "B04": 16371, "B05": 373011}
    for mid, exp_p in expected.items():
        model = build_baseline_model(mid, cfg)
        assert count_trainable_parameters(model) == exp_p

    # Verify B05 vs planned P01 parameter match <= 5%
    planned_p01 = int(cfg["experiment"]["planned_p01_trainable_params"])
    diff_pct = abs(expected["B05"] - planned_p01) / float(planned_p01) * 100.0
    assert diff_pct < 5.0

    # Verify B03 and B04 inputs are mathematically distinct
    ds = load_and_verify_dev_dataset(cfg, ROOT)
    x_b03 = extract_model_features(ds["archive"], "B03")
    x_b04 = extract_model_features(ds["archive"], "B04")
    assert x_b03.shape == (155, 1536)
    assert x_b04.shape == (155, 2976)


def test_p8_03_training_only_scaler_class_weights_reproducibility_and_reload(tmp_path: Path):
    cfg = load_phase8_config(CFG_PATH)
    ds = load_and_verify_dev_dataset(cfg, ROOT)
    x_all = extract_model_features(ds["archive"], "B04")
    y_all = ds["labels"]
    tr_idx, va_idx = get_outer_fold_indices(ds["folds"], 0, patient_ids=ds["patient_ids"])

    # Training-only scaler invariance to outer_val perturbation
    m1, s1 = fit_train_scaler(x_all[tr_idx])
    x_pert = x_all.copy()
    x_pert[va_idx] = x_pert[va_idx] * 1000.0 + 5000.0
    m2, s2 = fit_train_scaler(x_pert[tr_idx])
    assert float(np.max(np.abs(m1 - m2))) == 0.0
    assert float(np.max(np.abs(s1 - s2))) == 0.0

    cw1 = compute_inverse_class_weights(y_all[tr_idx])
    y_pert = y_all.copy()
    y_pert[va_idx] = 0
    cw2 = compute_inverse_class_weights(y_pert[tr_idx])
    assert float(np.max(np.abs(cw1 - cw2))) == 0.0

    # Reproducibility across two runs + checkpoint reload exactness
    r1 = train_single_split(
        "B04", x_all[tr_idx], y_all[tr_idx], None, None, cfg, lr=0.001, weight_decay=0.01, seed=42, fixed_epochs=15
    )
    r2 = train_single_split(
        "B04", x_pert[tr_idx], y_pert[tr_idx], None, None, cfg, lr=0.001, weight_decay=0.01, seed=42, fixed_epochs=15
    )
    _, p1, _ = evaluate_model_inference(r1["model"], x_all[va_idx], r1["mean"], r1["std"])
    _, p2, _ = evaluate_model_inference(r2["model"], x_all[va_idx], r2["mean"], r2["std"])
    assert float(np.max(np.abs(p1 - p2))) == 0.0

    ckpt_p = tmp_path / "b04.pt"
    torch.save(r1["model"].state_dict(), ckpt_p)
    reloaded = build_baseline_model("B04", cfg)
    reloaded.load_state_dict(torch.load(ckpt_p, map_location="cpu", weights_only=True))
    _, p_rel, _ = evaluate_model_inference(reloaded, x_all[va_idx], r1["mean"], r1["std"])
    assert float(np.max(np.abs(p1 - p_rel))) == 0.0


def test_p8_04_metrics_match_sklearn_exact():
    rng = np.random.RandomState(42)
    y = rng.randint(0, 3, size=90)
    raw = rng.rand(90, 3) + 0.05
    probs = raw / raw.sum(axis=1, keepdims=True)
    preds = np.argmax(probs, axis=1)

    res = compute_classification_and_calibration_metrics(y, probs, ece_bins=15)
    assert res["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, preds), abs=1e-12)
    assert res["macro_f1"] == pytest.approx(f1_score(y, preds, average="macro"), abs=1e-12)
    assert res["macro_auroc"] == pytest.approx(roc_auc_score(y, probs, multi_class="ovr", average="macro"), abs=1e-12)
    assert res["nll"] == pytest.approx(log_loss(y, probs, labels=[0, 1, 2]), abs=1e-12)


def test_p8_05_smoke_end_to_end_pipeline(tmp_path: Path):
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_phase8_baselines.py"),
        "--config",
        str(CFG_PATH),
        "--smoke",
        "--no-resume",
        "--out-dir",
        str(tmp_path),
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    summary = json.loads((tmp_path / "results" / "phase8_execution_summary.json").read_text(encoding="utf-8"))
    assert summary["smoke_mode"] is True
    assert summary["completed_primary_runs"] == 1
    assert summary["completed_inner_cv_runs"] == 12
    assert summary["oof_prediction_rows"] == 39
    assert (tmp_path / "results" / "oof_predictions.csv").is_file()
    assert (tmp_path / "results" / "baseline_summary.csv").is_file()
