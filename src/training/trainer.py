"""Deterministic CPU training, nested inner-CV selection, checkpointing, and sanity checks."""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
import time
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from src.data.manifest import compute_file_sha256
from src.evaluation.metrics import compute_classification_and_calibration_metrics
from src.models.baselines import (
    CLASS_NAMES,
    build_baseline_model,
    count_trainable_parameters,
    extract_model_features,
)
from src.training.cross_validation import get_inner_fold_splits, get_outer_fold_indices


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.tmp")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, dest)


def set_deterministic_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch CPU seeds deterministically."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.use_deterministic_algorithms(True)


def fit_train_scaler(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit zero-mean unit-variance feature scaler strictly on training partition."""
    x = np.asarray(x_train, dtype=np.float32)
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = x.std(axis=0, dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-6, np.float32(1.0), std)
    return mean, std


def apply_scaler(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Apply previously fitted training-fold standardization."""
    return ((np.asarray(x, dtype=np.float32) - mean) / std).astype(np.float32)


def compute_inverse_class_weights(y_train: np.ndarray, num_classes: int = 3) -> np.ndarray:
    """Compute N / (K * count_k) class weights strictly from training labels."""
    counts = np.bincount(np.asarray(y_train, dtype=np.int64), minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = float(len(y_train)) / (float(num_classes) * counts)
    return weights.astype(np.float32)


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return (exps / np.sum(exps, axis=1, keepdims=True)).astype(np.float64)


def evaluate_model_inference(
    model: nn.Module,
    x_eval: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run deterministic CPU evaluation forward pass and return logits, probs, elapsed_sec."""
    x_scaled = apply_scaler(x_eval, mean, std)
    x_t = torch.from_numpy(np.ascontiguousarray(x_scaled, dtype=np.float32))
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits_t = model(x_t)
        probs_t = torch.softmax(logits_t, dim=1)
    elapsed = time.perf_counter() - t0
    return (
        logits_t.cpu().numpy().astype(np.float64),
        probs_t.cpu().numpy().astype(np.float64),
        float(elapsed),
    )


def train_single_split(
    model_id: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_val: np.ndarray | None,
    y_val: np.ndarray | None,
    config: dict[str, Any],
    *,
    lr: float,
    weight_decay: float,
    seed: int,
    fixed_epochs: int | None = None,
) -> dict[str, Any]:
    """Train one baseline split on CPU FP32 using training-only normalization and weights."""
    set_deterministic_seed(seed)
    t_cfg = config["training"]
    max_epochs = int(fixed_epochs if fixed_epochs is not None else t_cfg["max_epochs"])
    patience = int(t_cfg["early_stopping_patience"])
    batch_size = int(t_cfg["batch_size"])
    grad_clip = float(t_cfg["grad_clip_norm"])

    mean, std = fit_train_scaler(x_tr)
    x_tr_s = torch.from_numpy(np.ascontiguousarray(apply_scaler(x_tr, mean, std), dtype=np.float32))
    y_tr_t = torch.from_numpy(np.ascontiguousarray(y_tr, dtype=np.int64))
    class_weights = compute_inverse_class_weights(y_tr, num_classes=len(CLASS_NAMES))
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights))

    model = build_baseline_model(model_id, config)
    model.to("cpu").float()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, max_epochs), eta_min=float(lr) * 0.05
    )

    x_val_t = (
        torch.from_numpy(np.ascontiguousarray(apply_scaler(x_val, mean, std), dtype=np.float32))
        if x_val is not None
        else None
    )

    best_nll = float("inf")
    best_bacc = -1.0
    best_epoch = max_epochs
    best_state: dict[str, torch.Tensor] | None = None
    best_val_logits: np.ndarray | None = None
    best_val_probs: np.ndarray | None = None
    epochs_no_improve = 0

    n_tr = len(x_tr_s)
    gen = torch.Generator(device="cpu")

    for epoch in range(1, max_epochs + 1):
        model.train()
        gen.manual_seed(int(seed) * 10000 + epoch)
        perm = torch.randperm(n_tr, generator=gen)
        for start in range(0, n_tr, batch_size):
            batch_idx = perm[start : start + batch_size]
            xb = x_tr_s[batch_idx]
            yb = y_tr_t[batch_idx]
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
        scheduler.step()

        if x_val_t is not None and y_val is not None:
            model.eval()
            with torch.no_grad():
                v_logits = model(x_val_t).cpu().numpy().astype(np.float64)
                v_probs = _softmax_np(v_logits)
            metrics = compute_classification_and_calibration_metrics(y_val, v_probs)
            val_nll = float(metrics["nll"])
            val_bacc = float(metrics["balanced_accuracy"])
            if val_nll < best_nll - 1e-6:
                best_nll = val_nll
                best_bacc = val_bacc
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_logits = v_logits
                best_val_probs = v_probs
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience and epoch >= int(t_cfg["min_refit_epochs"]):
                    break

    if x_val_t is not None and best_state is not None:
        model.load_state_dict(best_state, strict=True)
        return {
            "model": model,
            "mean": mean,
            "std": std,
            "class_weights": class_weights,
            "best_epoch": int(best_epoch),
            "best_val_nll": float(best_nll),
            "best_val_bacc": float(best_bacc),
            "val_logits": best_val_logits,
            "val_probs": best_val_probs,
        }

    return {
        "model": model,
        "mean": mean,
        "std": std,
        "class_weights": class_weights,
        "best_epoch": int(max_epochs),
    }


def _checkpoint_payload_to_bytes(payload: dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    torch.save(payload, buf)
    return buf.getvalue()


def run_nested_outer_fold(
    model_id: str,
    outer_fold: int,
    seed: int,
    dataset: dict[str, Any],
    config: dict[str, Any],
    checkpoints_dir: str | Path,
    *,
    run_artifacts_dir: str | Path | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Run inner-CV hyperparameter selection on outer_train, refit, and predict outer_val."""
    ckpt_dir = Path(checkpoints_dir)
    art_dir = Path(run_artifacts_dir) if run_artifacts_dir is not None else (ckpt_dir / "run_logs")
    ckpt_path = ckpt_dir / f"{model_id}_fold{outer_fold}_seed{seed}.pt"
    json_path = art_dir / f"{model_id}_fold{outer_fold}_seed{seed}.json"

    pids = dataset["patient_ids"]
    folds = dataset["folds"]
    labels = dataset["labels"]
    x_all = extract_model_features(dataset["archive"], model_id)
    train_idx, val_idx = get_outer_fold_indices(folds, outer_fold, patient_ids=pids)

    if resume and ckpt_path.is_file() and json_path.is_file():
        try:
            saved = json.loads(json_path.read_text(encoding="utf-8"))
            if (
                saved.get("config_sha256") == dataset["config_sha256"]
                and saved.get("features_sha256") == dataset["features_sha256"]
                and saved.get("checkpoint_sha256") == compute_file_sha256(ckpt_path)
            ):
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                model = build_baseline_model(model_id, config)
                model.load_state_dict(ckpt["model_state_dict"], strict=True)
                _, live_probs, _ = evaluate_model_inference(
                    model, x_all[val_idx], ckpt["scaler_mean"], ckpt["scaler_std"]
                )
                saved_probs = np.asarray(
                    [[r["probability_NOR"], r["probability_DCM"], r["probability_HCM"]] for r in saved["oof_records"]],
                    dtype=np.float64,
                )
                if np.max(np.abs(live_probs - saved_probs)) < 1e-6:
                    saved["resumed_from_checkpoint"] = True
                    return saved
        except Exception:  # noqa: BLE001
            pass

    t_cfg = config["training"]
    lr_grid = [float(v) for v in t_cfg["hyperparameter_grid"]["lr"]]
    wd_grid = [float(v) for v in t_cfg["hyperparameter_grid"]["weight_decay"]]
    hp_grid = list(product(lr_grid, wd_grid))
    inner_splits = get_inner_fold_splits(folds, outer_fold, patient_ids=pids)

    t_inner_start = time.perf_counter()
    inner_summary: list[dict[str, Any]] = []
    for cfg_idx, (lr, wd) in enumerate(hp_grid):
        bacc_list, nll_list, ep_list = [], [], []
        for in_fold, in_tr_idx, in_val_idx in inner_splits:
            in_seed = int(seed) * 1000 + int(outer_fold) * 100 + int(in_fold) * 10 + cfg_idx
            res_in = train_single_split(
                model_id,
                x_all[in_tr_idx],
                labels[in_tr_idx],
                x_all[in_val_idx],
                labels[in_val_idx],
                config,
                lr=lr,
                weight_decay=wd,
                seed=in_seed,
            )
            bacc_list.append(res_in["best_val_bacc"])
            nll_list.append(res_in["best_val_nll"])
            ep_list.append(res_in["best_epoch"])
        inner_summary.append(
            {
                "lr": lr,
                "weight_decay": wd,
                "mean_val_bacc": float(np.mean(bacc_list)),
                "mean_val_nll": float(np.mean(nll_list)),
                "mean_best_epoch": float(np.mean(ep_list)),
                "inner_runs": len(inner_splits),
            }
        )
    inner_cv_sec = time.perf_counter() - t_inner_start

    # Select solely by inner-CV balanced accuracy (tie-breaker: lowest inner-CV NLL)
    best_hp = max(inner_summary, key=lambda d: (round(d["mean_val_bacc"], 8), -round(d["mean_val_nll"], 8)))
    refit_epochs = max(int(t_cfg["min_refit_epochs"]), int(round(best_hp["mean_best_epoch"])))

    t_refit_start = time.perf_counter()
    refit_res = train_single_split(
        model_id,
        x_all[train_idx],
        labels[train_idx],
        None,
        None,
        config,
        lr=float(best_hp["lr"]),
        weight_decay=float(best_hp["weight_decay"]),
        seed=int(seed) * 100 + int(outer_fold),
        fixed_epochs=refit_epochs,
    )
    refit_sec = time.perf_counter() - t_refit_start

    model = refit_res["model"]
    trainable_params = count_trainable_parameters(model)
    val_logits, val_probs, infer_sec = evaluate_model_inference(
        model, x_all[val_idx], refit_res["mean"], refit_res["std"]
    )
    val_preds = np.argmax(val_probs, axis=1)

    ckpt_payload = {
        "model_id": model_id,
        "outer_fold": int(outer_fold),
        "seed": int(seed),
        "model_state_dict": model.state_dict(),
        "scaler_mean": refit_res["mean"],
        "scaler_std": refit_res["std"],
        "class_weights": refit_res["class_weights"],
        "best_hyperparams": {"lr": float(best_hp["lr"]), "weight_decay": float(best_hp["weight_decay"])},
        "refit_epochs": int(refit_epochs),
        "trainable_params": int(trainable_params),
        "config_sha256": dataset["config_sha256"],
        "features_sha256": dataset["features_sha256"],
    }
    _atomic_write_bytes(ckpt_path, _checkpoint_payload_to_bytes(ckpt_payload))
    ckpt_sha = compute_file_sha256(ckpt_path)

    oof_records: list[dict[str, Any]] = []
    for row_i, idx in enumerate(val_idx.tolist()):
        true_idx = int(labels[idx])
        pred_idx = int(val_preds[row_i])
        oof_records.append(
            {
                "patient_id": str(pids[idx]),
                "fold_id": int(outer_fold),
                "seed": int(seed),
                "model_id": model_id,
                "true_label_idx": true_idx,
                "true_label": CLASS_NAMES[true_idx],
                "predicted_label_idx": pred_idx,
                "predicted_label": CLASS_NAMES[pred_idx],
                "logit_NOR": float(val_logits[row_i, 0]),
                "logit_DCM": float(val_logits[row_i, 1]),
                "logit_HCM": float(val_logits[row_i, 2]),
                "probability_NOR": float(val_probs[row_i, 0]),
                "probability_DCM": float(val_probs[row_i, 1]),
                "probability_HCM": float(val_probs[row_i, 2]),
            }
        )

    fold_metrics = compute_classification_and_calibration_metrics(labels[val_idx], val_probs)
    run_record = {
        "model_id": model_id,
        "outer_fold": int(outer_fold),
        "seed": int(seed),
        "n_outer_train": int(len(train_idx)),
        "n_outer_val": int(len(val_idx)),
        "inner_cv_runs": int(len(hp_grid) * len(inner_splits)),
        "best_lr": float(best_hp["lr"]),
        "best_weight_decay": float(best_hp["weight_decay"]),
        "best_inner_val_bacc": float(best_hp["mean_val_bacc"]),
        "best_inner_val_nll": float(best_hp["mean_val_nll"]),
        "refit_epochs": int(refit_epochs),
        "trainable_params": int(trainable_params),
        "inner_cv_sec": round(inner_cv_sec, 4),
        "refit_sec": round(refit_sec, 4),
        "total_train_sec": round(inner_cv_sec + refit_sec, 4),
        "inference_sec": round(infer_sec, 6),
        "inference_ms_per_patient": round((infer_sec * 1000.0) / float(len(val_idx)), 4),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "config_sha256": dataset["config_sha256"],
        "features_sha256": dataset["features_sha256"],
        "fold_metrics": fold_metrics,
        "inner_cv_summary": inner_summary,
        "oof_records": oof_records,
        "resumed_from_checkpoint": False,
    }
    _atomic_write_bytes(json_path, json.dumps(run_record, indent=2).encode("utf-8"))
    return run_record


def run_majority_class_reference(dataset: dict[str, Any], folds_list: list[int]) -> dict[str, Any]:
    """Evaluate strict training-fold majority-class predictor across all DEV_SEEN_POOL patients."""
    labels = dataset["labels"]
    folds = dataset["folds"]
    pids = dataset["patient_ids"]
    oof_probs = np.zeros((len(labels), len(CLASS_NAMES)), dtype=np.float64)
    oof_preds = np.zeros(len(labels), dtype=np.int64)

    for f in folds_list:
        tr_idx, va_idx = get_outer_fold_indices(folds, f, patient_ids=pids)
        counts = np.bincount(labels[tr_idx], minlength=len(CLASS_NAMES)).astype(np.float64)
        priors = counts / np.sum(counts)
        maj_cls = int(np.argmax(counts))
        # Assign tiny epsilon only to confirm majority argmax matches maj_cls cleanly
        oof_probs[va_idx] = priors
        oof_preds[va_idx] = maj_cls

    metrics = compute_classification_and_calibration_metrics(labels, oof_probs)
    return {
        "model_id": "M00_MAJORITY",
        "metrics": metrics,
    }


def run_label_permutation_sanity_check(
    dataset: dict[str, Any],
    config: dict[str, Any],
    *,
    model_id: str = "B04",
    seed: int = 42,
) -> dict[str, Any]:
    """Permute training-fold labels only to verify zero accidental label leakage."""
    labels = dataset["labels"]
    folds = dataset["folds"]
    pids = dataset["patient_ids"]
    x_all = extract_model_features(dataset["archive"], model_id)
    rng = np.random.RandomState(seed)
    oof_probs = np.zeros((len(labels), len(CLASS_NAMES)), dtype=np.float64)

    for f in config["experiment"]["folds"]:
        tr_idx, va_idx = get_outer_fold_indices(folds, int(f), patient_ids=pids)
        y_tr_perm = rng.permutation(labels[tr_idx])
        res = train_single_split(
            model_id,
            x_all[tr_idx],
            y_tr_perm,
            None,
            None,
            config,
            lr=0.001,
            weight_decay=0.01,
            seed=seed * 100 + int(f),
            fixed_epochs=60,
        )
        _, v_probs, _ = evaluate_model_inference(res["model"], x_all[va_idx], res["mean"], res["std"])
        oof_probs[va_idx] = v_probs

    metrics = compute_classification_and_calibration_metrics(labels, oof_probs)
    return {
        "model_id": f"SANITY_PERM_{model_id}",
        "seed": seed,
        "metrics": metrics,
    }
