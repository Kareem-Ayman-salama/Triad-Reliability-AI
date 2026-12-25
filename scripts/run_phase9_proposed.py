"""End-to-end Phase 9 P01, controlled ablations (A01–A03), and R01 execution script."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.manifest import compute_file_sha256  # noqa: E402
from src.evaluation.calibration import TemperatureScaler, holm_bonferroni_adjust  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    bootstrap_patient_ci,
    compute_classification_and_calibration_metrics,
    paired_model_comparison,
)
from src.evaluation.plotting_phase9 import generate_phase9_figures  # noqa: E402
from src.models.ablations import build_phase9_model, extract_phase9_features  # noqa: E402
from src.models.baselines import CLASS_NAMES, count_trainable_parameters  # noqa: E402
from src.training.cross_validation import (  # noqa: E402
    get_inner_fold_splits,
    get_outer_fold_indices,
    load_and_verify_dev_dataset,
)
from src.training.trainer import (  # noqa: E402
    _atomic_write_bytes,
    _softmax_np,
    apply_scaler,
    compute_inverse_class_weights,
    fit_train_scaler,
    set_deterministic_seed,
)


def load_phase9_config(config_path: str | Path) -> dict[str, Any]:
    """Load locked Phase 9 configuration YAML and verify invariants."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing Phase 9 config: {path}")
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if cfg["inputs"]["allowed_partition"] != "DEV_SEEN_POOL":
        raise ValueError("Phase 9 allows DEV_SEEN_POOL only.")
    if list(cfg["experiment"]["class_names"]) != list(CLASS_NAMES):
        raise ValueError("Class order mismatch in Phase 9 config.")
    return cfg


def compute_phase9_config_sha256(config: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    _atomic_write_bytes(path, df.to_csv(index=False).encode("utf-8"))


def _evaluate_phase9_inference(
    model: nn.Module,
    x_eval: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], float]:
    x_s = apply_scaler(x_eval, mean, std)
    x_t = torch.from_numpy(np.ascontiguousarray(x_s, dtype=np.float32))
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits_t, gate_dict = model(x_t, return_gates=True)
        probs_t = torch.softmax(logits_t, dim=1)
    elapsed = time.perf_counter() - t0
    gates_np = {k: v.cpu().numpy().astype(np.float64) for k, v in gate_dict.items()}
    return (
        logits_t.cpu().numpy().astype(np.float64),
        probs_t.cpu().numpy().astype(np.float64),
        gates_np,
        float(elapsed),
    )


def _train_phase9_split(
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

    model = build_phase9_model(model_id, config)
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
            optimizer.zero_grad()
            logits = model(x_tr_s[batch_idx])
            loss = criterion(logits, y_tr_t[batch_idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
        scheduler.step()

        if x_val_t is not None and y_val is not None:
            model.eval()
            with torch.no_grad():
                v_logits = model(x_val_t).cpu().numpy().astype(np.float64)
                v_probs = _softmax_np(v_logits)
            m = compute_classification_and_calibration_metrics(y_val, v_probs)
            if float(m["nll"]) < best_nll - 1e-6:
                best_nll = float(m["nll"])
                best_bacc = float(m["balanced_accuracy"])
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


def _pad_gate_columns(phase_g: np.ndarray, stage_g: np.ndarray, row_i: int) -> dict[str, float]:
    """Flatten per-patient phase and stage gates into stable CSV columns."""
    out: dict[str, float] = {}
    # stage_g: (B, 5) for P01/A01/A02, (B, 1) for A03
    for s in range(5):
        out[f"stage_gate_{s}"] = float(stage_g[row_i, s]) if s < stage_g.shape[1] else float("nan")
        for p_idx, pname in enumerate(("ED", "ES", "DIFF")):
            val = float("nan")
            if s < phase_g.shape[1] and p_idx < phase_g.shape[2]:
                val = float(phase_g[row_i, s, p_idx])
            out[f"phase_gate_s{s}_{pname}"] = val
    return out


def run_phase9_outer_fold(
    model_id: str,
    outer_fold: int,
    seed: int,
    dataset: dict[str, Any],
    config: dict[str, Any],
    checkpoints_dir: Path,
    run_logs_dir: Path,
    *,
    resume: bool = True,
) -> dict[str, Any]:
    """Run inner CV on outer_train, fit R01 strictly on inner-OOF, refit, and predict outer_val."""
    ckpt_path = checkpoints_dir / f"{model_id}_fold{outer_fold}_seed{seed}.pt"
    json_path = run_logs_dir / f"{model_id}_fold{outer_fold}_seed{seed}.json"
    cfg_sha = compute_phase9_config_sha256(config)

    pids = dataset["patient_ids"]
    folds = dataset["folds"]
    labels = dataset["labels"]
    vendors = dataset["vendor_code"]
    x_all = extract_phase9_features(dataset["archive"], model_id)
    train_idx, val_idx = get_outer_fold_indices(folds, outer_fold, patient_ids=pids)

    if resume and ckpt_path.is_file() and json_path.is_file():
        try:
            saved = json.loads(json_path.read_text(encoding="utf-8"))
            if (
                saved.get("config_sha256") == cfg_sha
                and saved.get("features_sha256") == dataset["features_sha256"]
                and saved.get("checkpoint_sha256") == compute_file_sha256(ckpt_path)
            ):
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                model = build_phase9_model(model_id, config)
                model.load_state_dict(ckpt["model_state_dict"], strict=True)
                _, live_probs, _, _ = _evaluate_phase9_inference(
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

    t_in0 = time.perf_counter()
    inner_summary: list[dict[str, Any]] = []
    inner_oof_store: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for cfg_idx, (lr, wd) in enumerate(hp_grid):
        bacc_list, nll_list, ep_list = [], [], []
        in_logits_parts, in_labels_parts = [], []
        for in_fold, in_tr_idx, in_val_idx in inner_splits:
            in_seed = int(seed) * 1000 + int(outer_fold) * 100 + int(in_fold) * 10 + cfg_idx
            res_in = _train_phase9_split(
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
            in_logits_parts.append(res_in["val_logits"])
            in_labels_parts.append(labels[in_val_idx])

        inner_oof_store[cfg_idx] = (
            np.concatenate(in_logits_parts, axis=0),
            np.concatenate(in_labels_parts, axis=0),
        )
        inner_summary.append(
            {
                "cfg_idx": cfg_idx,
                "lr": lr,
                "weight_decay": wd,
                "mean_val_bacc": float(np.mean(bacc_list)),
                "mean_val_nll": float(np.mean(nll_list)),
                "mean_best_epoch": float(np.mean(ep_list)),
                "inner_runs": len(inner_splits),
            }
        )
    inner_cv_sec = time.perf_counter() - t_in0

    best_hp = max(inner_summary, key=lambda d: (round(d["mean_val_bacc"], 8), -round(d["mean_val_nll"], 8)))
    best_cfg_idx = int(best_hp["cfg_idx"])
    inner_oof_logits, inner_oof_labels = inner_oof_store[best_cfg_idx]

    # Fit R01 temperature scaling strictly on inner-CV OOF logits (zero outer_val leakage!)
    cal_cfg = config["calibration"]
    scaler_t = TemperatureScaler(min_temp=float(cal_cfg["min_temp"]), max_temp=float(cal_cfg["max_temp"]))
    fitted_temp = scaler_t.fit(inner_oof_logits, inner_oof_labels)

    refit_epochs = max(int(t_cfg["min_refit_epochs"]), int(round(best_hp["mean_best_epoch"])))
    t_ref0 = time.perf_counter()
    refit_res = _train_phase9_split(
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
    refit_sec = time.perf_counter() - t_ref0

    model = refit_res["model"]
    trainable_params = count_trainable_parameters(model)
    val_logits, val_probs, val_gates, infer_sec = _evaluate_phase9_inference(
        model, x_all[val_idx], refit_res["mean"], refit_res["std"]
    )
    val_cal_probs = scaler_t.predict_proba(val_logits)
    val_preds = np.argmax(val_probs, axis=1)

    buf = io.BytesIO()
    torch.save(
        {
            "model_id": model_id,
            "outer_fold": int(outer_fold),
            "seed": int(seed),
            "model_state_dict": model.state_dict(),
            "scaler_mean": refit_res["mean"],
            "scaler_std": refit_res["std"],
            "class_weights": refit_res["class_weights"],
            "temperature_r01": float(fitted_temp),
            "best_hyperparams": {"lr": float(best_hp["lr"]), "weight_decay": float(best_hp["weight_decay"])},
            "refit_epochs": int(refit_epochs),
            "trainable_params": int(trainable_params),
            "config_sha256": cfg_sha,
            "features_sha256": dataset["features_sha256"],
        },
        buf,
    )
    _atomic_write_bytes(ckpt_path, buf.getvalue())
    ckpt_sha = compute_file_sha256(ckpt_path)

    oof_records: list[dict[str, Any]] = []
    phase_g = val_gates["phase_gates"]
    stage_g = val_gates["stage_gates"]
    for row_i, idx in enumerate(val_idx.tolist()):
        true_idx = int(labels[idx])
        pred_idx = int(val_preds[row_i])
        rec_row: dict[str, Any] = {
            "patient_id": str(pids[idx]),
            "vendor_code": str(vendors[idx]),
            "fold_id": int(outer_fold),
            "seed": int(seed),
            "model_id": model_id,
            "true_label_idx": true_idx,
            "true_label": CLASS_NAMES[true_idx],
            "predicted_label_idx": pred_idx,
            "predicted_label": CLASS_NAMES[pred_idx],
            "temperature_R01": float(fitted_temp),
            "logit_NOR": float(val_logits[row_i, 0]),
            "logit_DCM": float(val_logits[row_i, 1]),
            "logit_HCM": float(val_logits[row_i, 2]),
            "probability_NOR": float(val_probs[row_i, 0]),
            "probability_DCM": float(val_probs[row_i, 1]),
            "probability_HCM": float(val_probs[row_i, 2]),
            "cal_prob_NOR": float(val_cal_probs[row_i, 0]),
            "cal_prob_DCM": float(val_cal_probs[row_i, 1]),
            "cal_prob_HCM": float(val_cal_probs[row_i, 2]),
        }
        rec_row.update(_pad_gate_columns(phase_g, stage_g, row_i))
        oof_records.append(rec_row)

    ece_bins = int(config["experiment"]["ece_bins"])
    fold_metrics_raw = compute_classification_and_calibration_metrics(labels[val_idx], val_probs, ece_bins=ece_bins)
    fold_metrics_cal = compute_classification_and_calibration_metrics(labels[val_idx], val_cal_probs, ece_bins=ece_bins)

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
        "fitted_temperature_r01": float(fitted_temp),
        "refit_epochs": int(refit_epochs),
        "trainable_params": int(trainable_params),
        "inner_cv_sec": round(inner_cv_sec, 4),
        "refit_sec": round(refit_sec, 4),
        "total_train_sec": round(inner_cv_sec + refit_sec, 4),
        "inference_sec": round(infer_sec, 6),
        "inference_ms_per_patient": round((infer_sec * 1000.0) / float(len(val_idx)), 4),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "config_sha256": cfg_sha,
        "features_sha256": dataset["features_sha256"],
        "fold_metrics": fold_metrics_raw,
        "fold_metrics_calibrated": fold_metrics_cal,
        "oof_records": oof_records,
        "resumed_from_checkpoint": False,
    }
    _atomic_write_bytes(json_path, json.dumps(run_record, indent=2).encode("utf-8"))
    return run_record


def _gate_entropy(weights: np.ndarray) -> np.ndarray:
    """Normalized Shannon entropy in [0, 1] per row for gate distributions."""
    k = weights.shape[1]
    if k <= 1:
        return np.zeros(len(weights), dtype=np.float64)
    w = np.clip(weights, 1e-8, 1.0)
    return (-np.sum(w * np.log(w), axis=1)) / np.log(float(k))


def run_phase9(
    *,
    config_path: str | Path,
    resume: bool = True,
    smoke: bool = False,
    out_dir_override: str | Path | None = None,
    project_root: Path = ROOT,
) -> dict[str, Any]:
    """Execute complete Phase 9 proposed adapter, ablations, R01 calibration, stats, and figures."""
    t_wall0 = time.perf_counter()
    cfg_p = Path(config_path)
    cfg_p = cfg_p if cfg_p.is_absolute() else (project_root / cfg_p)
    config = load_phase9_config(cfg_p)
    dataset = load_and_verify_dev_dataset(config, project_root)
    cfg_sha = compute_phase9_config_sha256(config)

    models_list = ["P01"] if smoke else list(config["models"].keys())
    seeds_list = [42] if smoke else [int(s) for s in config["experiment"]["seeds"]]
    folds_list = [0] if smoke else [int(f) for f in config["experiment"]["folds"]]

    if out_dir_override is not None:
        base_out = Path(out_dir_override)
        base_out = base_out if base_out.is_absolute() else (project_root / base_out)
        results_dir = base_out / "results"
        figures_dir = base_out / "figures"
        checkpoints_dir = base_out / "checkpoints"
    else:
        results_dir = project_root / config["outputs"]["results_dir"]
        figures_dir = project_root / config["outputs"]["figures_dir"]
        checkpoints_dir = project_root / config["outputs"]["checkpoints_dir"]

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    run_logs_dir = results_dir / "run_logs"
    run_logs_dir.mkdir(parents=True, exist_ok=True)

    run_records: list[dict[str, Any]] = []
    tracker_rows: list[dict[str, Any]] = []
    fold_metric_rows: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []

    total_runs = len(models_list) * len(seeds_list) * len(folds_list)
    run_idx = 0
    for model_id in models_list:
        for seed in seeds_list:
            for outer_fold in folds_list:
                run_idx += 1
                rec = run_phase9_outer_fold(
                    model_id,
                    outer_fold,
                    seed,
                    dataset,
                    config,
                    checkpoints_dir,
                    run_logs_dir,
                    resume=resume,
                )
                run_records.append(rec)
                fm = rec["fold_metrics"]
                fmc = rec["fold_metrics_calibrated"]
                fold_metric_rows.append(
                    {
                        "model_id": model_id,
                        "seed": seed,
                        "fold_id": outer_fold,
                        "n_val": rec["n_outer_val"],
                        "best_lr": rec["best_lr"],
                        "best_weight_decay": rec["best_weight_decay"],
                        "fitted_temperature_r01": rec["fitted_temperature_r01"],
                        "refit_epochs": rec["refit_epochs"],
                        "balanced_accuracy": fm["balanced_accuracy"],
                        "macro_f1": fm["macro_f1"],
                        "accuracy": fm["accuracy"],
                        "macro_auroc": fm["macro_auroc"],
                        "nll_uncal": fm["nll"],
                        "ece_uncal": fm["ece"],
                        "nll_cal_R01": fmc["nll"],
                        "brier_cal_R01": fmc["brier_score"],
                        "ece_cal_R01": fmc["ece"],
                        "total_train_sec": rec["total_train_sec"],
                        "inference_ms_per_patient": rec["inference_ms_per_patient"],
                    }
                )
                tracker_rows.append(
                    {
                        "run_id": f"{model_id}_f{outer_fold}_s{seed}",
                        "model_id": model_id,
                        "fold_id": outer_fold,
                        "seed": seed,
                        "inner_cv_runs": rec["inner_cv_runs"],
                        "status": "COMPLETED",
                        "resumed_from_checkpoint": rec["resumed_from_checkpoint"],
                        "trainable_params": rec["trainable_params"],
                        "best_lr": rec["best_lr"],
                        "best_weight_decay": rec["best_weight_decay"],
                        "fitted_temperature_r01": rec["fitted_temperature_r01"],
                        "refit_epochs": rec["refit_epochs"],
                        "total_train_sec": rec["total_train_sec"],
                        "checkpoint_sha256": rec["checkpoint_sha256"],
                    }
                )
                oof_rows.extend(rec["oof_records"])
                _write_csv(pd.DataFrame(tracker_rows), results_dir / "experiment_tracker.csv")
                if run_idx % 4 == 0 or run_idx == total_runs:
                    print(
                        f"[Phase9] Run {run_idx}/{total_runs} | {model_id} f{outer_fold} s{seed} "
                        f"BAcc={fm['balanced_accuracy']:.4f} T*={rec['fitted_temperature_r01']:.3f} "
                        f"NLL({fm['nll']:.3f}->{fmc['nll']:.3f}) t={rec['total_train_sec']:.2f}s",
                        flush=True,
                    )

    oof_df = pd.DataFrame(oof_rows).sort_values(["model_id", "seed", "patient_id"]).reset_index(drop=True)
    fold_df = pd.DataFrame(fold_metric_rows)
    tracker_df = pd.DataFrame(tracker_rows)
    _write_csv(oof_df, results_dir / "oof_predictions.csv")
    _write_csv(fold_df, results_dir / "fold_metrics.csv")
    _write_csv(tracker_df, results_dir / "experiment_tracker.csv")

    ece_bins = int(config["experiment"]["ece_bins"])
    pcols_raw = ["probability_NOR", "probability_DCM", "probability_HCM"]
    pcols_cal = ["cal_prob_NOR", "cal_prob_DCM", "cal_prob_HCM"]

    seed_rows: list[dict[str, Any]] = []
    per_class_seed_rows: list[dict[str, Any]] = []
    for model_id in models_list:
        for seed in seeds_list:
            sub = oof_df[(oof_df["model_id"] == model_id) & (oof_df["seed"] == seed)].sort_values("patient_id")
            y_t = sub["true_label_idx"].to_numpy(dtype=np.int64)
            sub_runs = [r for r in run_records if r["model_id"] == model_id and r["seed"] == seed]
            for variant, cols in [("uncalibrated", pcols_raw), ("calibrated_R01", pcols_cal)]:
                probs = sub[cols].to_numpy(dtype=np.float64)
                m = compute_classification_and_calibration_metrics(y_t, probs, ece_bins=ece_bins)
                seed_rows.append(
                    {
                        "model_id": model_id,
                        "variant": variant,
                        "seed": seed,
                        "n_patients": m["n_patients"],
                        "trainable_params": int(sub_runs[0]["trainable_params"]),
                        "mean_temperature_r01": float(sub["temperature_R01"].mean()),
                        "balanced_accuracy": m["balanced_accuracy"],
                        "macro_f1": m["macro_f1"],
                        "accuracy": m["accuracy"],
                        "macro_auroc": m["macro_auroc"],
                        "macro_auprc": m["macro_auprc"],
                        "mcc": m["mcc"],
                        "nll": m["nll"],
                        "brier_score": m["brier_score"],
                        "ece": m["ece"],
                        "confusion_matrix_json": json.dumps(m["confusion_matrix"]),
                        "total_train_sec_4folds": round(sum(float(r["total_train_sec"]) for r in sub_runs), 4),
                        "mean_inference_ms_per_patient": round(float(np.mean([r["inference_ms_per_patient"] for r in sub_runs])), 4),
                    }
                )
                for cname in CLASS_NAMES:
                    per_class_seed_rows.append(
                        {"model_id": model_id, "variant": variant, "seed": seed, "class_name": cname, **m["per_class"][cname]}
                    )

    results_df = pd.DataFrame(seed_rows)
    _write_csv(results_df, results_dir / "proposed_results.csv")

    per_class_seed_df = pd.DataFrame(per_class_seed_rows)
    pc_agg: list[dict[str, Any]] = []
    for model_id in models_list:
        for variant in ("uncalibrated", "calibrated_R01"):
            for cname in CLASS_NAMES:
                sub = per_class_seed_df[
                    (per_class_seed_df["model_id"] == model_id)
                    & (per_class_seed_df["variant"] == variant)
                    & (per_class_seed_df["class_name"] == cname)
                ]
                pc_agg.append(
                    {
                        "model_id": model_id,
                        "variant": variant,
                        "class_name": cname,
                        "support": int(sub["support"].iloc[0]),
                        "precision_mean": float(sub["precision"].mean()),
                        "precision_std": float(sub["precision"].std(ddof=1)) if len(sub) > 1 else 0.0,
                        "sensitivity_mean": float(sub["sensitivity"].mean()),
                        "sensitivity_std": float(sub["sensitivity"].std(ddof=1)) if len(sub) > 1 else 0.0,
                        "specificity_mean": float(sub["specificity"].mean()),
                        "specificity_std": float(sub["specificity"].std(ddof=1)) if len(sub) > 1 else 0.0,
                        "f1_score_mean": float(sub["f1_score"].mean()),
                        "f1_score_std": float(sub["f1_score"].std(ddof=1)) if len(sub) > 1 else 0.0,
                        "auroc_mean": float(sub["auroc"].mean()),
                        "auroc_std": float(sub["auroc"].std(ddof=1)) if len(sub) > 1 else 0.0,
                        "auprc_mean": float(sub["auprc"].mean()),
                        "auprc_std": float(sub["auprc"].std(ddof=1)) if len(sub) > 1 else 0.0,
                    }
                )
    per_class_summary_df = pd.DataFrame(pc_agg)
    _write_csv(per_class_summary_df, results_dir / "per_class_metrics.csv")

    n_boot = 200 if smoke else int(config["experiment"]["bootstrap_resamples"])
    boot_seed = int(config["experiment"]["bootstrap_seed"])
    summary_rows: list[dict[str, Any]] = []
    ens_probs_map: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}

    for model_id in models_list:
        for variant, cols in [("uncalibrated", pcols_raw), ("calibrated_R01", pcols_cal)]:
            sub_res = results_df[(results_df["model_id"] == model_id) & (results_df["variant"] == variant)]
            ens = oof_df[oof_df["model_id"] == model_id].groupby("patient_id", sort=True).agg(
                {"true_label_idx": "first", **{c: "mean" for c in cols}}
            )
            y_ens = ens["true_label_idx"].to_numpy(dtype=np.int64)
            p_ens = ens[cols].to_numpy(dtype=np.float64)
            ens_probs_map[(model_id, variant)] = (y_ens, p_ens)

            ci = (
                bootstrap_patient_ci(y_ens, p_ens, n_resamples=n_boot, seed=boot_seed, ece_bins=ece_bins)
                if not smoke
                else {
                    m: {
                        "point": float(sub_res[m].mean()),
                        "ci_low_95": float(sub_res[m].mean()),
                        "ci_high_95": float(sub_res[m].mean()),
                    }
                    for m in ("balanced_accuracy", "macro_f1", "accuracy", "macro_auroc", "nll", "brier_score", "ece")
                }
            )
            summary_rows.append(
                {
                    "model_id": model_id,
                    "variant": variant,
                    "model_name": config["models"][model_id]["name"],
                    "trainable_params": int(sub_res["trainable_params"].iloc[0]),
                    "mean_temperature_r01": float(sub_res["mean_temperature_r01"].mean()),
                    "balanced_accuracy_mean": float(sub_res["balanced_accuracy"].mean()),
                    "balanced_accuracy_std": float(sub_res["balanced_accuracy"].std(ddof=1)) if len(sub_res) > 1 else 0.0,
                    "balanced_accuracy_3seed_ens": ci["balanced_accuracy"]["point"],
                    "balanced_accuracy_ci_low": ci["balanced_accuracy"]["ci_low_95"],
                    "balanced_accuracy_ci_high": ci["balanced_accuracy"]["ci_high_95"],
                    "macro_f1_mean": float(sub_res["macro_f1"].mean()),
                    "macro_f1_std": float(sub_res["macro_f1"].std(ddof=1)) if len(sub_res) > 1 else 0.0,
                    "macro_f1_3seed_ens": ci["macro_f1"]["point"],
                    "macro_f1_ci_low": ci["macro_f1"]["ci_low_95"],
                    "macro_f1_ci_high": ci["macro_f1"]["ci_high_95"],
                    "accuracy_mean": float(sub_res["accuracy"].mean()),
                    "macro_auroc_mean": float(sub_res["macro_auroc"].mean()),
                    "macro_auroc_std": float(sub_res["macro_auroc"].std(ddof=1)) if len(sub_res) > 1 else 0.0,
                    "macro_auroc_ci_low": ci["macro_auroc"]["ci_low_95"],
                    "macro_auroc_ci_high": ci["macro_auroc"]["ci_high_95"],
                    "macro_auprc_mean": float(sub_res["macro_auprc"].mean()),
                    "mcc_mean": float(sub_res["mcc"].mean()),
                    "nll_mean": float(sub_res["nll"].mean()),
                    "nll_std": float(sub_res["nll"].std(ddof=1)) if len(sub_res) > 1 else 0.0,
                    "brier_mean": float(sub_res["brier_score"].mean()),
                    "ece_mean": float(sub_res["ece"].mean()),
                    "ece_std": float(sub_res["ece"].std(ddof=1)) if len(sub_res) > 1 else 0.0,
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    _write_csv(summary_df, results_dir / "proposed_summary.csv")

    ablation_df = summary_df[summary_df["variant"] == "uncalibrated"].copy()
    _write_csv(ablation_df, results_dir / "ablation_results.csv")

    efficiency_rows: list[dict[str, Any]] = []
    for model_id in models_list:
        sub_runs = [r for r in run_records if r["model_id"] == model_id]
        efficiency_rows.append(
            {
                "model_id": model_id,
                "trainable_params": int(sub_runs[0]["trainable_params"]),
                "num_outer_runs": len(sub_runs),
                "num_inner_runs": sum(int(r["inner_cv_runs"]) for r in sub_runs),
                "total_train_sec_all_runs": round(sum(float(r["total_train_sec"]) for r in sub_runs), 4),
                "mean_inner_cv_sec_per_outer_fold": round(float(np.mean([r["inner_cv_sec"] for r in sub_runs])), 4),
                "mean_refit_sec_per_outer_fold": round(float(np.mean([r["refit_sec"] for r in sub_runs])), 4),
                "mean_total_train_sec_per_outer_fold": round(float(np.mean([r["total_train_sec"] for r in sub_runs])), 4),
                "mean_inference_ms_per_patient": round(float(np.mean([r["inference_ms_per_patient"] for r in sub_runs])), 4),
            }
        )
    efficiency_df = pd.DataFrame(efficiency_rows)
    _write_csv(efficiency_df, results_dir / "training_efficiency.csv")

    # Gating diagnostic analysis
    gate_rows: list[dict[str, Any]] = []
    for model_id in models_list:
        sub = oof_df[oof_df["model_id"] == model_id]
        if model_id in ("P01", "A01", "A02"):
            s_mat = sub[[f"stage_gate_{s}" for s in range(5)]].to_numpy(dtype=np.float64)
            s_ent = float(np.mean(_gate_entropy(s_mat)))
            for s in range(5):
                gate_rows.append(
                    {
                        "model_id": model_id,
                        "group": "ALL",
                        "gate_type": "stage_gate",
                        "stage_idx": s,
                        "component": f"stage_{s}",
                        "mean": float(s_mat[:, s].mean()),
                        "std": float(s_mat[:, s].std()),
                        "min": float(s_mat[:, s].min()),
                        "max": float(s_mat[:, s].max()),
                        "normalized_entropy": s_ent,
                    }
                )
        for s in range(5 if model_id != "A03" else 1):
            ph_names = ("ED", "ES") if model_id == "A02" else ("ED", "ES", "DIFF")
            p_mat = sub[[f"phase_gate_s{s}_{pn}" for pn in ph_names]].to_numpy(dtype=np.float64)
            p_ent = float(np.mean(_gate_entropy(p_mat)))
            for idx_p, pn in enumerate(ph_names):
                gate_rows.append(
                    {
                        "model_id": model_id,
                        "group": "ALL",
                        "gate_type": "phase_gate",
                        "stage_idx": s,
                        "component": pn,
                        "mean": float(p_mat[:, idx_p].mean()),
                        "std": float(p_mat[:, idx_p].std()),
                        "min": float(p_mat[:, idx_p].min()),
                        "max": float(p_mat[:, idx_p].max()),
                        "normalized_entropy": p_ent,
                    }
                )
        if model_id == "P01":
            for grp_col in ("true_label", "vendor_code"):
                for grp_val, grp_df in sub.groupby(grp_col, sort=True):
                    s_mat = grp_df[[f"stage_gate_{s}" for s in range(5)]].to_numpy(dtype=np.float64)
                    for s in range(5):
                        gate_rows.append(
                            {
                                "model_id": model_id,
                                "group": f"{grp_col}={grp_val}",
                                "gate_type": "stage_gate",
                                "stage_idx": s,
                                "component": f"stage_{s}",
                                "mean": float(s_mat[:, s].mean()),
                                "std": float(s_mat[:, s].std()),
                                "min": float(s_mat[:, s].min()),
                                "max": float(s_mat[:, s].max()),
                                "normalized_entropy": float(np.mean(_gate_entropy(s_mat))),
                            }
                        )
    gate_df = pd.DataFrame(gate_rows)
    _write_csv(gate_df, results_dir / "gating_analysis.csv")

    # Paired statistical comparisons against Phase 8 B04/B05 and Phase 9 A01-A03
    p8_oof = pd.read_csv(project_root / config["inputs"]["phase8_oof_predictions"])
    p8_summary = pd.read_csv(project_root / config["inputs"]["phase8_summary"])
    p8_eff = pd.read_csv(project_root / "results" / "phase_08" / "training_efficiency.csv")

    stat_rows: list[dict[str, Any]] = []
    if not smoke and ("P01", "uncalibrated") in ens_probs_map:
        for base_id in ("B04", "B05"):
            sub_b = p8_oof[p8_oof["model_id"] == base_id].groupby("patient_id", sort=True).agg(
                {"true_label_idx": "first", **{c: "mean" for c in pcols_raw}}
            )
            ens_probs_map[(base_id, "uncalibrated")] = (
                sub_b["true_label_idx"].to_numpy(dtype=np.int64),
                sub_b[pcols_raw].to_numpy(dtype=np.float64),
            )

        pairs_meta = [
            ("P01_vs_B05", "B05", "P01", "primary"),
            ("P01_vs_B04", "B04", "P01", "secondary"),
            ("P01_vs_A01", "A01", "P01", "secondary"),
            ("P01_vs_A02", "A02", "P01", "secondary"),
            ("P01_vs_A03", "A03", "P01", "secondary"),
        ]
        for cname, ma, mb, tier in pairs_meta:
            ya, pa = ens_probs_map[(ma, "uncalibrated")]
            yb, pb = ens_probs_map[(mb, "uncalibrated")]
            assert np.array_equal(ya, yb)
            comp = paired_model_comparison(ya, pa, pb, n_resamples=n_boot, seed=boot_seed)
            for mname in ("balanced_accuracy", "macro_f1", "macro_auroc"):
                stat_rows.append(
                    {
                        "comparison": cname,
                        "tier": tier,
                        "model_a": ma,
                        "model_b": mb,
                        "metric": mname,
                        "estimate_b_minus_a": comp[mname]["point_diff"],
                        "ci_low_95": comp[mname]["ci_low_95"],
                        "ci_high_95": comp[mname]["ci_high_95"],
                        "p_value": comp[mname]["p_value"],
                        "p_value_holm": comp[mname]["p_value"] if tier == "primary" else np.nan,
                        "mcnemar_p_value": comp["mcnemar_p_value"],
                        "mcnemar_b_better_a_wrong": comp["mcnemar_b_better_a_wrong"],
                        "mcnemar_a_better_b_wrong": comp["mcnemar_a_better_b_wrong"],
                    }
                )

    stat_df = pd.DataFrame(stat_rows)
    if len(stat_df):
        for mname in ("balanced_accuracy", "macro_f1", "macro_auroc"):
            sec_mask = (stat_df["tier"] == "secondary") & (stat_df["metric"] == mname)
            adj = holm_bonferroni_adjust(stat_df.loc[sec_mask, "p_value"].tolist())
            stat_df.loc[sec_mask, "p_value_holm"] = adj
    _write_csv(stat_df, results_dir / "paired_statistical_comparison.csv")

    # Diagnostic checks (NOR confusion, confidence correct/wrong, vendor-stratified P01)
    diagnostics: dict[str, Any] = {}
    if "P01" in models_list:
        p01_oof_all = oof_df[oof_df["model_id"] == "P01"]
        p01_ens_df = p01_oof_all.groupby("patient_id", sort=True).agg(
            {"true_label_idx": "first", "vendor_code": "first", **{c: "mean" for c in pcols_raw}, **{c: "mean" for c in pcols_cal}}
        )
        y_e = p01_ens_df["true_label_idx"].to_numpy(dtype=np.int64)
        p_e = p01_ens_df[pcols_raw].to_numpy(dtype=np.float64)
        p_ce = p01_ens_df[pcols_cal].to_numpy(dtype=np.float64)
        preds_e = np.argmax(p_e, axis=1)
        conf_raw = np.max(p_e, axis=1)
        conf_cal = np.max(p_ce, axis=1)
        correct_mask = preds_e == y_e
        diagnostics["nor_confusion_counts_ens"] = {
            "NOR_pred_NOR": int(np.sum((y_e == 0) & (preds_e == 0))),
            "NOR_pred_DCM": int(np.sum((y_e == 0) & (preds_e == 1))),
            "NOR_pred_HCM": int(np.sum((y_e == 0) & (preds_e == 2))),
        }
        diagnostics["confidence_correct_vs_incorrect"] = {
            "raw_conf_correct_mean": float(conf_raw[correct_mask].mean()) if correct_mask.any() else None,
            "raw_conf_incorrect_mean": float(conf_raw[~correct_mask].mean()) if (~correct_mask).any() else None,
            "cal_conf_correct_mean": float(conf_cal[correct_mask].mean()) if correct_mask.any() else None,
            "cal_conf_incorrect_mean": float(conf_cal[~correct_mask].mean()) if (~correct_mask).any() else None,
        }
        vendor_perf = {}
        for v_code, v_df in p01_ens_df.groupby("vendor_code", sort=True):
            if len(set(v_df["true_label_idx"])) == 3:
                vm = compute_classification_and_calibration_metrics(
                    v_df["true_label_idx"].to_numpy(dtype=np.int64),
                    v_df[pcols_raw].to_numpy(dtype=np.float64),
                    ece_bins=ece_bins,
                )
                vendor_perf[str(v_code)] = {
                    "n_patients": len(v_df),
                    "balanced_accuracy": vm["balanced_accuracy"],
                    "macro_f1": vm["macro_f1"],
                    "macro_auroc": vm["macro_auroc"],
                }
        diagnostics["dev_vendor_stratified_confounded_with_center"] = vendor_perf

    # Scientific assessment rule (objective, pre-defined threshold)
    hypothesis_assessment = "SMOKE_TEST_ONLY"
    if not smoke and len(stat_df):
        prim_row = stat_df[(stat_df["comparison"] == "P01_vs_B05") & (stat_df["metric"] == "balanced_accuracy")].iloc[0]
        p01_mean_bacc = float(
            summary_df[(summary_df["model_id"] == "P01") & (summary_df["variant"] == "uncalibrated")]["balanced_accuracy_mean"].iloc[0]
        )
        b05_mean_bacc = float(p8_summary[p8_summary["model_id"] == "B05"]["balanced_accuracy_mean"].iloc[0])
        delta_mean = p01_mean_bacc - b05_mean_bacc
        delta_ens = float(prim_row["estimate_b_minus_a"])
        p_val = float(prim_row["p_value"])
        if delta_ens > 0.0 and p_val < 0.05 and delta_mean > 0.0:
            hypothesis_assessment = "SUPERIORITY SUPPORTED"
        elif delta_mean > 0.005 or delta_ens > 0.005:
            hypothesis_assessment = "PROMISING BUT INCONCLUSIVE"
        elif delta_mean >= -0.01 and delta_ens >= -0.01:
            hypothesis_assessment = "NO DEMONSTRATED IMPROVEMENT"
        else:
            hypothesis_assessment = "INFERIOR PERFORMANCE"

    generated_figs: list[str] = []
    if not smoke and set(models_list) == {"P01", "A01", "A02", "A03"}:
        generated_figs = generate_phase9_figures(
            phase8_summary_df=p8_summary,
            phase9_summary_df=summary_df,
            per_class_df=per_class_summary_df,
            phase8_oof_df=p8_oof,
            phase9_oof_df=oof_df,
            efficiency_df=efficiency_df,
            phase8_eff_df=p8_eff,
            figures_dir=figures_dir,
        )

    p01_params = int(config["models"]["P01"]["expected_trainable_params"])
    b05_params = int(config["experiment"]["b05_reference_params"])
    param_diff_pct = round(abs(p01_params - b05_params) / float(b05_params) * 100.0, 4)

    exec_summary = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "phase_id": config["experiment"]["phase_id"],
        "protocol_version": config["experiment"]["protocol_version"],
        "smoke_mode": bool(smoke),
        "authoring_disclosure": config["experiment"]["authoring_disclosure"],
        "device": config["experiment"]["device"],
        "dtype": config["experiment"]["dtype"],
        "kaggle_gpu_status": config["experiment"]["kaggle_gpu_status"],
        "primary_metric": config["experiment"]["primary_metric"],
        "features_npz_sha256": dataset["features_sha256"],
        "cohort_manifest_sha256": dataset["manifest_sha256"],
        "config_sha256": cfg_sha,
        "held_out_partitions_locked": list(config["inputs"]["forbidden_partitions"]),
        "held_out_access_count": 0,
        "completed_primary_runs": int(len(run_records)),
        "completed_inner_cv_runs": int(sum(r["inner_cv_runs"] for r in run_records)),
        "oof_prediction_rows": int(len(oof_df)),
        "p01_trainable_params": p01_params,
        "b05_trainable_params": b05_params,
        "p01_vs_b05_param_diff_pct": param_diff_pct,
        "diagnostics": diagnostics,
        "scientific_hypothesis_assessment": hypothesis_assessment,
        "generated_figures": generated_figs,
        "total_wall_sec": round(time.perf_counter() - t_wall0, 4),
    }
    _atomic_write_bytes(
        results_dir / "phase9_execution_summary.json",
        json.dumps(exec_summary, indent=2).encode("utf-8"),
    )
    return exec_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Phase 9 proposed adapter & ablations.")
    parser.add_argument("--config", default="configs/phase9_proposed.yaml")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--smoke", action="store_true", default=False)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    res = run_phase9(
        config_path=args.config,
        resume=args.resume,
        smoke=args.smoke,
        out_dir_override=args.out_dir,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
