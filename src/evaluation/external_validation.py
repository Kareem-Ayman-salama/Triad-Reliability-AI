"""Phase 10 frozen model inference, dev R01 reconstruction, classwise ECE, and paired stats."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import binomtest

from src.data.manifest import compute_file_sha256
from src.evaluation.calibration import TemperatureScaler, _softmax_np
from src.evaluation.metrics import (
    _bootstrap_metric_bundle,
    compute_ece,
    validate_probabilities,
)
from src.evaluation.selective_prediction import compute_aurc_and_eaurc
from src.models.ablations import build_phase9_model, extract_phase9_features
from src.models.baselines import (
    CLASS_NAMES,
    build_baseline_model,
    count_trainable_parameters,
    extract_model_features,
)
from src.training.cross_validation import (
    get_inner_fold_splits,
    get_outer_fold_indices,
    load_and_verify_dev_dataset,
    load_phase8_config,
)
from src.training.trainer import apply_scaler, train_single_split


def _resolve(path_str: str | Path, root: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (root / p)


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def verify_all_phase10_checkpoints(config: dict[str, Any], project_root: Path) -> dict[str, dict[tuple[int, int], dict[str, Any]]]:
    """Verify SHA-256, trainable parameters, features SHA-256, and scaler shapes for all 48 checkpoints."""
    expected_feat_sha = str(config["inputs"]["expected_dev_features_npz_sha256"]).lower()
    expected_dims = {"B04": 2976, "B05": 4464, "P01": 2976, "A01": 2976}
    verified: dict[str, dict[tuple[int, int], dict[str, Any]]] = {}

    for model_id, spec in config["candidates"].items():
        items = spec["checkpoints"]
        if len(items) != 12:
            raise ValueError(f"Expected 12 checkpoints for {model_id}, got {len(items)}")
        m_map: dict[tuple[int, int], dict[str, Any]] = {}
        for item in items:
            f_id = int(item["fold_id"])
            s_id = int(item["seed"])
            ckpt_p = _resolve(item["path"], project_root)
            live_sha = compute_file_sha256(ckpt_p)
            if live_sha != str(item["sha256"]).lower():
                raise ValueError(f"Checkpoint SHA-256 mismatch for {ckpt_p}: {live_sha} != {item['sha256']}")

            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            if int(ck["trainable_params"]) != int(spec["trainable_params"]):
                raise ValueError(f"Trainable param mismatch in {ckpt_p}")
            if str(ck.get("features_sha256", "")).lower() != expected_feat_sha:
                raise ValueError(f"Features SHA-256 mismatch in {ckpt_p}")
            if tuple(np.asarray(ck["scaler_mean"]).shape) != (expected_dims[model_id],):
                raise ValueError(f"Scaler mean shape mismatch in {ckpt_p}")
            if tuple(np.asarray(ck["scaler_std"]).shape) != (expected_dims[model_id],):
                raise ValueError(f"Scaler std shape mismatch in {ckpt_p}")
            if "temperature_r01" in item:
                if abs(float(ck["temperature_r01"]) - float(item["temperature_r01"])) > 1e-6:
                    raise ValueError(f"Temperature mismatch in {ckpt_p}")

            m_map[(f_id, s_id)] = {
                "path": str(ckpt_p),
                "sha256": live_sha,
                "trainable_params": int(ck["trainable_params"]),
                "temperature_r01": float(ck["temperature_r01"]) if "temperature_r01" in ck else None,
            }
        verified[model_id] = m_map
    return verified


def reconstruct_baseline_r01_temperatures(
    config: dict[str, Any],
    project_root: Path,
    *,
    save_json_path: Path | None = None,
) -> dict[str, Any]:
    """Reconstruct R01 temperatures for B04/B05 strictly from DEV_SEEN_POOL inner-CV OOF logits."""
    cfg8 = load_phase8_config(_resolve(config["inputs"]["phase8_config_path"], project_root))
    dataset = load_and_verify_dev_dataset(cfg8, project_root)
    logs_dir = _resolve(config["inputs"]["phase8_run_logs_dir"], project_root)

    pids = dataset["patient_ids"]
    folds = dataset["folds"]
    labels = dataset["labels"]

    lr_grid = [float(v) for v in cfg8["training"]["hyperparameter_grid"]["lr"]]
    wd_grid = [float(v) for v in cfg8["training"]["hyperparameter_grid"]["weight_decay"]]
    hp_grid = list(product(lr_grid, wd_grid))

    cal_cfg = config["calibration"]
    min_t = float(cal_cfg["min_temp"])
    max_t = float(cal_cfg["max_temp"])

    temp_map: dict[str, dict[tuple[int, int], float]] = {"B04": {}, "B05": {}, "P01": {}, "A01": {}}
    verification_rows: list[dict[str, Any]] = []
    dev_oof_calibrated: dict[str, list[dict[str, Any]]] = {"B04": [], "B05": []}

    for model_id in ("B04", "B05"):
        x_all = extract_model_features(dataset["archive"], model_id)
        for item in config["candidates"][model_id]["checkpoints"]:
            outer_fold = int(item["fold_id"])
            seed = int(item["seed"])
            ckpt_p = _resolve(item["path"], project_root)
            log_p = logs_dir / f"{model_id}_fold{outer_fold}_seed{seed}.json"
            saved_log = json.loads(log_p.read_text(encoding="utf-8"))
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)

            best_lr = float(ckpt["best_hyperparams"]["lr"])
            best_wd = float(ckpt["best_hyperparams"]["weight_decay"])
            cfg_idx = next(
                i
                for i, (lr_v, wd_v) in enumerate(hp_grid)
                if abs(lr_v - best_lr) < 1e-12 and abs(wd_v - best_wd) < 1e-12
            )

            inner_splits = get_inner_fold_splits(folds, outer_fold, patient_ids=pids)
            bacc_list, nll_list = [], []
            in_logits_parts, in_labels_parts = [], []
            for in_fold, in_tr_idx, in_val_idx in inner_splits:
                in_seed = int(seed) * 1000 + int(outer_fold) * 100 + int(in_fold) * 10 + int(cfg_idx)
                res_in = train_single_split(
                    model_id,
                    x_all[in_tr_idx],
                    labels[in_tr_idx],
                    x_all[in_val_idx],
                    labels[in_val_idx],
                    cfg8,
                    lr=best_lr,
                    weight_decay=best_wd,
                    seed=in_seed,
                )
                bacc_list.append(float(res_in["best_val_bacc"]))
                nll_list.append(float(res_in["best_val_nll"]))
                in_logits_parts.append(res_in["val_logits"])
                in_labels_parts.append(labels[in_val_idx])

            mean_bacc = float(np.mean(bacc_list))
            mean_nll = float(np.mean(nll_list))
            bacc_diff = abs(mean_bacc - float(saved_log["best_inner_val_bacc"]))
            nll_diff = abs(mean_nll - float(saved_log["best_inner_val_nll"]))
            if bacc_diff > 1e-6 or nll_diff > 1e-6:
                raise RuntimeError(
                    f"Inner-CV reconstruction mismatch for {model_id} f{outer_fold} s{seed}: "
                    f"bacc_diff={bacc_diff}, nll_diff={nll_diff}"
                )

            inner_logits = np.concatenate(in_logits_parts, axis=0)
            inner_labels = np.concatenate(in_labels_parts, axis=0)
            scaler_t = TemperatureScaler(min_temp=min_t, max_temp=max_t)
            t_star = float(scaler_t.fit(inner_logits, inner_labels))
            temp_map[model_id][(outer_fold, seed)] = t_star

            verification_rows.append(
                {
                    "model_id": model_id,
                    "fold_id": outer_fold,
                    "seed": seed,
                    "best_lr": best_lr,
                    "best_weight_decay": best_wd,
                    "inner_bacc_diff": float(bacc_diff),
                    "inner_nll_diff": float(nll_diff),
                    "reconstructed_temperature_r01": t_star,
                }
            )

            # Also evaluate frozen Phase 8 checkpoint strictly on its outer_val fold for dev R01 metrics
            _, val_idx = get_outer_fold_indices(folds, outer_fold, patient_ids=pids)
            model = build_baseline_model(model_id, cfg8)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            model.eval()
            x_val_s = apply_scaler(x_all[val_idx], ckpt["scaler_mean"], ckpt["scaler_std"])
            with torch.no_grad():
                val_logits = model(torch.from_numpy(np.ascontiguousarray(x_val_s, dtype=np.float32))).numpy().astype(np.float64)
            uncal_probs = _softmax_np(val_logits)
            saved_probs = np.asarray(
                [[r["probability_NOR"], r["probability_DCM"], r["probability_HCM"]] for r in saved_log["oof_records"]],
                dtype=np.float64,
            )
            if np.max(np.abs(uncal_probs - saved_probs)) > 1e-5:
                raise RuntimeError(f"Saved OOF parity failed for {model_id} f{outer_fold} s{seed}")

            cal_logits = val_logits / t_star
            cal_probs = _softmax_np(cal_logits)
            for local_i, pt_idx in enumerate(val_idx):
                dev_oof_calibrated[model_id].append(
                    {
                        "patient_id": str(pids[pt_idx]),
                        "fold_id": outer_fold,
                        "seed": seed,
                        "true_label_idx": int(labels[pt_idx]),
                        "raw_logit_NOR": float(val_logits[local_i, 0]),
                        "raw_logit_DCM": float(val_logits[local_i, 1]),
                        "raw_logit_HCM": float(val_logits[local_i, 2]),
                        "cal_logit_NOR": float(cal_logits[local_i, 0]),
                        "cal_logit_DCM": float(cal_logits[local_i, 1]),
                        "cal_logit_HCM": float(cal_logits[local_i, 2]),
                        "prob_uncal_NOR": float(uncal_probs[local_i, 0]),
                        "prob_uncal_DCM": float(uncal_probs[local_i, 1]),
                        "prob_uncal_HCM": float(uncal_probs[local_i, 2]),
                        "prob_cal_NOR": float(cal_probs[local_i, 0]),
                        "prob_cal_DCM": float(cal_probs[local_i, 1]),
                        "prob_cal_HCM": float(cal_probs[local_i, 2]),
                        "temperature_r01": t_star,
                    }
                )

    for model_id in ("P01", "A01"):
        for item in config["candidates"][model_id]["checkpoints"]:
            f_id = int(item["fold_id"])
            s_id = int(item["seed"])
            ck = torch.load(_resolve(item["path"], project_root), map_location="cpu", weights_only=False)
            t_val = float(ck["temperature_r01"])
            temp_map[model_id][(f_id, s_id)] = t_val

    payload = {
        "verification_rows": verification_rows,
        "temp_map_summary": {
            m: {f"f{f}_s{s}": round(v, 8) for (f, s), v in sorted(d.items())}
            for m, d in temp_map.items()
        },
        "mean_temperatures": {m: round(float(np.mean(list(d.values()))), 6) for m, d in temp_map.items()},
        "max_inner_bacc_diff": max(r["inner_bacc_diff"] for r in verification_rows),
        "max_inner_nll_diff": max(r["inner_nll_diff"] for r in verification_rows),
        "dev_oof_calibrated_records": dev_oof_calibrated,
    }
    if save_json_path is not None:
        save_json_path.parent.mkdir(parents=True, exist_ok=True)
        save_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload, temp_map


def run_frozen_model_inference(
    model_id: str,
    archive: dict[str, np.ndarray],
    config: dict[str, Any],
    temp_map: dict[str, dict[tuple[int, int], float]],
    project_root: Path,
) -> dict[str, Any]:
    """Run all 12 frozen checkpoints for one candidate model on a cached feature archive."""
    cfg8 = _load_yaml(_resolve(config["inputs"]["phase8_config_path"], project_root))
    cfg9 = _load_yaml(_resolve(config["inputs"]["phase9_config_path"], project_root))
    is_phase8 = model_id in ("B04", "B05")

    x_raw = extract_model_features(archive, model_id) if is_phase8 else extract_phase9_features(archive, model_id)
    seeds = [int(s) for s in config["experiment"]["seeds"]]
    folds = [int(f) for f in config["experiment"]["folds"]]
    ckpt_by_key = {(int(it["fold_id"]), int(it["seed"])): it for it in config["candidates"][model_id]["checkpoints"]}

    per_seed_uncal: dict[int, list[np.ndarray]] = {s: [] for s in seeds}
    per_seed_cal: dict[int, list[np.ndarray]] = {s: [] for s in seeds}
    all_raw_logits: list[np.ndarray] = []
    all_cal_logits: list[np.ndarray] = []
    all_uncal_probs: list[np.ndarray] = []
    all_cal_probs: list[np.ndarray] = []

    for seed in seeds:
        for fold_id in folds:
            item = ckpt_by_key[(fold_id, seed)]
            ck = torch.load(_resolve(item["path"], project_root), map_location="cpu", weights_only=False)
            model = build_baseline_model(model_id, cfg8) if is_phase8 else build_phase9_model(model_id, cfg9)
            model.load_state_dict(ck["model_state_dict"], strict=True)
            model.eval()
            if count_trainable_parameters(model) != int(item["trainable_params"]):
                raise ValueError(f"Parameter count mismatch for {model_id} f{fold_id} s{seed}")

            x_s = apply_scaler(x_raw, ck["scaler_mean"], ck["scaler_std"])
            with torch.no_grad():
                logits = model(torch.from_numpy(np.ascontiguousarray(x_s, dtype=np.float32))).cpu().numpy().astype(np.float64)

            t_star = float(temp_map[model_id][(fold_id, seed)])
            cal_logits = logits / t_star
            p_uncal = _softmax_np(logits)
            p_cal = _softmax_np(cal_logits)

            per_seed_uncal[seed].append(p_uncal)
            per_seed_cal[seed].append(p_cal)
            all_raw_logits.append(logits)
            all_cal_logits.append(cal_logits)
            all_uncal_probs.append(p_uncal)
            all_cal_probs.append(p_cal)

    seed_probs_uncal = {s: np.mean(np.stack(per_seed_uncal[s], axis=0), axis=0) for s in seeds}
    seed_probs_cal = {s: np.mean(np.stack(per_seed_cal[s], axis=0), axis=0) for s in seeds}
    ens_probs_uncal = validate_probabilities(np.mean(np.stack(all_uncal_probs, axis=0), axis=0))
    ens_probs_cal = validate_probabilities(np.mean(np.stack(all_cal_probs, axis=0), axis=0))
    ens_raw_logits = np.mean(np.stack(all_raw_logits, axis=0), axis=0)
    ens_cal_logits = np.mean(np.stack(all_cal_logits, axis=0), axis=0)

    return {
        "seed_probs_uncal": seed_probs_uncal,
        "seed_probs_cal": seed_probs_cal,
        "ens_probs_uncal": ens_probs_uncal,
        "ens_probs_cal": ens_probs_cal,
        "ens_raw_logits": ens_raw_logits,
        "ens_cal_logits": ens_cal_logits,
        "mean_temperature": float(np.mean([temp_map[model_id][(f, s)] for s in seeds for f in folds])),
    }


def compute_classwise_ece(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    class_names: tuple[str, ...] = CLASS_NAMES,
    n_bins: int = 15,
) -> dict[str, float]:
    """Compute one-vs-rest ECE per class over equal-width bins."""
    y = np.asarray(y_true, dtype=np.int64)
    p = validate_probabilities(probs)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    n = float(len(y))
    out: dict[str, float] = {}
    for k, cname in enumerate(class_names):
        y_bin = (y == k).astype(np.float64)
        pk = p[:, k]
        ece_k = 0.0
        for b in range(int(n_bins)):
            lo, hi = edges[b], edges[b + 1]
            mask = (pk >= lo) & (pk <= hi) if b == 0 else (pk > lo) & (pk <= hi)
            cnt = int(mask.sum())
            if cnt > 0:
                ece_k += (cnt / n) * abs(float(y_bin[mask].mean()) - float(pk[mask].mean()))
        out[f"class_ece_{cname}"] = float(ece_k)
    return out


def paired_metric_comparison_extended(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    *,
    n_resamples: int = 10000,
    seed: int = 42,
    ece_bins: int = 15,
) -> dict[str, Any]:
    """Paired stratified bootstrap difference (B - A) across classification, calibration, and AURC + McNemar."""
    y = np.asarray(y_true, dtype=np.int64)
    pa = validate_probabilities(probs_a)
    pb = validate_probabilities(probs_b)
    rng = np.random.RandomState(int(seed))
    class_indices = [np.flatnonzero(y == k) for k in range(len(CLASS_NAMES))]

    def _bundle(yy: np.ndarray, pp: np.ndarray) -> dict[str, float]:
        res = _bootstrap_metric_bundle(yy, pp, ece_bins=ece_bins)
        res["aurc"] = compute_aurc_and_eaurc(yy, pp)["aurc"]
        return res

    pt_a = _bundle(y, pa)
    pt_b = _bundle(y, pb)
    metric_names = ("balanced_accuracy", "macro_f1", "macro_auroc", "nll", "brier_score", "ece", "aurc")
    deltas: dict[str, list[float]] = {m: [] for m in metric_names}

    for _ in range(int(n_resamples)):
        boot_idx = np.concatenate([rng.choice(idxs, size=len(idxs), replace=True) for idxs in class_indices])
        ra = _bundle(y[boot_idx], pa[boot_idx])
        rb = _bundle(y[boot_idx], pb[boot_idx])
        for m in metric_names:
            deltas[m].append(rb[m] - ra[m])

    ca = np.argmax(pa, axis=1) == y
    cb = np.argmax(pb, axis=1) == y
    n01 = int(np.sum((~ca) & cb))
    n10 = int(np.sum(ca & (~cb)))
    n_disc = n01 + n10
    mcnemar_p = float(binomtest(min(n01, n10), n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0

    out: dict[str, Any] = {
        "mcnemar_b_better_a_wrong": n01,
        "mcnemar_a_better_b_wrong": n10,
        "mcnemar_p_value": mcnemar_p,
        "metrics": {},
    }
    for m, diff_list in deltas.items():
        arr = np.asarray(diff_list, dtype=np.float64)
        p_pos = float(np.mean(arr >= 0.0))
        p_neg = float(np.mean(arr <= 0.0))
        p_val = float(min(1.0, 2.0 * min(p_pos, p_neg)))
        out["metrics"][m] = {
            "point_a": float(pt_a[m]),
            "point_b": float(pt_b[m]),
            "point_diff": float(pt_b[m] - pt_a[m]),
            "ci_low_95": float(np.percentile(arr, 2.5)),
            "ci_high_95": float(np.percentile(arr, 97.5)),
            "p_value": p_val,
        }
    return out
