"""End-to-end Phase 8 baseline training, evaluation, statistics, and plotting script."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import (  # noqa: E402
    bootstrap_patient_ci,
    compute_classification_and_calibration_metrics,
    paired_model_comparison,
)
from src.evaluation.plotting import generate_phase8_figures  # noqa: E402
from src.models.baselines import CLASS_NAMES, LABEL_TO_IDX  # noqa: E402
from src.training.cross_validation import load_and_verify_dev_dataset, load_phase8_config  # noqa: E402
from src.training.trainer import (  # noqa: E402
    _atomic_write_bytes,
    run_label_permutation_sanity_check,
    run_majority_class_reference,
    run_nested_outer_fold,
)


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    _atomic_write_bytes(path, df.to_csv(index=False).encode("utf-8"))


def run_phase8(
    *,
    config_path: str | Path,
    resume: bool = True,
    smoke: bool = False,
    out_dir_override: str | Path | None = None,
    models_override: list[str] | None = None,
    seeds_override: list[int] | None = None,
    folds_override: list[int] | None = None,
    project_root: Path = ROOT,
) -> dict[str, Any]:
    """Execute Phase 8 baseline training matrix, compute metrics/CIs, save CSVs & figures."""
    t_wall0 = time.perf_counter()
    cfg_p = Path(config_path)
    cfg_p = cfg_p if cfg_p.is_absolute() else (project_root / cfg_p)
    config = load_phase8_config(cfg_p)
    dataset = load_and_verify_dev_dataset(config, project_root)

    if smoke:
        models_list = models_override or ["B04"]
        seeds_list = seeds_override or [42]
        folds_list = folds_override or [0]
    else:
        models_list = models_override or list(config["models"].keys())
        seeds_list = seeds_override or [int(s) for s in config["experiment"]["seeds"]]
        folds_list = folds_override or [int(f) for f in config["experiment"]["folds"]]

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
                rec = run_nested_outer_fold(
                    model_id,
                    outer_fold,
                    seed,
                    dataset,
                    config,
                    checkpoints_dir,
                    run_artifacts_dir=run_logs_dir,
                    resume=resume,
                )
                run_records.append(rec)
                fm = rec["fold_metrics"]
                fold_metric_rows.append(
                    {
                        "model_id": model_id,
                        "seed": seed,
                        "fold_id": outer_fold,
                        "n_val": rec["n_outer_val"],
                        "best_lr": rec["best_lr"],
                        "best_weight_decay": rec["best_weight_decay"],
                        "refit_epochs": rec["refit_epochs"],
                        "balanced_accuracy": fm["balanced_accuracy"],
                        "macro_f1": fm["macro_f1"],
                        "accuracy": fm["accuracy"],
                        "macro_auroc": fm["macro_auroc"],
                        "macro_auprc": fm["macro_auprc"],
                        "mcc": fm["mcc"],
                        "nll": fm["nll"],
                        "brier_score": fm["brier_score"],
                        "ece": fm["ece"],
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
                        "refit_epochs": rec["refit_epochs"],
                        "total_train_sec": rec["total_train_sec"],
                        "checkpoint_sha256": rec["checkpoint_sha256"],
                    }
                )
                oof_rows.extend(rec["oof_records"])

                # Persist incremental tracker & partial OOF rows after each run
                _write_csv(pd.DataFrame(tracker_rows), results_dir / "experiment_tracker.csv")
                if run_idx % 4 == 0 or run_idx == total_runs:
                    print(
                        f"[Phase8] Run {run_idx}/{total_runs} | {model_id} f{outer_fold} s{seed} "
                        f"BAcc={fm['balanced_accuracy']:.4f} F1={fm['macro_f1']:.4f} "
                        f"t={rec['total_train_sec']:.2f}s",
                        flush=True,
                    )

    oof_df = pd.DataFrame(oof_rows).sort_values(["model_id", "seed", "patient_id"]).reset_index(drop=True)
    fold_df = pd.DataFrame(fold_metric_rows)
    tracker_df = pd.DataFrame(tracker_rows)

    _write_csv(oof_df, results_dir / "oof_predictions.csv")
    _write_csv(fold_df, results_dir / "fold_metrics.csv")
    _write_csv(tracker_df, results_dir / "experiment_tracker.csv")

    ece_bins = int(config["experiment"]["ece_bins"])
    baseline_result_rows: list[dict[str, Any]] = []
    per_class_seed_rows: list[dict[str, Any]] = []
    seed_prob_map: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}

    for model_id in models_list:
        for seed in seeds_list:
            sub = oof_df[(oof_df["model_id"] == model_id) & (oof_df["seed"] == seed)].sort_values("patient_id")
            if not smoke and len(sub) != int(config["inputs"]["expected_patients"]):
                raise ValueError(f"Expected 155 OOF rows for {model_id} seed {seed}, got {len(sub)}")
            if not sub["patient_id"].is_unique:
                raise ValueError(f"Duplicate patient_id in OOF predictions for {model_id} seed {seed}")

            y_t = sub["true_label_idx"].to_numpy(dtype=np.int64)
            probs = sub[["probability_NOR", "probability_DCM", "probability_HCM"]].to_numpy(dtype=np.float64)
            seed_prob_map[(model_id, seed)] = (y_t, probs)

            m = compute_classification_and_calibration_metrics(y_t, probs, ece_bins=ece_bins)
            sub_runs = [r for r in run_records if r["model_id"] == model_id and r["seed"] == seed]
            baseline_result_rows.append(
                {
                    "model_id": model_id,
                    "seed": seed,
                    "n_patients": m["n_patients"],
                    "trainable_params": int(sub_runs[0]["trainable_params"]),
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
                pc = m["per_class"][cname]
                per_class_seed_rows.append(
                    {
                        "model_id": model_id,
                        "seed": seed,
                        "class_name": cname,
                        **pc,
                    }
                )

    baseline_results_df = pd.DataFrame(baseline_result_rows)
    _write_csv(baseline_results_df, results_dir / "baseline_results.csv")

    per_class_seed_df = pd.DataFrame(per_class_seed_rows)
    per_class_agg_rows: list[dict[str, Any]] = []
    for model_id in models_list:
        for cname in CLASS_NAMES:
            sub = per_class_seed_df[(per_class_seed_df["model_id"] == model_id) & (per_class_seed_df["class_name"] == cname)]
            per_class_agg_rows.append(
                {
                    "model_id": model_id,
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
    per_class_summary_df = pd.DataFrame(per_class_agg_rows)
    _write_csv(per_class_summary_df, results_dir / "per_class_metrics.csv")

    summary_rows: list[dict[str, Any]] = []
    efficiency_rows: list[dict[str, Any]] = []
    stat_rows: list[dict[str, Any]] = []

    n_boot = 200 if smoke else int(config["experiment"]["bootstrap_resamples"])
    boot_seed = int(config["experiment"]["bootstrap_seed"])

    pooled_mean_probs_by_model: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for model_id in models_list:
        sub_res = baseline_results_df[baseline_results_df["model_id"] == model_id]
        sub_oof = oof_df[oof_df["model_id"] == model_id]
        ens = sub_oof.groupby("patient_id", sort=True).agg(
            {
                "true_label_idx": "first",
                "probability_NOR": "mean",
                "probability_DCM": "mean",
                "probability_HCM": "mean",
            }
        )
        y_ens = ens["true_label_idx"].to_numpy(dtype=np.int64)
        p_ens = ens[["probability_NOR", "probability_DCM", "probability_HCM"]].to_numpy(dtype=np.float64)
        pooled_mean_probs_by_model[model_id] = (y_ens, p_ens)

        ci = bootstrap_patient_ci(y_ens, p_ens, n_resamples=n_boot, seed=boot_seed, ece_bins=ece_bins) if not smoke else {
            m: {"point": float(sub_res[m].mean()), "ci_low_95": float(sub_res[m].mean()), "ci_high_95": float(sub_res[m].mean())}
            for m in ("balanced_accuracy", "macro_f1", "accuracy", "macro_auroc", "nll", "brier_score", "ece")
        }

        summary_rows.append(
            {
                "model_id": model_id,
                "model_name": config["models"][model_id]["name"],
                "trainable_params": int(sub_res["trainable_params"].iloc[0]),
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
                "accuracy_std": float(sub_res["accuracy"].std(ddof=1)) if len(sub_res) > 1 else 0.0,
                "macro_auroc_mean": float(sub_res["macro_auroc"].mean()),
                "macro_auroc_std": float(sub_res["macro_auroc"].std(ddof=1)) if len(sub_res) > 1 else 0.0,
                "macro_auroc_ci_low": ci["macro_auroc"]["ci_low_95"],
                "macro_auroc_ci_high": ci["macro_auroc"]["ci_high_95"],
                "macro_auprc_mean": float(sub_res["macro_auprc"].mean()),
                "macro_auprc_std": float(sub_res["macro_auprc"].std(ddof=1)) if len(sub_res) > 1 else 0.0,
                "mcc_mean": float(sub_res["mcc"].mean()),
                "mcc_std": float(sub_res["mcc"].std(ddof=1)) if len(sub_res) > 1 else 0.0,
                "nll_mean": float(sub_res["nll"].mean()),
                "nll_std": float(sub_res["nll"].std(ddof=1)) if len(sub_res) > 1 else 0.0,
                "brier_mean": float(sub_res["brier_score"].mean()),
                "brier_std": float(sub_res["brier_score"].std(ddof=1)) if len(sub_res) > 1 else 0.0,
                "ece_mean": float(sub_res["ece"].mean()),
                "ece_std": float(sub_res["ece"].std(ddof=1)) if len(sub_res) > 1 else 0.0,
            }
        )

        sub_runs = [r for r in run_records if r["model_id"] == model_id]
        efficiency_rows.append(
            {
                "model_id": model_id,
                "trainable_params": int(sub_res["trainable_params"].iloc[0]),
                "num_outer_runs": len(sub_runs),
                "num_inner_runs": sum(int(r["inner_cv_runs"]) for r in sub_runs),
                "total_train_sec_all_runs": round(sum(float(r["total_train_sec"]) for r in sub_runs), 4),
                "mean_inner_cv_sec_per_outer_fold": round(float(np.mean([r["inner_cv_sec"] for r in sub_runs])), 4),
                "mean_refit_sec_per_outer_fold": round(float(np.mean([r["refit_sec"] for r in sub_runs])), 4),
                "mean_total_train_sec_per_outer_fold": round(float(np.mean([r["total_train_sec"] for r in sub_runs])), 4),
                "mean_inference_ms_per_patient": round(float(np.mean([r["inference_ms_per_patient"] for r in sub_runs])), 4),
            }
        )

        if not smoke:
            for metric_name in ("balanced_accuracy", "macro_f1", "accuracy", "macro_auroc", "nll", "brier_score", "ece"):
                stat_rows.append(
                    {
                        "comparison": f"{model_id}_vs_bootstrap",
                        "model_a": model_id,
                        "model_b": "bootstrap_ci",
                        "metric": metric_name,
                        "estimate": ci[metric_name]["point"],
                        "ci_low_95": ci[metric_name]["ci_low_95"],
                        "ci_high_95": ci[metric_name]["ci_high_95"],
                        "p_value": np.nan,
                        "mcnemar_p_value": np.nan,
                    }
                )

    # Pairwise patient-level comparisons among key baselines when all models ran
    if not smoke:
        for ma, mb in [("B01", "B03"), ("B02", "B03"), ("B03", "B04"), ("B04", "B05"), ("B01", "B04")]:
            if ma in pooled_mean_probs_by_model and mb in pooled_mean_probs_by_model:
                ya, pa = pooled_mean_probs_by_model[ma]
                yb, pb = pooled_mean_probs_by_model[mb]
                assert np.array_equal(ya, yb)
                comp = paired_model_comparison(ya, pa, pb, n_resamples=n_boot, seed=boot_seed)
                for mname in ("balanced_accuracy", "macro_f1", "macro_auroc"):
                    stat_rows.append(
                        {
                            "comparison": f"{mb}_minus_{ma}",
                            "model_a": ma,
                            "model_b": mb,
                            "metric": mname,
                            "estimate": comp[mname]["point_diff"],
                            "ci_low_95": comp[mname]["ci_low_95"],
                            "ci_high_95": comp[mname]["ci_high_95"],
                            "p_value": comp[mname]["p_value"],
                            "mcnemar_p_value": comp["mcnemar_p_value"],
                        }
                    )

    summary_df = pd.DataFrame(summary_rows)
    efficiency_df = pd.DataFrame(efficiency_rows)
    stat_df = pd.DataFrame(stat_rows)

    _write_csv(summary_df, results_dir / "baseline_summary.csv")
    _write_csv(efficiency_df, results_dir / "training_efficiency.csv")
    _write_csv(stat_df, results_dir / "statistical_summary.csv")

    majority_ref = run_majority_class_reference(dataset, list(config["experiment"]["folds"]))
    perm_check = run_label_permutation_sanity_check(dataset, config, model_id="B04", seed=42)

    generated_figs: list[str] = []
    if not smoke and set(models_list) == {"B01", "B02", "B03", "B04", "B05"}:
        generated_figs = generate_phase8_figures(
            summary_df=summary_df,
            per_class_df=per_class_summary_df,
            oof_df=oof_df,
            efficiency_df=efficiency_df,
            majority_metrics=majority_ref["metrics"],
            perm_metrics=perm_check["metrics"],
            planned_p01_params=int(config["experiment"]["planned_p01_trainable_params"]),
            figures_dir=figures_dir,
        )

    b05_params = int(config["models"]["B05"]["expected_trainable_params"])
    p01_params = int(config["experiment"]["planned_p01_trainable_params"])
    b05_vs_p01_pct = round(abs(b05_params - p01_params) / float(p01_params) * 100.0, 4)

    exec_summary = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "phase_id": config["experiment"]["phase_id"],
        "smoke_mode": bool(smoke),
        "authoring_disclosure": config["experiment"]["authoring_disclosure"],
        "device": config["experiment"]["device"],
        "dtype": config["experiment"]["dtype"],
        "kaggle_gpu_status": config["experiment"]["kaggle_gpu_status"],
        "primary_metric": config["experiment"]["primary_metric"],
        "features_npz_sha256": dataset["features_sha256"],
        "cohort_manifest_sha256": dataset["manifest_sha256"],
        "config_sha256": dataset["config_sha256"],
        "held_out_partitions_locked": list(config["inputs"]["forbidden_partitions"]),
        "held_out_access_count": 0,
        "completed_primary_runs": int(len(run_records)),
        "completed_inner_cv_runs": int(sum(r["inner_cv_runs"] for r in run_records)),
        "oof_prediction_rows": int(len(oof_df)),
        "b05_vs_planned_p01_param_diff_pct": b05_vs_p01_pct,
        "majority_class_reference": majority_ref["metrics"],
        "label_permutation_sanity_check": perm_check["metrics"],
        "generated_figures": generated_figs,
        "total_wall_sec": round(time.perf_counter() - t_wall0, 4),
    }
    _atomic_write_bytes(
        results_dir / "phase8_execution_summary.json",
        json.dumps(exec_summary, indent=2).encode("utf-8"),
    )
    return exec_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Phase 8 baseline classification experiments.")
    parser.add_argument("--config", default="configs/phase8_baselines.yaml")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--smoke", action="store_true", default=False)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    res = run_phase8(
        config_path=args.config,
        resume=args.resume,
        smoke=args.smoke,
        out_dir_override=args.out_dir,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
