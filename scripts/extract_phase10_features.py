"""Partition-specific C01 CPU FP32 frozen Triad feature extraction for Phase 10 held-out cohorts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.extract_dev_features import get_cpu_peak_rss_mb  # noqa: E402
from src.data.local_dataset import assert_no_banned_source_or_gt_path  # noqa: E402
from src.data.manifest import compute_file_sha256, compute_preproc_config_sha256  # noqa: E402
from src.data.preprocessing import (  # noqa: E402
    InvalidVolumeError,
    preprocess_patient_ed_es,
    preprocess_patient_ed_es_pair_3d,
)
from src.features.cache import Phase7FeatureCache, _atomic_write_bytes, _atomic_write_json  # noqa: E402
from src.features.extractor import FrozenTriadExtractor  # noqa: E402


def _resolve_path(path_arg: str | Path, project_root: Path) -> Path:
    p = Path(path_arg)
    return p if p.is_absolute() else (project_root / p)


def _compute_patient_raw_sha_and_paths(
    rec: dict[str, Any],
    mnms_raw_dir: Path,
    acdc_raw_dir: Path,
) -> dict[str, Any]:
    pid = str(rec["patient_id"])
    part = str(rec["frozen_partition"])
    ds = str(rec["dataset"])
    ed_i = int(rec["ed_frame_index"])
    es_i = int(rec["es_frame_index"])

    if ds == "M&Ms":
        fpath = mnms_raw_dir / part / f"{pid}_sa.nii.gz"
        assert_no_banned_source_or_gt_path(fpath)
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing M&Ms raw volume: {fpath}")
        return {
            "dataset": ds,
            "raw_sha256": compute_file_sha256(fpath),
            "path_4d": fpath,
        }
    if ds == "ACDC":
        pt_dir = acdc_raw_dir / part / pid
        ed_path = pt_dir / f"{pid}_frame{ed_i:02d}.nii.gz"
        es_path = pt_dir / f"{pid}_frame{es_i:02d}.nii.gz"
        assert_no_banned_source_or_gt_path(ed_path)
        assert_no_banned_source_or_gt_path(es_path)
        if not ed_path.is_file() or not es_path.is_file():
            raise FileNotFoundError(f"Missing ACDC 3D ED/ES frames for {pid} in {pt_dir}")
        ed_sha = compute_file_sha256(ed_path)
        es_sha = compute_file_sha256(es_path)
        comb_sha = hashlib.sha256(f"{ed_sha}:{es_sha}".encode("utf-8")).hexdigest()
        return {
            "dataset": ds,
            "raw_sha256": comb_sha,
            "ed_path": ed_path,
            "es_path": es_path,
        }
    raise ValueError(f"Unsupported dataset: {ds!r}")


def extract_partition_features(
    partition: str,
    manifest_df: pd.DataFrame,
    config: dict[str, Any],
    extractor: FrozenTriadExtractor,
    *,
    manifest_sha: str,
    preproc_sha: str,
    project_root: Path,
    cache_base_override: Path | None = None,
    resume: bool = True,
    limit: int | None = None,
) -> dict[str, Any]:
    """Extract, cache, and verify frozen C01 features for one held-out partition."""
    t_wall0 = time.perf_counter()
    sub = manifest_df[
        (manifest_df["record_level"] == "INDIVIDUAL_PUBLIC_PID")
        & (manifest_df["inclusion_status"] == "INCLUDED")
        & (manifest_df["frozen_partition"] == partition)
    ].copy()
    sub = sub.sort_values("patient_id", ascending=True).reset_index(drop=True)
    if limit is not None:
        sub = sub.iloc[: int(limit)].copy().reset_index(drop=True)

    acq_cfg = config["data_acquisition"]
    mnms_raw_dir = _resolve_path(acq_cfg["mnms_raw_dir"], project_root)
    acdc_raw_dir = _resolve_path(acq_cfg["acdc_raw_dir"], project_root)

    # Confirm zero _gt files exist anywhere in raw phase10 folders
    for rd in (mnms_raw_dir, acdc_raw_dir):
        if rd.exists():
            gts = list(rd.rglob("*_gt.nii*"))
            if gts:
                raise ValueError(f"Forbidden GT mask detected under {rd}: {gts[0]}")

    c_cfg = config["cache"]
    part_files = c_cfg["partition_filenames"][partition]
    base_dir = cache_base_override if cache_base_override is not None else _resolve_path(c_cfg["base_dir"], project_root)
    part_cache_dir = base_dir / partition
    cache = Phase7FeatureCache(
        part_cache_dir,
        shards_subdir=str(c_cfg.get("shards_subdir", "shards")),
        merged_filename=str(part_files["npz"]),
        manifest_filename=str(part_files["manifest"]),
        allowed_partition=partition,
    )

    ckpt_sha = extractor.checkpoint_sha256
    preproc_sum = 0.0
    extract_sum = 0.0
    cache_sum = 0.0
    extracted_cnt = 0
    resumed_cnt = 0
    invalid_records: list[dict[str, str]] = []
    valid_pids: list[str] = []

    for idx, rec in enumerate(sub.to_dict(orient="records"), start=1):
        pid = str(rec["patient_id"])
        raw_info = _compute_patient_raw_sha_and_paths(rec, mnms_raw_dir, acdc_raw_dir)
        raw_sha = raw_info["raw_sha256"]

        if resume:
            ok, _ = cache.verify_patient_shard(
                pid,
                expected_checkpoint_sha256=ckpt_sha,
                expected_preproc_sha256=preproc_sha,
                expected_manifest_sha256=manifest_sha,
                expected_raw_file_sha256=raw_sha,
            )
            if ok:
                resumed_cnt += 1
                valid_pids.append(pid)
                continue

        try:
            t_p0 = time.perf_counter()
            if raw_info["dataset"] == "M&Ms":
                prep = preprocess_patient_ed_es(
                    raw_info["path_4d"],
                    int(rec["ed_frame_index"]),
                    int(rec["es_frame_index"]),
                    config,
                )
            else:
                prep = preprocess_patient_ed_es_pair_3d(
                    raw_info["ed_path"],
                    raw_info["es_path"],
                    int(rec["ed_frame_index"]),
                    int(rec["es_frame_index"]),
                    config,
                )
            preproc_sum += time.perf_counter() - t_p0

            t_e0 = time.perf_counter()
            feats = extractor.extract_patient_ed_es(prep["ed_volume"], prep["es_volume"])
            extract_sum += time.perf_counter() - t_e0

            t_c0 = time.perf_counter()
            patient_meta = {
                "patient_id": pid,
                "dataset": str(rec["dataset"]),
                "frozen_partition": partition,
                "vendor_code": str(rec["vendor_code"]),
                "clinical_center": str(rec["clinical_center"]),
                "official_pathology": str(rec["official_pathology"]),
                "cv_fold_4_dev": rec.get("cv_fold_4_dev", ""),
                "raw_source": str(rec["raw_source"]),
                "ed_frame_index": int(rec["ed_frame_index"]),
                "es_frame_index": int(rec["es_frame_index"]),
                "frame_index_convention": str(rec["frame_index_convention"]),
                "orig_zooms_mm": list(prep["orig_zooms"]),
                "ras_zooms_mm": list(prep["ras_zooms"]),
                "raw_4d_shape": list(prep["raw_4d_shape"]),
                "raw_file_sha256": raw_sha,
                "ed_raw_voxel_sha256": prep["ed_raw_voxel_sha256"],
                "es_raw_voxel_sha256": prep["es_raw_voxel_sha256"],
                "ed_preproc_sha256": prep["ed_preproc_sha256"],
                "es_preproc_sha256": prep["es_preproc_sha256"],
                "checkpoint_sha256": ckpt_sha,
                "preproc_config_sha256": preproc_sha,
                "cohort_manifest_sha256": manifest_sha,
            }
            cache.save_patient_shard(patient_meta, feats)
            cache_sum += time.perf_counter() - t_c0
            extracted_cnt += 1
            valid_pids.append(pid)
        except (InvalidVolumeError, IndexError, ValueError) as exc:
            invalid_records.append({"patient_id": pid, "error": f"{type(exc).__name__}: {exc}"})

        if idx % 15 == 0 or idx == len(sub):
            print(
                f"[Phase10 Feat:{partition}] {idx}/{len(sub)} | extracted={extracted_cnt} "
                f"resumed={resumed_cnt} invalid={len(invalid_records)} | rss_mb={get_cpu_peak_rss_mb():.1f}",
                flush=True,
            )

    if invalid_records:
        raise RuntimeError(f"Invalid volumes in {partition}: {invalid_records[:5]}")

    freeze_rep = extractor.verify_frozen_invariance()
    t_m0 = time.perf_counter()
    merged_manifest = cache.merge_and_verify(
        valid_pids,
        expected_checkpoint_sha256=ckpt_sha,
        expected_preproc_sha256=preproc_sha,
        expected_manifest_sha256=manifest_sha,
        config=config,
        fail_on_duplicate=False,
    )
    dup_checks = merged_manifest["duplicate_checks"]
    if len(dup_checks["ed_equals_es_voxel_sha256"]) != 0:
        raise RuntimeError(
            f"Identical ED==ES phase detected during merge of {partition}: {dup_checks['ed_equals_es_voxel_sha256']}"
        )
    merge_sec = time.perf_counter() - t_m0
    wall_sec = time.perf_counter() - t_wall0

    return {
        "frozen_partition": partition,
        "target_patients": int(len(sub)),
        "valid_patients": int(len(valid_pids)),
        "valid_volumes": int(len(valid_pids) * 2),
        "invalid_patients": int(len(invalid_records)),
        "newly_extracted": int(extracted_cnt),
        "resumed_from_shards": int(resumed_cnt),
        "within_partition_ed_dup_groups": len(dup_checks["ed_voxel_array_sha256_dups"]),
        "within_partition_es_dup_groups": len(dup_checks["es_voxel_array_sha256_dups"]),
        "preproc_sec": round(preproc_sum, 4),
        "extract_sec": round(extract_sum, 4),
        "cache_sec": round(cache_sum, 4),
        "merge_verify_sec": round(merge_sec, 4),
        "total_wall_sec": round(wall_sec, 4),
        "peak_rss_mb": get_cpu_peak_rss_mb(),
        "npz_bytes": int(merged_manifest["features_npz_bytes"]),
        "npz_sha256": str(merged_manifest["features_npz_sha256"]),
        "reload_max_abs_diff": float(merged_manifest["reload_verification"]["reload_max_abs_diff"]),
        "nan_or_inf_count": int(merged_manifest["reload_verification"]["nan_or_inf_count"]),
        "encoder_frozen_ok": bool(
            freeze_rep["trainable_parameters"] == 0 and freeze_rep["changed_tensors"] == 0
        ),
        "preproc_config_sha256": preproc_sha,
    }


def run_phase10_extraction(
    *,
    config_path: str | Path,
    partitions: list[str] | None = None,
    resume: bool = True,
    limit: int | None = None,
    cache_base_override: str | Path | None = None,
    summary_csv_out: str | Path | None = None,
    project_root: Path = ROOT,
) -> list[dict[str, Any]]:
    cfg_p = _resolve_path(config_path, project_root)
    config = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
    manifest_path = _resolve_path(config["manifest"]["path"], project_root)
    manifest_sha = compute_file_sha256(manifest_path)
    if manifest_sha != str(config["manifest"]["expected_sha256"]).lower():
        raise ValueError("Cohort manifest SHA-256 mismatch.")

    dev_npz = _resolve_path(config["inputs"]["dev_features_npz"], project_root)
    dev_sha_before = compute_file_sha256(dev_npz)
    if dev_sha_before != str(config["inputs"]["expected_dev_features_npz_sha256"]).lower():
        raise ValueError("DEV_SEEN_POOL NPZ SHA-256 mismatch before extraction.")

    preproc_sha = compute_preproc_config_sha256(config)
    if preproc_sha != str(config["inputs"]["expected_preproc_config_sha256"]).lower():
        raise ValueError(f"Preproc config SHA-256 mismatch: {preproc_sha}")

    manifest_df = pd.read_csv(manifest_path, keep_default_na=False)
    target_parts = partitions or list(config["manifest"]["allowed_heldout_partitions"])

    extractor_cfg = config
    if "seed" not in config.get("experiment", {}) and config.get("experiment", {}).get("seeds"):
        extractor_cfg = {
            **config,
            "experiment": {**config["experiment"], "seed": int(config["experiment"]["seeds"][0])},
        }
    extractor = FrozenTriadExtractor(extractor_cfg, project_root=project_root)
    override_path = _resolve_path(cache_base_override, project_root) if cache_base_override else None

    rows: list[dict[str, Any]] = []
    for part in target_parts:
        row = extract_partition_features(
            part,
            manifest_df,
            config,
            extractor,
            manifest_sha=manifest_sha,
            preproc_sha=preproc_sha,
            project_root=project_root,
            cache_base_override=override_path,
            resume=resume,
            limit=limit,
        )
        rows.append(row)

    # Assert DEV_SEEN_POOL cache remains completely untouched
    dev_sha_after = compute_file_sha256(dev_npz)
    if dev_sha_after != dev_sha_before:
        raise RuntimeError("DEV_SEEN_POOL feature archive was unexpectedly modified!")

    if summary_csv_out is not None:
        out_p = _resolve_path(summary_csv_out, project_root)
    elif limit is None and cache_base_override is None:
        out_p = _resolve_path(config["outputs"]["results_dir"], project_root) / "feature_extraction_summary.csv"
    else:
        out_p = None

    if out_p is not None:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_bytes(out_p, pd.DataFrame(rows).to_csv(index=False).encode("utf-8"))

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen Triad C01 features for Phase 10 held-out partitions.")
    parser.add_argument("--config", default="configs/phase10_external_validation.yaml")
    parser.add_argument("--partitions", nargs="*", default=None)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cache-base-override", default=None)
    parser.add_argument("--summary-csv-out", default=None)
    args = parser.parse_args()
    rows = run_phase10_extraction(
        config_path=args.config,
        partitions=args.partitions,
        resume=bool(args.resume),
        limit=args.limit,
        cache_base_override=args.cache_base_override,
        summary_csv_out=args.summary_csv_out,
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
