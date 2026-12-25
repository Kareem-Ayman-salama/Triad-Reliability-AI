"""End-to-end Phase 7 CPU FP32 C01 feature extraction runner for DEV_SEEN_POOL (M07)."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes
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

from src.data.local_dataset import resolve_local_dev_files  # noqa: E402
from src.data.manifest import compute_file_sha256, load_dev_manifest, load_phase7_config  # noqa: E402
from src.data.preprocessing import InvalidVolumeError, preprocess_patient_ed_es  # noqa: E402
from src.features.cache import Phase7FeatureCache, _atomic_write_bytes, _atomic_write_json  # noqa: E402
from src.features.extractor import FrozenTriadExtractor  # noqa: E402


def get_cpu_peak_rss_mb() -> float:
    """Measure process Peak Working Set Size in MiB on Windows (or current RSS fallback)."""
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.wintypes.DWORD,
        ]
        k32.K32GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        handle = k32.GetCurrentProcess()
        if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0), 2)
    try:
        import psutil  # type: ignore import-not-found

        return round(float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0), 2)
    except Exception:  # noqa: BLE001
        return 0.0


def _compare_pilot_features(
    merged_npz_path: Path,
    pilot_npz_path: Path,
) -> dict[str, Any]:
    """Compare overlapping Phase 6 pilot patients against newly extracted merged archive."""
    if not pilot_npz_path.is_file():
        return {"pilot_archive_present": False, "compared_patients": [], "max_abs_diff": None}

    with np.load(pilot_npz_path, allow_pickle=False) as pilot_data, np.load(
        merged_npz_path, allow_pickle=False
    ) as prod_data:
        pilot_pids = pilot_data["patient_id"].tolist()
        prod_pids = prod_data["patient_id"].tolist()
        prod_idx = {pid: i for i, pid in enumerate(prod_pids)}
        per_pid_max_diff: dict[str, float] = {}
        for i, pid in enumerate(pilot_pids):
            if pid in prod_idx:
                diff = float(
                    np.max(
                        np.abs(
                            np.asarray(pilot_data["paired_4464"][i], dtype=np.float32)
                            - np.asarray(prod_data["paired_4464"][prod_idx[pid]], dtype=np.float32)
                        )
                    )
                )
                per_pid_max_diff[pid] = diff

    max_diff = max(per_pid_max_diff.values()) if per_pid_max_diff else None
    return {
        "pilot_archive_present": True,
        "compared_patients": sorted(per_pid_max_diff.keys()),
        "per_patient_max_abs_diff": per_pid_max_diff,
        "max_abs_diff": max_diff,
    }


def _resolve_path(path_arg: str | Path, project_root: Path) -> Path:
    p = Path(path_arg)
    return p if p.is_absolute() else (project_root / p)


def run_extraction(
    *,
    config_path: str | Path,
    resume: bool = True,
    limit: int | None = None,
    cache_dir_override: str | Path | None = None,
    summary_out: str | Path | None = None,
    per_patient_csv: str | Path | None = None,
    project_root: Path = ROOT,
) -> dict[str, Any]:
    """Execute end-to-end M02->M03->M04->M06->M05 DEV_SEEN_POOL CPU extraction pipeline."""
    t_wall_start = time.perf_counter()

    cfg_path = _resolve_path(config_path, project_root)
    config = load_phase7_config(cfg_path)
    manifest_df, manifest_meta = load_dev_manifest(cfg_path, project_root=project_root, verify_sha256=True)

    # Full directory audit ensures 0 held-out/unexpected/GT/.tmp files in mnms_dev_raw
    resolved_df, local_summary = resolve_local_dev_files(
        manifest_df,
        config,
        project_root=project_root,
        verify_headers=False,
        compute_sha256=False,
        strict=True,
    )

    if limit is not None:
        if int(limit) <= 0:
            raise ValueError(f"--limit must be positive, got {limit}")
        target_df = resolved_df.iloc[: int(limit)].copy().reset_index(drop=True)
    else:
        target_df = resolved_df.copy().reset_index(drop=True)

    cache_cfg = config["cache"]
    cache_dir = (
        _resolve_path(cache_dir_override, project_root)
        if cache_dir_override is not None
        else _resolve_path(cache_cfg["cache_dir"], project_root)
    )
    cache = Phase7FeatureCache(
        cache_dir,
        shards_subdir=str(cache_cfg.get("shards_subdir", "shards")),
        merged_filename=str(cache_cfg.get("merged_filename", "dev_seen_pool_c01_features.npz")),
        manifest_filename=str(cache_cfg.get("manifest_filename", "dev_seen_pool_c01_manifest.json")),
    )

    t_init_start = time.perf_counter()
    extractor = FrozenTriadExtractor(config, project_root=project_root)
    encoder_init_sec = round(time.perf_counter() - t_init_start, 4)

    ckpt_sha = extractor.checkpoint_sha256
    preproc_sha = str(manifest_meta["preproc_config_sha256"])
    manifest_sha = str(manifest_meta["manifest_sha256"])

    csv_path = (
        _resolve_path(per_patient_csv, project_root)
        if per_patient_csv is not None
        else project_root / "results" / "phase_07" / "phase7_dev_extraction_per_patient.csv"
    )
    summary_path = (
        _resolve_path(summary_out, project_root)
        if summary_out is not None
        else project_root / "results" / "phase_07" / "phase7_dev_extraction_summary.json"
    )

    rows_log: list[dict[str, Any]] = []
    invalid_records: list[dict[str, Any]] = []
    valid_pids: list[str] = []
    extracted_count = 0
    resumed_count = 0

    for idx, rec in enumerate(target_df.to_dict(orient="records"), start=1):
        t_pt_start = time.perf_counter()
        pid = str(rec["patient_id"])
        raw_path = Path(rec["raw_path"])
        raw_sha = compute_file_sha256(raw_path)

        if resume:
            ok, reason = cache.verify_patient_shard(
                pid,
                expected_checkpoint_sha256=ckpt_sha,
                expected_preproc_sha256=preproc_sha,
                expected_manifest_sha256=manifest_sha,
                expected_raw_file_sha256=raw_sha,
            )
            if ok:
                shard_meta, _ = cache.load_patient_shard(pid)
                pt_sec = round(time.perf_counter() - t_pt_start, 4)
                resumed_count += 1
                valid_pids.append(pid)
                rows_log.append(
                    {
                        "patient_id": pid,
                        "status": "RESUMED_SKIP",
                        "ed_frame_index": int(rec["ed_frame_index"]),
                        "es_frame_index": int(rec["es_frame_index"]),
                        "raw_file_sha256": raw_sha,
                        "ed_raw_voxel_sha256": shard_meta["ed_raw_voxel_sha256"],
                        "es_raw_voxel_sha256": shard_meta["es_raw_voxel_sha256"],
                        "shard_npz_sha256": shard_meta["shard_npz_sha256"],
                        "preproc_sec": 0.0,
                        "extract_sec": 0.0,
                        "cache_sec": 0.0,
                        "total_sec": pt_sec,
                        "error_detail": "",
                    }
                )
                continue

        try:
            t_p0 = time.perf_counter()
            prep = preprocess_patient_ed_es(
                raw_path,
                int(rec["ed_frame_index"]),
                int(rec["es_frame_index"]),
                config,
            )
            preproc_sec = time.perf_counter() - t_p0

            t_e0 = time.perf_counter()
            feats = extractor.extract_patient_ed_es(prep["ed_volume"], prep["es_volume"])
            extract_sec = time.perf_counter() - t_e0

            t_c0 = time.perf_counter()
            patient_meta = {
                "patient_id": pid,
                "dataset": str(rec["dataset"]),
                "frozen_partition": str(rec["frozen_partition"]),
                "vendor_code": str(rec["vendor_code"]),
                "clinical_center": str(rec["clinical_center"]),
                "official_pathology": str(rec["official_pathology"]),
                "cv_fold_4_dev": int(rec["cv_fold_4_dev"]),
                "raw_source": str(rec["raw_source"]),
                "ed_frame_index": int(rec["ed_frame_index"]),
                "es_frame_index": int(rec["es_frame_index"]),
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
            shard_meta = cache.save_patient_shard(patient_meta, feats)
            cache_sec = time.perf_counter() - t_c0

            extracted_count += 1
            valid_pids.append(pid)
            pt_sec = time.perf_counter() - t_pt_start
            rows_log.append(
                {
                    "patient_id": pid,
                    "status": "EXTRACTED",
                    "ed_frame_index": int(rec["ed_frame_index"]),
                    "es_frame_index": int(rec["es_frame_index"]),
                    "raw_file_sha256": raw_sha,
                    "ed_raw_voxel_sha256": prep["ed_raw_voxel_sha256"],
                    "es_raw_voxel_sha256": prep["es_raw_voxel_sha256"],
                    "shard_npz_sha256": shard_meta["shard_npz_sha256"],
                    "preproc_sec": round(preproc_sec, 4),
                    "extract_sec": round(extract_sec, 4),
                    "cache_sec": round(cache_sec, 4),
                    "total_sec": round(pt_sec, 4),
                    "error_detail": "",
                }
            )
        except (InvalidVolumeError, IndexError, ValueError) as exc:
            pt_sec = time.perf_counter() - t_pt_start
            err_msg = f"{type(exc).__name__}: {exc}"
            invalid_records.append({"patient_id": pid, "error": err_msg})
            rows_log.append(
                {
                    "patient_id": pid,
                    "status": "INVALID",
                    "ed_frame_index": int(rec["ed_frame_index"]),
                    "es_frame_index": int(rec["es_frame_index"]),
                    "raw_file_sha256": raw_sha,
                    "ed_raw_voxel_sha256": "",
                    "es_raw_voxel_sha256": "",
                    "shard_npz_sha256": "",
                    "preproc_sec": 0.0,
                    "extract_sec": 0.0,
                    "cache_sec": 0.0,
                    "total_sec": round(pt_sec, 4),
                    "error_detail": err_msg,
                }
            )

        if idx % 10 == 0:
            _atomic_write_bytes(csv_path, pd.DataFrame(rows_log).to_csv(index=False).encode("utf-8"))
            print(
                f"[M07] Progress {idx}/{len(target_df)} | extracted={extracted_count} "
                f"resumed={resumed_count} invalid={len(invalid_records)} | peak_rss_mb={get_cpu_peak_rss_mb():.1f}",
                flush=True,
            )

    _atomic_write_bytes(csv_path, pd.DataFrame(rows_log).to_csv(index=False).encode("utf-8"))

    if invalid_records:
        raise RuntimeError(
            f"Extraction encountered {len(invalid_records)} invalid patients: {invalid_records[:5]}"
        )

    freeze_report = extractor.verify_frozen_invariance()
    t_merge0 = time.perf_counter()
    merged_manifest = cache.merge_and_verify(
        valid_pids,
        expected_checkpoint_sha256=ckpt_sha,
        expected_preproc_sha256=preproc_sha,
        expected_manifest_sha256=manifest_sha,
        config=config,
        fail_on_duplicate=True,
    )
    merge_verify_sec = round(time.perf_counter() - t_merge0, 4)

    pilot_check = _compare_pilot_features(
        cache.merged_npz_path,
        project_root / "results" / "phase_06" / "dev_pilot_c01_features.npz",
    )

    total_wall_sec = round(time.perf_counter() - t_wall_start, 4)
    extracted_rows = [r for r in rows_log if r["status"] == "EXTRACTED"]
    preproc_sum = round(sum(float(r["preproc_sec"]) for r in extracted_rows), 4)
    extract_sum = round(sum(float(r["extract_sec"]) for r in extracted_rows), 4)
    cache_sum = round(sum(float(r["cache_sec"]) for r in extracted_rows), 4)

    summary = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "phase_id": config["experiment"]["phase_id"],
        "candidate_id": config["experiment"]["candidate_id"],
        "backbone": config["model"]["backbone"],
        "device": config["experiment"]["device"],
        "dtype": config["experiment"]["dtype"],
        "kaggle_gpu_status": config["experiment"]["kaggle_gpu_status"],
        "target_patient_count": int(len(target_df)),
        "expected_full_dev_patients": int(config["manifest"]["expected_patient_count"]),
        "valid_patients_cached": int(len(valid_pids)),
        "valid_ed_es_volumes": int(len(valid_pids) * 2),
        "extracted_count": int(extracted_count),
        "resumed_skipped_count": int(resumed_count),
        "invalid_or_missing_count": int(len(invalid_records)),
        "invalid_records": invalid_records,
        "held_out_partitions_locked": list(config["manifest"]["forbidden_partitions"]),
        "held_out_unexpected_files": local_summary["unexpected_files"],
        "checkpoint_load_message": extractor.load_message,
        "checkpoint_sha256": ckpt_sha,
        "preproc_config_sha256": preproc_sha,
        "cohort_manifest_sha256": manifest_sha,
        "encoder_invariance": freeze_report,
        "duplicate_checks": merged_manifest["duplicate_checks"],
        "reload_verification": merged_manifest["reload_verification"],
        "pilot_cross_check": pilot_check,
        "cache_dir": str(cache.cache_dir),
        "merged_npz_path": str(cache.merged_npz_path),
        "merged_manifest_path": str(cache.merged_manifest_path),
        "merged_npz_bytes": int(merged_manifest["features_npz_bytes"]),
        "merged_npz_sha256": str(merged_manifest["features_npz_sha256"]),
        "measured_timings_sec": {
            "encoder_init_and_load_sec": encoder_init_sec,
            "preprocessing_sum_extracted_sec": preproc_sum,
            "feature_extraction_sum_extracted_sec": extract_sum,
            "shard_serialization_sum_extracted_sec": cache_sum,
            "merge_and_reload_verify_sec": merge_verify_sec,
            "end_to_end_wall_sec": total_wall_sec,
        },
        "cpu_peak_rss_mb": get_cpu_peak_rss_mb(),
    }
    _atomic_write_json(summary_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7 DEV_SEEN_POOL CPU C01 feature extraction.")
    parser.add_argument("--config", default="configs/phase7_c01_dev.yaml")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--summary-out", default="results/phase_07/phase7_dev_extraction_summary.json")
    parser.add_argument("--per-patient-csv", default="results/phase_07/phase7_dev_extraction_per_patient.csv")
    args = parser.parse_args()

    summary = run_extraction(
        config_path=args.config,
        resume=args.resume,
        limit=args.limit,
        cache_dir_override=args.cache_dir,
        summary_out=args.summary_out,
        per_patient_csv=args.per_patient_csv,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
