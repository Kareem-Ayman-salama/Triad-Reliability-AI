"""Atomic, provenance-aware feature cache and voxel deduplicator for Phase 7 (M05)."""

from __future__ import annotations

import io
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.data.manifest import compute_file_sha256, compute_preproc_config_sha256

STAGE_DIMS = (48, 96, 192, 384, 768)
EXPECTED_ARRAY_SHAPES: dict[str, tuple[int, ...]] = {
    **{f"ed_stage_{i}": (dim,) for i, dim in enumerate(STAGE_DIMS)},
    **{f"es_stage_{i}": (dim,) for i, dim in enumerate(STAGE_DIMS)},
    "ed_concat_1488": (1488,),
    "es_concat_1488": (1488,),
    "phase_diff_1488": (1488,),
    "paired_4464": (4464,),
}
REQUIRED_PROVENANCE_KEYS = (
    "patient_id",
    "dataset",
    "frozen_partition",
    "vendor_code",
    "clinical_center",
    "official_pathology",
    "cv_fold_4_dev",
    "raw_source",
    "ed_frame_index",
    "es_frame_index",
    "raw_file_sha256",
    "ed_raw_voxel_sha256",
    "es_raw_voxel_sha256",
    "checkpoint_sha256",
    "preproc_config_sha256",
    "cohort_manifest_sha256",
)


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    """Write bytes atomically via temporary file, fsync, and os.replace."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f"{dest.name}.tmp")
    try:
        with tmp_path.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(dest: Path, payload: dict[str, Any]) -> None:
    """Serialize JSON with deterministic formatting and write atomically."""
    raw = json.dumps(payload, indent=2, sort_keys=False).encode("utf-8")
    _atomic_write_bytes(dest, raw)


def _validate_single_patient_features(features: dict[str, np.ndarray]) -> None:
    """Check shapes, float32 dtype, finiteness, and exact algebraic consistency."""
    for key, expected_shape in EXPECTED_ARRAY_SHAPES.items():
        if key not in features:
            raise ValueError(f"Missing feature array key: {key}")
        arr = np.asarray(features[key])
        if arr.dtype != np.float32:
            raise ValueError(f"Array {key} must be float32, got {arr.dtype}")
        if arr.shape != expected_shape:
            raise ValueError(f"Array {key} shape mismatch: expected {expected_shape}, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite NaN/Inf values detected in array {key}")

    ed_cat = np.concatenate([features[f"ed_stage_{i}"] for i in range(5)], axis=0)
    es_cat = np.concatenate([features[f"es_stage_{i}"] for i in range(5)], axis=0)
    if float(np.max(np.abs(ed_cat - features["ed_concat_1488"]))) != 0.0:
        raise ValueError("ed_concat_1488 does not equal concatenated ed_stage_0..4.")
    if float(np.max(np.abs(es_cat - features["es_concat_1488"]))) != 0.0:
        raise ValueError("es_concat_1488 does not equal concatenated es_stage_0..4.")
    if float(np.max(np.abs((features["es_concat_1488"] - features["ed_concat_1488"]) - features["phase_diff_1488"]))) != 0.0:
        raise ValueError("phase_diff_1488 does not equal es_concat_1488 - ed_concat_1488.")
    paired_expected = np.concatenate(
        [features["ed_concat_1488"], features["es_concat_1488"], features["phase_diff_1488"]],
        axis=0,
    )
    if float(np.max(np.abs(paired_expected - features["paired_4464"]))) != 0.0:
        raise ValueError("paired_4464 does not equal [ed_concat_1488, es_concat_1488, phase_diff_1488].")


def _safe_fold_int(val: Any) -> int:
    if val is None or isinstance(val, bool):
        return -1
    text = str(val).strip()
    if text == "" or text.lower() in ("nan", "none", "na"):
        return -1
    return int(float(text))


class Phase7FeatureCache:
    """Manages atomic per-patient shards, provenance checks, and merged archive creation."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        shards_subdir: str = "shards",
        merged_filename: str = "dev_seen_pool_c01_features.npz",
        manifest_filename: str = "dev_seen_pool_c01_manifest.json",
        allowed_partition: str = "DEV_SEEN_POOL",
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.shards_dir = self.cache_dir / shards_subdir
        self.merged_npz_path = self.cache_dir / merged_filename
        self.merged_manifest_path = self.cache_dir / manifest_filename
        self.allowed_partition = str(allowed_partition)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.shards_dir.mkdir(parents=True, exist_ok=True)

    def _shard_paths(self, patient_id: str) -> tuple[Path, Path]:
        return self.shards_dir / f"{patient_id}.npz", self.shards_dir / f"{patient_id}.json"

    def save_patient_shard(
        self,
        patient_meta: dict[str, Any],
        features: dict[str, np.ndarray],
    ) -> dict[str, Any]:
        """Validate features and provenance, then write per-patient .npz and .json atomically."""
        for key in REQUIRED_PROVENANCE_KEYS:
            if key == "cv_fold_4_dev":
                if key not in patient_meta:
                    raise ValueError(f"Patient metadata missing required provenance key: {key}")
                continue
            if key not in patient_meta or str(patient_meta[key]).strip() == "":
                raise ValueError(f"Patient metadata missing required provenance key: {key}")

        if str(patient_meta["frozen_partition"]) != self.allowed_partition:
            raise ValueError(
                f"Forbidden partition in {self.allowed_partition} cache: {patient_meta['frozen_partition']!r}"
            )
        if str(patient_meta["ed_raw_voxel_sha256"]) == str(patient_meta["es_raw_voxel_sha256"]):
            raise ValueError("Identical ED and ES voxel hashes cannot be cached.")

        clean_feats = {
            k: np.ascontiguousarray(features[k], dtype=np.float32) for k in EXPECTED_ARRAY_SHAPES
        }
        _validate_single_patient_features(clean_feats)

        pid = str(patient_meta["patient_id"])
        npz_path, json_path = self._shard_paths(pid)

        buf = io.BytesIO()
        np.savez(buf, **clean_feats)
        npz_bytes = buf.getvalue()
        _atomic_write_bytes(npz_path, npz_bytes)

        shard_record = dict(patient_meta)
        shard_record["patient_id"] = pid
        shard_record["cv_fold_4_dev"] = _safe_fold_int(patient_meta["cv_fold_4_dev"])
        shard_record["ed_frame_index"] = int(patient_meta["ed_frame_index"])
        shard_record["es_frame_index"] = int(patient_meta["es_frame_index"])
        shard_record["shard_npz_file"] = npz_path.name
        shard_record["shard_npz_bytes"] = len(npz_bytes)
        shard_record["shard_npz_sha256"] = compute_file_sha256(npz_path)
        shard_record["created_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_write_json(json_path, shard_record)
        return shard_record

    def verify_patient_shard(
        self,
        patient_id: str,
        *,
        expected_checkpoint_sha256: str,
        expected_preproc_sha256: str,
        expected_manifest_sha256: str,
        expected_raw_file_sha256: str | None = None,
    ) -> tuple[bool, str]:
        """Verify shard integrity, provenance hashes, shapes, and numerical validity."""
        npz_path, json_path = self._shard_paths(patient_id)
        if not npz_path.is_file() or not json_path.is_file():
            return False, "missing_shard_files"

        try:
            meta = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            return False, f"corrupt_shard_json:{exc}"

        if str(meta.get("patient_id")) != str(patient_id):
            return False, "patient_id_mismatch"
        if str(meta.get("frozen_partition")) != self.allowed_partition:
            return False, "forbidden_partition"
        if str(meta.get("checkpoint_sha256")) != str(expected_checkpoint_sha256):
            return False, "checkpoint_sha256_mismatch"
        if str(meta.get("preproc_config_sha256")) != str(expected_preproc_sha256):
            return False, "preproc_config_sha256_mismatch"
        if str(meta.get("cohort_manifest_sha256")) != str(expected_manifest_sha256):
            return False, "cohort_manifest_sha256_mismatch"
        if expected_raw_file_sha256 and str(meta.get("raw_file_sha256")) != str(expected_raw_file_sha256):
            return False, "raw_file_sha256_mismatch"
        if str(meta.get("ed_raw_voxel_sha256")) == str(meta.get("es_raw_voxel_sha256")):
            return False, "ed_equals_es_voxel_sha256"

        try:
            live_npz_sha = compute_file_sha256(npz_path)
            if live_npz_sha != str(meta.get("shard_npz_sha256")):
                return False, "shard_npz_sha256_mismatch"
            with np.load(npz_path, allow_pickle=False) as data:
                feats = {k: np.asarray(data[k]) for k in EXPECTED_ARRAY_SHAPES}
            _validate_single_patient_features(feats)
        except Exception as exc:  # noqa: BLE001
            return False, f"corrupt_or_invalid_npz:{exc}"

        return True, "OK"

    def load_patient_shard(self, patient_id: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Load shard provenance dictionary and feature arrays for a single patient."""
        npz_path, json_path = self._shard_paths(patient_id)
        if not npz_path.is_file() or not json_path.is_file():
            raise FileNotFoundError(f"Shard missing for patient {patient_id}")
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        with np.load(npz_path, allow_pickle=False) as data:
            feats = {k: np.asarray(data[k], dtype=np.float32) for k in EXPECTED_ARRAY_SHAPES}
        _validate_single_patient_features(feats)
        return meta, feats

    @staticmethod
    def detect_duplicates(records: list[dict[str, Any]]) -> dict[str, list[Any]]:
        """Detect duplicate raw file or uncompressed voxel-array hashes across patients."""
        raw_map: dict[str, list[str]] = defaultdict(list)
        ed_map: dict[str, list[str]] = defaultdict(list)
        es_map: dict[str, list[str]] = defaultdict(list)
        ed_eq_es: list[str] = []

        for rec in records:
            pid = str(rec["patient_id"])
            raw_h = str(rec["raw_file_sha256"])
            ed_h = str(rec["ed_raw_voxel_sha256"])
            es_h = str(rec["es_raw_voxel_sha256"])
            raw_map[raw_h].append(pid)
            ed_map[ed_h].append(pid)
            es_map[es_h].append(pid)
            if ed_h == es_h:
                ed_eq_es.append(pid)

        return {
            "raw_file_sha256_dups": [{"sha256": k, "patients": v} for k, v in raw_map.items() if len(v) > 1],
            "ed_voxel_array_sha256_dups": [{"sha256": k, "patients": v} for k, v in ed_map.items() if len(v) > 1],
            "es_voxel_array_sha256_dups": [{"sha256": k, "patients": v} for k, v in es_map.items() if len(v) > 1],
            "ed_equals_es_voxel_sha256": ed_eq_es,
        }

    def merge_and_verify(
        self,
        ordered_patient_ids: list[str],
        *,
        expected_checkpoint_sha256: str,
        expected_preproc_sha256: str,
        expected_manifest_sha256: str,
        config: dict[str, Any],
        fail_on_duplicate: bool = True,
    ) -> dict[str, Any]:
        """Verify all shards, detect voxel duplicates, merge into single archive, and verify reload."""
        if not ordered_patient_ids:
            raise ValueError("ordered_patient_ids cannot be empty.")

        records: list[dict[str, Any]] = []
        feat_lists: dict[str, list[np.ndarray]] = {k: [] for k in EXPECTED_ARRAY_SHAPES}

        for pid in ordered_patient_ids:
            ok, reason = self.verify_patient_shard(
                pid,
                expected_checkpoint_sha256=expected_checkpoint_sha256,
                expected_preproc_sha256=expected_preproc_sha256,
                expected_manifest_sha256=expected_manifest_sha256,
            )
            if not ok:
                raise ValueError(f"Shard verification failed for {pid}: {reason}")
            meta, feats = self.load_patient_shard(pid)
            records.append(meta)
            for k in EXPECTED_ARRAY_SHAPES:
                feat_lists[k].append(feats[k])

        dup_report = self.detect_duplicates(records)
        has_dups = any(len(v) > 0 for v in dup_report.values())
        if fail_on_duplicate and has_dups:
            raise ValueError(f"Duplicate raw/voxel hash detected during merge: {dup_report}")

        stacked: dict[str, np.ndarray] = {
            "patient_id": np.asarray([r["patient_id"] for r in records]),
            "dataset": np.asarray([r["dataset"] for r in records]),
            "frozen_partition": np.asarray([r["frozen_partition"] for r in records]),
            "vendor_code": np.asarray([r["vendor_code"] for r in records]),
            "clinical_center": np.asarray([r["clinical_center"] for r in records]),
            "official_pathology": np.asarray([r["official_pathology"] for r in records]),
            "cv_fold_4_dev": np.asarray([_safe_fold_int(r["cv_fold_4_dev"]) for r in records], dtype=np.int64),
            "ed_frame_index": np.asarray([int(r["ed_frame_index"]) for r in records], dtype=np.int64),
            "es_frame_index": np.asarray([int(r["es_frame_index"]) for r in records], dtype=np.int64),
        }
        for k in EXPECTED_ARRAY_SHAPES:
            stacked[k] = np.ascontiguousarray(np.stack(feat_lists[k], axis=0), dtype=np.float32)

        buf = io.BytesIO()
        np.savez(buf, **stacked)
        merged_bytes = buf.getvalue()
        _atomic_write_bytes(self.merged_npz_path, merged_bytes)
        merged_sha = compute_file_sha256(self.merged_npz_path)

        manifest_payload = {
            "phase_id": config["experiment"]["phase_id"],
            "candidate_id": config["experiment"].get("candidate_id", "C01"),
            "backbone": config["model"]["backbone"],
            "device": config["experiment"]["device"],
            "dtype": config["experiment"]["dtype"],
            "checkpoint_sha256": expected_checkpoint_sha256,
            "preproc_config_sha256": expected_preproc_sha256,
            "preproc_config_sha256_computed": compute_preproc_config_sha256(config),
            "cohort_manifest_sha256": expected_manifest_sha256,
            "frozen_partitions_included": [self.allowed_partition],
            "patient_count": len(records),
            "volume_count": len(records) * 2,
            "patient_ids": [r["patient_id"] for r in records],
            "tensor_shapes": {k: list(v.shape) for k, v in stacked.items()},
            "duplicate_checks": dup_report,
            "features_npz_file": self.merged_npz_path.name,
            "features_npz_bytes": len(merged_bytes),
            "features_npz_sha256": merged_sha,
            "patient_provenance": records,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_write_json(self.merged_manifest_path, manifest_payload)
        verify_info = self.verify_merged_archive(
            expected_checkpoint_sha256=expected_checkpoint_sha256,
            expected_preproc_sha256=expected_preproc_sha256,
            expected_manifest_sha256=expected_manifest_sha256,
            expected_arrays=stacked,
        )
        manifest_payload["reload_verification"] = verify_info
        _atomic_write_json(self.merged_manifest_path, manifest_payload)
        return manifest_payload

    def verify_merged_archive(
        self,
        *,
        expected_checkpoint_sha256: str,
        expected_preproc_sha256: str,
        expected_manifest_sha256: str,
        expected_arrays: dict[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify merged .npz and manifest JSON checksums, shapes, finiteness, and reload exactness."""
        if not self.merged_npz_path.is_file() or not self.merged_manifest_path.is_file():
            raise FileNotFoundError("Merged feature archive or manifest file missing.")

        meta = json.loads(self.merged_manifest_path.read_text(encoding="utf-8"))
        if str(meta.get("checkpoint_sha256")) != str(expected_checkpoint_sha256):
            raise ValueError("Merged archive checkpoint_sha256 mismatch.")
        if str(meta.get("preproc_config_sha256")) != str(expected_preproc_sha256):
            raise ValueError("Merged archive preproc_config_sha256 mismatch.")
        if str(meta.get("cohort_manifest_sha256")) != str(expected_manifest_sha256):
            raise ValueError("Merged archive cohort_manifest_sha256 mismatch.")
        if meta.get("frozen_partitions_included") != [self.allowed_partition]:
            raise ValueError("Merged archive partition lock violated.")

        live_sha = compute_file_sha256(self.merged_npz_path)
        if live_sha != str(meta.get("features_npz_sha256")):
            raise ValueError(
                f"Merged archive SHA-256 mismatch: expected {meta.get('features_npz_sha256')}, got {live_sha}"
            )

        n_pts = int(meta["patient_count"])
        max_abs_diff = 0.0
        with np.load(self.merged_npz_path, allow_pickle=False) as data:
            pids = data["patient_id"].tolist()
            if pids != meta["patient_ids"] or len(pids) != n_pts:
                raise ValueError("Merged archive patient_id order mismatch.")
            if set(data["frozen_partition"].tolist()) != {self.allowed_partition}:
                raise ValueError(f"Non-{self.allowed_partition} rows found inside merged archive.")

            for key, s_shape in EXPECTED_ARRAY_SHAPES.items():
                arr = np.asarray(data[key])
                if arr.dtype != np.float32 or arr.shape != (n_pts, *s_shape):
                    raise ValueError(f"Merged array {key} shape/dtype mismatch: {arr.shape}, {arr.dtype}")
                if not np.isfinite(arr).all():
                    raise ValueError(f"Non-finite values in merged array {key}")
                if expected_arrays is not None:
                    diff = float(np.max(np.abs(arr - expected_arrays[key])))
                    max_abs_diff = max(max_abs_diff, diff)
                else:
                    # Also verify directly against shard arrays on disk
                    shard_vals = []
                    for pid in pids:
                        _, s_feats = self.load_patient_shard(pid)
                        shard_vals.append(s_feats[key])
                    diff = float(np.max(np.abs(arr - np.stack(shard_vals, axis=0))))
                    max_abs_diff = max(max_abs_diff, diff)

            ed_cat = np.concatenate([data[f"ed_stage_{i}"] for i in range(5)], axis=1)
            es_cat = np.concatenate([data[f"es_stage_{i}"] for i in range(5)], axis=1)
            max_abs_diff = max(
                max_abs_diff,
                float(np.max(np.abs(ed_cat - data["ed_concat_1488"]))),
                float(np.max(np.abs(es_cat - data["es_concat_1488"]))),
                float(np.max(np.abs((data["es_concat_1488"] - data["ed_concat_1488"]) - data["phase_diff_1488"]))),
            )

        if max_abs_diff != 0.0:
            raise ValueError(f"Reload exactness check failed: max_abs_diff={max_abs_diff}")

        return {
            "merged_npz_sha256": live_sha,
            "patient_count": n_pts,
            "reload_max_abs_diff": max_abs_diff,
            "nan_or_inf_count": 0,
        }
