"""Frozen patient-level cross-validation and dataset verification for Phase 8."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.data.manifest import compute_file_sha256
from src.models.baselines import CLASS_NAMES, LABEL_TO_IDX


def load_phase8_config(config_path: str | Path) -> dict[str, Any]:
    """Load Phase 8 YAML configuration and enforce locked CPU DEV_SEEN_POOL invariants."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing Phase 8 configuration file: {path}")
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML structure in {path}")
    if cfg["inputs"]["allowed_partition"] != "DEV_SEEN_POOL":
        raise ValueError("Phase 8 allows DEV_SEEN_POOL only.")
    if list(cfg["experiment"]["class_names"]) != list(CLASS_NAMES):
        raise ValueError(f"Expected class_names {list(CLASS_NAMES)}, got {cfg['experiment']['class_names']}")
    return cfg


def compute_phase8_config_sha256(config: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 of the Phase 8 configuration."""
    import hashlib

    canonical = json.dumps(config, sort_keys=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _resolve(path_str: str | Path, root: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (root / p)


def load_and_verify_dev_dataset(
    config: dict[str, Any],
    project_root: str | Path,
) -> dict[str, Any]:
    """Verify archive/manifest SHA-256s, alignment, folds, labels, and absence of held-out data."""
    root = Path(project_root).resolve()
    inp = config["inputs"]

    npz_path = _resolve(inp["features_npz"], root)
    f_manifest_path = _resolve(inp["features_manifest"], root)
    c_manifest_path = _resolve(inp["cohort_manifest"], root)

    live_npz_sha = compute_file_sha256(npz_path)
    if live_npz_sha != str(inp["expected_features_npz_sha256"]).lower():
        raise ValueError(
            f"Feature archive SHA-256 mismatch: expected {inp['expected_features_npz_sha256']}, got {live_npz_sha}"
        )

    live_cohort_sha = compute_file_sha256(c_manifest_path)
    if live_cohort_sha != str(inp["expected_cohort_manifest_sha256"]).lower():
        raise ValueError(
            f"Cohort manifest SHA-256 mismatch: expected {inp['expected_cohort_manifest_sha256']}, got {live_cohort_sha}"
        )

    feat_meta = json.loads(f_manifest_path.read_text(encoding="utf-8"))
    if feat_meta.get("features_npz_sha256") != live_npz_sha:
        raise ValueError("Feature manifest JSON SHA-256 disagrees with live .npz archive.")
    if feat_meta.get("cohort_manifest_sha256") != live_cohort_sha:
        raise ValueError("Feature manifest JSON disagrees with live cohort manifest.")
    if feat_meta.get("frozen_partitions_included") != ["DEV_SEEN_POOL"]:
        raise ValueError("Feature manifest includes unexpected partition.")

    manifest_df = pd.read_csv(c_manifest_path, keep_default_na=False)
    dev_df = (
        manifest_df[
            (manifest_df["record_level"] == "INDIVIDUAL_PUBLIC_PID")
            & (manifest_df["inclusion_status"] == "INCLUDED")
            & (manifest_df["frozen_partition"] == "DEV_SEEN_POOL")
        ]
        .sort_values("patient_id")
        .reset_index(drop=True)
    )

    expected_n = int(inp["expected_patients"])
    if len(dev_df) != expected_n:
        raise ValueError(f"Expected {expected_n} DEV_SEEN_POOL rows, found {len(dev_df)}")

    archive: dict[str, np.ndarray] = {}
    with np.load(npz_path, allow_pickle=False) as data:
        for key in data.files:
            arr = np.asarray(data[key])
            if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
                raise ValueError(f"Non-finite values found in cached array {key}")
            archive[key] = arr

    npz_pids = [str(x) for x in archive["patient_id"].tolist()]
    man_pids = [str(x) for x in dev_df["patient_id"].tolist()]
    if npz_pids != man_pids:
        raise ValueError("Feature archive patient ordering does not match sorted DEV_SEEN_POOL manifest.")

    if set(str(x) for x in archive["frozen_partition"].tolist()) != {"DEV_SEEN_POOL"}:
        raise ValueError("Non-DEV_SEEN_POOL sample detected inside feature archive.")

    folds = np.asarray(archive["cv_fold_4_dev"], dtype=np.int64)
    man_folds = dev_df["cv_fold_4_dev"].astype(np.int64).to_numpy()
    if not np.array_equal(folds, man_folds):
        raise ValueError("Fold vector in .npz disagrees with FINAL_COHORT_MANIFEST.csv.")

    pathology = np.asarray([str(x) for x in archive["official_pathology"].tolist()])
    man_path = np.asarray([str(x) for x in dev_df["official_pathology"].tolist()])
    if not np.array_equal(pathology, man_path):
        raise ValueError("Pathology vector in .npz disagrees with FINAL_COHORT_MANIFEST.csv.")

    labels = np.asarray([LABEL_TO_IDX[p] for p in pathology], dtype=np.int64)

    fold_counts = {str(f): int((folds == f).sum()) for f in sorted(set(folds.tolist()))}
    if fold_counts != {str(k): int(v) for k, v in inp["expected_fold_counts"].items()}:
        raise ValueError(f"Unexpected fold counts: {fold_counts}")

    class_counts = {c: int((pathology == c).sum()) for c in sorted(set(pathology.tolist()))}
    if class_counts != {str(k): int(v) for k, v in inp["expected_class_counts"].items()}:
        raise ValueError(f"Unexpected class counts: {class_counts}")

    return {
        "archive": archive,
        "patient_ids": np.asarray(npz_pids),
        "labels": labels,
        "pathology": pathology,
        "folds": folds,
        "vendor_code": np.asarray([str(x) for x in archive["vendor_code"].tolist()]),
        "clinical_center": np.asarray([str(x) for x in archive["clinical_center"].tolist()]),
        "features_sha256": live_npz_sha,
        "manifest_sha256": live_cohort_sha,
        "preproc_config_sha256": str(feat_meta["preproc_config_sha256"]),
        "config_sha256": compute_phase8_config_sha256(config),
    }


def get_outer_fold_indices(
    folds: np.ndarray,
    outer_fold: int,
    patient_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return disjoint (train_idx, val_idx) for a frozen outer fold."""
    val_mask = folds == int(outer_fold)
    train_mask = ~val_mask
    train_idx = np.flatnonzero(train_mask)
    val_idx = np.flatnonzero(val_mask)
    if len(train_idx) == 0 or len(val_idx) == 0:
        raise ValueError(f"Empty outer fold split for fold={outer_fold}")
    if set(train_idx.tolist()) & set(val_idx.tolist()):
        raise AssertionError("Index overlap between outer train and outer val!")
    if patient_ids is not None:
        tr_pids = set(patient_ids[train_idx].tolist())
        va_pids = set(patient_ids[val_idx].tolist())
        if tr_pids & va_pids:
            raise AssertionError(f"Patient overlap in outer fold {outer_fold}: {tr_pids & va_pids}")
    return train_idx, val_idx


def get_inner_fold_splits(
    folds: np.ndarray,
    outer_fold: int,
    patient_ids: np.ndarray | None = None,
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Return deterministic 3-fold inner CV splits strictly inside outer_train."""
    inner_fold_ids = [f for f in (0, 1, 2, 3) if f != int(outer_fold)]
    splits: list[tuple[int, np.ndarray, np.ndarray]] = []
    outer_val_set = set(np.flatnonzero(folds == int(outer_fold)).tolist())

    for inner_val_fold in inner_fold_ids:
        in_val_idx = np.flatnonzero(folds == inner_val_fold)
        in_tr_idx = np.flatnonzero((folds != int(outer_fold)) & (folds != inner_val_fold))
        if set(in_tr_idx.tolist()) & set(in_val_idx.tolist()):
            raise AssertionError("Inner train/val overlap detected.")
        if (set(in_tr_idx.tolist()) | set(in_val_idx.tolist())) & outer_val_set:
            raise AssertionError("Outer validation fold leaked into inner CV split!")
        if patient_ids is not None:
            tr_pids = set(patient_ids[in_tr_idx].tolist())
            va_pids = set(patient_ids[in_val_idx].tolist())
            out_pids = set(patient_ids[list(outer_val_set)].tolist())
            if (tr_pids & va_pids) or ((tr_pids | va_pids) & out_pids):
                raise AssertionError("Patient-level leakage detected in inner CV split!")
        splits.append((inner_val_fold, in_tr_idx, in_val_idx))
    return splits
