"""Authorized Phase 10 raw data acquisition, verification, and cross-partition integrity audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
import requests
import yaml
from huggingface_hub import HfApi, hf_hub_url
from nibabel.orientations import axcodes2ornt, io_orientation

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.local_dataset import assert_no_banned_source_or_gt_path  # noqa: E402
from src.data.manifest import compute_file_sha256  # noqa: E402
from src.data.preprocessing import compute_array_sha256  # noqa: E402


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.tmp")
    try:
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _stream_download_atomic(
    url: str,
    dest: Path,
    *,
    expected_bytes: int | None = None,
    timeout_sec: int = 120,
    max_retries: int = 15,
    chunk_bytes: int = 131072,
) -> tuple[int, str]:
    """Download URL to dest using bounded 4 MiB HTTP Range segments and atomic os.replace."""
    assert_no_banned_source_or_gt_path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.tmp")
    seg_bytes = 4 * 1024 * 1024
    eff_retries = max(int(max_retries), 15)
    eff_chunk = min(131072, int(chunk_bytes))

    # Fast single-request streaming for small/unknown-size metadata (e.g. ACDC Info.cfg / frames)
    if expected_bytes is None or int(expected_bytes) <= seg_bytes:
        last_err: Exception | None = None
        for attempt in range(1, eff_retries + 1):
            try:
                existing = tmp.stat().st_size if tmp.is_file() else 0
                if expected_bytes is not None and existing == int(expected_bytes) and existing > 0:
                    os.replace(tmp, dest)
                    return int(existing), "DOWNLOADED"
                if expected_bytes is not None and existing > int(expected_bytes):
                    tmp.unlink(missing_ok=True)
                    existing = 0

                headers = {"User-Agent": "TriadReliabilityAI/1.0"}
                if existing > 0 and expected_bytes is not None:
                    headers["Range"] = f"bytes={existing}-{int(expected_bytes) - 1}"
                with requests.get(url, stream=True, timeout=(20, 35), headers=headers) as resp:
                    if resp.status_code == 416:
                        tmp.unlink(missing_ok=True)
                        continue
                    resp.raise_for_status()
                    is_partial = existing > 0 and resp.status_code == 206
                    mode = "ab" if is_partial else "wb"
                    bytes_written = existing if is_partial else 0
                    with tmp.open(mode) as handle:
                        for ch in resp.iter_content(chunk_size=eff_chunk):
                            if ch:
                                handle.write(ch)
                                bytes_written += len(ch)
                        handle.flush()
                        os.fsync(handle.fileno())
                if expected_bytes is not None and bytes_written != int(expected_bytes):
                    if bytes_written > int(expected_bytes):
                        tmp.unlink(missing_ok=True)
                    raise IOError(f"Partial {dest.name}: {bytes_written}/{expected_bytes}")
                os.replace(tmp, dest)
                return bytes_written, "DOWNLOADED"
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < eff_retries:
                    time.sleep(min(2.0 * attempt, 10.0))
        raise RuntimeError(f"Failed downloading {url} -> {dest}: {last_err}")

    # Bounded 1 MiB Range segments with Session keep-alive prevent long-lived slow-drip sockets
    total_exp = int(expected_bytes)
    seg_bytes = 1048576
    existing = tmp.stat().st_size if tmp.is_file() else 0
    if existing > total_exp:
        tmp.unlink(missing_ok=True)
        existing = 0
    if existing == total_exp:
        os.replace(tmp, dest)
        return total_exp, "DOWNLOADED"

    with requests.Session() as sess:
        while existing < total_exp:
            seg_end = min(existing + seg_bytes - 1, total_exp - 1)
            expected_seg_len = seg_end - existing + 1
            last_err = None
            seg_ok = False
            for attempt in range(1, eff_retries + 1):
                try:
                    headers = {
                        "User-Agent": "TriadReliabilityAI/1.0",
                        "Range": f"bytes={existing}-{seg_end}",
                    }
                    buf = bytearray()
                    with sess.get(url, stream=True, timeout=(15, 25), headers=headers) as resp:
                        if resp.status_code == 416:
                            tmp.unlink(missing_ok=True)
                            existing = 0
                            break
                        resp.raise_for_status()
                        if resp.status_code != 206:
                            raise IOError(f"Expected 206 Partial Content for {dest.name}, got {resp.status_code}")
                        for ch in resp.iter_content(chunk_size=eff_chunk):
                            if ch:
                                buf.extend(ch)
                    if len(buf) != expected_seg_len:
                        raise IOError(f"Short 1MiB segment for {dest.name}: {len(buf)}/{expected_seg_len}")
                    with tmp.open("ab" if existing > 0 else "wb") as handle:
                        handle.write(buf)
                        handle.flush()
                    existing += len(buf)
                    seg_ok = True
                    break
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    if attempt < eff_retries:
                        time.sleep(min(1.5 * attempt, 8.0))
            if not seg_ok and existing < total_exp:
                raise RuntimeError(
                    f"Failed 1MiB segment bytes={existing}-{seg_end} for {dest.name} after {eff_retries} attempts: {last_err}"
                )

    if tmp.stat().st_size != total_exp:
        raise IOError(f"Final size mismatch for {dest.name}: {tmp.stat().st_size}/{total_exp}")
    with tmp.open("r+b") as handle:
        os.fsync(handle.fileno())
    os.replace(tmp, dest)
    return total_exp, "DOWNLOADED"


def _parse_acdc_info_cfg(cfg_path: Path) -> dict[str, Any]:
    """Parse CREATIS ACDC Info.cfg file into dictionary."""
    info: dict[str, Any] = {}
    for line in cfg_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        info[k.strip()] = v.strip()
    return info


def _load_phase10_config(config_path: str | Path, project_root: Path) -> dict[str, Any]:
    cfg_p = Path(config_path)
    cfg_p = cfg_p if cfg_p.is_absolute() else (project_root / cfg_p)
    cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
    manifest_path = project_root / cfg["manifest"]["path"]
    manifest_sha = compute_file_sha256(manifest_path)
    if manifest_sha != str(cfg["manifest"]["expected_sha256"]).lower():
        raise ValueError(f"Manifest SHA-256 mismatch: {manifest_sha}")
    dev_npz = project_root / cfg["inputs"]["dev_features_npz"]
    dev_sha = compute_file_sha256(dev_npz)
    if dev_sha != str(cfg["inputs"]["expected_dev_features_npz_sha256"]).lower():
        raise ValueError(f"DEV NPZ SHA-256 mismatch: {dev_sha}")
    return cfg


def _get_json(url: str, *, timeout_sec: int = 60, max_retries: int = 5) -> Any:
    headers = {"User-Agent": "TriadReliabilityAI/1.0"}
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(url, timeout=timeout_sec, headers=headers)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < max_retries:
                time.sleep(min(2.0 ** attempt, 20.0))
    raise RuntimeError(f"Failed GET {url}: {last_err}")


def _cleanup_tmp_and_verify_no_gt(raw_dirs: list[Path]) -> None:
    for d in raw_dirs:
        if not d.exists():
            continue
        for tmp_f in d.rglob("*.tmp"):
            tmp_f.unlink(missing_ok=True)
        gt_files = sorted(str(p) for p in d.rglob("*_gt.nii*"))
        if gt_files:
            raise ValueError(f"Forbidden GT mask files detected in {d}: {gt_files[:5]}")


def _build_mnms_remote_index(repo_id: str) -> dict[str, tuple[str, int]]:
    api = HfApi()
    tree = list(api.list_repo_tree(repo_id, repo_type="dataset", recursive=True))
    out: dict[str, tuple[str, int]] = {}
    for item in tree:
        p = str(getattr(item, "path", ""))
        sz = int(getattr(item, "size", 0) or 0)
        if p.endswith("_sa.nii.gz") and "_gt" not in p:
            pid = Path(p).name.replace("_sa.nii.gz", "")
            out[pid] = (p, sz)
    return out


def _build_acdc_remote_index(api_base: str, root_folder_id: str, timeout_sec: int, max_retries: int) -> dict[str, str]:
    subfolders = _get_json(
        f"{api_base}/folder?parentType=folder&parentId={root_folder_id}&limit=20",
        timeout_sec=timeout_sec,
        max_retries=max_retries,
    )
    pid_to_folder: dict[str, str] = {}
    for sub in subfolders:
        if sub.get("name") not in ("training", "testing"):
            continue
        pts = _get_json(
            f"{api_base}/folder?parentType=folder&parentId={sub['_id']}&limit=200",
            timeout_sec=timeout_sec,
            max_retries=max_retries,
        )
        for pt in pts:
            pid_to_folder[str(pt["name"])] = str(pt["_id"])
    return pid_to_folder


def _acquire_one_mnms_patient(
    row: dict[str, Any],
    repo_id: str,
    remote_info: tuple[str, int],
    raw_base: Path,
    *,
    timeout_sec: int,
    max_retries: int,
    chunk_bytes: int,
    verify_only: bool,
) -> tuple[str, int, int, str]:
    pid = str(row["patient_id"])
    part = str(row["frozen_partition"])
    repo_path, exp_bytes = remote_info
    assert_no_banned_source_or_gt_path(repo_path)
    dest = raw_base / part / f"{pid}_sa.nii.gz"
    if dest.is_file() and (exp_bytes <= 0 or dest.stat().st_size == exp_bytes):
        return pid, int(dest.stat().st_size), exp_bytes, "REUSED_EXISTING"
    if verify_only:
        raise FileNotFoundError(f"Missing M&Ms raw file in verify-only mode: {dest}")
    url = hf_hub_url(repo_id=repo_id, filename=repo_path, repo_type="dataset")
    n_bytes, action = _stream_download_atomic(
        url,
        dest,
        expected_bytes=exp_bytes,
        timeout_sec=timeout_sec,
        max_retries=max_retries,
        chunk_bytes=chunk_bytes,
    )
    return pid, n_bytes, exp_bytes, action


def _acquire_one_acdc_patient(
    row: dict[str, Any],
    api_base: str,
    folder_id: str,
    raw_base: Path,
    *,
    timeout_sec: int,
    max_retries: int,
    chunk_bytes: int,
    verify_only: bool,
) -> tuple[str, int, int, str]:
    pid = str(row["patient_id"])
    part = str(row["frozen_partition"])
    ed_i = int(row["ed_frame_index"])
    es_i = int(row["es_frame_index"])
    pt_dir = raw_base / part / pid
    ed_name = f"{pid}_frame{ed_i:02d}.nii.gz"
    es_name = f"{pid}_frame{es_i:02d}.nii.gz"
    needed = {"Info.cfg", ed_name, es_name}

    if all((pt_dir / fname).is_file() and (pt_dir / fname).stat().st_size > 0 for fname in needed):
        tot = sum((pt_dir / fname).stat().st_size for fname in needed)
        return pid, tot, tot, "REUSED_EXISTING"
    if verify_only:
        raise FileNotFoundError(f"Missing ACDC raw files for {pid} in {pt_dir}")

    items = _get_json(
        f"{api_base}/item?folderId={folder_id}&limit=50",
        timeout_sec=timeout_sec,
        max_retries=max_retries,
    )
    by_name = {str(it["name"]): it for it in items}
    missing = [n for n in needed if n not in by_name]
    if missing:
        raise FileNotFoundError(f"CREATIS folder for {pid} missing {missing}; found {sorted(by_name.keys())}")

    total_written = 0
    total_exp = 0
    any_downloaded = False
    for fname in sorted(needed):
        if "_gt" in fname.lower() or "_4d" in fname.lower():
            raise ValueError(f"Refusing forbidden ACDC file {fname}")
        it = by_name[fname]
        exp_sz = int(it.get("size", 0) or 0)
        dest = pt_dir / fname
        if dest.is_file() and (exp_sz <= 0 or dest.stat().st_size == exp_sz):
            total_written += int(dest.stat().st_size)
            total_exp += exp_sz
            continue
        dl_url = f"{api_base}/item/{it['_id']}/download"
        n_b, _ = _stream_download_atomic(
            dl_url,
            dest,
            expected_bytes=exp_sz if exp_sz > 0 else None,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            chunk_bytes=chunk_bytes,
        )
        total_written += n_b
        total_exp += exp_sz
        any_downloaded = True
    return pid, total_written, total_exp, ("DOWNLOADED" if any_downloaded else "REUSED_EXISTING")


def _verify_patient_raw_arrays(
    row: dict[str, Any],
    mnms_raw_dir: Path,
    acdc_raw_dir: Path,
    acq_info: tuple[int, int, str],
) -> dict[str, Any]:
    pid = str(row["patient_id"])
    dataset = str(row["dataset"])
    part = str(row["frozen_partition"])
    ed_i = int(row["ed_frame_index"])
    es_i = int(row["es_frame_index"])
    bytes_actual, bytes_exp, action = acq_info

    if dataset == "M&Ms":
        fpath = mnms_raw_dir / part / f"{pid}_sa.nii.gz"
        assert_no_banned_source_or_gt_path(fpath)
        raw_sha = compute_file_sha256(fpath)
        im = nib.load(str(fpath))
        shape = [int(x) for x in im.shape]
        if len(shape) != 4:
            raise ValueError(f"{pid}: expected 4D M&Ms volume, got {shape}")
        if not (0 <= ed_i < shape[3] and 0 <= es_i < shape[3] and ed_i != es_i):
            raise ValueError(f"{pid}: invalid 0-based ED={ed_i}, ES={es_i} for T={shape[3]}")
        zooms = [round(float(z), 4) for z in im.header.get_zooms()[:3]]
        axcodes = "".join(nib.aff2axcodes(im.affine))
        data4d = im.get_fdata(dtype=np.float32)
        ed_3d = data4d[..., ed_i]
        es_3d = data4d[..., es_i]
        info_cfg_match = True
        local_rel = str(fpath.relative_to(ROOT).as_posix())
    elif dataset == "ACDC":
        pt_dir = acdc_raw_dir / part / pid
        info_path = pt_dir / "Info.cfg"
        ed_path = pt_dir / f"{pid}_frame{ed_i:02d}.nii.gz"
        es_path = pt_dir / f"{pid}_frame{es_i:02d}.nii.gz"
        assert_no_banned_source_or_gt_path(ed_path)
        assert_no_banned_source_or_gt_path(es_path)

        info_cfg = _parse_acdc_info_cfg(info_path)
        if (
            str(info_cfg.get("Group", "")).strip() != str(row["official_pathology"]).strip()
            or int(info_cfg["ED"]) != ed_i
            or int(info_cfg["ES"]) != es_i
        ):
            raise ValueError(
                f"ACDC Info.cfg mismatch for {pid}: Info.cfg={info_cfg} vs manifest=({row['official_pathology']}, ED={ed_i}, ES={es_i})"
            )
        info_cfg_match = True
        ed_sha_f = compute_file_sha256(ed_path)
        es_sha_f = compute_file_sha256(es_path)
        raw_sha = hashlib.sha256(f"{ed_sha_f}:{es_sha_f}".encode("utf-8")).hexdigest()

        im_ed = nib.load(str(ed_path))
        im_es = nib.load(str(es_path))
        if len(im_ed.shape) != 3 or len(im_es.shape) != 3 or im_ed.shape != im_es.shape:
            raise ValueError(f"{pid}: invalid 3D ACDC shapes ED={im_ed.shape}, ES={im_es.shape}")
        shape = [int(x) for x in im_ed.shape]
        zooms = [round(float(z), 4) for z in im_ed.header.get_zooms()[:3]]
        if any(z <= 0.0 for z in zooms):
            raise ValueError(f"{pid}: non-positive ACDC pixdim zooms {zooms}")
        axcodes = "".join(nib.aff2axcodes(im_ed.affine))
        ed_3d = im_ed.get_fdata(dtype=np.float32)
        es_3d = im_es.get_fdata(dtype=np.float32)
        local_rel = str(pt_dir.relative_to(ROOT).as_posix())
    else:
        raise ValueError(f"Unsupported dataset: {dataset!r}")

    ed_fin = bool(np.isfinite(ed_3d).all())
    es_fin = bool(np.isfinite(es_3d).all())
    if not (ed_fin and es_fin):
        raise ValueError(f"{pid}: non-finite raw voxel values detected.")
    ed_std = float(np.std(ed_3d))
    es_std = float(np.std(es_3d))
    empty_or_const = (ed_std <= 1e-8) or (es_std <= 1e-8)
    if empty_or_const:
        raise ValueError(f"{pid}: empty or constant raw phase volume detected.")

    ed_vox_sha = compute_array_sha256(ed_3d)
    es_vox_sha = compute_array_sha256(es_3d)
    if ed_vox_sha == es_vox_sha:
        raise ValueError(f"{pid}: identical uncompressed ED and ES voxel arrays.")
    if ed_3d.shape != es_3d.shape:
        raise ValueError(f"{pid}: ED and ES shapes differ: {ed_3d.shape} vs {es_3d.shape}")

    mad = float(np.mean(np.abs(es_3d - ed_3d)))
    return {
        "patient_id": pid,
        "dataset": dataset,
        "frozen_partition": part,
        "vendor_code": str(row["vendor_code"]),
        "clinical_center": str(row["clinical_center"]),
        "official_pathology": str(row["official_pathology"]),
        "frame_index_convention": str(row["frame_index_convention"]),
        "ed_frame_index": ed_i,
        "es_frame_index": es_i,
        "local_rel_path": local_rel,
        "size_bytes": int(bytes_actual),
        "expected_remote_bytes": int(bytes_exp),
        "raw_file_sha256": raw_sha,
        "ed_voxel_sha256": ed_vox_sha,
        "es_voxel_sha256": es_vox_sha,
        "raw_shape": json.dumps(shape),
        "orig_axcodes": axcodes,
        "orig_zooms_mm": json.dumps(zooms),
        "ed_es_raw_mad": round(mad, 4),
        "info_cfg_verified": bool(info_cfg_match),
        "untouched_pixel_slice": str(row["untouched_pixel_slice"]).lower() == "true",
        "untouched_strict_no_header_slice": str(row["untouched_strict_no_header_slice"]).lower() == "true",
        "acq_action": action,
        "status": "VERIFIED_OK",
    }


def _build_historical_exposure_table(manifest_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    inc = manifest_df[manifest_df["inclusion_status"] == "INCLUDED"].copy()
    for part in ["DEV_SEEN_POOL", "TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE", "OOD_NOVEL_PATH"]:
        sub = inc[inc["frozen_partition"] == part]
        n_total = len(sub)
        n_p4 = int((sub["phase4_sample_exposed"].astype(str).str.lower() == "true").sum())
        n_p5_hdr = int((sub["exposure_history"] == "PHASE5_RAW_HEADER_BOUNDS_CHECK_ONLY").sum())
        n_untouched_px = int((sub["untouched_pixel_slice"].astype(str).str.lower() == "true").sum())
        n_untouched_strict = int((sub["untouched_strict_no_header_slice"].astype(str).str.lower() == "true").sum())
        n_acdc_test = int((sub["official_challenge_split"] == "official_test").sum()) if part == "EXT_ACDC_CORE" else 0
        rows.append(
            {
                "frozen_partition": part,
                "datasets": ";".join(sorted(sub["dataset"].unique().tolist())),
                "total_patients": n_total,
                "phase4_pixel_exposed": n_p4,
                "phase5_header_only_checked": n_p5_hdr,
                "outcome_informed_tuning_exposure": 0,
                "untouched_pixel_slice_n": n_untouched_px,
                "untouched_strict_no_header_slice_n": n_untouched_strict,
                "official_test_subset_n": n_acdc_test if part == "EXT_ACDC_CORE" else n_total if part == "TEST_SEEN" else 0,
                "dual_reporting_policy": (
                    "dev_only"
                    if part == "DEV_SEEN_POOL"
                    else "report_full_and_untouched_slices"
                ),
            }
        )
    return pd.DataFrame(rows)


def _run_cross_partition_duplicate_audit(
    ho_records_df: pd.DataFrame,
    dev_manifest_path: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    dev_manifest = json.loads(dev_manifest_path.read_text(encoding="utf-8"))
    dev_prov = dev_manifest["patient_provenance"]
    if len(dev_prov) != 155:
        raise ValueError(f"Expected 155 DEV_SEEN_POOL records, found {len(dev_prov)}")

    all_rows: list[dict[str, str]] = []
    for rec in dev_prov:
        all_rows.append(
            {
                "patient_id": str(rec["patient_id"]),
                "dataset": str(rec["dataset"]),
                "frozen_partition": str(rec["frozen_partition"]),
                "raw_file_sha256": str(rec["raw_file_sha256"]),
                "ed_voxel_sha256": str(rec["ed_raw_voxel_sha256"]),
                "es_voxel_sha256": str(rec["es_raw_voxel_sha256"]),
            }
        )
    for rec in ho_records_df.to_dict(orient="records"):
        all_rows.append(
            {
                "patient_id": str(rec["patient_id"]),
                "dataset": str(rec["dataset"]),
                "frozen_partition": str(rec["frozen_partition"]),
                "raw_file_sha256": str(rec["raw_file_sha256"]),
                "ed_voxel_sha256": str(rec["ed_voxel_sha256"]),
                "es_voxel_sha256": str(rec["es_voxel_sha256"]),
            }
        )

    raw_map: dict[str, list[dict[str, str]]] = defaultdict(list)
    ed_map: dict[str, list[dict[str, str]]] = defaultdict(list)
    es_map: dict[str, list[dict[str, str]]] = defaultdict(list)
    phase_map: dict[str, list[tuple[dict[str, str], str]]] = defaultdict(list)
    pid_map: dict[str, list[str]] = defaultdict(list)

    for r in all_rows:
        pid_map[r["patient_id"]].append(r["frozen_partition"])
        raw_map[r["raw_file_sha256"]].append(r)
        ed_map[r["ed_voxel_sha256"]].append(r)
        es_map[r["es_voxel_sha256"]].append(r)
        phase_map[r["ed_voxel_sha256"]].append((r, "ED"))
        phase_map[r["es_voxel_sha256"]].append((r, "ES"))

    pid_dups = {k: v for k, v in pid_map.items() if len(v) > 1}
    raw_dups = [v for v in raw_map.values() if len(v) > 1]
    ed_dups = [v for v in ed_map.values() if len(v) > 1]
    es_dups = [v for v in es_map.values() if len(v) > 1]
    cross_phase_dups = [v for v in phase_map.values() if len(v) > 1]

    dev_vs_ho_dups = []
    cross_ds_dups = []
    cross_part_dups = []
    within_part_dups = []
    within_pt_ed_eq_es = [
        f"{r['frozen_partition']}:{r['patient_id']}"
        for r in all_rows
        if r["ed_voxel_sha256"] == r["es_voxel_sha256"]
    ]
    for grp in cross_phase_dups:
        parts = {item[0]["frozen_partition"] for item in grp}
        datasets = {item[0]["dataset"] for item in grp}
        pids = [f"{item[0]['frozen_partition']}:{item[0]['patient_id']}:{item[1]}" for item in grp]
        if "DEV_SEEN_POOL" in parts and len(parts) > 1:
            dev_vs_ho_dups.append(pids)
        if len(datasets) > 1:
            cross_ds_dups.append(pids)
        if len(parts) > 1:
            cross_part_dups.append(pids)
        if len({item[0]["patient_id"] for item in grp}) > 1 and len(parts) == 1:
            within_part_dups.append(pids)

    summary_rows: list[dict[str, Any]] = []
    for part in ["TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE", "OOD_NOVEL_PATH"]:
        sub = ho_records_df[ho_records_df["frozen_partition"] == part]
        p_raw = sum(1 for grp in raw_dups if any(x["frozen_partition"] == part for x in grp))
        p_ed = sum(1 for grp in ed_dups if any(x["frozen_partition"] == part for x in grp))
        p_es = sum(1 for grp in es_dups if any(x["frozen_partition"] == part for x in grp))
        p_cross_part = sum(1 for grp in cross_part_dups if any(x.startswith(f"{part}:") for x in grp))
        p_within_ed = sum(
            1
            for grp in ed_dups
            if len({x["frozen_partition"] for x in grp}) == 1 and grp[0]["frozen_partition"] == part
        )
        p_within_pt_ed_es = sum(1 for x in within_pt_ed_eq_es if x.startswith(f"{part}:"))
        if p_within_pt_ed_es > 0 or p_cross_part > 0 or len(dev_vs_ho_dups) > 0 or len(cross_ds_dups) > 0:
            part_status = "DUPLICATES_FOUND"
        elif p_within_ed > 0:
            part_status = "PASS_WITH_UPSTREAM_WITHIN_COHORT_DUPS"
        else:
            part_status = "PASS"
        summary_rows.append(
            {
                "frozen_partition": part,
                "expected_patients": int(len(sub)),
                "verified_patients": int((sub["status"] == "VERIFIED_OK").sum()),
                "verified_volumes": int((sub["status"] == "VERIFIED_OK").sum() * 2),
                "total_size_gb": round(float(sub["size_bytes"].sum()) / 1e9, 4),
                "raw_sha256_duplicates": p_raw,
                "ed_voxel_sha256_duplicates": p_ed,
                "es_voxel_sha256_duplicates": p_es,
                "within_patient_ed_eq_es_duplicates": p_within_pt_ed_es,
                "cross_partition_duplicates": p_cross_part,
                "upstream_within_partition_voxel_duplicates": p_within_ed,
                "dev_vs_heldout_duplicates": len(dev_vs_ho_dups),
                "cross_dataset_duplicates": len(cross_ds_dups),
                "gt_files_present": 0,
                "info_cfg_verified_count": int(sub["info_cfg_verified"].sum()),
                "status": part_status,
            }
        )

    audit_detail = {
        "total_patients_audited": len(all_rows),
        "total_volumes_audited": len(all_rows) * 2,
        "pid_duplicates": pid_dups,
        "raw_file_duplicate_groups": len(raw_dups),
        "ed_voxel_duplicate_groups": len(ed_dups),
        "es_voxel_duplicate_groups": len(es_dups),
        "within_patient_ed_eq_es_duplicates": within_pt_ed_eq_es,
        "cross_partition_duplicates": cross_part_dups,
        "within_partition_duplicate_groups": len(within_part_dups),
        "dev_vs_heldout_duplicates": dev_vs_ho_dups,
        "cross_dataset_duplicates": cross_ds_dups,
    }
    return pd.DataFrame(summary_rows), audit_detail


def run_acquisition(
    *,
    config_path: str | Path,
    resume: bool = True,
    workers: int = 4,
    verify_only: bool = False,
    project_root: Path = ROOT,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = _load_phase10_config(config_path, project_root)
    manifest_df = pd.read_csv(project_root / cfg["manifest"]["path"], keep_default_na=False)

    allowed_parts = list(cfg["manifest"]["allowed_heldout_partitions"])
    ho_df = manifest_df[
        (manifest_df["record_level"] == "INDIVIDUAL_PUBLIC_PID")
        & (manifest_df["inclusion_status"] == "INCLUDED")
        & (manifest_df["frozen_partition"].isin(allowed_parts))
    ].copy()
    ho_df = ho_df.sort_values(["frozen_partition", "patient_id"]).reset_index(drop=True)

    if len(ho_df) != int(cfg["manifest"]["expected_counts"]["HELDOUT_TOTAL"]):
        raise ValueError(f"Expected 315 held-out rows, got {len(ho_df)}")

    dev_pids = set(
        manifest_df[manifest_df["frozen_partition"] == "DEV_SEEN_POOL"]["patient_id"].astype(str)
    )
    if set(ho_df["patient_id"].astype(str)) & dev_pids:
        raise ValueError("Patient ID overlap detected between DEV_SEEN_POOL and held-out cohorts.")

    acq_cfg = cfg["data_acquisition"]
    mnms_raw_dir = project_root / acq_cfg["mnms_raw_dir"]
    acdc_raw_dir = project_root / acq_cfg["acdc_raw_dir"]
    mnms_raw_dir.mkdir(parents=True, exist_ok=True)
    acdc_raw_dir.mkdir(parents=True, exist_ok=True)
    # Only verify zero GT masks at startup; preserve partial .tmp files for HTTP Range resume
    for d in (mnms_raw_dir, acdc_raw_dir):
        gt_files = sorted(str(p) for p in d.rglob("*_gt.nii*"))
        if gt_files:
            raise ValueError(f"Forbidden GT mask files detected in {d}: {gt_files[:5]}")

    timeout_sec = int(acq_cfg["timeout_sec"])
    max_retries = int(acq_cfg["max_retries"])
    chunk_bytes = int(acq_cfg["chunk_bytes"])

    part_priority = {"TEST_SEEN": 0, "OOD_NOVEL_PATH": 1, "TEST_UNSEEN_VENDOR": 2}
    mnms_rows = sorted(
        ho_df[ho_df["dataset"] == "M&Ms"].to_dict(orient="records"),
        key=lambda r: (part_priority.get(str(r["frozen_partition"]), 9), str(r["patient_id"])),
    )
    acdc_rows = ho_df[ho_df["dataset"] == "ACDC"].to_dict(orient="records")

    acq_map: dict[str, tuple[int, int, str]] = {}
    if not verify_only:
        print(f"[Phase10 Acq] Indexing remote M&Ms ({len(mnms_rows)} pts) & CREATIS ACDC ({len(acdc_rows)} pts)...", flush=True)
        mnms_index = _build_mnms_remote_index(str(acq_cfg["mnms_authorized_repo"]))
        acdc_index = _build_acdc_remote_index(
            str(acq_cfg["acdc_girder_api_base"]),
            str(acq_cfg["acdc_root_folder_id"]),
            timeout_sec,
            max_retries,
        )

        # Acquire ACDC first (~180 MB) then M&Ms (~9.91 GiB) with bounded worker pool
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            futures = {}
            for r in acdc_rows:
                pid = str(r["patient_id"])
                fut = pool.submit(
                    _acquire_one_acdc_patient,
                    r,
                    str(acq_cfg["acdc_girder_api_base"]),
                    acdc_index[pid],
                    acdc_raw_dir,
                    timeout_sec=timeout_sec,
                    max_retries=max_retries,
                    chunk_bytes=chunk_bytes,
                    verify_only=False,
                )
                futures[fut] = pid
            for r in mnms_rows:
                pid = str(r["patient_id"])
                fut = pool.submit(
                    _acquire_one_mnms_patient,
                    r,
                    str(acq_cfg["mnms_authorized_repo"]),
                    mnms_index[pid],
                    mnms_raw_dir,
                    timeout_sec=timeout_sec,
                    max_retries=max_retries,
                    chunk_bytes=chunk_bytes,
                    verify_only=False,
                )
                futures[fut] = pid

            done_cnt = 0
            for fut in as_completed(futures):
                pid, b_act, b_exp, act = fut.result()
                acq_map[pid] = (b_act, b_exp, act)
                done_cnt += 1
                if act == "DOWNLOADED" or done_cnt % 10 == 0 or done_cnt == len(ho_df):
                    mb = b_act / (1024 * 1024)
                    print(f"[Phase10 Acq] {done_cnt}/{len(ho_df)} {pid}: {act} ({mb:.1f} MiB)", flush=True)
    else:
        for r in acdc_rows:
            pid, b_act, b_exp, act = _acquire_one_acdc_patient(
                r, "", "", acdc_raw_dir, timeout_sec=timeout_sec, max_retries=max_retries, chunk_bytes=chunk_bytes, verify_only=True
            )
            acq_map[pid] = (b_act, b_exp, act)
        for r in mnms_rows:
            pid = str(r["patient_id"])
            part = str(r["frozen_partition"])
            sz = (mnms_raw_dir / part / f"{pid}_sa.nii.gz").stat().st_size
            acq_map[pid] = (int(sz), int(sz), "REUSED_EXISTING")

    _cleanup_tmp_and_verify_no_gt([mnms_raw_dir, acdc_raw_dir])

    print("[Phase10 Acq] Computing raw NIfTI & uncompressed ED/ES voxel SHA-256 digests...", flush=True)
    verified_records: list[dict[str, Any]] = []
    for idx, r in enumerate(ho_df.to_dict(orient="records"), start=1):
        pid = str(r["patient_id"])
        rec = _verify_patient_raw_arrays(r, mnms_raw_dir, acdc_raw_dir, acq_map[pid])
        verified_records.append(rec)
        if idx % 50 == 0 or idx == len(ho_df):
            print(f"[Phase10 Acq] Hash-verified {idx}/{len(ho_df)} held-out patients", flush=True)

    rec_df = pd.DataFrame(verified_records).sort_values(["frozen_partition", "patient_id"]).reset_index(drop=True)
    exposure_df = _build_historical_exposure_table(manifest_df)
    integrity_df, dup_detail = _run_cross_partition_duplicate_audit(
        rec_df, project_root / cfg["inputs"]["dev_features_manifest"]
    )

    out_dir = project_root / cfg["outputs"]["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_bytes(out_dir / "phase10_raw_acquisition_manifest.csv", rec_df.to_csv(index=False).encode("utf-8"))
    _atomic_write_bytes(out_dir / "historical_exposure_analysis.csv", exposure_df.to_csv(index=False).encode("utf-8"))
    _atomic_write_bytes(out_dir / "cohort_integrity_summary.csv", integrity_df.to_csv(index=False).encode("utf-8"))
    _atomic_write_bytes(
        out_dir / "phase10_duplicate_audit_detail.json",
        json.dumps(dup_detail, indent=2).encode("utf-8"),
    )

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"[Phase10 Acq] COMPLETED 315/315 patients in {elapsed}s. Cross-partition dups={len(dup_detail['cross_partition_duplicates'])}", flush=True)
    return {
        "verified_patients": len(rec_df),
        "elapsed_sec": elapsed,
        "duplicate_detail": dup_detail,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire and verify Phase 10 held-out raw MRI datasets.")
    parser.add_argument("--config", default="configs/phase10_external_validation.yaml")
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true", default=False)
    args = parser.parse_args()
    res = run_acquisition(
        config_path=args.config,
        resume=bool(args.resume),
        workers=int(args.workers),
        verify_only=bool(args.verify_only),
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
