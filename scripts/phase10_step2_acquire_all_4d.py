"""Step 2 — Resumable Acquisition & Cryptographic Integrity Verification for ALL 315 Held-Out Patients.

- Acquires remaining 145 M&Ms 4D cine volumes from authorized zhuyinheng/mnms (reusing 20 existing + Range resume).
- Acquires 150 ACDC 4D cine volumes (_4d.nii.gz) from uncropped zhuyinheng/acdc AND cryptographically verifies
  exact uncompressed ED & ES voxel SHA-256 + spatial-zoom parity against official CREATIS frameED/frameES on disk.
- Enforces ZERO *_gt.nii* files anywhere.
- Runs full 470-patient (155 DEV + 315 held-out) cross-partition raw/voxel duplicate audit.
"""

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
import yaml
from huggingface_hub import HfApi, hf_hub_url

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.acquire_phase10_data import (
    _atomic_write_bytes,
    _build_historical_exposure_table,
    _build_mnms_remote_index,
    _cleanup_tmp_and_verify_no_gt,
    _load_phase10_config,
    _parse_acdc_info_cfg,
    _run_cross_partition_duplicate_audit,
    _stream_download_atomic,
)
from src.data.local_dataset import assert_no_banned_source_or_gt_path
from src.data.manifest import compute_file_sha256
from src.data.preprocessing import compute_array_sha256


def _build_acdc_4d_remote_index(repo_id: str = "zhuyinheng/acdc") -> dict[str, tuple[str, int]]:
    api = HfApi()
    tree = list(api.list_repo_tree(repo_id, repo_type="dataset", recursive=True))
    out: dict[str, tuple[str, int]] = {}
    for item in tree:
        p = str(getattr(item, "path", ""))
        sz = int(getattr(item, "size", 0) or 0)
        if p.endswith("_4d.nii.gz") and "_gt" not in p:
            pid = Path(p).name.replace("_4d.nii.gz", "")
            out[pid] = (p, sz)
    return out


def _download_one(
    label: str,
    url: str,
    dest: Path,
    exp_bytes: int,
    *,
    timeout_sec: int,
    max_retries: int,
    chunk_bytes: int,
) -> tuple[str, int, int, str]:
    assert_no_banned_source_or_gt_path(dest)
    if dest.is_file() and (exp_bytes <= 0 or dest.stat().st_size == exp_bytes):
        return label, int(dest.stat().st_size), exp_bytes, "REUSED_EXISTING"
    n_b, act = _stream_download_atomic(
        url,
        dest,
        expected_bytes=exp_bytes if exp_bytes > 0 else None,
        timeout_sec=timeout_sec,
        max_retries=max_retries,
        chunk_bytes=chunk_bytes,
    )
    return label, n_b, exp_bytes, act


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 2 — Acquire and cryptographically verify all 315 Phase 10 held-out 4D cine volumes.")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--verify-only", action="store_true", default=False)
    args = ap.parse_args()

    t0 = time.perf_counter()
    cfg = _load_phase10_config("configs/phase10_external_validation.yaml", ROOT)
    mf = pd.read_csv(ROOT / cfg["manifest"]["path"], keep_default_na=False)
    allowed_parts = list(cfg["manifest"]["allowed_heldout_partitions"])
    ho_df = mf[
        (mf["record_level"] == "INDIVIDUAL_PUBLIC_PID")
        & (mf["inclusion_status"] == "INCLUDED")
        & (mf["frozen_partition"].isin(allowed_parts))
    ].sort_values(["frozen_partition", "patient_id"]).reset_index(drop=True)
    assert len(ho_df) == 315, f"Expected 315 held-out rows, got {len(ho_df)}"

    dev_pids = set(mf[mf["frozen_partition"] == "DEV_SEEN_POOL"]["patient_id"].astype(str))
    assert not (set(ho_df["patient_id"].astype(str)) & dev_pids), "DEV/held-out PID overlap!"

    acq_cfg = cfg["data_acquisition"]
    mnms_raw_dir = ROOT / acq_cfg["mnms_raw_dir"]
    acdc_raw_dir = ROOT / acq_cfg["acdc_raw_dir"]
    mnms_raw_dir.mkdir(parents=True, exist_ok=True)
    acdc_raw_dir.mkdir(parents=True, exist_ok=True)
    for d in (mnms_raw_dir, acdc_raw_dir):
        gts = sorted(str(p) for p in d.rglob("*_gt.nii*"))
        if gts:
            raise ValueError(f"Forbidden GT files present: {gts[:5]}")

    mnms_rows = ho_df[ho_df["dataset"] == "M&Ms"].to_dict(orient="records")
    acdc_rows = ho_df[ho_df["dataset"] == "ACDC"].to_dict(orient="records")

    acq_map: dict[str, tuple[int, int, str]] = {}
    if not args.verify_only:
        print(f"[Step2] Indexing zhuyinheng/mnms ({len(mnms_rows)} pts) & zhuyinheng/acdc 4D ({len(acdc_rows)} pts)...", flush=True)
        mnms_idx = _build_mnms_remote_index(str(acq_cfg["mnms_authorized_repo"]))
        acdc_4d_idx = _build_acdc_4d_remote_index("zhuyinheng/acdc")

        jobs: list[tuple[str, str, Path, int]] = []
        # ACDC 4D first (~2.1 GiB, smaller files) then M&Ms
        for r in acdc_rows:
            pid, part = str(r["patient_id"]), str(r["frozen_partition"])
            rpath, rsz = acdc_4d_idx[pid]
            dest = acdc_raw_dir / part / pid / f"{pid}_4d.nii.gz"
            url = hf_hub_url("zhuyinheng/acdc", rpath, repo_type="dataset")
            jobs.append((pid, url, dest, rsz))
        for r in mnms_rows:
            pid, part = str(r["patient_id"]), str(r["frozen_partition"])
            rpath, rsz = mnms_idx[pid]
            dest = mnms_raw_dir / part / f"{pid}_sa.nii.gz"
            url = hf_hub_url(str(acq_cfg["mnms_authorized_repo"]), rpath, repo_type="dataset")
            jobs.append((pid, url, dest, rsz))

        done = 0
        dl_bytes = 0
        with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
            futs = {
                pool.submit(
                    _download_one, pid, url, dest, rsz,
                    timeout_sec=int(acq_cfg["timeout_sec"]),
                    max_retries=15,
                    chunk_bytes=int(acq_cfg["chunk_bytes"]),
                ): pid
                for pid, url, dest, rsz in jobs
            }
            for fut in as_completed(futs):
                pid, b_act, b_exp, act = fut.result()
                acq_map[pid] = (b_act, b_exp, act)
                done += 1
                if act == "DOWNLOADED":
                    dl_bytes += b_act
                if done % 15 == 0 or done == len(jobs):
                    print(
                        f"[Step2 DL] {done}/{len(jobs)} | last={pid} ({act}, {b_act / (1024*1024):.1f} MiB) "
                        f"| total_dl={dl_bytes / (1024**3):.2f} GiB | elapsed={time.perf_counter()-t0:.0f}s",
                        flush=True,
                    )
    else:
        for r in ho_df.to_dict(orient="records"):
            pid, part, ds = str(r["patient_id"]), str(r["frozen_partition"]), str(r["dataset"])
            p = (mnms_raw_dir / part / f"{pid}_sa.nii.gz") if ds == "M&Ms" else (acdc_raw_dir / part / pid / f"{pid}_4d.nii.gz")
            sz = p.stat().st_size
            acq_map[pid] = (int(sz), int(sz), "REUSED_EXISTING")

    _cleanup_tmp_and_verify_no_gt([mnms_raw_dir, acdc_raw_dir])

    print("[Step2] Verifying all 315 4D NIfTI volumes + cryptographic ACDC 4D vs CREATIS ED/ES parity...", flush=True)
    records: list[dict[str, Any]] = []
    acdc_4d_parity_ok = 0
    for idx, r in enumerate(ho_df.to_dict(orient="records"), start=1):
        pid, ds, part = str(r["patient_id"]), str(r["dataset"]), str(r["frozen_partition"])
        ed_i, es_i = int(r["ed_frame_index"]), int(r["es_frame_index"])
        b_act, b_exp, act = acq_map[pid]

        if ds == "M&Ms":
            fpath = mnms_raw_dir / part / f"{pid}_sa.nii.gz"
            raw_sha = compute_file_sha256(fpath)
            im = nib.load(str(fpath))
            shape = [int(x) for x in im.shape]
            if len(shape) != 4 or not (0 <= ed_i < shape[3] and 0 <= es_i < shape[3] and ed_i != es_i):
                raise ValueError(f"{pid}: invalid 4D M&Ms shape={shape}, ED={ed_i}, ES={es_i}")
            zooms = [round(float(z), 4) for z in im.header.get_zooms()[:3]]
            axcodes = "".join(nib.aff2axcodes(im.affine))
            d4 = im.get_fdata(dtype=np.float32)
            ed_3d, es_3d = d4[..., ed_i], d4[..., es_i]
            local_rel = str(fpath.relative_to(ROOT).as_posix())
            info_ok = True
            parity_ok = True
        else:
            pt_dir = acdc_raw_dir / part / pid
            info_cfg = _parse_acdc_info_cfg(pt_dir / "Info.cfg")
            if (
                str(info_cfg.get("Group", "")).strip() != str(r["official_pathology"]).strip()
                or int(info_cfg["ED"]) != ed_i
                or int(info_cfg["ES"]) != es_i
            ):
                raise ValueError(f"ACDC Info.cfg mismatch for {pid}")
            ed_p = pt_dir / f"{pid}_frame{ed_i:02d}.nii.gz"
            es_p = pt_dir / f"{pid}_frame{es_i:02d}.nii.gz"
            f4_p = pt_dir / f"{pid}_4d.nii.gz"
            im_ed, im_es, im_4d = nib.load(str(ed_p)), nib.load(str(es_p)), nib.load(str(f4_p))
            shape = [int(x) for x in im_4d.shape]
            if len(shape) != 4 or not (1 <= ed_i <= shape[3] and 1 <= es_i <= shape[3] and ed_i != es_i):
                raise ValueError(f"{pid}: invalid 4D ACDC shape={shape}, ED={ed_i}, ES={es_i}")
            ed_3d = im_ed.get_fdata(dtype=np.float32)
            es_3d = im_es.get_fdata(dtype=np.float32)
            d4 = im_4d.get_fdata(dtype=np.float32)
            ed_4d_slice = d4[..., ed_i - 1]
            es_4d_slice = d4[..., es_i - 1]
            if compute_array_sha256(ed_3d) != compute_array_sha256(ed_4d_slice):
                raise ValueError(f"ACDC 4D ED voxel mismatch vs CREATIS for {pid}!")
            if compute_array_sha256(es_3d) != compute_array_sha256(es_4d_slice):
                raise ValueError(f"ACDC 4D ES voxel mismatch vs CREATIS for {pid}!")
            z3 = np.asarray(im_ed.header.get_zooms()[:3], dtype=np.float64)
            z4 = np.asarray(im_4d.header.get_zooms()[:3], dtype=np.float64)
            if not np.allclose(z3, z4, atol=1e-4):
                raise ValueError(f"ACDC 4D zoom mismatch vs CREATIS for {pid}: {z3} vs {z4}")
            acdc_4d_parity_ok += 1
            zooms = [round(float(z), 4) for z in z4]
            axcodes = "".join(nib.aff2axcodes(im_4d.affine))
            raw_sha = compute_file_sha256(f4_p)
            local_rel = str(pt_dir.relative_to(ROOT).as_posix())
            info_ok = True
            parity_ok = True

        if not (np.isfinite(ed_3d).all() and np.isfinite(es_3d).all()):
            raise ValueError(f"{pid}: non-finite voxels")
        if float(np.std(ed_3d)) <= 1e-8 or float(np.std(es_3d)) <= 1e-8:
            raise ValueError(f"{pid}: empty/constant volume")
        h_ed = compute_array_sha256(ed_3d)
        h_es = compute_array_sha256(es_3d)
        if h_ed == h_es:
            raise ValueError(f"{pid}: identical ED and ES arrays")

        records.append({
            "patient_id": pid,
            "dataset": ds,
            "frozen_partition": part,
            "vendor_code": str(r["vendor_code"]),
            "clinical_center": str(r["clinical_center"]),
            "official_pathology": str(r["official_pathology"]),
            "frame_index_convention": str(r["frame_index_convention"]),
            "ed_frame_index": ed_i,
            "es_frame_index": es_i,
            "local_rel_path": local_rel,
            "size_bytes": int(b_act),
            "expected_remote_bytes": int(b_exp),
            "raw_file_sha256": raw_sha,
            "ed_voxel_sha256": h_ed,
            "es_voxel_sha256": h_es,
            "raw_shape": json.dumps(shape),
            "orig_axcodes": axcodes,
            "orig_zooms_mm": json.dumps(zooms),
            "ed_es_raw_mad": round(float(np.mean(np.abs(es_3d - ed_3d))), 4),
            "info_cfg_verified": bool(info_ok),
            "acdc_4d_creatis_parity_ok": bool(parity_ok),
            "untouched_pixel_slice": str(r["untouched_pixel_slice"]).lower() == "true",
            "untouched_strict_no_header_slice": str(r["untouched_strict_no_header_slice"]).lower() == "true",
            "acq_action": act,
            "status": "VERIFIED_OK",
        })
        if idx % 50 == 0 or idx == len(ho_df):
            print(f"[Step2 Verify] {idx}/{len(ho_df)} verified (ACDC 4D parity={acdc_4d_parity_ok}/150)", flush=True)

    rec_df = pd.DataFrame(records).sort_values(["frozen_partition", "patient_id"]).reset_index(drop=True)
    exposure_df = _build_historical_exposure_table(mf)
    integrity_df, dup_detail = _run_cross_partition_duplicate_audit(
        rec_df, ROOT / cfg["inputs"]["dev_features_manifest"]
    )
    out_dir = ROOT / "results/phase_10"
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_bytes(out_dir / "phase10_raw_acquisition_manifest.csv", rec_df.to_csv(index=False).encode("utf-8"))
    _atomic_write_bytes(out_dir / "historical_exposure_analysis.csv", exposure_df.to_csv(index=False).encode("utf-8"))
    _atomic_write_bytes(out_dir / "cohort_integrity_summary.csv", integrity_df.to_csv(index=False).encode("utf-8"))
    _atomic_write_bytes(out_dir / "phase10_duplicate_audit_detail.json", json.dumps(dup_detail, indent=2).encode("utf-8"))

    summary = {
        "verified_patients": len(rec_df),
        "acdc_4d_creatis_parity_ok": acdc_4d_parity_ok,
        "dev_vs_heldout_dups": len(dup_detail["dev_vs_heldout_duplicates"]),
        "cross_partition_dups": len(dup_detail["cross_partition_duplicates"]),
        "within_partition_dup_groups": dup_detail["within_partition_duplicate_groups"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
