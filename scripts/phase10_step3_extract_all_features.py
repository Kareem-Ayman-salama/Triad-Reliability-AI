"""Step 3 — Locked Multi-Representation Feature Extraction for All 315 Phase 10 Held-Out Patients.

Extracts all representations required by the 12 locked models in protocol v3.1:
1. c01_64_256 (64^3, 256 mm geometric midpoint, GAP + stage0..4) -> reuses verified EXT_ACDC_CORE C01 cache when hashes match!
2. mid160_64_160 (64^3, 160 mm geometric midpoint, GAP + SpatialStd + GMP) -> A2, A4, A6
3. motion160_64_160 (64^3, 160 mm full 4D cine motion ROI, GAP + SpatialStd + GMP) -> C04, C05b
4. c02_96_256 (96^3, 256 mm geometric midpoint, GAP + SpatialStd + GMP) -> C02_96
5. header_geom_5 + metadata -> Header_Geometry_Only, Metadata_Only_M05

Strictly CPU FP32, frozen Triad-SwinB-SimMIM encoder, mask-free, zero GT files, atomic per-patient shards,
resumable across interruptions, and zero held-out outcome evaluation.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import yaml
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.extract_dev_features import get_cpu_peak_rss_mb
from scripts.run_phase10_locked_v3_1 import resolve_frame_index
from src.data.local_dataset import assert_no_banned_source_or_gt_path
from src.data.manifest import compute_file_sha256, compute_preproc_config_sha256
from src.data.preprocessing import _reorient_and_map_zooms, compute_array_sha256, mask_free_preprocess_volume
from src.features.cache import _atomic_write_bytes, _atomic_write_json
from src.features.extractor import FrozenTriadExtractor
from src.phase9_5.representation import (
    extract_rich_spatial_features_from_extractor,
    localize_cardiac_roi_mask_free,
    resample_and_crop_at_center,
)

CACHE_ROOT = ROOT / "data" / "processed" / "phase10_v3_1_caches"
REP_NAMES = ("c01_64_256", "mid160_64_160", "motion160_64_160", "c02_96_256")
ALLOWED_PARTS = ("TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE", "OOD_NOVEL_PATH")

# Per-worker global extractor (initialized once per process)
_WORKER_EXTRACTOR: FrozenTriadExtractor | None = None
_WORKER_P7_CFG: dict[str, Any] | None = None
_WORKER_CKPT_SHA: str = ""
_WORKER_REP_CFG_HASHES: dict[str, str] = {}
_WORKER_EXISTING_ACDC_C01: dict[str, dict[str, np.ndarray]] = {}


def _compute_rep_cfg_hashes(p7_cfg: dict[str, Any]) -> dict[str, str]:
    c01_h = compute_preproc_config_sha256(p7_cfg)
    def _h(d: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "c01_64_256": c01_h,
        "mid160_64_160": _h({"target_shape": [64, 64, 64], "fov_mm": 160.0, "roi_mode": "geometric_midpoint"}),
        "motion160_64_160": _h({"target_shape": [64, 64, 64], "fov_mm": 160.0, "roi_mode": "cine_motion_energy_shared_ed_es"}),
        "c02_96_256": _h({"target_shape": [96, 96, 96], "fov_mm": 256.0, "roi_mode": "geometric_midpoint"}),
    }


def _init_worker(threads_per_worker: int) -> None:
    global _WORKER_EXTRACTOR, _WORKER_P7_CFG, _WORKER_CKPT_SHA, _WORKER_REP_CFG_HASHES, _WORKER_EXISTING_ACDC_C01
    torch.set_num_threads(max(1, int(threads_per_worker)))
    p7_cfg = yaml.safe_load((ROOT / "configs/phase7_c01_dev.yaml").read_text(encoding="utf-8"))
    _WORKER_P7_CFG = p7_cfg
    _WORKER_EXTRACTOR = FrozenTriadExtractor(p7_cfg, project_root=ROOT)
    _WORKER_CKPT_SHA = _WORKER_EXTRACTOR.checkpoint_sha256
    _WORKER_REP_CFG_HASHES = _compute_rep_cfg_hashes(p7_cfg)

    # Pre-verify reusable EXT_ACDC_CORE C01 cache if present & hash-matched
    acdc_man_p = ROOT / "data/processed/phase10_c01_caches/EXT_ACDC_CORE/ext_acdc_core_c01_manifest.json"
    acdc_npz_p = ROOT / "data/processed/phase10_c01_caches/EXT_ACDC_CORE/ext_acdc_core_c01_features.npz"
    if acdc_man_p.is_file() and acdc_npz_p.is_file():
        man = json.loads(acdc_man_p.read_text(encoding="utf-8"))
        if (
            man.get("checkpoint_sha256") == _WORKER_CKPT_SHA
            and man.get("preproc_config_sha256") == _WORKER_REP_CFG_HASHES["c01_64_256"]
            and man.get("patient_count") == 90
        ):
            with np.load(acdc_npz_p, allow_pickle=False) as arc:
                pids = arc["patient_id"].astype(str)
                keys = [k for k in arc.files if k.startswith(("ed_", "es_", "phase_diff_", "paired_"))]
                for i, pid in enumerate(pids):
                    _WORKER_EXISTING_ACDC_C01[str(pid)] = {k: np.asarray(arc[k][i], dtype=np.float32) for k in keys}


def _shard_valid(sh_npz: Path, sh_json: Path, cfg_hash: str, ckpt_sha: str) -> bool:
    if not (sh_npz.is_file() and sh_json.is_file()):
        return False
    try:
        meta = json.loads(sh_json.read_text(encoding="utf-8"))
        return meta.get("cfg_hash") == cfg_hash and meta.get("checkpoint_sha256") == ckpt_sha
    except Exception:
        return False


def _save_shard(sh_npz: Path, sh_json: Path, feats: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
    sh_npz.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    np.savez(buf, **feats)
    _atomic_write_bytes(sh_npz, buf.getvalue())
    _atomic_write_json(sh_json, meta)


def _extract_header_geom_5(shape_3d: tuple[int, int, int], zooms_3d: tuple[float, float, float]) -> dict[str, float]:
    """Exact same 5 header geometry features trained in Phase 9.7 Task 6."""
    sl_ax = int(np.argmax(zooms_3d))
    n_sl = int(shape_3d[sl_ax])
    z_sp = float(zooms_3d[sl_ax])
    slab_mm = float(n_sl * z_sp)
    inpl_ax = [i for i in range(3) if i != sl_ax]
    fov_ip = float(0.5 * (shape_3d[inpl_ax[0]] * zooms_3d[inpl_ax[0]] + shape_3d[inpl_ax[1]] * zooms_3d[inpl_ax[1]]))
    pad_frac = float(np.clip((160.0 - slab_mm) / 160.0, 0.0, 1.0))
    return {
        "n_slices": float(n_sl),
        "slice_spacing_mm": z_sp,
        "slab_thickness_mm": slab_mm,
        "inplane_fov_mm": fov_ip,
        "padding_fraction_160mm": pad_frac,
    }


def _process_one_patient(args: tuple[dict[str, Any], tuple[str, ...]]) -> dict[str, Any]:
    rec, target_reps = args
    assert _WORKER_EXTRACTOR is not None and _WORKER_P7_CFG is not None
    t0 = time.perf_counter()

    pid = str(rec["patient_id"])
    part = str(rec["frozen_partition"])
    ds = str(rec["dataset"])
    ed_raw = int(rec["ed_frame_index"])
    es_raw = int(rec["es_frame_index"])
    conv = str(rec["frame_index_convention"])

    # Determine which representations still need extraction
    needed = []
    for rep in target_reps:
        sh_dir = CACHE_ROOT / rep / part / "shards"
        if not _shard_valid(sh_dir / f"{pid}.npz", sh_dir / f"{pid}.json", _WORKER_REP_CFG_HASHES[rep], _WORKER_CKPT_SHA):
            needed.append(rep)

    geom_json = CACHE_ROOT / "header_geom" / part / "shards" / f"{pid}.json"
    need_geom = not geom_json.is_file()

    if not needed and not need_geom:
        return {"patient_id": pid, "partition": part, "action": "RESUMED_ALL", "wall_sec": 0.0, "reps_extracted": []}

    raw_p = (
        (ROOT / "data/raw/mnms_phase10_raw" / part / f"{pid}_sa.nii.gz")
        if ds == "M&Ms"
        else (ROOT / "data/raw/acdc_phase10_raw" / part / pid / f"{pid}_4d.nii.gz")
    )
    assert_no_banned_source_or_gt_path(raw_p)
    im = nib.load(str(raw_p))
    orig_zooms = tuple(float(z) for z in im.header.get_zooms()[:3])
    orig_shape_3d = tuple(int(s) for s in im.shape[:3])
    xfm = ornt_transform(io_orientation(im.affine), axcodes2ornt(("R", "A", "S")))

    if need_geom:
        g5 = _extract_header_geom_5(orig_shape_3d, orig_zooms)
        _atomic_write_json(geom_json, {"patient_id": pid, "partition": part, "dataset": ds, **g5})

    if not needed:
        return {"patient_id": pid, "partition": part, "action": "GEOM_ONLY", "wall_sec": round(time.perf_counter() - t0, 3), "reps_extracted": []}

    # Load 4D volume ONCE for all needed representations
    d4 = im.get_fdata(dtype=np.float32)
    if d4.ndim != 4:
        raise ValueError(f"{pid}: expected 4D cine volume, got {d4.shape}")
    ed_i = resolve_frame_index(ed_raw, conv, d4.shape[3])
    es_i = resolve_frame_index(es_raw, conv, d4.shape[3])
    ed_ras, ras_zooms = _reorient_and_map_zooms(d4[..., ed_i], orig_zooms, xfm)
    es_ras, _ = _reorient_and_map_zooms(d4[..., es_i], orig_zooms, xfm)
    geom_mid_mm = [float(ed_ras.shape[i]) * float(ras_zooms[i]) / 2.0 for i in range(3)]

    reps_done: list[str] = []
    roi_shift_mm = 0.0
    roi_fallback = False

    # 1. c01_64_256
    if "c01_64_256" in needed:
        sh_dir = CACHE_ROOT / "c01_64_256" / part / "shards"
        if part == "EXT_ACDC_CORE" and pid in _WORKER_EXISTING_ACDC_C01:
            feats_c01 = _WORKER_EXISTING_ACDC_C01[pid]
            src_note = "reused_verified_phase10_acdc_c01_cache"
        else:
            p_cfg = _WORKER_P7_CFG["preprocessing"]
            ed_v = mask_free_preprocess_volume(
                ed_ras,
                ras_zooms,
                target_shape=tuple(int(x) for x in p_cfg["target_shape"]),
                fov_mm=float(p_cfg["fov_mm"]),
                qmin=float(p_cfg["intensity_clip_percentiles"]["qmin"]),
                qmax=float(p_cfg["intensity_clip_percentiles"]["qmax"]),
                foreground_min_eps=float(p_cfg["foreground_min_eps"]),
                interpolation_order=int(p_cfg["interpolation_order"]),
                reject_empty_or_constant=bool(p_cfg["reject_empty_or_constant"]),
            )
            es_v = mask_free_preprocess_volume(
                es_ras,
                ras_zooms,
                target_shape=tuple(int(x) for x in p_cfg["target_shape"]),
                fov_mm=float(p_cfg["fov_mm"]),
                qmin=float(p_cfg["intensity_clip_percentiles"]["qmin"]),
                qmax=float(p_cfg["intensity_clip_percentiles"]["qmax"]),
                foreground_min_eps=float(p_cfg["foreground_min_eps"]),
                interpolation_order=int(p_cfg["interpolation_order"]),
                reject_empty_or_constant=bool(p_cfg["reject_empty_or_constant"]),
            )
            feats_c01 = _WORKER_EXTRACTOR.extract_patient_ed_es(ed_v, es_v)
            src_note = "fresh_c01_extraction"
        _save_shard(
            sh_dir / f"{pid}.npz",
            sh_dir / f"{pid}.json",
            feats_c01,
            {
                "patient_id": pid,
                "partition": part,
                "dataset": ds,
                "rep": "c01_64_256",
                "cfg_hash": _WORKER_REP_CFG_HASHES["c01_64_256"],
                "checkpoint_sha256": _WORKER_CKPT_SHA,
                "source_note": src_note,
            },
        )
        reps_done.append("c01_64_256")

    # 2. mid160_64_160
    if "mid160_64_160" in needed:
        sh_dir = CACHE_ROOT / "mid160_64_160" / part / "shards"
        ed_v = resample_and_crop_at_center(ed_ras, ras_zooms, geom_mid_mm, target_shape=(64, 64, 64), fov_mm=160.0)
        es_v = resample_and_crop_at_center(es_ras, ras_zooms, geom_mid_mm, target_shape=(64, 64, 64), fov_mm=160.0)
        feats = extract_rich_spatial_features_from_extractor(_WORKER_EXTRACTOR, ed_v, es_v)
        # Keep only keys needed (skip 6144-d octant to save disk/RAM; GAP/GMP/STD all preserved!)
        keep = {k: v for k, v in feats.items() if "octant" not in k}
        _save_shard(
            sh_dir / f"{pid}.npz",
            sh_dir / f"{pid}.json",
            keep,
            {
                "patient_id": pid,
                "partition": part,
                "dataset": ds,
                "rep": "mid160_64_160",
                "cfg_hash": _WORKER_REP_CFG_HASHES["mid160_64_160"],
                "checkpoint_sha256": _WORKER_CKPT_SHA,
            },
        )
        reps_done.append("mid160_64_160")

    # 3. motion160_64_160 (EXACT full 4D cine localization — zero ED/ES approximation!)
    if "motion160_64_160" in needed:
        sh_dir = CACHE_ROOT / "motion160_64_160" / part / "shards"
        loc = localize_cardiac_roi_mask_free(d4, ed_i, es_i, orig_zooms, xfm)
        roi_shift_mm = float(loc["shift_from_mid_mm"])
        roi_fallback = bool(loc["fallback_used"])
        ed_v = resample_and_crop_at_center(loc["ed_ras"], loc["ras_zooms"], loc["center_ras_mm"], target_shape=(64, 64, 64), fov_mm=160.0)
        es_v = resample_and_crop_at_center(loc["es_ras"], loc["ras_zooms"], loc["center_ras_mm"], target_shape=(64, 64, 64), fov_mm=160.0)
        feats = extract_rich_spatial_features_from_extractor(_WORKER_EXTRACTOR, ed_v, es_v)
        keep = {k: v for k, v in feats.items() if "octant" not in k}
        _save_shard(
            sh_dir / f"{pid}.npz",
            sh_dir / f"{pid}.json",
            keep,
            {
                "patient_id": pid,
                "partition": part,
                "dataset": ds,
                "rep": "motion160_64_160",
                "cfg_hash": _WORKER_REP_CFG_HASHES["motion160_64_160"],
                "checkpoint_sha256": _WORKER_CKPT_SHA,
                "n_temporal_frames": int(d4.shape[3]),
                "shift_from_mid_mm": roi_shift_mm,
                "fallback_used": roi_fallback,
                "fallback_reason": str(loc["fallback_reason"]),
                "center_ras_mm": [round(float(x), 2) for x in loc["center_ras_mm"]],
            },
        )
        reps_done.append("motion160_64_160")

    # 4. c02_96_256 (96^3 high-resolution)
    if "c02_96_256" in needed:
        sh_dir = CACHE_ROOT / "c02_96_256" / part / "shards"
        ed_v = resample_and_crop_at_center(ed_ras, ras_zooms, geom_mid_mm, target_shape=(96, 96, 96), fov_mm=256.0)
        es_v = resample_and_crop_at_center(es_ras, ras_zooms, geom_mid_mm, target_shape=(96, 96, 96), fov_mm=256.0)
        feats = extract_rich_spatial_features_from_extractor(_WORKER_EXTRACTOR, ed_v, es_v)
        keep = {k: v for k, v in feats.items() if "octant" not in k}
        _save_shard(
            sh_dir / f"{pid}.npz",
            sh_dir / f"{pid}.json",
            keep,
            {
                "patient_id": pid,
                "partition": part,
                "dataset": ds,
                "rep": "c02_96_256",
                "cfg_hash": _WORKER_REP_CFG_HASHES["c02_96_256"],
                "checkpoint_sha256": _WORKER_CKPT_SHA,
            },
        )
        reps_done.append("c02_96_256")

    del d4, ed_ras, es_ras
    gc.collect()
    return {
        "patient_id": pid,
        "partition": part,
        "action": "EXTRACTED",
        "wall_sec": round(time.perf_counter() - t0, 2),
        "reps_extracted": reps_done,
        "roi_shift_mm": roi_shift_mm,
        "roi_fallback": roi_fallback,
    }


def _merge_partition_rep(part: str, rep: str, sub_df: pd.DataFrame, cfg_hash: str, ckpt_sha: str) -> dict[str, Any]:
    pids = sub_df["patient_id"].astype(str).tolist()
    sh_dir = CACHE_ROOT / rep / part / "shards"
    sample = np.load(sh_dir / f"{pids[0]}.npz", allow_pickle=False)
    feat_keys = list(sample.files)
    sample.close()

    stacked: dict[str, np.ndarray] = {
        "patient_id": np.asarray(pids),
        "dataset": sub_df["dataset"].astype(str).to_numpy(),
        "frozen_partition": sub_df["frozen_partition"].astype(str).to_numpy(),
        "vendor_code": sub_df["vendor_code"].astype(str).to_numpy(),
        "clinical_center": sub_df["clinical_center"].astype(str).to_numpy(),
        "official_pathology": sub_df["official_pathology"].astype(str).to_numpy(),
    }
    lists: dict[str, list[np.ndarray]] = {k: [] for k in feat_keys}
    roi_shifts = []
    roi_fallbacks = 0
    for pid in pids:
        with np.load(sh_dir / f"{pid}.npz", allow_pickle=False) as d:
            for k in feat_keys:
                arr = np.asarray(d[k], dtype=np.float32)
                if not np.isfinite(arr).all():
                    raise RuntimeError(f"Non-finite value in {rep}/{part}/{pid}/{k}")
                lists[k].append(arr)
        if rep == "motion160_64_160":
            m = json.loads((sh_dir / f"{pid}.json").read_text(encoding="utf-8"))
            roi_shifts.append(float(m.get("shift_from_mid_mm", 0.0)))
            roi_fallbacks += int(bool(m.get("fallback_used", False)))
    for k in feat_keys:
        stacked[k] = np.ascontiguousarray(np.stack(lists[k], axis=0), dtype=np.float32)

    out_npz = CACHE_ROOT / rep / part / f"{part.lower()}_{rep}_features.npz"
    buf = io.BytesIO()
    np.savez(buf, **stacked)
    _atomic_write_bytes(out_npz, buf.getvalue())
    npz_sha = compute_file_sha256(out_npz)

    # Reload verification
    with np.load(out_npz, allow_pickle=False) as rel:
        max_diff = float(np.max(np.abs(rel["paired_4464"] - stacked["paired_4464"])))
        nan_cnt = sum(int(np.isnan(rel[k]).sum() + np.isinf(rel[k]).sum()) for k in feat_keys)
    if max_diff > 0.0 or nan_cnt > 0:
        raise RuntimeError(f"Reload check failed for {out_npz}: diff={max_diff}, nan={nan_cnt}")

    meta = {
        "partition": part,
        "representation": rep,
        "patient_count": len(pids),
        "cfg_hash": cfg_hash,
        "checkpoint_sha256": ckpt_sha,
        "npz_path": str(out_npz.relative_to(ROOT).as_posix()),
        "npz_bytes": int(out_npz.stat().st_size),
        "npz_sha256": npz_sha,
        "reload_max_abs_diff": max_diff,
        "nan_or_inf_count": nan_cnt,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    if rep == "motion160_64_160":
        meta["roi_mean_shift_mm"] = round(float(np.mean(roi_shifts)), 2)
        meta["roi_max_shift_mm"] = round(float(np.max(roi_shifts)), 2)
        meta["roi_fallback_count"] = int(roi_fallbacks)
    _atomic_write_json(CACHE_ROOT / rep / part / f"{part.lower()}_{rep}_manifest.json", meta)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 3 — Locked multi-representation feature extraction for all 315 held-out patients.")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads-per-worker", type=int, default=2)
    ap.add_argument("--reps", nargs="*", default=list(REP_NAMES))
    ap.add_argument("--partitions", nargs="*", default=list(ALLOWED_PARTS))
    args = ap.parse_args()

    t0 = time.perf_counter()
    p7_cfg = yaml.safe_load((ROOT / "configs/phase7_c01_dev.yaml").read_text(encoding="utf-8"))
    rep_hashes = _compute_rep_cfg_hashes(p7_cfg)
    ckpt_sha = compute_file_sha256(ROOT / "checkpoints/Triad-SwinB-SimMIM.pth")
    if ckpt_sha != "d4dd7fcb510b886ac15094ea129cefad5718476935617db158b144f0b6d21922":
        raise ValueError("Backbone checkpoint SHA-256 mismatch!")

    mf = pd.read_csv(ROOT / "FINAL_COHORT_MANIFEST.csv", keep_default_na=False)
    ho = mf[
        (mf["record_level"] == "INDIVIDUAL_PUBLIC_PID")
        & (mf["inclusion_status"] == "INCLUDED")
        & (mf["frozen_partition"].isin(args.partitions))
    ].sort_values(["frozen_partition", "patient_id"]).reset_index(drop=True)

    target_reps = tuple(args.reps)
    print(f"[Step3] Target: {len(ho)} patients | reps={target_reps} | workers={args.workers} x {args.threads_per_worker} threads", flush=True)

    tasks = [(rec, target_reps) for rec in ho.to_dict(orient="records")]
    done = 0
    extracted_n = 0
    resumed_n = 0
    if int(args.workers) <= 1:
        _init_worker(int(args.threads_per_worker))
        for t in tasks:
            res = _process_one_patient(t)
            done += 1
            if res["action"] == "RESUMED_ALL":
                resumed_n += 1
            else:
                extracted_n += 1
            if done % 10 == 0 or done == len(tasks):
                print(
                    f"[Step3] {done}/{len(tasks)} | ext={extracted_n} res={resumed_n} "
                    f"| last={res['patient_id']}({res['partition']}, {res['wall_sec']}s) "
                    f"| rss={get_cpu_peak_rss_mb():.0f}MB | elapsed={time.perf_counter()-t0:.0f}s",
                    flush=True,
                )
    else:
        with ProcessPoolExecutor(
            max_workers=int(args.workers),
            initializer=_init_worker,
            initargs=(int(args.threads_per_worker),),
        ) as pool:
            futs = [pool.submit(_process_one_patient, t) for t in tasks]
            for fut in as_completed(futs):
                res = fut.result()
                done += 1
                if res["action"] == "RESUMED_ALL":
                    resumed_n += 1
                else:
                    extracted_n += 1
                if done % 10 == 0 or done == len(tasks):
                    print(
                        f"[Step3] {done}/{len(tasks)} | ext={extracted_n} res={resumed_n} "
                        f"| last={res['patient_id']}({res['partition']}, {res['wall_sec']}s) "
                        f"| elapsed={time.perf_counter()-t0:.0f}s",
                        flush=True,
                    )

    # Merge header_geom CSV across all held-out partitions
    geom_rows = []
    for part in args.partitions:
        sub = ho[ho["frozen_partition"] == part].sort_values("patient_id").reset_index(drop=True)
        for pid in sub["patient_id"].astype(str):
            g = json.loads((CACHE_ROOT / "header_geom" / part / "shards" / f"{pid}.json").read_text(encoding="utf-8"))
            geom_rows.append(g)
    geom_df = pd.DataFrame(geom_rows).sort_values(["partition", "patient_id"]).reset_index(drop=True)
    geom_csv = CACHE_ROOT / "header_geom" / "phase10_heldout_header_geometry.csv"
    geom_csv.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_bytes(geom_csv, geom_df.to_csv(index=False).encode("utf-8"))

    # Merge each (partition, rep) into verified NPZ
    merge_rows = []
    for part in args.partitions:
        sub = ho[ho["frozen_partition"] == part].sort_values("patient_id").reset_index(drop=True)
        for rep in target_reps:
            m = _merge_partition_rep(part, rep, sub, rep_hashes[rep], ckpt_sha)
            merge_rows.append(m)
            print(f"[Step3 Merge] {part:18s} | {rep:16s} | n={m['patient_count']} | {m['npz_bytes']/1e6:.2f} MB | sha={m['npz_sha256'][:12]}", flush=True)

    summary = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "total_patients": len(ho),
        "extracted_patients": extracted_n,
        "resumed_patients": resumed_n,
        "wall_sec": round(time.perf_counter() - t0, 2),
        "peak_rss_mb_coordinator": get_cpu_peak_rss_mb(),
        "merged_archives": merge_rows,
        "header_geom_csv": str(geom_csv.relative_to(ROOT).as_posix()),
    }
    _atomic_write_json(ROOT / "results/phase_10/phase10_v3_1_feature_extraction_summary.json", summary)
    print(f"[Step3] COMPLETE in {summary['wall_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
