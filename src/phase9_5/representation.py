"""Stage C — Mask-free automatic cardiac ROI localization (C04), 96^3 (C02), and spatial pooling (C05)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform
from scipy.ndimage import gaussian_filter, zoom

from src.data.local_dataset import assert_no_banned_source_or_gt_path
from src.data.manifest import compute_file_sha256
from src.data.preprocessing import InvalidVolumeError, _reorient_and_map_zooms, compute_array_sha256
from src.features.cache import STAGE_DIMS, _atomic_write_bytes, _atomic_write_json
from src.features.extractor import FrozenTriadExtractor


def localize_cardiac_roi_mask_free(
    data4d: np.ndarray,
    ed_idx: int,
    es_idx: int,
    orig_zooms: tuple[float, float, float],
    xfm: np.ndarray,
    *,
    sigma_mm: float = 12.0,
    max_shift_mm: float = 75.0,
) -> dict[str, Any]:
    """Deterministic mask-free cardiac center localization from 4D cine temporal motion + ED/ES contraction."""
    if data4d.ndim != 4 or data4d.shape[3] < 2:
        raise InvalidVolumeError(f"4D cine volume required for motion ROI, got {data4d.shape}")

    ed_3d = data4d[..., int(ed_idx)]
    es_3d = data4d[..., int(es_idx)]
    cine_std = np.std(data4d, axis=3, dtype=np.float32)
    ed_es_diff = np.abs(es_3d - ed_3d).astype(np.float32)

    p99_std = float(np.percentile(cine_std[np.isfinite(cine_std)], 99.0)) if np.isfinite(cine_std).any() else 0.0
    p99_diff = float(np.percentile(ed_es_diff[np.isfinite(ed_es_diff)], 99.0)) if np.isfinite(ed_es_diff).any() else 0.0

    ed_ras, ras_zooms = _reorient_and_map_zooms(ed_3d, orig_zooms, xfm)
    es_ras, _ = _reorient_and_map_zooms(es_3d, orig_zooms, xfm)
    shape_ras = ed_ras.shape
    geom_mid_vox = np.array(shape_ras, dtype=np.float64) / 2.0
    geom_mid_mm = geom_mid_vox * np.array(ras_zooms, dtype=np.float64)

    if p99_std <= 1e-6 and p99_diff <= 1e-6:
        return {
            "ed_ras": ed_ras,
            "es_ras": es_ras,
            "ras_zooms": ras_zooms,
            "center_ras_vox": geom_mid_vox.tolist(),
            "center_ras_mm": geom_mid_mm.tolist(),
            "geom_mid_mm": geom_mid_mm.tolist(),
            "shift_from_mid_mm": 0.0,
            "fallback_used": True,
            "fallback_reason": "degenerate_zero_motion",
            "motion_map_ras": np.zeros(shape_ras, dtype=np.float32),
        }

    std_norm = np.clip(cine_std / max(p99_std, 1e-6), 0.0, 2.0)
    diff_norm = np.clip(ed_es_diff / max(p99_diff, 1e-6), 0.0, 2.0)
    motion_raw = (0.6 * std_norm + 0.4 * diff_norm).astype(np.float32)
    motion_ras, _ = _reorient_and_map_zooms(motion_raw, orig_zooms, xfm)

    # Physical Gaussian smoothing
    sigmas_vox = [max(0.5, float(sigma_mm) / max(float(z), 0.5)) for z in ras_zooms]
    smooth_m = gaussian_filter(motion_ras, sigma=sigmas_vox).astype(np.float32)

    # Gentle central anatomical prior (suppresses peripheral chest-wall breathing edges)
    extent_mm = np.array(shape_ras, dtype=np.float64) * np.array(ras_zooms, dtype=np.float64)
    grids = np.meshgrid(
        *[np.arange(s, dtype=np.float64) * z for s, z in zip(shape_ras, ras_zooms)],
        indexing="ij",
    )
    # Use wider prior along the shortest physical axis (short-axis stack through-plane)
    short_ax = int(np.argmin(extent_mm))
    prior_sigmas = [0.40 * extent_mm[i] if i == short_ax else 0.28 * extent_mm[i] for i in range(3)]
    sq_dist = sum(((grids[i] - geom_mid_mm[i]) / max(prior_sigmas[i], 10.0)) ** 2 for i in range(3))
    prior = np.exp(-0.5 * sq_dist).astype(np.float32)
    weighted = smooth_m * prior

    thr = float(np.percentile(weighted, 95.0))
    mask_top = weighted >= thr
    if int(mask_top.sum()) < 5 or float(weighted[mask_top].sum()) <= 1e-8:
        return {
            "ed_ras": ed_ras,
            "es_ras": es_ras,
            "ras_zooms": ras_zooms,
            "center_ras_vox": geom_mid_vox.tolist(),
            "center_ras_mm": geom_mid_mm.tolist(),
            "geom_mid_mm": geom_mid_mm.tolist(),
            "shift_from_mid_mm": 0.0,
            "fallback_used": True,
            "fallback_reason": "empty_top_motion_mask",
            "motion_map_ras": weighted,
        }

    w_vals = weighted[mask_top].astype(np.float64)
    w_sum = float(w_vals.sum())
    c_mm = np.array([float(np.sum(grids[i][mask_top] * w_vals) / w_sum) for i in range(3)], dtype=np.float64)
    # Keep through-plane (short-axis) center near stack midpoint to retain full base-to-apex slices
    c_mm[short_ax] = 0.7 * geom_mid_mm[short_ax] + 0.3 * c_mm[short_ax]
    shift_mm = float(np.linalg.norm(c_mm - geom_mid_mm))

    fallback = False
    reason = ""
    if shift_mm > float(max_shift_mm):
        c_mm = geom_mid_mm.copy()
        shift_mm = 0.0
        fallback = True
        reason = f"shift_exceeded_{max_shift_mm}mm"

    c_vox = c_mm / np.array(ras_zooms, dtype=np.float64)
    return {
        "ed_ras": ed_ras,
        "es_ras": es_ras,
        "ras_zooms": ras_zooms,
        "center_ras_vox": c_vox.tolist(),
        "center_ras_mm": c_mm.tolist(),
        "geom_mid_mm": geom_mid_mm.tolist(),
        "shift_from_mid_mm": round(shift_mm, 3),
        "fallback_used": fallback,
        "fallback_reason": reason,
        "motion_map_ras": weighted,
    }


def resample_and_crop_at_center(
    vol_ras: np.ndarray,
    ras_zooms: tuple[float, float, float],
    center_ras_mm: list[float] | np.ndarray,
    *,
    target_shape: tuple[int, int, int] = (64, 64, 64),
    fov_mm: float = 160.0,
    qmin: float = 0.5,
    qmax: float = 99.5,
    foreground_min_eps: float = 1e-6,
    interpolation_order: int = 1,
) -> np.ndarray:
    """Isotropically resample RAS volume onto fov_mm/target_shape spacing and crop/pad around center_ras_mm."""
    finite_raw = vol_ras[np.isfinite(vol_ras)]
    if finite_raw.size == 0 or float(finite_raw.max() - finite_raw.min()) <= 1e-8:
        raise InvalidVolumeError("Volume is empty or constant before resampling.")

    fill_val = float(np.min(finite_raw))
    clean = np.nan_to_num(vol_ras, nan=fill_val, posinf=float(np.max(finite_raw)), neginf=fill_val)
    target_spacing = tuple(float(fov_mm) / float(t) for t in target_shape)
    scale = [float(z) / ts for z, ts in zip(ras_zooms, target_spacing)]
    v_phys = zoom(clean, scale, order=int(interpolation_order)).astype(np.float32)

    # Map physical center_ras_mm into resampled voxel grid
    c_phys_vox = [float(center_ras_mm[i]) / target_spacing[i] for i in range(3)]
    out = np.zeros(target_shape, dtype=np.float32)
    src_slices, dst_slices = [], []
    for i, (s, t) in enumerate(zip(v_phys.shape, target_shape)):
        c = int(round(c_phys_vox[i]))
        if s >= t:
            start = max(0, min(s - t, c - t // 2))
            src_slices.append(slice(start, start + t))
            dst_slices.append(slice(0, t))
        else:
            # Place available slab centered inside target box
            start_dst = max(0, min(t - s, (t // 2) - c))
            src_slices.append(slice(0, s))
            dst_slices.append(slice(start_dst, start_dst + s))
    out[tuple(dst_slices)] = v_phys[tuple(src_slices)]

    fg = out[np.isfinite(out) & (out > out.min() + float(foreground_min_eps))]
    if fg.size < 10:
        fg = out[np.isfinite(out)]
    lo, hi = float(np.percentile(fg, qmin)), float(np.percentile(fg, qmax))
    if hi <= lo + 1e-8:
        raise InvalidVolumeError(f"Degenerate intensity range lo={lo}, hi={hi}")
    scaled = np.clip((out - lo) / (hi - lo + 1e-6), 0.0, 1.0).astype(np.float32)
    if not np.isfinite(scaled).all():
        raise InvalidVolumeError("Non-finite values after ROI preprocessing.")
    return scaled


def audit_roi_cardiac_coverage_with_gt(
    gt_nii_path: Path,
    ed_idx: int,
    es_idx: int,
    center_ras_mm: list[float],
    *,
    fov_mm: float = 160.0,
    target_shape: tuple[int, int, int] = (64, 64, 64),
) -> dict[str, float]:
    """Independent post-hoc audit ONLY: measure LV/MYO/RV mask coverage inside the mask-free ROI box."""
    im = nib.load(str(gt_nii_path))
    orig_zooms = tuple(float(z) for z in im.header.get_zooms()[:3])
    xfm = ornt_transform(io_orientation(im.affine), axcodes2ornt(("R", "A", "S")))
    gt4d = np.asarray(im.dataobj)
    ed_gt = np.asarray(gt4d[..., int(ed_idx)], dtype=np.float32)
    es_gt = np.asarray(gt4d[..., int(es_idx)], dtype=np.float32)
    ed_gt_ras, ras_zooms = _reorient_and_map_zooms(ed_gt, orig_zooms, xfm)
    es_gt_ras, _ = _reorient_and_map_zooms(es_gt, orig_zooms, xfm)

    target_spacing = tuple(float(fov_mm) / float(t) for t in target_shape)
    scale = [float(z) / ts for z, ts in zip(ras_zooms, target_spacing)]

    cov_res: dict[str, float] = {}
    for phase_name, gt_ras in (("ed", ed_gt_ras), ("es", es_gt_ras)):
        g_phys = zoom((gt_ras > 0.5).astype(np.float32), scale, order=0)
        tot = float((g_phys > 0.5).sum())
        if tot <= 0:
            cov_res[f"{phase_name}_heart_coverage"] = float("nan")
            continue
        c_phys_vox = [float(center_ras_mm[i]) / target_spacing[i] for i in range(3)]
        src_slices = []
        for i, (s, t) in enumerate(zip(g_phys.shape, target_shape)):
            c = int(round(c_phys_vox[i]))
            if s >= t:
                start = max(0, min(s - t, c - t // 2))
                src_slices.append(slice(start, start + t))
            else:
                src_slices.append(slice(0, s))
        inside = float((g_phys[tuple(src_slices)] > 0.5).sum())
        cov_res[f"{phase_name}_heart_coverage"] = round(inside / tot, 6)
    cov_res["min_phase_coverage"] = float(np.nanmin([cov_res["ed_heart_coverage"], cov_res["es_heart_coverage"]]))
    return cov_res


def extract_rich_spatial_features_from_extractor(
    extractor: FrozenTriadExtractor,
    ed_vol: np.ndarray,
    es_vol: np.ndarray,
) -> dict[str, np.ndarray]:
    """Extract standard GAP (1488/4464) AND spatially rich GMP + SpatialStd + Stage-4 2x2x2 Octant features in one pass."""

    def _single(vol: np.ndarray) -> dict[str, np.ndarray]:
        arr = np.asarray(vol, dtype=np.float32)
        x = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0).unsqueeze(0)
        extractor.model.eval()
        with torch.no_grad():
            hidden = extractor.model.backbone.swinViT(x)
            gap_parts, gmp_parts, std_parts = [], [], []
            out_d: dict[str, np.ndarray] = {}
            for idx, (enc, dim) in enumerate(zip(hidden, STAGE_DIMS)):
                # enc shape: (1, C, D, H, W)
                gap = F.adaptive_avg_pool3d(enc, (1, 1, 1)).view(-1).cpu().numpy().astype(np.float32)
                gmp = F.adaptive_max_pool3d(enc, (1, 1, 1)).view(-1).cpu().numpy().astype(np.float32)
                flat = enc.view(1, dim, -1)
                sp_std = flat.std(dim=2, unbiased=False).view(-1).cpu().numpy().astype(np.float32)
                out_d[f"stage_{idx}"] = np.ascontiguousarray(gap)
                out_d[f"gmp_{idx}"] = np.ascontiguousarray(gmp)
                out_d[f"std_{idx}"] = np.ascontiguousarray(sp_std)
                gap_parts.append(gap)
                gmp_parts.append(gmp)
                std_parts.append(sp_std)

            # Coarse 2x2x2 anatomical octants on Stage 3 (384-d) & Stage 4 (768-d) -> spatially resolved summary
            oct_s4 = F.adaptive_avg_pool3d(hidden[4], (2, 2, 2)).view(-1).cpu().numpy().astype(np.float32)  # 6144-d
            oct_s3 = F.adaptive_avg_pool3d(hidden[3], (2, 2, 2)).view(-1).cpu().numpy().astype(np.float32)  # 3072-d
            out_d["concat_1488"] = np.ascontiguousarray(np.concatenate(gap_parts, axis=0), dtype=np.float32)
            out_d["gmp_1488"] = np.ascontiguousarray(np.concatenate(gmp_parts, axis=0), dtype=np.float32)
            out_d["std_1488"] = np.ascontiguousarray(np.concatenate(std_parts, axis=0), dtype=np.float32)
            out_d["gap_gmp_std_4464"] = np.ascontiguousarray(
                np.concatenate([out_d["concat_1488"], out_d["gmp_1488"], out_d["std_1488"]], axis=0),
                dtype=np.float32,
            )
            out_d["octant_s4_6144"] = np.ascontiguousarray(oct_s4, dtype=np.float32)
            out_d["octant_s3_3072"] = np.ascontiguousarray(oct_s3, dtype=np.float32)
        return out_d

    ed_o = _single(ed_vol)
    es_o = _single(es_vol)
    feats: dict[str, np.ndarray] = {}
    for i in range(5):
        feats[f"ed_stage_{i}"] = ed_o[f"stage_{i}"]
        feats[f"es_stage_{i}"] = es_o[f"stage_{i}"]
    feats["ed_concat_1488"] = ed_o["concat_1488"]
    feats["es_concat_1488"] = es_o["concat_1488"]
    feats["phase_diff_1488"] = np.ascontiguousarray(es_o["concat_1488"] - ed_o["concat_1488"], dtype=np.float32)
    feats["paired_4464"] = np.ascontiguousarray(
        np.concatenate([feats["ed_concat_1488"], feats["es_concat_1488"], feats["phase_diff_1488"]], axis=0),
        dtype=np.float32,
    )
    # C05 spatially informative representations:
    # 1. GAP + GMP + SpatialStd per phase + diff -> compact spatial distribution summary (4464*3 = 13392 -> or per-phase 4464)
    feats["ed_gmp_1488"] = ed_o["gmp_1488"]
    feats["es_gmp_1488"] = es_o["gmp_1488"]
    feats["gmp_diff_1488"] = np.ascontiguousarray(es_o["gmp_1488"] - ed_o["gmp_1488"], dtype=np.float32)
    feats["ed_std_1488"] = ed_o["std_1488"]
    feats["es_std_1488"] = es_o["std_1488"]
    feats["std_diff_1488"] = np.ascontiguousarray(es_o["std_1488"] - ed_o["std_1488"], dtype=np.float32)
    feats["ed_octant_s4_6144"] = ed_o["octant_s4_6144"]
    feats["es_octant_s4_6144"] = es_o["octant_s4_6144"]
    feats["octant_s4_diff_6144"] = np.ascontiguousarray(es_o["octant_s4_6144"] - ed_o["octant_s4_6144"], dtype=np.float32)
    for k, v in feats.items():
        if not np.isfinite(v).all():
            raise RuntimeError(f"Non-finite spatial feature in {k}")
    return feats


def extract_c04_c05_dev_cache(
    manifest_df: pd.DataFrame,
    phase7_config: dict[str, Any],
    *,
    raw_dev_dir: Path,
    cache_dir: Path,
    project_root: Path,
    target_shape: tuple[int, int, int] = (64, 64, 64),
    fov_mm: float = 160.0,
    roi_mode: str = "cine_motion_energy_shared_ed_es",
    limit: int | None = None,
    resume: bool = True,
) -> tuple[Path, pd.DataFrame, dict[str, Any]]:
    """Resumable DEV_SEEN_POOL extraction for C04 (160mm cardiac ROI) + C05 (spatial pooling) or C02 (96^3)."""
    t0 = time.perf_counter()
    dev_df = (
        manifest_df[
            (manifest_df["record_level"] == "INDIVIDUAL_PUBLIC_PID")
            & (manifest_df["inclusion_status"] == "INCLUDED")
            & (manifest_df["frozen_partition"] == "DEV_SEEN_POOL")
        ]
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    if limit is not None:
        dev_df = dev_df.iloc[: int(limit)].copy().reset_index(drop=True)

    shards_dir = cache_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{roi_mode}_{target_shape[0]}_{int(fov_mm)}mm"
    merged_npz = cache_dir / f"dev_{tag}_features.npz"
    merged_json = cache_dir / f"dev_{tag}_manifest.json"

    extractor = FrozenTriadExtractor(phase7_config, project_root=project_root)
    ckpt_sha = extractor.checkpoint_sha256
    cfg_hash = hashlib.sha256(
        json.dumps({"target_shape": list(target_shape), "fov_mm": fov_mm, "roi_mode": roi_mode}, sort_keys=True).encode("utf-8")
    ).hexdigest()

    roi_rows: list[dict[str, Any]] = []
    valid_pids: list[str] = []
    newly_ext, resumed_cnt = 0, 0

    for idx, rec in enumerate(dev_df.to_dict(orient="records"), start=1):
        pid = str(rec["patient_id"])
        ed_i = int(rec["ed_frame_index"])
        es_i = int(rec["es_frame_index"])
        raw_p = raw_dev_dir / f"{pid}_sa.nii.gz"
        assert_no_banned_source_or_gt_path(raw_p)

        sh_npz = shards_dir / f"{pid}.npz"
        sh_json = shards_dir / f"{pid}.json"
        if resume and sh_npz.is_file() and sh_json.is_file():
            try:
                meta = json.loads(sh_json.read_text(encoding="utf-8"))
                if meta.get("cfg_hash") == cfg_hash and meta.get("checkpoint_sha256") == ckpt_sha:
                    resumed_cnt += 1
                    valid_pids.append(pid)
                    roi_rows.append(meta["roi_meta"])
                    continue
            except Exception:
                pass

        t_p0 = time.perf_counter()
        im = nib.load(str(raw_p))
        orig_zooms = tuple(float(z) for z in im.header.get_zooms()[:3])
        xfm = ornt_transform(io_orientation(im.affine), axcodes2ornt(("R", "A", "S")))
        data4d = im.get_fdata(dtype=np.float32)

        if roi_mode == "cine_motion_energy_shared_ed_es":
            loc = localize_cardiac_roi_mask_free(data4d, ed_i, es_i, orig_zooms, xfm)
            ed_ras, es_ras, ras_zooms = loc["ed_ras"], loc["es_ras"], loc["ras_zooms"]
            center_mm = loc["center_ras_mm"]
            shift_mm = loc["shift_from_mid_mm"]
            fallback = loc["fallback_used"]
            fb_reason = loc["fallback_reason"]
        elif roi_mode == "geometric_midpoint":
            ed_ras, ras_zooms = _reorient_and_map_zooms(data4d[..., ed_i], orig_zooms, xfm)
            es_ras, _ = _reorient_and_map_zooms(data4d[..., es_i], orig_zooms, xfm)
            center_mm = [float(ed_ras.shape[i]) * float(ras_zooms[i]) / 2.0 for i in range(3)]
            shift_mm = 0.0
            fallback = False
            fb_reason = ""
        else:
            raise ValueError(f"Unknown roi_mode: {roi_mode}")

        ed_vol = resample_and_crop_at_center(ed_ras, ras_zooms, center_mm, target_shape=target_shape, fov_mm=fov_mm)
        es_vol = resample_and_crop_at_center(es_ras, ras_zooms, center_mm, target_shape=target_shape, fov_mm=fov_mm)
        preproc_sec = time.perf_counter() - t_p0

        t_e0 = time.perf_counter()
        feats = extract_rich_spatial_features_from_extractor(extractor, ed_vol, es_vol)
        extract_sec = time.perf_counter() - t_e0

        buf = io.BytesIO()
        np.savez(buf, **feats)
        _atomic_write_bytes(sh_npz, buf.getvalue())
        roi_meta = {
            "patient_id": pid,
            "clinical_center": str(rec["clinical_center"]),
            "vendor_code": str(rec["vendor_code"]),
            "official_pathology": str(rec["official_pathology"]),
            "ed_frame_index": ed_i,
            "es_frame_index": es_i,
            "orig_zooms_mm": json.dumps([round(z, 4) for z in orig_zooms]),
            "ras_zooms_mm": json.dumps([round(z, 4) for z in ras_zooms]),
            "center_ras_mm": json.dumps([round(c, 2) for c in center_mm]),
            "shift_from_mid_mm": float(shift_mm),
            "fallback_used": bool(fallback),
            "fallback_reason": fb_reason,
            "preproc_sec": round(preproc_sec, 4),
            "extract_sec": round(extract_sec, 4),
        }
        _atomic_write_json(
            sh_json,
            {
                "patient_id": pid,
                "cfg_hash": cfg_hash,
                "checkpoint_sha256": ckpt_sha,
                "roi_meta": roi_meta,
            },
        )
        newly_ext += 1
        valid_pids.append(pid)
        roi_rows.append(roi_meta)

        if idx % 15 == 0 or idx == len(dev_df):
            print(
                f"[StageC:{tag}] {idx}/{len(dev_df)} | new={newly_ext} res={resumed_cnt} "
                f"| last_ext={extract_sec:.2f}s shift={shift_mm:.1f}mm fb={fallback}",
                flush=True,
            )

    freeze_rep = extractor.verify_frozen_invariance()

    # Merge all shards atomically
    sample_npz = np.load(shards_dir / f"{valid_pids[0]}.npz", allow_pickle=False)
    feat_keys = list(sample_npz.files)
    sample_npz.close()

    stacked: dict[str, np.ndarray] = {
        "patient_id": np.asarray(valid_pids),
        "cv_fold_4_dev": dev_df["cv_fold_4_dev"].astype(np.int64).to_numpy(),
        "official_pathology": dev_df["official_pathology"].astype(str).to_numpy(),
        "clinical_center": dev_df["clinical_center"].astype(str).to_numpy(),
        "vendor_code": dev_df["vendor_code"].astype(str).to_numpy(),
    }
    lists: dict[str, list[np.ndarray]] = {k: [] for k in feat_keys}
    for pid in valid_pids:
        with np.load(shards_dir / f"{pid}.npz", allow_pickle=False) as d:
            for k in feat_keys:
                lists[k].append(np.asarray(d[k], dtype=np.float32))
    for k in feat_keys:
        stacked[k] = np.ascontiguousarray(np.stack(lists[k], axis=0), dtype=np.float32)

    buf = io.BytesIO()
    np.savez(buf, **stacked)
    _atomic_write_bytes(merged_npz, buf.getvalue())
    npz_sha = compute_file_sha256(merged_npz)

    wall_sec = round(time.perf_counter() - t0, 2)
    meta_out = {
        "tag": tag,
        "cfg_hash": cfg_hash,
        "checkpoint_sha256": ckpt_sha,
        "patient_count": len(valid_pids),
        "target_shape": list(target_shape),
        "fov_mm": float(fov_mm),
        "roi_mode": roi_mode,
        "npz_path": str(merged_npz),
        "npz_sha256": npz_sha,
        "npz_bytes": int(merged_npz.stat().st_size),
        "newly_extracted": newly_ext,
        "resumed": resumed_cnt,
        "wall_sec": wall_sec,
        "encoder_frozen_ok": bool(freeze_rep["trainable_parameters"] == 0 and freeze_rep["changed_tensors"] == 0),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_json(merged_json, meta_out)
    return merged_npz, pd.DataFrame(roi_rows), meta_out
