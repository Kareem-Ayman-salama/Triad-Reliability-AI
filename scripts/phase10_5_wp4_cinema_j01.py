"""Phase 10.5 WP4 — Pre-Registered Domain-Specific Cardiac FM Comparator (J01: Frozen CineMA).

EPISTEMIC STATUS: J01_DOMAIN_SPECIFIC_CARDIAC_FM_REFERENCE
- Official checkpoint: mathpluscode/CineMA pretrained/cinema.safetensors (MIT License,
  pretrained on 74,916 UK Biobank CMR studies, 0% M&Ms / ACDC overlap).
- Strictly MASK-FREE preprocessing (ZERO GT segmentation masks):
  * Native SAX (X, Y, Z) with through-plane slice axis last.
  * Resampled to CineMA's native spacing (1.0, 1.0, 10.0) mm and cropped/padded to (192, 192, 16)
    around either:
      - motion192: our exact mask-free 4D cine temporal motion-energy cardiac center
      - static192: the static geometric volume midpoint
  * Intensity clipped to [0.95, 99.5] percentiles and rescaled to [0.0, 1.0] float32.
- Frozen ConvViT encoder (89,490,112 params, 0 trainable) run independently on ED and ES frames.
- Downstream probe: IDENTICAL 4-fold DEV_SEEN_POOL nested L2 LogisticRegression (C in [1e-4..10])
  + DEV inner-CV R01 temperature scaling. ZERO held-out tuning.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import zoom as ndi_zoom
from scipy.optimize import minimize
from scipy.stats import binomtest, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.extract_dev_features import get_cpu_peak_rss_mb
from scripts.phase10_5_wp2_feature_ood import run_wp2_for_representations
from scripts.phase10_5_wp3_limited_labels import run_wp3_for_representations
from src.data.local_dataset import assert_no_banned_source_or_gt_path
from src.data.manifest import compute_file_sha256
from src.evaluation.calibration import _softmax_np, holm_bonferroni_adjust
from src.evaluation.metrics import compute_classification_and_calibration_metrics
from src.evaluation.selective_prediction import compute_aurc_and_eaurc
from src.features.cache import _atomic_write_bytes, _atomic_write_json
from src.phase9_5.reliability import compute_predictive_entropy
from src.phase9_5.representation import localize_cardiac_roi_mask_free

CINEMA_CKPT = PROJECT_ROOT / "checkpoints" / "cinema_pretrained.safetensors"
EXPECTED_CINEMA_SHA256 = "a841b7e9300d60ea8feb73e3a7d8c60ddedc1d1d49ec1049ebfcfa337c5d5590"
CACHE_ROOT = PROJECT_ROOT / "data" / "processed" / "phase10_5_cinema_cache"
PRED_ROOT = PROJECT_ROOT / "data" / "processed" / "phase10_5_private"
CKPT_OUT = PROJECT_ROOT / "checkpoints" / "phase_10_5"
OUT_DIR = PROJECT_ROOT / "results" / "phase_10_5" / "wp4_cinema_j01"
P10_PRED_ROOT = PROJECT_ROOT / "data" / "processed" / "phase10_v3_1_predictions"

LABEL_MAP = {"NOR": 0, "DCM": 1, "HCM": 2}
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
CINEMA_SPACING = (1.0, 1.0, 10.0)
CINEMA_SIZE = (192, 192, 16)

_WORKER_MODEL = None


def _load_frozen_cinema_sax(threads: int = 2) -> torch.nn.Module:
    torch.set_num_threads(int(threads))
    if "omegaconf" not in sys.modules:
        oc = types.ModuleType("omegaconf")
        oc.DictConfig = dict
        oc.OmegaConf = object
        sys.modules["omegaconf"] = oc
    cinema_repo = str((PROJECT_ROOT / "third_party" / "CineMA").resolve())
    if cinema_repo not in sys.path:
        sys.path.insert(0, cinema_repo)

    from cinema.convvit import ConvViT, load_pretrain_weights
    from cinema.vit import get_vit_config

    vc = get_vit_config("base")
    model = ConvViT(
        image_size_dict={"sax": CINEMA_SIZE},
        in_chans_dict={"sax": 1},
        n_frames=1,
        out_chans=3,
        enc_patch_size_dict={"sax": (4, 4, 1)},
        enc_scale_factor_dict={"sax": (2, 2, 1)},
        enc_conv_chans=[64, 128],
        enc_conv_n_blocks=2,
        enc_embed_dim=vc["enc_embed_dim"],
        enc_depth=vc["enc_depth"],
        enc_n_heads=vc["enc_n_heads"],
        head_layer=None,
    )
    model = load_pretrain_weights(model=model, views=["sax"], ckpt_path=CINEMA_CKPT, freeze=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def _init_worker(threads: int) -> None:
    global _WORKER_MODEL
    _WORKER_MODEL = _load_frozen_cinema_sax(threads=threads)


def resolve_raw_4d_path(row: pd.Series) -> Path:
    pid = str(row["patient_id"])
    part = str(row["frozen_partition"])
    ds = str(row["dataset"])
    if part == "DEV_SEEN_POOL":
        p = PROJECT_ROOT / "data" / "raw" / "mnms_dev_raw" / f"{pid}_sa.nii.gz"
    elif ds == "M&Ms":
        p = PROJECT_ROOT / "data" / "raw" / "mnms_phase10_raw" / part / f"{pid}_sa.nii.gz"
    elif ds == "ACDC":
        p = PROJECT_ROOT / "data" / "raw" / "acdc_phase10_raw" / part / pid / f"{pid}_4d.nii.gz"
    else:
        raise ValueError(f"Unsupported dataset/partition: {ds}/{part}")
    assert_no_banned_source_or_gt_path(p)
    if not p.is_file():
        raise FileNotFoundError(f"Missing raw 4D file: {p}")
    return p


def resolve_frame_idx(raw_idx: int, convention: str, n_frames: int) -> int:
    conv = str(convention).strip().lower()
    idx = int(raw_idx) - 1 if ("1-based" in conv or "1_based" in conv or conv == "1") else int(raw_idx)
    if not (0 <= idx < int(n_frames)):
        raise IndexError(f"Frame index {raw_idx} ({convention}) -> {idx} out of [0, {n_frames})")
    return idx


def _resample_crop_cinema_3d(
    vol_xyz: np.ndarray,
    zooms_xyz: tuple[float, float, float],
    center_mm_xyz: tuple[float, float, float],
) -> np.ndarray:
    """Resample native (X,Y,Z) volume to (1,1,10) mm, crop/pad to (192,192,16) around center_mm, clip [0.95,99.5] -> [0,1]."""
    factors = [float(z) / float(ts) for z, ts in zip(zooms_xyz, CINEMA_SPACING)]
    res = ndi_zoom(vol_xyz.astype(np.float32), zoom=factors, order=1, mode="nearest")
    # Center in resampled voxel coordinates
    c_vox = [float(cm) / float(ts) for cm, ts in zip(center_mm_xyz, CINEMA_SPACING)]
    out = np.zeros(CINEMA_SIZE, dtype=np.float32)

    src_slices = []
    dst_slices = []
    for ax in range(3):
        t_len = CINEMA_SIZE[ax]
        s_len = res.shape[ax]
        c = int(round(c_vox[ax]))
        s0 = c - t_len // 2
        s1 = s0 + t_len
        d0 = max(0, -s0)
        s0_cl = max(0, s0)
        s1_cl = min(s_len, s1)
        d1 = d0 + max(0, s1_cl - s0_cl)
        src_slices.append(slice(s0_cl, s1_cl))
        dst_slices.append(slice(d0, d1))
    out[dst_slices[0], dst_slices[1], dst_slices[2]] = res[src_slices[0], src_slices[1], src_slices[2]]

    # CineMA clip_and_normalise_intensity_3d: [0.95, 99.5] percentile clip -> [0, 1]
    lo = float(np.percentile(out, 0.95))
    hi = float(np.percentile(out, 99.5))
    out = np.clip(out, lo, hi)
    denom = hi - lo
    if denom > 1e-8:
        out = (out - lo) / denom
    else:
        out = np.zeros_like(out, dtype=np.float32)
    return out.astype(np.float32)


def _extract_one_patient(task: dict[str, Any]) -> dict[str, Any]:
    global _WORKER_MODEL
    pid = task["patient_id"]
    part = task["frozen_partition"]
    raw_path = Path(task["raw_path"])
    variants: list[str] = task["variants"]
    ed_raw = int(task["ed_frame_index"])
    es_raw = int(task["es_frame_index"])
    conv = str(task["frame_index_convention"])
    cfg_hashes: dict[str, str] = task["cfg_hashes"]

    # Check if all requested variants already have verified shards
    needed = []
    for v in variants:
        s_npz = CACHE_ROOT / v / part / "shards" / f"{pid}.npz"
        s_json = CACHE_ROOT / v / part / "shards" / f"{pid}.json"
        if s_npz.is_file() and s_json.is_file():
            try:
                meta = json.loads(s_json.read_text(encoding="utf-8"))
                if (
                    meta.get("checkpoint_sha256") == EXPECTED_CINEMA_SHA256
                    and meta.get("cfg_hash") == cfg_hashes[v]
                ):
                    continue
            except Exception:
                pass
        needed.append(v)

    if not needed:
        return {"patient_id": pid, "partition": part, "action": "RESUMED", "sec": 0.0}

    t0 = time.perf_counter()
    img = nib.load(str(raw_path))
    data4d = np.asarray(img.get_fdata(dtype=np.float32))
    zooms_raw = tuple(float(z) for z in img.header.get_zooms()[:3])
    # Ensure through-plane slice axis (largest spacing) is axis 2 (matching CineMA SAX (X,Y,Z))
    slice_ax = int(np.argmax(zooms_raw))
    if slice_ax != 2:
        order = [i for i in range(3) if i != slice_ax] + [slice_ax]
        data4d = np.transpose(data4d, (*order, 3))
        zooms_xyz = tuple(zooms_raw[i] for i in order)
    else:
        zooms_xyz = zooms_raw

    ed_idx = resolve_frame_idx(ed_raw, conv, data4d.shape[3])
    es_idx = resolve_frame_idx(es_raw, conv, data4d.shape[3])
    ed_3d = data4d[..., ed_idx]
    es_3d = data4d[..., es_idx]

    geom_mid_mm = tuple(float(s) * float(z) / 2.0 for s, z in zip(ed_3d.shape, zooms_xyz))
    motion_meta = None
    if "motion192" in needed:
        ident_xfm = np.array([[0, 1], [1, 1], [2, 1]], dtype=np.float64)
        motion_meta = localize_cardiac_roi_mask_free(
            data4d=data4d,
            ed_idx=ed_idx,
            es_idx=es_idx,
            orig_zooms=zooms_xyz,
            xfm=ident_xfm,
        )

    for v in needed:
        center_mm = tuple(motion_meta["center_ras_mm"]) if v == "motion192" else geom_mid_mm
        ed_crop = _resample_crop_cinema_3d(ed_3d, zooms_xyz, center_mm)
        es_crop = _resample_crop_cinema_3d(es_3d, zooms_xyz, center_mm)

        with torch.no_grad():
            x_ed = torch.from_numpy(ed_crop[None, None, ...])
            x_es = torch.from_numpy(es_crop[None, None, ...])
            o_ed = _WORKER_MODEL.feature_forward({"sax": x_ed}, mask_dict=None)
            o_es = _WORKER_MODEL.feature_forward({"sax": x_es}, mask_dict=None)

            ed_cls = o_ed["cls"][0, 0].cpu().numpy().astype(np.float32)  # (768,)
            es_cls = o_es["cls"][0, 0].cpu().numpy().astype(np.float32)
            ed_gap = o_ed["sax"][0].mean(dim=0).cpu().numpy().astype(np.float32)  # (768,)
            es_gap = o_es["sax"][0].mean(dim=0).cpu().numpy().astype(np.float32)
            ed_std = o_ed["sax"][0].std(dim=0, unbiased=False).cpu().numpy().astype(np.float32)  # (768,)
            es_std = o_es["sax"][0].std(dim=0, unbiased=False).cpu().numpy().astype(np.float32)

        arrays = {
            "ed_cls": ed_cls,
            "es_cls": es_cls,
            "cls_diff": (es_cls - ed_cls).astype(np.float32),
            "ed_gap": ed_gap,
            "es_gap": es_gap,
            "gap_diff": (es_gap - ed_gap).astype(np.float32),
            "ed_std": ed_std,
            "es_std": es_std,
            "std_diff": (es_std - ed_std).astype(np.float32),
        }
        for k, arr in arrays.items():
            if not np.isfinite(arr).all():
                raise ValueError(f"Non-finite CineMA feature {k} for {pid} ({v})")

        s_dir = CACHE_ROOT / v / part / "shards"
        s_dir.mkdir(parents=True, exist_ok=True)
        import io
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        _atomic_write_bytes(s_dir / f"{pid}.npz", buf.getvalue())
        meta_out = {
            "patient_id": pid,
            "partition": part,
            "variant": v,
            "cfg_hash": cfg_hashes[v],
            "checkpoint_sha256": EXPECTED_CINEMA_SHA256,
            "ed_idx_0based": int(ed_idx),
            "es_idx_0based": int(es_idx),
            "zooms_xyz_mm": [round(float(z), 4) for z in zooms_xyz],
            "center_mm": [round(float(c), 3) for c in center_mm],
            "shift_from_mid_mm": float(motion_meta["shift_from_mid_mm"]) if (v == "motion192" and motion_meta) else 0.0,
            "fallback_used": bool(motion_meta["fallback_used"]) if (v == "motion192" and motion_meta) else False,
        }
        _atomic_write_json(s_dir / f"{pid}.json", meta_out)

    del data4d, ed_3d, es_3d
    gc.collect()
    return {"patient_id": pid, "partition": part, "action": "EXTRACTED", "sec": round(time.perf_counter() - t0, 2)}


def merge_variant_caches(manifest_df: pd.DataFrame, variant: str, cfg_hash: str) -> dict[str, Path]:
    """Merge atomic per-patient CineMA shards into partition NPZ archives and verify reload parity."""
    merged_paths: dict[str, Path] = {}
    for part in ["DEV_SEEN_POOL", "TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE", "OOD_NOVEL_PATH"]:
        sub = manifest_df[manifest_df["frozen_partition"] == part].sort_values("patient_id").reset_index(drop=True)
        pids = sub["patient_id"].astype(str).tolist()
        s_dir = CACHE_ROOT / variant / part / "shards"
        keys = ["ed_cls", "es_cls", "cls_diff", "ed_gap", "es_gap", "gap_diff", "ed_std", "es_std", "std_diff"]
        stacked = {k: [] for k in keys}
        for pid in pids:
            z = np.load(s_dir / f"{pid}.npz")
            for k in keys:
                stacked[k].append(z[k])
        out_dict = {k: np.stack(v, axis=0).astype(np.float32) for k, v in stacked.items()}
        out_dict["patient_id"] = np.array(pids, dtype=object)
        out_dict["paired_gap"] = np.concatenate([out_dict["ed_gap"], out_dict["es_gap"], out_dict["gap_diff"]], axis=1)
        out_dict["paired_cls_gap"] = np.concatenate(
            [
                out_dict["ed_cls"], out_dict["es_cls"], out_dict["cls_diff"],
                out_dict["ed_gap"], out_dict["es_gap"], out_dict["gap_diff"],
            ],
            axis=1,
        )
        out_dict["paired_gap_std"] = np.concatenate(
            [
                out_dict["ed_gap"], out_dict["es_gap"], out_dict["gap_diff"],
                out_dict["ed_std"], out_dict["es_std"], out_dict["std_diff"],
            ],
            axis=1,
        )
        out_dict["paired_all_cls_gap_std"] = np.concatenate(
            [
                out_dict["ed_cls"], out_dict["es_cls"], out_dict["cls_diff"],
                out_dict["ed_gap"], out_dict["es_gap"], out_dict["gap_diff"],
                out_dict["ed_std"], out_dict["es_std"], out_dict["std_diff"],
            ],
            axis=1,
        )
        npz_path = CACHE_ROOT / variant / part / f"{part.lower()}_cinema_{variant}_features.npz"
        import io
        buf = io.BytesIO()
        np.savez_compressed(buf, **out_dict)
        _atomic_write_bytes(npz_path, buf.getvalue())

        # Reload & numerical integrity verification
        zr = np.load(npz_path, allow_pickle=True)
        max_diff = float(np.max(np.abs(zr["paired_gap_std"] - out_dict["paired_gap_std"])))
        nan_cnt = int(np.sum(~np.isfinite(zr["paired_all_cls_gap_std"])))
        assert max_diff == 0.0 and nan_cnt == 0, f"Integrity failure in {npz_path}"
        _atomic_write_json(
            CACHE_ROOT / variant / part / f"{part.lower()}_cinema_{variant}_manifest.json",
            {
                "partition": part,
                "variant": variant,
                "patient_count": len(pids),
                "cfg_hash": cfg_hash,
                "checkpoint_sha256": EXPECTED_CINEMA_SHA256,
                "npz_sha256": compute_file_sha256(npz_path),
                "reload_max_abs_diff": max_diff,
                "nan_or_inf_count": nan_cnt,
            },
        )
        merged_paths[part] = npz_path
    return merged_paths


def fit_temperature_nll(logits: np.ndarray, y_true: np.ndarray) -> float:
    def _loss(log_t: np.ndarray) -> float:
        t = float(np.exp(np.clip(log_t[0], -3.0, 3.0)))
        p = _softmax_np(logits / t)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y_true)), y_true], 1e-12, 1.0))))

    res = minimize(_loss, x0=np.array([0.0]), method="L-BFGS-B", bounds=[(-2.5, 2.5)])
    return float(np.exp(np.clip(res.x[0], -2.5, 2.5)))


def stratified_bootstrap_ci(y_true: np.ndarray, probs: np.ndarray, n_resamples: int = 10000, seed: int = 42) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    y_pred = np.argmax(probs, axis=1)
    idx_by_c = [np.where(y_true == c)[0] for c in range(3)]
    n_c = [len(ix) for ix in idx_by_c]
    baccs = np.empty(n_resamples, dtype=np.float64)
    nlls = np.empty(n_resamples, dtype=np.float64)
    pt_nll = -np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0))

    chunk = 1000
    for s in range(0, n_resamples, chunk):
        m = min(chunk, n_resamples - s)
        recalls = []
        nll_sum = np.zeros(m, dtype=np.float64)
        for c in range(3):
            if n_c[c] == 0:
                continue
            samp = idx_by_c[c][rng.integers(0, n_c[c], size=(m, n_c[c]))]
            recalls.append((y_pred[samp] == c).mean(axis=1))
            nll_sum += pt_nll[samp].sum(axis=1)
        baccs[s : s + m] = np.mean(recalls, axis=0)
        nlls[s : s + m] = nll_sum / len(y_true)

    return {
        "bacc_ci_low": round(float(np.percentile(baccs, 2.5)), 4),
        "bacc_ci_high": round(float(np.percentile(baccs, 97.5)), 4),
        "nll_ci_low": round(float(np.percentile(nlls, 2.5)), 4),
        "nll_ci_high": round(float(np.percentile(nlls, 97.5)), 4),
    }


def train_and_evaluate_cinema_probes(
    manifest_df: pd.DataFrame,
    variant_merged: dict[str, dict[str, Path]],
) -> None:
    """Train identical 4-fold DEV nested L2 LogReg + R01 calibration and evaluate on locked cohorts."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_OUT.mkdir(parents=True, exist_ok=True)
    PRED_ROOT.mkdir(parents=True, exist_ok=True)

    m_idx = manifest_df.set_index("patient_id")
    dev_sub = m_idx[m_idx["frozen_partition"] == "DEV_SEEN_POOL"]

    # Pool keys to evaluate cleanly for each CineMA crop variant
    pool_specs = [
        ("GAP", "paired_gap"),
        ("CLS_GAP", "paired_cls_gap"),
        ("GAP_STD", "paired_gap_std"),
    ]

    cls_rows = []
    ood_rows = []
    all_cinema_preds: dict[str, dict[str, pd.DataFrame]] = {
        p: {} for p in ["TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE", "OOD_NOVEL_PATH"]
    }
    bundle_manifest = {}

    for variant, part_paths in variant_merged.items():
        z_dev = np.load(part_paths["DEV_SEEN_POOL"], allow_pickle=True)
        dev_pids = [str(p) for p in z_dev["patient_id"].tolist()]
        y_dev = np.array([LABEL_MAP[str(dev_sub.loc[p, "official_pathology"])] for p in dev_pids], dtype=int)
        folds = np.array([int(dev_sub.loc[p, "cv_fold_4_dev"]) for p in dev_pids], dtype=int)

        for pool_label, npz_key in pool_specs:
            model_id = f"CineMA_{variant}_{pool_label}__FrozenCV_L2_LogReg"
            X_dev = np.asarray(z_dev[npz_key], dtype=np.float64)

            fold_bundles = []
            dev_oof_raw = np.zeros((len(y_dev), 3), dtype=np.float64)
            dev_oof_cal = np.zeros((len(y_dev), 3), dtype=np.float64)
            chosen_cs = []
            chosen_ts = []

            for f in sorted(np.unique(folds)):
                tr = folds != f
                va = folds == f
                X_tr, y_tr = X_dev[tr], y_dev[tr]
                skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42 + int(f))
                splits = list(skf.split(X_tr, y_tr))

                best_c, best_bacc, best_lg = C_GRID[0], -1.0, None
                for c_val in C_GRID:
                    in_lg = np.zeros((len(y_tr), 3), dtype=np.float64)
                    for itr, iva in splits:
                        sc = StandardScaler().fit(X_tr[itr])
                        clf = LogisticRegression(
                            C=c_val, class_weight="balanced", max_iter=1000, solver="lbfgs", random_state=42 + int(f)
                        )
                        clf.fit(sc.transform(X_tr[itr]), y_tr[itr])
                        in_lg[iva] = clf.decision_function(sc.transform(X_tr[iva]))
                    bacc = float(balanced_accuracy_score(y_tr, np.argmax(in_lg, axis=1)))
                    if bacc > best_bacc + 1e-12:
                        best_bacc, best_c, best_lg = bacc, c_val, in_lg

                t_star = fit_temperature_nll(best_lg, y_tr)
                sc_full = StandardScaler().fit(X_tr)
                clf_full = LogisticRegression(
                    C=best_c, class_weight="balanced", max_iter=1000, solver="lbfgs", random_state=42 + int(f)
                )
                clf_full.fit(sc_full.transform(X_tr), y_tr)
                fold_bundles.append(
                    {"fold": int(f), "scaler": sc_full, "classifier": clf_full, "best_c": best_c, "temperature_r01": t_star}
                )
                chosen_cs.append(best_c)
                chosen_ts.append(t_star)

                lg_va = clf_full.decision_function(sc_full.transform(X_dev[va]))
                dev_oof_raw[va] = _softmax_np(lg_va)
                dev_oof_cal[va] = _softmax_np(lg_va / t_star)

            # Save locked .joblib bundle
            bpath = CKPT_OUT / f"{model_id}.joblib"
            joblib.dump(
                {
                    "model_id": model_id,
                    "variant": variant,
                    "npz_key": npz_key,
                    "feature_dim": int(X_dev.shape[1]),
                    "checkpoint_sha256": EXPECTED_CINEMA_SHA256,
                    "fold_bundles": fold_bundles,
                },
                bpath,
            )
            bundle_manifest[model_id] = {
                "path": str(bpath.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "sha256": compute_file_sha256(bpath),
                "feature_dim": int(X_dev.shape[1]),
                "chosen_cs": chosen_cs,
                "mean_r01_temp": round(float(np.mean(chosen_ts)), 4),
            }

            # Evaluate DEV OOF (uncalibrated and R01-calibrated)
            for stage, probs in [("uncalibrated", dev_oof_raw), ("r01_calibrated", dev_oof_cal)]:
                met = compute_classification_and_calibration_metrics(y_dev, probs)
                ci = stratified_bootstrap_ci(y_dev, probs, n_resamples=10000, seed=42)
                aurc = compute_aurc_and_eaurc(y_dev, probs)
                cls_rows.append(
                    {
                        "model_id": model_id,
                        "variant": variant,
                        "pool": pool_label,
                        "feature_dim": int(X_dev.shape[1]),
                        "partition": "DEV_SEEN_POOL_OOF",
                        "calibration_stage": stage,
                        "n_patients": int(len(y_dev)),
                        "balanced_accuracy": round(float(met["balanced_accuracy"]), 4),
                        "bacc_ci_low": ci["bacc_ci_low"],
                        "bacc_ci_high": ci["bacc_ci_high"],
                        "macro_f1": round(float(met["macro_f1"]), 4),
                        "macro_auroc": round(float(met["macro_auroc"]), 4),
                        "nll": round(float(met["nll"]), 4),
                        "brier": round(float(met["brier_score"]), 4),
                        "ece": round(float(met["ece"]), 4),
                        "aurc": round(float(aurc["aurc"]), 4),
                        "mean_r01_temp": round(float(np.mean(chosen_ts)), 4),
                    }
                )

            # Locked inference on all 4 held-out partitions
            part_probs_cal: dict[str, np.ndarray] = {}
            part_pids_map: dict[str, list[str]] = {}
            for part in ["TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE", "OOD_NOVEL_PATH"]:
                ze = np.load(part_paths[part], allow_pickle=True)
                epids = [str(p) for p in ze["patient_id"].tolist()]
                Xe = np.asarray(ze[npz_key], dtype=np.float64)
                part_pids_map[part] = epids

                raw_list, cal_list, lg_list = [], [], []
                for fb in fold_bundles:
                    xs = fb["scaler"].transform(Xe)
                    lg = fb["classifier"].decision_function(xs)
                    raw_list.append(_softmax_np(lg))
                    sc_lg = lg / float(fb["temperature_r01"])
                    lg_list.append(sc_lg)
                    cal_list.append(_softmax_np(sc_lg))
                p_raw = np.mean(raw_list, axis=0)
                p_cal = np.mean(cal_list, axis=0)
                lg_cal = np.mean(lg_list, axis=0)
                part_probs_cal[part] = p_cal

                pred_df = pd.DataFrame(
                    {
                        "patient_id": epids,
                        "partition": part,
                        "model_id": model_id,
                        "prob_uncal_NOR": p_raw[:, 0],
                        "prob_uncal_DCM": p_raw[:, 1],
                        "prob_uncal_HCM": p_raw[:, 2],
                        "prob_cal_NOR": p_cal[:, 0],
                        "prob_cal_DCM": p_cal[:, 1],
                        "prob_cal_HCM": p_cal[:, 2],
                        "logit_cal_NOR": lg_cal[:, 0],
                        "logit_cal_DCM": lg_cal[:, 1],
                        "logit_cal_HCM": lg_cal[:, 2],
                    }
                )
                all_cinema_preds[part][model_id] = pred_df

                if part != "OOD_NOVEL_PATH":
                    ye = np.array([LABEL_MAP[str(m_idx.loc[p, "official_pathology"])] for p in epids], dtype=int)
                    for stage, probs in [("uncalibrated", p_raw), ("r01_calibrated", p_cal)]:
                        met = compute_classification_and_calibration_metrics(ye, probs)
                        ci = stratified_bootstrap_ci(ye, probs, n_resamples=10000, seed=42)
                        aurc = compute_aurc_and_eaurc(ye, probs)
                        cls_rows.append(
                            {
                                "model_id": model_id,
                                "variant": variant,
                                "pool": pool_label,
                                "feature_dim": int(X_dev.shape[1]),
                                "partition": part,
                                "calibration_stage": stage,
                                "n_patients": int(len(ye)),
                                "balanced_accuracy": round(float(met["balanced_accuracy"]), 4),
                                "bacc_ci_low": ci["bacc_ci_low"],
                                "bacc_ci_high": ci["bacc_ci_high"],
                                "macro_f1": round(float(met["macro_f1"]), 4),
                                "macro_auroc": round(float(met["macro_auroc"]), 4),
                                "nll": round(float(met["nll"]), 4),
                                "brier": round(float(met["brier_score"]), 4),
                                "ece": round(float(met["ece"]), 4),
                                "aurc": round(float(aurc["aurc"]), 4),
                                "mean_r01_temp": round(float(np.mean(chosen_ts)), 4),
                            }
                        )

            # Softmax OOD (MSP & Entropy) for CineMA
            ood_pids = part_pids_map["OOD_NOVEL_PATH"]
            ood_ds = np.array([str(m_idx.loc[p, "dataset"]) for p in ood_pids])
            for id_part, ood_name, omask in [
                ("TEST_SEEN", "OOD_MNMS_62", ood_ds == "M&Ms"),
                ("EXT_ACDC_CORE", "OOD_ACDC_60", ood_ds == "ACDC"),
                ("TEST_SEEN", "OOD_ALL_122", np.ones(len(ood_pids), dtype=bool)),
            ]:
                p_id = part_probs_cal[id_part]
                p_ood = part_probs_cal["OOD_NOVEL_PATH"][omask]
                for score_name, fn in [
                    ("1_minus_MSP", lambda p: 1.0 - np.max(p, axis=1)),
                    ("Entropy", lambda p: compute_predictive_entropy(p)),
                ]:
                    s_id, s_ood = fn(p_id), fn(p_ood)
                    y_o = np.concatenate([np.zeros(len(s_id), dtype=int), np.ones(len(s_ood), dtype=int)])
                    sc = np.concatenate([s_id, s_ood])
                    thr = float(np.quantile(s_ood, 0.05))
                    ood_rows.append(
                        {
                            "model_id": model_id,
                            "score_method": score_name,
                            "id_cohort": id_part,
                            "ood_cohort": ood_name,
                            "auroc": round(float(roc_auc_score(y_o, sc)), 4),
                            "fpr95": round(float(np.mean(s_id >= thr)), 4),
                        }
                    )

    # Save private CineMA predictions atomically
    for part, mdict in all_cinema_preds.items():
        if mdict:
            pd.concat(list(mdict.values()), ignore_index=True).to_csv(
                PRED_ROOT / f"{part.lower()}_cinema_j01_predictions_private.csv", index=False
            )

    # Paired statistical comparisons: CineMA vs Triad C05b & C04, and CineMA Motion vs Static
    paired_rows = []
    comparisons = [
        ("CineMA_motion192_GAP_STD__FrozenCV_L2_LogReg", "C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg", "CineMA_Motion_vs_Triad_C05b"),
        ("CineMA_motion192_GAP_STD__FrozenCV_L2_LogReg", "C04_ROI_STD_4464__FrozenCV_L2_LogReg", "CineMA_Motion_vs_Triad_C04"),
        ("CineMA_motion192_CLS_GAP__FrozenCV_L2_LogReg", "C05b_ROI_GAP_STD_8928__FrozenCV_L2_LogReg", "CineMA_Motion_CLSGAP_vs_Triad_C05b"),
    ]
    if "static192" in variant_merged:
        comparisons += [
            ("CineMA_motion192_GAP_STD__FrozenCV_L2_LogReg", "CineMA_static192_GAP_STD__FrozenCV_L2_LogReg", "CineMA_Motion_vs_CineMA_Static"),
            ("CineMA_static192_GAP_STD__FrozenCV_L2_LogReg", "A6_160mm_Mid_GAP_STD_8928__FrozenCV_L2_LogReg", "CineMA_Static_vs_Triad_A6"),
        ]

    for part in ["TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE"]:
        p10_df = pd.read_csv(P10_PRED_ROOT / f"{part.lower()}_locked_predictions.csv")
        cin_df = pd.concat(list(all_cinema_preds[part].values()), ignore_index=True)
        both_df = pd.concat([p10_df, cin_df], ignore_index=True)

        for mA, mB, label in comparisons:
            dA = both_df[both_df["model_id"] == mA].set_index("patient_id")
            dB = both_df[both_df["model_id"] == mB].set_index("patient_id")
            if dA.empty or dB.empty:
                continue
            common = sorted(dA.index.intersection(dB.index))
            y_true = np.array([LABEL_MAP[str(m_idx.loc[p, "official_pathology"])] for p in common], dtype=int)
            pA = dA.loc[common, ["prob_cal_NOR", "prob_cal_DCM", "prob_cal_HCM"]].to_numpy(dtype=float)
            pB = dB.loc[common, ["prob_cal_NOR", "prob_cal_DCM", "prob_cal_HCM"]].to_numpy(dtype=float)
            cA = np.argmax(pA, axis=1) == y_true
            cB = np.argmax(pB, axis=1) == y_true
            baccA = float(balanced_accuracy_score(y_true, np.argmax(pA, axis=1)))
            baccB = float(balanced_accuracy_score(y_true, np.argmax(pB, axis=1)))
            nllA = -np.log(np.clip(pA[np.arange(len(y_true)), y_true], 1e-12, 1.0))
            nllB = -np.log(np.clip(pB[np.arange(len(y_true)), y_true], 1e-12, 1.0))
            aurocA = float(roc_auc_score(y_true, pA, multi_class="ovr", average="macro"))
            aurocB = float(roc_auc_score(y_true, pB, multi_class="ovr", average="macro"))

            n10 = int((cA & (~cB)).sum())
            n01 = int(((~cA) & cB).sum())
            p_mcn = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
            diff_nll = nllA - nllB
            p_wil = float(wilcoxon(diff_nll).pvalue) if np.any(np.abs(diff_nll) > 1e-12) else 1.0

            # Paired stratified bootstrap delta BAcc
            rng = np.random.default_rng(42)
            idx_c = [np.where(y_true == c)[0] for c in range(3)]
            predA, predB = np.argmax(pA, axis=1), np.argmax(pB, axis=1)
            db = np.empty(10000, dtype=np.float64)
            for s in range(0, 10000, 1000):
                m = 1000
                rA, rB = [], []
                for c in range(3):
                    samp = idx_c[c][rng.integers(0, len(idx_c[c]), size=(m, len(idx_c[c])))]
                    rA.append((predA[samp] == c).mean(axis=1))
                    rB.append((predB[samp] == c).mean(axis=1))
                db[s : s + m] = np.mean(rA, axis=0) - np.mean(rB, axis=0)

            paired_rows.append(
                {
                    "partition": part,
                    "comparison": label,
                    "model_A": mA,
                    "model_B": mB,
                    "n_patients": len(common),
                    "bacc_A": round(baccA, 4),
                    "bacc_B": round(baccB, 4),
                    "delta_bacc_A_minus_B": round(baccA - baccB, 4),
                    "delta_bacc_ci_low": round(float(np.percentile(db, 2.5)), 4),
                    "delta_bacc_ci_high": round(float(np.percentile(db, 97.5)), 4),
                    "auroc_A": round(aurocA, 4),
                    "auroc_B": round(aurocB, 4),
                    "delta_auroc": round(aurocA - aurocB, 4),
                    "delta_nll_A_minus_B": round(float(np.mean(diff_nll)), 4),
                    "mcnemar_A_only": n10,
                    "mcnemar_B_only": n01,
                    "mcnemar_p_raw": round(p_mcn, 6),
                    "wilcoxon_nll_p_raw": round(p_wil, 6),
                }
            )

    df_cls = pd.DataFrame(cls_rows)
    df_ood = pd.DataFrame(ood_rows)
    df_pair = pd.DataFrame(paired_rows)
    if not df_pair.empty:
        df_pair["mcnemar_p_holm"] = [round(float(x), 6) for x in holm_bonferroni_adjust(df_pair["mcnemar_p_raw"].tolist())]
        df_pair["wilcoxon_nll_p_holm"] = [round(float(x), 6) for x in holm_bonferroni_adjust(df_pair["wilcoxon_nll_p_raw"].tolist())]

    df_cls.to_csv(OUT_DIR / "cinema_j01_classification_results.csv", index=False)
    df_ood.to_csv(OUT_DIR / "cinema_j01_softmax_ood_results.csv", index=False)
    df_pair.to_csv(OUT_DIR / "cinema_vs_triad_paired_stats.csv", index=False)
    _atomic_write_json(OUT_DIR / "cinema_j01_bundles_manifest.json", bundle_manifest)

    # Also run WP2 Feature-Space OOD & WP3 E04 Limited-Label Curve on CineMA caches!
    cin_rep_specs = []
    for variant, part_paths in variant_merged.items():
        cin_rep_specs.append(
            {
                "name": f"CineMA_{variant}_GAP_STD",
                "mode": "cinema_gap_std",
                "dev_npz": part_paths["DEV_SEEN_POOL"],
                "heldout_npz": {k: part_paths[k] for k in ["TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE", "OOD_NOVEL_PATH"]},
            }
        )
    run_wp2_for_representations(cin_rep_specs, out_suffix="_cinema")
    run_wp3_for_representations(cin_rep_specs, out_suffix="_cinema")

    print("\n=== WP4 CineMA J01 LOCKED CLASSIFICATION (R01 CALIBRATED) ===")
    cal_df = df_cls[df_cls["calibration_stage"] == "r01_calibrated"]
    print(
        cal_df[["model_id", "partition", "balanced_accuracy", "bacc_ci_low", "bacc_ci_high", "macro_f1", "macro_auroc", "nll", "ece"]].to_string(
            index=False
        )
    )
    print("\n=== PAIRED STATS: CineMA vs Triad ===")
    print(
        df_pair[
            ["partition", "comparison", "bacc_A", "bacc_B", "delta_bacc_A_minus_B", "auroc_A", "auroc_B", "mcnemar_p_raw", "wilcoxon_nll_p_raw"]
        ].to_string(index=False)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=["motion192", "static192"], choices=["motion192", "static192"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads-per-worker", type=int, default=4)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    # Verify CineMA checkpoint SHA-256
    live_sha = compute_file_sha256(CINEMA_CKPT)
    assert live_sha == EXPECTED_CINEMA_SHA256, f"CineMA SHA mismatch: {live_sha}"

    manifest_df = pd.read_csv(PROJECT_ROOT / "FINAL_COHORT_MANIFEST.csv")
    elig = manifest_df[
        manifest_df["frozen_partition"].isin(
            ["DEV_SEEN_POOL", "TEST_SEEN", "TEST_UNSEEN_VENDOR", "EXT_ACDC_CORE", "OOD_NOVEL_PATH"]
        )
    ].copy()
    assert len(elig) == 470

    cfg_hashes = {}
    for v in args.variants:
        cfg_str = json.dumps(
            {
                "backbone": "mathpluscode/CineMA_pretrained_sax_convvit",
                "checkpoint_sha256": EXPECTED_CINEMA_SHA256,
                "variant": v,
                "spacing_mm": list(CINEMA_SPACING),
                "patch_size": list(CINEMA_SIZE),
                "intensity_clip": [0.95, 99.5],
                "mask_free": True,
            },
            sort_keys=True,
        )
        cfg_hashes[v] = hashlib.sha256(cfg_str.encode()).hexdigest()

    t0 = time.perf_counter()
    if not args.eval_only:
        tasks = []
        for _, row in elig.iterrows():
            tasks.append(
                {
                    "patient_id": str(row["patient_id"]),
                    "frozen_partition": str(row["frozen_partition"]),
                    "raw_path": str(resolve_raw_4d_path(row)),
                    "ed_frame_index": int(row["ed_frame_index"]),
                    "es_frame_index": int(row["es_frame_index"]),
                    "frame_index_convention": str(row["frame_index_convention"]),
                    "variants": list(args.variants),
                    "cfg_hashes": cfg_hashes,
                }
            )
        print(
            f"[WP4 CineMA] Starting extraction for {len(tasks)} patients x variants={args.variants} "
            f"(workers={args.workers}, threads={args.threads_per_worker})...",
            flush=True,
        )
        done = 0
        extracted = 0
        resumed = 0
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=_init_worker, initargs=(args.threads_per_worker,)
        ) as ex:
            futs = [ex.submit(_extract_one_patient, t) for t in tasks]
            for fut in as_completed(futs):
                r = fut.result()
                done += 1
                if r["action"] == "EXTRACTED":
                    extracted += 1
                else:
                    resumed += 1
                if done % 25 == 0 or done == len(tasks):
                    el = time.perf_counter() - t0
                    rate = extracted / max(el, 1e-3)
                    rem = (len(tasks) - done) / max(rate, 1e-6) if extracted > 0 else 0.0
                    print(
                        f"  [{done}/{len(tasks)}] extracted={extracted} resumed={resumed} "
                        f"elapsed={el:.1f}s est_rem={rem/60:.1f}min peak_rss={get_cpu_peak_rss_mb():.0f}MB",
                        flush=True,
                    )

    variant_merged = {v: merge_variant_caches(elig, v, cfg_hashes[v]) for v in args.variants}
    train_and_evaluate_cinema_probes(elig, variant_merged)
    total_sec = round(time.perf_counter() - t0, 2)
    _atomic_write_json(
        OUT_DIR / "wp4_cinema_execution_summary.json",
        {
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "variants": args.variants,
            "checkpoint_sha256": EXPECTED_CINEMA_SHA256,
            "total_wall_sec": total_sec,
            "peak_rss_mb": round(float(get_cpu_peak_rss_mb()), 2),
        },
    )
    print(f"[WP4 CineMA] COMPLETE in {total_sec}s!", flush=True)


if __name__ == "__main__":
    main()
