"""Phase 4 Proof-of-Feasibility Smoke Test & Checkpoint Validation Suite.

Executes all 16 acceptance checks against official Triad checkpoints and
downloaded representative 3D cardiac MRI volumes (M&Ms and ACDC), outputting
CHECKPOINT_VALIDATION.json and SMOKE_TEST_RESULTS.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import zoom
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str((ROOT / "third_party" / "Triad").resolve()))
from QuickStart import TriadHead, get_Plain_nnUNet  # noqa: E402


EXPECTED_CHECKPOINTS = {
    "Triad-SwinB-SimMIM.pth": "d4dd7fcb510b886ac15094ea129cefad5718476935617db158b144f0b6d21922",
    "Triad-SwinB-MAE.pth": "1b184cd9ffd9a43a105be3c51382377d96159dc38e9380309a387afee286243c",
    "Triad-PlainConvUNet-SimMIM.pth": "86e21efba811f09942b02b9cd8b27f1b800dc08adb24985627c37ed7b2f9d9db",
    "Triad-PlainConvUNet-MAE.pth": "bb0df9d7ba86ef10ed4bf0c216f8c696f38f4487772d16849350939299e100e5",
}


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rss_mb() -> tuple[float, float]:
    """Return current and peak RSS memory in MB (Windows-compatible)."""
    if sys.platform == "win32":
        pid = os.getpid()
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"(Get-Process -Id {pid} | Select-Object WorkingSet64,PeakWorkingSet64 | ConvertTo-Json)",
            ],
            text=True,
        )
        d = json.loads(out)
        return round(d["WorkingSet64"] / 1e6, 2), round(d["PeakWorkingSet64"] / 1e6, 2)
    import resource

    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak_kb / 1e3, 2), round(peak_kb / 1e3, 2)


def preprocess_mri_volume(
    nii_path: Path,
    target_size: tuple[int, int, int] = (64, 64, 64),
    qmin: float = 0.5,
    qmax: float = 99.5,
) -> tuple[np.ndarray, dict]:
    """Load 3D NIfTI, canonicalize to RAS, robust foreground clip, and trilinear resize."""
    img = nib.load(str(nii_path))
    orig_ax = "".join(nib.aff2axcodes(img.affine))
    img_ras = nib.as_closest_canonical(img)
    ras_ax = "".join(nib.aff2axcodes(img_ras.affine))
    vol = img_ras.get_fdata(dtype=np.float32)
    if vol.ndim == 4:
        vol = vol[..., vol.shape[-1] // 2]

    orig_shape = list(vol.shape)
    fg_mask = np.isfinite(vol) & (vol > 0)
    if int(fg_mask.sum()) < 10:
        fg_mask = np.isfinite(vol)
    fg = vol[fg_mask]
    lo = float(np.percentile(fg, qmin))
    hi = float(np.percentile(fg, qmax))
    vol = np.nan_to_num(vol, nan=lo, posinf=hi, neginf=lo)
    vol = np.clip(vol, lo, hi)
    vol = (vol - lo) / (hi - lo + 1e-6)

    factors = [t / s for t, s in zip(target_size, vol.shape)]
    vol_resized = zoom(vol, factors, order=1).astype(np.float32)
    meta = {
        "orig_shape": orig_shape,
        "orig_axcodes": orig_ax,
        "ras_axcodes": ras_ax,
        "resized_shape": list(vol_resized.shape),
    }
    return vol_resized, meta


def validate_all_checkpoints(device: torch.device) -> dict:
    """Validate existence, SHA-256, strict key loading, and forward shapes of all 4 checkpoints."""
    ckpt_dir = ROOT / "checkpoints"
    report = {}
    for fname, expected_sha in EXPECTED_CHECKPOINTS.items():
        path = ckpt_dir / fname
        if not path.exists():
            report[fname] = {"exists": False}
            continue
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        sd = torch.load(path, map_location="cpu", weights_only=False)
        if "SwinB" in fname:
            args = types.SimpleNamespace(
                spatial_dims=3, in_channels=1, feature_size=48, dropout_path_rate=0.0, use_checkpoint=False
            )
            model = TriadHead(args).to(device)
            load_msg = str(model.load_state_dict(sd, strict=True))
            model.eval()
            with torch.no_grad():
                x = torch.zeros(1, 1, 64, 64, 64, device=device)
                f_concat = model(x)
                f_last = F.adaptive_avg_pool3d(model.backbone.swinViT(x)[-1], (1, 1, 1)).view(1, -1)
        else:
            model = get_Plain_nnUNet(num_input_channels=1).to(device)
            load_msg = str(model.load_state_dict(sd, strict=True))
            model.eval()
            with torch.no_grad():
                x = torch.zeros(1, 1, 64, 64, 64, device=device)
                skips = model(x)
                f_concat = model.forward_encs(skips)
                f_last = F.adaptive_avg_pool3d(skips[-1], (1, 1, 1)).view(1, -1)

        report[fname] = {
            "exists": True,
            "size_bytes": len(raw),
            "sha256": sha,
            "sha256_match": (sha == expected_sha),
            "num_state_dict_keys": len(sd),
            "model_params": int(sum(p.numel() for p in model.parameters())),
            "strict_load": load_msg,
            "concat_feature_dim": int(f_concat.shape[-1]),
            "last_stage_feature_dim": int(f_last.shape[-1]),
        }
    return report


def run_smoke_tests() -> dict:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_val = validate_all_checkpoints(device)
    (ROOT / "CHECKPOINT_VALIDATION.json").write_text(json.dumps(ckpt_val, indent=2), encoding="utf-8")

    primary_ckpt = ROOT / "checkpoints" / "Triad-SwinB-SimMIM.pth"
    args = types.SimpleNamespace(
        spatial_dims=3, in_channels=1, feature_size=48, dropout_path_rate=0.0, use_checkpoint=False
    )
    encoder = TriadHead(args).to(device)
    sd = torch.load(primary_ckpt, map_location=device, weights_only=False)
    load_msg = str(encoder.load_state_dict(sd, strict=True))
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    mnms_dir = ROOT / "data" / "raw" / "mnms_sample"
    mnms_df = pd.read_csv(mnms_dir / "sample_manifest.csv")
    sample_nii = mnms_dir / mnms_df.iloc[0]["sax_ed"]
    vol_64, meta_64 = preprocess_mri_volume(sample_nii, target_size=(64, 64, 64))
    x_64 = torch.from_numpy(vol_64).unsqueeze(0).unsqueeze(0).to(device)

    # Warmup + timed inference
    with torch.no_grad():
        _ = encoder(x_64)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        feat_concat = encoder(x_64)
        feat_last = F.adaptive_avg_pool3d(encoder.backbone.swinViT(x_64)[-1], (1, 1, 1)).view(1, -1)
    t_inf = time.perf_counter() - t0
    gpu_peak_mb = round(torch.cuda.max_memory_allocated(device) / 1e6, 2) if torch.cuda.is_available() else None
    ws_mb, peak_rss_mb = get_rss_mb()

    # Determinism check
    vol_64_b, _ = preprocess_mri_volume(sample_nii, target_size=(64, 64, 64))
    x_64_b = torch.from_numpy(vol_64_b).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        feat_concat_b = encoder(x_64_b)
    preproc_diff = float(np.max(np.abs(vol_64 - vol_64_b)))
    feat_diff = float((feat_concat - feat_concat_b).abs().max().item())

    # Extract dev sample embeddings across 24 M&Ms patients (ED & ES)
    class_map = {"NOR": 0, "DCM": 1, "HCM": 2}
    feats_ed, feats_es, labels = [], [], []
    axcodes_seen = set()
    t_extract0 = time.perf_counter()
    for _, row in mnms_df.iterrows():
        v_ed, m_ed = preprocess_mri_volume(mnms_dir / row["sax_ed"], target_size=(64, 64, 64))
        v_es, m_es = preprocess_mri_volume(mnms_dir / row["sax_es"], target_size=(64, 64, 64))
        axcodes_seen.add(m_ed["orig_axcodes"])
        axcodes_seen.add(m_es["orig_axcodes"])
        with torch.no_grad():
            f_ed = encoder(torch.from_numpy(v_ed).unsqueeze(0).unsqueeze(0).to(device)).squeeze(0).cpu()
            f_es = encoder(torch.from_numpy(v_es).unsqueeze(0).unsqueeze(0).to(device)).squeeze(0).cpu()
        feats_ed.append(f_ed)
        feats_es.append(f_es)
        labels.append(class_map[row["pathology"]])
    t_extract_total = time.perf_counter() - t_extract0

    X_ed = torch.stack(feats_ed)
    X_es = torch.stack(feats_es)
    X_pair = torch.cat([X_ed, X_es, X_es - X_ed], dim=1)
    y_t = torch.tensor(labels, dtype=torch.long)

    # Train minimal linear classification head & verify backward + freeze + reload equivalence
    enc_before = {k: v.clone() for k, v in encoder.state_dict().items()}
    head = nn.Sequential(nn.LayerNorm(X_pair.shape[1]), nn.Linear(X_pair.shape[1], 3))
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    losses = []
    for _ in range(25):
        opt.zero_grad()
        loss = F.cross_entropy(head(X_pair), y_t)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    max_enc_delta = max(float((v - enc_before[k]).abs().max().item()) for k, v in encoder.state_dict().items())
    head.eval()
    with torch.no_grad():
        logits_before = head(X_pair)

    with tempfile.TemporaryDirectory() as tmpd:
        hp = Path(tmpd) / "head.pt"
        torch.save(head.state_dict(), hp)
        head_rel = nn.Sequential(nn.LayerNorm(X_pair.shape[1]), nn.Linear(X_pair.shape[1], 3))
        head_rel.load_state_dict(torch.load(hp, map_location="cpu", weights_only=True))
        head_rel.eval()
        with torch.no_grad():
            logits_after = head_rel(X_pair)
    reload_diff = float((logits_before - logits_after).abs().max().item())

    # 4-fold stratified CV linear probe on 24 M&Ms dev sample
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    X_np, y_np = X_pair.numpy(), y_t.numpy()
    oof = np.zeros_like(y_np)
    for tr, va in skf.split(X_np, y_np):
        sc = StandardScaler()
        clf = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
        clf.fit(sc.fit_transform(X_np[tr]), y_np[tr])
        oof[va] = clf.predict(sc.transform(X_np[va]))

    results = {
        "execution_environment": {
            "device": str(device),
            "cuda_available": torch.cuda.is_available(),
            "torch_version": torch.__version__,
            "python_version": sys.version.split()[0],
        },
        "acceptance_tests": {
            "1_checkpoint_downloaded": ckpt_val["Triad-SwinB-SimMIM.pth"]["exists"],
            "2_checkpoint_size_bytes": ckpt_val["Triad-SwinB-SimMIM.pth"]["size_bytes"],
            "2_checkpoint_sha256": ckpt_val["Triad-SwinB-SimMIM.pth"]["sha256"],
            "3_encoder_initialized": True,
            "3_encoder_params": ckpt_val["Triad-SwinB-SimMIM.pth"]["model_params"],
            "4_strict_load_status": load_msg,
            "5_real_mri_loaded": str(sample_nii.relative_to(ROOT)).replace("\\", "/"),
            "5_orig_meta": meta_64,
            "6_preprocessed_minmax": [float(vol_64.min()), float(vol_64.max())],
            "6_mnms_sample_orig_axcodes": sorted(axcodes_seen),
            "7_forward_pass_ok": bool(torch.isfinite(feat_concat).all()),
            "8_feat_concat_shape": list(feat_concat.shape),
            "8_feat_last_shape": list(feat_last.shape),
            "9_10_head_train_loss_start_end": [round(losses[0], 5), round(losses[-1], 5)],
            "10_backward_pass_ok": losses[-1] < losses[0],
            "11_12_checkpoint_reload_max_diff": reload_diff,
            "12_reload_equivalent": reload_diff == 0.0,
            "13_gpu_peak_vram_mb": gpu_peak_mb if gpu_peak_mb is not None else "N/A (CPU-only locally; Kaggle T4 pending)",
            "13_cpu_working_set_mb": ws_mb,
            "13_cpu_peak_rss_mb": peak_rss_mb,
            "14_warm_inference_sec_64": round(t_inf, 4),
            "14_batch_48_vols_extract_sec": round(t_extract_total, 3),
            "15_preprocess_max_diff": preproc_diff,
            "15_feature_max_diff": feat_diff,
            "15_deterministic_ok": (preproc_diff == 0.0 and feat_diff <= 1e-6),
            "16_encoder_max_weight_delta": max_enc_delta,
            "16_encoder_strictly_frozen": max_enc_delta == 0.0,
        },
        "dev_subset_signal_sanity_check": {
            "cohort": "M&Ms dev subset (unseen test set untouched)",
            "n_patients": int(len(y_np)),
            "classes": {"NOR": 8, "DCM": 8, "HCM": 8},
            "feature_mode": "Frozen Triad-SwinB-SimMIM concat(ED, ES, ES-ED) [4464-d]",
            "4fold_cv_accuracy": round(float(accuracy_score(y_np, oof)), 4),
            "4fold_cv_balanced_accuracy": round(float(balanced_accuracy_score(y_np, oof)), 4),
            "random_chance": 0.3333,
        },
    }
    (ROOT / "SMOKE_TEST_RESULTS.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Wrote CHECKPOINT_VALIDATION.json and SMOKE_TEST_RESULTS.json")
    return results


if __name__ == "__main__":
    run_smoke_tests()
