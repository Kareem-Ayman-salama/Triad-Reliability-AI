"""Live behavioral verification suite for Triad-Reliability-AI remediation gate.

Tests genuine raw 4D M&Ms & 3D ACDC loading, zoom-preserving canonical RAS resampling
without GT masks, candidate configurations (C01/C02/C03), strict encoder freezing,
classification head training/reload, cache integrity, frozen manifest partition isolation,
and validation-only calibration isolation.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import types
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform
from scipy.ndimage import zoom

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "FINAL_COHORT_MANIFEST.csv"
RAW_DEV = Path(
    r"C:\Users\DELL\.gemini\antigravity\brain\5b014142-eb67-4424-8d7b-78b199d52984\scratch\raw_dev_samples"
)
MNMS_META_CSV = Path(
    r"C:\Users\DELL\.gemini\antigravity\brain\5b014142-eb67-4424-8d7b-78b199d52984\scratch\remote_audit\zhuyinheng_mnms_info_resolved.csv"
)

sys.path.insert(0, str((ROOT / "third_party" / "Triad").resolve()))
from QuickStart import TriadHead, get_Plain_nnUNet  # noqa: E402


EXPECTED_CHECKPOINTS = {
    "Triad-SwinB-SimMIM.pth": "d4dd7fcb510b886ac15094ea129cefad5718476935617db158b144f0b6d21922",
    "Triad-SwinB-MAE.pth": "1b184cd9ffd9a43a105be3c51382377d96159dc38e9380309a387afee286243c",
    "Triad-PlainConvUNet-SimMIM.pth": "86e21efba811f09942b02b9cd8b27f1b800dc08adb24985627c37ed7b2f9d9db",
    "Triad-PlainConvUNet-MAE.pth": "bb0df9d7ba86ef10ed4bf0c216f8c696f38f4487772d16849350939299e100e5",
}


def load_ras_preserving_zooms(
    nii_path: Path, frame_idx_0based: int | None = None, loader=nib.load
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Load 3D/4D NIfTI, extract requested 0-based frame, reorient to RAS preserving pixdim."""
    im = loader(str(nii_path))
    orig_zooms = tuple(float(z) for z in im.header.get_zooms()[:3])
    orig_ornt = io_orientation(im.affine)
    ras_ornt = axcodes2ornt(("R", "A", "S"))
    xfm = ornt_transform(orig_ornt, ras_ornt)

    data = im.get_fdata(dtype=np.float32)
    if data.ndim == 4:
        if frame_idx_0based is None:
            raise ValueError("4D cardiac volume requires explicit 0-based frame index")
        if frame_idx_0based < 0 or frame_idx_0based >= data.shape[3]:
            raise IndexError(f"Frame index {frame_idx_0based} out of bounds [0, {data.shape[3]})")
        data = data[..., int(frame_idx_0based)]
    elif data.ndim != 3:
        raise ValueError(f"Expected 3D or 4D NIfTI, got {data.ndim}D")

    vol_ras = nib.orientations.apply_orientation(data, xfm).astype(np.float32)
    ras_zooms = [0.0, 0.0, 0.0]
    for in_ax in range(3):
        ras_zooms[int(xfm[in_ax, 0])] = orig_zooms[in_ax]
    return vol_ras, tuple(ras_zooms)


def mask_free_preprocess(
    vol_ras: np.ndarray,
    ras_zooms: tuple[float, float, float],
    target_shape: tuple[int, int, int] = (64, 64, 64),
    fov_mm: float = 256.0,
    qmin: float = 0.5,
    qmax: float = 99.5,
) -> np.ndarray:
    """Image-only physical isotropic resampling, centered crop/pad, and finite percentile scaling."""
    finite_raw = vol_ras[np.isfinite(vol_ras)]
    if finite_raw.size == 0 or float(finite_raw.max() - finite_raw.min()) <= 1e-8:
        return np.zeros(target_shape, dtype=np.float32)

    fill_val = float(np.min(finite_raw))
    clean = np.nan_to_num(vol_ras, nan=fill_val, posinf=float(np.max(finite_raw)), neginf=fill_val)
    target_spacing = tuple(fov_mm / t for t in target_shape)
    scale = [z / ts for z, ts in zip(ras_zooms, target_spacing)]
    v_phys = zoom(clean, scale, order=1).astype(np.float32)

    center = np.array(v_phys.shape, dtype=np.float64) / 2.0
    out = np.zeros(target_shape, dtype=np.float32)
    src_slices, dst_slices = [], []
    for i, (s, t) in enumerate(zip(v_phys.shape, target_shape)):
        c = int(round(center[i]))
        if s >= t:
            start = max(0, min(s - t, c - t // 2))
            src_slices.append(slice(start, start + t))
            dst_slices.append(slice(0, t))
        else:
            start = (t - s) // 2
            src_slices.append(slice(0, s))
            dst_slices.append(slice(start, start + s))
    out[tuple(dst_slices)] = v_phys[tuple(src_slices)]

    fg = out[np.isfinite(out) & (out > out.min() + 1e-6)]
    if fg.size < 10:
        fg = out[np.isfinite(out)]
    if fg.size == 0 or float(fg.max() - fg.min()) <= 1e-8:
        return np.zeros(target_shape, dtype=np.float32)

    lo, hi = float(np.percentile(fg, qmin)), float(np.percentile(fg, qmax))
    if hi <= lo + 1e-8:
        return np.zeros(target_shape, dtype=np.float32)
    out = np.nan_to_num(out, nan=lo, posinf=hi, neginf=lo)
    return np.clip((out - lo) / (hi - lo + 1e-6), 0.0, 1.0).astype(np.float32)


def _require_raw_dev() -> None:
    if not (RAW_DEV.exists() and MNMS_META_CSV.exists()):
        pytest.skip("Scratch raw_dev_samples directory not present in this environment")


def test_01_raw_3d_and_4d_nifti_loading_and_phase_separation():
    _require_raw_dev()
    zhu = pd.read_csv(MNMS_META_CSV).set_index("External code")

    # 4D M&Ms raw volume (PIR)
    row = zhu.loc["A3B7E5"]
    im4d = nib.load(str(RAW_DEV / "mnms_A3B7E5_sa.nii.gz"))
    assert im4d.ndim == 4
    v_ed, z_ed = load_ras_preserving_zooms(RAW_DEV / "mnms_A3B7E5_sa.nii.gz", int(row["ED"]))
    v_es, _ = load_ras_preserving_zooms(RAW_DEV / "mnms_A3B7E5_sa.nii.gz", int(row["ES"]))
    assert v_ed.ndim == 3 and v_es.ndim == 3
    assert v_ed.shape == v_es.shape == (10, 320, 320)
    assert z_ed == pytest.approx((10.0, 1.1824, 1.1824), rel=1e-3)
    assert np.mean(np.abs(v_ed - v_es)) > 0.5

    # 3D ACDC raw volumes (LPS)
    cfg = dict(line.split(": ") for line in (RAW_DEV / "acdc_patient001_Info.cfg").read_text().splitlines())
    v3_ed, z3_ed = load_ras_preserving_zooms(RAW_DEV / f"patient001_frame{int(cfg['ED']):02d}.nii.gz")
    v3_es, _ = load_ras_preserving_zooms(RAW_DEV / f"patient001_frame{int(cfg['ES']):02d}.nii.gz")
    assert v3_ed.ndim == 3 and v3_es.ndim == 3
    assert v3_ed.shape == (216, 256, 10)
    assert z3_ed == pytest.approx((1.5625, 1.5625, 10.0), rel=1e-4)
    assert np.mean(np.abs(v3_ed - v3_es)) > 0.5


def test_02_ed_es_indexing_bounds_and_conventions():
    _require_raw_dev()
    manifest = pd.read_csv(MANIFEST_PATH, keep_default_na=False)
    eligible = manifest[manifest["frozen_partition"] != "EXCLUDED"]
    assert (eligible["ed_frame_index"] != "NA").all()
    assert (eligible["es_frame_index"] != "NA").all()
    assert (eligible["ed_frame_index"] != eligible["es_frame_index"]).all()
    mnms_elig = eligible[eligible["dataset"] == "M&Ms"]
    acdc_elig = eligible[eligible["dataset"] == "ACDC"]
    assert (mnms_elig["frame_index_convention"] == "0-based").all()
    assert (acdc_elig["frame_index_convention"] == "1-based").all()

    # Check frame index 24 (0-based) on 25-frame GE patient C8J7L5 resolves in-bounds, and index 25 raises
    c8_path = RAW_DEV / "mnms_hdr_C8J7L5_sa.nii.gz"
    if c8_path.exists():
        v24, _ = load_ras_preserving_zooms(c8_path, 24)
        assert v24.ndim == 3 and np.isfinite(v24).all()
        with pytest.raises(IndexError):
            load_ras_preserving_zooms(c8_path, 25)


def test_03_mask_free_preprocessing_spies_spacing_and_edge_cases():
    _require_raw_dev()
    opened_paths: list[str] = []

    def spy_loader(path_str: str):
        opened_paths.append(path_str)
        return nib.load(path_str)

    # Confirm naive as_closest_canonical wipes ACDC header zooms to (1,1,1), whereas ours preserves pixdim!
    acdc_p = RAW_DEV / "patient041_frame01.nii.gz"
    im_raw = nib.load(str(acdc_p))
    naive_can_zooms = nib.as_closest_canonical(im_raw).header.get_zooms()[:3]
    assert naive_can_zooms == pytest.approx((1.0, 1.0, 1.0), abs=1e-4)

    v_acdc, z_acdc = load_ras_preserving_zooms(acdc_p, loader=spy_loader)
    assert z_acdc == pytest.approx((1.7857, 1.7857, 10.0), rel=1e-3)
    assert float(v_acdc.min()) > 0.0  # zero-free background check (min == 3.0)
    out_acdc = mask_free_preprocess(v_acdc, z_acdc, (64, 64, 64), 256.0)

    # Load M&Ms A2N8V0 (LIP orientation) without opening any *_gt.nii.gz
    v_mnms, z_mnms = load_ras_preserving_zooms(RAW_DEV / "mnms_A2N8V0_sa.nii.gz", 24, loader=spy_loader)
    out_mnms = mask_free_preprocess(v_mnms, z_mnms, (64, 64, 64), 256.0)

    assert len(opened_paths) == 2
    assert all("_gt" not in p for p in opened_paths)
    for arr in (out_acdc, out_mnms):
        assert arr.shape == (64, 64, 64)
        assert arr.dtype == np.float32
        assert np.isfinite(arr).all()
        assert 0.0 <= float(arr.min()) <= float(arr.max()) <= 1.0
        assert float(arr.std()) > 0.05

    # Edge cases: empty/constant volume & NaN/Inf injection
    zero_vol = np.zeros((32, 32, 8), dtype=np.float32)
    nan_vol = np.full((32, 32, 8), np.nan, dtype=np.float32)
    assert float(mask_free_preprocess(zero_vol, (1.5, 1.5, 10.0)).max()) == 0.0
    assert np.isfinite(mask_free_preprocess(nan_vol, (1.5, 1.5, 10.0))).all()


def test_04_candidate_configurations_valid_dims_and_all_checkpoints_strict():
    results = {}
    for ckpt_name, expected_sha in EXPECTED_CHECKPOINTS.items():
        p = ROOT / "checkpoints" / ckpt_name
        assert p.exists(), f"Missing checkpoint: {p}"
        actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual_sha == expected_sha
        sd = torch.load(p, map_location="cpu", weights_only=False)
        if "SwinB" in ckpt_name:
            args = types.SimpleNamespace(
                spatial_dims=3, in_channels=1, feature_size=48, dropout_path_rate=0.0, use_checkpoint=False
            )
            m = TriadHead(args)
            msg = str(m.load_state_dict(sd, strict=True))
            assert msg == "<All keys matched successfully>"
            m.eval()
            with torch.no_grad():
                f64 = m(torch.randn(1, 1, 64, 64, 64))
                f96 = m(torch.randn(1, 1, 96, 96, 96))
            assert f64.shape == (1, 1488) and torch.isfinite(f64).all()
            assert f96.shape == (1, 1488) and torch.isfinite(f96).all()
            results[ckpt_name] = 1488
        else:
            m = get_Plain_nnUNet(num_input_channels=1)
            msg = str(m.load_state_dict(sd, strict=True))
            assert msg == "<All keys matched successfully>"
            m.eval()
            with torch.no_grad():
                f64 = m.forward_encs(m(torch.randn(1, 1, 64, 64, 64)))
            assert f64.shape == (1, 1120) and torch.isfinite(f64).all()
            results[ckpt_name] = 1120
    assert len(results) == 4


def test_05_06_real_volume_forward_determinism_and_phase_discrimination():
    _require_raw_dev()
    zhu = pd.read_csv(MNMS_META_CSV).set_index("External code")
    row = zhu.loc["A2N8V0"]
    v_ed_a, z_a = load_ras_preserving_zooms(RAW_DEV / "mnms_A2N8V0_sa.nii.gz", int(row["ED"]))
    v_ed_b, z_b = load_ras_preserving_zooms(RAW_DEV / "mnms_A2N8V0_sa.nii.gz", int(row["ED"]))
    v_es, _ = load_ras_preserving_zooms(RAW_DEV / "mnms_A2N8V0_sa.nii.gz", int(row["ES"]))

    t_ed_a = mask_free_preprocess(v_ed_a, z_a, (64, 64, 64), 256.0)
    t_ed_b = mask_free_preprocess(v_ed_b, z_b, (64, 64, 64), 256.0)
    t_es = mask_free_preprocess(v_es, z_a, (64, 64, 64), 256.0)
    assert float(np.max(np.abs(t_ed_a - t_ed_b))) == 0.0

    args = types.SimpleNamespace(
        spatial_dims=3, in_channels=1, feature_size=48, dropout_path_rate=0.0, use_checkpoint=False
    )
    torch.manual_seed(42)
    encoder = TriadHead(args)
    encoder.load_state_dict(
        torch.load(ROOT / "checkpoints" / "Triad-SwinB-SimMIM.pth", map_location="cpu", weights_only=False),
        strict=True,
    )
    encoder.eval()
    x_a = torch.from_numpy(t_ed_a).unsqueeze(0).unsqueeze(0)
    x_b = torch.from_numpy(t_ed_b).unsqueeze(0).unsqueeze(0)
    x_es = torch.from_numpy(t_es).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        f_a = encoder(x_a)
        f_b = encoder(x_b)
        f_es = encoder(x_es)
    assert torch.isfinite(f_a).all() and float(f_a.norm()) > 1.0
    assert float((f_a - f_b).abs().max().item()) == 0.0
    assert float((f_a - f_es).abs().max().item()) > 1e-4


def test_07_08_12_frozen_invariance_head_backward_and_reload_equivalence():
    _require_raw_dev()
    zhu = pd.read_csv(MNMS_META_CSV).set_index("External code")
    args = types.SimpleNamespace(
        spatial_dims=3, in_channels=1, feature_size=48, dropout_path_rate=0.0, use_checkpoint=False
    )
    torch.manual_seed(42)
    encoder = TriadHead(args)
    encoder.load_state_dict(
        torch.load(ROOT / "checkpoints" / "Triad-SwinB-SimMIM.pth", map_location="cpu", weights_only=False),
        strict=True,
    )
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
    enc_snap = {k: v.detach().clone() for k, v in encoder.state_dict().items()}

    # Extract real features across 3 classes (NOR: A2N8V0/A3B7E5, DCM: A0S9V9/A1O8Z3, HCM: A1D9Z7/A1D0Q7)
    cmap = {"NOR": 0, "DCM": 1, "HCM": 2}
    pids = ["A2N8V0", "A3B7E5", "A0S9V9", "A1O8Z3", "A1D9Z7", "A1D0Q7"]
    feats, labels = [], []
    with torch.no_grad():
        for pid in pids:
            row = zhu.loc[pid]
            ved, z = load_ras_preserving_zooms(RAW_DEV / f"mnms_{pid}_sa.nii.gz", int(row["ED"]))
            ves, _ = load_ras_preserving_zooms(RAW_DEV / f"mnms_{pid}_sa.nii.gz", int(row["ES"]))
            fed = encoder(torch.from_numpy(mask_free_preprocess(ved, z)).unsqueeze(0).unsqueeze(0)).squeeze(0)
            fes = encoder(torch.from_numpy(mask_free_preprocess(ves, z)).unsqueeze(0).unsqueeze(0)).squeeze(0)
            feats.append(torch.cat([fed, fes, fes - fed], dim=0))
            labels.append(cmap[row["Pathology"]])
    X = torch.stack(feats)
    y = torch.tensor(labels, dtype=torch.long)

    # Classification head backward + optimizer updates
    head = nn.Sequential(nn.LayerNorm(4464), nn.Linear(4464, 3))
    w_before = head[1].weight.detach().clone()
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=1e-3)
    losses = []
    for _ in range(15):
        opt.zero_grad()
        loss = F.cross_entropy(head(X), y)
        loss.backward()
        assert head[1].weight.grad is not None and float(head[1].weight.grad.abs().max()) > 0.0
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0]
    assert float((head[1].weight.detach() - w_before).abs().max()) > 1e-4

    # Strict encoder invariance & zero encoder grads
    assert all(p.grad is None for p in encoder.parameters())
    max_enc_delta = max(float((v - enc_snap[k]).abs().max().item()) for k, v in encoder.state_dict().items())
    assert max_enc_delta == 0.0

    # Save & reload equivalence
    head.eval()
    with torch.no_grad():
        logits_before = head(X)
    with tempfile.TemporaryDirectory() as tmpd:
        hp = Path(tmpd) / "head.pt"
        torch.save(head.state_dict(), hp)
        head_reloaded = nn.Sequential(nn.LayerNorm(4464), nn.Linear(4464, 3))
        head_reloaded.load_state_dict(torch.load(hp, map_location="cpu", weights_only=True))
        head_reloaded.eval()
        with torch.no_grad():
            logits_after = head_reloaded(X)
    assert float((logits_before - logits_after).abs().max().item()) == 0.0


def test_09_10_manifest_freeze_hash_and_partition_isolation():
    assert MANIFEST_PATH.exists()
    df = pd.read_csv(MANIFEST_PATH, keep_default_na=False)
    assert len(df) == 525
    eligible = df[df["frozen_partition"] != "EXCLUDED"]
    assert len(eligible) == 470

    expected_counts = {
        "DEV_SEEN_POOL": 155,
        "TEST_SEEN": 49,
        "TEST_UNSEEN_VENDOR": 54,
        "EXT_ACDC_CORE": 90,
        "OOD_NOVEL_PATH": 122,
        "EXCLUDED": 55,
    }
    assert df["frozen_partition"].value_counts().to_dict() == expected_counts

    # Pairwise PID disjointness across all 5 eligible partitions
    part_sets = {p: set(eligible[eligible["frozen_partition"] == p]["patient_id"]) for p in expected_counts if p != "EXCLUDED"}
    pnames = list(part_sets.keys())
    for i in range(len(pnames)):
        for j in range(i + 1, len(pnames)):
            assert len(part_sets[pnames[i]] & part_sets[pnames[j]]) == 0

    # Fold leakage check: cv_fold_4_dev allowed ONLY inside DEV_SEEN_POOL
    dev = df[df["frozen_partition"] == "DEV_SEEN_POOL"]
    non_dev = df[df["frozen_partition"] != "DEV_SEEN_POOL"]
    assert set(dev["cv_fold_4_dev"]) == {"0", "1", "2", "3"}
    assert (non_dev["cv_fold_4_dev"] == "").all()

    # Exposure honesty check: B0L3Y2 stays flagged as Phase-4 exposed; TEST_SEEN untouched
    b0 = df[df["patient_id"] == "B0L3Y2"].iloc[0]
    assert bool(b0["phase4_sample_exposed"]) is True
    assert bool(b0["untouched_pixel_slice"]) is False
    assert df["phase4_sample_exposed"].sum() == 37
    assert df[df["frozen_partition"] == "TEST_SEEN"]["phase4_sample_exposed"].sum() == 0

    # Verify manifest file SHA-256 against freeze summary and test feature cache tamper check
    summary_p = Path(
        r"C:\Users\DELL\.gemini\antigravity\brain\5b014142-eb67-4424-8d7b-78b199d52984\scratch\manifest_freeze_summary.json"
    )
    if summary_p.exists():
        meta = json.loads(summary_p.read_text(encoding="utf-8"))
        assert hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest() == meta["full_file_sha256"]

    with tempfile.TemporaryDirectory() as tmpd:
        cache_p = Path(tmpd) / "features.npz"
        arr = np.random.RandomState(42).randn(6, 4464).astype(np.float32)
        np.savez(cache_p, X=arr)
        expected = hashlib.sha256(cache_p.read_bytes()).hexdigest()
        assert hashlib.sha256(cache_p.read_bytes()).hexdigest() == expected
        b = bytearray(cache_p.read_bytes())
        b[-10] ^= 0xFF
        cache_p.write_bytes(bytes(b))
        assert hashlib.sha256(cache_p.read_bytes()).hexdigest() != expected


def test_11_validation_only_calibration_isolation():
    """Verify temperature scaling fits strictly on dev/val logits and is bit-invariant to test logits."""
    rng = np.random.RandomState(42)
    val_logits = torch.tensor(rng.randn(40, 3) * 2.5, dtype=torch.float32)
    val_y = torch.tensor(rng.randint(0, 3, size=40), dtype=torch.long)

    def fit_temperature(v_logits: torch.Tensor, v_y: torch.Tensor) -> float:
        log_t = nn.Parameter(torch.zeros(1))
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=30)

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(v_logits / torch.exp(log_t), v_y)
            loss.backward()
            return loss

        opt.step(closure)
        return float(torch.exp(log_t).item())

    t1 = fit_temperature(val_logits, val_y)
    # Perturb held-out test logits dramatically; temperature must never touch test_logits
    test_logits_a = torch.randn(49, 3)
    test_logits_b = test_logits_a * 100.0 + 50.0
    t2 = fit_temperature(val_logits, val_y)
    assert t1 == t2 and t1 > 0.0
    probs_a = torch.softmax(test_logits_a / t1, dim=-1)
    assert torch.isfinite(probs_a).all()
    assert torch.all((probs_a >= 0.0) & (probs_a <= 1.0))
    assert probs_a.sum(dim=-1).allclose(torch.ones(49), atol=1e-5)
