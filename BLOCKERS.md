# Blockers & Mitigation Log

| ID | Blocker | Severity | Status | Impact & Mitigation |
|---|---|---|---|---|
| BLK-001 | Local NVIDIA Quadro P620 uses 2019 Driver `419.72` (`nvidia-smi` TCC/admin error; max CUDA 10.1) | Moderate | ACTIVE (Mitigated) | PyTorch 2.x CUDA unavailable locally (`torch.cuda.is_available() == False`). All local smoke tests executed deterministically on CPU; full training & GPU VRAM/latency measurement require Kaggle Tesla T4 execution via `Kaggle_Smoke_Test.ipynb`. |
| BLK-002 | No Kaggle CLI or API token locally (`~/.kaggle/kaggle.json` absent) | Moderate | ACTIVE (User Action Required) | Cannot programmatically push/execute notebooks on Kaggle without user upload/execution. Credentials were never requested or stored. User can upload `Kaggle_Smoke_Test.ipynb` directly to Kaggle to verify T4 VRAM/latency. |
| BLK-003 | `hf-xet` CAS reconstruction error on Hugging Face Hub (`us.aws.cdn.hf.co/xorbs`) | Low | RESOLVED | Bypassed cleanly via direct HTTPS streaming (`HF_HUB_DISABLE_XET=1`) in `DATASET_DOWNLOAD_SCRIPT.py` (74/74 NIfTI downloads verified). |
| BLK-004 | Heterogeneous NIfTI axis orientations in `M&Ms` (`LIA`, `LIP`, `LPS`, `PIL`, `PIR`) | High (if unnoticed) | RESOLVED | Caught during Phase 3 inspection (`DATA_MANIFEST.csv`). Enforced canonical `RAS` reorientation via `nibabel.as_closest_canonical` before spatial interpolation. |
| BLK-005 | Absence of downstream classification pipeline & root `LICENSE` file in `wangshansong1/Triad` | Moderate | RESOLVED | Built clean, self-contained downstream classification/smoke test module (`scripts/smoke_test_phase4.py`); documented MIT badge + Meta/MONAI/nnUNet attributions transparently. |
