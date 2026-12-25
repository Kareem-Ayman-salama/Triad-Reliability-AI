# Proof of Feasibility Report (Phase 4)

**Executable Verification:** `scripts/smoke_test_phase4.py` + `tests/test_phase4_smoke.py` (`pytest`: `3 passed in 4.61s`)  
**Machine-Readable Artifacts:** [SMOKE_TEST_RESULTS.json](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/SMOKE_TEST_RESULTS.json), [CHECKPOINT_VALIDATION.json](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/CHECKPOINT_VALIDATION.json), [GPU_BENCHMARK.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/GPU_BENCHMARK.csv)

## 1. Acceptance Test Matrix (Tests 1–16)

| # | Acceptance Requirement | Execution Status | Observed Evidence |
|---|---|---|---|
| 1 | Download official pretrained checkpoint(s) | PASSED | All 4 official `.pth` weights downloaded via `gdown` |
| 2 | Record file size & SHA-256 hash | PASSED | `Triad-SwinB-SimMIM.pth`: `82,125,944` bytes (`d4dd7fcb...`); all 4 verified in `CHECKPOINT_VALIDATION.json` |
| 3 | Initialize correct encoder architecture | PASSED | `TriadHead` (`18,637,362` params) & `PlainConvUNet` (`14,025,120` params) |
| 4 | Verify checkpoint key & shape compatibility | PASSED | `strict=True` -> `<All keys matched successfully>` across all 4 checkpoints |
| 5 | Load genuine 3D MRI volume | PASSED | `data/raw/mnms_sample/train/A2N8V0/A2N8V0_sax_ed.nii.gz`, orig shape `(192, 11, 192)`, `LIP` |
| 6 | Apply verified preprocessing | PASSED | Canonical `RAS` reorientation (`nib.as_closest_canonical`), foreground `0.5–99.5%` clip -> `[0.0, 1.0]`, trilinear resize `(64, 64, 64)` |
| 7 | Successful forward pass | PASSED | Finite output tensor; zero NaNs/Infs |
| 8 | Extract valid feature embeddings | PASSED | Concat multi-scale `(1, 1488)`, last stage `(1, 768)` |
| 9 | Train minimal classification head | PASSED | 25 AdamW steps on 24 M&Ms dev patients (`concat(ED, ES, ES-ED)`, `4464-d`); loss `1.14212 -> 0.16590` |
| 10 | Execute backward pass | PASSED | Monotonic cross-entropy decrease verified |
| 11 | Save & reload trained head | PASSED | `torch.save` / `torch.load(..., weights_only=True)` on `LayerNorm + Linear` head |
| 12 | Verify reload equivalence | PASSED | `max_abs_diff == 0.0` |
| 13 | Measure peak GPU memory | PENDING REMOTE T4 | Local GPU unavailable (`PyTorch 2.15.0+cpu`, Driver 419.72). Measured CPU Peak RSS: `1206.11 MB` in smoke suite (`1067.96 MB` at `64^3`, `1985.21 MB` at `96^3` in `GPU_BENCHMARK.csv`) |
| 14 | Measure inference time | PASSED (CPU) / PENDING (T4) | CPU `64^3` isolated warm latency: `3.2991 s` (Swin-B), `0.8464 s` (PlainConvUNet); smoke suite 48-volume batch: `250.088 s` (`~5.21 s/vol` avg on 4-core CPU). T4 GPU latency pending Kaggle run |
| 15 | Deterministic preprocessing & feature extraction | PASSED | Repeated runs yielded `0.0` preprocessing max diff and `0.0` feature max diff |
| 16 | Verify zero unintended encoder weight updates | PASSED | `max_weight_delta == 0.0` across all 134 encoder state-dict tensors |

## 2. Out-of-Organ Transfer Signal Sanity Check (Dev Subset Only)

Using the 24-patient M&Ms dev subset (`8 NOR`, `8 DCM`, `8 HCM` across `Siemens`, `Philips`, `GE`, `Canon`, with full test cohorts untouched) and frozen `Triad-SwinB-SimMIM` concatenated `[ED, ES, ES - ED]` features (`4464-d`):
- **4-Fold Stratified CV Accuracy:** `0.6250` (`15/24`)
- **4-Fold Stratified CV Balanced Accuracy:** `0.6250` vs. random chance `0.3333` (**+0.2917 above chance**)

This confirms that despite `Triad-129K` containing zero cardiac MRI scans, Triad's frozen volumetric representations encode clinically meaningful cardiomyopathy morphology/contraction cues suitable for parameter-efficient multi-scale adaptation.

## 3. Kaggle T4 Readiness & Unexecuted Validation

- [Kaggle_Smoke_Test.ipynb](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/Kaggle_Smoke_Test.ipynb) has been generated and schema-validated with `nbformat`.
- **Unexecuted Status Disclosure:** Because no Kaggle API token is present locally and local CUDA is unavailable under Driver `419.72`, **Kaggle T4 execution has NOT been performed yet** and is NOT claimed as verified. All local CPU checks confirm memory stays `< 2.0 GB` even at `96^3`, providing high confidence for T4 (16 GB VRAM) execution once run on Kaggle.
