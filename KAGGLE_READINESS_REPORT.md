# Kaggle T4 Readiness Report & Execution Checklist

**Audit Date:** 2026-12-06  
**Target Artifact Audited:** [Kaggle_Smoke_Test.ipynb](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/Kaggle_Smoke_Test.ipynb) (`nbformat 4`, 8 cells, unexecuted locally)  
**Target Hardware:** Kaggle Notebook NVIDIA Tesla T4 (`16 GB` VRAM, ~12 hr session cap, ~20 GB persistent `/kaggle/working` disk)

---

## 1. Line-by-Line Audit of `Kaggle_Smoke_Test.ipynb`

### Verified Ready Components
- **Environment Diagnostics (Cell 2 `d32b3552`):** Prints `!nvidia-smi`, Python/PyTorch versions, `torch.cuda.is_available()`, GPU name, and total VRAM.
- **Unpinned Torch Compatibility (Cell 3 `22b3ea69`):** Installs `monai`, `dynamic-network-architectures`, `timm`, `einops`, `nibabel`, `SimpleITK`, `gdown`, `scikit-learn`, `scipy`, `pandas` on top of Kaggle's preinstalled CUDA PyTorch instead of using local [requirements.txt](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/requirements.txt) (`torch==2.15.0+cpu`).
- **Pinned Triad Provenance & SHA-256 Check (Cells 4–5 `10de5cda`, `dc1999ea`):** Clones `wangshansong1/Triad`, checks out exact commit `d05cc1d2412e7a733a5b72287033d75ed13d6d11`, downloads `Triad-SwinB-SimMIM.pth` (`1icLjmSpTdEAA9kEW3BWHnAYv-hsXMYxS`), and verifies SHA-256 `d4dd7fcb510b886ac15094ea129cefad5718476935617db158b144f0b6d21922`.
- **AMP & Synchronized Timing (Cells 7–8 `4819a362`, `a1384763`):** Uses `torch.amp.autocast('cuda', ...)`, `torch.cuda.synchronize()`, frozen parameter delta verification (`max_delta`), and `weights_only=True` save/reload check.

### Identified Technical & Methodological Deficiencies (Must Fix Before Signing Off T4 Gate)
1. **CUDA Peak Memory Measurement Placement Bug (`4819a362`, lines 140–148):** `torch.cuda.reset_peak_memory_stats(device)` is invoked **before** the warmup forward pass (`_ = encoder(x0)`), rather than immediately before the timed inference pass (`t0`) and again separately before the head training loop (`a1384763`). Peak VRAM measurements should also be taken for `batch_size = 8/16` (`96^3`) and optional `CineMA` or `PlainConvUNet` baselines.
2. **Incomplete Benchmark Coverage:** Only benchmarks single-volume `1×1×64×64×64` `Triad-SwinB-SimMIM` — omits `1×1×96×96×96`, omits `Triad-PlainConvUNet-SimMIM.pth`, omits 48-volume/full-cohort extraction throughput, and does **not** export `GPU_BENCHMARK.csv`.
3. **Missing Empty-Foreground Guard (`4819a362`, line 133):** `fg = v[(np.isfinite(v)) & (v > 0)]` lacks the `if len(fg) < 10:` fallback present in `scripts/smoke_test_phase4.py`, risking `IndexError` on corrupt/blank volumes.
4. **Missing 4D Guard, Seed Reset, and Determinism Repetition:** `preprocess()` does not guard `v.ndim == 4` (which raw M&Ms volumes have!), does not set `torch.manual_seed` / `np.random.seed`, and omits the repeated determinism check (`#15`).
5. **Pre-Cropped Data Assumption (Cell 6 `76565d1f`):** Downloads 12 patients from `viennh2012/cardiac_cine_mnms` `train.csv` (GT-LV-cropped). Updated smoke check must verify mask-free ingestion from raw uncropped NIfTI volumes!
6. **Hard Internet Dependency:** Requires Kaggle Notebook **Internet = ON** (`pip install`, `git clone`, `gdown`, `huggingface.co`). If Internet is off, all Cells 3–6 fail immediately.

---

## 2. Kaggle Resource Budget & Storage Analysis

| Component | Estimated Size / Footprint on Kaggle | Verdict vs. T4 Limits (`16 GB VRAM` / `~20 GB Disk`) |
|---|---|---|
| **Checkpoints (`Triad-SwinB-SimMIM` + `PlainConvUNet` + `SwinB-MAE`)** | `82.13 MB` primary (`~276 MB` all 4 `.pth` files) | Negligible (`< 1.5%` of disk). |
| **CREATIS ACDC Raw Uncropped (`150` pts)** | `~2.1 GB` unzipped (or `< 400 MB` if keeping ED/ES frames only, excluding `*_4d.nii.gz` & `*_gt.nii.gz`) | **FITS EASILY** via direct Girder HTTPS download inside Kaggle runtime. |
| **M&Ms Raw OpenDataset (`320` labeled pts)** | `~15.4 GB` full HF 4D repo; **`< 450 MB` if streamed per-patient, extracting ED/ES frames only** and deleting 4D temporary archives immediately | **FITS SAFELY** ONLY with streaming ED/ES extraction (`< 1 GB` persistent disk used). Avoid storing full `15.4 GB` raw archive permanently alongside checkpoints/outputs! |
| **Cached Frozen Multi-Scale Features (`~470` pts × 2 phases × `1488` floats)** | **`~5.6 MB`** (`float32` tensors + metadata JSON) | Instantaneous I/O; allows full `B01–B05`, `P01`, `R01–R02`, `E01–E07` (`15` folds/seeds × `4` label budgets) to run in **minutes**! |
| **Inference / Peak VRAM (`Swin-B` frozen, `batch=1–8`)** | Unverified empirically on T4 (`CPU RSS 1.07–1.99 GB` at `64^3–96^3`; theoretical `18.64M` fp16/fp32 Swin-B activations `< 4–6 GB` at batch 1–4) | **MUST VERIFY empirically on Kaggle T4 before E05 `96^3` extraction!** |

---

## 3. Manual Execution Guide for the Researcher (Kaggle UI)

1. **Dependencies Warning:** **NEVER** execute `pip install -r requirements.txt` on Kaggle — local [requirements.txt](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/requirements.txt) pins `torch==2.15.0+cpu`. Verify Kaggle's preinstalled CUDA `torch` via `torch.cuda.is_available() == True` and install only missing domain libraries (`monai`, `dynamic-network-architectures`, `nibabel`, `SimpleITK`, `gdown`, `huggingface-hub`, `scipy`, `scikit-learn`).
2. **Notebook Settings (Before Running Smoke/Extraction):**
   - **Accelerator:** `GPU T4 x1`
   - **Internet:** `On` (for CREATIS Girder download, Triad clone, and official `gdown` checkpoint fetch)
   - **Persistence:** `Variables and Files`
   - **Data Compliance:** Do **NOT** create a **public** Kaggle Dataset containing M&Ms volumes (`ub.edu/mnms` non-redistribution terms). Stream into `/kaggle/temp` or `/kaggle/working/tmp_raw`, extract anonymized ED/ES tensors and/or cached Triad embeddings, and remove raw temporary archives cleanly; store ACDC (`CC BY-NC-SA 4.0`) only with full Bernard et al. (2018) attribution.
3. **Mandatory Verification Outputs to Export Back Before Full Runs:**
   - Verified `GPU_BENCHMARK.csv` recording actual T4 `torch.cuda.max_memory_allocated() / 1e6` (`MB`) and `warm_latency_sec` for **`Triad-SwinB-SimMIM` at `64^3` (batch 1 & 8), `96^3` (batch 1 & 4), and `PlainConvUNet` at `64^3`**.
   - Verified `feature_cache_manifest.json` confirming `0` NaNs/Infs, exact `patient_id` count (`155 + 49 + 54 + 90 + 122 = 470` unique PIDs across all cohorts), SHA-256 config hash, and exact raw ACDC/M&Ms mask-free geometry.
   - Save notebooks + JSON logs back into the local repository `results/` / logs without altering `third_party/Triad`.
