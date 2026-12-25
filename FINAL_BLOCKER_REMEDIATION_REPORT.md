# Final Blocker Remediation Report (Phase 5 Acceptance Closure)

**Date:** 2026-12-07  
**Auditor Role:** Senior Medical AI Research Auditor & Technical Research Supervisor  
**Objective:** Resolve the three mandatory blockers behind the prior Phase 5 `HOLD` decision with minimal practical risk, preserve all Phase 0–4 artifacts, respect course restrictions against AI-generated `src/` assignment code, and reach a rigorous gate verdict.

---

## Executive Summary of Remediation Outcomes

| Blocker | Prior Audit Finding | Remediation Executed | Local Verification Outcome | Remaining External Dependency |
|---|---|---|---|---|
| **Blocker 1:** GT-Mask-Cropped Dataset Dependency | Phase 4 relied on `viennh2012/cardiac_cine_mnms` and `mathpluscode/ACDC`, which crop around manual ED LV masks (`CineMA` preprocessing). | Identified & verified genuine raw uncropped sources (`zhuyinheng/mnms` + UB `211230` CSV; CREATIS ACDC Girder + `Info.cfg`); built & tested mask-free physical `RAS` pipeline; caught & fixed CREATIS ACDC unit-scale `sform` bug, M&Ms `xfm` axis permutation direction, and zero-free background handling. | **RESOLVED LOCALLY** (`1.000` cardiac GT retention on all `11/11` raw test patients without opening any `_gt` file; see [PREPROCESSING_VALIDATION_REPORT.md](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/PREPROCESSING_VALIDATION_REPORT.md)). | Full-cohort array SHA-256 dedup run once all `470` raw NIfTIs are staged on Kaggle/local scratch. |
| **Blocker 2:** Unfrozen Splits & Phase 4 Test Leakage | `B0L3Y2` (`TEST_UNSEEN_VENDOR`) and `36` other subjects inspected in Phase 4; `3` GE cases missing from `viennh2012`; ACDC official `testing/` frame indices unjoined. | Audited all `525` cohorts (`470` eligible + `55` excluded); verified `0` overlaps, `0` `ED==ES` collisions, `0` biometric/slice/volume duplicates; joined ACDC `test.csv`; stratified `DEV_SEEN_POOL (155)` into `4` balanced folds; froze [FINAL_COHORT_MANIFEST.csv](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/FINAL_COHORT_MANIFEST.csv) with SHA-256 & explicit exposure flags. | **RESOLVED LOCALLY** (`0` missing fields, `0` overlaps, `SHA-256: 6651b514efbd2a2383c90b56fd10a10a85623f8ee31b4930a59ef297c558b9bc`, verified live in `test_02`, `test_09_10`). | Pre-registered reporting of both full (`N=54/90/122`) and untouched sensitivity slices. |
| **Blocker 3:** Unverified Kaggle T4 GPU Readiness & Static Smoke Tests | `Kaggle_Smoke_Test.ipynb` unexecuted; contains timer/memory bugs & HF GT-cropped downloads; `pytest` only checked JSON/CSV files. | Profiled `C01`, `C02`, `C03` live on CPU using real mask-free raw samples ([GPU_BENCHMARK.csv](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/GPU_BENCHMARK.csv)); audited every line of [Kaggle_Smoke_Test.ipynb](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/Kaggle_Smoke_Test.ipynb) & [requirements.txt](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/requirements.txt); wrote & executed live behavioral verification suite ([tests/test_remediation_live.py](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/tests/test_remediation_live.py)). | **LOCAL CPU RESOLVED (`11/11` tests pass)**; **T4 CUDA REMAINS BLOCKED LOCALLY** (`cuda_available=False`, Driver `419.72`). | **Mandatory user run on Kaggle Tesla T4** using corrected smoke notebook before launching `E01–E07`. |

---

## 1. Blocker 1 Resolution — Mask-Free Raw MRI Ingestion & Header Remediation

- Full raw sample diagnostics, licensing assessment, and per-patient measurements are documented in [PREPROCESSING_VALIDATION_REPORT.md](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/PREPROCESSING_VALIDATION_REPORT.md).
- **Important Spec Update for Student Implementation:** Line 28 of the earlier [MANUAL_IMPLEMENTATION_GUIDE.md](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/MANUAL_IMPLEMENTATION_GUIDE.md) suggested reading header zooms *after* `nib.as_closest_canonical(img)` and normalizing `v > 0`. Live testing proved **both fail on raw CREATIS ACDC**:
  1. Student `src/data/preprocessing.py` **must** read `orig_zooms = im.header.get_zooms()[:3]` *before* `ornt_transform` and map `ras_zooms[int(xfm[in_ax, 0])] = orig_zooms[in_ax]`.
  2. Intensity foreground filtering **must** threshold `out > out.min() + 1e-6` with finite fallback because ACDC `patient041`/`patient081` have `raw min = 3.0`.
  3. Physical isotropic resampling onto a **`256^3 mm` FOV (`4.0 mm` at `64^3`; `2.6667 mm` at `96^3`)** with centered geometric crop/zero-pad preserves `100.0%` of manual LV/MYO/RV masks across all `11/11` tested raw patients (`6 M&Ms + 5 ACDC`) while maintaining zero GT mask access (`spy_loader` verified).

---

## 2. Blocker 2 Resolution — Frozen Splits, Exposure Policy & SHA-256 Reconciliation

### 2.1 Authoritative Frozen Partition Reconciliation (`470` Eligible + `55` Excluded = `525`)

Verified from [FINAL_COHORT_MANIFEST.csv](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/FINAL_COHORT_MANIFEST.csv) (`full_file_sha256: 6651b514efbd2a2383c90b56fd10a10a85623f8ee31b4930a59ef297c558b9bc`, `eligible_rows_sha256: 3fdaaecbd6add29aa9ea11dbcfe10a7de8a724d43aa30c33926685545720f47f`):

| Frozen Partition | Total `N` | Core Pathology / Breakdown | Vendor / Center Composition | Pairwise PID Overlap | Phase-4 Pixel-Exposed (`untouched_pixel_slice`) | Phase-5 Header-Only Checked (`untouched_strict`) | Partition PID-List SHA-256 (`[:16]`) |
|---|---:|---|---|---|---|---|---|
| **`DEV_SEEN_POOL`** | **155** | `DCM 60, HCM 53, NOR 42` | Siemens C1 (`71`), Philips C2/C3 (`84`) | `0` | `14` (`141` untouched) | `0` (`141` strict) | `f97dfd821dfc8470` |
| **`TEST_SEEN`** | **49** | `DCM 28, HCM 9, NOR 12` | Siemens C1 (`12`), Philips C2/C3 (`37`) | `0` | **`0` (`49` untouched — 100%)** | **`0` (`49` strict — 100%)** | `1ec2648ddbac53c4` |
| **`TEST_UNSEEN_VENDOR`** | **54** | `DCM 9, HCM 20, NOR 25` | Canon C5 (`38`), GE C4 (`16`) *(incl. `C8J7L5`, `E3F5U2`)* | `0` | `10` (`9` val + `B0L3Y2`; `44` untouched) | `2` (`C8J7L5, E3F5U2`; `42` strict) | `f62bd7afaca050a6` |
| **`EXT_ACDC_CORE`** | **90** | `DCM 30, HCM 30, NOR 30` | Siemens Dijon (`60` train, `30` test) | `0` | `9` (`81` untouched; `+30` official test untouched) | `0` (`81` strict) | `42e0b900caf22992` |
| **`OOD_NOVEL_PATH`** | **122** | `MINF 30, RV 30, Other 25, ARV 15, HHD 15, IHD 4, LVNC 2, AHS 1` | M&Ms C1–C5 (`62`), ACDC Dijon (`60`) | `0` | `4` (`118` untouched) | `1` (`C8O0P2`; `117` strict) | `06373b914b895482` |
| **`EXCLUDED`** | **55** | `30` withheld challenge + `25` unlabeled (`ED=0,ES=0`) | GE C4 (`25`), Restricted (`30`) | `—` | `0` | `0` | `a64ebc1aa59dbdb6` |

- **DEV 4-Fold Stratified Split Stability (`cv_fold_4_dev`, seed `42`):** Partitioned inside `DEV_SEEN_POOL` ONLY (`N=155` -> **`39 / 39 / 39 / 38`** patients):
  - Per fold pathology (`DCM/HCM/NOR`): Fold 0 (`16/13/10`), Fold 1 (`15/13/11`), Fold 2 (`14/14/11`), Fold 3 (`15/13/10`).
  - Per fold vendor (`Philips/Siemens`): Fold 0 (`21/18`), Fold 1 (`21/18`), Fold 2 (`21/18`), Fold 3 (`21/17`).
- **Pre-Registered Exposure & Evaluation Policy (Zero Post-Hoc Re-Splitting):**
  1. All `37` Phase-4 exposed cases (`14` Dev, `9` Unseen-Val, `1` Unseen-Test `B0L3Y2`, `9` ACDC Core train, `4` ACDC OOD train) remain **permanently flagged** (`phase4_sample_exposed=True`); none are relabeled untouched. None were used to select hyperparameters or fit model weights beyond Phase 4 smoke `C=0.1` check inside M&Ms dev.
  2. All `11` Phase-5 raw full-volume validations (`A2N8V0, A3B7E5, A0S9V9, A1O8Z3, A1D9Z7, A1D0Q7, patient001, patient021, patient041, patient061, patient081`) were deliberately selected strictly from **already Phase-4 exposed patients** (`0` new test patients touched pixel-wise in Phase 5!). Three `ED=24` GE volumes (`C8J7L5, C8O0P2, E3F5U2`) underwent header/frame bounds inspection only (`PHASE5_RAW_HEADER_BOUNDS_CHECK_ONLY`) without viewing classification outcomes or fitting weights.
  3. **Dual Reporting Mandate:** Primary tables report the full locked partitions (`TEST_SEEN N=49`, `TEST_UNSEEN_VENDOR N=54`, `EXT_ACDC_CORE N=90`, `OOD_NOVEL_PATH N=122`), **paired with mandatory sensitivity slices** on untouched subsets (`TEST_UNSEEN_VENDOR N=44 / 42 strict`, `EXT_ACDC_CORE N=81 / official_test N=30`, `OOD_NOVEL_PATH N=118 / 117 strict`), alongside explicit citation of Triad 2026's reported registration benchmark on ACDC.

---

## 3. Blocker 3 Resolution — Candidate Profiling & `Kaggle_Smoke_Test.ipynb` Audit

### 3.1 Live Local CPU Candidate Profiling (`C01`, `C02`, `C03` on Real Mask-Free Raw Volumes)

Isolated per-candidate subprocess runs (`scratch/profile_c01_c02_c03.py`, appended to [GPU_BENCHMARK.csv](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/GPU_BENCHMARK.csv) with original Phase 4 baseline rows preserved verbatim):

| Candidate | Backbone & Input Shape | Params | Strict Load | Feature Dim | `B=1` / `B=4` Finite | Repeat Max Diff | `B=1` CPU Latency | `B=4` CPU Latency | Host Peak RSS | Kaggle T4 GPU Status |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---|
| **`C01`** | `Triad-SwinB-SimMIM` `64^3` | `18,637,362` | `<All keys matched>` | `1488` | True / True | `0.0` | `4.4160s` | `10.8127s` (`2.70s/vol`) | `2561.29 MB` | **BLOCKED (T4 Pending)** |
| **`C02`** | `Triad-SwinB-SimMIM` `96^3` | `18,637,362` | `<All keys matched>` | `1488` | True / True | `0.0` | `4.4477s` | `34.1184s` (`8.53s/vol`) | **`4872.95 MB`** | **BLOCKED (T4 VRAM risk check req'd)** |
| **`C03`** | `Triad-PlainConvUNet-SimMIM` `64^3` | `14,025,120` | `<All keys matched>` | `1120` | True / True | `0.0` | `0.7390s` | `2.1851s` (`0.55s/vol`) | `1140.50 MB` | **BLOCKED (T4 Pending)** |

*Operational Warning:* `C02` (`96^3`, `B=4`) spiked CPU host peak RSS to **`4,872.95 MB`**. On Kaggle T4 (`16 GB` VRAM), feature extraction for `C02` should be benchmarked with `B=1` / `B=2` before approving `C02` for full-cohort `96^3` ablation (`E05`).

### 3.2 Complete Audit of Manual Fixes Required for `Kaggle_Smoke_Test.ipynb`

Inspection of [Kaggle_Smoke_Test.ipynb](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/Kaggle_Smoke_Test.ipynb) and [requirements.txt](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/requirements.txt) identified **eight concrete defects** that the researcher must fix manually before running on Kaggle T4 (original notebook preserved untouched per Phase 0–4 archival policy):
1. **CPU Dependency Pins (`requirements.txt` lines 4–5):** Contains `torch==2.15.0+cpu` and `torchvision==0.29.2+cpu`. Never `pip install -r requirements.txt` on Kaggle! Use Kaggle's preinstalled CUDA PyTorch and create/use a GPU-safe `requirements-kaggle.txt` excluding `torch`/`torchvision` and pinning `monai==1.6.2 dynamic-network-architectures==0.4.4 timm==1.0.22 einops==0.8.2 nibabel==5.5.0`.
2. **Data Source Defect (`Kaggle_Smoke_Test.ipynb` lines 99–105):** Still downloads from GT-cropped `viennh2012/cardiac_cine_mnms`. Must be replaced with uncropped `zhuyinheng/mnms` + UB `211230` CSV (ephemeral `/kaggle/working`, never public Kaggle dataset) and CREATIS ACDC Girder.
3. **3D/4D Input & Spacing Bug (lines 130–136):** `preprocess()` fails on 4D raw volumes (`zoom` expects 3D) and uses `nib.as_closest_canonical` before spacing read. Must splice explicit `data[..., ed_or_es_idx]` and implement `load_ras_preserving_zooms` + `256^3 mm` physical resampling.
4. **Empty / Zero-Free Foreground Crash Risk (line 133):** `v[(np.isfinite(v)) & (v > 0)]` fails on all-zero or negative normalized volumes and lacks `min + 1e-6` guard for ACDC zero-free volumes (`min=3.0`).
5. **Peak VRAM Reset Placement (line 140):** `torch.cuda.reset_peak_memory_stats(device)` is called **before** the warmup call (line 142) instead of **between warmup and the timed benchmark**. Must reset peak memory stats *after* warmup + `torch.cuda.empty_cache()`, and record both `max_memory_allocated() / (1024**2)` and `max_memory_reserved() / (1024**2)` (MiB).
6. **Missing Pre-Timer GPU Synchronization (line 143):** `t0 = time.perf_counter()` starts **without** `torch.cuda.synchronize(device)` after warmup, causing asynchronous warmup kernels to pollute measured latency. Must synchronize *both* before `t0` and before `time.perf_counter() - t0`.
7. **Incomplete Candidate Coverage (`C02`, `C03`, `B=4`):** Tests only `C01 (B=1)`; must benchmark `C01 (64^3)`, `C02 (96^3, B=1/B=2)`, and `C03 (PlainConvUNet 64^3)` separately.
8. **Unverified Mixed-Precision Numerical Drift (lines 141, 144, 165):** Wraps Swin-B in `torch.amp.autocast('cuda')` without asserting `NaN/Inf == 0` and comparing cosine similarity / max feature diff vs `FP32` (3D LayerNorm & Softmax under `fp16` on T4 must be verified `< 1e-2` relative diff or run extraction in `FP32`).

---

## 4. Course Integrity & Spec Compliance Statement

- Zero production/assignment code was generated under `src/` or `configs/`. Only verified audit scripts in artifact `scratch/`, authoritative manifests/reports at project root, and authorized live verification tests in [tests/test_remediation_live.py](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/tests/test_remediation_live.py) were written.
