# Independent Audit of Phase 0–4 Project Artifacts

**Audit Date:** 2026-12-06  
**Reviewer Role:** Independent Senior Medical AI Research Reviewer  
**Scope:** Direct file, checkpoint, manifest, script, notebook, and test verification across all Phase 0–4 outputs without modifying Phase 0–4 artifacts or launching full-scale training.

---

## 1. Executive Summary of Audit Findings

The Phase 0–4 foundation is technically substantive in many respects (isolated `.venv`, pinned unmodified `third_party/Triad` clone, valid official checkpoint downloads, genuine NIfTI inspection, and honest disclosure of local CUDA unavailability). **However, independent verification uncovered five material discrepancies and methodological integrity risks** that must be corrected before Phase 5 approval or full-scale training:

1. **CRITICAL — Ground-Truth LV Segmentation Mask Cropping in Preprocessed Mirrors:** Both `viennh2012/cardiac_cine_mnms` and `mathpluscode/ACDC` originate from `mathpluscode/CineMA`'s preprocessing (`cinema/data/mnms/preprocess.py`, `cinema/data/acdc/preprocess.py`), which center-crops every `192×192` short-axis slice using the **ground-truth End-Diastolic Left Ventricle segmentation bounding box (`ed_label == LV_LABEL`)** — information **unavailable at prospective inference time**.
2. **HIGH — Phase 4 Dev Sample Split Contamination Misstated:** `data/raw/mnms_sample/sample_manifest.csv` (`24` patients) contains **`1` official `test` patient (`B0L3Y2`) and `9` official `val` patients** alongside `14` `train` patients, yet `SMOKE_TEST_RESULTS.json` and `FEASIBILITY_REPORT.md` falsely describe this subset as *"M&Ms dev subset (unseen test set untouched)"*.
3. **MODERATE — Static-Only `pytest` Verification:** `tests/test_phase4_smoke.py` asserts JSON/CSV string fields previously written by `scripts/smoke_test_phase4.py` rather than executing live preprocessing or forward-pass tests.
4. **MODERATE — Overstated Zero-Overlap Claim on Pretraining Exposure:** `PRETRAINING_OVERLAP_AUDIT.md` claims *"Confirmed Independent — 0% overlap"* for ACDC and M&Ms without noting that **ACDC (`150` patients) was explicitly used for out-of-domain registration evaluation in Triad (`PMC13195526`, Table 1 & Sec. 4.3.1)** and that Triad-129K's Appendix A states `36` datasets while Table A.2 lists `34` without a patient/series manifest.
5. **LOW/MODERATE — Internal Reporting Discrepancies & Kaggle Script Gaps:** Reported CPU latency and RSS vary between `GPU_BENCHMARK.csv` (`3.2991 s`) and `SMOKE_TEST_RESULTS.json` (`13.6117 s` for dual forward calls), `PROJECT_PLAN.md` still shows Phases 1–3 as `IN PROGRESS` / Phase 4 `PENDING`, and `Kaggle_Smoke_Test.ipynb` lacks a CUDA peak-memory reset immediately before the timed inference pass, lacks `96^3`/`PlainConvUNet` checks, and fails if Kaggle Internet is off.

---

## 2. Verification of Checkpoints, Architectures, and Feature Dimensions

All 4 files in `checkpoints/` were independently hashed (SHA-256) and loaded directly into `TriadHead` and `get_Plain_nnUNet` from `third_party/Triad/QuickStart.py` (`commit d05cc1d2412e7a733a5b72287033d75ed13d6d11`).

| Checkpoint File | Size (Bytes) | Independently Recomputed SHA-256 | Architecture Class | `nn.Parameter` Count | `nn.Buffer` Count | Serialized Elements (`state_dict`) | Strict Load Result | Verified Feature Dims (Concat / Last) |
|---|---:|---|---|---:|---:|---:|---|---|
| `Triad-SwinB-SimMIM.pth` | `82,125,944` | `d4dd7fcb510b886ac15094ea129cefad5718476935617db158b144f0b6d21922` | `TriadHead` (`SwinViT`, `use_v2=True`) | `18,637,362` | `941,192` | `19,578,554` (`134` tensors, `backbone.*`) | `<All keys matched successfully>` | `1,488` / `768` |
| `Triad-SwinB-MAE.pth` | `82,123,278` | `1b184cd9ffd9a43a105be3c51382377d96159dc38e9380309a387afee286243c` | `TriadHead` (`SwinViT`, `use_v2=True`) | `18,637,362` | `941,192` | `19,578,554` (`134` tensors, `backbone.*`) | `<All keys matched successfully>` | `1,488` / `768` |
| `Triad-PlainConvUNet-SimMIM.pth` | `56,123,150` | `86e21efba811f09942b02b9cd8b27f1b800dc08adb24985627c37ed7b2f9d9db` | `PlainConvUNet` (`PlainConvEncoder`) | `14,025,120` | `0` | `28,050,240` (`96` tensors, `encoder.*`; `14,025,120` unique `data_ptr`s) | `<All keys matched successfully>` | `1,120` / `320` |
| `Triad-PlainConvUNet-MAE.pth` | `56,122,358` | `bb0df9d7ba86ef10ed4bf0c216f8c696f38f4487772d16849350939299e100e5` | `PlainConvUNet` (`PlainConvEncoder`) | `14,025,120` | `0` | `28,050,240` (`96` tensors, `encoder.*`; `14,025,120` unique `data_ptr`s) | `<All keys matched successfully>` | `1,120` / `320` |

### Key Architectural Observations Verified Directly
- **`Swin-B` Buffer Accounting:** `CHECKPOINT_VALIDATION.json` accurately reported `18,637,362` `nn.Parameter`s, and the extra `941,192` tensor elements serialized in the `.pth` (`19,578,554` total) are non-learnable `relative_position_index` buffers.
- **`PlainConvUNet` Alias Accounting:** `CHECKPOINT_COMPARISON.md` accurately explained the `28,050,240` serialized count: `14,025,120` elements reside under `convs.*.conv/norm.*` and alias identically (`data_ptr` unique count = `14,025,120`) under `convs.*.all_modules.*`.
- **Stage Feature Shapes Verified:** Swin-B stages `[48, 96, 192, 384, 768]` sum to `1,488`, yielding `4,464` dims for `[ED, ES, ES - ED]` in `scripts/smoke_test_phase4.py`. PlainConvUNet stages `[32, 64, 128, 256, 320, 320]` sum to `1,120`.
- **Paper vs. Code Discrepancy Confirmed:** Triad (*MedIA* 2026, Sec. 2.2.2) states the two-layer classification head pools the **last encoder layer** (`768-d`), whereas `third_party/Triad/QuickStart.py` (`forward_encs`) pools and concatenates **all 5 stages** (`1,488-d`).
- **Checkpoint License Clarification:** `third_party/Triad/README.md` displays an MIT badge, **but no standalone `LICENSE` file exists in `third_party/Triad`**, and individual scripts (`main_pretrain.py`, `engine_pretrain.py`, `util/misc.py`, `util/lr_sched.py`) carry Meta Platforms, Inc. attribution alongside `MONAI` and `dynamic-network-architectures` (Apache-2.0) dependencies.

---

## 3. Audit of Executed Tests, Data Splits, Normalization, and Reproducibility

### 3.1 Verification of `scripts/smoke_test_phase4.py` and `tests/test_phase4_smoke.py`
- **Actual Code Inspected:** `scripts/smoke_test_phase4.py` (314 lines) executes 16 local checks on CPU (`torch==2.15.0+cpu`, Python `3.12.13`) and writes `CHECKPOINT_VALIDATION.json` and `SMOKE_TEST_RESULTS.json`.
- **Pytest Gap:** `tests/test_phase4_smoke.py` (42 lines) ONLY checks JSON/CSV schemas (`test_checkpoint_validation_exists_and_passes`, `test_smoke_test_results_pass`, `test_manifest_and_benchmark_csv`); running `pytest` does **NOT** verify PyTorch forward execution, NIfTI orientation correction, or loss decrease at test time.
- **CPU Benchmark Discrepancy:**
  - `GPU_BENCHMARK.csv` reports `Triad-SwinB-SimMIM` at `1×1×64×64×64` warm latency = **`3.2991 s`** (`cpu_peak_rss_mb = 1067.96`) and `1×1×96×96×96` = **`8.8039 s`** (`1985.21 MB`), and `PlainConvUNet` `64^3` = **`0.8464 s`**.
  - `SMOKE_TEST_RESULTS.json` reports `14_warm_inference_sec_64 = 13.6117 s` because `scripts/smoke_test_phase4.py` (lines 188–189) timed **`encoder(x_64)` + `encoder.backbone.swinViT(x_64)` sequentially** after a prior single `encoder(x_64)` call (`1206.11 MB` peak RSS), and `250.088 s` (~`5.21 s/volume`) across 48 volumes on 4-core CPU.
- **Head-Training Procedure & Determinism Check:**
  - Head architecture: `nn.Sequential(nn.LayerNorm(4464), nn.Linear(4464, 3))`, 25 AdamW steps (`lr=1e-3`, `weight_decay=1e-2`) trained on all 24 sample patients simultaneously (`X_pair`, shape `(24, 4464)`).
  - Independent read-only reproduction confirmed: exact `0.0` determinism diff, exact `0.0` encoder weight delta, exact `0.0` reload diff, and **exact reproduction of `4fold_cv_accuracy = 0.6250` and `4fold_cv_balanced_accuracy = 0.6250` (`15/24`)**. Note that the 25-step head loss trajectory (`1.14212 -> 0.16590` in `SMOKE_TEST_RESULTS.json` vs `1.15888 -> 0.17457` when `validate_all_checkpoints()` was skipped before `nn.Linear` initialization) is sensitive to PyTorch global RNG advancement unless `set_seed()` is reset immediately before head initialization.

### 3.2 Preprocessing Normalization & Cross-Patient Leakage Audit
- **`preprocess_mri_volume` (`scripts/smoke_test_phase4.py` lines 73–107):** Single-volume operation (`nib.as_closest_canonical` -> take mid-frame if 4D -> `[0.5, 99.5]` percentile clip over finite `vol > 0` voxels -> min-max scale `[0, 1]` -> trilinear `scipy.ndimage.zoom`). Computes zero statistics across patients -> **no validation/test normalization leakage**. *(Minor behavioral difference from `third_party/Triad/datasets_three_d.py` `_robust_minmax_foreground`, which computes percentiles over all finite voxels including background zeros.)*
- **4-Fold CV Methodology (`scripts/smoke_test_phase4.py` lines 253–260):** Uses `StratifiedKFold(n_splits=4, shuffle=True, random_state=42)` with `StandardScaler` **fitted strictly inside each training fold** (`sc.fit_transform(X_np[tr])`) before `LogisticRegression(C=0.1, max_iter=1000, random_state=42)`. -> **Zero fold-level feature-scaling leakage.**

### 3.3 CRITICAL AUDIT FINDING — Sample Split Contamination
`DATASET_DOWNLOAD_SCRIPT.py` (`--mode sample`, lines 75–85) pooled M&Ms `train + val + test` before sampling 8 patients per class (`NOR`, `DCM`, `HCM`) across all 4 vendors (`Siemens, Philips, GE, Canon`). Because **Vendors C (`GE`) and D (`Canon`) exist only in `val` and `test`**, the resulting `24`-patient `data/raw/mnms_sample/sample_manifest.csv` includes:
- **`14` official `train` patients** (`Siemens`, `Philips`)
- **`9` official `val` patients** (`D2U0V0`, `D7M8P9`, `D1S5T8`, `F6J9L9`, `C5L0R0`, `K5M7V5`, `K3R0Y7`, `J6M5O2`, `N2O7U5` across `GE` & `Canon`)
- **`1` official `test` patient (`B0L3Y2`, `GE`, Center 4, `HCM`)**

Consequently, `SMOKE_TEST_RESULTS.json` line 69 (`"unseen test set untouched"`) and `FEASIBILITY_REPORT.md` line 29 (`"full test cohorts untouched"`) are **factually inaccurate**. Additionally, the `13` downloaded `acdc_sample` patients are all from ACDC's `official_split == train` (`NOR: 3, DCM: 3, HCM: 3, MINF: 2, RV: 2`). While no downstream `RPM-Adapter` hyperparameters were tuned on this smoke test, `B0L3Y2` and the 9 `val` patients had preliminary CV inspection exposure.

---

## 4. Verified Results vs. Unverified or Inaccurate Claims Matrix

| Reported Claim / Artifact | Audit Verdict | Evidence & Required Correction |
|---|---|---|
| Local environment: Windows 11, Python `3.12.13`, `.venv` isolated, Driver `419.72`, `torch==2.15.0+cpu` | **VERIFIED** | Matches `.venv` runtime execution and `ENVIRONMENT_AUDIT.md`. |
| All 4 Triad checkpoints downloaded, SHA-256 verified, `strict=True` loaded (`18,637,362` / `14,025,120` params) | **VERIFIED** | Independently recomputed SHA-256 and `QuickStart.py` parameter/buffer counts match 100%. |
| Determinism (`0.0`), frozen invariance (`0.0`), reload diff (`0.0`), 4-fold CV `0.625` BAcc on 24 sample patients | **VERIFIED (WITH CAVEATS)** | Metric (`0.625`, `15/24`) independently reproduced; head init RNG shifts slightly unless re-seeded; 24-patient slice mixes `train/val/test`. |
| *"unseen test set untouched"* in `SMOKE_TEST_RESULTS.json` & `FEASIBILITY_REPORT.md` | **REFUTED / INACCURATE** | `sample_manifest.csv` contains 9 `val` + 1 `test` patient (`B0L3Y2`) due to `--mode sample` vendor-balanced sampling. |
| `pytest tests/test_phase4_smoke.py` verifies live inference (`3 passed`) | **MISLEADING / PARTIAL** | `test_phase4_smoke.py` parses static JSON/CSV files only; live PyTorch checks reside only in `scripts/smoke_test_phase4.py`. |
| *"CONFIRMED INDEPENDENT — 0% overlap"* between Triad and M&Ms / ACDC (`PRETRAINING_OVERLAP_AUDIT.md`) | **OVERSTATED / REQUIRES QUALIFICATION** | Triad (*MedIA* 2026, Table 1 & Sec. 4.3.1) explicitly evaluated **ACDC (150 patients)** for OOD registration, and Triad-129K lacks a patient-ID manifest (`34` vs `36` cohort count nuance). |
| Preprocessed HF NIfTIs (`viennh2012/cardiac_cine_mnms`, `mathpluscode/ACDC`) ready for clinical classification inference | **CRITICAL METHODOLOGICAL FLAW** | Both HF mirrors were cropped to `192×192` centered on **ground-truth ED LV segmentation masks**, which do not exist at real clinical test time. |
| Kaggle T4 GPU VRAM (`torch.cuda.max_memory_allocated`) & GPU runtime speed | **UNVERIFIED (UNEXECUTED)** | Properly disclosed as pending in `GO_NO_GO_DECISION.md` and `Kaggle_Smoke_Test.ipynb` (`execution_count: null`). |
| `PROJECT_PLAN.md` status tracking | **STALE / INCONSISTENT** | Lists Phase 1–3 `IN PROGRESS` / Phase 4 `PENDING`, conflicting with `PROJECT_STATUS.md`. |
