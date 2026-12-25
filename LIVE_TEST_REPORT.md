# Live Behavioral Verification Test Report

**Date:** 2026-12-07  
**Environment:** Local Windows 10, CPU-only (`torch==2.15.0+cpu`, `cuda_available=False`, NVIDIA Driver `419.72` too old for CUDA 12/13; Python `3.12.13`, `pytest==9.2.0`, `monai==1.6.2`, `nibabel==5.5.0`)  
**Suite Executed:** `.\.venv\Scripts\python.exe -m pytest -v --durations=0 tests/test_remediation_live.py tests/test_phase4_smoke.py`

---

## 1. Audit of Pre-Existing Phase 4 Verification Artifacts

Inspecting pre-existing [tests/test_phase4_smoke.py](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/tests/test_phase4_smoke.py) and [scripts/smoke_test_phase4.py](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/scripts/smoke_test_phase4.py) identified four verification gaps resolved by our new live suite:
1. **Static JSON/CSV Checks Only:** `tests/test_phase4_smoke.py` (`3` tests) only read pre-written JSON/CSV files (`CHECKPOINT_VALIDATION.json`, `SMOKE_TEST_RESULTS.json`, `DATA_MANIFEST.csv`, `GPU_BENCHMARK.csv`) without invoking `nibabel`, `TriadHead`, `get_Plain_nnUNet`, optimizer backward passes, or split guards live.
2. **GT-Cropped Inputs & Middle-Frame Slicing:** `scripts/smoke_test_phase4.py` read GT-LV-cropped volumes from `mnms_sample` and defaulted 4D arrays to `vol[..., vol.shape[-1] // 2]` instead of explicit ED/ES indices.
3. **Header Spacing Corruption on ACDC (`as_closest_canonical`):** Calling `nib.as_closest_canonical(img)` before reading spacing erases CREATIS ACDC `pixdim` down to `(1.0, 1.0, 1.0)` because CREATIS ACDC stores `sform_code=2` with unit-norm `sform` columns.
4. **No Mask-Open Guard or Calibration Leakage Check:** No runtime test verified zero `*_gt.nii.gz` file opens or validation-only `T`-scaling isolation.

---

## 2. Iterative Defect Caught During Live Execution

On initial live execution (`task-768`), **`10 passed, 1 failed`**:
- **`FAILED tests/test_remediation_live.py::test_02_ed_es_indexing_bounds_and_conventions`** (`105.97s`) caught a genuine bug in manifest generation v1 (`scratch/freeze_manifest.py`): merging only `data/raw/acdc_sample/train.csv` left all `50` official CREATIS ACDC testing patients (`patient101..patient150`) with `ed_frame_index == es_frame_index == "NA"`.
- **Resolution:** Updated `scratch/freeze_manifest.py` to merge both `train.csv` and `test.csv`, strengthened `test_02` to assert `(eligible["ed_frame_index"] != "NA").all()`, regenerated [FINAL_COHORT_MANIFEST.csv](file:///d:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/FINAL_COHORT_MANIFEST.csv) (`SHA-256: 6651b514efbd2a2383c90b56fd10a10a85623f8ee31b4930a59ef297c558b9bc`), and re-ran the full suite.

---

## 3. Final Executed Test Matrix (`11/11 PASSED` on Local CPU)

**Final Run Result (`task-789`):** `11 passed in 117.83s (0:01:57)` (`0 failed, 0 skipped`).

| Test Function (`pytest`) | Task 4 Requirement(s) Covered | Live Behavioral Assertions Executed | Observed Duration | Status |
|---|---|---|---:|---|
| `test_01_raw_3d_and_4d_nifti_loading_and_phase_separation` | Item 1: Load genuine raw 3D & 4D NIfTI volumes | Loads raw 4D M&Ms `A3B7E5` (`PIR -> RAS (10, 320, 320)`), raw 3D ACDC `patient001` (`(216, 256, 10)`), verifies `ras_zooms` & `mean(|ED - ES|) > 0.5` | `2.44s` | **PASSED** |
| `test_02_ed_es_indexing_bounds_and_conventions` | Item 2: ED & ES indexing + bounds | Verifies all `470` eligible manifest rows have non-`NA`, `ED != ES` frames, M&Ms `0-based`, ACDC `1-based`, and out-of-bounds frame `25` on 25-frame GE `C8J7L5` raises `IndexError` | `1.71s` | **PASSED** |
| `test_03_mask_free_preprocessing_spies_spacing_and_edge_cases` | Item 3: Mask-free preprocessing without GT reads & edge cases | Wraps `nib.load` via runtime spy (`0` `_gt` files opened), proves `as_closest_canonical` wipes ACDC `patient041` zooms to `(1,1,1)` while our code preserves `(1.7857, 1.7857, 10.0)`, handles zero-free (`min=3.0`) & zero/NaN edge inputs cleanly | `0.76s` | **PASSED** |
| `test_04_candidate_configurations_valid_dims_and_all_checkpoints_strict` | Items 4 & 6: Valid `C01–C03` dims & strict checkpoint loads | Verifies SHA-256 + `strict=True` (`<All keys matched successfully>`) on all `4` checkpoints and live forward shapes `(1, 1488)` at `64^3` & `96^3` (`TriadHead`) and `(1, 1120)` at `64^3` (`get_Plain_nnUNet`) | `27.44s` | **PASSED** |
| `test_05_06_real_volume_forward_determinism_and_phase_discrimination` | Items 5 & 6: Deterministic extraction & real encoder forward pass | Extracts `Triad-SwinB-SimMIM` features twice on raw preprocessed `A2N8V0` (`max_abs_diff == 0.0`) and verifies non-zero finite ED vs ES discrimination (`> 1e-4`) | `11.03s` | **PASSED** |
| `test_07_08_12_frozen_invariance_head_backward_and_reload_equivalence` | Items 7, 8 & 12: Frozen invariance, head backprop & reload equiv. | Trains `LayerNorm+Linear` for `15` AdamW steps on real extracted `(ED, ES, ES-ED)` features of `6` M&Ms raw patients (`losses[-1] < losses[0]`, `grad != 0`, `encoder grad == None`, `max_enc_delta == 0.0`, `reload logits max diff == 0.0`) | `50.97s` | **PASSED** |
| `test_09_10_manifest_freeze_hash_and_partition_isolation` | Items 9 & 10: Cache integrity, manifest SHA-256 & split isolation | Verifies `525` total / `470` eligible rows, exact partition counts (`155/49/54/90/122/55`), `0` pairwise PID intersections, `cv_fold_4_dev` restricted strictly to `DEV_SEEN_POOL`, `B0L3Y2` still flagged exposed, live SHA-256 match (`6651b514ef...`), and byte-tamper detection on `.npz` cache | `0.10s` | **PASSED** |
| `test_11_validation_only_calibration_isolation` | Item 11: Validation-only calibration isolation | Fits temperature scaling `T > 0` via `LBFGS` strictly on dev/val logits, proves dramatic `TEST_SEEN` logit perturbations induce `0.0` change in `T*` (`t1 == t2`), and verifies probability simplex invariants | `0.14s` | **PASSED** |
| `tests/test_phase4_smoke.py` (`3` legacy tests) | Preserved Phase 4 artifact integrity checks | `test_checkpoint_validation_exists_and_passes`, `test_smoke_test_results_pass`, `test_manifest_and_benchmark_csv` | `<= 0.02s` | **PASSED** |

> **Honest Scope Caveat:** All `11` tests above ran live on **CPU (`torch==2.15.0+cpu`)**. Remote CUDA kernel correctness, `torch.amp.autocast('cuda')` FP16/BF16 numerical stability, and Kaggle T4 peak VRAM remain **UNVERIFIED / BLOCKED** until executed on Kaggle GPU.
