# Mask-Free Raw MRI Preprocessing Validation Report

**Date:** 2026-12-07  
**Status:** **VERIFIED ON REPRESENTATIVE RAW M&Ms & ACDC VOLUMES (LOCAL CPU)**  
**Goal:** Resolve Task 1 (remove ground-truth LV segmentation mask dependency present in `viennh2012/cardiac_cine_mnms` and `mathpluscode/ACDC` while preserving canonical cardiac anatomy and physical geometry).

---

## 1. Authorized Raw Data Sources, Licensing, and Kaggle Policy

| Cohort | Authorized Uncropped Raw Source | Diagnostic Label Provenance | Frame Index Convention | License / Kaggle Processing Policy |
|---|---|---|---|---|
| **M&Ms** (`345` Public OpenDataset; `290` eligible `NOR/DCM/HCM` + Near-OOD) | UB M&Ms OpenDataset (`zhuyinheng/mnms` raw 4D `*_sa.nii.gz`, uncropped) | Official UB `211230_M&Ms_Dataset_information_diagnosis_opendataset.csv` (`Pathology`, `Vendor`, `Centre`, `ED`, `ES`) | **0-based** temporal index into 4D `[X, Y, Z, T]` (`C8J7L5`, `C8O0P2`, `E3F5U2` verified `ED=24 < T=25`) | Non-commercial academic research DUA restricting third-party redistribution: process into ephemeral runtime scratch; **do NOT mirror raw volumes publicly on Kaggle**. Obtain UB approval before any private Kaggle upload or upload only extracted anonymous features. |
| **ACDC** (`150` Official `training` 100 + `testing` 50) | Official CREATIS Girder API (`folder/637218e573e9f0047faa00fc`, uncropped 3D `_frameXX.nii.gz` & 4D) | Official `Info.cfg` (`Group`, `ED`, `ES`) inside each CREATIS `training/` and released `testing/` folder | **1-based** frame numbers matching `*_frameXX.nii.gz` | **`CC BY-NC-SA 4.0`**: private Kaggle storage or ephemeral direct Girder streaming inside Kaggle notebooks is **permitted** for non-commercial academic compute with mandatory attribution ([Bernard et al., IEEE TMI 2018](https://doi.org/10.1109/tmi.2018.2837502)). |

> **Strict Policy Change:** Ground-truth-LV-cropped Hugging Face mirrors (`viennh2012/cardiac_cine_mnms` and `mathpluscode/ACDC`) are **banned** from primary experiments (`E01–E07`) and restricted solely to optional reference discussion alongside `CineMA`.

---

## 2. Critical Technical Defects Discovered & Remediated on Raw NIfTIs

1. **CREATIS ACDC Unit-Scale `sform` Header Bug (`nib.as_closest_canonical` Trap):**
   - **Defect Observed:** Raw CREATIS ACDC files (`patient001`, `patient021`, `patient041`, `patient061`, `patient081`) encode `sform_code=2, qform_code=0` with unit-norm `sform` columns (`[1.0, 1.0, 1.0]`), triggering SimpleITK warning *"has unexpected scales in sform"*, while true physical voxel spacings live in `pixdim[1:4]` (`im.header.get_zooms()[:3]`, e.g., `[1.5625, 1.5625, 10.0]` or `[1.6518, 1.6518, 5.0]`). Calling `nib.as_closest_canonical(im).header.get_zooms()` overwrites `pixdim` with `(1.0, 1.0, 1.0)`, introducing up to **`10x` physical slice-thickness distortion**!
   - **Verified Fix:** Read `orig_zooms = im.header.get_zooms()[:3]` **before** any reorientation, compute `xfm = nib.orientations.ornt_transform(io_orientation(im.affine), axcodes2ornt(('R','A','S')))`, and map spacings forward cleanly (`ras_zooms[int(xfm[in_ax, 0])] = orig_zooms[in_ax]`).

2. **Axis Permutation Direction on M&Ms Heterogeneous Orientations:**
   - **Defect Caught During Audit:** Raw M&Ms scans exhibit heterogeneous orientations (`LIP`, `PIL`, `PIR`). Indexing `orig_zooms[int(xfm[i, 0])]` instead of `ras_zooms[int(xfm[in_ax, 0])] = orig_zooms[in_ax]` swapped in-plane vs slice spacing (`~10.0 mm` onto `320 px -> 3200 mm`), collapsing GT cardiac retention on M&Ms `A3B7E5` to `0.3493`.
   - **Verified Fix:** Forward axis mapping (`ras_zooms[int(xfm[in_ax, 0])] = orig_zooms[in_ax]`) restored exact physical extents (`[100.0, 378.4, 378.4] mm`) and raised cardiac retention from `0.3493` to **`1.0000` across all 11/11 test patients**.

3. **Zero-Free Background Intensities (`ACDC patient041 / patient081`):**
   - **Observation:** Raw CREATIS volumes `patient041` (`MINF`) and `patient081` (`RV`) contain zero background zeros (`raw min = 3.0`, `nonzero_frac = 1.0`).
   - **Verified Fix:** Robust percentile normalization computes `[0.5, 99.5]` percentiles on `out[np.isfinite(out) & (out > out.min() + 1e-6)]` with fallback to all finite voxels and explicit guards for empty, constant, or `NaN/Inf` inputs.

---

## 3. Authoritative Mask-Free Preprocessing Specification

For every 3D volume (and explicit 0-based `ED` / `ES` frame slice if 4D; **zero `*_gt.nii.gz` files may ever be opened**):
1. **Load & Phase Extract:** Load `.nii.gz` via `nibabel.load`. If `ndim == 4`, index `data[..., frame_idx]` using verified 0-based M&Ms or `(1-based - 1)` ACDC frame index (asserting `0 <= idx < shape[3]` and `ed != es`).
2. **Zoom-Preserving Canonical `RAS`:** Read `orig_zooms = im.header.get_zooms()[:3]` first; reorient volume array to canonical `RAS` via `apply_orientation(data, xfm)`; permute `ras_zooms` using forward mapping `xfm[in_ax, 0]`.
3. **Physical Isotropic Resampling (`256^3 mm` FOV):** Resample trilinearly (`scipy.ndimage.zoom(..., order=1)`) from `ras_zooms` to uniform target voxel spacing `fov_mm / target_shape[i]`:
   - `(4.0, 4.0, 4.0) mm` for `C01` / `C03` (`64 x 64 x 64`)
   - `(2.6667, 2.6667, 2.6667) mm` for `C02` (`96 x 96 x 96`)
   This eliminates aspect-ratio distortion and preserves true short-axis slice proportions (`~60–124 mm` stack fits cleanly inside the `256 mm` FOV).
4. **Mask-Free Centered Crop / Zero-Pad:** Crop large body-wall axes symmetrically around the geometric image midpoint and zero-pad short-axis slab thickness to `target_shape` without consulting any segmentation mask, pathology label, or cohort statistics.
5. **Scan-Level Robust Intensity Scaling:** Clip at `[P_0.5, P_99.5]` within `out[isfinite(out) & (out > out.min() + 1e-6)]` and normalize linearly to `float32` in `[0.0, 1.0]`. Assert `shape`, `dtype == float32`, `isfinite`, `[0, 1]` bounds, and positive variance (returning zero tensor cleanly on corrupt empty volumes).

---

## 4. Representative Raw Sample Verification Results (`11` Patients / `22` ED+ES Volumes)

*(Note: Offline GT segmentation masks were checked **only** after running the mask-free transform to quantify cardiac anatomy coverage; masks are never inputs to preprocessing.)*

| Dataset | PID | Vendor / Pathology | Orig Ax & Shape | Orig -> RAS Zooms (mm) | Physical Extent (mm) | ED Arr SHA-256 (`[:16]`) | ED vs ES MAD (`64^3`) | `out64` `[min, max, mean, std]` | `256mm` Geom GT Ret (`64^3` / `96^3`) | `256mm` FG GT Ret (`64^3`) |
|---|---|---|---|---|---|---|---:|---|---|---|
| **M&Ms** | `A2N8V0` | Siemens / `NOR` | `LIP` `[196,240,11]` | `[1.42,1.42,9.6]` -> `[1.42,9.6,1.42]` | `[277.7, 105.6, 340.0]` | `b847ee34b31070b2` | `0.0078` | `[0, 1, 0.085, 0.170]` | **`1.000` / `1.000`** | `1.000` |
| **M&Ms** | `A3B7E5` | Philips / `NOR` | `PIR` `[320,320,10]` | `[1.18,1.18,10.0]` -> `[10.0,1.18,1.18]` | `[100.0, 378.4, 378.4]` | `fda701ebc45ad11d` | `0.0194` | `[0, 1, 0.138, 0.247]` | **`1.000` / `1.000`** | `1.000` |
| **M&Ms** | `A0S9V9` | Siemens / `DCM` | `PIL` `[216,256,13]` | `[1.33,1.33,9.52]` -> `[9.52,1.33,1.33]` | `[123.8, 286.9, 340.0]` | `7a3c0ff4beda07f6` | `0.0111` | `[0, 1, 0.077, 0.140]` | **`1.000` / `1.000`** | `1.000` |
| **M&Ms** | `A1O8Z3` | Philips / `DCM` | `PIR` `[256,256,11]` | `[1.48,1.48,10.0]` -> `[10.0,1.48,1.48]` | `[110.0, 380.0, 380.0]` | `f02aacb8c77b0819` | `0.0137` | `[0, 1, 0.106, 0.201]` | **`1.000` / `1.000`** | `1.000` |
| **M&Ms** | `A1D9Z7` | Siemens / `HCM` | `PIR` `[208,256,13]` | `[1.25,1.25,8.80]` -> `[8.80,1.25,1.25]` | `[114.4, 260.0, 320.0]` | `ff02e8d2e44cf6e0` | `0.0094` | `[0, 1, 0.095, 0.160]` | **`1.000` / `1.000`** | `1.000` |
| **M&Ms** | `A1D0Q7` | Philips / `HCM` | `PIR` `[320,320,10]` | `[1.18,1.18,10.0]` -> `[10.0,1.18,1.18]` | `[100.0, 378.4, 378.4]` | `369feef24053ef97` | `0.0187` | `[0, 1, 0.108, 0.209]` | **`1.000` / `1.000`** | `1.000` |
| **ACDC** | `patient001` | Siemens / `DCM` | `LPS` `[216,256,10]` | `[1.56,1.56,10.0]` -> `[1.56,1.56,10.0]` | `[337.5, 400.0, 100.0]` | `ad4bf243d0fa2f15` | `0.0131` | `[0, 1, 0.116, 0.209]` | **`1.000` / `1.000`** | `1.000` |
| **ACDC** | `patient021` | Siemens / `HCM` | `LPS` `[240,256,10]` | `[1.68,1.68,10.0]` -> `[1.68,1.68,10.0]` | `[403.1, 430.0, 100.0]` | `ef5d22871e3f9d39` | `0.0120` | `[0, 1, 0.135, 0.232]` | **`1.000` / `1.000`** | `0.9996` |
| **ACDC** | `patient041` | Siemens / `MINF` | `LPS` `[154,224,6]` | `[1.79,1.79,10.0]` -> `[1.79,1.79,10.0]` | `[275.0, 400.0, 60.0]` | `59e34349f0023f79` | `0.0068` | `[0, 1, 0.068, 0.161]` | **`1.000` / `1.000`** | `1.000` |
| **ACDC** | `patient061` | Siemens / `NOR` | `LPS` `[216,256,9]` | `[1.37,1.37,10.0]` -> `[1.37,1.37,10.0]` | `[295.3, 350.0, 90.0]` | `882a3bd05bf588ed` | `0.0104` | `[0, 1, 0.092, 0.186]` | **`1.000` / `1.000`** | `1.000` |
| **ACDC** | `patient081` | Siemens / `RV` | `LPS` `[154,224,17]` | `[1.65,1.65,5.00]` -> `[1.65,1.65,5.00]` | `[254.4, 370.0, 85.0]` | `0fe2f1859dd122b9` | `0.0093` | `[0, 1, 0.082, 0.180]` | **`1.000` / `1.000`** | `1.000` |

**Summary Verdict:**
- **Zero mask leakage:** Verified via `nib.load` spy (`test_03`) — zero `*_gt.nii.gz` files opened during preprocessing.
- **100.0% cardiac anatomy coverage (`1.000`)** across all `11/11` raw dev subjects under centered `256^3 mm` physical isotropic resampling (geometric center outperforms foreground intensity centroid `1.000` vs `0.9996` on `patient021` with zero threshold sensitivity).
- **Clean phase separation & zero duplicates:** All `11` ED uncompressed voxel arrays have unique SHA-256 checksums, and all `11` ED-ES pairs show measurable cardiac contraction delta (`MAD = 0.0068–0.0194`).
- **Pre-Execution Spec Note:** Student implementation of `src/data/preprocessing.py` MUST copy the zoom-preserving `orig_zooms` + `xfm[in_ax, 0]` mapping verified here rather than the earlier simplified draft in `MANUAL_IMPLEMENTATION_GUIDE.md`.
