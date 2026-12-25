# Dataset Feasibility Report (Phase 3)

## 1. Objective

Identify publicly accessible, directly downloadable, genuine 3D MRI datasets supporting a single clinically meaningful classification task with compatible diagnostic labels across an independent external validation cohort and zero (or fully verified) overlap with `Triad-129K` pretraining cohorts.

## 2. Candidate Dataset Audit Summary

We audited six candidate MRI classification ecosystems against download accessibility, licensing, patient-level IDs, 3D NIfTI availability, class distributions, Triad-129K pretraining overlap, and external cohort compatibility (full matrix in [DATASET_COMPARISON.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/DATASET_COMPARISON.csv)):

1. **Cardiac Cine MRI — M&Ms (`viennh2012/cardiac_cine_mnms`, Campello et al., IEEE TMI 2021):**
   - **Verified Accessibility:** Directly downloadable via HTTPS from Hugging Face (430.3 MB total, 1,291 files; zero credential gates).
   - **Cohort Statistics (Observed directly from `train.csv`, `val.csv`, `test.csv`):** 320 unique patients (`train=150`, `val=34`, `test=136`); 3 rows have missing pathology labels; 256 patients belong to the 3 shared core classes (**`DCM`: 97, `HCM`: 81, `NOR`: 78**) spanning **4 MRI vendors** (`Philips`: 121, `Siemens`: 83, `Canon`: 38, `GE`: 14) across **5 clinical centers** (Centers 1–5), plus 61 labeled patients with other cardiac conditions (`Other`: 25, `ARV`: 15, `HHD`: 15, `IHD`: 3, `LVNC`: 2, `AHS`: 1).
   - **Real Volume Verification:** Downloaded 48 `.nii.gz` ED/ES volumes (24 patients). Confirmed genuine 3D NIfTI volumes `(192, 192, 10–14)` at `1.0x1.0x10.0 mm`, intensity range `[0, 255]`, `0` NaNs/Infs. **Critical catch:** Raw NIfTI orientations vary across 5 distinct `axcodes` (`LIA`, `LIP`, `LPS`, `PIL`, `PIR`), necessitating canonical RAS reorientation (`nib.as_closest_canonical`).

2. **Cardiac Cine MRI — ACDC (`mathpluscode/ACDC`, Bernard et al., IEEE TMI 2018):**
   - **Verified Accessibility:** Directly downloadable via HTTPS (`cc-by-nc-sa-4.0`, 1,100.8 MB total including GT masks; ~550 MB image-only).
   - **Cohort Statistics (Observed from `train.csv`, `test.csv`):** 150 unique patients (`100 train`, `50 test`), 0 missing labels, perfectly balanced across 5 classes (**`NOR`: 30, `DCM`: 30, `HCM`: 30, `MINF`: 30, `RV`: 30**).
   - **External Compatibility with M&Ms:** **90 patients** exactly match the 3 core classes (`NOR`: 30, `DCM`: 30, `HCM`: 30) from an independent hospital (Dijon, France; 0 PID overlap with M&Ms), while **60 patients** (`MINF`: 30, `RV`: 30) provide authentic novel-pathology OOD test cases. Downloaded 26 `.nii.gz` volumes (13 patients); confirmed `(192, 192, 6–10)` at `1.0x1.0x10.0 mm`, `LPS` orientation, `0` non-finite values.

3. **Cardiac Cine MRI — M&Ms-2 (`viennh2012/cardiac_cine_mnms2`, Martín-Isla et al., IEEE JBHI 2023):**
   - **Verified Accessibility:** Directly downloadable (542.8 MB).
   - **Limitation Observed:** `train.csv` (160 rows) contains **99 blank pathology strings** (all `NOR` or unmapped in this mirror), leaving uneven pathology coverage (`val=40`, `test=160` complete across 8 classes). Retained as optional secondary OOD reference rather than primary cohort.

4. **Alzheimer's / Dementia Brain MRI — OASIS-1 + IXI (`pzarzycki/mri-oasis-1-ixi-pre` / WUSTL `oasis-brains.org`):**
   - **Verified Accessibility:** WUSTL `disc1.tar.gz` (1.38 GB) returned HTTP 200; HF preprocessed `.npy` mirror (`54.13 GB` total) accessible.
   - **Limitations Observed:** `oasis_cross-sectional.csv` contains 416 unique subjects (436 rows), of whom **201 lack CDR scores (`NA`)** because subjects <60 years were not CDR-assessed; only **198 elderly subjects** have CDR labels (`0`: 98, `0.5`: 70, `1`: 28, `2`: 2). Moreover, no directly downloadable independent external AD-vs-CN cohort is available without LONI/ADNI or NITRC/MIRIAD DUA registration (and OASIS-2 at 10.87 GB/part comes from the same Washington University scanner).

5. **Liver Multi-Phase MRI — LLD-MMRI (`wanglab/LLD-MMRI-MedSAM2`, Lou et al., 2024):**
   - **Verified Accessibility:** Accessible (CC BY-NC 4.0, 498 patients, 7 lesion classes), but **18.75 GB** total download size strains Kaggle disk/session limits and lacks a compatible public external multi-class liver lesion cohort.

6. **Breast DCE-MRI — BreastDM (`smallboy-code/Breast-cancer-dataset`, Zhao et al., 2023):**
   - **Verified Accessibility:** Google Drive links (`1.2 GB` full, `31 MB` ROI) accessible, 232 patients (85 benign, 147 malignant).
   - **Limitations:** Triad already includes 11 breast MRI datasets in `Triad-129K`, and public breast MRI cohorts like Duke lack benign controls while ISPY1/ISPY2 directly overlap `Triad-129K`.

7. **Neuropsychiatric Brain MRI — OpenNeuro `ds000030` (UCLA LA5c) + `ds004302`:**
   - **Statistics:** `ds000030` (`272` subjects: `130 CONTROL, 50 SCHZ, 49 BIPOLAR, 43 ADHD`) + `ds004302` (`71` subjects: `25 HC, 46 SCZ`). Requires BIDS selective T1w downloading, skull-stripping/registration, and T1-w structural schizophrenia classification has weak morphological signal relative to cardiac cardiomyopathy.

## 3. Conclusion

**Cardiac Cine MRI Pathology Classification (`NOR`, `DCM`, `HCM`)** using **M&Ms** (Primary, `N = 256` core patients across 4 vendors & 5 centers + `61` near-OOD) and **ACDC** (Independent External, `N = 90` core patients + `60` novel-pathology OOD `MINF/RV`) satisfies every Phase 3 criterion with zero Triad-129K pretraining overlap and verified 3D NIfTI loadability.
