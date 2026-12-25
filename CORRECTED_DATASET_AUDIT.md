# Corrected Dataset Audit & Integrity Resolution (M&Ms & ACDC)

**Audit Date:** 2026-12-06  
**Scope:** Independent resolution of dataset provenance, `375 / 345 / 320 / 317 / 256 / 61 / 3` M&Ms patient accounting, ACDC testing labels, ground-truth segmentation mask cropping leakage, metadata/image duplicate checks, and licensing / private Kaggle storage permissibility. Full patient-level records are compiled in [COHORT_ACCOUNTING.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/COHORT_ACCOUNTING.csv).

---

## 1. Provenance and Authorization of Images and Diagnostic Labels

| Dataset | Primary Custodian / Origin | Primary Peer-Reviewed Citation | Verified Mirrors Inspected | Provenance of Diagnostic Pathology Labels |
|---|---|---|---|---|
| **M&Ms** | Universitat de Barcelona (`ub.edu/mnms`; 6 hospitals in Spain, Germany, Canada) | Campello et al., *IEEE TMI* 40(12):3543–3554 (2021), `10.1109/TMI.2021.3090082` | `zhuyinheng/mnms` (uncropped 4D NIfTI OpenDataset + official `211230` CSV); `viennh2012/cardiac_cine_mnms` (CineMA-preprocessed ED/ES derivative) | **Official:** Contained in UB's official `211230_M&Ms_Dataset_information_diagnosis_opendataset.csv` (`Pathology` column, 345 OpenDataset rows). |
| **ACDC** | CREATIS / University Hospital of Dijon, France (`humanheart-project.creatis.insa-lyon.fr`) | Bernard et al., *IEEE TMI* 37(11):2514–2525 (2018), `10.1109/TMI.2018.2837502` | Official CREATIS Girder REST API (`folder/637218e573e9f0047faa00fc`); `mathpluscode/ACDC` (CineMA-preprocessed derivative) | **Official:** Verified directly in each patient's `Info.cfg` (`Group: NOR/MINF/DCM/HCM/RV`) inside both `training/` (100) and post-challenge released `testing/` (50) folders on CREATIS Girder. |

---

## 2. Exact Reconciliation of M&Ms Counts (`375` vs `345` vs `320` vs `317` vs `256` Core vs `61` Near-OOD vs `3` Missing)

| Tier | Patient Count | Exact Arithmetic Breakdown | Source & Reason for Count Difference |
|---|---:|---|---|
| **Official M&Ms Challenge Cohort** | **375** | `175 Train` (`150 Labeled + 25 Unlabeled`) + `40 Val` + `160 Test` | Reported in Campello et al. (2021) and `ub.edu/mnms`. |
| **Withheld / Application-Only Subset** | **-30** | `6 Val` + `24 Test` | Per `mathpluscode/CineMA/cinema/data/mnms/README.md`, *"Only 345 images are available without restriction. The remaining 30 images require application."* Absent from M&Ms OpenDataset. |
| **M&Ms OpenDataset (`zhuyinheng/mnms`, `211230` CSV)** | **345** | `150 Labeled Train` + `25 Unlabeled Train` (`ED=0, ES=0`) + `34 Val` + `136 Test` | Complete public release with official `Pathology`, `Vendor`, `Centre`, `ED`, `ES`, `Age`, `Sex`, `Height`, `Weight` across 345 unique `External code`s. |
| **Excluded Unlabeled-Segmentation Pool** | **-25** | `25` in `Training/Unlabeled/` (all Vendor C, Center 4; `NOR=10, HHD=9, HCM=3, AHS=2, IHD=1`) | Have `ED=0, ES=0` in `211230` CSV and no manual ED/ES segmentation indices or masks in OpenDataset (`_sa_gt.nii.gz` empty/unlabeled). Omitted from `viennh2012/cardiac_cine_mnms` `{train,val,test}.csv`. |
| **`viennh2012/cardiac_cine_mnms` CSV Rows** | **320** | `150 train.csv` + `34 val.csv` + `136 test.csv` | Contains image folders and `{train,val,test}.csv` for all 320 labeled-structure subjects. |
| **Missing Metadata Rows in `viennh2012`** | **3** | `C8J7L5` (`val`, `HCM`), `C8O0P2` (`test`, `IHD`), `E3F5U2` (`test`, `NOR`) — all Vendor C (`GE`), Center 4 | In `viennh2012`, `val.csv` (`34`) and `test.csv` (`136`) have `NaN` across all clinical columns for these 3 IDs (matching CineMA's `val_metadata.csv=33`, `test_metadata.csv=134`, `total=317` non-NaN rows in CineMA Table 2!). **All 3 labels are verified present in UB's official `211230` CSV** (all have `ED=24`). |
| **Near-OOD Non-Core Pathologies (in `317` non-NaN rows)** | **61** | `Other: 25, ARV: 15, HHD: 15, IHD: 3, LVNC: 2, AHS: 1` (plus `C8O0P2=IHD` if recovered from `211230` CSV -> `62`) | Diagnosed cardiac conditions outside `{NOR, DCM, HCM}`. Excluded from 3-class ID training; usable as authentic **near-OOD** abstention benchmarks. |
| **Core 3-Class Patients (`NOR`, `DCM`, `HCM`)** | **256** (or **258** w/ UB CSV recovery) | In `viennh2012` non-NaN: **`97 DCM + 81 HCM + 78 NOR = 256`** (`+ C8J7L5 HCM + E3F5U2 NOR` from `211230` CSV -> **`258`**) | **Identity Check:** `256 core + 61 near-OOD + 3 missing-metadata = 320` (`+ 25 unlabeled = 345` OpenDataset `+ 30 withheld = 375`). Every single patient accounted for. |

---

## 3. Verified Vendor, Clinical Center, and Pathology Distributions

### 3.1 M&Ms Complete Distributions (`211230` Official `345` vs. `317` Joined Non-NaN `viennh2012`)

**Vendor × Center Mapping (Zero Ambiguity; 1-to-1 Vendor–Center Separation Across Train vs GE/Canon):**

| Vendor Code | Vendor Name | Clinical Center | `train` (All Labeled) | `val` (`viennh2012` / +NaN) | `test` (`viennh2012` / +NaN) | `Training/Unlabeled` | Core 3-Class (`256` Non-NaN) | Total OpenDataset (`345`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **A** | Siemens | Center 1 | `75` | `4` | `16` | `0` | `83` (`21 NOR, 37 DCM, 25 HCM`) | **95** |
| **B** | Philips | Center 2 | `50` | `5` | `19` | `0` | `70` | **74** |
| **B** | Philips | Center 3 | `25` | `5` | `21` | `0` | `51` | **51** |
| **C** | GE | Center 4 | `0` | `9` (+`1` `C8J7L5`) | `38` (+`2` `C8O0P2,E3F5U2`) | `25` | `14` (`16` w/ UB CSV: `+E3F5U2, C8J7L5`) | **75** |
| **D** | Canon | Center 5 | `0` | `10` | `40` | `0` | `38` | **50** |
| **Total** | — | 5 Centers | **`150`** | **`33` (`34` rows)** | **`134` (`136` rows)** | **`25`** | **`256` (`258` w/ UB CSV)** | **345** |

**Exact Pathology Breakdown by Split (`320` `viennh2012` CSV Rows):**
- **`train` (`150` rows, Vendors A & B ONLY):** `DCM: 54, HCM: 49, NOR: 38` (**141** core 3-class: `A=67, B=74`) + `ARV: 8, HHD: 1`.
- **`val` (`34` rows, Vendors A–D + `1 NaN`):** `HCM: 9, NOR: 9, DCM: 8` (**26** core: `A=4, B=10, C=3, D=9`) + `HHD: 4, ARV: 1, AHS: 1, Other: 1` (`7` near-OOD) + `C8J7L5` (`1 NaN`; actually Vendor C `HCM`).
- **`test` (`136` rows, Vendors A–D + `2 NaN`):** `DCM: 35, NOR: 31, HCM: 23` (**89** core: `A=12, B=37, C=11, D=29`) + `Other: 24, HHD: 10, ARV: 6, IHD: 3, LVNC: 2` (`45` near-OOD) + `C8O0P2, E3F5U2` (`2 NaN`; actually Vendor C `IHD, NOR`).

**Critical Study-Design Observation:** Notice `train` (`150`) contains **0 patients from Vendor C (GE, Center 4) or Vendor D (Canon, Center 5)**, while `val` (`34`) and `test` (`136`) contain **both** seen vendors (A, B) and unseen vendors (C, D). Thus Vendors A+B (`204` core patients: `88 DCM, 62 HCM, 54 NOR`) form the clean seen-vendor development/evaluation pool, and Vendors C+D (`52` non-NaN core patients, or `54` recovering `C8J7L5`/`E3F5U2`) provide a natural **strict unseen-vendor/unseen-center (`E02`) test cohort** — PROVIDED `val` and `test` patients from Vendors C/D are NEVER used for adapter hyperparameter tuning!

### 3.2 ACDC (`150` Patients): Source of Official Testing Labels & Cohort Structure
- **Verification of the 50 Official ACDC Testing Labels (Task 2, Items 5–6):** Although ACDC testing ground truth was withheld from challenge participants during the 2017 competition, CREATIS publicly released all 50 testing exams (`patient101`–`patient150`) along with expert segmentations (`*_gt.nii.gz`) and `Info.cfg` (`Group` pathology labels) after challenge closure, explicitly documented on CREATIS's `databasesTesting.html` and verified directly via the CREATIS Girder API (`folder/6372203a73e9f0047faa117e`, inspected `patient101–patient105`). Therefore, **all 150 ACDC labels (`100 train`, `50 test`; `30 NOR, 30 DCM, 30 HCM, 30 MINF, 30 RV`) are officially documented and independently verified**.
- **Scanner & Acquisition:** Single center (University Hospital of Dijon, France), Siemens 1.5T Area & 3.0T Trio Tim, uniform `LPS` orientation, original resolution `1.37–1.68 mm` in-plane (`5–10 mm` slice thickness).

---

## 4. CRITICAL INTEGRITY FINDING: Ground-Truth Segmentation Mask Cropping

> [!CAUTION]
> **Direct Source-Code Proof of Inference-Time Oracle Mask Dependency (`viennh2012/cardiac_cine_mnms` & `mathpluscode/ACDC`):**
> Inspection of `mathpluscode/CineMA/cinema/data/mnms/preprocess.py` (lines 95–109) and `cinema/data/acdc/preprocess.py` (lines 140–156) proves that **both Hugging Face derivatives crop every `192×192` SAX volume around the manual End-Diastolic Left Ventricle segmentation bounding box (`ed_label == LV_LABEL`)** and quantize intensities to `uint8 [0, 255]` (`cast_to_uint8`).

Direct voxel inspection confirmed the transformation against raw source archives:
- **Raw Uncropped M&Ms (`zhuyinheng/mnms` `A2N8V0_sa.nii.gz`):** `(196, 240, 11, 25)` at `(1.4167, 1.4167, 9.6) mm`, `float32 [0.0, 931.0]`, `LIP`. vs. `viennh2012` `A2N8V0_sax_ed.nii.gz`: `(192, 192, 11)`, `1.0×1.0×10.0 mm`, `uint8 [0, 255]`.
- **Raw Uncropped ACDC (`CREATIS` `patient101_frame01.nii.gz`):** `(232, 256, 10)` at `(1.6406, 1.6406, 10.0) mm`, `float32 [14.0, 255.0]`, `LPS`. vs. `mathpluscode/ACDC`: `(192, 192, 10)`, `1.0×1.0×10.0 mm`, `uint8 [0, 255]`.

### Why This Matters and Mandatory Resolution
- Ground-truth LV segmentation masks **are NOT available at prospective clinical inference time**. Reporting classification or OOD metrics exclusively on GT-LV-cropped inputs leaks spatial localization (a shortcut feature indicating chamber alignment/extent) and invalidates claims of end-to-end automated triage.
- **Required Corrective Protocol:**
  1. **Primary Deployable Pipeline (Mask-Free Raw Inputs):** Stream/extract raw ED and ES 3D volumes directly from **raw uncropped M&Ms (`OpenDataset` / `zhuyinheng/mnms`)** and **raw uncropped CREATIS ACDC (`Info.cfg` + `_frameXX.nii.gz`)** *without reading any `*_gt.nii.gz` masks*. Apply only mask-free preprocessing: canonical `RAS` reorientation -> `1.0×1.0×10.0 mm` (or `64^3`/`96^3` isotropic Triad input) resampling -> **fixed geometric center-crop or image-intensity Otsu/foreground bounding crop**. *(Note: streaming raw M&Ms per-patient and deleting 4D volumes after extracting ED/ES slices keeps peak Kaggle disk < 1 GB, and recovers the 3 missing-metadata GE patients `C8J7L5`, `C8O0P2`, `E3F5U2` cleanly using UB's official `211230` CSV.)*
  2. **GT-CroppedHF Mirrors Relegated to Reference Only:** Keep `viennh2012/cardiac_cine_mnms` and `mathpluscode/ACDC` strictly as a secondary *"Oracle-ROI (LV-Mask-Cropped) Upper-Bound Reference"* ablation in `E05` (if compared alongside CineMA, which uses those identical GT-cropped volumes), explicitly labeled as non-deployable oracle localization.

---

## 5. Duplicate, Metadata, and Image-Level Integrity Audit

- **Identifier Deduplication:** `0` duplicate `pid`s in UB `211230` CSV (`345` unique), `0` in `viennh2012` (`320` unique), `0` in ACDC (`150` unique), and `0` intersection between M&Ms (`345`) and ACDC (`150`).
- **Binary & Uncompressed Image Hash Check (`74` Phase-4 `.nii.gz` Files):** Independently computed compressed `.nii.gz` SHA-256 and uncompressed voxel array SHA-256 across all `48` `mnms_sample` and `26` `acdc_sample` volumes -> **`74/74` unique file hashes and `74/74` unique voxel array hashes** (`0` silent duplicate scans or ED==ES frame collisions).
- **Orientation Heterogeneity Verified:** `mnms_sample` spans 5 distinct raw `axcodes` (`LIA`, `LIP`, `LPS`, `PIL`, `PIR`) where slice index `z` shifts between axes 1 and 2; `acdc_sample` is uniform `LPS`. Canonical `RAS` (`nib.as_closest_canonical`) is mandatory prior to resizing/cropping.
- **Full-Cohort Requirement:** Once full uncropped cohorts are ingested on Kaggle/local scratch, run uncompressed voxel-array SHA-256 + cosine feature-vector nearest-neighbor checks across all `470` labeled M&Ms+ACDC volumes (`320` M&Ms + `150` ACDC) to verify zero cross-patient rescan duplicates.

---

## 6. Dataset Licensing and Private Kaggle Storage Assessment

| Resource | Verified License / Terms | Public Mirroring Allowed? | Private Kaggle Dataset Storage Permissibility | Recommended Compliant Execution Path |
|---|---|---|---|---|
| **ACDC (CREATIS)** | **`CC BY-NC-SA 4.0`** (`LICENSE_TERMS.md` on CREATIS Girder); strictly non-commercial research + Bernard et al. (2018) citation | Yes, under `CC BY-NC-SA 4.0` with ShareAlike & attribution | **PERMITTED** under `CC BY-NC-SA 4.0` for non-commercial academic compute (keep attribution & non-commercial terms attached) | Prefer direct in-notebook streaming from CREATIS Girder ZIP API (`~2 GB`, no login) into ephemeral `/kaggle/working`, or private Kaggle Dataset with full attribution. |
| **M&Ms (`ub.edu/mnms`)** | **Academic Non-Commercial Research DUA**; no re-identification; mandatory Campello et al. (2021) citation; standard terms restrict third-party redistribution | **NO** — UB challenge terms state *"images and reference masks are not redistributed"* | **LEGAL GRAY ZONE / NOT RECOMMENDED WITHOUT ORGANIZER PERMISSION** — Even private cloud dataset upload to Kaggle triggers third-party hosting terms unless approved by UB (`carlos.martinisla@ub.edu`, `karim.lekadir@ub.edu`) | Download officially via UB M&Ms registration into ephemeral runtime scratch (never create a public Kaggle Dataset; request UB permission before private Kaggle Dataset upload, or process locally and store only anonymous extracted Triad feature vectors if DUA restricts raw cloud upload). |
| **CineMA (`mathpluscode/CineMA`)** | **MIT License** (GitHub `LICENSE` verified) | Yes (weights & code MIT) | Permitted (weights/code) | Acknowledge M&Ms-derived caveat on pre-cropped checkpoints if referenced. |
| **Triad (`wangshansong1/Triad`)** | **MIT Badge** (`README.md`; **no root `LICENSE` file**; Meta AI & Apache-2.0 file headers) | Yes for research attribution | Permitted for academic experiments | Preserve unmodified `third_party/Triad`; verify `requirements` excludes raw `Triad-129K` data. |
