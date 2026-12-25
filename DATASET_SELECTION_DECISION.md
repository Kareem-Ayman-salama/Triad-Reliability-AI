# Dataset Selection Decision (Phase 3 Acceptance Gate)

## 1. Selected Clinical Task

**Three-Class Cardiomyopathy & Normal Cardiac Cine MRI Classification (`NOR` vs. `DCM` vs. `HCM`)** using paired 3D End-Diastolic (`ED`) and End-Systolic (`ES`) short-axis (`SAX`) volumes, paired with **Unseen-Pathology OOD Detection / Selective Abstention**.

## 2. Selected Cohorts

- **Primary Cohort (`M&Ms`, `viennh2012/cardiac_cine_mnms`):**
  - **Core 3-Class Patients:** **256 unique patients** (`DCM`: 97, `HCM`: 81, `NOR`: 78) across **4 MRI vendors** (`Philips`: 121, `Siemens`: 83, `Canon`: 38, `GE`: 14) and **5 clinical centers** (Center 1 = Siemens 83; Center 2 = Philips 70; Center 3 = Philips 51; Center 4 = GE 14; Center 5 = Canon 38).
  - **Near-OOD Non-Core Patients:** **61 patients** with other clinical cardiac diagnoses (`Other`: 25, `ARV`: 15, `HHD`: 15, `IHD`: 3, `LVNC`: 2, `AHS`: 1; 3 rows with missing pathology excluded).
  - **Multi-Vendor Design Opportunity:** Centers 1–3 (`Siemens` + `Philips`, **204 patients**: `88 DCM, 62 HCM, 54 NOR`) serve as the development + seen-vendor pool (`Train / Val / Seen-Vendor Test`), while Centers 4–5 (`GE` + `Canon`, **52 patients**: `9 DCM, 19 HCM, 24 NOR`) provide a **pure unseen-vendor / unseen-center shift evaluation** with zero vendor overlap.

- **Independent External Validation Cohort (`ACDC`, `mathpluscode/ACDC`):**
  - **Core 3-Class Patients:** **90 unique patients** (`NOR`: 30, `DCM`: 30, `HCM`: 30) acquired at an independent hospital (University Hospital of Dijon, France; `0` patient overlap with M&Ms).
  - **Novel-Pathology OOD Cohort:** **60 unique patients** (`MINF`: 30 Myocardial Infarction, `RV`: 30 Abnormal Right Ventricle) used exclusively at evaluation time to test whether selective abstention and feature-manifold OOD scoring safely reject pathologies unseen during training.

## 3. Why This Pair Meets All Project Constraints

1. **Zero Pretraining Leakage:** Cardiac MRI is 100% absent from `Triad-129K` (`PRETRAINING_OVERLAP_AUDIT.md`).
2. **Verified Direct Access & Modest Footprint:** `430.3 MB` (`M&Ms`) + `~550 MB–1.1 GB` (`ACDC`), directly downloadable via `DATASET_DOWNLOAD_SCRIPT.py` with zero login barriers and effortless fit inside Kaggle T4 disk/session budgets.
3. **Genuine 3D Volumetric Data:** Harmonized `(192, 192, 6–14)` NIfTI volumes at `1.0x1.0x10.0 mm` spacing; canonical `RAS` reorientation verified across all 5 observed M&Ms axis orientations (`LIA`, `LIP`, `LPS`, `PIL`, `PIR`) and ACDC (`LPS`).
4. **Validated Signal in Phase 4:** Initial 24-patient 4-fold dev probe achieved `0.625` balanced accuracy (`0.333` chance) using raw frozen `Triad-SwinB-SimMIM` features alone without adaptation, confirming non-trivial transfer signal.
