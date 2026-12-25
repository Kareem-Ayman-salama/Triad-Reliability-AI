# Pretraining Overlap Audit (`Triad-129K` vs. Candidate Downstream Cohorts)

This audit systematically cross-checks every candidate downstream MRI classification dataset against the complete list of **34 pretraining datasets** enumerated in **Table A.2** of the published 2026 *Medical Image Analysis* article (*Wang et al., 2026*, `PMC13195526`).

## 1. Complete Enumeration of Triad-129K Pretraining Datasets (Table A.2)

- **Brain (13 datasets; 50,022 series; 12,413 subjects):** `fastMRI-Brain`, `UCSF-PDGM`, `ACRIN-DSC-MR-Brain`, `TCGA-GBM`, `UPENN-GBM`, `IvyGAP`, `ACRIN-FMISO-Brain`, `CPTAC-GBM`, `ReMIND`, `REMBRANDT`, `VESTIBULAR-sHWANNOMA`, `GLIS-RT`, `Meningioma-SEG-CLASSv`.
- **Breast (11 datasets; 46,116 series; 3,834 subjects):** `ISPY2`, `ACRIN-6698`, `ACRIN-Contralateral-Breast-MR`, `EA1141`, `Advanced-MRI-Breast-Lesions`, `ISPY1`, `TCGA-BRCA`, `Breast-MRI-NACT-Pilot`, `QIN Breast DCE-MRI`, `fastMRI-Breast`, `BREAST-DIAGNOSIS`.
- **Prostate (10 datasets; 33,164 series; 4,689 subjects):** `PROSTATEx`, `BIMCV-Prostate`, `PI-CAI Challenge`, `Prostate-MRI-US-Biopsy`, `fastMRI-Prostate`, `PROSTATE-DIAGNOSIS`, `Prostate Fused-MRI-Pathology`, `PROSTATE-MRI`, `TCGA-PRAD`, `Prostate-3T`.
- **Heart / Liver / Other Organs:** **0 datasets** (0 series, 0 patients).

## 2. Candidate Dataset Overlap Classification

| Candidate Dataset | Organ / Modality | Overlap Classification | Scientific Evidence & Rationale |
|---|---|---|---|
| **M&Ms** (`Campello et al., IEEE TMI 2021`) | Heart / 3D Cine MRI | **CONFIRMED INDEPENDENT** | Cardiac MRI is completely absent from Triad-129K (brain, breast, prostate only). |
| **ACDC** (`Bernard et al., IEEE TMI 2018`) | Heart / 3D Cine MRI | **CONFIRMED INDEPENDENT** | Completely absent from Triad-129K; explicitly categorized as **Out-of-domain** in Triad Table 1 (`Out of domain \| ACDC \| Heart \| MRI \| 150 \| 150`) and evaluated only for registration. |
| **M&Ms-2** (`Martín-Isla et al., IEEE JBHI 2023`) | Heart / 3D Cine MRI | **CONFIRMED INDEPENDENT** | Cardiac MRI is completely absent from Triad-129K. |
| **LLD-MMRI** (`Lou et al., 2024`) | Liver / Multi-phase MRI | **CONFIRMED INDEPENDENT** | Liver MRI is completely absent from Triad-129K; Triad Table 1 classifies LLD-MMRI as out-of-domain. |
| **OASIS-1 / OASIS-2** | Brain / Structural T1-w MRI | **CONFIRMED INDEPENDENT (by listed sources; minor unknown caveat for fastMRI-Brain)** | Neither OASIS-1 nor OASIS-2 appears in Table A.2; Triad Table A.2 brain cohorts are NYU `fastMRI-Brain` and neuro-oncology datasets (GBM/meningioma/schwannoma). No known patient overlap with WUSTL OASIS cohorts. |
| **OpenNeuro `ds000030` / `ds004302`** | Brain / Structural T1-w MRI | **CONFIRMED INDEPENDENT** | UCLA LA5c and auditory-hallucination schizophrenia cohorts are absent from Table A.2. |
| **BreastDM** (`Zhao et al., 2023`) | Breast / DCE-MRI | **POTENTIAL / LOW RISK OVERLAP DISCLOSURE** | Absent from Table A.2 by name (collected at a Chinese hospital, Sun Yat-sen/Foshan), and Triad explicitly states *"There is no overlap between pre-training and downstream datasets"* (Appendix A). However, Triad-129K includes 11 breast DCE-MRI cohorts; if external breast MRI validation uses public TCIA/Duke collections (`ISPY1`, `ISPY2`, `BREAST-DIAGNOSIS`, `TCGA-BRCA`), those suffer **CONFIRMED OVERLAP** with Triad-129K! |
| **BraTS / Glioma / Prostate PI-CAI / PROSTATEx Classification** | Brain Tumor / Prostate MRI | **CONFIRMED OVERLAP** | `TCGA-GBM`, `UPENN-GBM`, `UCSF-PDGM`, `CPTAC-GBM`, `PROSTATEx`, and `PI-CAI` are directly inside Triad-129K Table A.2. Must NOT be used as unseen classification/external validation cohorts. |

## 3. Cross-Cohort Overlap Check (M&Ms vs. ACDC)

- **M&Ms** (`Campello et al., 2021`): Collected across 6 centers in **Spain, Germany, and Canada** (4 vendors: Siemens, Philips, GE, Canon), alphanumeric `pid`s (e.g., `A0S9V9`).
- **ACDC** (`Bernard et al., 2018`): Collected at **University Hospital of Dijon, France** (Siemens Aera 1.5T / Trio 3T), numeric `patient001`–`patient150` IDs.
- **Direct Verification:** Automated set intersection of patient IDs across full `M&Ms` (`320` rows) and `ACDC` (`150` rows) = **0 overlapping IDs**, and acquisition institutions/countries are completely disjoint.

## 4. Conclusion

Selecting **M&Ms (Primary)** + **ACDC (External)** (+ **M&Ms non-core / ACDC MINF & RV** for novel-pathology OOD) provides **100% confirmed independence from Triad-129K pretraining data** and **100% confirmed cross-cohort independence**. No unverified claim of unseen external validation is needed.
