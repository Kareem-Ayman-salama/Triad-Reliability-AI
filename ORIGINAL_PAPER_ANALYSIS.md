# Original Paper Analysis: Triad (Medical Image Analysis, 2026)

## 1. Bibliographic Identification & Version Verification

- **Title:** Vision foundation model for 3D magnetic resonance imaging segmentation, classification, and registration
- **Authors:** Shansong Wang, Mojtaba Safari, Qiang Li, Chih-Wei Chang, Richard LJ Qiu, Justin Roper, David S. Yu, Xiaofeng Yang (Department of Radiation Oncology, Emory University School of Medicine, Atlanta, GA, USA)
- **Journal:** *Medical Image Analysis*, Volume 110, Article `103992`
- **Publication Dates:** Epub `2026-02-12`; Issue `May 2026`; Available in PMC `2026-05-23`
- **Identifiers:** DOI `10.1016/j.media.2026.103992` | PMCID `PMC13195526` | PMID `41702178` | NIHMSID `NIHMS2171623`
- **Official Repository:** `https://github.com/wangshansong1/Triad`

### Critical Distinction: Published 2026 Article vs. 2025 Preprints

Earlier 2025 preprints (Research Square posted `2025-03-10` and `arXiv:2502.14064` *"Triad: Vision Foundation Model for 3D Magnetic Resonance Imaging"*) differ materially from the final 2026 *Medical Image Analysis* article:

| Item | 2025 Preprint (`arXiv:2502.14064`) | Final Published 2026 Article (*MedIA*, `PMC13195526`) |
|---|---|---|
| Pretraining corpus name & count | **Triad-131K** (131,170 volumes) | **Triad-129K** (129,302 volumes from 19,104 patients, 54,429 studies, 34 datasets) |
| Headline segmentation gain vs Scratch | +2.51% (nnUNet across 17 datasets) | **+2.13%** (`nnUNet-Triad-SimMIM` across 17 datasets) |
| Headline classification gain vs Scratch | +4.04% (Swin-B across 5 datasets) | **+4.38%** (`Swin-B-Triad-SimMIM` across 5 datasets) |
| Headline registration gain vs Scratch | +4.00% (SwinUNETR across 2 datasets) | **+3.84%** (`SwinUNETR-Triad-SimMIM` across 2 datasets) |
| Frozen-encoder ablations | Limited/absent | Dedicated **Section 2.2.4, 4.1.2, 4.2.3** (frozen vs unfrozen, linear probing vs fine-tuning) |
| Text encoder specification | Earlier text encoder description | Frozen **Qwen3-Embedding-8B** + Algorithm 1 (**Qwen2.5-7B-Instruct** orientation filtering) |

This project strictly uses the **final published 2026 *Medical Image Analysis* article** as the authoritative primary reference.

## 2. Research Motivation

1. **CT Dominance Gap:** Existing 3D medical foundation models (e.g., SwinUNETR, SuPreM, VoCo v2, MedCoSS) were predominantly pretrained on 3D Computed Tomography (CT), whose calibrated Hounsfield Units and physics differ fundamentally from MRI's multi-sequence contrast mechanisms and scanner-dependent intensity distributions.
2. **Single-Organ / Narrow-Sequence Bias:** Prior MRI foundation models (e.g., BrainSegFounder) focused primarily on single organs (brain) and T1-w/T2-w structural sequences, neglecting multi-organ diversity and sequences such as FLAIR, DWI, fMRI, and DCE-MRI, as well as lacking paired radiology reports.
3. **Acquisition Metadata as Weak Supervision:** Rather than requiring clinical radiology reports (often unavailable in public DICOM repositories), Triad extracts DICOM Series Descriptions capturing modality and acquisition/device parameters to regularize the global visual representation geometry across scanners and sequences.

## 3. Pretraining Corpus: Triad-129K (Table A.2)

- **Scale:** **129,302** 3D MRI volumes, **54,429** studies, **19,104** patients across **34** public clinical datasets (note: Appendix A prose mentions "36 datasets", while Table A.2 and Abstract/Intro/Discussion enumerate **34** datasets).
- **Organs Covered (3 organs ONLY):**
  - **Brain (13 datasets; 50,022 series; 36,346 exams; 12,413 patients):** `fastMRI-Brain` (23,082), `UCSF-PDGM` (6,998), `ACRIN-DSC-MR-Brain` (5,093), `TCGA-GBM` (3,547), `UPENN-GBM` (3,129), `IvyGAP` (2,769), `ACRIN-FMISO-Brain` (2,071), `CPTAC-GBM` (958), `ReMIND` (638), `REMBRANDT` (499), `VESTIBULAR-sHWANNOMA` (484), `GLIS-RT` (431), `Meningioma-SEG-CLASSv` (323).
  - **Breast (11 datasets; 46,116 series; 8,180 exams; 3,834 patients):** `ISPY2` (18,494), `ACRIN-6698` (8,668), `ACRIN-Contralateral-Breast-MR` (5,906), `EA1141` (3,526), `Advanced-MRI-Breast-Lesions` (3,435), `ISPY1` (3,292), `TCGA-BRCA` (867), `Breast-MRI-NACT-Pilot` (694), `QIN Breast DCE-MRI` (632), `fastMRI-Breast` (600), `BREAST-DIAGNOSIS` (290).
  - **Prostate (10 datasets; 33,164 series; 9,903 exams; 4,689 patients):** `PROSTATEx` (17,313), `BIMCV-Prostate` (6,397), `PI-CAI Challenge` (5,995), `Prostate-MRI-US-Biopsy` (1,994), `fastMRI-Prostate` (625), `PROSTATE-DIAGNOSIS` (261), `Prostate Fused-MRI-Pathology` (233), `PROSTATE-MRI` (158), `TCGA-PRAD` (124), `Prostate-3T` (64).
- **Modalities Included:** T1-w, T2-w, FLAIR (stored `Uint16`), and DWI, fMRI, DCE-MRI (stored `Float32`; for 4D DCE-MRI, center temporal slice `(t-1)/2` or `(t+1)/2` extracted).
- **Pretraining Preprocessing:** `pydicom 3.0.1` + `dicom2nifti 2.5.0`, RAS orientation reformatting (L->R, P->A, I->S), bilinear resampling to 1 mm isotropic spacing, random `96x96x96` crops.

## 4. Pretraining Strategy & Training Details

- **Objective (Eq. 1):** `L = L_SimMIM_Recon + lambda * L_LogRatio`
  - **SimMIM Masked Image Modeling:** Patch-level masking (`mask_ratio = 0.6`, `mask_patch_size = 16`, token patch `2x2x2`) followed by lightweight 3D conv decoder (Fig. 3) minimizing masked L1 voxel reconstruction error.
  - **Text-Guided Distribution Alignment (Log-Ratio Loss):** Orientation terms (`AX`, `AXIAL`, `SAG`, `SAGITTAL`, `COR`, `CORONAL`, `TRANS`, `TRANSVERSE`) are stripped via regex + Qwen2.5-7B-Instruct (Algorithm 1) to prevent augmentation label conflict. Frozen **Qwen3-Embedding-8B** embeds cleaned descriptions; a 3-layer MLP (`ssl_head`) projects concatenated pooled multi-scale encoder features and aligns pairwise L2 distance ratios via Log-Ratio Loss (Kim et al., CVPR 2019).
  - **Hyperparameter `lambda` (Sec. 4.4):** Tested `{0, 0.01, 0.1, 1}`; optimal `lambda = 0.1` for Swin-B and `lambda = 0.01` for nnUNet/PlainConvUNet.
- **Optimization & Hardware (Sec. 3.2):** `PyTorch 2.5.1` (`CUDA 12.4`), `Python 3.10.13`, 2x 80-GB NVIDIA A100 GPUs (DDP), AdamW (`lr = 1e-4`, cosine schedule, 5 warmup epochs, 100 total epochs, batch size 8). Only epoch-100 weights saved.

## 5. Downstream Datasets, Classification Protocol, and Results

- **25 Downstream Datasets (Table 1):** 17 segmentation (5 within-domain MRI, 4 out-of-domain MRI, 8 CT), 5 classification, 3 registration (IXI, OASIS within-domain; ACDC out-of-domain).
- **Classification Datasets (Table 5 & Table A.3):**
  - *Within-domain MRI:* **ADNI1_Complete 3Yr 1.5T** (2,182 scans, 3 classes: CN/MCI/AD; `1526/326/330` split; resized `96x96x96` after NPPY skull-stripping); **BreastDM** (232 scans, Benign 85 vs Malignant 147; `64x64x64`).
  - *Out-of-domain MRI:* **LLD-MMRI** (498 patients, 7 liver lesion classes; `316/78/104`; `64x64x64`).
  - *Out-of-domain CT:* **OrganMNIST3D** (1,742 CT volumes, 11 organs; `971/161/610`; `64x64x64`); **LUNA16** (888 CT scans, 551,065 candidate patches; `64x64x64`).
- **Classification Protocol (Sec. 2.2.2 & 2.2.4):**
  - Global average pool **last-layer** encoder output -> **two-layer linear classifier**.
  - Optimizer: Adam, `lr = 1e-3`, cosine decay, 5-epoch warmup; **150 epochs** (Swin-B) or **300 epochs** (PlainConvUNet).
  - Evaluation metrics: **Accuracy** (primary, Table 5), plus qualitative **ROC curves** (Fig. 7) and **confusion matrices** (Fig. 8).
- **Published Classification Results (Table 5, Accuracy %):**

| Strategy | OrganMNIST3D (CT) | LUNA16 (CT) | LLD-MMRI (MRI) | BreastDM (MRI) | ADNI (MRI) |
|---|---|---|---|---|---|
| PlainConvUNet-Scratch | 72.30 | 98.27 | 69.23 | 65.96 | 87.58 |
| Swin-B-Scratch | 75.08 | 97.54 | 71.15 | 72.34 | 89.70 |
| Swin-B-SwinUNETR | 78.52 | 97.41 | 73.08 | 74.47 | 93.33 |
| Swin-B-VoCo | 76.72 | **98.82** | **75.00** | 76.66 | 93.94 |
| Swin-B-Triad-AE | 79.67 | 98.73 | 74.04 | **78.72** | 94.85 |
| Swin-B-Triad-SimMIM | **80.82** | 98.35 | 74.67 | **78.72** | **95.15** |

- **Frozen Linear Probing vs. Full Fine-Tuning (Sec. 4.2.3 & Fig. 9):**
  - On ADNI, `Swin-B-Triad-SimMIM-LP` achieves **86.36%** vs **95.15%** for `-F` (**-8.79% drop** when frozen).
  - On out-of-domain datasets (`OrganMNIST3D`, `LLD-MMRI`), frozen `Swin-B-Triad-SimMIM-LP` performs comparably or slightly behind `Swin-B-VoCo-LP`.
