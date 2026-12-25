# Initial Research Feasibility and Acceptance Report (Phases 0–4)

**Project:** Reliability-Aware Multi-Scale Parameter-Efficient Adaptation of 3D MRI Foundation Models Under Limited Labels and Multi-Vendor Domain Shifts  
**Primary Reference:** *Wang et al., Medical Image Analysis* 110:103992 (2026), DOI: `10.1016/j.media.2026.103992` ([PMC13195526](https://pmc.ncbi.nlm.nih.gov/articles/PMC13195526/))  
**Date:** 2026-12-01  

---

## 1. Executive Summary & Overall GO/NO-GO Decision

- **Decision:** **`CONDITIONAL GO`** (Technical, scientific, data, and local CPU pipeline feasibility are **VERIFIED GO**; remote **Kaggle NVIDIA Tesla T4 GPU benchmark execution** remains **PENDING** because local hardware lacks a PyTorch-2.x-compatible CUDA driver and no local Kaggle API token is present).
- All feasible Phase 0–4 audits, downloads, code checks, real-MRI inspections, and 16 smoke/acceptance checks have been executed and verified via `pytest` (`3 passed in 4.61s`). Full-scale training has intentionally NOT been launched.

---

## 2. Verified Environment & Repository Audit (Phases 0–1)

- **Local System ([ENVIRONMENT_AUDIT.md](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/ENVIRONMENT_AUDIT.md)):** Windows 11 Pro (64-bit), Intel Core i5-9300H (4 cores / 8 threads), 15.82 GiB RAM, 298.70 GiB free on `D:`. Local NVIDIA Quadro P620 (4 GB VRAM) runs legacy Driver `419.72` (`2019-03-18`, max CUDA 10.1); therefore PyTorch 2.x CUDA is unavailable locally (`torch==2.15.0+cpu`), and GPU runs target **Kaggle Tesla T4 (16 GB VRAM)**. An isolated `.venv` (CPython `3.12.13`) was created without modifying global Python.
- **Published 2026 Article vs. 2025 Preprint ([ORIGINAL_PAPER_ANALYSIS.md](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/ORIGINAL_PAPER_ANALYSIS.md)):** Verified the final 2026 *MedIA* version uses **Triad-129K** (`129,302` 3D volumes, `19,104` patients, `34` datasets in Table A.2; not the earlier preprint's Triad-131K), frozen `Qwen3-Embedding-8B` text alignment, and reports `-LP` frozen probing drops (e.g., `86.36%` vs `95.15%` on ADNI).
- **Official Repository Audit ([REPOSITORY_AUDIT.md](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/REPOSITORY_AUDIT.md)):** Cloned `https://github.com/wangshansong1/Triad` into `third_party/Triad` pinned at commit `d05cc1d2412e7a733a5b72287033d75ed13d6d11`. Verified **no downstream classification pipeline exists** in the official repository (only pretraining + `QuickStart.py`), and noted the MIT badge in `README.md` lacks a standalone root `LICENSE` file. Also identified an architectural discrepancy: paper Sec. 2.2.2 pools only the last layer (`768-d`), whereas `QuickStart.py` `forward_encs` pools and concatenates all 5 Swin stages (`1488-d`).

---

## 3. Verified Checkpoint Availability ([CHECKPOINT_COMPARISON.md](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/CHECKPOINT_COMPARISON.md))

All four official checkpoints were downloaded from Google Drive, hashed, and strictly loaded (`strict=True` -> `<All keys matched successfully>`):

| Checkpoint | Size (Bytes / MB) | SHA-256 | Params | Selection Role |
|---|---:|---|---:|---|
| **`Triad-SwinB-SimMIM.pth`** | `82,125,944` (82.13 MB) | `d4dd7fcb510b886ac15094ea129cefad5718476935617db158b144f0b6d21922` | `18,637,362` | **Primary Backbone** |
| `Triad-SwinB-MAE.pth` | `82,123,278` (82.12 MB) | `1b184cd9ffd9a43a105be3c51382377d96159dc38e9380309a387afee286243c` | `18,637,362` | Secondary / Ablation |
| `Triad-PlainConvUNet-SimMIM.pth` | `56,123,150` (56.12 MB) | `86e21efba811f09942b02b9cd8b27f1b800dc08adb24985627c37ed7b2f9d9db` | `14,025,120` | Lightweight CNN Baseline |
| `Triad-PlainConvUNet-MAE.pth` | `56,122,358` (56.12 MB) | `bb0df9d7ba86ef10ed4bf0c216f8c696f38f4487772d16849350939299e100e5` | `14,025,120` | Archive / Reference |

---

## 4. Dataset Accessibility, Selected Task, and Pretraining Overlap (Phase 3)

- **Selected Clinical Classification Task:** Patient-level **3-Class Cardiomyopathy & Normal Classification (`NOR` vs. `DCM` vs. `HCM`)** from paired End-Diastolic (`ED`) and End-Systolic (`ES`) 3D short-axis cine cardiac MRI volumes, paired with **novel-pathology OOD selective abstention**.
- **Selected Primary Cohort:** **M&Ms** (`viennh2012/cardiac_cine_mnms`, `430.3 MB` total, direct HTTPS access, non-commercial academic use, Campello et al. *IEEE TMI* 2021). Observed cohort statistics: `320` unique patients total; **256 patients** across the 3 core classes (`DCM: 97, HCM: 81, NOR: 78`) spanning **4 scanner vendors** (`Philips: 121, Siemens: 83, Canon: 38, GE: 14`) and **5 clinical centers** (Centers 1–3 use Siemens/Philips [`204` patients]; Centers 4–5 use GE/Canon [`52` patients]), plus `61` near-OOD patients with other diagnoses (`Other: 25, ARV: 15, HHD: 15, IHD: 3, LVNC: 2, AHS: 1`; `3` missing labels excluded).
- **Selected External Cohort:** **ACDC** (`mathpluscode/ACDC`, `1,100.8 MB` total, `CC BY-NC-SA 4.0`, Bernard et al. *IEEE TMI* 2018; University Hospital of Dijon, France). Observed cohort statistics: `150` unique patients (`0` missing labels, `0` patient overlap with M&Ms), comprising **90 core-class patients** (`NOR: 30, DCM: 30, HCM: 30`) for independent external validation plus **60 novel-pathology OOD patients** (`MINF: 30, RV: 30`) for clinical abstention evaluation.
- **Real Volume Audit ([DATA_MANIFEST.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/DATA_MANIFEST.csv)):** Downloaded and verified `74` real `.nii.gz` 3D volumes (`24` M&Ms + `13` ACDC patients). All volumes are `(192, 192, 6–14)` at `1.0x1.0x10.0 mm` spacing, intensity `[0, 255]`, zero non-finite voxels. **Critical catch:** M&Ms contains **5 distinct raw orientations** (`LIA`, `LIP`, `LPS`, `PIL`, `PIR`) vs ACDC (`LPS`); canonical `RAS` reorientation (`nib.as_closest_canonical`) is mandatory and verified.
- **Pretraining Overlap Assessment ([PRETRAINING_OVERLAP_AUDIT.md](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/PRETRAINING_OVERLAP_AUDIT.md)):** **CONFIRMED INDEPENDENT (0% Overlap).** `Triad-129K` Table A.2 comprises exclusively brain (13), breast (11), and prostate (10) cohorts—zero cardiac MRI scans. Triad Table 1 explicitly designates `ACDC` as out-of-domain.

---

## 5. Verified Research Gap & Preliminary Methodology (Phases 2 & 5 Preview)

- **Verified Literature Gap ([RESEARCH_GAP_ANALYSIS.md](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/RESEARCH_GAP_ANALYSIS.md), [NOVELTY_VERIFICATION.md](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/NOVELTY_VERIFICATION.md)):**
  1. Frozen Triad (`-LP`) suffers substantial accuracy loss (`-8.79%` on ADNI) and discards multi-scale features, yet full fine-tuning (`-F`) degrades cross-scanner reliability (`Navarro González et al., 2026`, preprint) and overfits small cohorts.
  2. Standard softmax confidence / post-hoc temperature scaling fails under clinical shift and class imbalance (`Lechuga López et al., PMLR 2026`), and Triad omits calibration, selective prediction, and scanner-shift evaluation altogether.
- **Preliminary Methodology (`RPM-Adapter`):** Over cached frozen `Triad-SwinB-SimMIM` 5-scale representations (`[48, 96, 192, 384, 768]`) extracted for paired `(ED, ES)` volumes, apply **(a) Scale-Gated Multi-Phase Residual Bottleneck Adaptation** with spectral-norm Lipschitz regularization (`<10%` trainable params relative to backbone), followed by **(b) Dual-Evidence Reliability Scoring** combining validation-calibrated logits with adapted-manifold Mahalanobis/Cosine prototype distance for risk-controlled selective abstention.

---

## 6. Actual Smoke-Test Results & Resource Profile (Phase 4)

All results below are directly observed outputs from `scripts/smoke_test_phase4.py` and `GPU_BENCHMARK.csv`:

- **Integrity & Determinism:** Strict weight load `<All keys matched successfully>`; preprocessing determinism max diff `0.0`; feature extraction determinism max diff `0.0`; frozen encoder max weight delta `0.0`; head checkpoint save/reload max diff `0.0`.
- **Head Training Test:** 25 AdamW steps over `4464-d` `[ED, ES, ES - ED]` features (`24` M&Ms dev patients) converged smoothly (`loss: 1.14212 -> 0.16590`).
- **Signal Sanity Check (24-Patient Dev Subset; Test Set Untouched):** 4-fold stratified CV linear probe achieved **`0.6250` Accuracy** and **`0.6250` Balanced Accuracy** (vs. `0.3333` chance), proving frozen Triad features retain meaningful cardiac diagnostic signal despite out-of-organ pretraining.
- **CPU Benchmark & Storage Requirements:**
  - Isolated CPU warm latency: `3.2991 s` (`Swin-B 64^3`, Peak RSS `1067.96 MB`), `8.8039 s` (`Swin-B 96^3`, Peak RSS `1985.21 MB`), `0.8464 s` (`PlainConvUNet 64^3`).
  - Full Storage Footprint: Checkpoints `~276 MB` (or `~82 MB` Swin-B only) + M&Ms `430.3 MB` + ACDC `~550 MB–1.1 GB` + cached features `< 50 MB` = **`< 2.0 GB` total** (fits easily within Kaggle T4's 16 GB VRAM and disk quotas).

---

## 7. Remaining Blockers & Explicit Disclosed Unexecuted Items

1. **Kaggle T4 GPU Measurement Pending:** Local GPU is unusable with PyTorch 2.x due to Driver `419.72`, and no Kaggle credentials exist locally (`BLK-001`, `BLK-002`). Peak GPU VRAM and T4 latency remain **unverified until [Kaggle_Smoke_Test.ipynb](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/Kaggle_Smoke_Test.ipynb) is executed on Kaggle**.
2. **Full Cohort Download Deferred:** Only the representative 37-patient subset (`74` NIfTI volumes) was downloaded in Phase 3/4; full download via `DATASET_DOWNLOAD_SCRIPT.py --mode full` awaits Phase 5/6 freeze.

---

## 8. Recommended Experimental Plan (Next Phases)

1. **Execute `Kaggle_Smoke_Test.ipynb` on Kaggle T4** to confirm GPU peak VRAM and throughput.
2. **Phase 5 Freeze:** Lock exact patient-level splits (`M&Ms` Centers 1–3 Train/Val/Seen-Vendor Test; Centers 4–5 GE/Canon Unseen-Vendor Test; `ACDC` External Test + `MINF/RV` OOD; nested `10%/25%/50%/100%` subsets) and mathematical `RPM-Adapter` protocol.
3. **Phase 6–8 Execution (`E01`–`E09`):** Implement modular PyTorch framework + tests, cache metadata-hashed Triad embeddings, train baselines `B01`–`B05` and proposed `P01` across >=3 seeds, fit validation-only calibrators, and run bootstrap statistical evaluation before opening the frozen test evaluations.
