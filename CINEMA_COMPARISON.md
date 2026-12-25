# Critical Comparison: CineMA (Communications Medicine, 2026) vs. Triad-Based Study

**Reference Analyzed:** Yunguan Fu, Wenjia Bai, Weixi Yi, Charlotte Manisty, Anish N. Bhuva, Thomas A. Treibel, James C. Moon, Matthew J. Clarkson, Rhodri Huw Davies, Yipeng Hu. *"Development and validation of a versatile foundation model for cine cardiac magnetic resonance image analysis."* ***Communications Medicine*** 6:408 (Published **13 May 2026**).  
**DOI:** `10.1038/s43856-026-01636-0` | **Preprint:** `arXiv:2506.00679` | **Official Repo / Weights:** `mathpluscode/CineMA` (`MIT License`).

All technical metrics, parameter counts, and preprocessing behaviors below were directly verified from the published *Communications Medicine* article, its Supplementary Material PDF (`MOESM2`), Peer Review File (`MOESM1`), `mathpluscode/CineMA` source code, and `.safetensors` checkpoint headers on Hugging Face.

---

## 1. Systematic Technical Comparison

| Dimension | **CineMA (`Fu et al., Commun. Med. 2026`)** | **Proposed Triad-Based Study (`Wang et al., MedIA 2026` Extension)** |
|---|---|---|
| **Domain Specialization** | **Domain-Specific Cardiac Cine CMR FM** | **Organ-Agnostic 3D MRI FM (`Triad-SwinB-SimMIM`) transferred to Cardiac MRI** |
| **Backbone Architecture** | Multi-view Conv-Transformer MAE (`ConvViT` / `MultiMAE`): 2 conv downsample stages (`[64, 128]`, stride `[16, 16, 1]` effective SAX patch) + 12-layer 768-d ViT-Base + `MultiScaleFusion` + 8-layer 512-d decoder | 3D Hierarchical Shifted-Window Transformer (`SwinViT`, `use_v2=True`, 5 stages `[48, 96, 192, 384, 768]`, `patch=(2,2,2)`, `window=(7,7,7)`) + optional `PlainConvUNet` ablation |
| **Verified Parameter Counts** | **`125,670,400`** pretraining checkpoint (`pretrained/cinema.safetensors`; `91,195,328` SAX/shared encoder); **`89,498,826`** SAX CVD classification checkpoint | **`18,637,362`** `nn.Parameter`s (`+941,192` buffers) in `Triad-SwinB-SimMIM`; **`14,025,120`** in `PlainConvUNet`; **`< 1–2M`** trainable adapter params (`<10%`) |
| **Pretraining Corpus & Modality** | **74,916 cine CMR studies** (`>15M` 2D/3D frames from UK Biobank SAX + LAX 2C/3C/4C; `1.5T Siemens Aera`; random 1 frame/study, `800` epochs, MSE) | **129,302 3D MRI volumes (`Triad-129K`)** across **34 listed cohorts** in **brain, breast, and prostate ONLY** (`0` cardiac CMR scans; SimMIM + `Qwen3-Embedding-8B` Log-Ratio Loss, `100` epochs) |
| **Downstream Tasks Studied** | 4 task families across 8 external datasets + UKB: segmentation, EF/age/BMI regression, CVD/sex/vendor classification, LAX landmark localization, UKB systemic disease & 1–3 yr survival | **Single clinical classification task + safety reliability:** 3-class cardiomyopathy classification (`NOR`, `DCM`, `HCM`) with cross-vendor shift (`GE/Canon`), external transfer (`ACDC`), and OOD selective abstention (`MINF/RV`, `HHD/ARV/Other`) |
| **M&Ms & ACDC Exposure** | **High:** Both datasets generated & benchmarked in CineMA (`ACDC 90/10/50`; `M&Ms 150/33/134` non-NaN=`317`). Fine-tuned checkpoints `acdc_sax`, `mnms_sax`, `mnms2_sax` publicly released on HF. Also origin of `mathpluscode/ACDC` (`CC BY-NC-SA 4.0`). | **Pretraining:** Cardiac MRI absent from Triad-129K Table A.2. **Downstream Eval in Triad (2026):** `ACDC (150)` evaluated for OOD registration (`Table 1 & Sec. 4.3.1`); `M&Ms` absent from Triad (2026). |
| **Multi-Phase ED/ES Extraction** | Stacks ED and ES 3D SAX along input channels (`(B, 2, 192, 192, 16)`) and duplicates conv stem weights (`v.repeat(1, 2, 1, 1, 1)`), requiring **full fine-tuning** (`freeze_pretrained: False`) | **Frozen feature extraction** per phase (`ED`, `ES` independently with single-channel stem) followed by explicit difference/contraction interaction (`[ED, ES, ES - ED]`) over cached multi-scale embeddings |
| **Preprocessing Dependency** | Resamples SAX to `1.0×1.0×10.0 mm`, `uint8 [0, 255]`, and **center-crops `192×192` using GT ED LV segmentation mask (`ed_label == LV_LABEL`)** | Phase 4 sample mirrors inherited CineMA's GT-cropped NIfTIs (**flagged as critical fix**); frozen protocol mandates **mask-free raw uncropped preprocessing** (`zhuyinheng/mnms` + CREATIS ACDC) |
| **Classification Results (*Supp. Table 8*)** | Full FT (800 ep): **ACDC** `AUROC 0.992, F1 87.75%` (vs ResNet50 `0.847 / 58.20%`); **M&Ms** `AUROC 0.810, F1 39.84%` (vs ResNet50 `0.682 / 25.67%`; test excluded unseen labels); pooled binary det `Spec 54.9%, Sens 91.1%` | Pilot CPU 4-fold linear check (`24` pre-cropped pts): `0.625` BAcc (`0.333` chance). Full `B01–B05 / P01 / R01–R02` experiments pending Phase 6–8 execution. |
| **Domain Generalization** | Zero-shot Kaggle+Rescan EF (`CV=6.73%` vs nnUNet `9.53%`), label efficiency (`10/20/50/100%` for **segmentation/EF**), UKB subgroup parity (sex/race/BMI/age). **Omitted** M&Ms vendor-stratified (`A/B -> C/D`) & `M&Ms -> ACDC` CVD classification shifts. | Explicitly designed around **seen (`Siemens/Philips`) -> unseen (`GE/Canon`) vendor shift**, **external hospital (`M&Ms -> ACDC`)**, **limited-label classification (`10/25/50/100%`)**, and **unseen pathologies (`MINF/RV`)**. |
| **Reliability, Calibration & Selective Prediction** | **ABSENT:** Code logs mean batch `entropy`, but paper/supplement reports **zero ECE, Brier, NLL, temperature scaling, AURC, risk-coverage, or OOD abstention** | **CORE OBJECTIVE:** Validation-only calibration (`R01`), risk-coverage (`AURC`, `E-AURC`, `BAcc @ coverage`), ECE/Brier/NLL, and novel-pathology OOD rejection with patient-level bootstrap 95% CIs |
| **Compute Requirements** | Pretraining: **18 days on 8× NVIDIA RTX A6000**. Downstream FT: **hours to 1 day** on multi-GPU cluster (`192×192×16`, `batch=64`, `grad_ckpt=True`) | Pretraining: **0 (frozen official weights)**. Feature caching: **1× pass (`<10 min` est. on T4)**; adapter/calibration training: **`<5 min` per run on single Kaggle T4 or CPU** |

---

## 2. Key Technical Insights from CineMA's Results & Peer Review File (`MOESM1`)

1. **M&Ms Multi-Class Classification Remains Challenging Even for a UKB-Pretrained Cardiac FM:** In *Supplementary Table 8*, end-to-end 800-epoch `CineMA^FineTune` achieved strong ACDC discrimination (`F1 = 87.75%`), **yet its M&Ms micro-F1 dropped to `39.84%`** (`AUROC = 0.810`, while `CineMA^RandInit` collapsed to `0.00%` specificity on normal cases). This underscores the severity of **cross-vendor + class-imbalanced shift in M&Ms** (`train` contains Vendors A/B only, whereas `test` includes Vendors C/D and rare `HHD/ARV`).
2. **Why CineMA's Published Classification Setup Cannot Be Copied Uncritically:**
   - **Oracle GT-LV Cropping:** CineMA's `mnms/preprocess.py` & `acdc/preprocess.py` center every crop around the manual LV segmentation mask — infeasible at blind clinical inference without an automated localization step.
   - **Unseen Pathology Exclusion Instead of Abstention:** CineMA dropped M&Ms test patients whose class (`IHD`, `LVNC`, `Other`) was absent in training rather than evaluating whether a deployed classifier can **detect and abstain** on unmodeled diseases (`IHD/LVNC/Other` in M&Ms; `MINF/RV` in ACDC).
   - **No Calibration Under Shift:** Neither CineMA nor `Med-DualLoRA` (`arXiv:2603.10967`, which reports `0.768` balanced accuracy via federated LoRA on CineMA) evaluates probability calibration (`ECE`, `Brier`, `NLL`) or selective risk reduction (`AURC`).

---

## 3. Assessment: Can CineMA Serve as a Fair Experimental Comparator?

### Verdict: **NO as an Equal-Pretraining Baseline; YES Strictly as an Optional Domain-Specific Upper-Bound Reference (Journal Tier)**

1. **Why Direct Head-to-Head Parity Claims Would Be Unfair:**
   - **Massive Cardiac Pretraining Disparity:** `CineMA` was pretrained on **74,916 human cine CMR exams (`15M` images)**, whereas `Triad` saw **zero cardiac MRI exams** (`brain/breast/prostate` only). Comparing `Triad` vs `CineMA` on cardiac MRI does *not* isolate adapter/PEFT algorithmic superiority — it conflates adapter design with domain-specific pretraining exposure (`74.9k CMR` vs `0 CMR`).
   - **Architecture & Optimization Disparity:** `CineMA` (`89.5M` params for SAX classification) modifies input conv stems (`2`-channel ED/ES stacking) and runs full 800-epoch fine-tuning with gradient checkpointing at `(192, 192, 16)` resolution, whereas our frozen-Triad pipeline caches fixed `(64^3)`/`(96^3)` features once from an `18.64M` frozen backbone and trains lightweight (`<1M`) heads/adapters on a single Kaggle T4.
2. **Constructive Experimental Role in Our Study:**
   - **Course Project (Essential Tier):** Exclude full `CineMA` end-to-end 800-epoch retraining (compute-heavy and outside our Triad research scope); cite CineMA accurately as state-of-the-art domain-specific literature context.
   - **Journal Submission (Additional Reference Tier, Optional `J01`):** Evaluate **Frozen `CineMA` SAX Probe / `CineMA^FineTune` checkpoint** (`MIT` weights on HF, run under the exact same patient splits and calibration/AURC evaluators) explicitly labeled as a **Domain-Specific Cardiac Foundation Model Reference**. This answers two high-impact reviewer questions cleanly:
     1. *How much of the performance gap between a generalist 3D MRI FM (`Triad`) and a 75K-study cardiac FM (`CineMA`) can lightweight multi-scale phase adaptation recover?*
     2. *Do domain-specific FMs (`CineMA`) still require validation calibration and selective abstention (`R01`/`R02`) under scanner/external/novel-pathology shifts?* (Spoiler from *Supp. Table 8* `39.84%` M&Ms F1: yes!)
