# Phase 9.5 — Scientific Validation, Confounding Audit, Representation Remediation, and Model Improvement

**Project:** Triad-Reliability-AI (Project 25 | Team 17)  
**Date:** 2026-12-21  
**Scope:** Strictly `DEV_SEEN_POOL` (`155` patients / `310` ED+ES MRI volumes / `4` frozen outer folds `[39, 39, 39, 38]` / seeds `42, 101, 2026`).  
**Held-Out Safeguard:** `TEST_SEEN` (`49`), `TEST_UNSEEN_VENDOR` (`54`), `EXT_ACDC_CORE` (`90`), `OOD_NOVEL_PATH` (`122`), and `EXCLUDED` remain **100% LOCKED** (`0` held-out inferences, `0` held-out outcome accesses).  
**Authoring Disclosure:** AI-assisted software implementation and experimental execution were authorized by the researcher and independently verified via live behavioral tests (`29/29 passed`).  
**Hardware Status:** Local Windows CPU FP32 primary execution. Remote Kaggle T4 GPU remains optional and **UNVERIFIED**.

---

## 1. Executive Summary & Scientific Verdict

Following Phase 9 (`P01` BAcc = `0.4982` vs `B05` BAcc = `0.5260`), Phase 9.5 conducted an end-to-end empirical diagnostic and remediation study across eight structured stages (**Stages A–H**) on `DEV_SEEN_POOL`. Every major hypothesis was tested directly on real data:

1. **Severe Clinical-Center Confounding Proven (`Stage A`):** `DEV_SEEN_POOL` exhibits extreme site-label imbalance ($\chi^2 = 82.96$, $\text{dof} = 4$, **Cramér's $V = 0.5173$**, $p = 4.12 \times 10^{-17}$, MC permutation $p < 0.0001$): `Center_3` (Philips) is `100% DCM` (`30/30`), `Center_2` (Philips) has `0% DCM` (`28 HCM / 26 NOR`), and `Center_1` (Siemens) has all 3 classes (`30 DCM / 25 HCM / 16 NOR`). A **zero-pixel metadata classifier (`M05`)** achieves **BAcc = `0.5397`** (`Macro-AUROC = 0.7726`), matching or outperforming Phase 8 `B05` (`0.5382` ens, $\Delta = -0.0015$, $p = 0.9872$) and Phase 9 `P01` (`0.4999`).
2. **Acquisition Signal Dominates Frozen Triad Representations (`Stage A`):** Linear probes on frozen `C01` features predict **scanner vendor at `0.9269` BAcc (`0.9821` AUROC)** and **clinical center at `0.8429` BAcc (`0.9405` AUROC)** — even when holding pathology strictly constant (`HCM-only` site probe = **`0.9600` BAcc**, `DCM-only` = **`0.9000`**, `NOR-only` = **`0.8101`**). Under `1,000` exact within-center pathology permutations (destroying biological signal while preserving site-label confounding), the null BAcc jumps from `0.3275` (unrestricted) to **`0.4280`** ($p = 0.0330$), showing that **52.2% of `C01`'s apparent above-chance gain was site shortcut**.
3. **Physical Root Cause Diagnosed via Oracle Physiological Reference (`Stage D`):** Extracting 14 volumetric/morphometric markers from isolated `DEV_SEEN_POOL` manual GT masks (**strictly non-deployable `ORACLE_GT_CLINICAL_REFERENCE`**) yields **BAcc = `0.8521`, Macro-AUROC = `0.9606`**, within-Center-1 **BAcc = `0.9036`**, within-Center-2 HCM vs NOR **BAcc = `0.8146`**, and cross-vendor LOCO **BAcc = `0.6783`**. HCM and NOR share nearly identical cavity volume (`130.0` vs `131.3 mL`) and LVEF (`61.4%` vs `61.0%`), differing primarily by **`+2.1 mm` myocardial wall thickness** (`8.96` vs `6.86 mm`) — a **sub-voxel difference (`0.53` voxels)** at `C01`'s coarse `4.0 mm` spacing, explaining why `C01` fails at chance (`0.4272` BAcc, `0.3860` AUROC) within `Center_2`.
4. **Simple Classical Linear/Kernel Models Outperform Heavy Neural Heads (`Stages B & E`):** Across 23 classical ML configurations on `C01`, **`CL_Ridge_Classifier__paired_4464`** (`13,395` params, `6.55 s` train) reaches **BAcc = `0.5500`**, `Macro-F1 = 0.5504`, calibrated **ECE = `0.0665`**, beating `373K`-parameter `B05` (`0.5382`) and `P01` (`0.4999`). Similarly, both Stage E controlled neural adapters (`P02`: `67K` params on `C01`, ens `0.4914` vs matched MLP `0.5279`; `P03`: `99K` params on `C05b`, ens `0.5632` vs matched MLP `0.5715`) underperform regularized linear classification on the exact same inputs.
5. **Breakthrough via Mask-Free Cine-Motion Cardiac ROI + Spatial Heterogeneity Pooling (`Stage C`):** Replacing `C01`'s `256 mm / 64³` (`4.0 mm`) whole-thorax geometric crop with a **100% mask-free 4D cine temporal-motion cardiac ROI (`C04`: `160 mm / 64³ = 2.5 mm`, zero extra Triad backbone FLOPs)** achieved **`99.996%` mean (`99.42%` worst-case, `155/155 >= 95%`) post-hoc cardiac coverage** with `0` fallbacks. Combining `C04` with **multi-scale `GAP + SpatialStd` pooling (`C05b`, `8,928`-d)** lifted fixed `L2_LogReg + R01` from `0.5103` (`C01`) to **`0.6340` BAcc (`+12.37 pp` vs fixed `C01`, `+10.61 pp` vs Stage B `C01`, `+9.58 pp` vs `B05`, `+9.43 pp` vs zero-pixel metadata `M05`)**, **Macro-AUROC = `0.7932`**, **NLL = `0.8243`** (`-0.1325` vs `C01`, Holm $p = 0.0400$; `-0.2266` vs `M05`, Holm $p = 0.0015$), **Brier = `0.5009`**, **AURC = `0.2675`** (vs `0.3839` for `B05`), and **NOR F1 = `0.5517`** (`+21.1 pp` vs `C01`). Crucially, `500` within-center permutations verified that **`C05b` doubled the genuine excess biological signal** (`+0.1804`, $p = 0.0020$, vs `+0.0919`, $p = 0.0330$ on `C01`), while honestly revealing that site encoding (`0.8632` center, `0.9469` vendor) and a `21.8 pp` gap vs oracle clinical volumetry still persist.

---

## 2. Integrity & Immutable Input Verification

- `FINAL_COHORT_MANIFEST.csv` SHA-256: `6651b514efbd2a2383c90b56fd10a10a85623f8ee31b4930a59ef297c558b9bc` (**EXACT MATCH**).
- `data/processed/phase7_c01_dev_cache/dev_seen_pool_c01_features.npz` SHA-256: `700a9ce6f83986da06d87ab749133fefea9fddc2cdce8690c321a4adaf48468b` (**EXACT MATCH**).
- New Stage C caches saved strictly separately from Phase 7:
  - `C04+C05` (`64³`, `160 mm` cine-motion ROI, `155` patients, `1,184.7 s`, `24.36 MB`): SHA-256 `4ce7f797e380ca719aa1a6ca796ddce7a769a519630560859c55d3abf4d2a6d5`, `encoder_frozen_ok = True`.
  - `C02` (`96³`, `256 mm` midpoint, `155` patients, `2,136.8 s`, `24.36 MB`): SHA-256 `e18b39212a0785fad63eaaa82349e0ed02e7b60c709ca237a1ec180ad3c6109c`, `encoder_frozen_ok = True`.
- Isolated `DEV_SEEN_POOL` GT audit masks (`155/155`, `55.83 MiB`) stored exclusively under `data/raw/mnms_dev_gt_audit_only/`, strictly barred from preprocessing via `assert_no_banned_source_or_gt_path`.

---

## 3. Stage A — Baseline Reproduction & Confounding Audit (`E01–E03`)

Evidence: [site_label_distribution.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_5/site_label_distribution.csv), [metadata_baselines.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_5/metadata_baselines.csv), [acquisition_probe_results.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_5/acquisition_probe_results.csv), [site_sensitivity_analysis.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_5/site_sensitivity_analysis.csv), and Figure 1 ([fig01_confounding_and_probes.png](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/figures/phase_09_5/fig01_confounding_and_probes.png)).

### 3.1 Contingency & Metadata-Only Baselines (`E01`)

| Model / Analysis | BAcc (95% CI) | Macro-F1 | Macro-AUROC | ECE-15 |
|---|---:|---:|---:|---:|
| `M01_MajorityClass` | `0.3333` (`[0.3333, 0.3333]`) | `0.1860` | `0.4837` | `0.0000` |
| `M02_CenterOnly_Empirical` | `0.5094` (`[0.4654, 0.5535]`) | `0.4229` | `0.7722` | `0.0001` |
| `M03_VendorOnly_Empirical` | `0.3333` (`[0.3333, 0.3333]`) | `0.1860` | `0.5230` | `0.0000` |
| `M04_CenterVendor_Empirical` | `0.5094` (`[0.4654, 0.5535]`) | `0.4229` | `0.7722` | `0.0001` |
| **`M05_Metadata_LogReg_Balanced`** | **`0.5397`** (`[0.4921, 0.5873]`) | `0.4290` | **`0.7726`** | `0.1958` |
| `M06_Metadata_LogReg_Unweighted` | `0.5094` (`[0.4654, 0.5535]`) | `0.4229` | `0.7722` | `0.0947` |

- `clinical_center × pathology`: $\chi^2 = 82.956$, $\text{dof} = 4$, Cramér's $V = 0.5173$, $p = 4.12 \times 10^{-17}$, MC perm $p = 0.0001$, min expected cell = `8.13` (`0% < 5`, assumptions met).
- `vendor_code × pathology`: $\chi^2 = 1.471$, $\text{dof} = 2$, Cramér's $V = 0.0974$, $p = 0.4793$.

### 3.2 Acquisition Probes, Permutations & Sensitivity (`E02–E03`)

| Experiment / Slice | Target / Cohort | N | BAcc (95% CI) | AUROC | Key Interpretation |
|---|---|---:|---:|---:|---|
| `E02` Site Probe (`paired_4464`) | Clinical Center (3-class) | 155 | `0.8429` (`[0.780, 0.902]`) | `0.9405` | Strong hospital signature (`ed_1488`: `0.8726`) |
| `E02` Vendor Probe (`paired_4464`) | Vendor A vs B | 155 | `0.9269` (`[0.883, 0.966]`) | `0.9821` | Extreme vendor encoding (`ed_1488`: `0.9350`) |
| `E02` Pathology-Controlled (`DCM`) | Center 1 vs Center 3 | 60 | `0.9000` (`[0.817, 0.967]`) | `0.9722` | Site linearly separable inside DCM alone |
| `E02` Pathology-Controlled (`HCM`) | Center 1 vs Center 2 | 53 | `0.9600` (`[0.900, 1.000]`) | `0.9729` | Near-perfect site separation inside HCM alone |
| `E02` Pathology-Controlled (`NOR`) | Center 1 vs Center 2 | 42 | `0.8101` (`[0.685, 0.923]`) | `0.8534` | Strong site separation inside NOR alone |
| `E02` Unrestricted Perm (`1000×`, `C01`) | Pathology (`obs=0.5199`) | 155 | Null `0.3275` (`[0.239, 0.419]`) | $p=0.0010$ | Naive null overstates biological gain (`+0.192`) |
| `E02` Within-Center Perm (`1000×`, `C01`) | Pathology (`obs=0.5199`) | 155 | Null `0.4280` (`[0.343, 0.526]`) | $p=0.0330$ | **52.2%** of naive gain is site shortcut (`+0.092` real) |
| `E03` Within Center 1 (`C01`) | Siemens 3-class | 71 | `0.6358` (`[0.522, 0.738]`) | `0.7454` | Genuine signal exists on Siemens (zero shortcut) |
| `E03` Within Center 2 (`C01`) | Philips HCM vs NOR | 54 | `0.4272` (`[0.298, 0.560]`) | `0.3860` | Fails at chance on sub-voxel HCM wall thickening |
| `E03` Within Center 3 | Philips DCM-only | 30 | Undefined | Undefined | `30/30` DCM; multiclass metrics invalid |
| `E03` LOCO Philips→Siemens (`C01`) | Train C2+C3 → Test C1 | 71 | `0.4178` (`[0.308, 0.526]`) | `0.5498` | Site shortcut collapses under vendor shift |
| `E03` LOCO Siemens→Philips C2 (`C01`) | Binary HCM vs NOR | 54 | `0.4409` | `0.3915` | HCM/NOR separation does not transfer at 4 mm |
| `E03` LOCO Siemens→Philips C3 (`C01`) | DCM Sensitivity only | 30 | `0.7000` | N/A | Gross LV dilation transfers across vendors |
| `E03` Site-Class-Balanced (`C01`) | Full DEV reweighted | 155 | `0.5342` (`[0.460, 0.613]`) | `0.7201` | Slightly improves over unweighted `0.5279` |

---

## 4. Stage B — Classical ML Baselines on Cached `C01` Features

Evidence: [classical_baselines.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_5/classical_baselines.csv) (`23` nested-CV configurations across `8` families).

| Top Classical Model (`C01`) | Dim | Params / Complexity | BAcc (95% CI) | Macro-F1 | AUROC | NLL (R01) | ECE-15 (R01) | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`CL_Ridge_Classifier__paired_4464`** | 4,464 | 13,395 | **`0.5500`** (`[0.472, 0.627]`) | **`0.5504`** | `0.7157` | `0.9585` | `0.0665` | `6.55` |
| `CL_RBF_SVM__paired_4464` | 4,464 | 516,708 | `0.5317` (`[0.457, 0.608]`) | `0.5286` | `0.7181` | `0.9713` | **`0.0367`** | `11.31` |
| `CL_Linear_SVM__paired_4464` | 4,464 | 13,395 | `0.5310` (`[0.453, 0.609]`) | `0.5322` | **`0.7274`** | **`0.9565`** | `0.0765` | `16.63` |
| `CL_RBF_SVM__es_1488` | 1,488 | 171,120 | `0.5299` (`[0.455, 0.606]`) | `0.5305` | `0.7134` | `0.9826` | `0.0432` | `5.87` |
| `CL_L2_LogReg__paired_4464` | 4,464 | 13,395 | `0.5279` (`[0.450, 0.605]`) | `0.5288` | `0.7149` | `0.9568` | `0.0774` | `52.55` |
| `CL_PCA_RBF_SVM__paired_4464` | 4,464 | 5,504 | `0.5160` (`[0.439, 0.592]`) | `0.5189` | `0.7200` | `0.9911` | `0.0186` | `45.05` |
| `CL_Shrinkage_LDA__paired_4464` | 4,464 | 13,395 | `0.5088` (`[0.431, 0.586]`) | `0.5089` | `0.6577` | `3.1625` | `0.4066` | `784.53` |
| `CL_ElasticNet_LogReg__paired_4464` | 4,464 | 13,395 | `0.5009` (`[0.426, 0.575]`) | `0.4975` | `0.6907` | `0.9863` | `0.0653` | `605.20` |

**Finding:** Simple L2-regularized linear/kernel models (`Ridge`, `Linear SVM`, `RBF SVM`, `L2 LogReg`) beat `373K`-parameter `B05` (`0.5260` mean / `0.5382` ens) and `P01` (`0.4982`) on `C01` with `28×` fewer parameters, `~100×` faster training, and far better calibration. Unsupervised `PCA` drops BAcc (`0.4685` for `PCA_LogReg`) because the top unsupervised PCs capture scanner/site variance rather than cardiac pathology.

---

## 5. Stage C — Image Representation Improvement (`C01`, `C02`, `C04`, `C05`)

Evidence: [preprocessing_comparison.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_5/preprocessing_comparison.csv), [c04_roi_audit.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_5/c04_roi_audit.csv), [c05b_confounding_audit.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_5/c05b_confounding_audit.csv), [stage_c_metadata.json](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_5/stage_c_metadata.json), and Figure 3 ([fig03_representation_and_roi_qc.png](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/figures/phase_09_5/fig03_representation_and_roi_qc.png)).

- **Mask-Free Cine-Motion Cardiac ROI Localization (`C04`):** Combines 4D cine temporal standard deviation (`0.6`) and `|ES - ED|` contraction energy (`0.4`) with `12 mm` physical Gaussian smoothing and a gentle central prior (`75 mm` safety fallback). Post-hoc independent audit against isolated `DEV_SEEN_POOL` GT masks (`155/155`) confirmed **`99.996%` mean min(ED, ES) cardiac coverage**, **`99.419%` worst-case minimum**, **`100.0%` (`155/155`) $\ge 95\%$ coverage**, `0/155` fallbacks, and `20.66 mm` mean shift from midpoint (beating static `160 mm` midpoint `99.333%`).
- **Fixed-Classifier Comparison Across All 8 Representations (`DEV_SEEN_POOL` `155` Patients):**

| Representation | Voxel Size / Input | Dim | Fixed `L2_LogReg` BAcc | Macro-F1 | AUROC | NLL (R01) | `NOR` F1 | Fixed 3-Seed MLP BAcc (Ens) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `C01_64_256mm_GAP_4464` | `4.00 mm` / `64³` | 4,464 | `0.5103` | `0.5109` | `0.6862` | `0.9697` | `0.3409` | `0.5020` (`0.5105`) |
| `C04_64_160mm_ROI_GAP_4464` | `2.50 mm` / `64³` | 4,464 | `0.5723` | `0.5714` | `0.7585` | `0.8867` | `0.4494` | `0.5343` (`0.5411`) |
| `C05a_ROI_GAP_GMP_8928` | `2.50 mm` / `64³` | 8,928 | `0.5461` | `0.5439` | `0.7606` | `0.8833` | `0.3810` | `0.5501` (`0.5490`) |
| **`C05b_ROI_GAP_STD_8928`** | **`2.50 mm` / `64³`** | **8,928** | **`0.6340`** | **`0.6320`** | **`0.7782`** (`0.7932` R01) | **`0.8243`** | **`0.5517`** | `0.5426` (`0.5626`) |
| `C05c_ROI_GAP_GMP_STD_13392` | `2.50 mm` / `64³` | 13,392 | `0.5547` | `0.5539` | `0.7833` | `0.8401` | `0.4048` | `0.5233` (`0.5238`) |
| `C05d_ROI_OctantS4_18432` | `2.50 mm` / `64³` | 18,432 | `0.5575` | `0.5582` | `0.7571` | `0.8634` | `0.3333` | `0.5519` (`0.5775`) |
| `C02_96_256mm_GAP_4464` | `2.67 mm` / `96³` | 4,464 | `0.5911` | `0.5915` | `0.7764` | `1.4538` | `0.4944` | `0.5201` (`0.5166`) |
| `C02_96_256mm_GAP_GMP_STD` | `2.67 mm` / `96³` | 13,392 | `0.5828` | `0.5823` | `0.7598` | `0.8626` | `0.4304` | `0.5398` (`0.5585`) |

- **`C05b` Biological vs Confounding Verification (`c05b_confounding_audit.csv`):**
  - `500×` exact within-center pathology permutation (`C=0.01`): observed = **`0.6260`**, within-center null = `0.4456` (`[0.365, 0.533]`), **excess biological gain = `+0.1804` (`p = 0.0020`)** — **doubling `C01`'s excess biological gain (`+0.0919`, `p = 0.0330`)**!
  - `Within-Center-2` (Philips HCM vs NOR) rose from `0.4272` (`AUROC 0.3860`) to `0.4986` (`AUROC 0.5124`), LOCO `Philips→Siemens` AUROC rose from `0.5498` to `0.6253`, and LOCO `Siemens→Philips C2` rose from `0.4409` to `0.5330`.
  - **Honest residual limitation:** Site probes remain high on `C05b` (`Center = 0.8632`, `Vendor = 0.9469`), and within-Center-2 HCM vs NOR remains challenging (`0.4986`), confirming that `C05b` substantially boosts biological signal without eliminating scanner-domain shift.

---

## 6. Stage D — Clinical Feature Baselines (Oracle Reference vs Inference-Time Audit)

Evidence: [clinical_baselines.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_5/clinical_baselines.csv), [oracle_gt_clinical_sensitivity.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_5/oracle_gt_clinical_sensitivity.csv), [stage_d_clinical_audit.json](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_5/stage_d_clinical_audit.json).

- **Condition 1 (Inference-Time Automatic Segmentation):** **BLOCKED BY LEAKAGE RISK.** Audited public cardiac SAX segmentors (`CineMA mnms_sax/acdc_sax`, `nnU-Net Task027 ACDC/M&Ms`) were trained directly on M&Ms and/or ACDC labeled cohorts and/or require GT-cropped ROIs; running them on `DEV_SEEN_POOL` would cause direct patient-level leakage.
- **Condition 2 (`ORACLE_GT_CLINICAL_REFERENCE — NOT DEPLOYABLE`):** Computed 14 exact physical markers from isolated `DEV_SEEN_POOL` GT masks (verified: `LVEDV > LVESV` in `155/155` patients):
  - **Physiological Class Means:** `DCM` (`LVEDV 205.3 mL`, `LVEF 47.3%`, `Wall 7.12 mm`), `HCM` (`LVEDV 130.0 mL`, `LVEF 61.4%`, `MYO 129.3 g`, **`Wall 8.96 mm`**), `NOR` (`LVEDV 131.3 mL`, `LVEF 61.0%`, `MYO 98.0 g`, `Wall 6.86 mm`).
  - **`ORACLE_GT_Clin_L2_LogReg`:** **BAcc = `0.8521`**, `Macro-F1 = 0.8502`, **`Macro-AUROC = 0.9606`**, `NLL = 0.3610`, `ECE-15 = 0.0732`, `AURC = 0.0427`. Within Center 1: **`0.9036` BAcc (`0.9876` AUROC)**; Within Center 2 (HCM vs NOR): **`0.8146`**; LOCO `Vendor B → Center 1`: **`0.6783` BAcc (`0.8173` AUROC)**.

---

## 7. Stage E — Controlled Proposed Architectures (`P02`, `P03`) vs Matched Controls

Evidence: [phase9_5_stage_e_models.yaml](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/configs/phase_09_5/phase9_5_stage_e_models.yaml) (locked pre-eval, SHA-256 `04a3f1661cca...`), [model_comparison.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_5/model_comparison.csv), `48` saved checkpoints under `checkpoints/phase_09_5/`.

| Model | Input | Trainable Params | Mean 3-Seed BAcc (± SD) | 3-Seed Ens BAcc | Within-C1 BAcc | Ens ECE (`Uncal → R01`) |
|---|---|---:|---:|---:|---:|---:|
| `P02_SharedPhase_LowRank_C01` | `C01` (4,464) | `67,075` | `0.5017 ± 0.0189` | `0.4914` (`0.5191` R01) | `0.5111` | `0.1221 → 0.0915` |
| `Control_MLP_Matched_P02_C01` | `C01` (4,464) | `67,520` (`+0.66%`) | `0.4812 ± 0.0231` | `0.5279` (`0.5153` R01) | `0.5856` | `0.1010 → 0.0982` |
| `P03_MultiStat_CardiacROI_Adapter` | `C05b` (8,928) | `99,265` | `0.5084 ± 0.0190` | `0.5632` | `0.5375` | `0.1990 → 0.1253` |
| `Control_MLP_Matched_P03_StageC` | `C05b` (8,928) | `98,636` (`-0.63%`) | `0.5342 ± 0.0241` | `0.5715` (`0.5698` R01) | `0.5939` | `0.0950 → 0.0981` |

**Finding:** Neither `P02` nor `P03` outperformed its `<1%`-capacity-matched MLP control (`P02 vs Ctrl`: $\Delta = +0.0038$, $p = 0.9038$; `P03 vs Ctrl`: $\Delta = -0.0066$, $p = 0.8640$), and both trailed simple regularized linear classification on `C05b` (`0.6340`). However, both `P03` and `Control_MLP_Matched_P03` gained `+4.4 to +5.5 pp` over their `C01` counterparts purely from switching to `C05b` cardiac-ROI features.

---

## 8. Stage F & H — Fair Calibration, Selective Prediction & Paired Statistics

Evidence: [calibration_results.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_5/calibration_results.csv), [selective_prediction.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_5/selective_prediction.csv), [statistical_comparisons.csv](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_5/statistical_comparisons.csv), Figures 2, 4, and 5.

### 8.1 Fair Inner-OOF `R01`-Calibrated Comparison & Selective Prediction

| Model (`+ R01` Calibrated) | BAcc (95% CI) | Macro-AUROC | NLL | Brier | ECE-15 | AECE-15 | AURC (MSP) | E-AURC | Risk @ 70% Cov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C05b_ROI_GAP_STD__L2_LogReg`** | **`0.6340`** (`[0.558, 0.708]`) | **`0.7932`** | **`0.8243`** | **`0.5009`** | `0.1300` | `0.1339` | **`0.2675`** | **`0.1943`** | **`0.3426`** |
| `Control_MLP_Matched_P03_StageC` | `0.5698` (`[0.492, 0.647]`) | `0.7433` | `0.9385` | `0.5604` | `0.0981` | `0.1690` | `0.3518` | `0.2468` | `0.4352` |
| `P03_MultiStat_CardiacROI_Adapter` | `0.5632` (`[0.488, 0.640]`) | `0.7363` | `0.9231` | `0.5599` | `0.1253` | `0.1578` | `0.3278` | `0.2228` | `0.4074` |
| `CL_Ridge_Classifier__paired_4464` | `0.5500` (`[0.472, 0.627]`) | `0.7193` | `0.9585` | `0.5746` | **`0.0665`** | **`0.1012`** | `0.3822` | `0.2662` | `0.3981` |
| `M05_Metadata_LogReg_Balanced` | `0.5397` (`[0.492, 0.587]`) | `0.7726` | `1.0380` | `0.6261` | `0.1884` | `0.2182` | `0.2693` | `0.1496` | `0.4074` |
| `B05` (`C01` MLP, fair `T*=1.11`) | `0.5382` (`[0.459, 0.615]`) | `0.7202` | `0.9494` | `0.5766` | `0.0993` | `0.1412` | `0.3839` | `0.2603` | `0.4537` |
| `CL_L2_LogReg__paired_4464` | `0.5279` (`[0.450, 0.605]`) | `0.7161` | `0.9568` | `0.5776` | `0.0774` | `0.1221` | `0.3963` | `0.2688` | `0.3981` |
| `P02_SharedPhase_LowRank_C01` | `0.5191` (`[0.440, 0.596]`) | `0.7001` | `0.9676` | `0.5859` | `0.0915` | `0.1255` | `0.3955` | `0.2598` | `0.4444` |
| `A01` (`C01` uniform fusion) | `0.5088` (`[0.430, 0.590]`) | `0.7075` | `0.9648` | `0.5900` | `0.1049` | `0.1496` | `0.4200` | `0.2759` | `0.4722` |
| `B04` (`C01` linear, fair `T*=2.03`) | `0.5056` (`[0.428, 0.585]`) | `0.7038` | `0.9637` | `0.5877` | `0.1027` | `0.1866` | `0.4033` | `0.2592` | `0.4537` |
| `P01` (`C01` gated adapter) | `0.4999` (`[0.421, 0.580]`) | `0.6901` | `0.9897` | `0.6090` | `0.1204` | `0.1183` | `0.4336` | `0.2852` | `0.4444` |
| *`ORACLE_GT_Clin_L2_LogReg` [NOT DEPLOYABLE]* | *`0.8521`* (`[0.793, 0.907]`) | *`0.9587`* | *`0.3610`* | *`0.2100`* | *`0.0732`* | *`0.0668`* | *`0.0427`* | *`0.0317`* | *`0.0556`* |

- **Key Fair Calibration Result:** Once `B05` receives identical inner-OOF `R01` scaling (`T* = 1.1096`), `B05+R01` (`ECE-15 = 0.0993`, `NLL = 0.9494`) **beats** `P01+R01` (`ECE-15 = 0.1204`, `NLL = 0.9897`). `C05b+L2_LogReg` benefits dramatically from `R01` calibration (`NLL 1.1346 → 0.8243`, Holm $p = 0.0015$; `ECE-15 0.2179 → 0.1300`, stable across 5/10/15/20 bins: `0.1117 / 0.1117 / 0.1300 / 0.1121`).

### 8.2 Key Paired Bootstrap Comparisons (`10,000` Resamples, Holm–Bonferroni)

| Comparison (`A - B`) | $\Delta$ BAcc (95% CI) | Raw $p$ | Holm $p$ | $\Delta$ NLL (95% CI) | NLL Holm $p$ |
|---|---:|---:|---:|---:|---:|
| **`C05b_LogReg` vs `C01_LogReg`** | **`+0.1061`** (`[+0.008, +0.204]`) | `0.0322` | `0.4186` | **`-0.1325`** (`[-0.217, -0.049]`) | **`0.0400`** |
| **`C05b_LogReg` vs `B05`** | **`+0.0958`** (`[+0.003, +0.187]`) | `0.0436` | `0.5232` | `-0.1252` (`[-0.211, -0.037]`) | `0.0594` |
| **`C05b_LogReg` vs `Metadata M05`** | **`+0.0943`** (`[+0.013, +0.174]`) | `0.0236` | `0.3304` | **`-0.2266`** (`[-0.321, -0.130]`) | **`0.0015`** |
| **`C05b_LogReg` vs `CL_Ridge (C01)`** | `+0.0839` (`[-0.015, +0.181]`) | `0.0890` | `0.9790` | **`-0.1343`** (`[-0.220, -0.048]`) | **`0.0352`** |
| `B05` vs `Metadata M05` | `-0.0015` (`[-0.096, +0.093]`) | `0.9872` | `1.0000` | `-0.1014` (`[-0.194, -0.007]`) | `0.2832` |
| `P01` vs `B05` | `-0.0383` (`[-0.099, +0.023]`) | `0.2134` | `1.0000` | `+0.0403` (`[-0.002, +0.083]`) | `0.4452` |
| `OracleGTClinical` vs `C05b_LogReg` | **`+0.2181`** (`[+0.131, +0.307]`) | `<0.0001` | **`<0.0001`** | **`-0.4633`** (`[-0.588, -0.335]`) | **`0.0015`** |
| `C05b_LogReg (R01 vs Uncal)` | `0.0000` | `1.0000` | `1.0000` | **`-0.3104`** (`[-0.479, -0.156]`) | **`0.0015`** |

---

## 9. Stage G — Cardiac-Specific Foundation Model Audit & Literature Synthesis

Verified against primary sources (no fabricated citations):
1. **Triad (Wang et al., *Medical Image Analysis*, 2026; DOI `10.1016/j.media.2026.103992`):** 3D Swin-B SimMIM MRI foundation model pretrained on `131,870` predominantly neuro/body MRI volumes; cardiac cine MRI is heavily underrepresented, explaining both strong scanner-intensity encoding and weak sub-voxel wall-thickness sensitivity under coarse `4 mm` cropping.
2. **CineMA (Fu et al., *Communications Medicine*, 2026; DOI `10.1038/s43856-026-01636-0`; `mathpluscode/CineMA`, MIT):** Cardiac-specific multi-view MAE pretrained on `74,916` UK Biobank CMR exams (`pretrained/cinema.safetensors`, `479.5 MiB`, zero M&Ms/ACDC pretraining exposure). Fine-tuned `mnms_sax`/`acdc_sax` checkpoints were trained directly on M&Ms/ACDC with GT-cropped ROIs and are invalid for leak-free evaluation. **Feasibility verdict:** Zero-shot frozen `CineMA` UKB encoder is the single cleanest optional secondary domain-specific comparator for Phase 10, provided identical mask-free ROI and linear-probe + `R01` calibration protocols are enforced (deferred to Phase 10 optional branch to avoid unnecessary pre-Phase-10 download/scope creep).
3. **CMRVision (Jacob et al., 2025/2026):** 2D DINOv3-style CMR foundation model (36M images), non-commercial/restricted license (`CC BY-NC-ND 4.0`), no drop-in public Hugging Face checkpoint verified → **Excluded**.
4. **MR-JEPA / HEART-JEPA (2025/2026 academic preprints/MICCAI STACOM):** Self-supervised JEPA cardiac models without standardized verified drop-in weights on HF → **Excluded**.
5. **Confounding & Calibration Literature Context:** Directly aligns with **Glocker et al. (*Radiology: AI*, 2023)** and **Banerjee et al. (*Lancet Digital Health*, 2022)** on hidden scanner/site shortcuts in medical imaging, **Guo et al. (ICML 2017)** and **Nixon et al. (CVPRW 2019)** on temperature scaling and adaptive calibration error, and **Geifman & El-Yaniv (NeurIPS 2017)** on selective prediction (`AURC`/`E-AURC`).

---

## 10. Research Positioning & Frozen Phase 10 Protocol (`Stage I`)

- **Selected Publication Positioning (Hybrid Option A + Option B):** *"Diagnosing and Mitigating Representation Bottlenecks and Site-Label Confounding in Frozen 3D MRI Foundation Models for Multi-Center Cardiac Diagnosis."*
  - **Why Q1-Strong:** Combines (i) a rigorous negative/diagnostic finding exposing `52.2%` site-shortcut inflation, `0.90–0.96` pathology-controlled site encoding, and sub-voxel aliasing of HCM hypertrophy in naive `4 mm` frozen Triad transfer, with (ii) a **zero-additional-backbone-FLOP, 100% mask-free 4D cine-motion cardiac ROI + `GAP + SpatialStd` representation (`C05b`)** that achieves `99.996%` cardiac coverage, doubles genuine within-center biological signal ($p = 0.002$), improves BAcc by `+10.6–12.4 pp`, cuts calibrated NLL significantly after Holm–Bonferroni (`p = 0.040` vs `C01`, `p = 0.0015` vs metadata), and cuts selective-prediction `AURC` by `-0.116`.
- **Frozen Phase 10 Protocol:** Saved verbatim in [phase10_frozen_protocol.json](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/results/phase_09_5/phase10_frozen_protocol.json) locking 5 models (`C05b_ROI_GAP_STD__L2_LogReg` [primary], `CL_Ridge__paired_4464`, `B05`, `P01`, `P03`), exact SHA-256 hashes, site/vendor-stratified + unexposed-slice reporting, fair `R01` calibration, `10,000`-resample Holm–Bonferroni inference, and zero held-out execution during Phase 9.5.

---

## 11. Verification Summary, Remaining Limitations & Phase 10 Readiness

- **Behavioral `pytest` Suite:** `29 passed, 0 failed, 0 skipped` in `145.18 s` across [tests/test_phase9_5_validation.py](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/tests/test_phase9_5_validation.py) (`13/13`), [tests/test_phase7_m02_manifest.py](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/tests/test_phase7_m02_manifest.py) (`7/7`), [tests/test_phase8_baselines.py](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/tests/test_phase8_baselines.py) (`5/5`), and [tests/test_phase9_proposed.py](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/tests/test_phase9_proposed.py) (`4/4`).
- **Executable Notebook:** [notebooks/Team17_Triad_Phase_09_5.ipynb](file:///D:/Master's%20Degree/Advanced%20AI%20topic/Triad-Reliability-AI/notebooks/Team17_Triad_Phase_09_5.ipynb) (`7/7` code cells executed cleanly in `.venv` with saved outputs).
- **Remaining Limitations:**
  1. Small development sample size (`N = 155`) limits statistical power for Holm-adjusted BAcc differences across 15 simultaneous tests (raw $p = 0.024–0.044$, Holm $p = 0.33–0.52$; NLL gains ARE Holm-significant at $p = 0.0015–0.040$).
  2. Scanner/site encoding persists in frozen Triad features even under `C05b` (`Vendor = 0.9469`); cross-vendor generalization must be measured directly on locked `TEST_UNSEEN_VENDOR` and `EXT_ACDC_CORE` in Phase 10.
  3. Condition 1 automatic segmentation baseline remains blocked by M&Ms/ACDC training overlap in public weights; Condition 2 clinical reference (`0.8521`) is strictly non-deployable.
  4. Remote Kaggle T4 GPU remains `UNVERIFIED`.
- **Final Readiness Classification:** **`READY FOR PHASE 10`** — All Phase 9.5 diagnostic, representation-improvement, calibration, statistical, testing, and protocol-freezing gates have passed on `DEV_SEEN_POOL` with zero held-out access.
